// WiFiSense, T-Beam S3 Supreme
// counts people crossing the Wi-Fi link using CSI

#include <Arduino.h>
#include <Wire.h>
#include <SPI.h>
#include <XPowersLib.h>
#include <U8g2lib.h>
#include <Lab3Support.h>   

#include <WiFi.h>
#include <esp_wifi.h>
#include "lwip/ip_addr.h"
#include "ping/ping_sock.h"  
#include "lwip/inet.h"

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <esp_timer.h>

#include <math.h>
#include <string.h>
#include <stdint.h>

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"
#include "pass_detector_config.h"

// WiFi
#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "Copy src/secrets.h.example to src/secrets.h and set WIFI_SSID / WIFI_PASS"
#endif

// Settings
#define STREAM_CSI 0  // 1 = record data

constexpr int P_AVG_STEPS = 3;  // predictions to average
constexpr float P_ON = 0.5f;
constexpr int COOLDOWN_STEPS = 4;  // ~1 s
constexpr uint32_t TENSOR_ARENA_BYTES = 32768;  
constexpr uint32_t TASK_STACK_BYTES   = 8192;   
constexpr int INFERENCE_CORE   = 1;
constexpr int REPORT_CORE      = 0;


uint8_t apMac[6];
volatile uint32_t csiCnt = 0;

struct CsiPacket {
    float amps[64];
};

struct PassResult {
    uint32_t seq;
    float p;
    float pAvg;
    bool inPass;
    uint32_t passes;
    uint32_t featureUs;
    uint32_t invokeUs;
};

QueueHandle_t csiQueue;
QueueHandle_t resultQueue;
TaskHandle_t reportTaskHandle;
TaskHandle_t inferenceTaskHandle;

void fatalError(const char *message) {
    Serial.printf("ERROR: %s\n", message);
    Lab3::drawError("ERROR", message);
    while (true) vTaskDelay(pdMS_TO_TICKS(1000));
}

// WiFi + CSI
bool wifi_setup(){
    int cnt = 0;
    Serial.printf("Connecting");
    while (WiFi.status() != WL_CONNECTED) {
        delay(250);
        Serial.printf(".");
        cnt++;
        if(cnt > 80){
            Serial.printf("Exited with wifi status %d\n",WiFi.status());
            return false;
        }
    }
    memcpy(apMac, WiFi.BSSID(), 6);
    Serial.printf("\nConnected to: %s\n",WIFI_SSID);
    Serial.printf("IP: %s\n", WiFi.localIP().toString().c_str());
    Serial.printf("MAC address of hotspot: %s\n",WiFi.BSSIDstr().c_str());
    return true;
}

void onCsi(void *ctx, wifi_csi_info_t *info) {
    if(memcmp(info->mac,apMac, 6) != 0)
        return;
    csiCnt++;

    CsiPacket p;

    /*
    buf: [ im0, re0, im1, re1, im2, re2, ... ]
            └─sc 0──┘ └─sc 1──┘ └─sc 2──┘
    */
    int im_num, r_num;
    for(int i = 0 ; i < 64 ; i++){
        im_num = info->buf[i*2];
        r_num = info->buf[i*2+1];
        p.amps[i] = sqrtf(im_num*im_num + r_num*r_num);
    }
    xQueueSend(csiQueue, &p, 0);
}

void startPing(){
    esp_ping_config_t pcfg = ESP_PING_DEFAULT_CONFIG();
    pcfg.target_addr.type = IPADDR_TYPE_V4;
    pcfg.target_addr.u_addr.ip4.addr = (uint32_t)WiFi.gatewayIP();
    pcfg.count = ESP_PING_COUNT_INFINITE;
    pcfg.interval_ms = 10;
    pcfg.data_size = 1;
    pcfg.timeout_ms = 100;

    esp_ping_callbacks_t cbs = {};
    esp_ping_handle_t handle;
    esp_ping_new_session(&pcfg, &cbs, &handle);
    esp_ping_start(handle);
}

// preprocessing, same as train.py
static float smoothBuf[PD_SMOOTH][PD_N_LIVE_SC];
static int smoothHead = 0, smoothCount = 0;
static float win[PD_WINDOW][PD_N_LIVE_SC];
static int winHead = 0, winCount = 0, sinceLast = 0;

bool addPacket(const float amps[64]) {
    // normalise by the mean of the packet
    float x[PD_N_LIVE_SC];
    float mean = 0;
    for (int i = 0; i < PD_N_LIVE_SC; i++) { x[i] = amps[PD_LIVE_SC[i]]; mean += x[i]; }
    mean /= PD_N_LIVE_SC;
    if (mean < 1e-6f) mean = 1e-6f;
    for (int i = 0; i < PD_N_LIVE_SC; i++) x[i] /= mean;

    // moving average
    memcpy(smoothBuf[smoothHead], x, sizeof(x));
    smoothHead = (smoothHead + 1) % PD_SMOOTH;
    if (smoothCount < PD_SMOOTH) smoothCount++;
    if (smoothCount < PD_SMOOTH) return false;
    for (int i = 0; i < PD_N_LIVE_SC; i++) {
        float s = 0;
        for (int k = 0; k < PD_SMOOTH; k++) s += smoothBuf[k][i];
        win[winHead][i] = s / PD_SMOOTH;
    }

    // sliding window
    winHead = (winHead + 1) % PD_WINDOW;
    if (winCount < PD_WINDOW) winCount++;
    sinceLast++;
    if (winCount == PD_WINDOW && sinceLast >= PD_STRIDE) {
        sinceLast = 0;
        return true;
    }
    return false;
}

// Hann + DFT tables
static float hannW[PD_WINDOW];
static float cosT[PD_HIGH_BIN_LAST + 1][PD_WINDOW];
static float sinT[PD_HIGH_BIN_LAST + 1][PD_WINDOW];

void initTables() {
    for (int n = 0; n < PD_WINDOW; n++) {
        hannW[n] = 0.5f - 0.5f * cosf(2.0f * PI * n / (PD_WINDOW - 1));
        for (int k = 0; k <= PD_HIGH_BIN_LAST; k++) {
            cosT[k][n] = cosf(2.0f * PI * k * n / PD_WINDOW);
            sinT[k][n] = sinf(2.0f * PI * k * n / PD_WINDOW);
        }
    }
}

// 52 RMS + skew + kurtosis + low/high power
void computeFeatures(float out[PD_N_FEATURES]) {
    float skewSum = 0, kurtSum = 0, lowSum = 0, highSum = 0;
    for (int sc = 0; sc < PD_N_LIVE_SC; sc++) {
        float mean = 0;
        for (int n = 0; n < PD_WINDOW; n++) mean += win[(winHead + n) % PD_WINDOW][sc];
        mean /= PD_WINDOW;

        float s2 = 0, s3 = 0, s4 = 0;
        float re[PD_HIGH_BIN_LAST + 1] = {0}, im[PD_HIGH_BIN_LAST + 1] = {0};
        for (int n = 0; n < PD_WINDOW; n++) {
            const float d = win[(winHead + n) % PD_WINDOW][sc] - mean;
            const float d2 = d * d;
            s2 += d2; s3 += d2 * d; s4 += d2 * d2;
            const float hd = d * hannW[n];
            for (int k = PD_LOW_BIN_FIRST; k <= PD_HIGH_BIN_LAST; k++) {
                re[k] += hd * cosT[k][n];
                im[k] -= hd * sinT[k][n];
            }
        }
        const float rms = sqrtf(s2 / PD_WINDOW);
        const float sd = rms > 1e-6f ? rms : 1e-6f;
        out[sc] = rms;
        skewSum += (s3 / PD_WINDOW) / (sd * sd * sd);
        kurtSum += (s4 / PD_WINDOW) / (sd * sd * sd * sd);
        for (int k = PD_LOW_BIN_FIRST; k <= PD_LOW_BIN_LAST; k++)   lowSum  += re[k] * re[k] + im[k] * im[k];
        for (int k = PD_HIGH_BIN_FIRST; k <= PD_HIGH_BIN_LAST; k++) highSum += re[k] * re[k] + im[k] * im[k];
    }
    out[PD_N_LIVE_SC + 0] = skewSum / PD_N_LIVE_SC;
    out[PD_N_LIVE_SC + 1] = kurtSum / PD_N_LIVE_SC;
    out[PD_N_LIVE_SC + 2] = lowSum / PD_N_LIVE_SC;
    out[PD_N_LIVE_SC + 3] = highSum / PD_N_LIVE_SC;
}

// model
namespace {
alignas(16) uint8_t tensorArena[TENSOR_ARENA_BYTES];
tflite::MicroErrorReporter errorReporter;
tflite::MicroMutableOpResolver<5> resolver;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *inputTensor = nullptr;
TfLiteTensor *outputTensor = nullptr;
}

bool initialiseModel() {
    const tflite::Model *model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERROR: model schema version mismatch");
        return false;
    }
    if (resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddLogistic() != kTfLiteOk ||
        resolver.AddReshape() != kTfLiteOk ||
        resolver.AddQuantize() != kTfLiteOk ||
        resolver.AddDequantize() != kTfLiteOk) {
        Serial.println("ERROR: operator registration failed");
        return false;
    }
    static tflite::MicroInterpreter instance(
        model, resolver, tensorArena, sizeof(tensorArena), &errorReporter);
    interpreter = &instance;
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERROR: AllocateTensors failed");
        return false;
    }
    inputTensor = interpreter->input(0);
    outputTensor = interpreter->output(0);
    if (inputTensor->type != kTfLiteFloat32 ||
        inputTensor->dims->size != 2 || inputTensor->dims->data[0] != 1 ||
        inputTensor->dims->data[1] != PD_N_FEATURES ||
        outputTensor->type != kTfLiteFloat32 ||
        outputTensor->dims->size != 2 || outputTensor->dims->data[0] != 1 ||
        outputTensor->dims->data[1] != 1) {
        Serial.printf("ERROR: expected float32 input [1,%d] and output [1,1]\n", PD_N_FEATURES);
        return false;
    }
    Serial.printf("# model_bytes=%u arena_used=%u input=float32[1,%d] output=float32[1,1]\n",
        g_model_data_len, static_cast<unsigned>(interpreter->arena_used_bytes()), PD_N_FEATURES);
    return true;
}

// same scaling as training
bool runModel(const float feat[PD_N_FEATURES], float &p) {
    for (int i = 0; i < PD_N_FEATURES; i++)
        inputTensor->data.f[i] = (feat[i] - PD_SCALER_MEAN[i]) / PD_SCALER_SCALE[i];
    if (interpreter->Invoke() != kTfLiteOk) return false;
    p = outputTensor->data.f[0];
    return isfinite(p);
}

// tasks
void inferenceTask(void *) {
    if (!initialiseModel()) fatalError("Model init failed");
    initTables();
    xTaskNotifyGive(reportTaskHandle);

    float pHist[P_AVG_STEPS] = {0};
    int pIdx = 0, pN = 0, below = 0;
    bool inPass = false;
    uint32_t passes = 0, seq = 0;
    float feat[PD_N_FEATURES];
    CsiPacket pkt;

    for (;;) {
        if (xQueueReceive(csiQueue, &pkt, portMAX_DELAY) != pdTRUE) continue;

#if STREAM_CSI
        char line[64 * 7 + 8];
        int n = snprintf(line, sizeof(line), "CSI");
        for (int i = 0; i < 64; i++)
            n += snprintf(line + n, sizeof(line) - n, ",%.1f", pkt.amps[i]);
        line[n++] = '\n';
        Serial.write(line, n);
#endif

        if (!addPacket(pkt.amps)) continue;

        const int64_t t0 = esp_timer_get_time();
        computeFeatures(feat);
        const int64_t t1 = esp_timer_get_time();
        float p;
        if (!runModel(feat, p)) fatalError("Invoke failed");
        const int64_t t2 = esp_timer_get_time();

        // count idle -> pass
        pHist[pIdx] = p;
        pIdx = (pIdx + 1) % P_AVG_STEPS;
        if (pN < P_AVG_STEPS) pN++;
        float pAvg = 0;
        for (int i = 0; i < pN; i++) pAvg += pHist[i];
        pAvg /= pN;

        if (!inPass) {
            if (pAvg >= P_ON) { inPass = true; passes++; below = 0; }
        } else if (pAvg < P_ON) {
            if (++below >= COOLDOWN_STEPS) inPass = false;
        } else {
            below = 0;
        }

        PassResult r{seq++, p, pAvg, inPass, passes,
                     static_cast<uint32_t>(t1 - t0), static_cast<uint32_t>(t2 - t1)};
        // skip if the queue is full
        xQueueSend(resultQueue, &r, 0);
    }
}

void drawStatus(const PassResult &r, uint32_t pps) {
    char line[32];
    Lab3::clearDisplay();
    Lab3::textLine(0, "WiFiSense Edge");
    snprintf(line, sizeof(line), "Passes: %lu", static_cast<unsigned long>(r.passes));
    Lab3::textLine(1, line);
    Lab3::textLine(2, r.inPass ? "State: PASS" : "State: idle");
    snprintf(line, sizeof(line), "p=%.2f avg=%.2f", r.p, r.pAvg);
    Lab3::textLine(3, line);
    snprintf(line, sizeof(line), pps ? "pkt/s %lu" : "pkt/s 0  NO CSI!", static_cast<unsigned long>(pps));
    Lab3::textLine(4, line);
    Lab3::sendDisplay();
}

void reportTask(void *) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);  // wait for the model
    Serial.println("PD,seq,p,p_avg,in_pass,passes,feature_us,invoke_us");
    PassResult r{};
    uint32_t pps = 0, lastStatus = millis();
    for (;;) {
        const bool got = xQueueReceive(resultQueue, &r, pdMS_TO_TICKS(250)) == pdTRUE;
        if (got) {
            Serial.printf("PD,%lu,%.3f,%.3f,%d,%lu,%lu,%lu\n",
                static_cast<unsigned long>(r.seq), r.p, r.pAvg, r.inPass ? 1 : 0,
                static_cast<unsigned long>(r.passes),
                static_cast<unsigned long>(r.featureUs), static_cast<unsigned long>(r.invokeUs));
        }
        if (millis() - lastStatus >= 1000) {
            lastStatus = millis();
            pps = csiCnt;
            csiCnt = 0;
            Serial.printf("# pkts/s %3lu | RSSI %4d dBm | core %d\n",
                static_cast<unsigned long>(pps), WiFi.RSSI(), xPortGetCoreID());
        }
        drawStatus(r, pps);
    }
}

void setup() {
    delay(3000);
    Lab3::initBoard();
    Lab3::initDisplay();
    Lab3::drawError("WiFiSense Edge", "Connecting Wi-Fi...");

    csiQueue = xQueueCreate(64, sizeof(CsiPacket));
    resultQueue = xQueueCreate(4, sizeof(PassResult));
    if (csiQueue == nullptr || resultQueue == nullptr) fatalError("Queue allocation failed");

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    if (!wifi_setup()) fatalError("WiFi failed. Reset to retry");

    if (xTaskCreatePinnedToCore(reportTask, "report", TASK_STACK_BYTES,
            nullptr, 1, &reportTaskHandle, REPORT_CORE) != pdPASS)
        fatalError("Report task creation failed");
    if (xTaskCreatePinnedToCore(inferenceTask, "inference", TASK_STACK_BYTES,
            nullptr, 1, &inferenceTaskHandle, INFERENCE_CORE) != pdPASS)
        fatalError("Inference task creation failed");

    wifi_csi_config_t cfg = {};
    cfg.lltf_en = true;
    cfg.htltf_en = true;
    cfg.stbc_htltf2_en = true;
    cfg.ltf_merge_en = true;

    esp_err_t err = esp_wifi_set_csi_config(&cfg);
    Serial.printf("CSI config: %s\n", esp_err_to_name(err));
    err = esp_wifi_set_csi_rx_cb(onCsi, nullptr);
    Serial.printf("CSI callback: %s\n", esp_err_to_name(err));
    err = esp_wifi_set_csi(true);
    Serial.printf("CSI enable: %s\n", esp_err_to_name(err));

    startPing();
}

void loop() {
    vTaskDelay(pdMS_TO_TICKS(1000));
}
