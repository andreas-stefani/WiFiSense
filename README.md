# WiFiSense
**Andreas Stefani** - University of Cyprus, Department of Computer Science

## About
A Wi-Fi sensing project for the ESP32-S3 built in C++ and Python, developed as part of CS428.   
Covers CSI capture, feature extraction, and TinyML inference to count people walking through a Wi-Fi link.

A LILYGO T-Beam S3 Supreme pings a phone hotspot about 1.5 m away and reads the CSI (Channel State Information) of the replies. When someone crosses the line between them the signal changes, and a small neural network on the board adds one to the count on the OLED.

## How it works

1. **CSI:** about 100 packets/s, 64 subcarrier amplitudes each (52 carry signal)
2. **Clean up:** divide each packet by its mean, then a moving average over 5 packets
3. **Window:** last 100 packets (~1 s), a new window every 25 packets
4. **Features:** 52 RMS values + skewness, kurtosis, low and high band power = 56
5. **Model:** 56 → 20 → 10 → 1, float32 TFLite, 7.4 KB
6. **Counter:** average the last 3 predictions, count idle → pass, then wait for ~1 s of quiet

Inference runs on core 1 and the OLED and Serial output on core 0, connected with a FreeRTOS queue.

## Folders

| Path | What it is |
|---|---|
| `src/`, `include/` | firmware and the exported model |
| `tools/record.py` | records clips from the board |
| `tools/train.py` | trains, evaluates and exports the model |
| `tools/generated/` | output of `train.py` |
| `data/` | 80 idle and 50 walking clips, 400 packets each |
| `lib/`, `boards/` | libraries and board file from the labs |

## Running it

Create `src/secrets.h`:

```cpp
#pragma once
#define WIFI_SSID "your-hotspot"
#define WIFI_PASS "your-password"
```

The hotspot has to be on 2.4 GHz. Then build and upload with PlatformIO:

```bash
pio run -t upload
pio device monitor
```

## Recording and training

To record, set `STREAM_CSI` to 1 in `src/main.cpp`, upload, and run the recorder (the port is set at the top of the file):

```bash
python tools/record.py
```

To train (Python 3.11):

```bash
pip install -r tools/requirements.txt
python tools/train.py
cp tools/generated/model_data.cc src/
cp tools/generated/pass_detector_config.h include/
```

Set `STREAM_CSI` back to 0 and upload again.

## Results

| Test | Idle / pass windows | F1 |
|---|---|---|
| Random split by clip | 192 / 38 | 1.00 |
| Trained on me, tested on a friend | 192 / 108 | 1.00 |

These look better than they are. A walking window is only labelled as a pass when its motion is clearly above idle, and the unclear ones (402 of 600) are dropped, so the classes never overlap. A simple threshold, kNN and SVM also get 1.00.

## Limitations

- Waving a hand on the link counts as a pass
- Walking back and forth without stopping can merge two passes into one
- Trained in one room with one setup
- No walking direction

