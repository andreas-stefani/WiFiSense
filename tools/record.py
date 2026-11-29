import serial, sys, os, csv, time
from datetime import datetime

PORT = "/dev/ttyACM0"
CLIP = 400  # packets per clip (~4 s)
COUNTDOWN = 2  # seconds
LABELS = {"1" : "idle", "2" : "walking", "3" : "sitting", "4" : "standing"}

ser = serial.Serial()
ser.port = PORT
ser.baudrate = 115200
ser.timeout = 1
ser.dtr = False  # otherwise the board resets
ser.rts = False
ser.open()

def record_clip():
    ser.reset_input_buffer()  # drop old lines
    ser.readline()
    rows = []
    last_data = time.time()
    while len(rows) < CLIP:
        line = ser.readline().decode(errors="ignore").strip()
        if time.time() - last_data > 5:
            raise RuntimeError("no CSI data for 5 s, check/reset the board")
        if not line.startswith("CSI,"):
            continue  # not a CSI line
        values = line.split(",")[1:]
        if len(values) != 64:
            continue  # broken line
        rows.append(values)
        last_data = time.time()
    return rows

while True:
    print("\nLabels:", ", ".join(f"{k}={v}" for k, v in LABELS.items()), "  q=quit")
    k = input("label> ").strip()
    if k == "q":
        break
    if k not in LABELS:
        continue
    label = LABELS[k]
    folder = f"data/{label}"
    os.makedirs(folder, exist_ok=True)
    n = len(os.listdir(folder))

    count = int(input(f"[{label}] {n} clips so far. How many to record? > ") or 0)
    for i in range(COUNTDOWN, 0, -1):
        print(f"{i}...")
        time.sleep(1)

    try:
        for c in range(count):
            print(f"GO! clip {c + 1}/{count}")
            t0 = time.time()
            rows = record_clip()
            fname = f"{folder}/{label}_{datetime.now():%Y%m%d_%H%M%S}.csv"
            with open(fname, "w", newline="") as f:
                csv.writer(f).writerows(rows)
            n += 1
            print(f"saved {fname}  ({len(rows)} pkts in {time.time() - t0:.1f}s)")
    except KeyboardInterrupt:
        print("\nstopped (the unfinished clip was not saved)")