"""Portable alternative to xxd. Uses only Python's standard library."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
data = args.input.read_bytes()
if len(data) < 8 or data[4:8] != b"TFL3":
    raise SystemExit("Input is not a TensorFlow Lite FlatBuffer (TFL3 missing).")
lines = ['#include "model_data.h"', '',
         'alignas(16) const unsigned char g_model_data[] = {']
for i in range(0, len(data), 12):
    lines.append("    " + ", ".join(f"0x{x:02x}" for x in data[i:i+12]) + ",")
lines += ['};', f'const unsigned int g_model_data_len = {len(data)};', '']
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {args.output} from {len(data)} model bytes")
