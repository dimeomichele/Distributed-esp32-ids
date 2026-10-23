"""
Convert a .tflite file into a C/C++ header for TensorFlow Lite Micro.

Usage:
    python make_model_header.py \
        --input ml/split/split_edge.tflite \
        --output esp32/model_data.h
"""

import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--symbol", default="g_split_edge_model")
    args = parser.parse_args()

    with open(args.input, "rb") as f:
        data = f.read()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write("#pragma once\n")
        f.write("#include <cstdint>\n\n")
        f.write(f"alignas(16) const unsigned char {args.symbol}[] = {{\n")

        for i in range(0, len(data), 12):
            chunk = data[i:i + 12]
            values = ", ".join(f"0x{b:02x}" for b in chunk)
            f.write(f"    {values},\n")

        f.write("};\n\n")
        f.write(f"const unsigned int {args.symbol}_len = {len(data)};\n")

    print(f"Created {args.output} ({len(data)} bytes).")


if __name__ == "__main__":
    main()
