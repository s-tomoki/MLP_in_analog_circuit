"""学習済みの重み(npz)を、回路の抵抗値の表(CSV)に変換する。

例:
    python src/main.py --weights model_weights.npz --pixels 23,24,31 --out resistors_3in.csv
    python src/main.py --weights model_weights.npz --out resistors_all49.csv
"""

import argparse
import sys
from pathlib import Path

from table import build_table, write_csv
from weights import load_weights, parse_pixels


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert trained MLP weights into a table of resistor values."
    )
    parser.add_argument(
        "--weights", type=Path, required=True, help="Weights file (.npz) with layer_0_weights etc."
    )
    parser.add_argument(
        "--pixels",
        default=None,
        help="Comma-separated pixel indices to use, e.g. '23,24,31' (0..48, row-major). "
        "Weights of the other pixels are set to 0. Default: all 49 pixels.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output CSV file.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        pixels = parse_pixels(args.pixels)
        weights = load_weights(args.weights)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    rows = build_table(weights, pixels)
    try:
        write_csv(rows, args.out)
    except OSError as e:
        print(f"error: cannot write {args.out}: {e}", file=sys.stderr)
        return 2
    print(f"Wrote {len(rows)} rows ({len(pixels)} pixels) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
