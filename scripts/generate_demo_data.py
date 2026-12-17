"""Generate a synthetic dataset for trying the pipeline without real photos.

python -m scripts.generate_demo_data --output data_demo --count 100
"""

import argparse
from pathlib import Path

from model.generate_data import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data_demo"))
    parser.add_argument("--count", type=int, default=100, help="training images per class")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.output / "manifest.csv").exists():
        raise SystemExit(f"{args.output} holds a real dataset. Choose another --output folder.")
    held_out = max(args.count // 4, 1)
    sizes = {"train": args.count, "validation": held_out, "test": held_out}
    generate_dataset(args.output, sizes, args.seed)
    print(f"Synthetic dataset written to {args.output}")


if __name__ == "__main__":
    main()
