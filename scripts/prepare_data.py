"""Split the public Magnetic Tile Defect dataset by physical tile.

    git clone --depth 1 https://github.com/abin24/Magnetic-tile-defect-datasets. raw/magnetic-tile
    python -m scripts.prepare_data --source raw/magnetic-tile

Each tile was photographed about six times under different exposures, and some tiles were
photographed again later. A random split would put the same tile in training and test and
inflate the score, so whole tiles are assigned to one split.
"""

import argparse
import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from model.config import CLASS_NAMES, SPLITS

# The dataset has no tile id, so tiles are inferred: frame numbers of one shooting session
# are close together, and re-shoots are near-identical images.
FRAME_GAP = 200
SAME_TILE_CORRELATION = 0.98
SHARES = (0.6, 0.2, 0.2)


def fingerprint(path: Path) -> tuple[np.ndarray, float]:
    with Image.open(path) as image:
        small = np.asarray(image.convert("L").resize((32, 32)), dtype=float)
        aspect = image.width / image.height
    small = small - small.mean()
    return (small / (small.std() + 1e-6)).ravel() / 32, aspect


def infer_tiles(paths: list[Path]) -> list[int]:
    frames = [int(re.search(r"_num_(\d+)", p.stem).group(1)) for p in paths]
    prints, aspects = zip(*(fingerprint(p) for p in paths), strict=True)
    parent = list(range(len(paths)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(paths)), key=lambda i: frames[i])
    for a, b in pairwise(order):
        if frames[b] - frames[a] <= FRAME_GAP:
            parent[find(a)] = find(b)
    similarity = np.triu(np.array(prints) @ np.array(prints).T, k=1)
    for i, j in zip(*np.where(similarity > SAME_TILE_CORRELATION), strict=True):
        if abs(aspects[i] / aspects[j] - 1) < 0.06:
            parent[find(i)] = find(j)
    return [find(i) for i in range(len(paths))]


def assign_splits(tiles: list[int], defects: list[str], seed: int) -> dict[int, str]:
    """Assign whole tiles to splits, stratified by each tile's most common defect type."""
    members = defaultdict(list)
    for tile, defect in zip(tiles, defects, strict=True):
        members[tile].append(defect)
    strata = defaultdict(list)
    for tile, found in members.items():
        bad = [d for d in found if d != "Free"]
        strata[Counter(bad or found).most_common(1)[0][0]].append(tile)
    rng = random.Random(seed)
    result = {}
    for defect in sorted(strata):
        group = sorted(strata[defect])
        rng.shuffle(group)
        # Largest tiles first, each into the split furthest below its share of images.
        group.sort(key=lambda t: -len(members[t]))
        total = sum(len(members[t]) for t in group)
        filled = [0, 0, 0]
        for tile in group:
            k = max(range(3), key=lambda s: SHARES[s] - filled[s] / total)
            filled[k] += len(members[tile])
            result[tile] = SPLITS[k]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = sorted(args.source.glob("MT_*/Imgs/*.jpg"))
    if not paths:
        raise SystemExit(f"No MT_*/Imgs/*.jpg files under {args.source}")
    defects = [p.parts[-3].removeprefix("MT_") for p in paths]
    tiles = infer_tiles(paths)
    splits = assign_splits(tiles, defects, args.seed)
    tile_ids = {t: f"tile_{i:03d}" for i, t in enumerate(dict.fromkeys(tiles))}

    for split in SPLITS:
        shutil.rmtree(args.output / split, ignore_errors=True)
        for name in CLASS_NAMES:
            (args.output / split / name).mkdir(parents=True)
    table = defaultdict(Counter)
    with (args.output / "manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "split", "class", "defect_type", "tile_id"])
        for path, defect, tile in zip(paths, defects, tiles, strict=True):
            split, name = splits[tile], CLASS_NAMES[defect != "Free"]
            target = args.output / split / name / f"{defect}_{path.name}"
            shutil.copyfile(path, target)
            mask = path.with_suffix(".png")
            if defect != "Free" and mask.exists():
                (args.output / "masks").mkdir(exist_ok=True)
                shutil.copyfile(mask, args.output / "masks" / f"{target.stem}.png")
            relative = target.relative_to(args.output).as_posix()
            writer.writerow([relative, split, name, defect, tile_ids[tile]])
            table[split][defect] += 1
    for split in SPLITS:
        n_tiles = sum(s == split for s in splits.values())
        print(f"{split:<11}{sum(table[split].values()):>5} images {n_tiles:>4} tiles  ", end="")
        print(dict(table[split]))


if __name__ == "__main__":
    main()
