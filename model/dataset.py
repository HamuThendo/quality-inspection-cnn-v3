"""Dataset validation and loading for data/{train,validation,test}/{good,defective}."""

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from model.cnn_model import PATCH
from model.config import CLASS_NAMES, SPLITS
from model.preprocessing import ImageError, decode_image, to_model_input

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DatasetError(RuntimeError):
    """The dataset cannot be used for a trustworthy training run."""


def list_split(root: Path, split: str) -> tuple[list[Path], np.ndarray]:
    paths: list[Path] = []
    labels: list[int] = []
    for label, name in enumerate(CLASS_NAMES):
        folder = root / split / name
        found = sorted(p for p in folder.glob("*") if p.suffix.lower() in EXTENSIONS)
        if not found:
            raise DatasetError(f"No images in {folder}")
        paths += found
        labels += [label] * len(found)
    return paths, np.array(labels, dtype=np.float32)


def validate_dataset(root: Path) -> dict:
    """Check every image decodes and that no image appears in two splits."""
    counts: dict[str, dict[str, int]] = {}
    seen: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    broken = []
    for split in SPLITS:
        paths, labels = list_split(root, split)
        counts[split] = {n: int((labels == i).sum()) for i, n in enumerate(CLASS_NAMES)}
        for path in paths:
            data = path.read_bytes()
            seen[hashlib.sha256(data).hexdigest()].append((split, path))
            try:
                decode_image(data)
            except ImageError as exc:
                broken.append(f"{path}: {exc}")
    if broken:
        raise DatasetError("Unreadable images:\n" + "\n".join(broken))
    leaks = [v for v in seen.values() if len({split for split, _ in v}) > 1]
    if leaks:
        raise DatasetError(f"{len(leaks)} identical images appear in more than one split.")
    duplicates = sum(len(v) - 1 for v in seen.values())
    return {"counts": counts, "duplicates_within_split": duplicates}


def load_split(root: Path, split: str, size: int) -> tuple[list[Path], np.ndarray, np.ndarray]:
    paths, labels = list_split(root, split)
    images = np.stack([to_model_input(decode_image(p.read_bytes()), size) for p in paths])
    return paths, images, labels


def load_patch_targets(paths: list[Path], root: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return which patches are defective, and which images we know that for.

    Good images need no mask: every patch is good. A defective image without a file in
    data/masks still trains the image score, but not the patch scores.
    """
    cells = size // PATCH
    targets = np.zeros((len(paths), cells, cells, 1), dtype=np.float32)
    known = np.ones(len(paths), dtype=np.float32)
    for i, path in enumerate(paths):
        if path.parent.name == CLASS_NAMES[0]:
            continue
        mask_path = root / "masks" / f"{path.stem}.png"
        if not mask_path.exists():
            known[i] = 0
            continue
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L")) > 127
        rows, cols = np.nonzero(mask)
        targets[i, rows * cells // mask.shape[0], cols * cells // mask.shape[1], 0] = 1
        known[i] = float(len(rows) > 0)
    return targets, known


def _augment(image, patches, label, known):
    """Random flips, crops and lighting, applied to the photo and its patch map together."""
    size = image.shape[0]
    cells = patches.shape[0]
    enlarged = tf.image.resize(patches, (size, size), "nearest")
    both = tf.concat([tf.cast(image, tf.float32), enlarged], axis=-1)
    both = tf.image.random_flip_up_down(tf.image.random_flip_left_right(both))
    crop = tf.cast(tf.random.uniform((), 0.8, 1.0) * size, tf.int32)
    cropped = tf.image.random_crop(both, (crop, crop, 4))
    # Without a mask we cannot tell whether the crop still shows the defect, so do not crop.
    both = cropped if known > 0 else both
    image = tf.image.resize(both[..., :3], (size, size))
    enlarged = tf.image.resize(both[..., 3:], (size, size), "nearest")
    patches = tf.nn.max_pool2d(enlarged[None], PATCH, PATCH, "VALID")[0]
    mean = tf.reduce_mean(image)
    image = (image - mean) * tf.random.uniform((), 0.7, 1.4) + mean
    image = tf.clip_by_value(image + tf.random.uniform((), -30.0, 30.0), 0.0, 255.0)
    image.set_shape((size, size, 3))
    patches.set_shape((cells, cells, 1))
    # A crop that no longer shows the defect is a good surface. These examples teach the
    # network to look at the defect instead of memorising which tile is the bad one.
    label = tf.reduce_max(patches) if known > 0 else label
    return image, patches, label, known


def training_stream(
    images: np.ndarray,
    patches: np.ndarray,
    labels: np.ndarray,
    known: np.ndarray,
    batch_size: int,
    seed: int,
) -> tf.data.Dataset:
    """Endless augmented batches with good and defective images in equal numbers."""
    by_class = []
    for value in (0, 1):
        rows = np.flatnonzero(labels == value)
        arrays = (images[rows], patches[rows], labels[rows], known[rows])
        stream = tf.data.Dataset.from_tensor_slices(arrays)
        by_class.append(stream.shuffle(len(rows), seed=seed + value).repeat())
    mixed = tf.data.Dataset.sample_from_datasets(by_class, [0.5, 0.5], seed=seed)
    # Parallel mapping would change the random numbers from run to run.
    return mixed.map(_augment).batch(batch_size, drop_remainder=True).prefetch(2)
