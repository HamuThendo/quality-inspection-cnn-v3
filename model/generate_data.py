"""Synthetic product surfaces for demos and automated tests.

These images only exercise the software. A model trained on them has learned nothing
about real products, so never report results from them as inspection accuracy.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from model.config import CLASS_NAMES, SPLITS

DEFECTS = ("scratch", "spot", "crack", "stain")


@dataclass(frozen=True)
class SurfaceConfig:
    size: int = 320
    brightness: tuple[int, int] = (80, 150)
    lighting_gradient: float = 25.0  # grey levels of uneven light across the image
    texture: float = 8.0  # strength of the grinding lines
    noise: float = 4.0  # camera noise
    max_rotation: float = 4.0  # degrees of camera misalignment
    severity: tuple[float, float] = (0.4, 1.0)  # defect size and contrast


def make_good(rng: np.random.Generator, config: SurfaceConfig) -> Image.Image:
    size = config.size
    surface = np.full((size, size), rng.uniform(*config.brightness))
    surface += rng.normal(0, config.texture, size)  # one value per column: vertical lines
    ramp = np.linspace(-1, 1, size)
    angle = rng.uniform(0, 2 * np.pi)
    light = np.cos(angle) * ramp[None] + np.sin(angle) * ramp[:, None]
    surface += config.lighting_gradient * light + rng.normal(0, config.noise, (size, size))
    image = Image.fromarray(np.clip(surface, 0, 255).astype(np.uint8))
    tilt = rng.uniform(-config.max_rotation, config.max_rotation)
    image = image.rotate(tilt, Image.Resampling.BILINEAR, fillcolor=int(surface.mean()))
    return image.filter(ImageFilter.GaussianBlur(0.6))


def make_defective(rng: np.random.Generator, config: SurfaceConfig) -> tuple[Image.Image, str]:
    image = make_good(rng, config)
    size, severity = config.size, rng.uniform(*config.severity)
    kind = str(rng.choice(DEFECTS))
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    # Defects start in the middle 60% so that they are always visible.
    x, y = rng.uniform(0.2 * size, 0.8 * size, 2)
    if kind == "scratch":
        angle, length = rng.uniform(0, np.pi), size * 0.4 * severity
        dx, dy = np.cos(angle) * length / 2, np.sin(angle) * length / 2
        draw.line([x - dx, y - dy, x + dx, y + dy], fill=255, width=2 + int(3 * severity))
    elif kind == "crack":
        points = [(x, y)]
        for _ in range(8):
            px, py = points[-1]
            step = size * 0.06 * severity
            points.append((px + rng.uniform(-step, step), py + step))
        draw.line(points, fill=255, width=2 + int(2 * severity))
    else:
        radius = size * (0.04 if kind == "spot" else 0.14) * (0.5 + severity)
        draw.ellipse([x - radius, y - radius * 0.8, x + radius, y + radius * 0.8], fill=255)
    strength = (0.35 if kind == "stain" else 0.8) * (0.6 + 0.4 * severity)
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(0.8)), float) / 255 * strength
    pixels = np.asarray(image, float) * (1 - alpha) + 15 * alpha
    return Image.fromarray(pixels.astype(np.uint8)), kind


def generate_dataset(
    root: Path, per_class: dict[str, int], seed: int = 42, config: SurfaceConfig | None = None
) -> None:
    config = config or SurfaceConfig()
    rng = np.random.default_rng(seed)
    for split in SPLITS:
        for name in CLASS_NAMES:
            folder = root / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(per_class[split]):
                if name == "good":
                    make_good(rng, config).save(folder / f"synthetic_good_{i:04d}.png")
                else:
                    image, kind = make_defective(rng, config)
                    image.save(folder / f"synthetic_{kind}_{i:04d}.png")
    note = {
        "synthetic": True,
        "warning": "Generated images. Not evidence of performance on real products.",
        "seed": seed,
        "images_per_class": per_class,
        "surface": asdict(config),
    }
    (root / "SYNTHETIC.json").write_text(json.dumps(note, indent=2) + "\n")
