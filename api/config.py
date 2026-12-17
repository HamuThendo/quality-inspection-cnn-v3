"""Runtime settings, read from QI_* environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # "model" serves real predictions only. "demo" serves labelled placeholders.
    mode: str = "model"
    model_dir: Path = ROOT / "saved_model"
    allowed_origins: list[str] = field(default_factory=list)
    max_upload_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_batch: int = 32

    def __post_init__(self):
        if self.mode not in {"model", "demo"}:
            raise ValueError(f"QI_MODE must be 'model' or 'demo', not {self.mode!r}")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        origins = env.get("QI_ALLOWED_ORIGINS", "")
        return cls(
            mode=env.get("QI_MODE", "model"),
            model_dir=Path(env.get("QI_MODEL_DIR", ROOT / "saved_model")).resolve(),
            allowed_origins=[o.strip() for o in origins.split(",") if o.strip()],
            max_upload_bytes=int(float(env.get("QI_MAX_UPLOAD_MB", "10")) * 1024 * 1024),
            max_pixels=int(env.get("QI_MAX_PIXELS", "40000000")),
            max_batch=int(env.get("QI_MAX_BATCH", "32")),
        )
