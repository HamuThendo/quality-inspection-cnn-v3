"""Fixtures. The tests use a small untrained network, so they need no data or downloads."""

import hashlib
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config import Settings
from api.main import create_app
from model.cnn_model import build_model
from model.config import TrainConfig
from model.generate_data import SurfaceConfig, make_good


def encode(image: Image.Image, fmt: str = "PNG", **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def surface() -> Image.Image:
    return make_good(np.random.default_rng(0), SurfaceConfig(size=160))


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("saved_model")
    path = folder / "quality_model.keras"
    build_model(TrainConfig(image_size=96), weights=None).save(path)
    metadata = {
        "model_version": "test",
        "class_names": ["good", "defective"],
        "image_size": 96,
        "threshold": 0.5,
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata))
    return folder


@pytest.fixture(scope="session")
def client(model_dir):
    settings = Settings(
        model_dir=model_dir, max_upload_bytes=200_000, max_pixels=1_000_000, max_batch=10
    )
    with TestClient(create_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def client_without_model(tmp_path_factory):
    settings = Settings(model_dir=tmp_path_factory.mktemp("empty"))
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def demo_client(tmp_path_factory):
    settings = Settings(mode="demo", model_dir=tmp_path_factory.mktemp("demo"))
    with TestClient(create_app(settings)) as test_client:
        yield test_client
