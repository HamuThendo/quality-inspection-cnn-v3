import struct
import zlib

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config import Settings
from api.main import create_app
from tests.conftest import encode


def send(client, path, data, name="x.jpg", kind="image/jpeg"):
    return client.post(path, files={"file": (name, data, kind)})


def png_header_claiming(width: int, height: int) -> bytes:
    body = b"IHDR" + struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = struct.pack(">I", 13) + body + struct.pack(">I", zlib.crc32(body))
    return b"\x89PNG\r\n\x1a\n" + chunk + struct.pack(">I", 1000) + b"IDAT" + b"0" * 1000


@pytest.mark.parametrize("path", ["/predict", "/predict/gradcam"])
@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"", 400),
        (b"plain text pretending to be a photo", 400),
        (encode(Image.new("L", (90, 90)), "JPEG")[:200], 400),
        (encode(Image.new("L", (90, 90)), "GIF"), 415),
        (b"0" * 250_000, 413),
        (png_header_claiming(60_000, 60_000), 413),
    ],
    ids=["empty", "text", "truncated", "gif", "too-many-bytes", "decompression-bomb"],
)
def test_bad_uploads_are_refused_cleanly(client, path, data, status):
    response = send(client, path, data)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["message"]
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_missing_file(client):
    response = client.post("/predict")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_manifest_cannot_probe_server_files(client, surface):
    files = {
        "manifest": ("m.csv", "filename\n/etc/passwd\n/no/such/file\n"),
        "files": ("a.png", encode(surface)),
    }
    rows = client.post("/predict/batch-csv?output=json", files=files).json()["results"]
    assert rows[0]["error"] == rows[1]["error"]


def test_oversized_request_body_is_refused_before_reading(client):
    response = client.post("/predict", content=b"", headers={"content-length": "99999999999"})
    assert response.status_code == 413


def test_cross_origin_access_is_off_by_default(client):
    response = client.get("/health", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in response.headers


def test_cross_origin_access_only_for_listed_sites(model_dir):
    app = create_app(Settings(model_dir=model_dir, allowed_origins=["https://ok.example"]))
    with TestClient(app) as client:
        allowed = client.get("/health", headers={"Origin": "https://ok.example"})
        other = client.get("/health", headers={"Origin": "https://bad.example"})
    assert allowed.headers["access-control-allow-origin"] == "https://ok.example"
    assert "access-control-allow-origin" not in other.headers


def test_unexpected_failure_hides_internals(client, surface, monkeypatch):
    def explode(_):
        raise RuntimeError("secret path /srv/model")

    monkeypatch.setattr(client.app.state.service, "inspect", explode)
    response = send(client, "/predict", encode(surface))
    assert response.status_code == 500
    assert "secret" not in response.text
