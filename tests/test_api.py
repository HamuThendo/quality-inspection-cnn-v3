import base64
import csv
import io
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from tests.conftest import encode


def post(client, path, data, name="part.png"):
    return client.post(path, files={"file": (name, data)})


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_model_info_matches_metadata(client):
    info = client.get("/model/info").json()
    assert info["model_version"] == "test"
    assert info["image_size"] == 96
    assert info["threshold"] == 50


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "BMP"])
def test_predict_accepts_supported_formats(client, surface, fmt):
    response = post(client, "/predict", encode(surface, fmt))
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "model"
    assert body["quality_status"] in {"PASS", "FAIL"}
    assert sum(body["probabilities"].values()) == pytest.approx(100, abs=0.02)
    failed = body["probabilities"]["defective"] >= body["threshold"]
    assert (body["quality_status"] == "FAIL") == failed
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_same_image_gives_same_answer(client, surface):
    data = encode(surface)
    scores = [post(client, "/predict", data).json()["probabilities"] for _ in range(3)]
    assert scores[0] == scores[1] == scores[2]


def test_gradcam_returns_images_and_agrees_with_predict(client, surface):
    data = encode(surface)
    body = post(client, "/predict/gradcam", data).json()
    assert set(body["images"]) == {"original", "heatmap", "overlay", "comparison"}
    sizes = {k: Image.open(io.BytesIO(base64.b64decode(v))).size for k, v in body["images"].items()}
    assert sizes["overlay"] == sizes["original"] == surface.size
    plain = post(client, "/predict", data).json()
    defective = body["probabilities"]["defective"]
    assert defective == pytest.approx(plain["probabilities"]["defective"], abs=0.02)


def test_colour_photo_is_sent_to_review_not_passed(client):
    body = post(client, "/predict", encode(Image.new("RGB", (200, 200), (220, 40, 40)))).json()
    assert body["quality_status"] == "REVIEW"
    assert body["warnings"]


def test_batch_keeps_order_and_survives_a_bad_file(client, surface):
    good = encode(surface)
    files = [("files", (f"{i}.png", good)) for i in range(9)]
    files.insert(1, ("files", ("broken.png", b"not an image")))
    body = client.post("/predict/batch", files=files).json()
    assert body["summary"]["total"] == 10
    assert body["summary"]["error"] == 1
    assert [r["filename"] for r in body["results"]] == [f[1][0] for f in files]
    assert body["results"][1]["quality_status"] == "ERROR"


def test_batch_limit(client, surface):
    files = [("files", (f"{i}.png", encode(surface))) for i in range(11)]
    assert client.post("/predict/batch", files=files).status_code == 400


def test_csv_manifest_keeps_columns_and_reports_missing_images(client, surface):
    files = {
        "manifest": ("m.csv", "filename,batch\na.png,=1+1\nmissing.png,B2\n"),
        "files": ("a.png", encode(surface)),
    }
    response = client.post("/predict/batch-csv", files=files)
    assert response.status_code == 200
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert rows[0]["batch"] == "'=1+1"  # neutralised spreadsheet formula
    assert rows[0]["quality_status"] in {"PASS", "FAIL"}
    assert rows[1]["quality_status"] == "ERROR"


def test_csv_without_filename_column(client, surface):
    files = {"manifest": ("m.csv", "path\na.png\n"), "files": ("a.png", encode(surface))}
    assert client.post("/predict/batch-csv", files=files).status_code == 400


def test_concurrent_requests(client, surface):
    data = encode(surface)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: post(client, "/predict", data), range(24)))
    assert {r.status_code for r in results} == {200}
    assert len({r.json()["probabilities"]["defective"] for r in results}) == 1
    assert len({r.json()["request_id"] for r in results}) == 24


def test_metrics_count_inspections(client, surface):
    post(client, "/predict", encode(surface))
    text = client.get("/metrics").text
    assert "qi_inspections_total" in text
    assert 'path="/predict"' in text


def test_dashboard_is_served(client):
    page = client.get("/dashboard/")
    assert page.status_code == 200
    assert "Product quality inspection" in page.text
    assert client.get("/dashboard/js/app.js").status_code == 200


@pytest.mark.parametrize("path", ["/predict", "/predict/gradcam"])
def test_missing_model_refuses_to_inspect(client_without_model, surface, path):
    response = post(client_without_model, path, encode(surface))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_missing_model_is_not_healthy(client_without_model):
    response = client_without_model.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


@pytest.mark.parametrize("path", ["/predict", "/predict/gradcam"])
def test_demo_mode_never_passes_or_fails_a_product(demo_client, surface, path):
    body = post(demo_client, path, encode(surface)).json()
    assert body["quality_status"] == "DEMO"
    assert body["predicted_class"] is None
    assert body["probabilities"] is None
