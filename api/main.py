"""FastAPI service for product quality inspection.

uvicorn api.main:app
"""

import base64
import csv
import io
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram
from prometheus_client import generate_latest as render_metrics
from starlette.exceptions import HTTPException

from api import schemas
from api.config import ROOT, Settings
from api.service import InspectionService, ModelUnavailableError
from model.preprocessing import ImageError, ImageTooLargeError, decode_image

API_VERSION = "3.0.0"
MAX_MANIFEST_BYTES = 1024 * 1024
GRADCAM_NOTE = (
    "The heatmap shows what influenced the model. It does not prove a defect is present there."
)
logger = logging.getLogger("quality_api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def configure_logging() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


async def read_limited(file: UploadFile, limit: int) -> bytes:
    """Read an upload in chunks and stop as soon as it passes the limit."""
    chunks, size = [], 0
    while chunk := await file.read(64 * 1024):
        size += len(chunk)
        if size > limit:
            raise ImageTooLargeError(f"The file is larger than {limit / 1024 / 1024:g} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


def safe_cell(value: object) -> object:
    """Stop a spreadsheet from running user-supplied text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging()
    service = InspectionService(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await run_in_threadpool(service.load)
        yield

    app = FastAPI(
        title="Product Quality Inspection API",
        version=API_VERSION,
        description="Classifies product photos as good or defective, with Grad-CAM explanations.",
        lifespan=lifespan,
        responses={
            code: {"model": schemas.ErrorResponse} for code in (400, 413, 415, 422, 500, 503)
        },
    )
    app.state.service = service
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.allowed_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    registry = CollectorRegistry()
    requests_total = Counter(
        "qi_requests_total", "HTTP requests", ["path", "status"], registry=registry
    )
    decisions_total = Counter(
        "qi_inspections_total", "Inspected images", ["quality_status"], registry=registry
    )
    latency = Histogram("qi_inference_seconds", "Inference time per call", registry=registry)

    def error(request: Request, status: int, code: str, message: str) -> JSONResponse:
        request_id = request.state.request_id
        body = {"error": {"code": code, "message": message, "request_id": request_id}}
        return JSONResponse(body, status_code=status)

    @app.middleware("http")
    async def track_request(request: Request, call_next):
        request.state.request_id = str(uuid.uuid4())
        started = time.perf_counter()
        length = request.headers.get("content-length", "0")
        body_limit = settings.max_batch * settings.max_upload_bytes + MAX_MANIFEST_BYTES
        if length.isdigit() and int(length) > body_limit:
            response = error(request, 413, "request_too_large", "The request body is too large.")
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception(
                    "unhandled error", extra={"fields": {"request_id": request.state.request_id}}
                )
                response = error(request, 500, "internal_error", "The inspection failed.")
        route = request.scope.get("route")
        path = getattr(route, "path", "other")
        requests_total.labels(path, response.status_code).inc()
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        logger.log(
            logging.WARNING if response.status_code >= 400 else logging.INFO,
            "request",
            extra={
                "fields": {
                    "request_id": request.state.request_id,
                    "method": request.method,
                    "path": path,
                    "status": response.status_code,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                    "model_version": service.version,
                }
            },
        )
        return response

    @app.exception_handler(ImageError)
    async def on_image_error(request: Request, exc: ImageError):
        return error(request, exc.status_code, exc.code, str(exc))

    @app.exception_handler(ModelUnavailableError)
    async def on_model_unavailable(request: Request, exc: ModelUnavailableError):
        return error(request, 503, "model_unavailable", str(exc))

    @app.exception_handler(RequestValidationError)
    async def on_invalid_request(request: Request, exc: RequestValidationError):
        problems = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in exc.errors())
        return error(request, 422, "invalid_request", problems)

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, exc: HTTPException):
        return error(request, exc.status_code, "http_error", str(exc.detail))

    def ensure_ready() -> None:
        if settings.mode == "model":
            service.require_model()

    async def read_image(file: UploadFile) -> Image.Image:
        # The client's declared type is ignored: only the decoded content counts.
        data = await read_limited(file, settings.max_upload_bytes)
        return await run_in_threadpool(decode_image, data, settings.max_pixels)

    def envelope(request: Request, started: float) -> dict:
        return {
            "request_id": request.state.request_id,
            "model_version": service.version,
            "inference_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "timestamp": datetime.now(UTC).isoformat(),
        }

    @app.get("/", tags=["System"])
    async def root() -> dict[str, str]:
        return {
            "name": "Product Quality Inspection API",
            "version": API_VERSION,
            "docs": "/docs",
            "dashboard": "/dashboard/",
        }

    @app.get("/health", response_model=schemas.HealthResponse, tags=["System"])
    async def health(response: Response):
        ready = service.inspector is not None
        status = "demo" if settings.mode == "demo" else "healthy" if ready else "degraded"
        if status == "degraded":
            response.status_code = 503
        return {
            "status": status,
            "mode": settings.mode,
            "model_loaded": ready,
            "api_version": API_VERSION,
            "detail": service.load_error,
        }

    @app.get("/metrics", tags=["System"], response_class=Response)
    async def metrics():
        return Response(render_metrics(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/model/info", response_model=schemas.ModelInfoResponse, tags=["Model"])
    async def model_info():
        metadata = service.require_model().metadata
        return {
            "mode": settings.mode,
            "model_version": metadata["model_version"],
            "architecture": metadata.get("architecture", "unknown"),
            "class_names": metadata["class_names"],
            "image_size": metadata["image_size"],
            "threshold": round(metadata["threshold"] * 100, 2),
            "dataset": metadata.get("dataset"),
            "test_metrics": metadata.get("test_metrics"),
        }

    @app.post("/predict", response_model=schemas.PredictionResponse, tags=["Inspection"])
    async def predict(request: Request, file: Annotated[UploadFile, File()]):
        """Inspect one image."""
        ensure_ready()
        image = await read_image(file)
        started = time.perf_counter()
        with latency.time():
            result = (await run_in_threadpool(service.inspect, [image]))[0]
        decisions_total.labels(result["quality_status"]).inc()
        return {**result, **envelope(request, started)}

    @app.post("/predict/gradcam", response_model=schemas.GradCamResponse, tags=["Inspection"])
    async def predict_gradcam(request: Request, file: Annotated[UploadFile, File()]):
        """Inspect one image and show which regions raised the defect score."""
        ensure_ready()
        image = await read_image(file)
        started = time.perf_counter()
        if settings.mode == "demo":
            note = "Demo mode: no heatmap, because no model ran."
            result = {**service.demo_result(), "note": note, "activation": None, "images": {}}
        else:
            result = await run_in_threadpool(explain, image)
        decisions_total.labels(result["quality_status"]).inc()
        return {**result, **envelope(request, started)}

    def explain(image: Image.Image) -> dict:
        prediction, heatmap, pictures = service.require_model().explain(image)
        encoded = {}
        for name, picture in pictures.items():
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            encoded[name] = base64.b64encode(buffer.getvalue()).decode()
        return {
            **service.describe(prediction),
            "note": GRADCAM_NOTE,
            "activation": {
                "mean": round(float(heatmap.mean()), 4),
                "strong_area_percent": round(float((heatmap > 0.5).mean() * 100), 2),
            },
            "images": encoded,
        }

    async def inspect_many(files: list[UploadFile]) -> list[dict]:
        """One unreadable file becomes an ERROR row; it never stops the batch."""
        results: list[dict] = []
        for start in range(0, len(files), 8):  # at most 8 decoded images in memory
            rows, images, positions = [], [], []
            for file in files[start : start + 8]:
                row = {"filename": file.filename or "unnamed"}
                try:
                    images.append(await read_image(file))
                    positions.append(len(rows))
                except ImageError as exc:
                    row |= {
                        "mode": settings.mode,
                        "quality_status": "ERROR",
                        "predicted_class": None,
                        "confidence": None,
                        "probabilities": None,
                        "threshold": None,
                        "error": str(exc),
                    }
                rows.append(row)
            if images:
                with latency.time():
                    outcomes = await run_in_threadpool(service.inspect, images)
                for position, outcome in zip(positions, outcomes, strict=True):
                    rows[position] |= outcome
            results += rows
        for row in results:
            decisions_total.labels(row["quality_status"]).inc()
        return results

    def check_batch_size(files: list[UploadFile]) -> None:
        if len(files) > settings.max_batch:
            raise HTTPException(400, f"Send at most {settings.max_batch} images per request.")

    def summarise(results: list[dict]) -> dict[str, int]:
        counts = dict.fromkeys(("PASS", "FAIL", "REVIEW", "DEMO", "ERROR"), 0)
        for row in results:
            counts[row["quality_status"]] += 1
        return {"total": len(results), **{k.lower(): v for k, v in counts.items()}}

    @app.post("/predict/batch", response_model=schemas.BatchResponse, tags=["Inspection"])
    async def predict_batch(request: Request, files: Annotated[list[UploadFile], File()]):
        """Inspect several images."""
        ensure_ready()
        check_batch_size(files)
        results = await inspect_many(files)
        return {
            "request_id": request.state.request_id,
            "model_version": service.version,
            "summary": summarise(results),
            "results": results,
        }

    @app.post("/predict/batch-csv", tags=["Inspection"], response_class=Response)
    async def predict_batch_csv(
        request: Request,
        manifest: Annotated[UploadFile, File(description="CSV with a 'filename' column")],
        files: Annotated[list[UploadFile], File(description="The images the CSV names")],
        output: Annotated[str, Query(pattern="^(csv|json)$")] = "csv",
    ):
        """Inspect the images named in a CSV and return it with the results added.

        Images are uploaded with the CSV. The server never opens a path from the CSV,
        so a manifest cannot be used to read or probe files on the server.
        """
        ensure_ready()
        check_batch_size(files)
        raw = await read_limited(manifest, MAX_MANIFEST_BYTES)
        try:
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
            entries = list(reader)
        except (UnicodeDecodeError, csv.Error) as exc:
            raise HTTPException(400, "The manifest is not a valid UTF-8 CSV file.") from exc
        columns = list(reader.fieldnames or [])
        if "filename" not in columns:
            raise HTTPException(400, "The manifest needs a 'filename' column.")
        names = [file.filename for file in files]
        if len(set(names)) != len(names):
            raise HTTPException(400, "Two uploaded images have the same name.")
        by_name = {row["filename"]: row for row in await inspect_many(files)}

        added = ["quality_status", "predicted_class", "confidence", "error"]
        rows = []
        for entry in entries:
            found = by_name.get(
                (entry["filename"] or "").strip(),
                {"quality_status": "ERROR", "error": "This image was not uploaded."},
            )
            row = {c: entry[c] for c in columns}
            rows.append(row | {c: found.get(c) for c in added})
        if output == "json":
            body = {
                "request_id": request.state.request_id,
                "model_version": service.version,
                "summary": summarise(rows),
                "results": rows,
            }
            return JSONResponse(body)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(dict.fromkeys(columns + added)))
        writer.writeheader()
        writer.writerows({k: safe_cell(v) for k, v in row.items()} for row in rows)
        return Response(
            buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="inspection_results.csv"'},
        )

    dashboard: Path = ROOT / "dashboard"

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard_redirect():
        return RedirectResponse("/dashboard/")

    app.mount("/dashboard", StaticFiles(directory=dashboard, html=True), name="dashboard")
    return app


app = create_app()
