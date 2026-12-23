"""
backend/api/main.py
====================
FastAPI application entry point for the Tri-Domain Deepfake Detector API.

This is Stage 9A -- the foundation layer.
Only the /api/health endpoint is implemented in this stage.
Additional endpoints (analyze, history, metrics, etc.) will be added
in later stages.

HOW TO RUN
-----------
From the project root with the virtual environment activated:

  uvicorn backend.api.main:app --reload --port 8000

Then open http://localhost:8000/api/health in a browser or:

  curl http://localhost:8000/api/health

ENDPOINTS AVAILABLE IN STAGE 9A
---------------------------------
  GET /api/health        Basic health check

PLANNED ENDPOINTS (later stages)
----------------------------------
  POST /api/analyze             Analyse a single uploaded image
  POST /api/analyze/batch       Analyse multiple images
  GET  /api/history             Retrieve analysis history
  GET  /api/history/{id}        Retrieve one analysis record
  GET  /api/metrics             Model performance metrics
  GET  /api/robustness          Robustness evaluation results
  GET  /api/model-info          Information about the loaded model
"""

import datetime
import json
import logging
import os
import pathlib
import pickle
import tempfile
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.api.config import settings
from backend.api.database import create_all_tables, get_db_session
from backend.api.models import AnalysisRecord, AnalysisStatus, PredictionLabel

logger = logging.getLogger(__name__)


# ==============================================================================
# Lifespan: startup / shutdown
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.

    Runs at startup:
      - Creates all database tables (idempotent -- safe to call repeatedly)
      - Logs a startup message

    Runs at shutdown:
      - Logs a shutdown message
    """
    # ── Startup ───────────────────────────────────────────────────────────
    logger.info("Starting %s v%s ...", settings.app_name, settings.app_version)
    try:
        create_all_tables()
        logger.info("Database ready.")
    except Exception as exc:
        logger.error("Failed to initialise database: %s", exc)
        # Don't crash the server -- health endpoint can still respond

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    logger.info("%s shutting down.", settings.app_name)


# ==============================================================================
# FastAPI application
# ==============================================================================

app = FastAPI(
    title       = settings.app_name,
    version     = settings.app_version,
    description = (
        "REST API for the Tri-Domain Forensic Fusion Deepfake Detector.\n\n"
        "Uses Frequency-domain, BoVW-HOG, and Multi-CNN features fused via SVM."
    ),
    docs_url    = "/api/docs",
    redoc_url   = "/api/redoc",
    openapi_url = "/api/openapi.json",
    lifespan    = lifespan,
    debug       = settings.debug,
)

# ── CORS middleware ────────────────────────────────────────────────────────────
# Allows the (future) React frontend to call the API from a different port.
# In production this should be restricted to the actual frontend origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],    # tightened in a later stage
    allow_methods  = ["*"],
    allow_headers  = ["*"],
    allow_credentials = False,
)


# ==============================================================================
# Stage 9A endpoint: GET /api/health
# ==============================================================================

@app.get(
    "/api/health",
    summary="Health check",
    description=(
        "Returns a structured health response confirming the API is running "
        "and the database is reachable.  Does not perform any ML inference."
    ),
    tags=["health"],
)
def health_check() -> JSONResponse:
    """
    Health check endpoint.

    Returns
    -------
    JSON object:
      {
        "status":    "ok",
        "api":       "<app_name>",
        "version":   "<app_version>",
        "timestamp": "<ISO-8601 UTC datetime>"
      }

    This endpoint is designed to be called by load balancers, monitoring
    systems, and the frontend to confirm the API is alive.
    """
    return JSONResponse(
        status_code = 200,
        content = {
            "status":    "ok",
            "api":       settings.app_name,
            "version":   settings.app_version,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        },
    )


# ==============================================================================
# ML Inference Pipeline & Mockable Boundary
# ==============================================================================

_cached_pipeline = None


def get_pipeline():
    """
    Lazy-load and cache the TriDomainClassifier, BovwExtractor, and MultiCnnExtractor.
    """
    global _cached_pipeline
    if _cached_pipeline is None:
        model_path = pathlib.Path(__file__).resolve().parent.parent.parent / "models" / "fusion_classifier.pkl"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}. "
                "Train the model first using: python scripts/train.py --mode tri-domain"
            )

        from backend.ml.fusion_classifier import TriDomainClassifier
        from backend.ml.bovw_features import BovwExtractor
        from backend.ml.cnn_features import MultiCnnExtractor

        clf = TriDomainClassifier().load(model_path)
        bovw_ext = BovwExtractor().load_vocabulary()
        cnn_ext = MultiCnnExtractor()
        _cached_pipeline = (clf, bovw_ext, cnn_ext)

    return _cached_pipeline


def default_inference_runner(image_bytes: bytes, filename: str) -> dict:
    """
    Default production inference runner that feeds the uploaded image
    through preprocessing, feature extraction, and TriDomainClassifier.
    """
    model_path = pathlib.Path(__file__).resolve().parent.parent.parent / "models" / "fusion_classifier.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            "Model artifact not found: models/fusion_classifier.pkl. "
            "Train the model first using: python scripts/train.py --mode tri-domain"
        )

    ext = pathlib.Path(filename).suffix.lower() or ".jpg"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
            tmp_file.write(image_bytes)
            tmp_path = tmp_file.name

        from backend.ml.preprocessing import preprocess_image, preprocess_image_for_gray
        from backend.ml.frequency_features import extract_frequency_features
        import numpy as np

        rgb_res = preprocess_image(tmp_path)
        if not rgb_res.get("success"):
            return {
                "success": False,
                "error": rgb_res.get("error", "No face detected in the image."),
            }

        gray_res = preprocess_image_for_gray(tmp_path)
        if not gray_res.get("success"):
            return {
                "success": False,
                "error": gray_res.get("error", "Grayscale preprocessing failed."),
            }

        clf, bovw_ext, cnn_ext = get_pipeline()

        t0 = time.perf_counter()
        freq_vec = extract_frequency_features(gray_res["face"])
        bovw_vec = bovw_ext.extract(gray_res["face"])
        cnn_vec  = cnn_ext.extract(rgb_res["face"])

        freq_arr = np.asarray(freq_vec, dtype=np.float32).reshape(1, -1)
        bovw_arr = np.asarray(bovw_vec, dtype=np.float32).reshape(1, -1)
        cnn_arr  = np.asarray(cnn_vec, dtype=np.float32).reshape(1, -1)

        probs = clf.predict_proba(freq_arr, bovw_arr, cnn_arr)[0]
        # classes: 0 = real, 1 = fake
        pred_idx = int(np.argmax(probs))
        label = "fake" if pred_idx == 1 else "real"
        score = float(probs[pred_idx])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "success": True,
            "prediction_label": label,
            "prediction_score": round(score, 4),
            "inference_time_ms": round(elapsed_ms, 2),
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def get_inference_runner():
    """
    FastAPI dependency for the inference runner, allowing test overrides.
    """
    return default_inference_runner


def get_db():
    """
    FastAPI dependency that yields a database session for request handlers.
    Wraps get_db_session() so FastAPI does not treat session_factory as a query param.
    """
    yield from get_db_session()


# ==============================================================================
# Endpoint: POST /api/analyze
# ==============================================================================

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


@app.post(
    "/api/analyze",
    summary="Analyse uploaded image",
    description=(
        "Analyses a single uploaded face image for deepfake manipulation using "
        "the Tri-Domain Forensic Fusion pipeline (Frequency, BoVW-HOG, Multi-CNN)."
    ),
    tags=["analysis"],
)
async def analyze_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    inference_runner = Depends(get_inference_runner),
) -> JSONResponse:
    """
    Analyze a single image file for deepfake manipulation.

    Parameters
    ----------
    file : UploadFile
        Multipart image file upload.
    db : Session
        Database session.
    inference_runner : Callable
        Inference execution function (injected dependency).

    Returns
    -------
    JSONResponse with AnalysisRecord dict.
    """
    filename = file.filename or ""
    ext = pathlib.Path(filename).suffix.lower()

    if not ext or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    record = AnalysisRecord.create_pending(
        filename=filename,
        model_name="tri-domain",
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    try:
        result = inference_runner(contents, filename)
    except FileNotFoundError as exc:
        record.mark_failed(str(exc))
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        record.mark_failed(f"Inference error: {exc}")
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        ) from exc

    if result.get("success"):
        record.mark_completed(
            prediction_label=result["prediction_label"],
            prediction_score=result["prediction_score"],
            inference_time_ms=result.get("inference_time_ms", 0.0),
        )
    else:
        err = result.get("error", "Image analysis failed.")
        record.mark_failed(err)

    db.commit()
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=record.to_dict(),
    )


# ==============================================================================
# Endpoint: POST /api/analyze/batch
# ==============================================================================

@app.post(
    "/api/analyze/batch",
    summary="Analyse multiple uploaded images",
    description=(
        "Analyses multiple face images in batch for deepfake manipulation using "
        "the Tri-Domain Forensic Fusion pipeline. Creates an AnalysisRecord for each image."
    ),
    tags=["analysis"],
)
async def analyze_batch(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    inference_runner = Depends(get_inference_runner),
) -> JSONResponse:
    """
    Analyze multiple image files for deepfake manipulation in batch.

    Parameters
    ----------
    files : list[UploadFile]
        Multiple uploaded image files.
    db : Session
        Database session.
    inference_runner : Callable
        Inference execution function (injected dependency).

    Returns
    -------
    JSONResponse with total, successful, failed counts and list of record dicts.
    """
    if not files or len(files) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files uploaded.",
        )

    results = []
    for file in files:
        filename = file.filename or ""
        ext = pathlib.Path(filename).suffix.lower()

        record = AnalysisRecord.create_pending(
            filename=filename,
            model_name="tri-domain",
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        if not ext or ext not in ALLOWED_EXTENSIONS:
            record.mark_failed(
                f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
            )
            db.commit()
            results.append(record.to_dict())
            continue

        contents = await file.read()
        if len(contents) == 0:
            record.mark_failed("Uploaded file is empty.")
            db.commit()
            results.append(record.to_dict())
            continue

        try:
            result = inference_runner(contents, filename)
        except FileNotFoundError as exc:
            record.mark_failed(str(exc))
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            record.mark_failed(f"Inference error: {exc}")
            db.commit()
            results.append(record.to_dict())
            continue

        if result.get("success"):
            record.mark_completed(
                prediction_label=result["prediction_label"],
                prediction_score=result["prediction_score"],
                inference_time_ms=result.get("inference_time_ms", 0.0),
            )
        else:
            err = result.get("error", "Image analysis failed.")
            record.mark_failed(err)

        db.commit()
        results.append(record.to_dict())

    successful_count = sum(1 for r in results if r["status"] == AnalysisStatus.COMPLETED)
    failed_count = sum(1 for r in results if r["status"] == AnalysisStatus.FAILED)

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "total": len(results),
            "successful": successful_count,
            "failed": failed_count,
            "results": results,
        },
    )


# ==============================================================================
# Endpoint: GET /api/history
# ==============================================================================

@app.get(
    "/api/history",
    summary="Retrieve analysis history",
    description="Returns paginated analysis records with optional filtering by status and prediction label.",
    tags=["history"],
)
def get_history(
    limit: int = Query(default=20, ge=1, le=100, description="Maximum number of records to return"),
    offset: int = Query(default=0, ge=0, description="Number of records to skip"),
    status_filter: str | None = Query(default=None, alias="status", description="Filter by status"),
    prediction_label: str | None = Query(default=None, description="Filter by prediction label (real/fake)"),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """
    Retrieve past analysis records with pagination and filtering.
    """
    query = db.query(AnalysisRecord)

    if status_filter is not None:
        if status_filter not in AnalysisStatus.ALL:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status filter '{status_filter}'. Allowed: {sorted(AnalysisStatus.ALL)}",
            )
        query = query.filter(AnalysisRecord.status == status_filter)

    if prediction_label is not None:
        if prediction_label not in PredictionLabel.ALL:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid prediction_label filter '{prediction_label}'. Allowed: {sorted(PredictionLabel.ALL)}",
            )
        query = query.filter(AnalysisRecord.prediction_label == prediction_label)

    total = query.count()
    records = query.order_by(AnalysisRecord.id.desc()).offset(offset).limit(limit).all()

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "total": total,
            "limit": limit,
            "offset": offset,
            "records": [r.to_dict() for r in records],
        },
    )


# ==============================================================================
# Endpoint: GET /api/history/{record_id}
# ==============================================================================

@app.get(
    "/api/history/{record_id}",
    summary="Retrieve single analysis record",
    description="Returns the details of a single analysis record by ID.",
    tags=["history"],
)
def get_history_record(
    record_id: int,
    db: Session = Depends(get_db),
) -> JSONResponse:
    """
    Retrieve one specific analysis record by its primary key.
    """
    record = db.get(AnalysisRecord, record_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis record with ID {record_id} not found.",
        )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=record.to_dict(),
    )


# ==============================================================================
# Path Resolvers (Mockable for tests)
# ==============================================================================

def get_model_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent.parent / "models" / "fusion_classifier.pkl"


def get_eval_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent.parent / "results" / "evaluation"


def get_robustness_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent.parent / "results" / "robustness"


# ==============================================================================
# Endpoint: GET /api/model-info
# ==============================================================================

@app.get(
    "/api/model-info",
    summary="Retrieve model and architecture information",
    description=(
        "Returns information about the Tri-Domain deepfake detection architecture, "
        "feature dimensions, and whether the trained classifier artifact exists."
    ),
    tags=["telemetry"],
)
def get_model_info() -> JSONResponse:
    """
    Return model architecture details, feature dimensions, and trained model status.
    """
    model_path = get_model_path()
    is_trained = model_path.exists()
    trained_model_info = None

    if is_trained:
        try:
            with open(model_path, "rb") as f:
                payload = pickle.load(f)
            trained_model_info = {
                "saved_at": payload.get("saved_at"),
                "kernel": payload.get("kernel"),
                "C": payload.get("C"),
                "gamma": str(payload.get("gamma")),
                "normalisation": payload.get("normalisation"),
                "weights": {
                    "frequency": payload.get("weight_frequency"),
                    "bovw_hog": payload.get("weight_bovw"),
                    "cnn": payload.get("weight_cnn"),
                },
                "classes": [str(c) for c in payload.get("classes", [])] if payload.get("classes") is not None else ["real", "fake"],
                "calibrated": payload.get("calibrated_svm") is not None,
            }
        except Exception as exc:
            logger.warning("Failed to inspect model file %s: %s", model_path, exc)
            trained_model_info = {
                "error": f"Failed to read model artifact: {exc}"
            }

    from backend.ml.fusion_classifier import FREQ_DIM, BOVW_DIM, CNN_DIM, FUSED_DIM

    content = {
        "model_name": "Tri-Domain Forensic Fusion Deepfake Detector",
        "is_trained": is_trained,
        "model_artifact": model_path.name,
        "architecture": {
            "frequency_domain": {
                "dimension": FREQ_DIM,
                "description": "FFT magnitude spectrum + Discrete Wavelet Transform (DWT)",
            },
            "bovw_domain": {
                "dimension": BOVW_DIM,
                "vocabulary_size": 500,
                "hog_dimension": 26244,
                "description": "Bag of Visual Words with Histogram of Oriented Gradients",
            },
            "cnn_domain": {
                "dimension": CNN_DIM,
                "backbones": [
                    {"name": "ResNet-50", "dimension": 2048},
                    {"name": "MobileNet-V2", "dimension": 1280},
                    {"name": "ShuffleNet-V2", "dimension": 1024},
                ],
                "description": "Multi-CNN feature extraction from pretrained backbones",
            },
            "fused_dimension": FUSED_DIM,
            "normalisation": "l2",
            "fusion_strategy": "Independent per-domain normalisation with weighted concatenation",
            "classifier": "Support Vector Machine (SVC)",
        },
        "trained_model": trained_model_info,
    }

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=content,
    )


# ==============================================================================
# Endpoint: GET /api/metrics
# ==============================================================================

@app.get(
    "/api/metrics",
    summary="Retrieve evaluation and ablation metrics",
    description=(
        "Returns model performance metrics and ablation study results if available. "
        "Returns 'unavailable' status if evaluation has not yet been executed."
    ),
    tags=["telemetry"],
)
def get_metrics() -> JSONResponse:
    """
    Return model performance and ablation metrics from evaluation artifacts.
    """
    eval_dir = get_eval_dir()
    table_path = eval_dir / "ablation_comparison_table.json"
    exp_g_path = eval_dir / "experiment_G_all.json"

    if eval_dir.exists():
        ablation_table = None
        primary_metrics = None

        if table_path.exists():
            try:
                with open(table_path, "r", encoding="utf-8") as f:
                    ablation_table = json.load(f)
            except Exception as exc:
                logger.warning("Failed to read %s: %s", table_path, exc)

        if exp_g_path.exists():
            try:
                with open(exp_g_path, "r", encoding="utf-8") as f:
                    primary_metrics = json.load(f)
            except Exception as exc:
                logger.warning("Failed to read %s: %s", exp_g_path, exc)

        if primary_metrics is None:
            exp_files = sorted(eval_dir.glob("experiment_*.json"))
            if exp_files:
                try:
                    with open(exp_files[-1], "r", encoding="utf-8") as f:
                        primary_metrics = json.load(f)
                except Exception as exc:
                    logger.warning("Failed to read %s: %s", exp_files[-1], exc)

        if ablation_table is not None or primary_metrics is not None:
            metrics_data = primary_metrics.get("metrics") if primary_metrics else None
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "available",
                    "metrics": metrics_data,
                    "ablation": ablation_table or [],
                    "experiment": primary_metrics.get("experiment_name") if primary_metrics else None,
                    "timestamp": primary_metrics.get("timestamp") if primary_metrics else None,
                },
            )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "unavailable",
            "detail": "Evaluation metrics have not been generated yet. Run 'python scripts/evaluate.py --ablation' to produce evaluation artifacts.",
            "metrics": None,
            "ablation": [],
        },
    )


# ==============================================================================
# Endpoint: GET /api/robustness
# ==============================================================================

@app.get(
    "/api/robustness",
    summary="Retrieve robustness evaluation results",
    description=(
        "Returns corruption and perturbation test results if available. "
        "Returns 'unavailable' status if robustness evaluation has not yet been executed."
    ),
    tags=["telemetry"],
)
def get_robustness() -> JSONResponse:
    """
    Return robustness testing results from Stage 8C evaluation artifacts.
    """
    robustness_dir = get_robustness_dir()

    if robustness_dir.exists():
        json_files = sorted(robustness_dir.glob("robustness_*.json"), key=os.path.getmtime, reverse=True)
        if json_files:
            latest_file = json_files[0]
            try:
                with open(latest_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content={
                        "status": "available",
                        "report_file": latest_file.name,
                        "experiment_key": data.get("experiment_key"),
                        "experiment_label": data.get("experiment_label"),
                        "clean_metrics": data.get("clean_metrics"),
                        "perturbation_results": data.get("perturbation_results", []),
                        "timestamp": data.get("timestamp"),
                    },
                )
            except Exception as exc:
                logger.warning("Failed to read robustness file %s: %s", latest_file, exc)

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "unavailable",
            "detail": "Robustness evaluation results have not been generated yet. Run 'python scripts/robustness.py --all-perturbations'.",
            "clean_baseline": None,
            "perturbation_results": [],
        },
    )


# ==============================================================================
# Frontend Static Files Mount
# ==============================================================================

frontend_dir = pathlib.Path(__file__).resolve().parent.parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")



