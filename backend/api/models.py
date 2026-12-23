"""
backend/api/models.py
======================
SQLAlchemy ORM models (database table definitions) for the FastAPI backend.

TABLES
-------
  analysis_records    -- one row per image analysis request

ANALYSIS RECORD FIELDS
------------------------
  id                  INTEGER  PRIMARY KEY  autoincrement
  filename            TEXT     NOT NULL     original upload filename
  prediction_label    TEXT                  "real" | "fake" | null (if not yet run)
  prediction_score    REAL                  confidence score 0.0-1.0 (nullable)
  model_name          TEXT                  e.g. "G_all" or "freq_only"
  status              TEXT     NOT NULL     "pending"|"processing"|"completed"|"failed"
  error_message       TEXT                  populated when status="failed"
  inference_time_ms   REAL                  milliseconds for the prediction call
  created_at          TEXT     NOT NULL     ISO-8601 UTC timestamp
  updated_at          TEXT     NOT NULL     ISO-8601 UTC timestamp

All text fields use TEXT (SQLite) rather than VARCHAR(n) to avoid
length constraints that are irrelevant in SQLite.

Timestamps are stored as ISO-8601 TEXT strings (e.g. "2024-01-15T10:30:00")
for maximum portability across database backends and JSON serialisation.

WHY NOT STORE FAKE PREDICTIONS?
---------------------------------
prediction_label and prediction_score are nullable.  They are populated ONLY
when a real model inference has been performed and a genuine prediction exists.
The API layer is responsible for never writing fabricated values here.
"""

import datetime

from sqlalchemy import Column, Float, Integer, String, Text
from sqlalchemy.orm import validates

from backend.api.database import Base


# ── Status constants ──────────────────────────────────────────────────────────
class AnalysisStatus:
    """Allowed values for AnalysisRecord.status."""
    PENDING    = "pending"
    PROCESSING = "processing"
    COMPLETED  = "completed"
    FAILED     = "failed"

    ALL = {PENDING, PROCESSING, COMPLETED, FAILED}


# ── Prediction label constants ────────────────────────────────────────────────
class PredictionLabel:
    """Allowed values for AnalysisRecord.prediction_label."""
    REAL = "real"
    FAKE = "fake"

    ALL = {REAL, FAKE}


# ==============================================================================
# AnalysisRecord ORM model
# ==============================================================================

class AnalysisRecord(Base):
    """
    Represents one image analysis request in the database.

    Each row corresponds to a single image that was (or is being)
    analysed for deepfake content.

    The record is created when an analysis request arrives (status=pending)
    and updated as the pipeline progresses.  prediction_label and
    prediction_score are set ONLY when real inference has completed.
    """

    __tablename__ = "analysis_records"

    # ── Primary key ───────────────────────────────────────────────────────
    id = Column(Integer, primary_key=True, autoincrement=True, nullable=False)

    # ── Input metadata ────────────────────────────────────────────────────
    filename = Column(
        Text,
        nullable=False,
        comment="Original filename of the uploaded image.",
    )

    # ── Prediction results (nullable -- only set after real inference) ────
    prediction_label = Column(
        String(10),
        nullable=True,
        default=None,
        comment="'real' or 'fake'.  NULL until inference completes.",
    )
    prediction_score = Column(
        Float,
        nullable=True,
        default=None,
        comment=(
            "Confidence score in [0.0, 1.0] for the predicted label.  "
            "NULL until inference completes.  Never fabricated."
        ),
    )

    # ── Model information ─────────────────────────────────────────────────
    model_name = Column(
        Text,
        nullable=True,
        default=None,
        comment="Experiment or model identifier, e.g. 'G_all' or 'A_freq'.",
    )

    # ── Pipeline status ───────────────────────────────────────────────────
    status = Column(
        String(20),
        nullable=False,
        default=AnalysisStatus.PENDING,
        comment=(
            "Pipeline status: "
            "'pending' | 'processing' | 'completed' | 'failed'."
        ),
    )
    error_message = Column(
        Text,
        nullable=True,
        default=None,
        comment="Error description when status='failed'.  NULL otherwise.",
    )

    # ── Timing ────────────────────────────────────────────────────────────
    inference_time_ms = Column(
        Float,
        nullable=True,
        default=None,
        comment="Wall-clock inference time in milliseconds.",
    )

    # ── Timestamps ────────────────────────────────────────────────────────
    created_at = Column(
        Text,
        nullable=False,
        comment="ISO-8601 UTC datetime when this record was created.",
    )
    updated_at = Column(
        Text,
        nullable=False,
        comment="ISO-8601 UTC datetime when this record was last updated.",
    )

    # ──────────────────────────────────────────────────────────────────────
    # Validators
    # ──────────────────────────────────────────────────────────────────────

    @validates("status")
    def validate_status(self, key: str, value: str) -> str:
        """Reject unknown status values before they reach the database."""
        if value not in AnalysisStatus.ALL:
            raise ValueError(
                f"Invalid status '{value}'. "
                f"Allowed: {sorted(AnalysisStatus.ALL)}"
            )
        return value

    @validates("prediction_label")
    def validate_prediction_label(self, key: str, value) -> str | None:
        """Accept None (not yet predicted) or a valid label string."""
        if value is None:
            return None
        if value not in PredictionLabel.ALL:
            raise ValueError(
                f"Invalid prediction_label '{value}'. "
                f"Allowed: {sorted(PredictionLabel.ALL)}"
            )
        return value

    @validates("prediction_score")
    def validate_prediction_score(self, key: str, value) -> float | None:
        """Prediction score must be in [0.0, 1.0] when provided."""
        if value is None:
            return None
        value = float(value)
        if not (0.0 <= value <= 1.0):
            raise ValueError(
                f"prediction_score must be in [0.0, 1.0], got {value}."
            )
        return value

    # ──────────────────────────────────────────────────────────────────────
    # Class method helpers
    # ──────────────────────────────────────────────────────────────────────

    @classmethod
    def create_pending(cls, filename: str,
                       model_name: str | None = None) -> "AnalysisRecord":
        """
        Factory method: create a new record in pending state.

        Parameters
        ----------
        filename   : original filename of the image
        model_name : which model/experiment will process it (optional)

        Returns
        -------
        AnalysisRecord instance (not yet added to a session)
        """
        now = datetime.datetime.utcnow().isoformat()
        return cls(
            filename         = filename,
            model_name       = model_name,
            status           = AnalysisStatus.PENDING,
            prediction_label = None,
            prediction_score = None,
            error_message    = None,
            inference_time_ms= None,
            created_at       = now,
            updated_at       = now,
        )

    def mark_completed(
        self,
        prediction_label: str,
        prediction_score: float,
        inference_time_ms: float,
    ) -> None:
        """
        Update this record after successful inference.

        Parameters
        ----------
        prediction_label  : "real" or "fake"
        prediction_score  : confidence score in [0.0, 1.0]
        inference_time_ms : wall-clock time in milliseconds
        """
        self.prediction_label  = prediction_label
        self.prediction_score  = prediction_score
        self.inference_time_ms = inference_time_ms
        self.status            = AnalysisStatus.COMPLETED
        self.updated_at        = datetime.datetime.utcnow().isoformat()

    def mark_failed(self, error_message: str) -> None:
        """Update this record when inference fails."""
        self.status        = AnalysisStatus.FAILED
        self.error_message = error_message
        self.updated_at    = datetime.datetime.utcnow().isoformat()

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict of all fields."""
        return {
            "id":                self.id,
            "filename":          self.filename,
            "prediction_label":  self.prediction_label,
            "prediction_score":  self.prediction_score,
            "model_name":        self.model_name,
            "status":            self.status,
            "error_message":     self.error_message,
            "inference_time_ms": self.inference_time_ms,
            "created_at":        self.created_at,
            "updated_at":        self.updated_at,
        }

    def __repr__(self) -> str:
        return (
            f"AnalysisRecord(id={self.id}, filename={self.filename!r}, "
            f"status={self.status!r}, label={self.prediction_label!r})"
        )
