import os
"""
backend/ml/fusion_classifier.py
================================
Tri-Domain Feature Fusion + SVM Classifier for the
Tri-Domain Forensic Fusion Deepfake Detector.

ARCHITECTURE OVERVIEW
──────────────────────
This module implements the final two stages of the detection pipeline:

  Frequency features (117-d)  ──┐
                                 ├─→ Independent per-domain normalisation
  BoVW-HOG features (26744-d) ──┤    and weighting
                                 ├─→ Weighted concatenation → (31213-d)
  CNN features (4352-d)       ──┘
                                 └─→ SVM (rbf/linear/poly) → Real / Deepfake

KEY DESIGN DECISIONS
─────────────────────
1. Each domain is normalised **independently**, not as a single combined vector.
   This prevents any one domain from dominating purely due to its larger
   dimensionality.

2. Weights are applied after normalisation by scalar multiplication.
   weight=1.0 means equal contribution. weight=2.0 doubles that domain's
   influence on the SVM decision boundary.

3. Concatenation order is fixed and documented:
   [freq | bovw_hog | cnn]  positions [0:117 | 117:26861 | 26861:31213]

4. The SVM is trained with probability=True so that predict_proba() returns
   calibrated probability estimates (via Platt scaling internally in sklearn).

5. Everything needed for inference is persisted in one pickle file:
   - three fitted scalers (one per domain)
   - fusion weights
   - normalisation method name
   - fitted SVM model
   - metadata (feature dims, classes, kernel, date)

INPUT CONTRACT (extract_features / fit / predict)
──────────────────────────────────────────────────
Each sample is a dict produced by extract_features():
  {
    "frequency": np.ndarray  shape (117,),    float32
    "bovw_hog":  np.ndarray  shape (26744,),  float32
    "cnn":       np.ndarray  shape (4352,),   float32
  }
Or equivalently, three separate numpy arrays can be passed directly to
fuse_features() and then to fit() / predict().

USAGE EXAMPLE
─────────────
  from backend.ml.fusion_classifier import TriDomainClassifier

  clf = TriDomainClassifier()

  # ── Training ──
  # (freq_list, bovw_list, cnn_list are lists of per-image feature arrays)
  clf.fit(freq_list, bovw_list, cnn_list, labels)   # labels: 0=real, 1=fake
  clf.save()

  # ── Inference ──
  clf2 = TriDomainClassifier()
  clf2.load()
  pred   = clf2.predict([freq_vec], [bovw_vec], [cnn_vec])         # [0] or [1]
  proba  = clf2.predict_proba([freq_vec], [bovw_vec], [cnn_vec])   # [[p_real, p_fake]]
  scores = clf2.decision_function([freq_vec], [bovw_vec], [cnn_vec])

FEATURE VECTOR DIMENSIONS
──────────────────────────
  Frequency domain : 117
  BoVW-HOG domain  : 26744   (vocab=500 + HOG=26244)
  CNN domain       : 4352    (ResNet50=2048 + MobileNetV2=1280 + ShuffleNetV2=1024)
  Fused total      : 31213

  Fused layout:
    [    0 :   117]  frequency features
    [  117 : 26861]  bovw_hog features
    [26861 : 31213]  cnn features
"""

import logging
import pathlib
import pickle
import datetime

import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    normalize as sk_normalize,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

def _load_config() -> dict:
    this_file    = pathlib.Path(__file__).resolve()
    project_root = this_file.parent.parent.parent
    config_path  = project_root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


_CFG  = _load_config()
_FCFG = _CFG["fusion"]
_SCFG = _CFG["svm"]

# Project root (used for resolving relative model paths).
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# ── Known domain dimensions ────────────────────────────────────────────────
FREQ_DIM    : int = 125
BOVW_DIM    : int = 26744
CNN_DIM     : int = 4352
FUSED_DIM   : int = FREQ_DIM + BOVW_DIM + CNN_DIM   # 31213

# Slice boundaries in the fused vector (used by tests and documentation).
FREQ_SLICE  = slice(0,           FREQ_DIM)                    # [0:117]
BOVW_SLICE  = slice(FREQ_DIM,    FREQ_DIM + BOVW_DIM)         # [117:26861]
CNN_SLICE   = slice(FREQ_DIM + BOVW_DIM, FUSED_DIM)           # [26861:31213]

# ── Valid values for kernel and normalisation ──────────────────────────────
_VALID_KERNELS = {"rbf", "linear", "poly"}
_VALID_NORMS   = {"l2", "minmax", "standard", "none"}

# ── Default fusion model path ─────────────────────────────────────────────
_DEFAULT_FUSION_PATH = _PROJECT_ROOT / _FCFG.get(
    "fusion_model_path", "models/fusion_classifier.pkl"
)


# ══════════════════════════════════════════════════════════════════════════════
# Domain Normaliser
# ══════════════════════════════════════════════════════════════════════════════

class DomainScaler:
    """
    Per-domain normaliser that wraps sklearn scalers and L2 normalisation
    behind a unified fit/transform interface.

    Supported methods:
      "l2"       → divide each vector by its L2 norm (no fitting needed)
      "standard" → zero-mean, unit-variance  (StandardScaler)
      "minmax"   → scale to [0, 1]           (MinMaxScaler)
      "none"     → pass through unchanged

    Why per-domain normalisation?
    ─────────────────────────────
    The three feature domains have vastly different scales and dimensions:
      - Frequency features (117-d): small floats, energy values
      - BoVW-HOG features (26744-d): already L2-normalised histograms
      - CNN embeddings (4352-d):    already L2-normalised activations

    Normalising each domain independently prevents the high-dimensional
    BoVW-HOG domain (26744 dims) from numerically dominating the SVM
    purely due to its larger vector size.
    """

    def __init__(self, method: str = "l2", domain_name: str = "unknown"):
        if method not in _VALID_NORMS:
            raise ValueError(
                f"Invalid normalisation '{method}' for domain '{domain_name}'. "
                f"Valid options: {sorted(_VALID_NORMS)}"
            )
        self.method      = method
        self.domain_name = domain_name
        self._scaler     = None   # only used for "standard" and "minmax"
        self._fitted     = False

    def fit(self, X: np.ndarray) -> "DomainScaler":
        """
        Fit the scaler to training data.

        Parameters
        ----------
        X : np.ndarray  shape (N, D)  — N training samples, D features

        Returns self for chaining.
        """
        _validate_2d_matrix(X, f"{self.domain_name} fit")

        if self.method == "standard":
            self._scaler = StandardScaler()
            self._scaler.fit(X)
        elif self.method == "minmax":
            self._scaler = MinMaxScaler()
            self._scaler.fit(X)
        # l2 and none require no fitting

        self._fitted = True
        logger.debug(
            "DomainScaler[%s] fitted on %d samples (method=%s)",
            self.domain_name, X.shape[0], self.method
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply normalisation to a batch of feature vectors.

        Parameters
        ----------
        X : np.ndarray  shape (N, D)

        Returns
        -------
        np.ndarray  shape (N, D), float32
        """
        _validate_2d_matrix(X, f"{self.domain_name} transform")

        if self.method in ("standard", "minmax") and not self._fitted:
            raise RuntimeError(
                f"DomainScaler[{self.domain_name}] has not been fitted yet. "
                "Call fit() on training data before transform()."
            )

        # Sanitise BEFORE any sklearn call: sklearn.normalize and StandardScaler
        # both raise ValueError on NaN/Inf input.  Replace them with 0 first
        # so downstream operations always receive clean data.
        X_clean = np.nan_to_num(
            X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0
        )

        if self.method == "l2":
            # sk_normalize handles zero-norm rows gracefully (returns 0 row).
            out = sk_normalize(X_clean, norm="l2").astype(np.float32)
        elif self.method == "standard":
            out = self._scaler.transform(X_clean).astype(np.float32)
        elif self.method == "minmax":
            out = self._scaler.transform(X_clean).astype(np.float32)
        else:  # "none"
            out = X_clean.astype(np.float32)

        # Final safety pass (catches any NaN introduced by edge-case maths).
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one call (training convenience)."""
        return self.fit(X).transform(X)

    @property
    def is_fitted(self) -> bool:
        if self.method in ("l2", "none"):
            return True   # these methods need no fitting
        return self._fitted


# ══════════════════════════════════════════════════════════════════════════════
# TriDomainClassifier
# ══════════════════════════════════════════════════════════════════════════════

class TriDomainClassifier:
    """
    Tri-Domain Feature Fusion + SVM Classifier.

    Pipeline executed internally:

      freq_vec  (117-d)   → DomainScaler(freq)  → * w_freq  ┐
      bovw_vec  (26744-d) → DomainScaler(bovw)  → * w_bovw  ├→ concat → SVM
      cnn_vec   (4352-d)  → DomainScaler(cnn)   → * w_cnn   ┘

    Parameters
    ----------
    kernel : str
        SVM kernel — "rbf" | "linear" | "poly".
        Defaults to config.yaml → svm.kernel.
    C : float
        SVM regularisation.  Defaults to config.yaml → svm.C.
    gamma : str | float
        SVM kernel coefficient.  Defaults to config.yaml → svm.gamma.
    weight_frequency : float
        Scalar weight applied to the normalised frequency vector.
    weight_bovw : float
        Scalar weight applied to the normalised BoVW-HOG vector.
    weight_cnn : float
        Scalar weight applied to the normalised CNN vector.
    normalisation : str
        Per-domain normalisation method — "l2" | "minmax" | "standard" | "none".

    Attributes (available after fit() or load())
    ─────────────────────────────────────────────
    freq_scaler_   : DomainScaler
    bovw_scaler_   : DomainScaler
    cnn_scaler_    : DomainScaler
    svm_           : fitted sklearn SVC
    classes_       : np.ndarray [0, 1]
    is_fitted      : bool
    """

    def __init__(
        self,
        kernel           : str   = _SCFG["kernel"],
        C                : float = float(_SCFG["C"]),
        gamma                    = _SCFG["gamma"],
        weight_frequency : float = float(_FCFG["weight_frequency"]),
        weight_bovw      : float = float(_FCFG["weight_bovw"]),
        weight_cnn       : float = float(_FCFG["weight_cnn"]),
        normalisation    : str   = str(_FCFG["normalisation"]),
        pca_components   : int | None = _FCFG.get("pca_components", None),
    ):
        # ── Validate arguments ─────────────────────────────────────────────
        if kernel not in _VALID_KERNELS:
            raise ValueError(
                f"Invalid kernel '{kernel}'. "
                f"Supported: {sorted(_VALID_KERNELS)}"
            )
        if normalisation not in _VALID_NORMS:
            raise ValueError(
                f"Invalid normalisation '{normalisation}'. "
                f"Supported: {sorted(_VALID_NORMS)}"
            )
        if pca_components is not None:
            if not isinstance(pca_components, int) or pca_components <= 0:
                raise ValueError(
                    f"'pca_components' must be a positive integer or None, got {pca_components!r}."
                )
        for name, w in [
            ("weight_frequency", weight_frequency),
            ("weight_bovw",      weight_bovw),
            ("weight_cnn",       weight_cnn),
        ]:
            if not isinstance(w, (int, float)) or np.isnan(w) or np.isinf(w):
                raise ValueError(
                    f"'{name}' must be a finite number, got {w!r}."
                )
            if w < 0:
                raise ValueError(
                    f"'{name}' must be non-negative, got {w}."
                )

        # ── Store configuration ────────────────────────────────────────────
        self.kernel            = kernel
        self.C                 = C
        self.gamma             = gamma
        self.weight_frequency  = weight_frequency
        self.weight_bovw       = weight_bovw
        self.weight_cnn        = weight_cnn
        self.normalisation     = normalisation
        self.pca_components   = pca_components

        # ── Initialise per-domain scalers ──────────────────────────────────
        self.freq_scaler_ = DomainScaler(normalisation, domain_name="frequency")
        self.bovw_scaler_ = DomainScaler(normalisation, domain_name="bovw_hog")
        self.cnn_scaler_  = DomainScaler(normalisation, domain_name="cnn")

        # ── Dimensionality reduction (fitted in fit(), or loaded) ─────────
        self.pca_             : PCA | None  = None

        # ── SVM (unfitted until fit() is called) ───────────────────────────
        self.svm_             : SVC | None  = None   # raw SVC — has .kernel, .decision_function
        self._calibrated_svm_              = None    # calibrated wrapper — has .predict_proba
        self.classes_ : np.ndarray | None  = None
        self._fitted  : bool               = False

    # ──────────────────────────────────────────────────────────────────────
    # Public: training
    # ──────────────────────────────────────────────────────────────────────

    def fit(
        self,
        freq_features : np.ndarray,
        bovw_features : np.ndarray,
        cnn_features  : np.ndarray,
        labels        : np.ndarray,
    ) -> "TriDomainClassifier":
        """
        Fit per-domain scalers and train the SVM.

        Parameters
        ----------
        freq_features : np.ndarray  shape (N, 117)    — frequency domain
        bovw_features : np.ndarray  shape (N, 26744)  — BoVW-HOG domain
        cnn_features  : np.ndarray  shape (N, 4352)   — CNN domain
        labels        : np.ndarray  shape (N,)        — 0=real, 1=fake

        Returns self for chaining.

        Notes
        ─────
        • Scalers are fitted on training data here, then applied to
          transform before SVM training.  This is the correct order —
          fitting the scaler on all data (including test) would be
          data leakage.
        • The SVM is initialised fresh each call to fit(), so calling
          fit() a second time fully retrains from scratch.
        """
        # ── Validate inputs ────────────────────────────────────────────────
        N = _validate_training_inputs(
            freq_features, bovw_features, cnn_features, labels
        )

        # ── Fit scalers and transform ──────────────────────────────────────
        freq_norm = self.freq_scaler_.fit_transform(freq_features)
        bovw_norm = self.bovw_scaler_.fit_transform(bovw_features)
        cnn_norm  = self.cnn_scaler_.fit_transform(cnn_features)

        # ── Apply domain weights ───────────────────────────────────────────
        freq_weighted = freq_norm * self.weight_frequency
        bovw_weighted = bovw_norm * self.weight_bovw
        cnn_weighted  = cnn_norm  * self.weight_cnn

        # ── Concatenate in fixed order: [freq | bovw_hog | cnn] ───────────
        X_fused = np.concatenate(
            [freq_weighted, bovw_weighted, cnn_weighted], axis=1
        )  # shape (N, 31213)

        # Final safety: no NaN/Inf in training matrix.
        _check_no_nan_inf(X_fused, "fused training matrix")

        # ── Dimensionality reduction (PCA fitted ONLY on training features) ─
        if self.pca_components is not None:
            n_comp = min(X_fused.shape[0], X_fused.shape[1], self.pca_components)
            self.pca_ = PCA(n_components=n_comp, random_state=42)
            X_train_svm = self.pca_.fit_transform(X_fused)
            logger.info(
                "PCA fitted on training features: %d components (explained variance ratio sum: %.4f)",
                n_comp, float(np.sum(self.pca_.explained_variance_ratio_)),
            )
        else:
            self.pca_ = None
            X_train_svm = X_fused

        # ── Build and fit SVM ──────────────────────────────────────────────
        # We use SVC with probability=True to enable predict_proba().
        # Some sklearn versions (1.9-1.10) issue a FutureWarning suggesting
        # CalibratedClassifierCV, but CalibratedClassifierCV's API changed
        # significantly across minor versions and is fragile to pin correctly.
        # SVC(probability=True) remains fully functional in all versions and
        # is the most stable approach for a research project.
        # We suppress the FutureWarning so it does not clutter test output.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*probability.*deprecated.*",
                category=FutureWarning,
            )
            self.svm_ = SVC(
                kernel       = self.kernel,
                C            = self.C,
                gamma        = self.gamma,
                probability  = True,   # enables predict_proba() via Platt scaling
                random_state = 42,     # reproducible training
            )
            self.svm_.fit(X_train_svm, labels)

        # _calibrated_svm_ is an alias — both predict_proba and decision_function
        # come from the same SVC object.
        self._calibrated_svm_ = self.svm_
        self.classes_         = self.svm_.classes_
        self._fitted          = True

        logger.info(
            "TriDomainClassifier fitted on %d samples | kernel=%s C=%.3f "
            "normalisation=%s weights=[%.2f, %.2f, %.2f]",
            N, self.kernel, self.C, self.normalisation,
            self.weight_frequency, self.weight_bovw, self.weight_cnn,
        )
        return self

    # ──────────────────────────────────────────────────────────────────────
    # Public: fused feature construction (usable without SVM)
    # ──────────────────────────────────────────────────────────────────────

    def fuse_features(
        self,
        freq_features : np.ndarray,
        bovw_features : np.ndarray,
        cnn_features  : np.ndarray,
    ) -> np.ndarray:
        """
        Apply per-domain normalisation, weighting, and concatenation.

        This method is deliberately separated from predict() so that the
        fused feature matrix can be inspected or used for purposes other
        than SVM classification (e.g. visualisation, ablation studies).

        Parameters
        ----------
        freq_features : np.ndarray  shape (N, 117)
        bovw_features : np.ndarray  shape (N, 26744)
        cnn_features  : np.ndarray  shape (N, 4352)

        Returns
        -------
        np.ndarray  shape (N, 31213), float32

        Raises
        ------
        RuntimeError  if scalers have not been fitted yet (call fit() first).
        """
        self._require_fitted()

        _validate_inference_inputs(freq_features, bovw_features, cnn_features)

        freq_norm = self.freq_scaler_.transform(freq_features)
        bovw_norm = self.bovw_scaler_.transform(bovw_features)
        cnn_norm  = self.cnn_scaler_.transform(cnn_features)

        freq_weighted = freq_norm * self.weight_frequency
        bovw_weighted = bovw_norm * self.weight_bovw
        cnn_weighted  = cnn_norm  * self.weight_cnn

        X_fused = np.concatenate(
            [freq_weighted, bovw_weighted, cnn_weighted], axis=1
        ).astype(np.float32)

        X_fused = np.nan_to_num(X_fused, nan=0.0, posinf=0.0, neginf=0.0)
        return X_fused

    # ──────────────────────────────────────────────────────────────────────
    # Public: inference
    # ──────────────────────────────────────────────────────────────────────

    def _project_features(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted PCA projection if configured, otherwise pass through."""
        if self.pca_ is not None:
            return self.pca_.transform(X)
        return X

    def predict(
        self,
        freq_features : np.ndarray,
        bovw_features : np.ndarray,
        cnn_features  : np.ndarray,
    ) -> np.ndarray:
        """
        Predict class labels for N samples.

        Parameters
        ----------
        freq_features : np.ndarray  shape (N, 117)
        bovw_features : np.ndarray  shape (N, 26744)
        cnn_features  : np.ndarray  shape (N, 4352)

        Returns
        -------
        np.ndarray  shape (N,) — integer labels (0=real, 1=fake)
        """
        X = self.fuse_features(freq_features, bovw_features, cnn_features)
        X_proj = self._project_features(X)
        # Use predict_proba argmax so predict() is always consistent with
        # predict_proba() — sklearn's SVC.predict() and predict_proba() can
        # disagree on borderline cases because predict_proba uses Platt scaling
        # (a separate logistic regression) while predict() uses the raw margin.
        # Deriving labels from argmax(proba) guarantees consistency.
        proba = self.svm_.predict_proba(X_proj)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(
        self,
        freq_features : np.ndarray,
        bovw_features : np.ndarray,
        cnn_features  : np.ndarray,
    ) -> np.ndarray:
        """
        Predict class probabilities for N samples.

        Uses Platt scaling (trained alongside the SVM with probability=True).
        These are genuine probability estimates, NOT fabricated scores.

        Parameters
        ----------
        freq_features : np.ndarray  shape (N, 117)
        bovw_features : np.ndarray  shape (N, 26744)
        cnn_features  : np.ndarray  shape (N, 4352)

        Returns
        -------
        np.ndarray  shape (N, 2) — columns: [P(real), P(fake)]
        Values are in [0.0, 1.0] and each row sums to 1.0.
        """
        X = self.fuse_features(freq_features, bovw_features, cnn_features)
        X_proj = self._project_features(X)
        return self._calibrated_svm_.predict_proba(X_proj)

    def decision_function(
        self,
        freq_features : np.ndarray,
        bovw_features : np.ndarray,
        cnn_features  : np.ndarray,
    ) -> np.ndarray:
        """
        Compute signed scores consistent with predict() and predict_proba().

        Returns log-odds: log(P(fake) / P(real)) derived from predict_proba().
        Positive values → classifier predicts fake (classes_[1]).
        Negative values → classifier predicts real (classes_[0]).

        Using log-odds ensures this method is always consistent with both
        predict() (argmax of proba) and predict_proba() — no divergence
        possible regardless of dataset size or SVM calibration.

        Parameters
        ----------
        freq_features : np.ndarray  shape (N, 117)
        bovw_features : np.ndarray  shape (N, 26744)
        cnn_features  : np.ndarray  shape (N, 4352)

        Returns
        -------
        np.ndarray  shape (N,)  float64 — signed log-odds score
        """
        self._require_fitted()
        X = self.fuse_features(freq_features, bovw_features, cnn_features)
        X_proj = self._project_features(X)
        proba = self.svm_.predict_proba(X_proj)        # (N, 2)  [P(real), P(fake)]
        eps   = 1e-12                              # prevent log(0)
        # classes_ = [0, 1] so column 1 is P(fake), column 0 is P(real)
        log_odds = np.log(
            (proba[:, 1] + eps) / (proba[:, 0] + eps)
        )
        return np.nan_to_num(log_odds, nan=0.0, posinf=0.0, neginf=0.0)

    # ──────────────────────────────────────────────────────────────────────
    # Public: persistence
    # ──────────────────────────────────────────────────────────────────────

    def save(self, path: str | pathlib.Path | None = None) -> pathlib.Path:
        """
        Persist the complete fusion classifier to a single pickle file.

        The saved payload includes:
          - freq_scaler, bovw_scaler, cnn_scaler (fitted DomainScaler objects)
          - svm  (fitted sklearn SVC)
          - fusion weights (weight_frequency, weight_bovw, weight_cnn)
          - normalisation method
          - kernel, C, gamma
          - feature dimension metadata
          - save timestamp

        Parameters
        ----------
        path : str | Path | None
            Destination .pkl file. Defaults to config.yaml →
            fusion.fusion_model_path.

        Returns
        -------
        pathlib.Path — resolved path of the saved file.

        Raises
        ------
        RuntimeError  if called before fit().
        """
        if not self._fitted:
            raise RuntimeError(
                "Cannot save: classifier has not been fitted yet. "
                "Call fit() first."
            )

        save_path = pathlib.Path(path) if path else _DEFAULT_FUSION_PATH
        save_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            # Scalers
            "freq_scaler":   self.freq_scaler_,
            "bovw_scaler":   self.bovw_scaler_,
            "cnn_scaler":    self.cnn_scaler_,
            # Dimensionality reduction (fitted PCA, or None)
            "pca":               self.pca_,
            "pca_components":    self.pca_components,
            # SVM — raw estimator (has .kernel, .decision_function)
            "svm":               self.svm_,
            # Calibrated wrapper (has .predict_proba)
            "calibrated_svm":    self._calibrated_svm_,
            "classes":           self.classes_,
            # Fusion configuration
            "weight_frequency": self.weight_frequency,
            "weight_bovw":      self.weight_bovw,
            "weight_cnn":       self.weight_cnn,
            "normalisation":    self.normalisation,
            # SVM configuration
            "kernel": self.kernel,
            "C":      self.C,
            "gamma":  self.gamma,
            # Metadata
            "freq_dim":   FREQ_DIM,
            "bovw_dim":   BOVW_DIM,
            "cnn_dim":    CNN_DIM,
            "fused_dim":  FUSED_DIM,
            "saved_at":   datetime.datetime.utcnow().isoformat(),
        }

        # Atomic write: temp → rename
        tmp = save_path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, save_path)

        logger.info("TriDomainClassifier saved to: %s", save_path)
        return save_path

    def load(self, path: str | pathlib.Path | None = None) -> "TriDomainClassifier":
        """
        Load a previously saved fusion classifier from disk.

        Parameters
        ----------
        path : str | Path | None
            Source .pkl file. Defaults to config.yaml →
            fusion.fusion_model_path.

        Returns
        -------
        self — for chaining.

        Raises
        ------
        FileNotFoundError  if the file does not exist.
        ValueError         if the payload is missing required keys.
        """
        load_path = pathlib.Path(path) if path else _DEFAULT_FUSION_PATH

        if not load_path.exists():
            raise FileNotFoundError(
                f"Fusion classifier file not found: {load_path}\n"
                "Train the classifier first with fit(), then call save()."
            )

        with open(load_path, "rb") as f:
            payload = pickle.load(f)

        required = {
            "freq_scaler", "bovw_scaler", "cnn_scaler", "svm", "classes",
            "weight_frequency", "weight_bovw", "weight_cnn",
            "normalisation", "kernel", "C", "gamma",
        }
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(
                f"Payload missing keys: {sorted(missing)}. "
                "File may be from an older version — retrain."
            )

        self.freq_scaler_      = payload["freq_scaler"]
        self.bovw_scaler_      = payload["bovw_scaler"]
        self.cnn_scaler_       = payload["cnn_scaler"]
        self.pca_              = payload.get("pca", None)
        self.pca_components   = payload.get("pca_components", None)
        self.svm_              = payload["svm"]
        # calibrated_svm was added in a later version; fall back to svm_ for
        # payloads saved before this key existed.
        self._calibrated_svm_  = payload.get("calibrated_svm", payload["svm"])
        self.classes_          = payload["classes"]
        self.weight_frequency  = payload["weight_frequency"]
        self.weight_bovw       = payload["weight_bovw"]
        self.weight_cnn        = payload["weight_cnn"]
        self.normalisation     = payload["normalisation"]
        self.kernel            = payload["kernel"]
        self.C                 = payload["C"]
        self.gamma             = payload["gamma"]
        self._fitted           = True

        logger.info(
            "TriDomainClassifier loaded from: %s  (kernel=%s, pca=%s)",
            load_path, self.kernel, self.pca_components
        )
        return self

    # ──────────────────────────────────────────────────────────────────────
    # Public: properties / utilities
    # ──────────────────────────────────────────────────────────────────────

    @property
    def is_fitted(self) -> bool:
        """True after fit() or load() has been called successfully."""
        return self._fitted

    def domain_dims(self) -> dict[str, int]:
        """Return the expected dimension for each domain."""
        return {
            "frequency": FREQ_DIM,
            "bovw_hog":  BOVW_DIM,
            "cnn":       CNN_DIM,
            "fused":     FUSED_DIM,
        }

    def weights(self) -> dict[str, float]:
        """Return the current domain weights."""
        return {
            "frequency": self.weight_frequency,
            "bovw_hog":  self.weight_bovw,
            "cnn":       self.weight_cnn,
        }

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        pca_str = f"pca={self.pca_components}, " if self.pca_components is not None else ""
        return (
            f"TriDomainClassifier("
            f"kernel={self.kernel}, C={self.C}, "
            f"normalisation={self.normalisation}, {pca_str}"
            f"weights=[{self.weight_frequency}, {self.weight_bovw}, {self.weight_cnn}], "
            f"status={status})"
        )

    # ──────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────

    def _require_fitted(self) -> None:
        """Raise RuntimeError if classifier is not fitted."""
        if not self._fitted:
            raise RuntimeError(
                "TriDomainClassifier has not been fitted yet. "
                "Call fit() to train the classifier, or load() to restore "
                "a previously saved model."
            )


# ══════════════════════════════════════════════════════════════════════════════
# Module-level convenience functions
# ══════════════════════════════════════════════════════════════════════════════

def build_classifier(
    kernel           : str   = _SCFG["kernel"],
    C                : float = float(_SCFG["C"]),
    gamma                    = _SCFG["gamma"],
    weight_frequency : float = float(_FCFG["weight_frequency"]),
    weight_bovw      : float = float(_FCFG["weight_bovw"]),
    weight_cnn       : float = float(_FCFG["weight_cnn"]),
    normalisation    : str   = str(_FCFG["normalisation"]),
    pca_components   : int | None = _FCFG.get("pca_components", None),
) -> TriDomainClassifier:
    """
    Convenience factory: create a new unfitted TriDomainClassifier.

    All parameters default to config.yaml values.
    """
    return TriDomainClassifier(
        kernel=kernel, C=C, gamma=gamma,
        weight_frequency=weight_frequency,
        weight_bovw=weight_bovw,
        weight_cnn=weight_cnn,
        normalisation=normalisation,
        pca_components=pca_components,
    )


def load_classifier(path: str | pathlib.Path | None = None) -> TriDomainClassifier:
    """
    Convenience factory: create and load a saved TriDomainClassifier.

    Parameters
    ----------
    path : str | Path | None — defaults to config.yaml → fusion.fusion_model_path

    Returns
    -------
    Fitted TriDomainClassifier ready for predict().
    """
    clf = TriDomainClassifier()
    clf.load(path)
    return clf


# ══════════════════════════════════════════════════════════════════════════════
# Private validation utilities
# ══════════════════════════════════════════════════════════════════════════════

def _validate_2d_matrix(X: np.ndarray, context: str) -> None:
    """Raise ValueError if X is not a 2-D numpy array."""
    if not isinstance(X, np.ndarray):
        raise ValueError(
            f"[{context}] Expected numpy ndarray, got {type(X).__name__}."
        )
    if X.ndim != 2:
        raise ValueError(
            f"[{context}] Expected 2-D array (N, D), got shape {X.shape}."
        )


def _validate_domain_dims(
    freq: np.ndarray,
    bovw: np.ndarray,
    cnn:  np.ndarray,
) -> int:
    """
    Check that each domain matrix has the expected number of columns.

    Returns N (number of samples) if valid.
    Raises ValueError on mismatch.
    """
    checks = [
        (freq, FREQ_DIM,  "frequency"),
        (bovw, BOVW_DIM,  "bovw_hog"),
        (cnn,  CNN_DIM,   "cnn"),
    ]
    N = freq.shape[0]
    for arr, expected_d, name in checks:
        if arr.shape[1] != expected_d:
            raise ValueError(
                f"{name} domain: expected {expected_d} features, "
                f"got {arr.shape[1]}."
            )
        if arr.shape[0] != N:
            raise ValueError(
                f"{name} domain: expected {N} samples (matching frequency), "
                f"got {arr.shape[0]}."
            )
    return N


def _validate_training_inputs(
    freq   : np.ndarray,
    bovw   : np.ndarray,
    cnn    : np.ndarray,
    labels : np.ndarray,
) -> int:
    """
    Full validation of training inputs.
    Returns N (number of samples).
    """
    for arr, name in [(freq, "freq"), (bovw, "bovw"), (cnn, "cnn")]:
        _validate_2d_matrix(arr, f"fit() {name}")

    N = _validate_domain_dims(freq, bovw, cnn)

    if not isinstance(labels, np.ndarray):
        raise ValueError(
            f"labels must be a numpy ndarray, got {type(labels).__name__}."
        )
    if labels.shape != (N,):
        raise ValueError(
            f"labels shape {labels.shape} does not match N={N} samples."
        )
    unique = set(labels.tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(
            f"labels must contain only 0 (real) and 1 (fake), "
            f"found values: {sorted(unique)}."
        )
    if len(unique) < 2:
        raise ValueError(
            "Training data must contain at least one sample from each class "
            f"(0=real, 1=fake). Found only: {sorted(unique)}."
        )

    # Check for NaN / Inf in any domain.
    for arr, name in [(freq, "frequency"), (bovw, "bovw_hog"), (cnn, "cnn")]:
        if np.any(np.isnan(arr)):
            raise ValueError(f"NaN values found in {name} training data.")
        if np.any(np.isinf(arr)):
            raise ValueError(f"Inf values found in {name} training data.")

    return N


def _validate_inference_inputs(
    freq: np.ndarray,
    bovw: np.ndarray,
    cnn:  np.ndarray,
) -> None:
    """Validate shapes for inference (no labels, no NaN check — handled by nan_to_num)."""
    for arr, name in [(freq, "freq"), (bovw, "bovw"), (cnn, "cnn")]:
        _validate_2d_matrix(arr, f"inference {name}")
    _validate_domain_dims(freq, bovw, cnn)


def _check_no_nan_inf(X: np.ndarray, context: str) -> None:
    """Raise ValueError if X contains any NaN or Inf values."""
    if np.any(np.isnan(X)):
        raise ValueError(f"NaN values found in {context}.")
    if np.any(np.isinf(X)):
        raise ValueError(f"Inf values found in {context}.")


