"""
backend/ml/bovw_features.py
============================
Bag-of-Visual-Words (BoVW) + HOG feature extractor for the
Tri-Domain Forensic Fusion Deepfake Detector.

WHY BoVW + HOG?
────────────────
Deep fakes often produce subtle texture inconsistencies on the face
surface — skin is too smooth, pores are missing, or blending artefacts
appear at the face boundary.  Two complementary handcrafted descriptors
capture these patterns:

  HOG (Histogram of Oriented Gradients)
    Records the distribution of local edge directions in small image
    patches.  Strong edges in real faces follow the contours of facial
    features; GAN-generated faces sometimes produce irregular or
    over-smooth gradient fields.

  BoVW (Bag of Visual Words)
    Treats keypoint descriptors (BRISK/ORB patches) like words in a
    document.  A visual vocabulary (KMeans clusters of descriptors) is
    trained on a corpus of images.  Each new image is then represented
    as a histogram of how often each "visual word" appears — a compact,
    fixed-length summary of its local texture patterns.

Together they form the second of the three feature domains in the
tri-domain fusion architecture.

DETECTOR / DESCRIPTOR SELECTION
──────────────────────────────────
SURF is the most discriminative choice but is patent-restricted and
only available in opencv-contrib-python, NOT in the standard
opencv-python package.  This module:

  1. Tries SURF first (only if cv2.xfeatures2d exists).
  2. Falls back to FAST keypoints + BRISK descriptors.
  3. Falls back further to ORB (its own keypoints + descriptors).

The active detector is logged at module import time so you always
know exactly which one is running.  ORB is NEVER labelled as SURF.

INPUT CONTRACT
──────────────
  • numpy ndarray
  • dtype : float32 or uint8
  • shape : (H, W) — grayscale, 2-D
  • Produced by preprocessing.preprocess_image_for_gray()

OUTPUT CONTRACT  (extract_bovw_hog_features)
──────────────────────────────────────────────
  • numpy ndarray, shape (FEATURE_DIM,), dtype float32
  • FEATURE_DIM = vocabulary_size + hog_vector_length
                = 500            + 26244               = 26744
                  (for default config on a 224×224 image)
  • No NaN, no Inf
  • Deterministic once the vocabulary is trained

FEATURE VECTOR LAYOUT
──────────────────────
  [0 : vocabulary_size]           BoVW histogram (L2-normalised)
  [vocabulary_size : FEATURE_DIM] HOG descriptor  (L2-normalised)

USAGE
─────
  from backend.ml.bovw_features import BovwExtractor

  # ── Training phase (once per dataset) ──
  extractor = BovwExtractor()
  extractor.train_vocabulary(list_of_gray_face_arrays)
  extractor.save_vocabulary()           # saves to models/bovw_vocabulary.pkl

  # ── Inference / feature extraction ──
  extractor = BovwExtractor()
  extractor.load_vocabulary()           # reload saved vocabulary
  feature_vec = extractor.extract(gray_face_array)   # shape (26744,)

  # ── One-shot (vocabulary already loaded) ──
  feature_vec = extractor.extract(gray_face_array)
"""

import os
import logging
import os
import pathlib
import os
import pickle
import os
import warnings

import os
import cv2
import os
import numpy as np
import os
import yaml
from skimage.feature import hog          # HOG descriptor
from sklearn.cluster import MiniBatchKMeans  # faster KMeans for large datasets
from sklearn.preprocessing import normalize  # L2 normalisation

# ── Logger ─────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

def _load_config() -> dict:
    """Locate and parse config.yaml from the project root."""
    this_file    = pathlib.Path(__file__).resolve()
    project_root = this_file.parent.parent.parent
    config_path  = project_root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


_CFG  = _load_config()
_BCFG = _CFG["bovw"]   # shorthand for the bovw sub-section

# Pull every value once at import time.
_VOCAB_SIZE        : int   = int(_BCFG["vocabulary_size"])          # 500
_PREF_DETECTOR     : str   = str(_BCFG["preferred_detector"])       # "SURF"
_PREF_DESCRIPTOR   : str   = str(_BCFG["preferred_descriptor"])     # "BRISK"
_KMEANS_INIT       : str   = str(_BCFG["kmeans_init"])              # "k-means++"
_KMEANS_MAX_ITER   : int   = int(_BCFG["kmeans_max_iter"])          # 300
_KMEANS_N_INIT     : int   = int(_BCFG["kmeans_n_init"])            # 3
_KMEANS_SEED       : int   = int(_BCFG["kmeans_random_state"])      # 42
_HOG_ORIENTATIONS  : int   = int(_BCFG["hog_orientations"])         # 9
_HOG_PPC           : tuple = tuple(_BCFG["hog_pixels_per_cell"])    # (8, 8)
_HOG_CPB           : tuple = tuple(_BCFG["hog_cells_per_block"])    # (2, 2)
_HOG_BLOCK_NORM    : str   = str(_BCFG["hog_block_norm"])           # "L2-Hys"
_VOCAB_PATH        : pathlib.Path = (
    pathlib.Path(__file__).resolve().parent.parent.parent
    / _BCFG["vocabulary_path"]
)

# Image size the pipeline expects (from the image section of config).
_IMG_H : int = int(_CFG["image"]["height"])   # 224
_IMG_W : int = int(_CFG["image"]["width"])    # 224


# ══════════════════════════════════════════════════════════════════════════════
# HOG dimension pre-computation
# ══════════════════════════════════════════════════════════════════════════════

def _compute_hog_dim(h: int, w: int,
                     ppc: tuple, cpb: tuple, orientations: int) -> int:
    """
    Calculate the length of the HOG feature vector analytically.

    For an image of size (h, w):
      cells_y = h // ppc[0]
      cells_x = w // ppc[1]
      blocks_y = cells_y - cpb[0] + 1
      blocks_x = cells_x - cpb[1] + 1
      hog_dim  = blocks_y * blocks_x * cpb[0] * cpb[1] * orientations

    With defaults (224×224, ppc=(8,8), cpb=(2,2), orientations=9):
      cells   = 28×28
      blocks  = 27×27
      hog_dim = 27 * 27 * 2 * 2 * 9 = 26244
    """
    cells_y  = h // ppc[0]
    cells_x  = w // ppc[1]
    blocks_y = cells_y - cpb[0] + 1
    blocks_x = cells_x - cpb[1] + 1
    return blocks_y * blocks_x * cpb[0] * cpb[1] * orientations


# Pre-compute the HOG dimension for the standard image size.
HOG_DIM : int = _compute_hog_dim(
    _IMG_H, _IMG_W, _HOG_PPC, _HOG_CPB, _HOG_ORIENTATIONS
)  # 26244 for defaults

# Total output dimension.
FEATURE_DIM : int = _VOCAB_SIZE + HOG_DIM   # 26744 for defaults

logger.debug(
    "BoVW feature layout: vocab=%d  hog=%d  total=%d",
    _VOCAB_SIZE, HOG_DIM, FEATURE_DIM
)


# ══════════════════════════════════════════════════════════════════════════════
# Keypoint detector / descriptor probe
# ══════════════════════════════════════════════════════════════════════════════

def _probe_detectors() -> tuple[str, str]:
    """
    Determine which keypoint detector and descriptor are actually
    available in the installed version of OpenCV.

    Returns
    -------
    (detector_name, descriptor_name)  — both are plain strings used only
    for logging.  The actual detector/descriptor objects are created
    fresh inside BovwExtractor._make_detector() to avoid stale state.

    Priority order
    ──────────────
    1. SURF + SURF   — best descriptors; requires opencv-contrib-python.
    2. FAST + BRISK  — patent-free; FAST detects, BRISK describes.
    3. ORB  + ORB    — fully self-contained fallback; always available.
    """
    # ── Try SURF ──────────────────────────────────────────────────────────
    if _PREF_DETECTOR.upper() == "SURF":
        try:
            # xfeatures2d is only present in opencv-contrib-python.
            # If the attribute doesn't exist, an AttributeError is raised.
            test = cv2.xfeatures2d.SURF_create(400)
            del test
            logger.info(
                "Keypoint detector : SURF (cv2.xfeatures2d) — "
                "requires opencv-contrib-python"
            )
            return "SURF", "SURF"
        except (AttributeError, cv2.error):
            logger.warning(
                "SURF is NOT available in your OpenCV build "
                "(opencv-python does not include patented algorithms). "
                "Falling back to FAST + BRISK."
            )

    # ── Try FAST + BRISK ──────────────────────────────────────────────────
    try:
        _fast  = cv2.FastFeatureDetector_create()
        _brisk = cv2.BRISK_create()
        del _fast, _brisk
        logger.info(
            "Keypoint detector : FAST  |  Descriptor: BRISK  "
            "(patent-free, no contrib needed)"
        )
        return "FAST", "BRISK"
    except (AttributeError, cv2.error) as exc:
        logger.warning("FAST/BRISK not available (%s). Falling back to ORB.", exc)

    # ── ORB fallback ───────────────────────────────────────────────────────
    logger.info(
        "Keypoint detector : ORB (fallback — always available in opencv-python)"
    )
    return "ORB", "ORB"


# Run the probe once at import time so the choice is visible in the logs
# before any extraction is attempted.
_ACTIVE_DETECTOR, _ACTIVE_DESCRIPTOR = _probe_detectors()


# ══════════════════════════════════════════════════════════════════════════════
# BovwExtractor class
# ══════════════════════════════════════════════════════════════════════════════

class BovwExtractor:
    """
    Encapsulates the full BoVW-HOG pipeline.

    Lifecycle
    ─────────
    Training:
      extractor = BovwExtractor()
      extractor.train_vocabulary(images)   # list of (H,W) float32 arrays
      extractor.save_vocabulary()

    Inference:
      extractor = BovwExtractor()
      extractor.load_vocabulary()
      vec = extractor.extract(gray_face)   # ndarray shape (FEATURE_DIM,)

    Attributes
    ──────────
    vocabulary_    : np.ndarray shape (vocabulary_size, descriptor_dim)
                     The KMeans cluster centres — the "visual words".
                     None until train_vocabulary() or load_vocabulary() is called.
    kmeans_        : fitted MiniBatchKMeans object.
    detector_name  : str — name of the active keypoint detector.
    descriptor_name: str — name of the active descriptor extractor.
    """

    def __init__(self, vocabulary_size: int = _VOCAB_SIZE):
        """
        Parameters
        ----------
        vocabulary_size : int
            Number of visual words (KMeans clusters). Defaults to the
            value in config.yaml (500).  Can be overridden here for
            experiments with different vocabulary sizes.
        """
        self.vocabulary_size   : int             = vocabulary_size
        self.vocabulary_       : np.ndarray | None = None
        self.kmeans_           : MiniBatchKMeans | None = None
        self.detector_name     : str             = _ACTIVE_DETECTOR
        self.descriptor_name   : str             = _ACTIVE_DESCRIPTOR

        # HOG dimension depends only on image size and config — fixed.
        self.hog_dim           : int             = HOG_DIM
        self.feature_dim       : int             = vocabulary_size + HOG_DIM

    # ──────────────────────────────────────────────────────────────────────
    # Public: vocabulary training
    # ──────────────────────────────────────────────────────────────────────

    def train_vocabulary(self, images: list[np.ndarray]) -> "BovwExtractor":
        """
        Build the visual vocabulary by clustering keypoint descriptors
        extracted from a list of training images.

        Parameters
        ----------
        images : list of np.ndarray
            Each element must be a 2-D grayscale array (float32 or uint8).
            Typically the full training set (real + fake faces).

        Returns
        -------
        self  — so you can chain:  extractor.train_vocabulary(imgs).save_vocabulary()

        Notes
        ─────
        • We use MiniBatchKMeans (a faster approximation of KMeans) because
          the number of descriptors can reach millions for a large dataset.
        • k-means++ initialisation finds better initial centroids than
          random, reducing the chance of a poor local minimum.
        • Images with no detectable keypoints are silently skipped — they
          contribute no descriptors to the vocabulary.
        """
        if not images:
            raise ValueError("train_vocabulary() received an empty image list.")

        logger.info(
            "Extracting descriptors from %d images using %s/%s ...",
            len(images), self.detector_name, self.descriptor_name
        )

        all_descriptors = []
        skipped = 0

        for idx, img in enumerate(images):
            img_uint8 = _to_uint8(img)
            descs = self._extract_descriptors(img_uint8)
            if descs is None or len(descs) == 0:
                skipped += 1
                continue
            all_descriptors.append(descs)

        if not all_descriptors:
            raise RuntimeError(
                "No descriptors were extracted from any training image. "
                "Check that the images contain detectable keypoints and that "
                f"the detector ({self.detector_name}) is working correctly."
            )

        # Stack all descriptor arrays into one big matrix:
        # shape (total_descriptors, descriptor_dim)
        descriptor_matrix = np.vstack(all_descriptors).astype(np.float32)

        logger.info(
            "Collected %d descriptors from %d images (%d skipped — no keypoints). "
            "Training KMeans vocabulary (k=%d) ...",
            len(descriptor_matrix), len(images) - skipped, skipped,
            self.vocabulary_size
        )

        self.kmeans_ = MiniBatchKMeans(
            n_clusters   = self.vocabulary_size,
            init         = _KMEANS_INIT,
            max_iter     = _KMEANS_MAX_ITER,
            n_init       = _KMEANS_N_INIT,
            random_state = _KMEANS_SEED,
            batch_size   = min(1024, len(descriptor_matrix)),
            verbose      = 0,
        )
        self.kmeans_.fit(descriptor_matrix)
        self.vocabulary_ = self.kmeans_.cluster_centers_.astype(np.float32)

        logger.info(
            "Vocabulary trained. Shape: %s", self.vocabulary_.shape
        )
        return self

    # ──────────────────────────────────────────────────────────────────────
    # Public: persistence
    # ──────────────────────────────────────────────────────────────────────

    def save_vocabulary(self, path: str | pathlib.Path | None = None) -> pathlib.Path:
        """
        Persist the trained vocabulary and KMeans model to disk.

        Serialisation format: Python pickle (stdlib — no extra dependency).
        The file is atomic: we write to a temporary file first, then
        rename it.  This prevents a partially-written file from being
        mistaken for a valid vocabulary on the next load.

        Parameters
        ----------
        path : str | Path | None
            Destination .pkl file.  Defaults to config.yaml → bovw.vocabulary_path.

        Returns
        -------
        pathlib.Path  — resolved absolute path where the file was saved.

        Raises
        ------
        RuntimeError  if called before train_vocabulary().
        """
        if self.kmeans_ is None or self.vocabulary_ is None:
            raise RuntimeError(
                "Cannot save: vocabulary has not been trained yet. "
                "Call train_vocabulary() first."
            )

        save_path = pathlib.Path(path) if path else _VOCAB_PATH
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Payload: everything needed to recreate the extractor state.
        payload = {
            "vocabulary":       self.vocabulary_,       # cluster centres
            "kmeans":           self.kmeans_,           # fitted KMeans object
            "vocabulary_size":  self.vocabulary_size,
            "detector_name":    self.detector_name,
            "descriptor_name":  self.descriptor_name,
            "hog_dim":          self.hog_dim,
            "feature_dim":      self.feature_dim,
        }

        # Write atomically: temp file → rename.
        tmp_path = save_path.with_suffix(".pkl.tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, save_path)

        logger.info("Vocabulary saved to: %s", save_path)
        return save_path

    def load_vocabulary(self, path: str | pathlib.Path | None = None) -> "BovwExtractor":
        """
        Load a previously saved vocabulary from disk.

        Parameters
        ----------
        path : str | Path | None
            Source .pkl file.  Defaults to config.yaml → bovw.vocabulary_path.

        Returns
        -------
        self  — allows chaining: extractor.load_vocabulary().extract(img)

        Raises
        ------
        FileNotFoundError  if the file does not exist.
        ValueError         if the file is not a valid vocabulary payload.
        """
        load_path = pathlib.Path(path) if path else _VOCAB_PATH

        if not load_path.exists():
            raise FileNotFoundError(
                f"Vocabulary file not found: {load_path}\n"
                "Train and save the vocabulary first with train_vocabulary()."
            )

        with open(load_path, "rb") as f:
            payload = pickle.load(f)

        # Validate the payload has all expected keys.
        required_keys = {"vocabulary", "kmeans", "vocabulary_size",
                         "detector_name", "descriptor_name",
                         "hog_dim", "feature_dim"}
        missing = required_keys - set(payload.keys())
        if missing:
            raise ValueError(
                f"Vocabulary file is missing keys: {missing}. "
                "The file may be from an older version — retrain."
            )

        self.vocabulary_      = payload["vocabulary"]
        self.kmeans_          = payload["kmeans"]
        self.vocabulary_size  = payload["vocabulary_size"]
        self.detector_name    = payload["detector_name"]
        self.descriptor_name  = payload["descriptor_name"]
        self.hog_dim          = payload["hog_dim"]
        self.feature_dim      = payload["feature_dim"]

        logger.info(
            "Vocabulary loaded from: %s  "
            "(k=%d, detector=%s, descriptor=%s)",
            load_path,
            self.vocabulary_size,
            self.detector_name,
            self.descriptor_name,
        )
        return self

    # ──────────────────────────────────────────────────────────────────────
    # Public: feature extraction
    # ──────────────────────────────────────────────────────────────────────

    def extract(self, gray_face: np.ndarray) -> np.ndarray:
        """
        Extract the combined BoVW + HOG feature vector for one face image.

        Parameters
        ----------
        gray_face : np.ndarray
            2-D grayscale image, float32, shape (H, W).

        Returns
        -------
        np.ndarray
            Shape (self.feature_dim,), dtype float32.
            = [BoVW histogram (L2-normalised)] + [HOG (L2-normalised)]

        Raises
        ------
        RuntimeError  if the vocabulary has not been loaded/trained.
        ValueError    if gray_face is not a 2-D ndarray.
        """
        if self.kmeans_ is None:
            raise RuntimeError(
                "Vocabulary not loaded. "
                "Call load_vocabulary() or train_vocabulary() first."
            )
        _validate_2d_array(gray_face, "gray_face")

        img_uint8 = _to_uint8(gray_face)

        bovw_hist = self._build_bovw_histogram(img_uint8)   # (vocab_size,)
        hog_vec   = self._extract_hog(gray_face)            # (hog_dim,)

        # L2-normalise each part independently before concatenation.
        # This makes the two parts comparable in scale — otherwise the
        # HOG vector (26244 dims) would dominate the BoVW part (500 dims).
        bovw_norm = _l2_normalise(bovw_hist)
        hog_norm  = _l2_normalise(hog_vec)

        feature_vector = np.concatenate([bovw_norm, hog_norm]).astype(np.float32)

        # Safety: replace any residual NaN/Inf with 0.
        feature_vector = np.nan_to_num(
            feature_vector, nan=0.0, posinf=0.0, neginf=0.0
        )

        return feature_vector

    def extract_bovw_only(self, gray_face: np.ndarray) -> np.ndarray:
        """
        Return only the BoVW histogram part (shape: (vocabulary_size,)).

        Useful for ablation studies comparing BoVW alone vs. combined.
        """
        if self.kmeans_ is None:
            raise RuntimeError("Vocabulary not loaded.")
        _validate_2d_array(gray_face, "gray_face")
        img_uint8 = _to_uint8(gray_face)
        hist = self._build_bovw_histogram(img_uint8)
        return _l2_normalise(hist).astype(np.float32)

    def extract_hog_only(self, gray_face: np.ndarray) -> np.ndarray:
        """
        Return only the HOG descriptor part (shape: (hog_dim,)).

        Useful for ablation studies comparing HOG alone vs. combined.
        """
        _validate_2d_array(gray_face, "gray_face")
        hog_vec = self._extract_hog(gray_face)
        return _l2_normalise(hog_vec).astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Private: detector / descriptor factory
    # ──────────────────────────────────────────────────────────────────────

    def _make_detector(self) -> tuple:
        """
        Instantiate and return (detector_obj, descriptor_obj).

        Tries detectors in the same priority order as _probe_detectors():
          1. SURF + SURF
          2. FAST + BRISK
          3. ORB  + ORB   (guaranteed fallback)

        Returns two separate objects because some combinations use one
        object for detection and another for description (FAST + BRISK).
        For self-contained pairs (SURF, ORB) the same object does both.
        """
        # ── SURF ────────────────────────────────────────────────────────
        if self.detector_name == "SURF":
            try:
                surf = cv2.xfeatures2d.SURF_create(400)
                return surf, surf   # SURF is its own descriptor
            except (AttributeError, cv2.error):
                # Module was unavailable at probe time; shouldn't happen,
                # but handle defensively.
                logger.warning("SURF unavailable at extraction time. Using FAST+BRISK.")
                self.detector_name  = "FAST"
                self.descriptor_name = "BRISK"

        # ── FAST + BRISK ─────────────────────────────────────────────────
        if self.detector_name in ("FAST", "BRISK"):
            try:
                fast  = cv2.FastFeatureDetector_create(threshold=20,
                                                       nonmaxSuppression=True)
                brisk = cv2.BRISK_create()
                return fast, brisk
            except (AttributeError, cv2.error) as exc:
                logger.warning("FAST/BRISK unavailable (%s). Using ORB.", exc)
                self.detector_name  = "ORB"
                self.descriptor_name = "ORB"

        # ── ORB fallback ─────────────────────────────────────────────────
        # ORB is always present in opencv-python.
        orb = cv2.ORB_create(nfeatures=500)
        return orb, orb

    # ──────────────────────────────────────────────────────────────────────
    # Private: descriptor extraction
    # ──────────────────────────────────────────────────────────────────────

    def _extract_descriptors(self, img_uint8: np.ndarray) -> np.ndarray | None:
        """
        Detect keypoints and compute descriptors for one image.

        Parameters
        ----------
        img_uint8 : np.ndarray  uint8, shape (H, W)

        Returns
        -------
        np.ndarray  shape (N, D) — N descriptors of dimension D, or
        None if no keypoints were detected.

        Notes
        ─────
        • For SURF / BRISK the descriptors are float32.
        • For ORB the descriptors are binary (uint8); we cast to float32
          for consistency with the KMeans clustering step.
        • If the detector finds keypoints but cv2.compute fails (rare on
          very small image crops), we return None rather than raising.
        """
        detector, descriptor = self._make_detector()

        # Step 1: detect keypoints
        keypoints = detector.detect(img_uint8, None)

        if not keypoints:
            return None   # no keypoints — image may be blank or too smooth

        # Step 2: compute descriptors at the detected keypoint locations
        try:
            keypoints, descs = descriptor.compute(img_uint8, keypoints)
        except cv2.error as exc:
            logger.debug("descriptor.compute() failed: %s", exc)
            return None

        if descs is None or len(descs) == 0:
            return None

        # Cast to float32 so KMeans always receives a consistent dtype.
        return descs.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Private: BoVW histogram construction
    # ──────────────────────────────────────────────────────────────────────

    def _build_bovw_histogram(self, img_uint8: np.ndarray) -> np.ndarray:
        """
        Compute the Bag-of-Visual-Words histogram for one image.

        Algorithm:
          1. Extract descriptors from the image.
          2. Assign each descriptor to its nearest visual word
             (nearest cluster centre in the vocabulary).
          3. Count how many descriptors were assigned to each word.
          4. Divide by the total number of descriptors to get a
             normalised frequency histogram.

        If no keypoints are detected, return a zero histogram.
        A zero histogram is a valid fallback — it means the image
        had no detectable local features (e.g. a blank / uniform patch).
        The caller will still L2-normalise the result; a zero vector
        remains zero after normalisation, which is fine for the SVM.

        Parameters
        ----------
        img_uint8 : np.ndarray  uint8, shape (H, W)

        Returns
        -------
        np.ndarray  shape (vocabulary_size,), float32
        """
        descs = self._extract_descriptors(img_uint8)

        if descs is None or len(descs) == 0:
            logger.debug(
                "No keypoints detected — returning zero BoVW histogram."
            )
            return np.zeros(self.vocabulary_size, dtype=np.float32)

        # Predict: assign each descriptor to its nearest visual word.
        # kmeans_.predict() returns an array of cluster indices, one per row.
        word_indices = self.kmeans_.predict(descs)   # shape (N,)

        # Count occurrences of each visual word.
        histogram = np.bincount(word_indices, minlength=self.vocabulary_size)
        histogram = histogram.astype(np.float32)

        # Normalise by the number of descriptors so histograms are
        # comparable across images with different numbers of keypoints.
        total = histogram.sum()
        if total > 0:
            histogram /= total

        return histogram   # shape (vocabulary_size,)

    # ──────────────────────────────────────────────────────────────────────
    # Private: HOG extraction
    # ──────────────────────────────────────────────────────────────────────

    def _extract_hog(self, gray_face: np.ndarray) -> np.ndarray:
        """
        Compute the HOG (Histogram of Oriented Gradients) descriptor.

        HOG divides the image into a grid of small cells.  In each cell
        it builds a histogram of edge orientations (gradient directions
        weighted by gradient magnitude).  Neighbouring cells are grouped
        into overlapping blocks and the histograms are normalised within
        each block to reduce the effect of local illumination changes.

        Why HOG for deepfake detection?
          Real human faces have consistent, smooth gradient fields that
          follow the contours of facial features.  GAN-synthesised faces
          sometimes produce irregular or artificially smooth regions
          where natural gradients would be expected.

        Parameters
        ----------
        gray_face : np.ndarray
            Float32, shape (H, W), values in [0.0, 1.0].
            If the image has a different spatial size than the standard
            224×224, the HOG dimension will differ — this is handled
            gracefully by padding/truncating to self.hog_dim.

        Returns
        -------
        np.ndarray  shape (hog_dim,), float64 (scikit-image returns float64)
        """
        # scikit-image hog() accepts float images in [0, 1] directly.
        hog_vec = hog(
            gray_face,
            orientations=_HOG_ORIENTATIONS,
            pixels_per_cell=_HOG_PPC,
            cells_per_block=_HOG_CPB,
            block_norm=_HOG_BLOCK_NORM,
            feature_vector=True,   # flatten to 1-D
        )

        # Guard: if the image was not exactly 224×224, the HOG vector may
        # differ from the expected length.  Pad or truncate to self.hog_dim.
        if len(hog_vec) != self.hog_dim:
            logger.warning(
                "HOG vector length %d does not match expected %d. "
                "Image may not be 224×224. Adjusting via pad/truncate.",
                len(hog_vec), self.hog_dim
            )
            if len(hog_vec) < self.hog_dim:
                hog_vec = np.pad(hog_vec, (0, self.hog_dim - len(hog_vec)))
            else:
                hog_vec = hog_vec[: self.hog_dim]

        return hog_vec   # shape (hog_dim,), float64


# ══════════════════════════════════════════════════════════════════════════════
# Module-level convenience functions
# ══════════════════════════════════════════════════════════════════════════════

def build_vocabulary_from_images(
    images: list[np.ndarray],
    vocabulary_size: int = _VOCAB_SIZE,
    save: bool = True,
    save_path: str | pathlib.Path | None = None,
) -> BovwExtractor:
    """
    Convenience wrapper: train a vocabulary and optionally save it.

    Parameters
    ----------
    images        : list of 2-D float32/uint8 arrays (training face images)
    vocabulary_size: int — number of visual words
    save          : bool — whether to save the vocabulary to disk
    save_path     : path override (defaults to config.yaml value)

    Returns
    -------
    Fitted BovwExtractor instance.
    """
    extractor = BovwExtractor(vocabulary_size=vocabulary_size)
    extractor.train_vocabulary(images)
    if save:
        extractor.save_vocabulary(save_path)
    return extractor


def load_extractor(path: str | pathlib.Path | None = None) -> BovwExtractor:
    """
    Convenience wrapper: create a BovwExtractor and load a saved vocabulary.

    Parameters
    ----------
    path : vocabulary .pkl file path (defaults to config.yaml value)

    Returns
    -------
    BovwExtractor with vocabulary loaded and ready to extract().
    """
    extractor = BovwExtractor()
    extractor.load_vocabulary(path)
    return extractor


# ══════════════════════════════════════════════════════════════════════════════
# Private utility functions
# ══════════════════════════════════════════════════════════════════════════════

def _to_uint8(img: np.ndarray) -> np.ndarray:
    """
    Convert any numeric image array to uint8 for OpenCV functions.

    • float32/float64 in [0, 1]  → multiply by 255, clip, cast to uint8
    • uint8 already              → return as-is
    • any other dtype            → clip to [0, 255] and cast
    """
    if img.dtype == np.uint8:
        return img
    if img.dtype in (np.float32, np.float64):
        return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def _l2_normalise(vec: np.ndarray) -> np.ndarray:
    """
    L2-normalise a 1-D vector in-place-safe manner.

    If the vector is all zeros (no keypoints detected), returns it
    unchanged — a zero vector cannot be normalised and 0/||0|| = NaN.

    Uses sklearn.preprocessing.normalize which handles the edge case
    of a zero norm gracefully (returns zero vector, not NaN).
    """
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def _validate_2d_array(arr: np.ndarray, name: str) -> None:
    """Raise ValueError if arr is not a 2-D numpy array."""
    if not isinstance(arr, np.ndarray):
        raise ValueError(
            f"'{name}' must be a numpy ndarray, got {type(arr).__name__}."
        )
    if arr.ndim != 2:
        raise ValueError(
            f"'{name}' must be 2-D (H, W), got shape {arr.shape}. "
            "Use preprocess_image_for_gray() to obtain the correct input."
        )


