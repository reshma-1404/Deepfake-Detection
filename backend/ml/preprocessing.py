"""
backend/ml/preprocessing.py
============================
Image preprocessing pipeline for the Tri-Domain Deepfake Detector.

What this module does (in order):
  1. Validate the file path and extension.
  2. Load the image from disk (supports JPG, JPEG, PNG, WEBP).
  3. Convert to RGB so every downstream module gets 3 channels.
  4. Detect the largest face using OpenCV's Haar Cascade detector.
     - Haar Cascade ships with opencv-python — no extra install needed.
     - It runs entirely on CPU, which is fine for normal computers.
  5. Crop the detected face, adding a small safety margin so the
     forehead and chin are not cut off.
  6. Resize the crop to 224 × 224 pixels.
  7. Normalise pixel values to the [0, 1] range (float32).
  8. Return the processed face array, OR a clear error message if
     something went wrong — the function never crashes the caller.

How to use this module:
  from backend.ml.preprocessing import preprocess_image

  result = preprocess_image("path/to/photo.jpg")

  if result["success"]:
      face_array = result["face"]   # numpy array, shape (224, 224, 3), float32
  else:
      print(result["error"])        # plain-English error message
"""

import os
import pathlib
import logging

import cv2          # OpenCV — image loading, face detection, resizing
import numpy as np  # Array operations
import yaml         # Read config.yaml

# ── Logging setup ─────────────────────────────────────────────────────────────
# Each module gets its own logger named after the module.
# The log level is controlled by config.yaml → results.log_level.
logger = logging.getLogger(__name__)


# ── Load project configuration ────────────────────────────────────────────────
def _load_config() -> dict:
    """
    Find and load config.yaml from the project root.

    We search upward from this file's location so the module works
    regardless of which directory the user runs their script from.
    """
    # This file lives at:  <project_root>/backend/ml/preprocessing.py
    # config.yaml lives at: <project_root>/config.yaml
    this_file   = pathlib.Path(__file__).resolve()
    project_root = this_file.parent.parent.parent   # go up: ml → backend → root
    config_path  = project_root / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"config.yaml not found. Expected it at: {config_path}"
        )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


# Load config once when the module is first imported.
# All functions below share this same config object.
_CONFIG = _load_config()

# Pull out the values we need so the rest of the code reads clearly.
_TARGET_W    = int(_CONFIG["image"]["width"])           # 224
_TARGET_H    = int(_CONFIG["image"]["height"])          # 224
_FACE_MARGIN = int(_CONFIG["image"]["face_margin"])     # 20  (pixels)
_ALLOWED_EXT = set(_CONFIG["dataset"]["image_extensions"])  # {".jpg", ...}

# Map the config string to the actual OpenCV constant.
_INTERP_MAP = {
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC":  cv2.INTER_CUBIC,
    "INTER_AREA":   cv2.INTER_AREA,
}
_INTERPOLATION = _INTERP_MAP.get(
    _CONFIG["image"]["resize_interpolation"], cv2.INTER_LINEAR
)


# ── Haar Cascade face detector ────────────────────────────────────────────────
def _load_face_detector() -> cv2.CascadeClassifier:
    """
    Load OpenCV's built-in frontal-face Haar Cascade.

    The XML model file ships with opencv-python — it's always available
    at cv2.data.haarcascades. No internet download required.
    """
    xml_path = os.path.join(
        cv2.data.haarcascades,
        "haarcascade_frontalface_default.xml"
    )

    if not os.path.exists(xml_path):
        raise RuntimeError(
            "OpenCV Haar Cascade XML file not found. "
            "Make sure opencv-python is installed correctly."
        )

    detector = cv2.CascadeClassifier(xml_path)

    if detector.empty():
        raise RuntimeError(
            "Failed to load Haar Cascade classifier. "
            "The XML file may be corrupted."
        )

    return detector


# Load the face detector once at module import time.
# This avoids reloading the XML file on every function call.
_FACE_DETECTOR = _load_face_detector()


# ── Public API ────────────────────────────────────────────────────────────────
def preprocess_image(image_path: str) -> dict:
    """
    Full preprocessing pipeline: load → validate → detect face →
    crop → resize → normalise.

    Parameters
    ----------
    image_path : str
        Path to the image file (JPG, JPEG, PNG, or WEBP).

    Returns
    -------
    dict with keys:
        "success" (bool)   — True if a face was found and processed.
        "face"    (ndarray)— Float32 array of shape (224, 224, 3),
                             pixel values in [0.0, 1.0]. Only present
                             when success is True.
        "error"   (str)    — Human-readable error message. Only present
                             when success is False.

    The function NEVER raises an exception — errors are always returned
    in the dict so the caller can decide what to do.
    """
    # ── Step 1: Validate the path ─────────────────────────────────────────
    validation_result = _validate_path(image_path)
    if not validation_result["ok"]:
        logger.warning("Validation failed for '%s': %s",
                       image_path, validation_result["error"])
        return {"success": False, "error": validation_result["error"]}

    # ── Step 2: Load the image ────────────────────────────────────────────
    load_result = _load_image(image_path)
    if not load_result["ok"]:
        logger.warning("Load failed for '%s': %s",
                       image_path, load_result["error"])
        return {"success": False, "error": load_result["error"]}

    rgb_image = load_result["image"]  # numpy array, uint8, shape (H, W, 3)

    # ── Step 3: Detect and crop face ──────────────────────────────────────
    crop_result = _detect_and_crop_face(rgb_image)
    if not crop_result["ok"]:
        logger.info("No face detected in '%s': %s",
                    image_path, crop_result["error"])
        return {"success": False, "error": crop_result["error"]}

    face_crop = crop_result["crop"]  # numpy array, uint8, shape (H', W', 3)

    # ── Step 4: Resize to 224 × 224 ──────────────────────────────────────
    face_resized = cv2.resize(
        face_crop,
        (  _TARGET_W, _TARGET_H),
        interpolation=_INTERPOLATION
    )
    # face_resized is still uint8, shape (224, 224, 3)

    # ── Step 5: Normalise to [0.0, 1.0] ──────────────────────────────────
    # Divide by 255 and cast to float32.
    # float32 (not float64) keeps memory usage low when processing
    # large datasets.
    face_normalised = face_resized.astype(np.float32) / 255.0

    logger.debug("Preprocessed '%s' → shape %s", image_path, face_normalised.shape)

    return {"success": True, "face": face_normalised}


def preprocess_image_for_gray(image_path: str) -> dict:
    """
    Variant of preprocess_image that returns a single-channel
    (grayscale) face array.  Used by modules that work on luminance
    only (e.g. FFT-based frequency features).

    Returns
    -------
    dict with the same structure as preprocess_image, but when
    successful "face" has shape (224, 224) instead of (224, 224, 3).
    """
    result = preprocess_image(image_path)

    if not result["success"]:
        return result   # pass the error straight through

    # Convert RGB → Grayscale using OpenCV's weighted formula:
    # Y = 0.299·R + 0.587·G + 0.114·B
    gray = cv2.cvtColor(
        (result["face"] * 255).astype(np.uint8),   # back to uint8 for cvtColor
        cv2.COLOR_RGB2GRAY
    ).astype(np.float32) / 255.0                   # normalise again

    return {"success": True, "face": gray}


# ── Private helper functions ──────────────────────────────────────────────────
# These are internal building blocks used only by this module.
# They all return a dict with an "ok" key so callers can check
# the result without using try/except.

def _validate_path(image_path: str) -> dict:
    """
    Check that the path string is usable before we try to open anything.

    Checks performed:
    - image_path is a non-empty string
    - the file actually exists on disk
    - the file extension is in the allowed list from config.yaml
    """
    if not isinstance(image_path, str) or not image_path.strip():
        return {"ok": False, "error": "image_path must be a non-empty string."}

    path = pathlib.Path(image_path)

    if not path.exists():
        return {"ok": False, "error": f"File not found: '{image_path}'"}

    if not path.is_file():
        return {"ok": False, "error": f"Path is not a file: '{image_path}'"}

    extension = path.suffix.lower()   # e.g. ".JPG" → ".jpg"
    if extension not in _ALLOWED_EXT:
        return {
            "ok": False,
            "error": (
                f"Unsupported file extension '{extension}'. "
                f"Allowed: {sorted(_ALLOWED_EXT)}"
            ),
        }

    return {"ok": True}


def _load_image(image_path: str) -> dict:
    """
    Load an image from disk and convert it to RGB.

    Why not use cv2.imread directly?
    - cv2.imread loads images as BGR (Blue-Green-Red), not RGB.
    - We convert to RGB here once, so every module downstream
      always receives standard RGB arrays.
    - WEBP support requires OpenCV to be compiled with libwebp,
      which the standard opencv-python wheel includes.
    """
    # cv2.IMREAD_COLOR: load as 3-channel BGR, ignore any alpha channel.
    bgr_image = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if bgr_image is None:
        # cv2.imread returns None when it cannot decode the file.
        return {
            "ok": False,
            "error": (
                f"Could not read image file: '{image_path}'. "
                "The file may be corrupted or in an unsupported format."
            ),
        }

    # Convert BGR → RGB
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    return {"ok": True, "image": rgb_image}


def _detect_and_crop_face(rgb_image: np.ndarray) -> dict:
    """
    Detect the largest face in the image and return a cropped region.

    How Haar Cascade detection works (brief explanation):
    - The detector slides a small window across the image at multiple
      scales, looking for patterns that match the trained face model.
    - It returns a list of (x, y, width, height) bounding boxes.
    - We pick the largest box (by area) as the primary face.

    The face_margin (from config.yaml) adds extra pixels around the
    detected box so the crop includes the full face, not just the inner
    rectangle the detector found.

    Parameters
    ----------
    rgb_image : np.ndarray
        RGB image, uint8, shape (H, W, 3).

    Returns
    -------
    dict with:
        "ok"   (bool)
        "crop" (np.ndarray) — RGB crop, uint8, when ok is True.
        "error" (str)       — message when ok is False.
    """
    # Haar Cascade works on grayscale internally, so convert temporarily.
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    # detectMultiScale parameters:
    #   scaleFactor  — how much the image is reduced at each scale (1.1 = 10%)
    #   minNeighbors — how many overlapping detections are needed to confirm
    #                  a face (higher = fewer false positives)
    #   minSize      — ignore face candidates smaller than this (pixels)
    faces = _FACE_DETECTOR.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    # faces is either a numpy array of boxes, or an empty tuple if none found.
    if not isinstance(faces, np.ndarray) or len(faces) == 0:
        return {
            "ok": False,
            "error": (
                "No face detected in the image. "
                "Ensure the image contains a clearly visible frontal face."
            ),
        }

    # Pick the largest face by bounding-box area (width × height).
    # This handles group photos by focusing on the most prominent face.
    largest_face = max(faces, key=lambda box: box[2] * box[3])
    x, y, w, h = largest_face

    # Add margin, then clamp to image boundaries so we don't go out of bounds.
    img_h, img_w = rgb_image.shape[:2]
    x1 = max(0,     x - _FACE_MARGIN)
    y1 = max(0,     y - _FACE_MARGIN)
    x2 = min(img_w, x + w + _FACE_MARGIN)
    y2 = min(img_h, y + h + _FACE_MARGIN)

    face_crop = rgb_image[y1:y2, x1:x2]

    # Sanity check — crop should have non-zero area.
    if face_crop.size == 0:
        return {
            "ok": False,
            "error": "Face crop resulted in an empty region. Image may be too small.",
        }

    return {"ok": True, "crop": face_crop}
