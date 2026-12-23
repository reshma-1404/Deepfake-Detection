"""
backend/ml/dataset_loader.py
=============================
Dataset loader and validator for the Tri-Domain Deepfake Detector.

WHAT THIS MODULE DOES
----------------------
Discovers image files in the expected dataset folder structure,
assigns class labels, validates the directory layout, and returns
clean, sorted, label-paired path lists ready for the training pipeline.

This module does NOT:
  - Load pixel data into memory
  - Extract features (frequency, BoVW, CNN)
  - Train any model
  - Call the preprocessing pipeline

Expected directory layout (configured in config.yaml):

  data/
  +-- train/
  |   +-- real/    <- images labelled 0
  |   +-- fake/    <- images labelled 1
  +-- val/
  |   +-- real/
  |   +-- fake/
  +-- test/
      +-- real/
      +-- fake/

LABEL MAPPING
--------------
  real = 0
  fake = 1

PUBLIC API
----------
  DatasetSplit    -- dataclass returned by load_split()
  DatasetError    -- exception raised on invalid directory structure

  load_split(split, cfg, verify_readable)
      -> DatasetSplit

  load_all_splits(cfg, splits, verify_readable)
      -> dict[str, DatasetSplit]

  validate_split(split, cfg)
      -> None  (raises DatasetError on any problem)

  get_split_stats(split_obj)
      -> dict  (counts, balance, paths summary)

USAGE EXAMPLE
--------------
  import yaml, pathlib
  from backend.ml.dataset_loader import load_split, validate_split

  with open("config.yaml") as f:
      cfg = yaml.safe_load(f)

  # Validate first (raises DatasetError with a clear message if broken)
  validate_split("train", cfg)

  # Load paths + labels
  split = load_split("train", cfg)
  for path, label in zip(split.paths, split.labels):
      print(path.name, "-> real" if label == 0 else "-> fake")
"""

import logging
import pathlib
from dataclasses import dataclass, field

import yaml

logger = logging.getLogger(__name__)

# ── Label constants ────────────────────────────────────────────────────────────
LABEL_REAL: int = 0
LABEL_FAKE: int = 1

# ── Valid split names ──────────────────────────────────────────────────────────
VALID_SPLITS = ("train", "val", "test")


# ==============================================================================
# Custom exception
# ==============================================================================

class DatasetError(ValueError):
    """
    Raised when the dataset directory layout is invalid or missing.

    Inherits from ValueError so it can be caught generically
    (e.g. in the training script with `except (ValueError, DatasetError)`).

    Always carries a human-readable message explaining exactly what
    is wrong and how to fix it.
    """


# ==============================================================================
# DatasetSplit dataclass
# ==============================================================================

@dataclass
class DatasetSplit:
    """
    A single dataset split (train / val / test) with paths and labels.

    Attributes
    ----------
    split : str
        Name of the split: "train", "val", or "test".
    paths : list[pathlib.Path]
        Absolute paths to image files, sorted lexicographically.
        Real images come first, fake images second (within each class
        they are sorted by filename).
    labels : list[int]
        Integer label for each path. 0 = real, 1 = fake.
        len(labels) == len(paths) always.
    n_real : int
        Number of real images in this split.
    n_fake : int
        Number of fake images in this split.
    skipped : list[str]
        Files that were found in the directory but skipped because:
          - extension not in the supported list
          - file is a .gitkeep placeholder
          - file could not be opened by cv2 (only when verify_readable=True)
        These are reported for transparency but do not cause an error.

    Notes
    -----
    paths and labels are guaranteed to have the same length.
    The ordering is deterministic: real images (sorted) then fake (sorted).
    """
    split   : str
    paths   : list = field(default_factory=list)
    labels  : list = field(default_factory=list)
    n_real  : int  = 0
    n_fake  : int  = 0
    skipped : list = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Total number of usable images in the split."""
        return len(self.paths)

    @property
    def n_total(self) -> int:
        """Alias for len(split)."""
        return len(self.paths)

    @property
    def is_balanced(self) -> bool:
        """True when real and fake counts are equal."""
        return self.n_real == self.n_fake

    @property
    def class_ratio(self) -> float:
        """
        Ratio of fake to real images.
        Returns 0.0 if there are no real images (avoids ZeroDivisionError).
        """
        if self.n_real == 0:
            return 0.0
        return self.n_fake / self.n_real

    def __repr__(self) -> str:
        return (
            f"DatasetSplit(split={self.split!r}, "
            f"n_real={self.n_real}, n_fake={self.n_fake}, "
            f"total={self.n_total}, skipped={len(self.skipped)})"
        )


# ==============================================================================
# Configuration helper
# ==============================================================================

def _load_config_if_needed(cfg: dict | None) -> dict:
    """
    Accept an already-loaded config dict, or load config.yaml from the
    project root if cfg is None.
    """
    if cfg is not None:
        return cfg

    this_file    = pathlib.Path(__file__).resolve()
    project_root = this_file.parent.parent.parent
    config_path  = project_root / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"config.yaml not found at: {config_path}. "
            "Run this module from the project root directory."
        )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _project_root(cfg: dict) -> pathlib.Path:
    """
    Return the absolute project root path.

    The project root is the parent of the backend/ directory.
    We use this to resolve relative dataset paths from config.yaml.
    """
    return pathlib.Path(__file__).resolve().parent.parent.parent


def _allowed_extensions(cfg: dict) -> frozenset:
    """
    Return the set of allowed image file extensions from config.yaml,
    all lowercased (e.g. {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}).
    """
    raw = cfg["dataset"].get("image_extensions", [".jpg", ".jpeg", ".png"])
    return frozenset(ext.lower() for ext in raw)


def _split_dirs(split: str, cfg: dict) -> tuple[pathlib.Path, pathlib.Path]:
    """
    Return the (real_dir, fake_dir) absolute paths for the given split.

    Paths are resolved relative to the project root.
    """
    root = _project_root(cfg)
    real_dir = root / cfg["dataset"][f"{split}_real"]
    fake_dir = root / cfg["dataset"][f"{split}_fake"]
    return real_dir, fake_dir


# ==============================================================================
# Core validation
# ==============================================================================

def validate_split(split: str, cfg: dict | None = None) -> None:
    """
    Validate the directory structure for one dataset split.

    Checks performed (in order):
      1. split name is one of "train", "val", "test"
      2. The real/ directory exists and is a directory
      3. The fake/ directory exists and is a directory

    Note: empty directories are NOT an error here.  A downstream check
    (e.g. in the training script) should verify that enough images exist.
    Use get_split_stats() or check DatasetSplit.n_total after load_split().

    Parameters
    ----------
    split : str
        One of "train", "val", "test".
    cfg : dict | None
        Loaded config.yaml dict, or None to auto-load.

    Raises
    ------
    DatasetError
        With a human-readable message describing exactly what is wrong.
    """
    cfg = _load_config_if_needed(cfg)

    # 1. Valid split name
    if split not in VALID_SPLITS:
        raise DatasetError(
            f"Unknown split name '{split}'. "
            f"Valid splits: {VALID_SPLITS}."
        )

    real_dir, fake_dir = _split_dirs(split, cfg)

    # 2. Real directory
    if not real_dir.exists():
        raise DatasetError(
            f"Real image directory not found for split '{split}'.\n"
            f"  Expected: {real_dir}\n"
            f"  Create this directory and place real face images inside."
        )
    if not real_dir.is_dir():
        raise DatasetError(
            f"Expected a directory for real images but found a file:\n"
            f"  {real_dir}"
        )

    # 3. Fake directory
    if not fake_dir.exists():
        raise DatasetError(
            f"Fake image directory not found for split '{split}'.\n"
            f"  Expected: {fake_dir}\n"
            f"  Create this directory and place deepfake images inside."
        )
    if not fake_dir.is_dir():
        raise DatasetError(
            f"Expected a directory for fake images but found a file:\n"
            f"  {fake_dir}"
        )


# ==============================================================================
# Image discovery helpers
# ==============================================================================

def _discover_images(
    directory: pathlib.Path,
    allowed_ext: frozenset,
    verify_readable: bool,
) -> tuple[list[pathlib.Path], list[str]]:
    """
    Walk one directory (non-recursively) and return sorted valid image paths.

    Parameters
    ----------
    directory       The folder to scan.
    allowed_ext     Set of lowercase extensions to accept (e.g. {'.jpg'}).
    verify_readable If True, attempt cv2.imread() on each file to confirm
                    it can actually be decoded.  Slower but thorough.

    Returns
    -------
    (valid_paths, skipped_names)
        valid_paths   -- sorted list of accepted pathlib.Path objects
        skipped_names -- list of filenames that were found but skipped,
                         with a short reason string appended
    """
    valid   : list[pathlib.Path] = []
    skipped : list[str]          = []

    # Iterate deterministically: sort all entries before processing.
    try:
        entries = sorted(directory.iterdir())
    except PermissionError as exc:
        raise DatasetError(
            f"Cannot read directory {directory}: {exc}"
        ) from exc

    for entry in entries:
        if not entry.is_file():
            continue   # skip sub-directories silently

        name = entry.name

        # Always skip Git placeholder files
        if name == ".gitkeep":
            continue

        ext = entry.suffix.lower()

        # Extension check
        if ext not in allowed_ext:
            skipped.append(f"{name}  [unsupported extension '{ext}']")
            continue

        # Optional readability check
        if verify_readable:
            import cv2  # lazy import — only needed when verify_readable=True
            img = cv2.imread(str(entry), cv2.IMREAD_COLOR)
            if img is None:
                skipped.append(f"{name}  [cv2 cannot decode file]")
                continue

        valid.append(entry)

    return valid, skipped


def _check_no_duplicates(paths: list[pathlib.Path], split: str) -> None:
    """
    Raise DatasetError if any path appears more than once in the list.

    Duplicate paths within a split would silently double-count images
    during feature extraction and corrupt training statistics.
    """
    seen = set()
    for p in paths:
        resolved = p.resolve()
        if resolved in seen:
            raise DatasetError(
                f"Duplicate image path found in split '{split}':\n"
                f"  {p}\n"
                f"  Each image must appear exactly once per split."
            )
        seen.add(resolved)


# ==============================================================================
# Public: load_split
# ==============================================================================

def load_split(
    split          : str,
    cfg            : dict | None = None,
    verify_readable: bool        = False,
) -> DatasetSplit:
    """
    Discover and return all valid image paths and labels for one split.

    Steps:
      1. Validate the directory structure (calls validate_split).
      2. Scan real/ and fake/ for supported image files.
      3. Skip .gitkeep placeholders and unsupported extensions.
      4. Optionally verify each file is readable by OpenCV.
      5. Check for duplicate paths within the split.
      6. Return a DatasetSplit with sorted paths and integer labels.

    Parameters
    ----------
    split : str
        One of "train", "val", "test".
    cfg : dict | None
        Loaded config.yaml dict, or None to auto-load from project root.
    verify_readable : bool
        If True, open every image with cv2.imread to confirm it is a
        valid image file (not just a file with the right extension).
        This is slower -- recommended for final validation runs, not
        for every training launch.
        Default: False.

    Returns
    -------
    DatasetSplit
        .paths  -- list[pathlib.Path], absolute, sorted, duplicate-free
        .labels -- list[int], same length as paths (0=real, 1=fake)
        .n_real -- int
        .n_fake -- int
        .skipped -- list[str] of filenames that were excluded with reason

    Raises
    ------
    DatasetError
        If directories are missing, inaccessible, or duplicates are found.
    """
    cfg        = _load_config_if_needed(cfg)
    allowed    = _allowed_extensions(cfg)

    # Validate directory structure first -- raises DatasetError if broken
    validate_split(split, cfg)

    real_dir, fake_dir = _split_dirs(split, cfg)

    # Discover real images
    real_paths, real_skipped = _discover_images(real_dir, allowed, verify_readable)
    # Discover fake images
    fake_paths, fake_skipped = _discover_images(fake_dir, allowed, verify_readable)

    # Build combined path + label lists.
    # Order: all real images (sorted) then all fake images (sorted).
    # Both sub-lists are already sorted by _discover_images.
    all_paths  = real_paths  + fake_paths
    all_labels = [LABEL_REAL] * len(real_paths) + [LABEL_FAKE] * len(fake_paths)
    all_skipped = [
        f"real/{name}" for name in real_skipped
    ] + [
        f"fake/{name}" for name in fake_skipped
    ]

    # Duplicate check (guards against symlinks or mis-configured paths)
    _check_no_duplicates(all_paths, split)

    split_obj = DatasetSplit(
        split   = split,
        paths   = all_paths,
        labels  = all_labels,
        n_real  = len(real_paths),
        n_fake  = len(fake_paths),
        skipped = all_skipped,
    )

    logger.info(
        "Loaded split '%s': real=%d  fake=%d  total=%d  skipped=%d",
        split, split_obj.n_real, split_obj.n_fake,
        split_obj.n_total, len(split_obj.skipped),
    )
    if all_skipped:
        logger.debug(
            "Skipped files in '%s' split:\n%s",
            split, "\n".join(f"  {s}" for s in all_skipped),
        )

    return split_obj


# ==============================================================================
# Public: load_all_splits
# ==============================================================================

def load_all_splits(
    cfg            : dict | None         = None,
    splits         : tuple[str, ...]     = VALID_SPLITS,
    verify_readable: bool                = False,
) -> dict[str, DatasetSplit]:
    """
    Load multiple splits at once.

    Parameters
    ----------
    cfg             : dict | None
    splits          : tuple of split names to load (default: all three)
    verify_readable : bool

    Returns
    -------
    dict mapping split name -> DatasetSplit
    Only splits that could be loaded successfully are included.
    Splits whose directories do not exist raise DatasetError as normal.

    Example
    -------
    all_data = load_all_splits(cfg)
    train    = all_data["train"]
    val      = all_data["val"]
    """
    cfg    = _load_config_if_needed(cfg)
    result = {}
    for split in splits:
        result[split] = load_split(split, cfg, verify_readable)
    return result


# ==============================================================================
# Public: get_split_stats
# ==============================================================================

def get_split_stats(split_obj: DatasetSplit) -> dict:
    """
    Return a summary dictionary for a loaded DatasetSplit.

    The returned dict is suitable for logging or saving to a JSON run-log.

    Parameters
    ----------
    split_obj : DatasetSplit

    Returns
    -------
    dict with keys:
        split        -- str
        n_real       -- int
        n_fake       -- int
        n_total      -- int
        n_skipped    -- int
        is_balanced  -- bool
        class_ratio  -- float   (fake / real, or 0.0 if no real images)
        extensions   -- dict mapping extension -> count
        first_real   -- str | None   (filename of first real image)
        first_fake   -- str | None   (filename of first fake image)
    """
    # Count file extensions present
    ext_counts: dict[str, int] = {}
    for p in split_obj.paths:
        ext = p.suffix.lower()
        ext_counts[ext] = ext_counts.get(ext, 0) + 1

    real_paths = [p for p, l in zip(split_obj.paths, split_obj.labels)
                  if l == LABEL_REAL]
    fake_paths = [p for p, l in zip(split_obj.paths, split_obj.labels)
                  if l == LABEL_FAKE]

    return {
        "split":       split_obj.split,
        "n_real":      split_obj.n_real,
        "n_fake":      split_obj.n_fake,
        "n_total":     split_obj.n_total,
        "n_skipped":   len(split_obj.skipped),
        "is_balanced": split_obj.is_balanced,
        "class_ratio": round(split_obj.class_ratio, 4),
        "extensions":  ext_counts,
        "first_real":  real_paths[0].name if real_paths else None,
        "first_fake":  fake_paths[0].name if fake_paths else None,
    }
