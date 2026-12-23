"""
backend/ml/cnn_features.py
============================
Multi-CNN feature extractor for the Tri-Domain Forensic Fusion Deepfake Detector.

WHY MULTIPLE CNN BACKBONES?
─────────────────────────────
A single CNN trained on ImageNet learns to recognise objects, but its
intermediate feature maps also capture high-level facial structure:
  - Skin texture and colour consistency
  - Geometric proportions of facial features
  - Blending artefacts at face/hair/background boundaries

Using three different backbones is better than one because each
architecture learns a slightly different feature hierarchy:
  • ResNet-50      — deep residual network; strong spatial features (2048-d)
  • MobileNet-V2   — depthwise-separable convolutions; efficient edge/texture
                     features; lighter than ResNet (1280-d)
  • ShuffleNet-V2  — channel-shuffle operations; captures cross-channel
                     texture correlations; very lightweight (1024-d)

Concatenating all three gives a 4352-dimensional embedding that is richer
and more robust than any single backbone alone.

HOW EMBEDDINGS ARE EXTRACTED
──────────────────────────────
We use each network as a fixed feature extractor:
  1. Remove the final classification layer (the softmax head).
  2. Pass the face image through the remaining layers.
  3. Apply global average pooling to collapse spatial dimensions.
  4. The resulting flat vector is the embedding.

The weights are pretrained ImageNet weights provided by torchvision.
We do NOT fine-tune the networks here — that happens in a later stage.

IMPORTANT: PRETRAINED WEIGHTS REQUIRE AN INTERNET CONNECTION
─────────────────────────────────────────────────────────────
The first time you run this module, torchvision will automatically
download the pretrained weights from the PyTorch model hub:

  ResNet-50     ~98 MB   → ~/.cache/torch/hub/checkpoints/resnet50-*.pth
  MobileNet-V2  ~14 MB   → ~/.cache/torch/hub/checkpoints/mobilenet_v2-*.pth
  ShuffleNet-V2  ~9 MB   → ~/.cache/torch/hub/checkpoints/shufflenetv2_*.pth

After the first download the weights are cached locally — no internet
required on subsequent runs.

If the download fails (no internet, firewall, etc.) this module raises
a clear RuntimeError explaining exactly what failed.  It NEVER silently
pretends that random or uninitialised weights were loaded.

INPUT CONTRACT
──────────────
  • numpy ndarray, shape (224, 224, 3), dtype float32, values in [0.0, 1.0]
  • RGB channel order (the format produced by preprocessing.preprocess_image())

OUTPUT CONTRACT  (MultiCnnExtractor.extract)
─────────────────────────────────────────────
  • numpy ndarray, shape (4352,), dtype float32
  • No NaN, no Inf
  • Deterministic given the same input and the same model weights

FEATURE VECTOR LAYOUT
──────────────────────
  [    0 : 2048]  ResNet-50     embedding  (L2-normalised)
  [ 2048 : 3328]  MobileNet-V2  embedding  (L2-normalised)
  [ 3328 : 4352]  ShuffleNet-V2 embedding  (L2-normalised)
  Total = 4352

USAGE EXAMPLE
─────────────
  from backend.ml.cnn_features import MultiCnnExtractor

  extractor = MultiCnnExtractor()   # loads pretrained weights once
  feature_vec = extractor.extract(rgb_face_array)   # shape (4352,)
"""

import logging
import pathlib

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ── Lazy torch import ─────────────────────────────────────────────────────────
# torch and torchvision are large packages.  We import them inside
# functions / class methods rather than at module level so that the
# rest of the project can be imported (and tested) even on machines
# where PyTorch is not yet installed.
# The only thing at module level is the config load and the constants.

def _require_torch():
    """
    Import torch and torchvision, raising a clear ImportError if they
    are not installed.  Called at the top of every method that needs them.
    """
    try:
        import torch
        import torchvision
        return torch, torchvision
    except ImportError as exc:
        raise ImportError(
            "PyTorch and torchvision are required for CNN feature extraction "
            "but are not installed.\n\n"
            "Install the CPU-only build with:\n"
            "  pip install torch torchvision "
            "--index-url https://download.pytorch.org/whl/cpu\n\n"
            "For GPU (CUDA 12.1):\n"
            "  pip install torch torchvision "
            "--index-url https://download.pytorch.org/whl/cu121\n\n"
            f"Original error: {exc}"
        ) from exc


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
_CCFG = _CFG["cnn"]

_CONFIGURED_MODELS : list  = list(_CCFG["models"])
_DEVICE_CFG        : str   = str(_CCFG["device"])
_USE_PRETRAINED    : bool  = bool(_CCFG["use_pretrained"])
_IMAGENET_MEAN     : list  = list(_CCFG["imagenet_mean"])   # [0.485, 0.456, 0.406]
_IMAGENET_STD      : list  = list(_CCFG["imagenet_std"])    # [0.229, 0.224, 0.225]

# ── Known embedding dimensions (fixed by architecture) ────────────────────────
# These are the output dimensions of each backbone AFTER removing the
# classification head and applying global average pooling.
# They are architectural constants — they do not change with image size
# as long as the input is at least 32×32 pixels.
_EMBEDDING_DIMS : dict[str, int] = {
    "resnet50":      2048,   # layer4 → avgpool → flatten
    "mobilenet_v2":  1280,   # features → adaptive_avg_pool2d → flatten
    "shufflenet_v2": 1024,   # conv5 → mean(spatial) → flatten
}

# Total combined embedding dimension.
FEATURE_DIM : int = sum(
    _EMBEDDING_DIMS[m] for m in _CONFIGURED_MODELS
)
# With default config [resnet50, mobilenet_v2, shufflenet_v2]:
# FEATURE_DIM = 2048 + 1280 + 1024 = 4352


# ══════════════════════════════════════════════════════════════════════════════
# Device resolution
# ══════════════════════════════════════════════════════════════════════════════

def resolve_device(device_cfg: str = _DEVICE_CFG) -> "torch.device":
    """
    Resolve the configured device string to a torch.device object.

    Parameters
    ----------
    device_cfg : str
        "auto"  → use CUDA if available, otherwise CPU
        "cpu"   → always use CPU
        "cuda"  → use GPU; raises RuntimeError if no GPU found

    Returns
    -------
    torch.device
    """
    torch, _ = _require_torch()

    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("CNN device (auto): %s", device)
        return device

    if device_cfg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='cuda' was requested in config.yaml but no CUDA-capable "
                "GPU was found.  Change config.yaml → cnn.device to 'cpu' or "
                "'auto' to run on CPU."
            )
        return torch.device("cuda")

    if device_cfg == "cpu":
        return torch.device("cpu")

    raise ValueError(
        f"Unknown device '{device_cfg}' in config.yaml → cnn.device. "
        "Valid options: 'auto', 'cpu', 'cuda'."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Backbone builders
# ══════════════════════════════════════════════════════════════════════════════

def _build_resnet50(use_pretrained: bool) -> "torch.nn.Module":
    """
    Load ResNet-50 and remove the final fully-connected layer.

    Architecture after modification:
      Input → conv1 → bn1 → relu → maxpool
            → layer1 → layer2 → layer3 → layer4
            → avgpool                           ← outputs (B, 2048, 1, 1)
      [fc REMOVED]

    The avgpool output is then flattened to (B, 2048).

    Parameters
    ----------
    use_pretrained : bool
        True  → load ImageNet weights (downloads ~98 MB on first run).
        False → random weights (for tests without internet access).

    Returns
    -------
    torch.nn.Sequential — the backbone without the classification head.
    """
    torch, torchvision = _require_torch()
    from torchvision.models import resnet50, ResNet50_Weights
    import torch.nn as nn

    if use_pretrained:
        logger.info("Loading ResNet-50 with ImageNet pretrained weights ...")
        try:
            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained ResNet-50 weights.\n"
                "Check your internet connection or set "
                "config.yaml → cnn.use_pretrained: false for offline testing.\n"
                f"Underlying error: {exc}"
            ) from exc
    else:
        logger.warning(
            "ResNet-50 loaded WITHOUT pretrained weights (use_pretrained=false). "
            "Embeddings will be random and NOT suitable for real inference."
        )
        model = resnet50(weights=None)

    # Remove the classification head: keep everything up to (and including)
    # avgpool, then add a Flatten layer.
    backbone = nn.Sequential(
        model.conv1, model.bn1, model.relu, model.maxpool,
        model.layer1, model.layer2, model.layer3, model.layer4,
        model.avgpool,
        nn.Flatten(),          # (B, 2048, 1, 1) → (B, 2048)
    )
    return backbone


def _build_mobilenet_v2(use_pretrained: bool) -> "torch.nn.Module":
    """
    Load MobileNet-V2 and remove the final classifier.

    Architecture after modification:
      Input → features (inverted residuals)
            → adaptive_avg_pool2d                ← outputs (B, 1280, 1, 1)
      [classifier REMOVED]

    Flattened to (B, 1280).

    Parameters
    ----------
    use_pretrained : bool

    Returns
    -------
    torch.nn.Sequential — backbone without classifier.
    """
    torch, torchvision = _require_torch()
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    import torch.nn as nn

    if use_pretrained:
        logger.info("Loading MobileNet-V2 with ImageNet pretrained weights ...")
        try:
            model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained MobileNet-V2 weights.\n"
                f"Underlying error: {exc}"
            ) from exc
    else:
        logger.warning(
            "MobileNet-V2 loaded WITHOUT pretrained weights. "
            "Embeddings will be random."
        )
        model = mobilenet_v2(weights=None)

    # MobileNet-V2 structure: model.features + adaptive_avg_pool
    # The classifier is model.classifier — we drop it.
    backbone = nn.Sequential(
        model.features,
        nn.AdaptiveAvgPool2d((1, 1)),   # (B, 1280, H, W) → (B, 1280, 1, 1)
        nn.Flatten(),                    # → (B, 1280)
    )
    return backbone


def _build_shufflenet_v2(use_pretrained: bool) -> "torch.nn.Module":
    """
    Load ShuffleNet-V2 x1.0 and remove the final FC layer.

    Architecture after modification:
      Input → conv1 → stage2 → stage3 → stage4 → conv5
            → mean over spatial dims               ← outputs (B, 1024)
      [fc REMOVED]

    Parameters
    ----------
    use_pretrained : bool

    Returns
    -------
    torch.nn.Module — backbone without FC head.
    """
    torch, torchvision = _require_torch()
    from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
    import torch.nn as nn

    if use_pretrained:
        logger.info("Loading ShuffleNet-V2-x1.0 with ImageNet pretrained weights ...")
        try:
            model = shufflenet_v2_x1_0(
                weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained ShuffleNet-V2 weights.\n"
                f"Underlying error: {exc}"
            ) from exc
    else:
        logger.warning(
            "ShuffleNet-V2 loaded WITHOUT pretrained weights. "
            "Embeddings will be random."
        )
        model = shufflenet_v2_x1_0(weights=None)

    # ShuffleNet-V2 produces (B, 1024, H, W) after conv5.
    # We wrap it in a small module that applies global mean pooling.
    class _ShuffleNetBackbone(nn.Module):
        """ShuffleNet-V2 up to conv5, then global average pool."""
        def __init__(self, m):
            super().__init__()
            self.conv1   = m.conv1
            self.maxpool = m.maxpool
            self.stage2  = m.stage2
            self.stage3  = m.stage3
            self.stage4  = m.stage4
            self.conv5   = m.conv5

        def forward(self, x):
            x = self.conv1(x)
            x = self.maxpool(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            x = self.conv5(x)           # (B, 1024, H', W')
            x = x.mean([2, 3])          # global average pool → (B, 1024)
            return x

    return _ShuffleNetBackbone(model)


# ── Registry mapping config names → builder functions ─────────────────────────
_BACKBONE_BUILDERS : dict = {
    "resnet50":      _build_resnet50,
    "mobilenet_v2":  _build_mobilenet_v2,
    "shufflenet_v2": _build_shufflenet_v2,
}


# ══════════════════════════════════════════════════════════════════════════════
# ImageNet preprocessing transform
# ══════════════════════════════════════════════════════════════════════════════

def _make_imagenet_transform():
    """
    Build the standard ImageNet preprocessing pipeline.

    All torchvision ImageNet models expect:
      1. Input pixels in [0.0, 1.0] (float32 tensor, shape (3, H, W))
      2. Normalised with mean=[0.485, 0.456, 0.406]
                          std= [0.229, 0.224, 0.225]
      3. Spatial size: 224×224 (already guaranteed by preprocessing.py)

    We implement this as a simple function rather than a torchvision
    transform object to avoid importing torchvision at module load time.

    Returns
    -------
    Callable that takes a (H, W, 3) float32 numpy array and returns a
    (1, 3, H, W) float32 torch.Tensor on the correct device.
    """
    mean = np.array(_IMAGENET_MEAN, dtype=np.float32)   # (3,)
    std  = np.array(_IMAGENET_STD,  dtype=np.float32)   # (3,)

    def transform(rgb_face: np.ndarray, device) -> "torch.Tensor":
        """
        Parameters
        ----------
        rgb_face : np.ndarray  shape (H, W, 3), float32, values [0, 1]
        device   : torch.device

        Returns
        -------
        torch.Tensor  shape (1, 3, H, W), float32, on `device`
        """
        torch, _ = _require_torch()

        # Normalise: (pixel - mean) / std, applied channel-wise.
        normalised = (rgb_face - mean) / std          # (H, W, 3)

        # HWC → CHW, then add batch dimension → (1, 3, H, W)
        chw = normalised.transpose(2, 0, 1)           # (3, H, W)
        tensor = torch.from_numpy(
            np.ascontiguousarray(chw)
        ).unsqueeze(0).to(device)                     # (1, 3, H, W)

        return tensor

    return transform


# ══════════════════════════════════════════════════════════════════════════════
# MultiCnnExtractor class
# ══════════════════════════════════════════════════════════════════════════════

class MultiCnnExtractor:
    """
    Loads three pretrained CNN backbones and extracts concatenated embeddings.

    All three networks are loaded once at construction time.
    Subsequent calls to extract() are fast (pure forward pass, no training).

    Attributes
    ----------
    models_      : dict[str, nn.Module]  — loaded backbone modules
    device       : torch.device          — CPU or CUDA
    feature_dim  : int                   — total embedding dimension (4352)
    model_names  : list[str]             — names of loaded models
    pretrained   : bool                  — whether real weights were loaded

    Usage
    -----
    extractor = MultiCnnExtractor()
    vec = extractor.extract(rgb_face_224)   # shape (4352,)
    """

    def __init__(
        self,
        model_names : list[str] | None = None,
        device      : str              = _DEVICE_CFG,
        use_pretrained : bool          = _USE_PRETRAINED,
    ):
        """
        Parameters
        ----------
        model_names    : list[str] | None
            Backbones to load.  Defaults to config.yaml → cnn.models.
            Valid values: "resnet50", "mobilenet_v2", "shufflenet_v2".
        device         : str
            "auto" | "cpu" | "cuda"
        use_pretrained : bool
            True  → download/use real ImageNet weights (default).
            False → random weights; only for unit tests without internet.
                    The module logs a clear WARNING when this is False.
        """
        torch, _ = _require_torch()

        self.model_names   = list(model_names or _CONFIGURED_MODELS)
        self.pretrained    = use_pretrained
        self.device        = resolve_device(device)
        self._transform    = _make_imagenet_transform()

        # Validate model names before attempting any download.
        for name in self.model_names:
            if name not in _BACKBONE_BUILDERS:
                raise ValueError(
                    f"Unknown CNN model '{name}'. "
                    f"Supported: {sorted(_BACKBONE_BUILDERS.keys())}"
                )

        # Compute the combined output dimension for this set of models.
        self.feature_dim : int = sum(
            _EMBEDDING_DIMS[name] for name in self.model_names
        )

        # Build and load each backbone.
        self.models_ : dict = {}
        self._load_backbones()

    # ──────────────────────────────────────────────────────────────────────
    # Private: model loading
    # ──────────────────────────────────────────────────────────────────────

    def _load_backbones(self) -> None:
        """
        Instantiate each backbone, move it to the target device, and
        set it to eval() mode.

        eval() mode is critical:
          - Disables dropout (dropout randomly zeros activations during
            training; we want deterministic inference).
          - Uses running statistics in BatchNorm layers (not batch stats).
          - Without eval() the same image would produce different embeddings
            on each call — breaking the determinism guarantee.

        Random-weight reproducibility (use_pretrained=False):
          When use_pretrained=False each backbone is initialised with
          random weights from PyTorch's default initialisation functions.
          These functions consume the global PyTorch RNG state.  If we
          build a 3-model extractor and then a solo extractor, the solo
          backbone sees a different RNG state and gets different random
          weights → the slice of the 3-model vector does NOT match the
          solo vector.

          Fix: before building each backbone, snapshot the current RNG
          state, seed the RNG with a deterministic per-model seed, build
          the backbone, then restore the original RNG state.  This makes
          every backbone's random weights identical regardless of how many
          other backbones were built before it.

          This only applies when use_pretrained=False (test mode).  With
          real pretrained weights the weights are always loaded from the
          same checkpoint file, so they are already identical across
          independent extractor instances.
        """
        torch, _ = _require_torch()

        # Fixed per-model seeds ensure that backbone X always gets the same
        # random weights no matter which other backbones were built first.
        _MODEL_SEEDS = {
            "resnet50":      1000,
            "mobilenet_v2":  2000,
            "shufflenet_v2": 3000,
        }

        for name in self.model_names:
            builder = _BACKBONE_BUILDERS[name]

            if not self.pretrained:
                # Save the current RNG state so we can restore it after
                # building this backbone.  This prevents the seeding from
                # affecting any subsequent operations outside this loop.
                rng_state = torch.get_rng_state()
                torch.manual_seed(_MODEL_SEEDS.get(name, 0))

            backbone = builder(self.pretrained)

            if not self.pretrained:
                # Restore RNG state — other code is unaffected.
                torch.set_rng_state(rng_state)

            backbone = backbone.to(self.device)
            backbone.eval()              # deterministic inference mode
            self.models_[name] = backbone
            logger.info(
                "Loaded %s → device=%s  pretrained=%s",
                name, self.device, self.pretrained
            )

    # ──────────────────────────────────────────────────────────────────────
    # Public: single-image extraction
    # ──────────────────────────────────────────────────────────────────────

    def extract(self, rgb_face: np.ndarray) -> np.ndarray:
        """
        Extract the concatenated multi-CNN embedding for one face image.

        Parameters
        ----------
        rgb_face : np.ndarray
            Shape (224, 224, 3), dtype float32, values in [0.0, 1.0].
            RGB channel order — as produced by preprocessing.preprocess_image().

        Returns
        -------
        np.ndarray
            Shape (self.feature_dim,), dtype float32.
            Layout: [resnet50 | mobilenet_v2 | shufflenet_v2] (L2-normalised)

        Raises
        ------
        ValueError   if rgb_face is not a (H, W, 3) float32 array.
        RuntimeError if pretrained weights failed to load earlier.
        """
        torch, _ = _require_torch()
        _validate_rgb_input(rgb_face)

        tensor = self._transform(rgb_face, self.device)  # (1, 3, 224, 224)

        embeddings = []

        with torch.no_grad():
            # torch.no_grad() disables gradient computation entirely.
            # This halves memory usage and doubles speed during inference —
            # we never call .backward() here, so gradients are wasteful.
            for name in self.model_names:
                model = self.models_[name]
                emb   = model(tensor)                  # (1, D)
                emb_np = emb.squeeze(0).cpu().numpy()  # (D,)
                emb_np = _l2_normalise(emb_np)
                embeddings.append(emb_np)

        feature_vector = np.concatenate(embeddings).astype(np.float32)

        # Safety guard — replace any residual NaN/Inf with 0.
        feature_vector = np.nan_to_num(
            feature_vector, nan=0.0, posinf=0.0, neginf=0.0
        )

        return feature_vector

    def extract_batch(self, rgb_faces: list[np.ndarray]) -> np.ndarray:
        """
        Extract embeddings for a list of face images efficiently.

        Processes images one at a time (batch_size=1) to keep this module
        simple and memory-safe.  For large datasets, batching is handled
        by the caller.

        Parameters
        ----------
        rgb_faces : list of np.ndarray  each (224, 224, 3) float32

        Returns
        -------
        np.ndarray  shape (N, self.feature_dim), dtype float32
        """
        if not rgb_faces:
            raise ValueError("extract_batch() received an empty list.")

        embeddings = []
        for face in rgb_faces:
            embeddings.append(self.extract(face))

        return np.stack(embeddings)   # (N, feature_dim)

    def embedding_dims(self) -> dict[str, int]:
        """
        Return a dict mapping each model name to its embedding dimension.

        Example:
            {"resnet50": 2048, "mobilenet_v2": 1280, "shufflenet_v2": 1024}
        """
        return {name: _EMBEDDING_DIMS[name] for name in self.model_names}

    def __repr__(self) -> str:
        dims = self.embedding_dims()
        dim_str = " + ".join(f"{n}:{d}" for n, d in dims.items())
        return (
            f"MultiCnnExtractor("
            f"models={self.model_names}, "
            f"device={self.device}, "
            f"pretrained={self.pretrained}, "
            f"feature_dim={self.feature_dim} [{dim_str}])"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Module-level convenience function
# ══════════════════════════════════════════════════════════════════════════════

def load_extractor(
    model_names    : list[str] | None = None,
    device         : str              = _DEVICE_CFG,
    use_pretrained : bool             = _USE_PRETRAINED,
) -> MultiCnnExtractor:
    """
    Convenience wrapper: create and return a ready-to-use MultiCnnExtractor.

    Parameters
    ----------
    model_names    : list[str] | None  (defaults to config.yaml values)
    device         : str               "auto" | "cpu" | "cuda"
    use_pretrained : bool              True for real weights, False for tests

    Returns
    -------
    MultiCnnExtractor with all backbones loaded and ready.

    Example
    -------
    extractor = load_extractor()
    vec = extractor.extract(face_array)
    """
    return MultiCnnExtractor(
        model_names    = model_names,
        device         = device,
        use_pretrained = use_pretrained,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Private utility functions
# ══════════════════════════════════════════════════════════════════════════════

def _validate_rgb_input(arr: np.ndarray) -> None:
    """
    Validate that arr is a (H, W, 3) float32 numpy array.

    Raises
    ------
    ValueError with a descriptive message if validation fails.
    """
    if not isinstance(arr, np.ndarray):
        raise ValueError(
            f"Input must be a numpy ndarray, got {type(arr).__name__}. "
            "Use preprocessing.preprocess_image() to obtain the correct input."
        )
    if arr.ndim != 3:
        raise ValueError(
            f"Input must be 3-D (H, W, 3), got shape {arr.shape}. "
            "Use preprocessing.preprocess_image() — not preprocess_image_for_gray()."
        )
    if arr.shape[2] != 3:
        raise ValueError(
            f"Input must have 3 channels (RGB), got {arr.shape[2]} channels. "
            "Ensure the image is in RGB format."
        )
    if arr.dtype != np.float32:
        raise ValueError(
            f"Input dtype must be float32, got {arr.dtype}. "
            "Normalise pixel values to [0.0, 1.0] and cast to float32."
        )


def _l2_normalise(vec: np.ndarray) -> np.ndarray:
    """
    L2-normalise a 1-D vector.

    A zero vector (all activations zero) is returned unchanged —
    0 / ||0|| = NaN, which we avoid.
    """
    norm = np.linalg.norm(vec)
    if norm < 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)
