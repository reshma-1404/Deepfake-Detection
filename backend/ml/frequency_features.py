"""
backend/ml/frequency_features.py
==================================
Frequency-domain feature extractor for the Tri-Domain Deepfake Detector.

WHY FREQUENCY FEATURES?
────────────────────────
When a GAN (Generative Adversarial Network) synthesises a fake face it
leaves characteristic artefacts in the frequency domain that are often
invisible to the human eye:
  - Periodic grid patterns from upsampling layers appear as peaks in the
    FFT magnitude spectrum.
  - The energy distribution across frequency bands differs from real photos
    because real cameras have a natural 1/f spectral rolloff, while GANs
    tend to produce flatter or irregular spectra.
  - DCT coefficients (the same transform used in JPEG compression) capture
    block-level structure differences between real and generated images.

WHAT THIS MODULE DOES
──────────────────────
Takes a single grayscale face image (float32, shape 224×224, values in
[0.0, 1.0]) and returns a fixed-length numerical feature vector of
dimension 125.

INPUT CONTRACT
──────────────
  • numpy ndarray
  • dtype : float32
  • shape : (H, W) — grayscale, 2-D only
  • values : [0.0, 1.0]
  • Produced by preprocessing.preprocess_image_for_gray()

OUTPUT CONTRACT
────────────────
  • numpy ndarray, shape (125,), dtype float32
  • No NaN values
  • No Inf values
  • Deterministic: same input → identical output every time

FEATURE VECTOR LAYOUT  (total = 125)
──────────────────────────────────────
  [ 0: 3]  FFT global statistics          — mean, variance, energy of |F|
  [ 3: 6]  FFT band energies              — low, mid, high radial band energy
  [ 6: 9]  FFT energy ratios              — high/low, mid/low, high/mid
  [ 9:10]  FFT spectral entropy           — Shannon entropy of normalised |F|
  [10:13]  FFT log-magnitude stats        — mean, variance, energy of log(1+|F|)
  [13:29]  FFT radial mean profile        — 16-bin radial average of |F|
  [29:45]  FFT radial std  profile        — 16-bin radial std-dev of |F|
  [45:47]  FFT residual patch stats       — mean + std of high-freq corner patch
  [47:111] DCT top-64 coefficients        — 64 zig-zag low-freq DCT values
  [111:114] DCT global statistics         — mean, variance, energy of full DCT
  [114:117] DCT band energies             — low, mid, high block energies in DCT
  [117:125] DCT high-frequency statistics — 8 complementary high-freq stats

USAGE EXAMPLE
─────────────
  import numpy as np
  from backend.ml.frequency_features import extract_frequency_features

  # gray_face is a (224, 224) float32 array from preprocess_image_for_gray()
  feature_vector = extract_frequency_features(gray_face)
  print(feature_vector.shape)   # (125,)
"""

import pathlib
import logging

import numpy as np
from scipy.fft import dctn    # 2-D DCT — scipy ships this, no extra install
import yaml

# ── Logger ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Load config ───────────────────────────────────────────────────────────────
def _load_config() -> dict:
    this_file    = pathlib.Path(__file__).resolve()
    project_root = this_file.parent.parent.parent
    config_path  = project_root / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.yaml not found at: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

_CFG = _load_config()
_FREQ = _CFG["frequency"]

# Pull out every configurable value once at import time.
_LOG_SCALE          : bool  = bool(_FREQ["fft_log_scale"])
_LOW_CUTOFF         : float = float(_FREQ["fft_low_cutoff"])        # 0.1
_MID_CUTOFF         : float = float(_FREQ["fft_mid_cutoff"])        # 0.4
_RESIDUAL_PATCH     : int   = int(_FREQ["fft_residual_patch_size"]) # 8
_DCT_TOP_N          : int   = int(_FREQ["dct_top_coefficients"])    # 64
_RADIAL_BINS        : int   = 16   # number of radial profile bins (fixed)
_DCT_HF_STATS       : int   = 8    # complementary high-frequency DCT statistics

# ── Expected output dimension (used as a contract check) ─────────────────────
# Recomputed from the layout table in the module docstring.
# If you change any parameter above, update this number too.
FEATURE_DIM : int = (
    3          # FFT global stats
  + 3          # FFT band energies
  + 3          # FFT energy ratios
  + 1          # FFT spectral entropy
  + 3          # FFT log-magnitude stats
  + _RADIAL_BINS   # FFT radial mean profile  (16)
  + _RADIAL_BINS   # FFT radial std  profile  (16)
  + 2          # FFT residual patch stats
  + _DCT_TOP_N # DCT top-N zig-zag coefficients (64)
  + 3          # DCT global statistics
  + 3          # DCT band energies
  + _DCT_HF_STATS  # Complementary high-frequency DCT statistics (8)
)
# FEATURE_DIM == 125


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def extract_frequency_features(gray_face: np.ndarray) -> np.ndarray:
    """
    Compute the full 125-dimensional frequency feature vector from a
    preprocessed grayscale face image.

    Parameters
    ----------
    gray_face : np.ndarray
        Grayscale face image.
        • shape  : (H, W)  — any height/width, but (224, 224) is standard.
        • dtype  : float32 (values in [0.0, 1.0]).

    Returns
    -------
    np.ndarray
        Shape (125,), dtype float32.
        Guaranteed: no NaN, no Inf.

    Raises
    ------
    ValueError
        If gray_face is not a 2-D numpy array.
    """
    # ── Input validation ──────────────────────────────────────────────────
    if not isinstance(gray_face, np.ndarray):
        raise ValueError(
            f"gray_face must be a numpy ndarray, got {type(gray_face).__name__}."
        )
    if gray_face.ndim != 2:
        raise ValueError(
            f"gray_face must be 2-D (H, W), got shape {gray_face.shape}. "
            "Use preprocess_image_for_gray() to obtain the correct input."
        )

    # Work in float64 internally for numerical precision; cast to float32
    # only at the very end.
    img = gray_face.astype(np.float64)

    # ── Compute FFT and DCT representations ──────────────────────────────
    fft_magnitude, log_magnitude, centered = _compute_fft(img)
    dct_coeffs                             = _compute_dct(img)

    # ── Build feature groups ──────────────────────────────────────────────
    parts = [
        _fft_global_stats(fft_magnitude),          # [  0:  3]  3 features
        _fft_band_energies(fft_magnitude, img.shape),  # [  3:  6]  3 features
        _fft_energy_ratios(fft_magnitude, img.shape),  # [  6:  9]  3 features
        _fft_spectral_entropy(fft_magnitude),       # [  9: 10]  1 feature
        _fft_log_stats(log_magnitude),              # [ 10: 13]  3 features
        _fft_radial_profile(fft_magnitude),         # [ 13: 45] 32 features
        _fft_residual_patch(centered),              # [ 45: 47]  2 features
        _dct_top_coefficients(dct_coeffs),          # [ 47:111] 64 features
        _dct_global_stats(dct_coeffs),              # [111:114]  3 features
        _dct_band_energies(dct_coeffs),             # [114:117]  3 features
        _dct_high_frequency_stats(dct_coeffs),      # [117:125]  8 features
    ]

    # Concatenate all parts into one flat vector.
    feature_vector = np.concatenate(parts).astype(np.float32)

    # ── Safety: replace any NaN / Inf with 0.0 ───────────────────────────
    # This is a last-resort guard. Under normal operation no NaN/Inf should
    # appear, but edge cases (e.g. a completely black image) can produce
    # 0/0 divisions which numpy silently converts to NaN.
    feature_vector = np.nan_to_num(
        feature_vector,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    # ── Dimension contract check ──────────────────────────────────────────
    assert feature_vector.shape == (FEATURE_DIM,), (
        f"BUG: expected feature vector of length {FEATURE_DIM}, "
        f"got {feature_vector.shape[0]}."
    )

    logger.debug("Frequency features extracted, dim=%d", feature_vector.shape[0])
    return feature_vector


# ══════════════════════════════════════════════════════════════════════════════
# Private: FFT computation
# ══════════════════════════════════════════════════════════════════════════════

def _compute_fft(img: np.ndarray) -> tuple:
    """
    Compute the 2-D FFT of the image and return three representations.

    Returns
    -------
    fft_magnitude : np.ndarray  shape (H, W)
        Absolute value |F(u,v)| of the 2-D FFT.  This is the raw
        amplitude at each spatial frequency.

    log_magnitude : np.ndarray  shape (H, W)
        log(1 + |F(u,v)|).  Taking the log compresses the huge dynamic
        range of the FFT so the weaker high-frequency components are
        visible and numerically usable.

    centered : np.ndarray  shape (H, W)
        fftshift(log_magnitude) — shifts the zero-frequency (DC)
        component to the centre of the array.  This is the standard
        view used in spectral analysis and visualisation.

    How 2-D FFT works (brief):
    - np.fft.fft2 computes the Discrete Fourier Transform of the 2-D
      image.  Each element F(u,v) represents how much of the spatial
      frequency (u, v) cycles/pixel is present in the image.
    - Low frequencies (near the origin / centre after shift) = coarse
      structures, large regions of similar colour.
    - High frequencies (near the edges / corners) = fine detail, sharp
      edges, textures, noise, and GAN artefacts.
    """
    # np.fft.fft2 expects the full complex output; we take abs() for magnitude.
    fft_complex   = np.fft.fft2(img)
    fft_magnitude = np.abs(fft_complex)              # |F(u,v)|
    log_magnitude = np.log1p(fft_magnitude)          # log(1 + |F|)
    centered      = np.fft.fftshift(log_magnitude)   # DC at centre
    return fft_magnitude, log_magnitude, centered


def _compute_dct(img: np.ndarray) -> np.ndarray:
    """
    Compute the 2-D Type-II DCT (Discrete Cosine Transform) of the image.

    The DCT-II is the transform used inside JPEG compression.
    It expresses the image as a sum of cosine waves at different
    frequencies — like FFT but using only real numbers.

    scipy.fft.dctn with type=2, norm='ortho' produces an orthonormal
    transform so the energy is preserved: sum(dct**2) == sum(img**2).

    Returns
    -------
    np.ndarray  shape (H, W)  — DCT coefficient matrix.
    """
    return dctn(img, type=2, norm="ortho")


# ══════════════════════════════════════════════════════════════════════════════
# Private: FFT feature groups
# ══════════════════════════════════════════════════════════════════════════════

def _fft_global_stats(magnitude: np.ndarray) -> np.ndarray:
    """
    Features [0:3] — Global statistics of the FFT magnitude spectrum.

    These three scalars summarise the overall energy distribution
    across ALL spatial frequencies.

    Returned array (3 values):
      [0] spectral_mean     — average magnitude across all frequencies.
      [1] spectral_variance — variance of magnitudes; high variance means
                              the spectrum is uneven, with strong peaks
                              at specific frequencies (a GAN tell-tale).
      [2] spectral_energy   — total energy = sum of squared magnitudes.
                              Parseval's theorem: equals the total pixel
                              energy in the spatial domain.
    """
    flat = magnitude.ravel()  # flatten to 1-D for easy stats
    return np.array([
        np.mean(flat),       # spectral mean
        np.var(flat),        # spectral variance
        np.sum(flat ** 2),   # spectral energy
    ])


def _fft_band_energies(magnitude: np.ndarray, shape: tuple) -> np.ndarray:
    """
    Features [3:6] — Radial band energy (low / mid / high).

    We divide the FFT into three concentric rings centred on DC:
      • Low  band: radius  0        →  low_cutoff  × R_max
      • Mid  band: radius  low_cutoff × R_max  →  mid_cutoff × R_max
      • High band: radius  mid_cutoff × R_max  →  R_max (Nyquist)

    where R_max = half the shorter image dimension (Nyquist radius).

    Deepfakes often show abnormal energy in the high-frequency band
    because GAN upsampling layers introduce periodic artefacts there.

    Returned array (3 values):
      [0] low_energy    — energy in the low-frequency band
      [1] mid_energy    — energy in the mid-frequency band
      [2] high_energy   — energy in the high-frequency band
    """
    radii  = _radial_distance_map(shape)
    r_max  = min(shape) / 2.0    # Nyquist radius

    low_mask  = radii <= _LOW_CUTOFF * r_max
    mid_mask  = (radii >  _LOW_CUTOFF * r_max) & (radii <= _MID_CUTOFF * r_max)
    high_mask = radii >  _MID_CUTOFF * r_max

    sq = magnitude ** 2
    return np.array([
        np.sum(sq[low_mask]),
        np.sum(sq[mid_mask]),
        np.sum(sq[high_mask]),
    ])


def _fft_energy_ratios(magnitude: np.ndarray, shape: tuple) -> np.ndarray:
    """
    Features [6:9] — Energy ratios between frequency bands.

    Ratios are more informative than raw energies because they are
    scale-invariant (they don't depend on overall image brightness).

    Returned array (3 values):
      [0] high_low_ratio  = high_energy / (low_energy  + ε)
      [1] mid_low_ratio   = mid_energy  / (low_energy  + ε)
      [2] high_mid_ratio  = high_energy / (mid_energy  + ε)

    ε = 1e-10 prevents division by zero on pathological inputs
    (e.g. a completely black image where all energies are zero).
    """
    bands = _fft_band_energies(magnitude, shape)
    low, mid, high = bands[0], bands[1], bands[2]
    eps = 1e-10
    return np.array([
        high / (low  + eps),
        mid  / (low  + eps),
        high / (mid  + eps),
    ])


def _fft_spectral_entropy(magnitude: np.ndarray) -> np.ndarray:
    """
    Feature [9] — Shannon spectral entropy of the FFT magnitude spectrum.

    Spectral entropy measures how "spread out" or "uniform" the energy
    distribution is across frequencies.

    • High entropy → energy spread evenly across all frequencies
      (typical of natural photographs with diverse textures).
    • Low entropy  → energy concentrated in a few frequencies
      (can indicate periodic GAN artefacts or over-smooth regions).

    We normalise the magnitude spectrum to a probability distribution
    (sum = 1) and compute -Σ p·log(p+ε).

    Returned array (1 value):
      [0] spectral_entropy
    """
    flat = magnitude.ravel().astype(np.float64)
    total = flat.sum()
    if total < 1e-12:
        return np.array([0.0])          # entirely black image
    p    = flat / total                 # normalise to probability distribution
    eps  = 1e-12
    entropy = -np.sum(p * np.log(p + eps))
    return np.array([entropy])


def _fft_log_stats(log_magnitude: np.ndarray) -> np.ndarray:
    """
    Features [10:13] — Statistics of the log-magnitude spectrum.

    log(1 + |F|) compresses the huge dynamic range of the raw FFT,
    making weaker high-frequency components numerically comparable
    to the strong DC and low-frequency components.

    Returned array (3 values):
      [0] log_mean     — mean of log(1 + |F|)
      [1] log_variance — variance of log(1 + |F|)
      [2] log_energy   — sum of squared log-magnitude values
    """
    flat = log_magnitude.ravel()
    return np.array([
        np.mean(flat),
        np.var(flat),
        np.sum(flat ** 2),
    ])


def _fft_radial_profile(magnitude: np.ndarray) -> np.ndarray:
    """
    Features [13:45] — Radial mean and std profile (16 bins each = 32 values).

    We divide the FFT into 16 concentric annular rings of equal width
    and compute the mean and standard deviation of |F| in each ring.

    This produces a compact 1-D fingerprint of how the spectral energy
    falls off from DC (centre) to Nyquist (edge).

    Real photographs follow a characteristic 1/f rolloff (energy drops
    smoothly as frequency increases). GAN images often deviate from
    this rolloff, especially in mid-to-high frequency rings.

    Returned array (32 values):
      [0:16]  mean magnitude in each of the 16 radial bins
      [16:32] std  magnitude in each of the 16 radial bins
    """
    radii = _radial_distance_map(magnitude.shape)
    r_max = radii.max()
    if r_max < 1e-12:
        return np.zeros(_RADIAL_BINS * 2)

    # Normalise radii to [0, 1] then assign each pixel to a bin.
    norm_radii = radii / r_max
    bin_indices = np.clip(
        (norm_radii * _RADIAL_BINS).astype(int),
        0, _RADIAL_BINS - 1
    )

    means = np.zeros(_RADIAL_BINS)
    stds  = np.zeros(_RADIAL_BINS)

    for b in range(_RADIAL_BINS):
        pixels_in_bin = magnitude[bin_indices == b]
        if pixels_in_bin.size > 0:
            means[b] = np.mean(pixels_in_bin)
            stds[b]  = np.std(pixels_in_bin)
        # else: leave as 0.0 (bin had no pixels — only possible if image is tiny)

    return np.concatenate([means, stds])   # shape (32,)


def _fft_residual_patch(centered: np.ndarray) -> np.ndarray:
    """
    Features [45:47] — High-frequency residual patch statistics.

    The top-left corner of the centered FFT (after fftshift) contains
    the highest-frequency diagonal components.  GAN upsampling artefacts
    often concentrate here as bright spots.

    We extract an (R × R) patch from the top-left corner and compute:
      [0] patch_mean — average log-magnitude in that corner
      [1] patch_std  — standard deviation in that corner

    R = fft_residual_patch_size from config.yaml (default: 8).
    """
    R     = _RESIDUAL_PATCH
    patch = centered[:R, :R]   # top-left R×R corner
    flat  = patch.ravel()
    return np.array([
        np.mean(flat),
        np.std(flat),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# Private: DCT feature groups
# ══════════════════════════════════════════════════════════════════════════════

def _dct_top_coefficients(dct: np.ndarray) -> np.ndarray:
    """
    Features [47:111] — Top-64 DCT coefficients in zig-zag order.

    In JPEG compression the 2-D DCT coefficient matrix is read out in
    zig-zag order (top-left DC → diagonal traversal toward bottom-right).
    The first N coefficients capture the coarsest, most energetic structure.

    We extract the top _DCT_TOP_N coefficients from the full image DCT
    using zig-zag traversal.  These capture:
      - The DC level (overall brightness) in position [0, 0]
      - Low horizontal, vertical, and diagonal frequency components

    Returned array (_DCT_TOP_N values = 64 values).
    """
    zigzag_indices = _zigzag_indices(dct.shape, _DCT_TOP_N)
    return dct.ravel()[zigzag_indices].astype(np.float64)


def _dct_global_stats(dct: np.ndarray) -> np.ndarray:
    """
    Features [111:114] — Global statistics of the full DCT coefficient matrix.

    Returned array (3 values):
      [0] dct_mean     — mean of all DCT coefficients
      [1] dct_variance — variance of all coefficients
      [2] dct_energy   — sum of squared coefficients
                         (= total image energy by Parseval's theorem)
    """
    flat = dct.ravel()
    return np.array([
        np.mean(flat),
        np.var(flat),
        np.sum(flat ** 2),
    ])


def _dct_band_energies(dct: np.ndarray) -> np.ndarray:
    """
    Features [114:117] — DCT block band energies (low / mid / high).

    The DCT coefficient matrix has a natural spatial-frequency layout:
      • Top-left block     → low-frequency  (coarse structure)
      • Middle block       → mid-frequency  (edges, textures)
      • Bottom-right block → high-frequency (fine detail, noise)

    We divide the matrix into thirds along both axes and sum the
    squared coefficients in each third.

    Returned array (3 values):
      [0] dct_low_energy
      [1] dct_mid_energy
      [2] dct_high_energy
    """
    H, W = dct.shape
    h3, w3 = H // 3, W // 3

    low_block  = dct[:h3,    :w3]
    mid_block  = dct[h3:2*h3, w3:2*w3]
    high_block = dct[2*h3:,  2*w3:]

    return np.array([
        np.sum(low_block  ** 2),
        np.sum(mid_block  ** 2),
        np.sum(high_block ** 2),
    ])


def _dct_high_frequency_stats(dct: np.ndarray) -> np.ndarray:
    """
    Features [117:125] — Complementary high-frequency DCT statistics (8 values).

    While _dct_top_coefficients captures coarse low-frequency structure
    and _dct_band_energies computes aggregate block energies, generative models
    (GANs, diffusion upsamplers) leave characteristic high-frequency traces:
      - Upsampling kernels create resonant high-frequency spikes.
      - Checkerboard artifacts cause directional energy imbalances between
        horizontal and vertical high-frequency bands.
      - Synthesis smoothing alters the high-frequency amplitude distribution.

    We extract 8 complementary high-frequency descriptors:
      [0] high_mean_abs     — mean absolute amplitude in high-frequency block
      [1] high_std          — standard deviation in high-frequency block
      [2] high_max_abs      — peak absolute amplitude (detects resonant spikes)
      [3] high_energy_ratio — high block energy / (total DCT energy + ε)
      [4] high_low_ratio    — high block energy / (low block energy + ε)
      [5] high_horiz_energy — energy in high-horizontal frequency band
      [6] high_vert_energy  — energy in high-vertical frequency band
      [7] high_anisotropy   — high-horizontal energy / (high-vertical energy + ε)

    Returned array (8 values).
    """
    H, W = dct.shape
    h3, w3 = H // 3, W // 3

    if h3 == 0 or w3 == 0:
        return np.zeros(8, dtype=np.float64)

    low_block  = dct[:h3,    :w3]
    high_block = dct[2*h3:,  2*w3:]
    high_horiz = dct[:h3,    2*w3:]
    high_vert  = dct[2*h3:,  :w3]

    eps = 1e-10

    high_mean_abs     = float(np.mean(np.abs(high_block)))
    high_std          = float(np.std(high_block))
    high_max_abs      = float(np.max(np.abs(high_block))) if high_block.size > 0 else 0.0

    high_energy       = float(np.sum(high_block ** 2))
    low_energy        = float(np.sum(low_block ** 2))
    total_energy      = float(np.sum(dct ** 2))

    high_energy_ratio = high_energy / (total_energy + eps)
    high_low_ratio    = high_energy / (low_energy + eps)

    high_horiz_energy = float(np.sum(high_horiz ** 2))
    high_vert_energy  = float(np.sum(high_vert ** 2))
    high_anisotropy   = (high_horiz_energy + eps) / (high_vert_energy + eps)

    return np.array([
        high_mean_abs,
        high_std,
        high_max_abs,
        high_energy_ratio,
        high_low_ratio,
        high_horiz_energy,
        high_vert_energy,
        high_anisotropy,
    ], dtype=np.float64)



# ══════════════════════════════════════════════════════════════════════════════
# Private: geometry helpers
# ══════════════════════════════════════════════════════════════════════════════

def _radial_distance_map(shape: tuple) -> np.ndarray:
    """
    Build a 2-D array where each element is the distance of that pixel
    from the centre of the array (the DC component after fftshift).

    Used by band-energy and radial-profile functions.

    Example for a 4×4 array:
        centre = (1.5, 1.5)
        pixel at (0,0) has radius = sqrt(1.5²+1.5²) ≈ 2.12
        pixel at (1,2) has radius = sqrt(0.5²+0.5²) ≈ 0.71

    Parameters
    ----------
    shape : tuple (H, W)

    Returns
    -------
    np.ndarray  shape (H, W), float64 — radial distance from centre.
    """
    H, W    = shape
    cy, cx  = H / 2.0, W / 2.0     # centre coordinates
    y_idx   = np.arange(H) - cy    # distance from centre along Y axis
    x_idx   = np.arange(W) - cx    # distance from centre along X axis
    # np.meshgrid creates two 2-D grids so we can compute distance at every point
    xx, yy  = np.meshgrid(x_idx, y_idx)
    return np.sqrt(xx ** 2 + yy ** 2)


def _zigzag_indices(shape: tuple, n: int) -> np.ndarray:
    """
    Return the flat (ravelled) indices of the first n elements of a
    2-D array read in zig-zag order (top-left to bottom-right diagonal).

    This is the same traversal used by JPEG when serialising DCT blocks.

    Example for a 3×3 array:
        zig-zag order: (0,0),(0,1),(1,0),(2,0),(1,1),(0,2),(1,2),(2,1),(2,2)

    Parameters
    ----------
    shape : tuple (H, W) — shape of the 2-D DCT array
    n     : int          — how many indices to return

    Returns
    -------
    np.ndarray shape (min(n, H*W),) — flat indices in zig-zag order
    """
    H, W = shape
    indices = []

    # Each diagonal d contains elements where (row + col) == d.
    # For d even  → traverse the diagonal upward   (row decreases)
    # For d odd   → traverse the diagonal downward (row increases)
    for d in range(H + W - 1):
        if d % 2 == 0:
            # even diagonal: go upward along the diagonal
            r_start = min(d, H - 1)
            r_end   = max(0, d - W + 1)
            for r in range(r_start, r_end - 1, -1):
                c = d - r
                if 0 <= c < W:
                    indices.append(r * W + c)
        else:
            # odd diagonal: go downward along the diagonal
            r_start = max(0, d - W + 1)
            r_end   = min(d, H - 1)
            for r in range(r_start, r_end + 1):
                c = d - r
                if 0 <= c < W:
                    indices.append(r * W + c)

        if len(indices) >= n:
            break

    return np.array(indices[:n], dtype=np.intp)
