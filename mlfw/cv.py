"""
mlfw.cv -- Computer-vision pipeline implemented from scratch (NumPy only).

Part 6/8 of the ML framework mega-project.  No OpenCV, no scikit-image,
no PIL in the implementation path: every operator below is written out
explicitly so its arithmetic can be inspected, unit-tested and taught.

Contents
--------
1.  Validation helpers and dtype/range conventions.
2.  Colour conversion      : grayscale (luminance / average / lightness),
                             gray -> RGB, channel split / merge, invert.
3.  Geometry               : bilinear & nearest resize, crop, centre crop,
                             random crop, padding, flips, transpose,
                             rotation by an arbitrary angle (bilinear,
                             optional canvas expansion), translation.
4.  Photometric ops        : brightness, contrast, gamma, threshold
                             (fixed + Otsu), normalisation (min-max,
                             z-score, mean/std) and its inverse.
5.  Filtering              : generic 2-D convolution / correlation,
                             Gaussian kernel + separable Gaussian blur,
                             box blur, median filter, sharpening.
6.  Edges                  : Sobel, Prewitt, Scharr, Laplacian,
                             gradient magnitude / orientation,
                             non-maximum suppression (Canny stage),
                             double-threshold hysteresis (Canny stage).
7.  Histogram              : histogram, CDF, histogram equalisation,
                             CLAHE-style tiled equalisation with bilinear
                             blending between tile mappings.
8.  HOG features           : Dalal-Triggs Histogram of Oriented Gradients
                             (unsigned orientations, trilinear-ish spatial
                             + orientation voting, block normalisation
                             L2 / L2-Hys / L1 / L1-sqrt).
9.  Synthetic shapes data  : circles / squares / triangles rendered
                             programmatically (supersampled anti-aliasing,
                             random pose, scale, intensity, background,
                             Gaussian + salt-and-pepper noise), a Dataset
                             container and a mini-batch loader.
10. Classifier             : MLP from scratch (He init, ReLU, softmax
                             cross-entropy, Adam, mini-batch SGD, L2,
                             dropout at train time) trained on HOG
                             features, plus a tiny CNN (two conv/ReLU/max-pool
                             stages -> dense) also from scratch.
11. Metrics & benchmark    : accuracy, confusion matrix, per-class
                             precision / recall / F1, and
                             ``run_cv_benchmark`` which trains, evaluates
                             and writes ``results/cv_benchmark.json``.

Conventions
-----------
* Images are ``numpy.ndarray`` of shape ``(H, W)`` (gray) or
  ``(H, W, C)`` with ``C in {1, 3}``; batches are ``(N, H, W)`` or
  ``(N, H, W, C)`` where a function says so.
* Pixel arithmetic is done in float64 internally.  Operators that are
  conceptually range-preserving clip to the input's nominal range only
  when ``clip=True`` (the default for uint8 inputs).
* All randomness flows through ``numpy.random.Generator`` objects that
  callers can seed; nothing here touches the global RNG.

The shapes dataset is SYNTHETIC, GENERATED data.  Accuracy numbers
produced by the benchmark describe performance on that generated
distribution only and must be labelled as such wherever reported.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    # colour
    "to_grayscale", "gray_to_rgb", "split_channels", "merge_channels",
    "invert",
    # geometry
    "resize_bilinear", "resize_nearest", "resize", "crop", "center_crop",
    "random_crop", "pad_image", "flip_horizontal", "flip_vertical",
    "transpose_image", "rotate_image", "translate_image",
    # photometric
    "adjust_brightness", "adjust_contrast", "adjust_gamma", "threshold",
    "otsu_threshold", "normalize_minmax", "normalize_zscore",
    "normalize_mean_std", "denormalize_mean_std", "normalize",
    # filtering / edges
    "convolve2d", "correlate2d", "gaussian_kernel_1d", "gaussian_kernel_2d",
    "gaussian_blur", "box_blur", "median_filter", "sharpen",
    "sobel_edges", "prewitt_edges", "scharr_edges", "laplacian_edges",
    "gradient_magnitude_orientation", "non_maximum_suppression",
    "hysteresis_threshold", "canny_edges",
    # histogram
    "histogram", "histogram_cdf", "equalize_histogram", "clahe",
    # HOG
    "hog_features", "hog_descriptor_length",
    # data
    "SHAPE_CLASSES", "render_shape", "generate_shapes_dataset",
    "ShapesDataset", "DataLoader", "train_test_split_indices",
    # models / metrics
    "MLPClassifier", "TinyCNNClassifier", "accuracy_score",
    "confusion_matrix", "classification_report",
    # benchmark
    "run_cv_benchmark",
]

SHAPE_CLASSES: Tuple[str, str, str] = ("circle", "square", "triangle")


# ---------------------------------------------------------------------------
# 1. Validation helpers
# ---------------------------------------------------------------------------

def _as_image(img: np.ndarray, name: str = "img") -> np.ndarray:
    """Validate that ``img`` looks like a single image; return it as array."""
    arr = np.asarray(img)
    if arr.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2-D (H,W) or 3-D (H,W,C), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} has a zero-sized spatial dimension: {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise ValueError(f"{name} channel count must be 1, 3 or 4, got {arr.shape[2]}")
    return arr


def _as_gray(img: np.ndarray, name: str = "img") -> np.ndarray:
    """Return a 2-D float64 grayscale view/copy of ``img``."""
    arr = _as_image(img, name)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            arr = to_grayscale(arr)
    return arr.astype(np.float64, copy=False)


def _maybe_clip(out: np.ndarray, src: np.ndarray, clip: bool) -> np.ndarray:
    """Clip ``out`` to [0, 255] and cast back when ``src`` was uint8."""
    if clip and src.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out


def _check_kernel_size(ksize: int, name: str = "ksize") -> int:
    if not isinstance(ksize, (int, np.integer)) or int(ksize) < 1:
        raise ValueError(f"{name} must be a positive integer, got {ksize!r}")
    return int(ksize)


# ---------------------------------------------------------------------------
# 2. Colour conversion
# ---------------------------------------------------------------------------

# ITU-R BT.601 luma coefficients (the ones OpenCV / PIL use for RGB->gray).
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float64)
# ITU-R BT.709 coefficients, offered as an alternative.
_LUMA_709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def to_grayscale(img: np.ndarray, method: str = "luminance") -> np.ndarray:
    """Convert an ``(H, W, 3)`` (or RGBA) image to ``(H, W)`` grayscale.

    Parameters
    ----------
    method:
        ``"luminance"``  BT.601 weighted sum 0.299R + 0.587G + 0.114B.
        ``"luminance709"`` BT.709 weighted sum.
        ``"average"``    plain channel mean.
        ``"lightness"``  (max + min) / 2 per pixel (HSL lightness).
        ``"max"``        per-pixel channel maximum (value in HSV).

    A 2-D input is returned unchanged (as a copy); a single-channel
    ``(H, W, 1)`` input is squeezed.  uint8 in -> uint8 out.
    """
    arr = _as_image(img)
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] == 1:
        return arr[:, :, 0].copy()
    rgb = arr[:, :, :3].astype(np.float64)
    if method == "luminance":
        gray = rgb @ _LUMA
    elif method == "luminance709":
        gray = rgb @ _LUMA_709
    elif method == "average":
        gray = rgb.mean(axis=2)
    elif method == "lightness":
        gray = 0.5 * (rgb.max(axis=2) + rgb.min(axis=2))
    elif method == "max":
        gray = rgb.max(axis=2)
    else:
        raise ValueError(
            f"unknown grayscale method {method!r}; expected luminance, "
            "luminance709, average, lightness or max"
        )
    return _maybe_clip(gray, arr, clip=True)


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    """Stack a ``(H, W)`` grayscale image into ``(H, W, 3)`` RGB."""
    arr = _as_image(img)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            return arr.copy()
        arr = arr[:, :, 0]
    return np.stack([arr, arr, arr], axis=2)


def split_channels(img: np.ndarray) -> List[np.ndarray]:
    """Split ``(H, W, C)`` into a list of ``C`` arrays of shape ``(H, W)``."""
    arr = _as_image(img)
    if arr.ndim == 2:
        return [arr.copy()]
    return [arr[:, :, c].copy() for c in range(arr.shape[2])]


def merge_channels(channels: Sequence[np.ndarray]) -> np.ndarray:
    """Inverse of :func:`split_channels`; all channels must share HxW."""
    if len(channels) == 0:
        raise ValueError("merge_channels needs at least one channel")
    chans = [np.asarray(c) for c in channels]
    shape = chans[0].shape
    if len(shape) != 2:
        raise ValueError(f"each channel must be 2-D, got {shape}")
    for c in chans[1:]:
        if c.shape != shape:
            raise ValueError(f"channel shape mismatch: {shape} vs {c.shape}")
    if len(chans) == 1:
        return chans[0][:, :, None].copy()
    return np.stack(chans, axis=2)


def invert(img: np.ndarray, max_value: Optional[float] = None) -> np.ndarray:
    """Photographic negative: ``max_value - img`` (255 for uint8, else 1.0
    when the data look like [0, 1] floats, else the observed maximum)."""
    arr = _as_image(img)
    if max_value is None:
        if arr.dtype == np.uint8:
            max_value = 255.0
        elif float(np.max(arr)) <= 1.0 + 1e-9:
            max_value = 1.0
        else:
            max_value = float(np.max(arr))
    out = float(max_value) - arr.astype(np.float64)
    return _maybe_clip(out, arr, clip=True)


# ---------------------------------------------------------------------------
# 3. Geometry
# ---------------------------------------------------------------------------

def _resize_weights(in_size: int, out_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear sampling plan for one axis.

    Uses the half-pixel convention (align_corners=False, as in
    TensorFlow / OpenCV): output pixel ``i`` samples the input at
    ``(i + 0.5) * in_size / out_size - 0.5``, clamped to the border.
    Returns ``(lo_index, hi_index, frac)`` arrays of length ``out_size``.
    """
    scale = in_size / float(out_size)
    pos = (np.arange(out_size, dtype=np.float64) + 0.5) * scale - 0.5
    pos = np.clip(pos, 0.0, in_size - 1.0)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, in_size - 1)
    frac = pos - lo
    return lo, hi, frac


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize to ``(out_h, out_w)`` with bilinear interpolation.

    Implemented separably: interpolate rows, then columns, which is
    exactly equivalent to full 2-D bilinear sampling but O(H*W) with a
    small constant.  Works for gray and colour images.
    """
    arr = _as_image(img)
    if out_h < 1 or out_w < 1:
        raise ValueError(f"output size must be positive, got {(out_h, out_w)}")
    src = arr.astype(np.float64)
    squeeze = src.ndim == 2
    if squeeze:
        src = src[:, :, None]
    in_h, in_w, _ = src.shape
    if (in_h, in_w) == (out_h, out_w):
        out = src.copy()
    else:
        lo_y, hi_y, fy = _resize_weights(in_h, out_h)
        rows = src[lo_y] * (1.0 - fy)[:, None, None] + src[hi_y] * fy[:, None, None]
        lo_x, hi_x, fx = _resize_weights(in_w, out_w)
        out = rows[:, lo_x] * (1.0 - fx)[None, :, None] + rows[:, hi_x] * fx[None, :, None]
    if squeeze:
        out = out[:, :, 0]
    return _maybe_clip(out, arr, clip=True)


def resize_nearest(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize to ``(out_h, out_w)`` with nearest-neighbour sampling."""
    arr = _as_image(img)
    if out_h < 1 or out_w < 1:
        raise ValueError(f"output size must be positive, got {(out_h, out_w)}")
    in_h, in_w = arr.shape[:2]
    ys = np.clip(((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int64), 0, in_h - 1)
    xs = np.clip(((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int64), 0, in_w - 1)
    return arr[np.ix_(ys, xs)] if arr.ndim == 2 else arr[ys][:, xs]


def resize(img: np.ndarray, out_h: int, out_w: int, method: str = "bilinear") -> np.ndarray:
    """Dispatching resize; ``method`` is ``"bilinear"`` or ``"nearest"``."""
    if method == "bilinear":
        return resize_bilinear(img, out_h, out_w)
    if method == "nearest":
        return resize_nearest(img, out_h, out_w)
    raise ValueError(f"unknown resize method {method!r}")


def crop(img: np.ndarray, top: int, left: int, height: int, width: int) -> np.ndarray:
    """Crop the ``height x width`` window whose corner is ``(top, left)``.

    The window must lie fully inside the image; use :func:`pad_image`
    first if an out-of-bounds crop is intended.
    """
    arr = _as_image(img)
    h, w = arr.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("crop height/width must be positive")
    if top < 0 or left < 0 or top + height > h or left + width > w:
        raise ValueError(
            f"crop window top={top} left={left} {height}x{width} exceeds image {h}x{w}"
        )
    return arr[top:top + height, left:left + width].copy()


def center_crop(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Crop the central ``height x width`` region."""
    arr = _as_image(img)
    h, w = arr.shape[:2]
    if height > h or width > w:
        raise ValueError(f"center_crop {height}x{width} larger than image {h}x{w}")
    top = (h - height) // 2
    left = (w - width) // 2
    return crop(arr, top, left, height, width)


def random_crop(
    img: np.ndarray,
    height: int,
    width: int,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Uniformly random crop; returns ``(patch, (top, left))`` so the
    same window can be applied to a mask / label map."""
    arr = _as_image(img)
    h, w = arr.shape[:2]
    if height > h or width > w:
        raise ValueError(f"random_crop {height}x{width} larger than image {h}x{w}")
    rng = rng if rng is not None else np.random.default_rng()
    top = int(rng.integers(0, h - height + 1))
    left = int(rng.integers(0, w - width + 1))
    return crop(arr, top, left, height, width), (top, left)


def pad_image(
    img: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    mode: str = "constant",
    constant_value: float = 0.0,
) -> np.ndarray:
    """Pad spatial borders.  ``mode``: constant / edge (replicate) /
    reflect (mirror without repeating the border pixel)."""
    arr = _as_image(img)
    pads = [(pad_top, pad_bottom), (pad_left, pad_right)]
    if any(p < 0 for pair in pads for p in pair):
        raise ValueError("pad amounts must be non-negative")
    if arr.ndim == 3:
        pads.append((0, 0))
    if mode == "constant":
        return np.pad(arr, pads, mode="constant", constant_values=constant_value)
    if mode in ("edge", "reflect"):
        return np.pad(arr, pads, mode=mode)
    raise ValueError(f"unknown pad mode {mode!r}")


def flip_horizontal(img: np.ndarray) -> np.ndarray:
    """Mirror left-right (reverse column order)."""
    return _as_image(img)[:, ::-1].copy()


def flip_vertical(img: np.ndarray) -> np.ndarray:
    """Mirror top-bottom (reverse row order)."""
    return _as_image(img)[::-1, :].copy()


def transpose_image(img: np.ndarray) -> np.ndarray:
    """Transpose spatial axes (reflect across the main diagonal)."""
    arr = _as_image(img)
    axes = (1, 0) if arr.ndim == 2 else (1, 0, 2)
    return np.transpose(arr, axes).copy()


def _bilinear_sample(src: np.ndarray, ys: np.ndarray, xs: np.ndarray,
                     fill: float = 0.0) -> np.ndarray:
    """Sample ``src`` (H, W, C) float64 at floating coordinates.

    Coordinates outside ``[0, H-1] x [0, W-1]`` produce ``fill``; the
    blend weights of out-of-bounds neighbours are dropped rather than
    renormalised, so edges fade toward ``fill`` exactly as in standard
    warp implementations with a constant border.
    """
    h, w, _ = src.shape
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0)[:, :, None]
    fx = (xs - x0)[:, :, None]
    out = np.full(ys.shape + (src.shape[2],), float(fill), dtype=np.float64)
    acc = np.zeros_like(out)
    weight_sum = np.zeros(ys.shape + (1,), dtype=np.float64)
    for dy in (0, 1):
        for dx in (0, 1):
            yy = y0 + dy
            xx = x0 + dx
            wy = fy if dy else (1.0 - fy)
            wx = fx if dx else (1.0 - fx)
            weight = wy * wx
            valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            yc = np.clip(yy, 0, h - 1)
            xc = np.clip(xx, 0, w - 1)
            contrib = src[yc, xc] * weight
            acc += np.where(valid[:, :, None], contrib, 0.0)
            weight_sum += np.where(valid[:, :, None], weight, 0.0)
    # Where some neighbours were out of bounds, blend toward fill.
    out = acc + float(fill) * (1.0 - weight_sum)
    return out


def rotate_image(
    img: np.ndarray,
    angle_degrees: float,
    expand: bool = False,
    fill: float = 0.0,
    center: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Rotate by ``angle_degrees`` counter-clockwise (image convention:
    positive angles rotate the content counter-clockwise on screen).

    Inverse mapping with bilinear sampling: every output pixel is mapped
    back into the source, so there are no holes.  With ``expand=True``
    the canvas grows to contain the whole rotated image; otherwise the
    output keeps the input size and corners may be clipped / filled.
    Multiples of 90 degrees are exact (no interpolation blur) when the
    centre aligns with the pixel grid.
    """
    arr = _as_image(img)
    src = arr.astype(np.float64)
    squeeze = src.ndim == 2
    if squeeze:
        src = src[:, :, None]
    h, w, _ = src.shape
    theta = math.radians(float(angle_degrees))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    if expand:
        out_w = int(math.ceil(abs(w * cos_t) + abs(h * sin_t)))
        out_h = int(math.ceil(abs(w * sin_t) + abs(h * cos_t)))
    else:
        out_h, out_w = h, w
    cx_in, cy_in = center if center is not None else ((w - 1) / 2.0, (h - 1) / 2.0)
    cx_out, cy_out = (out_w - 1) / 2.0, (out_h - 1) / 2.0
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    dx = xx - cx_out
    dy = yy - cy_out
    # Inverse rotation (rotate sampling grid by -theta).  y grows
    # downward in image coordinates, hence the sign pattern below,
    # which yields a visual counter-clockwise rotation for theta > 0.
    src_x = cos_t * dx - sin_t * dy + cx_in
    src_y = sin_t * dx + cos_t * dy + cy_in
    out = _bilinear_sample(src, src_y, src_x, fill=fill)
    if squeeze:
        out = out[:, :, 0]
    return _maybe_clip(out, arr, clip=True)


def translate_image(img: np.ndarray, dy: float, dx: float, fill: float = 0.0) -> np.ndarray:
    """Shift content by ``(dy, dx)`` pixels (sub-pixel, bilinear)."""
    arr = _as_image(img)
    src = arr.astype(np.float64)
    squeeze = src.ndim == 2
    if squeeze:
        src = src[:, :, None]
    h, w, _ = src.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    out = _bilinear_sample(src, yy - float(dy), xx - float(dx), fill=fill)
    if squeeze:
        out = out[:, :, 0]
    return _maybe_clip(out, arr, clip=True)


# ---------------------------------------------------------------------------
# 4. Photometric operations and normalisation
# ---------------------------------------------------------------------------

def adjust_brightness(img: np.ndarray, delta: float) -> np.ndarray:
    """Add ``delta`` to every pixel (in the image's own units)."""
    arr = _as_image(img)
    return _maybe_clip(arr.astype(np.float64) + float(delta), arr, clip=True)


def adjust_contrast(img: np.ndarray, factor: float, pivot: Optional[float] = None) -> np.ndarray:
    """Scale deviations from ``pivot`` (default: image mean) by ``factor``.

    ``factor > 1`` increases contrast, ``0 < factor < 1`` decreases it,
    ``factor == 0`` yields a flat image at the pivot.
    """
    arr = _as_image(img)
    src = arr.astype(np.float64)
    if pivot is None:
        pivot = float(src.mean())
    return _maybe_clip((src - pivot) * float(factor) + pivot, arr, clip=True)


def adjust_gamma(img: np.ndarray, gamma: float, max_value: Optional[float] = None) -> np.ndarray:
    """Gamma correction ``max * (x / max) ** gamma``; gamma < 1 brightens."""
    arr = _as_image(img)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if max_value is None:
        max_value = 255.0 if arr.dtype == np.uint8 else 1.0
    src = np.clip(arr.astype(np.float64) / float(max_value), 0.0, None)
    return _maybe_clip((src ** float(gamma)) * float(max_value), arr, clip=True)


def threshold(
    img: np.ndarray,
    thresh: float,
    max_value: float = 255.0,
    invert_output: bool = False,
) -> np.ndarray:
    """Binarise: pixels ``> thresh`` become ``max_value``, else 0
    (swapped when ``invert_output``)."""
    arr = _as_image(img)
    src = arr.astype(np.float64)
    out = np.where(src > float(thresh), float(max_value), 0.0)
    if invert_output:
        out = float(max_value) - out
    return _maybe_clip(out, arr, clip=True)


def otsu_threshold(img: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: the level maximising between-class variance.

    Computed from the histogram in O(bins) via cumulative sums.  For a
    constant image the single present value is returned.
    """
    gray = _as_gray(img)
    lo, hi = float(gray.min()), float(gray.max())
    if hi == lo:
        return lo
    counts, edges = np.histogram(gray, bins=bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    prob = counts.astype(np.float64) / counts.sum()
    omega = np.cumsum(prob)                      # class-0 weight
    mu = np.cumsum(prob * centers)               # class-0 first moment
    mu_total = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.where(denom > 0, (mu_total * omega - mu) ** 2 / np.maximum(denom, 1e-30), 0.0)
    return float(centers[int(np.argmax(between))])


def normalize_minmax(img: np.ndarray, out_min: float = 0.0, out_max: float = 1.0) -> np.ndarray:
    """Linearly stretch the observed range onto ``[out_min, out_max]``.
    A constant image maps to ``out_min`` everywhere."""
    arr = np.asarray(img, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi == lo:
        return np.full(arr.shape, float(out_min), dtype=np.float64)
    return out_min + (arr - lo) * (out_max - out_min) / (hi - lo)


def normalize_zscore(img: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Zero-mean / unit-variance normalisation using the image's own
    statistics (per channel for colour images)."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 3:
        mean = arr.mean(axis=(0, 1), keepdims=True)
        std = arr.std(axis=(0, 1), keepdims=True)
    else:
        mean, std = arr.mean(), arr.std()
    return (arr - mean) / (std + eps)


def normalize_mean_std(
    img: np.ndarray,
    mean: Sequence[float] | float,
    std: Sequence[float] | float,
    scale: float = 255.0,
) -> np.ndarray:
    """Standard preprocessing: ``(img / scale - mean) / std`` per channel.

    With the defaults this is the ImageNet-style pipeline when
    ``mean=(0.485, 0.456, 0.406)`` and ``std=(0.229, 0.224, 0.225)``.
    Pass ``scale=1.0`` for images already in [0, 1].
    """
    arr = np.asarray(img, dtype=np.float64) / float(scale)
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    if np.any(std_arr == 0):
        raise ValueError("std must be non-zero")
    return (arr - mean_arr) / std_arr


def denormalize_mean_std(
    img: np.ndarray,
    mean: Sequence[float] | float,
    std: Sequence[float] | float,
    scale: float = 255.0,
) -> np.ndarray:
    """Exact inverse of :func:`normalize_mean_std`."""
    arr = np.asarray(img, dtype=np.float64)
    return (arr * np.asarray(std, dtype=np.float64) + np.asarray(mean, dtype=np.float64)) * float(scale)


def normalize(img: np.ndarray, method: str = "minmax", **kwargs) -> np.ndarray:
    """Dispatching normalisation: ``minmax`` / ``zscore`` / ``mean_std``."""
    if method == "minmax":
        return normalize_minmax(img, **kwargs)
    if method == "zscore":
        return normalize_zscore(img, **kwargs)
    if method == "mean_std":
        return normalize_mean_std(img, **kwargs)
    raise ValueError(f"unknown normalize method {method!r}")


# ---------------------------------------------------------------------------
# 5. Filtering: convolution, Gaussian / box / median blur, sharpening
# ---------------------------------------------------------------------------

def _pad_for_kernel(src: np.ndarray, kh: int, kw: int, border: str) -> np.ndarray:
    """Pad (H, W, C) float image so a kh x kw kernel can centre everywhere."""
    pad_h, pad_w = kh // 2, kw // 2
    # Even kernels: extra pad goes on the bottom/right (documented choice).
    pads = [(pad_h, kh - 1 - pad_h), (pad_w, kw - 1 - pad_w), (0, 0)]
    if border == "constant":
        return np.pad(src, pads, mode="constant")
    if border in ("edge", "reflect"):
        return np.pad(src, pads, mode=border)
    if border == "wrap":
        return np.pad(src, pads, mode="wrap")
    raise ValueError(f"unknown border mode {border!r}")


def correlate2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """2-D cross-correlation (kernel NOT flipped) -- what most CV
    libraries call "filtering".  Same-size output.

    Implemented by accumulating shifted copies of the padded image,
    which is exact and fast enough for the small kernels used here
    (3x3 .. 15x15).  Colour images are filtered per channel.
    """
    arr = _as_image(img)
    ker = np.asarray(kernel, dtype=np.float64)
    if ker.ndim != 2 or ker.size == 0:
        raise ValueError(f"kernel must be a non-empty 2-D array, got {ker.shape}")
    src = arr.astype(np.float64)
    squeeze = src.ndim == 2
    if squeeze:
        src = src[:, :, None]
    h, w, _ = src.shape
    kh, kw = ker.shape
    padded = _pad_for_kernel(src, kh, kw, border)
    out = np.zeros_like(src)
    for i in range(kh):
        for j in range(kw):
            if ker[i, j] != 0.0:
                out += ker[i, j] * padded[i:i + h, j:j + w, :]
    if squeeze:
        out = out[:, :, 0]
    return out


def convolve2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect") -> np.ndarray:
    """True 2-D convolution: correlation with the kernel rotated 180°."""
    ker = np.asarray(kernel, dtype=np.float64)
    if ker.ndim != 2:
        raise ValueError("kernel must be 2-D")
    return correlate2d(img, ker[::-1, ::-1], border=border)


def gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian kernel of length ``ksize``.

    ``sigma <= 0`` selects the OpenCV rule of thumb
    ``sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8``.
    """
    ksize = _check_kernel_size(ksize)
    if sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8
    radius = ksize // 2
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    # For even ksize the sample grid is asymmetric by construction;
    # arange above yields ksize points when ksize is odd (the norm).
    if len(x) != ksize:
        x = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    """2-D Gaussian kernel as the outer product of the 1-D kernel
    (the Gaussian is separable, which :func:`gaussian_blur` exploits)."""
    k1 = gaussian_kernel_1d(ksize, sigma)
    return np.outer(k1, k1)


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 0.0,
                  border: str = "reflect") -> np.ndarray:
    """Gaussian blur via two separable 1-D passes: O(H*W*ksize) instead
    of O(H*W*ksize^2), with identical results."""
    arr = _as_image(img)
    k1 = gaussian_kernel_1d(ksize, sigma)
    tmp = correlate2d(arr, k1[None, :], border=border)
    out = correlate2d(tmp, k1[:, None], border=border)
    return _maybe_clip(out, arr, clip=True)


def box_blur(img: np.ndarray, ksize: int = 3, border: str = "reflect") -> np.ndarray:
    """Uniform (mean) blur with a ``ksize x ksize`` window, separable."""
    arr = _as_image(img)
    ksize = _check_kernel_size(ksize)
    k1 = np.full(ksize, 1.0 / ksize)
    tmp = correlate2d(arr, k1[None, :], border=border)
    out = correlate2d(tmp, k1[:, None], border=border)
    return _maybe_clip(out, arr, clip=True)


def median_filter(img: np.ndarray, ksize: int = 3, border: str = "reflect") -> np.ndarray:
    """Median filter: replaces each pixel by the median of its
    ``ksize x ksize`` neighbourhood.  Excellent against salt-and-pepper
    noise while preserving step edges.  Per channel for colour."""
    arr = _as_image(img)
    ksize = _check_kernel_size(ksize)
    if ksize % 2 == 0:
        raise ValueError("median_filter ksize must be odd")
    src = arr.astype(np.float64)
    squeeze = src.ndim == 2
    if squeeze:
        src = src[:, :, None]
    h, w, c = src.shape
    padded = _pad_for_kernel(src, ksize, ksize, border)
    # Stack every shifted window, then take the median over the stack.
    windows = np.stack(
        [padded[i:i + h, j:j + w, :] for i in range(ksize) for j in range(ksize)],
        axis=0,
    )
    out = np.median(windows, axis=0)
    if squeeze:
        out = out[:, :, 0]
    return _maybe_clip(out, arr, clip=True)


def sharpen(img: np.ndarray, amount: float = 1.0, ksize: int = 5,
            sigma: float = 0.0) -> np.ndarray:
    """Unsharp masking: ``img + amount * (img - gaussian_blur(img))``."""
    arr = _as_image(img)
    src = arr.astype(np.float64)
    blurred = gaussian_blur(src, ksize=ksize, sigma=sigma)
    out = src + float(amount) * (src - blurred)
    return _maybe_clip(out, arr, clip=True)


# ---------------------------------------------------------------------------
# 6. Edge detection
# ---------------------------------------------------------------------------

_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
_SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
_PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
_PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
_SCHARR_X = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64)
_SCHARR_Y = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float64)
_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
_LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)


def gradient_magnitude_orientation(gx: np.ndarray, gy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(magnitude, orientation_degrees)`` from x/y gradients.
    Orientation is signed, in (-180, 180], measured from the +x axis."""
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    magnitude = np.hypot(gx, gy)
    orientation = np.degrees(np.arctan2(gy, gx))
    return magnitude, orientation


def _edge_operator(img: np.ndarray, kx: np.ndarray, ky: np.ndarray,
                   border: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gray = _as_gray(img)
    gx = correlate2d(gray, kx, border=border)
    gy = correlate2d(gray, ky, border=border)
    magnitude, orientation = gradient_magnitude_orientation(gx, gy)
    return gx, gy, magnitude, orientation


def sobel_edges(img: np.ndarray, border: str = "reflect") -> Dict[str, np.ndarray]:
    """Sobel gradients.  Returns dict with ``gx``, ``gy``, ``magnitude``
    and ``orientation`` (degrees).  Sobel = derivative [-1,0,1] smoothed
    by [1,2,1] in the perpendicular direction, hence good noise
    behaviour for a 3x3 operator."""
    gx, gy, mag, ori = _edge_operator(img, _SOBEL_X, _SOBEL_Y, border)
    return {"gx": gx, "gy": gy, "magnitude": mag, "orientation": ori}


def prewitt_edges(img: np.ndarray, border: str = "reflect") -> Dict[str, np.ndarray]:
    """Prewitt gradients (uniform [1,1,1] smoothing instead of Sobel's
    [1,2,1]); same return dict as :func:`sobel_edges`."""
    gx, gy, mag, ori = _edge_operator(img, _PREWITT_X, _PREWITT_Y, border)
    return {"gx": gx, "gy": gy, "magnitude": mag, "orientation": ori}


def scharr_edges(img: np.ndarray, border: str = "reflect") -> Dict[str, np.ndarray]:
    """Scharr gradients: optimised rotational symmetry vs Sobel."""
    gx, gy, mag, ori = _edge_operator(img, _SCHARR_X, _SCHARR_Y, border)
    return {"gx": gx, "gy": gy, "magnitude": mag, "orientation": ori}


def laplacian_edges(img: np.ndarray, eight_connected: bool = False,
                    border: str = "reflect") -> np.ndarray:
    """Laplacian (second derivative) response; zero-crossings mark edges.
    Very noise-sensitive -- blur first (that combination is LoG)."""
    gray = _as_gray(img)
    kernel = _LAPLACIAN_8 if eight_connected else _LAPLACIAN
    return correlate2d(gray, kernel, border=border)


def non_maximum_suppression(magnitude: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Thin edges to 1-pixel ridges (Canny stage 2).

    Each pixel survives only if its magnitude is >= both neighbours
    along the gradient direction, quantised to 0/45/90/135 degrees.
    Border pixels are suppressed.
    """
    mag = np.asarray(magnitude, dtype=np.float64)
    ori = np.mod(np.asarray(orientation, dtype=np.float64), 180.0)
    h, w = mag.shape
    out = np.zeros_like(mag)
    if h < 3 or w < 3:
        return out
    centre = mag[1:-1, 1:-1]
    o = ori[1:-1, 1:-1]
    # Neighbour pairs for the four quantised directions.
    pairs = [
        ((o < 22.5) | (o >= 157.5), mag[1:-1, :-2], mag[1:-1, 2:]),      # horizontal grad
        ((o >= 22.5) & (o < 67.5), mag[:-2, 2:], mag[2:, :-2]),          # diagonal /
        ((o >= 67.5) & (o < 112.5), mag[:-2, 1:-1], mag[2:, 1:-1]),      # vertical grad
        ((o >= 112.5) & (o < 157.5), mag[:-2, :-2], mag[2:, 2:]),        # diagonal \
    ]
    keep = np.zeros_like(centre, dtype=bool)
    for mask, n1, n2 in pairs:
        keep |= mask & (centre >= n1) & (centre >= n2)
    out[1:-1, 1:-1] = np.where(keep, centre, 0.0)
    return out


def hysteresis_threshold(magnitude: np.ndarray, low: float, high: float) -> np.ndarray:
    """Double-threshold hysteresis (Canny stage 3).

    Pixels >= ``high`` are definite edges; pixels in ``[low, high)``
    survive only when 8-connected (through other weak pixels) to a
    definite edge.  Implemented as iterative dilation of the strong
    mask constrained to the weak mask -- simple and exact.
    Returns a boolean edge map.
    """
    if low < 0 or high < low:
        raise ValueError(f"need 0 <= low <= high, got low={low} high={high}")
    mag = np.asarray(magnitude, dtype=np.float64)
    strong = mag >= high
    weak = (mag >= low) & ~strong
    accepted = strong.copy()
    # Grow accepted region into weak pixels until fixpoint.
    while True:
        padded = np.pad(accepted, 1, mode="constant")
        dilated = np.zeros_like(accepted)
        for dy in range(3):
            for dx in range(3):
                dilated |= padded[dy:dy + accepted.shape[0], dx:dx + accepted.shape[1]]
        new = accepted | (dilated & weak)
        if np.array_equal(new, accepted):
            return accepted
        accepted = new


def canny_edges(
    img: np.ndarray,
    low: Optional[float] = None,
    high: Optional[float] = None,
    blur_ksize: int = 5,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """Full Canny pipeline: Gaussian blur -> Sobel -> non-maximum
    suppression -> hysteresis.  Default thresholds are 10% / 30% of the
    maximum suppressed magnitude.  Returns a boolean edge map."""
    gray = _as_gray(img)
    blurred = gaussian_blur(gray, ksize=blur_ksize, sigma=blur_sigma)
    edges = sobel_edges(blurred)
    suppressed = non_maximum_suppression(edges["magnitude"], edges["orientation"])
    peak = float(suppressed.max()) if suppressed.size else 0.0
    if high is None:
        high = 0.3 * peak
    if low is None:
        low = 0.1 * peak
    if peak == 0.0:
        return np.zeros(gray.shape, dtype=bool)
    return hysteresis_threshold(suppressed, float(low), float(high))


# ---------------------------------------------------------------------------
# 7. Histogram and equalisation
# ---------------------------------------------------------------------------

def histogram(img: np.ndarray, bins: int = 256,
              value_range: Optional[Tuple[float, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(counts, bin_edges)`` for a grayscale image.

    Default range is (0, 255) for uint8-like data and the observed
    (min, max) otherwise.
    """
    gray = _as_gray(img)
    if value_range is None:
        value_range = (0.0, 255.0) if float(gray.max()) > 1.0 else (0.0, 1.0)
    counts, edges = np.histogram(gray, bins=bins, range=value_range)
    return counts.astype(np.int64), edges


def histogram_cdf(img: np.ndarray, bins: int = 256,
                  value_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Normalised cumulative distribution (length ``bins``, ends at 1)."""
    counts, _ = histogram(img, bins=bins, value_range=value_range)
    cdf = np.cumsum(counts).astype(np.float64)
    if cdf[-1] == 0:
        return np.zeros_like(cdf)
    return cdf / cdf[-1]


def _equalization_lut(gray: np.ndarray, bins: int = 256,
                      value_range: Tuple[float, float] = (0.0, 255.0)) -> np.ndarray:
    """Mapping LUT for histogram equalisation over ``value_range``.

    ``lut[v] = (cdf[v] - cdf_min) / (1 - cdf_min) * range`` where
    ``cdf_min`` is the CDF at the darkest *present* level; this keeps
    the darkest present pixel mapped to the bottom of the range
    instead of lifting it (the standard OpenCV formulation).
    """
    counts, _ = histogram(gray, bins=bins, value_range=value_range)
    cdf = np.cumsum(counts).astype(np.float64)
    total = cdf[-1]
    if total == 0:
        return np.linspace(value_range[0], value_range[1], bins)
    nonzero = cdf[cdf > 0]
    cdf_min = float(nonzero[0]) if nonzero.size else 0.0
    if total == cdf_min:  # constant image: identity mapping
        return np.linspace(value_range[0], value_range[1], bins)
    lut = (cdf - cdf_min) / (total - cdf_min)
    lut = np.clip(lut, 0.0, 1.0)
    return value_range[0] + lut * (value_range[1] - value_range[0])


def equalize_histogram(img: np.ndarray) -> np.ndarray:
    """Global histogram equalisation of a grayscale image.

    Spreads intensities so the output histogram is approximately
    uniform, maximising global contrast.  Colour input is converted
    to grayscale first (equalising channels independently would shift
    hues).  uint8 in -> uint8 out; float [0,1] in -> float [0,1] out.
    """
    arr = _as_image(img)
    gray = _as_gray(arr)
    if arr.dtype == np.uint8 or float(gray.max()) > 1.0:
        lut = _equalization_lut(gray, 256, (0.0, 255.0))
        idx = np.clip(np.rint(gray), 0, 255).astype(np.int64)
        out = lut[idx]
        return np.clip(np.rint(out), 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else out
    lut = _equalization_lut(gray, 256, (0.0, 1.0))
    idx = np.clip(np.rint(gray * 255.0), 0, 255).astype(np.int64)
    return lut[idx]


def clahe(img: np.ndarray, tile_grid: Tuple[int, int] = (8, 8),
          clip_limit: float = 2.0) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalisation (uint8 gray).

    The image is split into a ``tile_grid`` of tiles; each tile's
    histogram is clipped at ``clip_limit`` times the uniform level
    (excess redistributed uniformly -- this is what prevents noise
    amplification in flat regions), a LUT is built per tile, and each
    output pixel blends the four nearest tile LUTs bilinearly so no
    tile boundaries are visible.
    """
    arr = _as_image(img)
    gray = _as_gray(arr)
    if float(gray.max()) <= 1.0 and arr.dtype != np.uint8:
        gray = gray * 255.0
    h, w = gray.shape
    tiles_y, tiles_x = int(tile_grid[0]), int(tile_grid[1])
    if tiles_y < 1 or tiles_x < 1 or tiles_y > h or tiles_x > w:
        raise ValueError(f"tile_grid {tile_grid} incompatible with image {h}x{w}")
    tile_h = h / tiles_y
    tile_w = w / tiles_x
    idx = np.clip(np.rint(gray), 0, 255).astype(np.int64)

    # Per-tile clipped LUTs.
    luts = np.zeros((tiles_y, tiles_x, 256), dtype=np.float64)
    for ty in range(tiles_y):
        y0, y1 = int(round(ty * tile_h)), int(round((ty + 1) * tile_h))
        for tx in range(tiles_x):
            x0, x1 = int(round(tx * tile_w)), int(round((tx + 1) * tile_w))
            tile = idx[y0:y1, x0:x1]
            counts = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            limit = max(1.0, clip_limit * tile.size / 256.0)
            excess = np.sum(np.maximum(counts - limit, 0.0))
            counts = np.minimum(counts, limit) + excess / 256.0
            cdf = np.cumsum(counts)
            cdf_min = float(cdf[cdf > 0][0]) if np.any(cdf > 0) else 0.0
            if cdf[-1] > cdf_min:
                luts[ty, tx] = np.clip((cdf - cdf_min) / (cdf[-1] - cdf_min), 0, 1) * 255.0
            else:
                luts[ty, tx] = np.arange(256, dtype=np.float64)

    # Bilinear blend of tile LUTs, tile centres at (t + 0.5) * tile_size.
    fy = (np.arange(h) + 0.5) / tile_h - 0.5
    fx = (np.arange(w) + 0.5) / tile_w - 0.5
    y_lo = np.clip(np.floor(fy).astype(np.int64), 0, tiles_y - 1)
    x_lo = np.clip(np.floor(fx).astype(np.int64), 0, tiles_x - 1)
    y_hi = np.minimum(y_lo + 1, tiles_y - 1)
    x_hi = np.minimum(x_lo + 1, tiles_x - 1)
    wy = np.clip(fy - np.floor(fy), 0.0, 1.0)[:, None]
    wx = np.clip(fx - np.floor(fx), 0.0, 1.0)[None, :]
    # At the borders the "hi" tile equals the "lo" tile; force weight 0
    # there so border pixels use their own tile's LUT exactly.
    wy = np.where((y_hi == y_lo)[:, None], 0.0, wy)
    wx = np.where((x_hi == x_lo)[None, :], 0.0, wx)

    def gather(ty_idx: np.ndarray, tx_idx: np.ndarray) -> np.ndarray:
        # luts[ty, tx, pixel_value] for every pixel.
        return luts[ty_idx[:, None], tx_idx[None, :], idx]

    top = gather(y_lo, x_lo) * (1 - wx) + gather(y_lo, x_hi) * wx
    bottom = gather(y_hi, x_lo) * (1 - wx) + gather(y_hi, x_hi) * wx
    out = top * (1 - wy) + bottom * wy
    if arr.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out / 255.0 if float(np.max(_as_gray(arr))) <= 1.0 else out


# ---------------------------------------------------------------------------
# 8. HOG -- Histogram of Oriented Gradients (Dalal & Triggs, 2005)
# ---------------------------------------------------------------------------

def hog_descriptor_length(
    image_shape: Tuple[int, int],
    cell_size: Tuple[int, int] = (8, 8),
    block_size: Tuple[int, int] = (2, 2),
    block_stride: Tuple[int, int] = (1, 1),
    num_bins: int = 9,
) -> int:
    """Length of the descriptor :func:`hog_features` will produce."""
    h, w = image_shape
    cells_y, cells_x = h // cell_size[0], w // cell_size[1]
    blocks_y = (cells_y - block_size[0]) // block_stride[0] + 1
    blocks_x = (cells_x - block_size[1]) // block_stride[1] + 1
    if blocks_y < 1 or blocks_x < 1:
        raise ValueError(
            f"image {image_shape} too small for cell {cell_size} / block {block_size}"
        )
    return int(blocks_y * blocks_x * block_size[0] * block_size[1] * num_bins)


def _cell_histograms(
    magnitude: np.ndarray,
    orientation_deg: np.ndarray,
    cell_size: Tuple[int, int],
    num_bins: int,
) -> np.ndarray:
    """Vote gradient magnitudes into per-cell orientation histograms.

    Unsigned orientations in [0, 180).  Each pixel splits its vote
    linearly between the two nearest bin centres (orientation
    interpolation), which removes bin-boundary aliasing.  Pixels in the
    right/bottom remainder strip (image not divisible by cell size)
    are ignored, matching common implementations.
    """
    h, w = magnitude.shape
    ch, cw = cell_size
    cells_y, cells_x = h // ch, w // cw
    mag = magnitude[:cells_y * ch, :cells_x * cw]
    ori = np.mod(orientation_deg[:cells_y * ch, :cells_x * cw], 180.0)
    bin_width = 180.0 / num_bins
    # Position in "bin centre" coordinates: bin b is centred at
    # (b + 0.5) * bin_width, so u = ori / bin_width - 0.5.
    u = ori / bin_width - 0.5
    bin_lo = np.floor(u).astype(np.int64)
    frac = u - bin_lo
    bin_lo_mod = np.mod(bin_lo, num_bins)
    bin_hi_mod = np.mod(bin_lo + 1, num_bins)

    cell_y = (np.arange(cells_y * ch) // ch)[:, None]
    cell_x = (np.arange(cells_x * cw) // cw)[None, :]
    base = (cell_y * cells_x + cell_x) * num_bins  # flat cell offset

    hist = np.zeros(cells_y * cells_x * num_bins, dtype=np.float64)
    np.add.at(hist, (base + bin_lo_mod).ravel(), (mag * (1.0 - frac)).ravel())
    np.add.at(hist, (base + bin_hi_mod).ravel(), (mag * frac).ravel())
    return hist.reshape(cells_y, cells_x, num_bins)


def _normalize_block(block: np.ndarray, method: str, eps: float = 1e-5) -> np.ndarray:
    """Block normalisation variants from the HOG paper."""
    v = block.ravel().astype(np.float64)
    if method == "L2":
        return v / math.sqrt(float(np.dot(v, v)) + eps ** 2)
    if method == "L2-Hys":
        v = v / math.sqrt(float(np.dot(v, v)) + eps ** 2)
        v = np.minimum(v, 0.2)  # clip, then renormalise
        return v / math.sqrt(float(np.dot(v, v)) + eps ** 2)
    if method == "L1":
        return v / (np.sum(np.abs(v)) + eps)
    if method == "L1-sqrt":
        return np.sqrt(v / (np.sum(np.abs(v)) + eps))
    raise ValueError(f"unknown block norm {method!r}; expected L2, L2-Hys, L1, L1-sqrt")


def hog_features(
    img: np.ndarray,
    cell_size: Tuple[int, int] = (8, 8),
    block_size: Tuple[int, int] = (2, 2),
    block_stride: Tuple[int, int] = (1, 1),
    num_bins: int = 9,
    block_norm: str = "L2-Hys",
    gamma_correct: bool = False,
) -> np.ndarray:
    """Compute the HOG descriptor of a grayscale (or colour) image.

    Pipeline: optional sqrt gamma -> centred-difference gradients
    [-1, 0, 1] (Dalal-Triggs found this beats Sobel for detection) ->
    unsigned orientation voting into ``cell_size`` cells with
    ``num_bins`` bins -> overlapping ``block_size``-cell blocks,
    each normalised (default L2-Hys) -> concatenated descriptor.

    For a 32x32 image with the defaults (8x8 cells, 2x2 blocks,
    stride 1, 9 bins) the descriptor length is 3*3*36 = 324.
    """
    gray = _as_gray(img)
    if gamma_correct:
        gray = np.sqrt(np.clip(gray, 0.0, None))
    # Centred differences with edge replication at the borders.
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gx[:, 0] = gray[:, 1] - gray[:, 0]
    gx[:, -1] = gray[:, -1] - gray[:, -2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    gy[0, :] = gray[1, :] - gray[0, :]
    gy[-1, :] = gray[-1, :] - gray[-2, :]
    magnitude = np.hypot(gx, gy)
    orientation = np.degrees(np.arctan2(gy, gx))

    cells = _cell_histograms(magnitude, orientation, cell_size, num_bins)
    cells_y, cells_x, _ = cells.shape
    by, bx = block_size
    sy, sx = block_stride
    if cells_y < by or cells_x < bx:
        raise ValueError(
            f"image yields {cells_y}x{cells_x} cells, smaller than block {block_size}"
        )
    blocks: List[np.ndarray] = []
    for y in range(0, cells_y - by + 1, sy):
        for x in range(0, cells_x - bx + 1, sx):
            block = cells[y:y + by, x:x + bx, :]
            blocks.append(_normalize_block(block, block_norm))
    return np.concatenate(blocks) if blocks else np.zeros(0)


# ---------------------------------------------------------------------------
# 9. Synthetic shapes dataset (generated programmatically)
# ---------------------------------------------------------------------------

_GRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def _coordinate_grid(size: int, supersample: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cached (yy, xx) pixel-centre coordinate grids for rendering;
    rebuilding meshgrids per image dominated dataset generation."""
    key = (size, supersample)
    if key not in _GRID_CACHE:
        big = size * supersample
        coords = (np.arange(big, dtype=np.float64) + 0.5) / supersample - 0.5
        _GRID_CACHE[key] = np.meshgrid(coords, coords, indexing="ij")
    return _GRID_CACHE[key]


def _shape_mask_supersampled(
    shape: str,
    size: int,
    center: Tuple[float, float],
    radius: float,
    angle_degrees: float,
    supersample: int = 4,
) -> np.ndarray:
    """Anti-aliased coverage mask in [0, 1] for one shape.

    Geometry is evaluated on a ``supersample`` x finer grid and box-
    downsampled, giving smooth edges without any drawing library.
    ``radius`` is the circumradius: circle radius, square half-diagonal
    and triangle circumradius share one scale parameter, so the three
    classes have comparable extents at equal ``radius``.
    Coordinates are in output-pixel units, centre ``(cy, cx)``.
    """
    ss = max(1, int(supersample))
    yy, xx = _coordinate_grid(size, ss)
    dy = yy - center[0]
    dx = xx - center[1]
    theta = math.radians(angle_degrees)
    # Rotate points into the shape's local frame.
    lx = math.cos(theta) * dx + math.sin(theta) * dy
    ly = -math.sin(theta) * dx + math.cos(theta) * dy
    if shape == "circle":
        inside = (lx ** 2 + ly ** 2) <= radius ** 2
    elif shape == "square":
        half = radius / math.sqrt(2.0)
        inside = (np.abs(lx) <= half) & (np.abs(ly) <= half)
    elif shape == "triangle":
        # Equilateral triangle, one vertex up (local -y), circumradius R.
        # Vertices at angles -90, 150, 30 degrees on the circumcircle.
        verts = []
        for ang in (-90.0, 150.0, 30.0):
            a = math.radians(ang)
            verts.append((radius * math.cos(a), radius * math.sin(a)))  # (x, y)
        # Barycentric coordinates: inside iff all three weights >= 0.
        (ax, ay), (bx, by), (cx_, cy_) = verts
        denom = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
        alpha = ((by - cy_) * (lx - cx_) + (cx_ - bx) * (ly - cy_)) / denom
        beta = ((cy_ - ay) * (lx - cx_) + (ax - cx_) * (ly - cy_)) / denom
        gamma = 1.0 - alpha - beta
        inside = (alpha >= 0) & (beta >= 0) & (gamma >= 0)
    else:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPE_CLASSES}")
    mask = inside.astype(np.float64)
    if ss > 1:
        mask = mask.reshape(size, ss, size, ss).mean(axis=(1, 3))
    return mask


def render_shape(
    shape: str,
    size: int = 32,
    rng: Optional[np.random.Generator] = None,
    center: Optional[Tuple[float, float]] = None,
    radius: Optional[float] = None,
    angle_degrees: Optional[float] = None,
    foreground: Optional[float] = None,
    background: Optional[float] = None,
    noise_std: float = 0.03,
    salt_pepper: float = 0.0,
    supersample: int = 4,
) -> np.ndarray:
    """Render one shape as a float32 ``(size, size)`` image in [0, 1].

    Any parameter left as ``None`` is drawn from ``rng`` in a range
    that keeps the shape mostly inside the canvas while still giving
    real pose/scale/intensity variation:
    centre jitter +-15% of size, radius 28-42% of size, full rotation
    for square/triangle (circle rotation is a no-op), foreground
    0.65-1.0, background 0.0-0.25 (always darker than foreground, so
    the task is shape -- not polarity -- recognition).
    """
    if shape not in SHAPE_CLASSES:
        raise ValueError(f"unknown shape {shape!r}; expected one of {SHAPE_CLASSES}")
    rng = rng if rng is not None else np.random.default_rng()
    mid = (size - 1) / 2.0
    if center is None:
        jitter = 0.15 * size
        center = (mid + float(rng.uniform(-jitter, jitter)),
                  mid + float(rng.uniform(-jitter, jitter)))
    if radius is None:
        radius = float(rng.uniform(0.28, 0.42)) * size
    if angle_degrees is None:
        angle_degrees = float(rng.uniform(0.0, 360.0))
    if background is None:
        background = float(rng.uniform(0.0, 0.25))
    if foreground is None:
        foreground = float(rng.uniform(max(0.65, background + 0.45), 1.0))
    mask = _shape_mask_supersampled(shape, size, center, radius,
                                     angle_degrees, supersample)
    img = background + mask * (foreground - background)
    if noise_std > 0:
        img = img + rng.normal(0.0, noise_std, size=img.shape)
    if salt_pepper > 0:
        flip = rng.random(img.shape) < salt_pepper
        img = np.where(flip, rng.integers(0, 2, size=img.shape).astype(np.float64), img)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


@dataclass
class ShapesDataset:
    """Container for generated shapes: ``images`` float32 (N, H, W) in
    [0, 1], ``labels`` int64 (N,), ``class_names`` in label order.

    ``synthetic`` is always True -- this data is rendered by code, not
    photographed -- and is carried into every report derived from it.
    """
    images: np.ndarray
    labels: np.ndarray
    class_names: Tuple[str, ...] = SHAPE_CLASSES
    synthetic: bool = True
    seed: Optional[int] = None
    meta: Dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        return self.images[index], self.labels[index]

    @property
    def image_shape(self) -> Tuple[int, int]:
        return tuple(self.images.shape[1:3])  # type: ignore[return-value]

    def class_counts(self) -> Dict[str, int]:
        return {name: int(np.sum(self.labels == i))
                for i, name in enumerate(self.class_names)}

    def summary(self) -> Dict:
        return {
            "n_samples": len(self),
            "image_shape": list(self.image_shape),
            "class_names": list(self.class_names),
            "class_counts": self.class_counts(),
            "synthetic_generated_data": True,
            "seed": self.seed,
        }


def generate_shapes_dataset(
    n_per_class: int = 600,
    size: int = 32,
    seed: int = 42,
    noise_std: float = 0.03,
    salt_pepper: float = 0.005,
    shuffle: bool = True,
) -> ShapesDataset:
    """Generate a balanced shapes dataset (``3 * n_per_class`` images).

    Fully deterministic given ``seed``: the same seed reproduces the
    identical arrays, which the tests assert.
    """
    if n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")
    rng = np.random.default_rng(seed)
    images = np.empty((3 * n_per_class, size, size), dtype=np.float32)
    labels = np.empty(3 * n_per_class, dtype=np.int64)
    pos = 0
    for label, shape in enumerate(SHAPE_CLASSES):
        for _ in range(n_per_class):
            images[pos] = render_shape(shape, size=size, rng=rng,
                                       noise_std=noise_std,
                                       salt_pepper=salt_pepper)
            labels[pos] = label
            pos += 1
    if shuffle:
        order = rng.permutation(len(labels))
        images, labels = images[order], labels[order]
    return ShapesDataset(
        images=images, labels=labels, seed=seed,
        meta={"noise_std": noise_std, "salt_pepper": salt_pepper,
              "generator": "mlfw.cv.render_shape (supersampled analytic masks)"},
    )


def train_test_split_indices(
    labels: np.ndarray,
    test_fraction: float = 0.25,
    seed: int = 123,
    stratify: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified (per-class) train/test index split."""
    labels = np.asarray(labels)
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    groups = [np.where(labels == c)[0] for c in np.unique(labels)] if stratify \
        else [np.arange(len(labels))]
    for group in groups:
        shuffled = rng.permutation(group)
        n_test = int(round(len(group) * test_fraction))
        n_test = min(max(n_test, 1), len(group) - 1) if len(group) > 1 else 0
        test_idx.extend(shuffled[:n_test].tolist())
        train_idx.extend(shuffled[n_test:].tolist())
    return (rng.permutation(np.array(train_idx, dtype=np.int64)),
            rng.permutation(np.array(test_idx, dtype=np.int64)))


class DataLoader:
    """Mini-batch iterator over ``(images, labels)`` arrays.

    Supports shuffling per epoch, dropping the last partial batch,
    and an optional per-image augmentation callable applied on the
    fly (e.g. random flip / small rotation from this module).
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        augment: Optional[Callable[[np.ndarray, np.random.Generator], np.ndarray]] = None,
    ) -> None:
        if len(images) != len(labels):
            raise ValueError("images/labels length mismatch")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.images = np.asarray(images)
        self.labels = np.asarray(labels)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.augment = augment
        self._rng = np.random.default_rng(seed)
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.labels)
        return n // self.batch_size if self.drop_last else int(math.ceil(n / self.batch_size))

    def __iter__(self) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        order = self._rng.permutation(len(self.labels)) if self.shuffle \
            else np.arange(len(self.labels))
        self._epoch += 1
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            batch_x = self.images[idx]
            if self.augment is not None:
                batch_x = np.stack([self.augment(im, self._rng) for im in batch_x])
            yield batch_x, self.labels[idx]


def augment_shape_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random flip + small rotation (+-20 deg) augmentation for shapes.
    Label-preserving for circle/square/triangle classification."""
    out = img
    if rng.random() < 0.5:
        out = flip_horizontal(out)
    if rng.random() < 0.5:
        out = flip_vertical(out)
    angle = float(rng.uniform(-20.0, 20.0))
    out = rotate_image(out, angle, expand=False,
                       fill=float(np.median(out)))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 10. Classifiers from scratch: MLP (on HOG) and a tiny CNN (on pixels)
# ---------------------------------------------------------------------------

def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _cross_entropy(probs: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    picked = np.clip(probs[np.arange(n), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(picked)))


class _Adam:
    """Adam optimiser state for a list of parameter arrays."""

    def __init__(self, params: List[np.ndarray], lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: List[np.ndarray]) -> None:
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class MLPClassifier:
    """Multi-layer perceptron classifier, implemented from scratch.

    Architecture: ``input -> [Dense -> ReLU -> Dropout] x L -> Dense
    -> softmax``.  He initialisation, softmax cross-entropy loss,
    Adam optimisation, L2 weight decay, mini-batch training with
    per-epoch shuffling.  ``fit`` records train/validation loss and
    accuracy history; ``predict`` / ``predict_proba`` are inference.
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (128, 64),
        learning_rate: float = 2e-3,
        epochs: int = 60,
        batch_size: int = 32,
        l2: float = 1e-4,
        dropout: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.dropout = float(dropout)
        self.seed = int(seed)
        self.weights_: List[np.ndarray] = []
        self.biases_: List[np.ndarray] = []
        self.history_: Dict[str, List[float]] = {}
        self.n_classes_: int = 0
        self.input_dim_: int = 0

    # -- internal forward/backward -------------------------------------
    def _init_params(self, input_dim: int, n_classes: int,
                     rng: np.random.Generator) -> None:
        sizes = [input_dim, *self.hidden_sizes, n_classes]
        self.weights_, self.biases_ = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            scale = math.sqrt(2.0 / fan_in)  # He init for ReLU layers
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros(fan_out))

    def _forward(self, x: np.ndarray, train: bool,
                 rng: Optional[np.random.Generator]):
        """Return (probs, cache) where cache holds activations/masks."""
        activations = [x]
        pre_activations: List[np.ndarray] = []
        masks: List[Optional[np.ndarray]] = []
        a = x
        last = len(self.weights_) - 1
        for layer, (w, b) in enumerate(zip(self.weights_, self.biases_)):
            z = a @ w + b
            pre_activations.append(z)
            if layer == last:
                a = _softmax(z)
                masks.append(None)
            else:
                a = np.maximum(z, 0.0)  # ReLU
                if train and self.dropout > 0.0:
                    keep = 1.0 - self.dropout
                    mask = (rng.random(a.shape) < keep).astype(np.float64) / keep
                    a = a * mask
                    masks.append(mask)
                else:
                    masks.append(None)
            activations.append(a)
        return a, (activations, pre_activations, masks)

    def _backward(self, probs: np.ndarray, labels: np.ndarray, cache):
        activations, pre_activations, masks = cache
        n = len(labels)
        dz = probs.copy()
        dz[np.arange(n), labels] -= 1.0
        dz /= n  # gradient of mean cross-entropy w.r.t. logits
        grad_w: List[np.ndarray] = [np.zeros_like(w) for w in self.weights_]
        grad_b: List[np.ndarray] = [np.zeros_like(b) for b in self.biases_]
        for layer in range(len(self.weights_) - 1, -1, -1):
            grad_w[layer] = activations[layer].T @ dz + self.l2 * self.weights_[layer]
            grad_b[layer] = dz.sum(axis=0)
            if layer > 0:
                da = dz @ self.weights_[layer].T
                mask = masks[layer - 1]
                if mask is not None:
                    da = da * mask
                dz = da * (pre_activations[layer - 1] > 0)  # ReLU gate
        return grad_w, grad_b

    # -- public API -----------------------------------------------------
    def fit(self, x: np.ndarray, y: np.ndarray,
            x_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "MLPClassifier":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError(f"x must be (N, D) matching y (N,), got {x.shape} / {y.shape}")
        self.input_dim_ = x.shape[1]
        self.n_classes_ = int(y.max()) + 1
        rng = np.random.default_rng(self.seed)
        self._init_params(self.input_dim_, self.n_classes_, rng)
        params = self.weights_ + self.biases_
        optimiser = _Adam(params, lr=self.learning_rate)
        history: Dict[str, List[float]] = {
            "train_loss": [], "train_accuracy": [],
            "val_loss": [], "val_accuracy": [],
        }
        n = len(y)
        for _epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                probs, cache = self._forward(x[idx], train=True, rng=rng)
                grad_w, grad_b = self._backward(probs, y[idx], cache)
                optimiser.step(grad_w + grad_b)
            train_probs = self.predict_proba(x)
            history["train_loss"].append(_cross_entropy(train_probs, y))
            history["train_accuracy"].append(
                float(np.mean(np.argmax(train_probs, axis=1) == y)))
            if x_val is not None and y_val is not None:
                val_probs = self.predict_proba(np.asarray(x_val, dtype=np.float64))
                history["val_loss"].append(_cross_entropy(val_probs, np.asarray(y_val)))
                history["val_accuracy"].append(
                    float(np.mean(np.argmax(val_probs, axis=1) == np.asarray(y_val))))
        self.history_ = history
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self.weights_:
            raise RuntimeError("MLPClassifier is not fitted yet")
        x = np.asarray(x, dtype=np.float64)
        probs, _ = self._forward(x, train=False, rng=None)
        return probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(x) == np.asarray(y)))


def _conv_forward(x: np.ndarray, weights: np.ndarray,
                  bias: np.ndarray) -> Tuple[np.ndarray, Tuple]:
    """3x3 stride-1 pad-1 convolution, NHWC in/out.

    Direct shifted-matmul form: the output is the sum over the 9
    kernel taps of ``shifted_input @ W[:, i, j].T``.  This is
    mathematically the im2col product, but avoids materialising the
    (N*H*W, 9*C) im2col matrix, which dominated runtime in profiling.
    ``x``: (N, H, W, C_in); ``weights``: (F, 3, 3, C_in).
    """
    n, h, w, _c = x.shape
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    out = np.zeros((n, h, w, weights.shape[0]), dtype=x.dtype)
    out += bias
    for i in range(3):
        for j in range(3):
            patch = padded[:, i:i + h, j:j + w, :].reshape(-1, x.shape[3])
            out += (patch @ weights[:, i, j, :].T).reshape(
                n, h, w, weights.shape[0])
    return out, (x.shape, padded, weights)


def _conv_backward(dout: np.ndarray, cache: Tuple):
    """Gradients of :func:`_conv_forward`: (dW, db, dx)."""
    (n, h, w, c_in), padded, weights = cache
    num_filters = weights.shape[0]
    dout_flat = dout.reshape(-1, num_filters)
    d_weights = np.zeros_like(weights)
    d_padded = np.zeros_like(padded)
    for i in range(3):
        for j in range(3):
            patch = padded[:, i:i + h, j:j + w, :].reshape(-1, c_in)
            d_weights[:, i, j, :] = (dout_flat.T @ patch)
            d_padded[:, i:i + h, j:j + w, :] += (
                dout_flat @ weights[:, i, j, :]).reshape(n, h, w, c_in)
    return d_weights, dout_flat.sum(axis=0), d_padded[:, 1:-1, 1:-1, :]


def _maxpool_forward(x: np.ndarray) -> Tuple[np.ndarray, Tuple]:
    """2x2 stride-2 max-pool, NHWC.  Odd trailing row/col are cropped."""
    n, h, w, c = x.shape
    ph, pw = h // 2, w // 2
    cropped = x[:, :2 * ph, :2 * pw, :]
    windows = cropped.reshape(n, ph, 2, pw, 2, c)
    return windows.max(axis=(2, 4)), (x.shape, windows)


def _maxpool_backward(dout: np.ndarray, cache: Tuple) -> np.ndarray:
    """Route pool gradients to argmax positions (ties split evenly)."""
    (n, h, w, c), windows = cache
    ph, pw = dout.shape[1], dout.shape[2]
    is_max = windows == windows.max(axis=(2, 4), keepdims=True)
    tie_count = is_max.sum(axis=(2, 4), keepdims=True)
    d_windows = is_max * (dout[:, :, None, :, None, :] / tie_count)
    dx = np.zeros((n, h, w, c), dtype=np.float64)
    dx[:, :2 * ph, :2 * pw, :] = d_windows.reshape(n, 2 * ph, 2 * pw, c)
    return dx


class TinyCNNClassifier:
    """A small convolutional classifier from scratch (NumPy).

    Architecture for ``(N, H, W)`` grayscale input::

        Conv(F, 3x3) -> ReLU -> MaxPool2
        -> Conv(2F, 3x3) -> ReLU -> MaxPool2
        -> Flatten -> Dense(hidden) -> ReLU -> Dense(classes) -> softmax

    Convolution uses direct shifted matmuls (im2col-equivalent);
    all gradients are derived manually (max-pool routed to argmax)
    and verified against numerical gradients in development.
    Trained with Adam + softmax cross-entropy, same interface as
    :class:`MLPClassifier`.  Inputs are centred (``x - 0.5``)
    internally, assuming [0, 1] pixel range.  A teaching
    implementation for small images, not a performance one.
    """

    def __init__(
        self,
        num_filters: int = 8,
        hidden_size: int = 64,
        learning_rate: float = 3e-3,
        epochs: int = 15,
        batch_size: int = 32,
        l2: float = 1e-4,
        seed: int = 0,
    ) -> None:
        self.num_filters = int(num_filters)
        self.hidden_size = int(hidden_size)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.history_: Dict[str, List[float]] = {}
        self._fitted = False

    def _params(self) -> List[np.ndarray]:
        return [self.conv1_w_, self.conv1_b_, self.conv2_w_, self.conv2_b_,
                self.fc1_w_, self.fc1_b_, self.fc2_w_, self.fc2_b_]

    def _forward(self, x: np.ndarray):
        x4 = (x - 0.5)[:, :, :, None]                       # (N,H,W,1)
        conv1, cache_c1 = _conv_forward(x4, self.conv1_w_, self.conv1_b_)
        relu1 = np.maximum(conv1, 0.0)
        pool1, cache_p1 = _maxpool_forward(relu1)
        conv2, cache_c2 = _conv_forward(pool1, self.conv2_w_, self.conv2_b_)
        relu2 = np.maximum(conv2, 0.0)
        pool2, cache_p2 = _maxpool_forward(relu2)
        flat = pool2.reshape(len(x), -1)
        hidden_pre = flat @ self.fc1_w_ + self.fc1_b_
        hidden = np.maximum(hidden_pre, 0.0)
        probs = _softmax(hidden @ self.fc2_w_ + self.fc2_b_)
        cache = (cache_c1, conv1, cache_p1, cache_c2, conv2, cache_p2,
                 pool2.shape, flat, hidden_pre, hidden)
        return probs, cache

    def _backward(self, probs: np.ndarray, labels: np.ndarray, cache):
        (cache_c1, conv1, cache_p1, cache_c2, conv2, cache_p2,
         pool2_shape, flat, hidden_pre, hidden) = cache
        n = len(labels)
        dlogits = probs.copy()
        dlogits[np.arange(n), labels] -= 1.0
        dlogits /= n
        grad_fc2_w = hidden.T @ dlogits + self.l2 * self.fc2_w_
        grad_fc2_b = dlogits.sum(axis=0)
        dhidden = (dlogits @ self.fc2_w_.T) * (hidden_pre > 0)
        grad_fc1_w = flat.T @ dhidden + self.l2 * self.fc1_w_
        grad_fc1_b = dhidden.sum(axis=0)
        dpool2 = (dhidden @ self.fc1_w_.T).reshape(pool2_shape)
        drelu2 = _maxpool_backward(dpool2, cache_p2)
        dconv2 = drelu2 * (conv2 > 0)
        grad_conv2_w, grad_conv2_b, dpool1 = _conv_backward(dconv2, cache_c2)
        grad_conv2_w = grad_conv2_w + self.l2 * self.conv2_w_
        drelu1 = _maxpool_backward(dpool1, cache_p1)
        dconv1 = drelu1 * (conv1 > 0)
        grad_conv1_w, grad_conv1_b, _dx = _conv_backward(dconv1, cache_c1)
        grad_conv1_w = grad_conv1_w + self.l2 * self.conv1_w_
        return [grad_conv1_w, grad_conv1_b, grad_conv2_w, grad_conv2_b,
                grad_fc1_w, grad_fc1_b, grad_fc2_w, grad_fc2_b]

    def fit(self, x: np.ndarray, y: np.ndarray,
            x_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "TinyCNNClassifier":
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 3 or len(x) != len(y):
            raise ValueError(f"x must be (N, H, W) matching y, got {x.shape}")
        n, h, w = x.shape
        if h < 4 or w < 4:
            raise ValueError("TinyCNN needs images at least 4x4 (two poolings)")
        n_classes = int(y.max()) + 1
        f = self.num_filters
        rng = np.random.default_rng(self.seed)
        self.conv1_w_ = rng.normal(0, math.sqrt(2.0 / 9), size=(f, 3, 3, 1)).astype(np.float32)
        self.conv1_b_ = np.zeros(f, dtype=np.float32)
        self.conv2_w_ = rng.normal(0, math.sqrt(2.0 / (9 * f)),
                                   size=(2 * f, 3, 3, f)).astype(np.float32)
        self.conv2_b_ = np.zeros(2 * f, dtype=np.float32)
        flat_dim = (h // 4) * (w // 4) * 2 * f
        self.fc1_w_ = rng.normal(0, math.sqrt(2.0 / flat_dim),
                                 size=(flat_dim, self.hidden_size)).astype(np.float32)
        self.fc1_b_ = np.zeros(self.hidden_size, dtype=np.float32)
        self.fc2_w_ = rng.normal(0, math.sqrt(2.0 / self.hidden_size),
                                 size=(self.hidden_size, n_classes)).astype(np.float32)
        self.fc2_b_ = np.zeros(n_classes, dtype=np.float32)
        self.image_shape_ = (h, w)
        self.n_classes_ = n_classes
        optimiser = _Adam(self._params(), lr=self.learning_rate)
        history: Dict[str, List[float]] = {
            "train_loss": [], "train_accuracy": [],
            "val_loss": [], "val_accuracy": [],
        }
        for _epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                probs, cache = self._forward(x[idx])
                optimiser.step(self._backward(probs, y[idx], cache))
            # History on a capped subset: full-set im2col evaluation
            # every epoch would roughly double training cost.  Final
            # reported metrics always use the full sets (score/predict).
            cap = min(n, 128)
            train_probs = self.predict_proba(x[:cap])
            history["train_loss"].append(_cross_entropy(train_probs, y[:cap]))
            history["train_accuracy"].append(
                float(np.mean(np.argmax(train_probs, axis=1) == y[:cap])))
            if x_val is not None and y_val is not None:
                vcap = min(len(y_val), 128)
                val_probs = self.predict_proba(
                    np.asarray(x_val, dtype=np.float32)[:vcap])
                history["val_loss"].append(
                    _cross_entropy(val_probs, np.asarray(y_val)[:vcap]))
                history["val_accuracy"].append(float(np.mean(
                    np.argmax(val_probs, axis=1) == np.asarray(y_val)[:vcap])))
        self.history_ = history
        self._fitted = True
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "conv1_w_"):
            raise RuntimeError("TinyCNNClassifier is not fitted yet")
        x = np.asarray(x, dtype=np.float32)
        chunks = []
        for start in range(0, len(x), 256):
            probs, _ = self._forward(x[start:start + 256])
            chunks.append(probs)
        return np.concatenate(chunks, axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(x) == np.asarray(y)))


# ---------------------------------------------------------------------------
# 11. Metrics
# ---------------------------------------------------------------------------

def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true/y_pred must be non-empty and same shape")
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: Optional[int] = None) -> np.ndarray:
    """``cm[i, j]`` = # samples of true class i predicted as class j."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true/y_pred shape mismatch")
    if num_classes is None:
        num_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                          class_names: Optional[Sequence[str]] = None) -> Dict:
    """Accuracy + per-class precision/recall/F1/support + macro averages."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    names = list(class_names) if class_names is not None else \
        [f"class_{i}" for i in range(n_classes)]
    per_class: Dict[str, Dict[str, float]] = {}
    precisions, recalls, f1s = [], [], []
    for i, name in enumerate(names):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        precisions.append(precision); recalls.append(recall); f1s.append(f1)
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": int(cm[i, :].sum()),
        }
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "per_class": per_class,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# 12. Benchmark: HOG+MLP and TinyCNN on the synthetic shapes dataset
# ---------------------------------------------------------------------------

def extract_hog_batch(images: np.ndarray, **hog_kwargs) -> np.ndarray:
    """HOG descriptor for every image in an ``(N, H, W)`` batch."""
    return np.stack([hog_features(img, **hog_kwargs) for img in images])


def run_cv_benchmark(
    output_path: Optional[str] = None,
    n_per_class: int = 600,
    image_size: int = 32,
    seed: int = 42,
    mlp_epochs: int = 60,
    cnn_epochs: int = 20,
    verbose: bool = True,
) -> Dict:
    """End-to-end benchmark on SYNTHETIC generated shapes data.

    Generates the dataset, splits it stratified 75/25, trains
    (a) HOG features + MLP and (b) a tiny CNN on raw pixels, and
    reports held-out accuracy, confusion matrices and per-class
    metrics for both.  When ``output_path`` is given the result dict
    is written there as JSON.  Every number describes performance on
    programmatically generated shapes only.
    """
    started = time.time()
    dataset = generate_shapes_dataset(n_per_class=n_per_class,
                                      size=image_size, seed=seed)
    train_idx, test_idx = train_test_split_indices(
        dataset.labels, test_fraction=0.25, seed=seed + 1)
    x_train, y_train = dataset.images[train_idx], dataset.labels[train_idx]
    x_test, y_test = dataset.images[test_idx], dataset.labels[test_idx]
    if verbose:
        print(f"[cv] synthetic shapes: {len(dataset)} images "
              f"({len(train_idx)} train / {len(test_idx)} test), "
              f"{image_size}x{image_size}, classes={SHAPE_CLASSES}")

    # (a) HOG + MLP ------------------------------------------------------
    t0 = time.time()
    hog_train = extract_hog_batch(x_train)
    hog_test = extract_hog_batch(x_test)
    # Standardise HOG features with train statistics only.
    mu, sigma = hog_train.mean(axis=0), hog_train.std(axis=0) + 1e-8
    mlp = MLPClassifier(hidden_sizes=(128, 64), epochs=mlp_epochs,
                        batch_size=32, learning_rate=2e-3, seed=seed)
    mlp.fit((hog_train - mu) / sigma, y_train,
            (hog_test - mu) / sigma, y_test)
    mlp_pred = mlp.predict((hog_test - mu) / sigma)
    mlp_report = classification_report(y_test, mlp_pred, SHAPE_CLASSES)
    mlp_seconds = time.time() - t0
    if verbose:
        print(f"[cv] HOG({hog_train.shape[1]}d)+MLP test accuracy "
              f"= {mlp_report['accuracy']:.4f}  ({mlp_seconds:.1f}s)")

    # (b) Tiny CNN on pixels ---------------------------------------------
    t0 = time.time()
    cnn = TinyCNNClassifier(num_filters=8, hidden_size=64,
                            epochs=cnn_epochs, batch_size=32,
                            learning_rate=2e-3, seed=seed)
    cnn.fit(x_train.astype(np.float64), y_train,
            x_test.astype(np.float64), y_test)
    cnn_pred = cnn.predict(x_test.astype(np.float64))
    cnn_report = classification_report(y_test, cnn_pred, SHAPE_CLASSES)
    cnn_seconds = time.time() - t0
    if verbose:
        print(f"[cv] TinyCNN test accuracy = {cnn_report['accuracy']:.4f}  "
              f"({cnn_seconds:.1f}s)")

    result: Dict = {
        "benchmark": "mlfw.cv shapes classification",
        "data_label": "synthetic generated data",
        "synthetic_generated_data": True,
        "data_note": (
            "All images were rendered programmatically by "
            "mlfw.cv.generate_shapes_dataset (analytic circle/square/"
            "triangle masks with random pose, scale, intensity and "
            "noise). No real photographs were used; accuracies "
            "describe this generated distribution only."
        ),
        "dataset": {
            **dataset.summary(),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "split": "stratified 75/25",
            "noise_std": dataset.meta.get("noise_std"),
            "salt_pepper": dataset.meta.get("salt_pepper"),
        },
        "models": {
            "hog_mlp": {
                "description": "HOG (8x8 cells, 2x2 blocks, 9 bins, "
                               "L2-Hys) + MLP(128,64) ReLU/dropout/Adam, from scratch",
                "hog_descriptor_length": int(hog_train.shape[1]),
                "epochs": mlp_epochs,
                "train_accuracy_final": mlp.history_["train_accuracy"][-1],
                "test_accuracy": mlp_report["accuracy"],
                "macro_f1": mlp_report["macro_f1"],
                "per_class": mlp_report["per_class"],
                "confusion_matrix": mlp_report["confusion_matrix"],
                "confusion_matrix_labels": list(SHAPE_CLASSES),
                "seconds": round(mlp_seconds, 2),
            },
            "tiny_cnn": {
                "description": "Conv(8,3x3)->ReLU->Pool2->Conv(16,3x3)->ReLU"
                               "->Pool2->Dense(64)->ReLU->Dense(3), from scratch (direct conv)",
                "epochs": cnn_epochs,
                "train_accuracy_final": cnn.history_["train_accuracy"][-1],
                "test_accuracy": cnn_report["accuracy"],
                "macro_f1": cnn_report["macro_f1"],
                "per_class": cnn_report["per_class"],
                "confusion_matrix": cnn_report["confusion_matrix"],
                "confusion_matrix_labels": list(SHAPE_CLASSES),
                "seconds": round(cnn_seconds, 2),
            },
        },
        "best_test_accuracy": max(mlp_report["accuracy"], cnn_report["accuracy"]),
        "total_seconds": round(time.time() - started, 2),
        "seed": seed,
    }
    if output_path is not None:
        directory = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(directory, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        if verbose:
            print(f"[cv] wrote {output_path}")
    return result


if __name__ == "__main__":  # pragma: no cover - manual benchmark entry
    _here = os.path.dirname(os.path.abspath(__file__))
    _out = os.path.join(_here, "..", "results", "cv_benchmark.json")
    run_cv_benchmark(output_path=_out)
