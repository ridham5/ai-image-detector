"""Fourier-spectrum features for the FFT + SVM detector."""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-8


def log_power_spectrum(img: Image.Image, size: int = 128) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((size, size), Image.BICUBIC), dtype=np.float32)
    g = g - g.mean()
    F = np.fft.fftshift(np.fft.fft2(g))
    return np.log(np.abs(F) ** 2 + EPS)


def radial_profile(spec: np.ndarray) -> np.ndarray:
    """Average the spectrum over rings of equal distance from the centre."""
    h, w = spec.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices(spec.shape)
    r = np.hypot(y - cy, x - cx).astype(int)
    sums = np.bincount(r.ravel(), weights=spec.ravel())
    counts = np.bincount(r.ravel())
    prof = sums / np.maximum(counts, 1)
    return prof[: min(cy, cx)]


def pooled_spectrum(spec: np.ndarray, grid: int = 8) -> np.ndarray:
    h, w = spec.shape
    s = spec[: h - h % grid, : w - w % grid]
    return s.reshape(grid, s.shape[0] // grid, grid, s.shape[1] // grid).mean(axis=(1, 3)).ravel()


def fft_feature(img: Image.Image, size: int = 128, grid: int = 8) -> np.ndarray:
    spec = log_power_spectrum(img, size)
    rad = radial_profile(spec)
    rad = (rad - rad.min()) / (rad.max() - rad.min() + EPS)
    pooled = pooled_spectrum(spec, grid)
    pooled = (pooled - pooled.mean()) / (pooled.std() + EPS)
    return np.concatenate([rad, pooled]).astype(np.float32)
