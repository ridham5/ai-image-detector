"""Image perturbations for the robustness experiment."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_SUITE = ["none", "jpeg:95", "jpeg:75", "jpeg:50", "blur:1", "blur:2", "resize:0.5", "noise:8"]


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def resize(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def noise(img: Image.Image, std: float, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.asarray(img).astype(np.float32)
    a = a + rng.normal(0, float(std), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


_FNS = {"jpeg": jpeg, "blur": blur, "resize": resize, "noise": noise}


class Perturbation:
    """A picklable PIL -> PIL callable (needed for DataLoader workers on Windows / macOS)."""

    def __init__(self, name: str, value: float):
        self.name, self.value = name, value

    def __call__(self, img: Image.Image) -> Image.Image:
        return _FNS[self.name](img, self.value)

    def __repr__(self):
        return f"{self.name}:{self.value:g}"


def get_perturbation(spec: str | None):
    """Turn a spec string like 'jpeg:75' into a callable PIL -> PIL (or None)."""
    if spec is None or spec == "none":
        return None
    name, _, val = spec.partition(":")
    if name not in _FNS or not val:
        raise ValueError(f"Unknown perturbation '{spec}'. Use e.g. none, jpeg:75, blur:1, resize:0.5, noise:8")
    return Perturbation(name, float(val))
