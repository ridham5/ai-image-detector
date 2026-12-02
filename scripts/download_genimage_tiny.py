"""Download a small GenImage test set (Tiny-GenImage validation split) for the cross-generator experiment.

    pip install pyarrow huggingface_hub
    python scripts/download_genimage_tiny.py                       # Midjourney + BigGAN
    python scripts/download_genimage_tiny.py --generators Midjourney BigGAN ADM

Source: https://huggingface.co/datasets/TheKernel01/Tiny-GenImage (a scaled-down copy of GenImage,
Zhu et al., NeurIPS 2023; licence CC BY-NC-SA 4.0). Only the validation split is downloaded
(about 1.75 GB, 7,000 images), not the 6.5 GB training split.

Writes, for each generator G:
    data/genimage/<g>/val/ai/      that generator's AI images (original bytes, no re-encoding)
    data/genimage/<g>/val/nature/  the same number of real photos (each generator gets different ones
                                   when there are enough)
so `scripts/evaluate.py --test-dir data/genimage/<g>/val` works directly.
"""
from __future__ import annotations

import argparse
import io
import json
import random
from collections import defaultdict
from pathlib import Path

REPO = "TheKernel01/Tiny-GenImage"


def class_names(schema, column: str):
    """Read ClassLabel names that Hugging Face stores in the parquet schema metadata."""
    meta = schema.metadata or {}
    raw = meta.get(b"huggingface")
    if not raw:
        return None
    feats = json.loads(raw).get("info", {}).get("features", {})
    col = feats.get(column, {})
    return col.get("names")


def image_ext(img: dict) -> str:
    p = (img.get("path") or "").lower()
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"):
        if p.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    from PIL import Image  # fall back to sniffing the bytes
    with Image.open(io.BytesIO(img["bytes"])) as im:
        fmt = (im.format or "PNG").lower()
    return {"jpeg": ".jpg"}.get(fmt, "." + fmt)


def split_rows(rows, gen_names, label_names, wanted, seed=0, per_class=None):
    """Group rows into {generator: [fake rows]} and a list of real rows, then balance.

    rows: dicts with keys image, label, generator (ints as stored in the parquet).
    Returns {generator_name: (fake_rows, real_rows)}.
    """
    real_idx = {i for i, n in enumerate(label_names) if n.lower() == "real"} if label_names else {0}
    fakes, reals = defaultdict(list), []
    for r in rows:
        if r["label"] in real_idx:
            reals.append(r)
        else:
            fakes[gen_names[r["generator"]].lower()].append(r)
    rng = random.Random(seed)
    rng.shuffle(reals)
    out, used = {}, 0
    for g in wanted:
        fk = fakes.get(g.lower(), [])
        if not fk:
            raise SystemExit(f"No images for generator '{g}'. Available: {sorted(fakes)}")
        rng.shuffle(fk)
        n = min(len(fk), per_class or len(fk))
        if used + n <= len(reals):           # give each generator its own real photos
            rl = reals[used:used + n]
            used += n
        else:                                 # not enough: reuse the real pool
            rl = rng.sample(reals, min(n, len(reals)))
        n = min(n, len(rl))
        out[g] = (fk[:n], rl[:n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generators", nargs="+", default=["Midjourney", "BigGAN"])
    ap.add_argument("--out", default="data/genimage")
    ap.add_argument("--per-class", type=int, default=None, help="cap images per class per generator")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("data/validation") and f.endswith(".parquet"))
    if not files:
        raise SystemExit("Could not find the validation parquet files on Hugging Face.")
    print(f"downloading {len(files)} validation file(s) from {REPO} ...")

    rows, gen_names, label_names = [], None, None
    for f in files:
        local = hf_hub_download(REPO, f, repo_type="dataset")
        pf = pq.ParquetFile(local)
        gen_names = gen_names or class_names(pf.schema_arrow, "generator")
        label_names = label_names or class_names(pf.schema_arrow, "label")
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label", "generator"]):
            rows.extend(batch.to_pylist())
    if not gen_names:
        raise SystemExit("The parquet files have no generator names in their metadata; cannot tell generators apart.")
    print(f"{len(rows)} images; generators: {gen_names}")

    groups = split_rows(rows, gen_names, label_names, a.generators, a.seed, a.per_class)
    for g, (fk, rl) in groups.items():
        root = Path(a.out) / g.lower() / "val"
        for sub, items in (("ai", fk), ("nature", rl)):
            d = root / sub
            d.mkdir(parents=True, exist_ok=True)
            for i, r in enumerate(items):
                (d / f"{i:05d}{image_ext(r['image'])}").write_bytes(r["image"]["bytes"])
        print(f"  {g}: {len(fk)} AI + {len(rl)} real -> {root}")
    print("done. Next: python scripts/evaluate.py --method <m> --test-dir data/genimage/<g>/val --test-name <g>")


if __name__ == "__main__":
    main()
