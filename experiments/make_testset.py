"""Build the fixed 100-image test set.
Usage: python experiments/make_testset.py [--source-dir DIR]"""
import argparse
import csv
import hashlib
import os
import random
from pathlib import Path

from PIL import Image, ImageEnhance

REPO = Path(__file__).resolve().parent.parent


def augment(img, rng):
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img = img.rotate(90 * rng.randint(0, 3), expand=True)
    w, h = img.size
    s = rng.uniform(0.8, 1.0)
    cw, ch = int(w * s), int(h * s)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x, y, x + cw, y + ch)).resize((w, h))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default=str(REPO / "images"))
    ap.add_argument("--out", default=str(REPO / "experiments" / "testset"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=446)
    a = ap.parse_args()

    sources = sorted(p for p in Path(a.source_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not sources:
        raise SystemExit(f"no images found in {a.source_dir}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    rows = []
    for i in range(a.n):
        src = sources[i % len(sources)]
        img = Image.open(src).convert("RGB")
        if i >= len(sources):  # originals first, then augmented
            img = augment(img, rng)
        name = f"img_{i:03d}.jpg"
        img.save(out / name, quality=92)
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()[:16]
        rows.append({"file": name, "source": src.name, "sha256_16": digest, "width": img.size[0], "height": img.size[1]})

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    total = sum(os.path.getsize(out / r["file"]) for r in rows) / 1e6
    print(f"wrote {len(rows)} images ({total:.1f} MB) + manifest.csv to {out}")


if __name__ == "__main__":
    main()
