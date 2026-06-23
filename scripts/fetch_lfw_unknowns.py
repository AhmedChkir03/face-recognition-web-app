"""fetch_lfw_unknowns.py
Download images from LFW (Labeled Faces in the Wild) and save them into a folder
intended to be used as "unknown" negative examples for the unknown class.

Usage (from repo root):
    . venv/Scripts/activate
    python scripts/fetch_lfw_unknowns.py --out-dir data/unknown --max-images 500

This script uses sklearn.datasets.fetch_lfw_people. It will try to download the
LFW dataset if not already present.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image

from sklearn.datasets import fetch_lfw_people


def main(out_dir: Path, max_images: int, min_faces_per_person: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading LFW (min_faces_per_person={min_faces_per_person})... this may take a while")
    # try to request color images; older sklearn may not support color flag
    try:
        lfw = fetch_lfw_people(min_faces_per_person=min_faces_per_person, resize=1.0, color=True, download_if_missing=True)
    except TypeError:
        lfw = fetch_lfw_people(min_faces_per_person=min_faces_per_person, resize=1.0, download_if_missing=True)

    images = lfw.images
    print(f"Fetched {len(images)} images from LFW")

    saved = 0
    for i, img in enumerate(images):
        if saved >= max_images:
            break
        # img can be grayscale (H,W) or color (H,W,3). Convert to uint8 RGB.
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            # convert floats in [0,1] to [0,255]
            if arr.max() <= 1.01:
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
        if arr.ndim == 2:
            pil = Image.fromarray(arr).convert("RGB")
        else:
            pil = Image.fromarray(arr)
        out_path = out_dir / f"unknown_{saved:05d}.jpg"
        pil.save(out_path, quality=90)
        saved += 1
    print(f"Saved {saved} images to {out_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, default=Path('data/unknown'), help='Output folder for unknown images')
    parser.add_argument('--max-images', type=int, default=500, help='Maximum number of images to save')
    parser.add_argument('--min-faces-per-person', type=int, default=1, help='LFW min_faces_per_person')
    args = parser.parse_args()
    main(args.out_dir, args.max_images, args.min_faces_per_person)
