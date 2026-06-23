"""enroll.py
Utilities to save uploaded/captured images for a student into data/dataset/{student_id}/
Collects N images and does basic face detection check using MTCNN.
"""
import os
from pathlib import Path
from typing import List
from PIL import Image

try:
    from facenet_pytorch import MTCNN
except Exception:
    MTCNN = None


def save_images_for_student(student_id: str, images: List[Image.Image], name: str = "", base_dir: str = "data/dataset") -> Path:
    """Save PIL images to data/dataset/{student_id}/ as img_01.jpg ... and return the directory path."""
    out_dir = Path(base_dir) / student_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images):
        fname = out_dir / f"img_{i+1:02d}.jpg"
        img.save(fname)
    # Optionally save meta
    meta_file = out_dir / "meta.txt"
    with open(meta_file, "w", encoding="utf-8") as f:
        f.write(f"id={student_id}\nname={name}\ncount={len(images)}\n")
    return out_dir


def validate_faces(images: List[Image.Image]) -> List[bool]:
    """Run MTCNN face detection to verify that each image contains a detectable face.
    Returns list of booleans same length as images.
    If MTCNN not available, returns True for all (best-effort).
    """
    if MTCNN is None:
        return [True] * len(images)
    mt = MTCNN(keep_all=False)
    results = []
    for img in images:
        try:
            box = mt(img)
            results.append(box is not None)
        except Exception:
            results.append(False)
    return results


if __name__ == "__main__":
    # petit utilitaire CLI de test (non interactif) - démonstration
    from PIL import Image
    sample = Image.new("RGB", (160,160), color=(73,109,137))
    out = save_images_for_student("SAMPLE01", [sample]*5, name="Test Student")
    print("Saved sample images to:", out)
