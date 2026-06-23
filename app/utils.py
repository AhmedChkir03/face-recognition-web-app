"""utils.py
Petites fonctions d'aide: listing dataset, load images, etc.
"""
from pathlib import Path
from PIL import Image


def list_students(dataset_dir: str = "data/dataset"):
    p = Path(dataset_dir)
    return [d.name for d in p.iterdir() if d.is_dir()]


def load_student_images(student_id: str, dataset_dir: str = "data/dataset"):
    p = Path(dataset_dir) / student_id
    imgs = []
    for f in p.glob("*.jpg"):
        try:
            imgs.append(Image.open(f).convert('RGB'))
        except Exception:
            continue
    return imgs


def read_student_meta(student_id: str, dataset_dir: str = "data/dataset") -> dict:
    """Read meta.txt for a student folder and return a dict of keys/values.
    If no meta file exists, return empty dict.
    """
    p = Path(dataset_dir) / student_id / "meta.txt"
    if not p.exists():
        return {}
    try:
        data = {}
        for line in p.read_text(encoding='utf-8').splitlines():
            if '=' in line:
                k, v = line.split('=', 1)
                data[k.strip()] = v.strip()
        return data
    except Exception:
        return {}
