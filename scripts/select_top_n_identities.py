"""select_top_n_identities.py
Sélectionne les top-N identités (par nombre d'images) depuis un dossier d'images + fichier d'identités
(utile pour CelebA) et copie leurs images vers output_dir sous la structure data/dataset/{label}/

Usage:
python scripts/select_top_n_identities.py --images-dir raw_datasets/celeba/img_align_celeba --identity-file raw_datasets/celeba/identity_CelebA.txt --top-n 20 --output-dir data/dataset --min-images 10

Le script créera des dossiers `output_dir/id_<identity>/image.jpg` pour les top-N identities.
"""
from pathlib import Path
import argparse
from collections import defaultdict
import shutil


def select_top_n(images_dir: Path, identity_file: Path, top_n: int, output_dir: Path, min_images: int = 1):
    mapping = defaultdict(list)
    with identity_file.open('r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                fname, identity = parts[0], parts[1]
                mapping[identity].append(fname)

    # Filter identities with at least min_images
    filtered = {id_: files for id_, files in mapping.items() if len(files) >= min_images}
    # Sort by number of files desc
    sorted_idents = sorted(filtered.items(), key=lambda kv: len(kv[1]), reverse=True)
    top = sorted_idents[:top_n]

    output_dir.mkdir(parents=True, exist_ok=True)
    for identity, files in top:
        label = f"id_{identity}"
        out_sub = output_dir / label
        out_sub.mkdir(parents=True, exist_ok=True)
        copied = 0
        for fname in files:
            src = images_dir / fname
            if src.exists():
                shutil.copy2(src, out_sub / src.name)
                copied += 1
        print(f"Copied {copied}/{len(files)} images for identity {identity} -> {out_sub}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images-dir', required=True, help='Dossier contenant les images (CelebA img_align_celeba)')
    parser.add_argument('--identity-file', required=True, help='Fichier d\'identité (image identity mapping)')
    parser.add_argument('--top-n', type=int, default=20, help='Nombre d\'identités à sélectionner')
    parser.add_argument('--output-dir', default='data/dataset', help='Dossier de sortie')
    parser.add_argument('--min-images', type=int, default=10, help='Minimum d\'images par identité pour être éligible')
    args = parser.parse_args()

    select_top_n(Path(args.images_dir), Path(args.identity_file), args.top_n, Path(args.output_dir), args.min_images)
