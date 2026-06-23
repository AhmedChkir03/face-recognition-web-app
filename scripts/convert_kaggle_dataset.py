"""convert_kaggle_dataset.py
Script générique pour convertir un dataset téléchargé (Kaggle ou autre) en structure
attendue par le projet : data/dataset/{label}/image.jpg

Usage examples:
# 1) Si le dataset est déjà organisé en sous-dossiers par personne:
python scripts/convert_kaggle_dataset.py --source-dir path/to/raw_dataset --output-dir data/dataset

# 2) Si tu as un CSV mapping des fichiers vers labels (cols: filename,label):
python scripts/convert_kaggle_dataset.py --source-dir path/to/images --mapping mapping.csv --output-dir data/dataset

# 3) Pour CelebA (identity file fourni par le dataset):
# supposer identity_CelebA.txt contient deux colonnes: filename identity_id
python scripts/convert_kaggle_dataset.py --source-dir path/to/celeba/img_align_celeba --celeba-identity path/to/identity_CelebA.txt --min-images 10 --output-dir data/dataset

Le script crée les dossiers pour chaque label et copie les images.
"""
import argparse
from pathlib import Path
import shutil
import csv
from collections import defaultdict


def copy_by_subfolders(source: Path, output: Path, min_images: int = 1):
    output.mkdir(parents=True, exist_ok=True)
    for sub in sorted(source.iterdir()):
        if not sub.is_dir():
            continue
        imgs = list(sub.glob("*.jpg")) + list(sub.glob("*.jpeg")) + list(sub.glob("*.png"))
        if len(imgs) < min_images:
            print(f"Skipping {sub.name}: only {len(imgs)} images < min_images={min_images}")
            continue
        out_sub = output / sub.name
        out_sub.mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy2(img, out_sub / img.name)
        print(f"Copied {len(imgs)} images to {out_sub}")


def copy_by_mapping(source: Path, mapping_csv: Path, output: Path, min_images: int = 1):
    output.mkdir(parents=True, exist_ok=True)
    mapping = defaultdict(list)
    with open(mapping_csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if 'filename' not in reader.fieldnames or 'label' not in reader.fieldnames:
            raise ValueError('CSV mapping must contain header columns: filename,label')
        for row in reader:
            mapping[row['label']].append(row['filename'])
    for label, files in mapping.items():
        if len(files) < min_images:
            print(f"Skipping {label}: only {len(files)} images < min_images={min_images}")
            continue
        out_sub = output / label
        out_sub.mkdir(parents=True, exist_ok=True)
        copied = 0
        for fname in files:
            src = source / fname
            if src.exists():
                shutil.copy2(src, out_sub / src.name)
                copied += 1
            else:
                print(f"Warning: file not found: {src}")
        print(f"Copied {copied}/{len(files)} images to {out_sub}")


def copy_celeba_by_identity(source: Path, celeba_identity_txt: Path, output: Path, min_images: int = 1):
    """CelebA identity file format: each line 'image_id identity_id' (space separated)
    We'll group by identity_id and create folders named by identity_id (or numeric label).
    """
    output.mkdir(parents=True, exist_ok=True)
    mapping = defaultdict(list)
    with open(celeba_identity_txt, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                filename = parts[0]
                identity = parts[1]
                mapping[identity].append(filename)
    for identity, files in mapping.items():
        if len(files) < min_images:
            continue
        out_sub = output / f"id_{identity}"
        out_sub.mkdir(parents=True, exist_ok=True)
        copied = 0
        for fname in files:
            src = source / fname
            if src.exists():
                shutil.copy2(src, out_sub / src.name)
                copied += 1
        if copied > 0:
            print(f"Copied {copied} images for identity {identity} to {out_sub}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', required=True, help='Chemin du dossier où sont les images/brutes')
    parser.add_argument('--mapping', help='CSV with columns filename,label')
    parser.add_argument('--celeba-identity', help='Path to CelebA identity txt file (image identity mapping)')
    parser.add_argument('--output-dir', default='data/dataset', help='Output dataset dir (default: data/dataset)')
    parser.add_argument('--min-images', type=int, default=1, help='Minimum images per identity to keep')
    args = parser.parse_args()

    source = Path(args.source_dir)
    output = Path(args.output_dir)

    if args.mapping:
        copy_by_mapping(source, Path(args.mapping), output, min_images=args.min_images)
    elif args.celeba_identity:
        copy_celeba_by_identity(source, Path(args.celeba_identity), output, min_images=args.min_images)
    else:
        # assume already organized by subfolders
        copy_by_subfolders(source, output, min_images=args.min_images)

    print('Conversion complete.')


if __name__ == '__main__':
    main()
