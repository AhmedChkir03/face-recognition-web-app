"""train.py
Extract embeddings from data/dataset/* and train a LogisticRegression classifier.
Saves classifier, label encoder and scaler into models/ directory.
"""
import os
from pathlib import Path
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
from PIL import ImageEnhance, ImageFilter
import random

try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
except Exception:
    MTCNN = None
    InceptionResnetV1 = None

try:
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, accuracy_score
    import joblib
except Exception:
    LabelEncoder = None


def _random_augment(pil_img: Image.Image) -> Image.Image:
    """Apply a single random augmentation to a face crop (PIL.Image) and return it."""
    img = pil_img.copy()
    # random rotation
    angle = random.uniform(-12, 12)
    img = img.rotate(angle)
    # random scale and translation: implement via resize + paste on canvas
    w, h = img.size
    scale = random.uniform(0.95, 1.05)
    nw, nh = int(w * scale), int(h * scale)
    img = img.resize((nw, nh), resample=Image.BILINEAR)
    # paste onto a canvas and crop center
    canvas = Image.new('RGB', (w, h), (0, 0, 0))
    max_dx = max(1, int(0.08 * w))
    max_dy = max(1, int(0.08 * h))
    dx = random.randint(-max_dx, max_dx)
    dy = random.randint(-max_dy, max_dy)
    paste_x = max(0, (w - nw) // 2 + dx)
    paste_y = max(0, (h - nh) // 2 + dy)
    canvas.paste(img, (paste_x, paste_y))
    img = canvas.crop((0, 0, w, h)).resize((160, 160))
    # brightness/contrast
    if random.random() < 0.5:
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0.9, 1.15))
    if random.random() < 0.5:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(random.uniform(0.9, 1.15))
    # slight blur or noise
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0, 0.8)))
    # horizontal flip sometimes
    if random.random() < 0.3:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def extract_embeddings(dataset_dir: Path, augmentations_per_image: int = 0):
    if MTCNN is None or InceptionResnetV1 is None:
        raise RuntimeError("facenet-pytorch n'est pas installé")
    mtcnn = MTCNN(keep_all=False)
    resnet = InceptionResnetV1(pretrained='vggface2').eval()

    X = []
    y = []
    for student_dir in dataset_dir.iterdir():
        if not student_dir.is_dir():
            continue
        label = student_dir.name
        for img_path in student_dir.glob("*.jpg"):
            img = Image.open(img_path).convert('RGB')
            # detect face box and crop first (avoid augmentations moving face out of frame)
            boxes, probs = mtcnn.detect(img)
            if boxes is None:
                continue
            # take first detected face
            box = boxes[0]
            # box may be floats: left, top, right, bottom
            left, top, right, bottom = [int(max(0, b)) for b in box]
            face_pil = img.crop((left, top, right, bottom)).resize((160, 160))
            # get embedding for the aligned crop (original)
            face_tensor = mtcnn(face_pil)
            if face_tensor is None:
                continue
            emb = resnet(face_tensor.unsqueeze(0)).detach().cpu().numpy()[0]
            X.append(emb)
            y.append(label)
            # generate augmentations on-the-fly and compute embeddings
            for _ in range(augmentations_per_image):
                aug_pil = _random_augment(face_pil)
                aug_tensor = mtcnn(aug_pil)
                if aug_tensor is None:
                    continue
                emb_aug = resnet(aug_tensor.unsqueeze(0)).detach().cpu().numpy()[0]
                X.append(emb_aug)
                y.append(label)
    X = np.vstack(X) if len(X) else np.zeros((0,512))
    y = np.array(y)
    return X, y


def train(dataset_dir: str, models_dir: str):
    dataset_dir = Path(dataset_dir)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # default: no augmentations unless specified by caller
    augmentations_per_image = 0
    # if caller passed an env var or global override it will be set later by main
    X, y = extract_embeddings(dataset_dir, augmentations_per_image)
    if X.shape[0] == 0:
        print("Aucune embedding extraite. Vérifier les images dans data/dataset")
        return

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(Xs, y_enc, test_size=0.2, stratify=y_enc, random_state=42)

    clf = LogisticRegression(solver='saga', multi_class='multinomial', max_iter=1000)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy on holdout: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=le.classes_))

    joblib.dump(clf, models_dir / "classifier.joblib")
    joblib.dump(le, models_dir / "label_encoder.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    print("Saved classifier and artifacts to", models_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/dataset")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--augmentations-per-image", default=0, type=int,
                        help="Number of random augmentations to generate per original image (on-the-fly)")
    args = parser.parse_args()
    # pass augmentation param into train by setting local variable and re-calling extract
    def _train_with_args():
        dataset = args.data_dir
        models = args.models_dir
        aug_n = args.augmentations_per_image
        # call extract_embeddings with augmentations
        X, y = extract_embeddings(Path(dataset), augmentations_per_image=aug_n)
        if X.shape[0] == 0:
            print("Aucune embedding extraite. Vérifier les images dans data/dataset")
            return

        le = LabelEncoder()
        y_enc = le.fit_transform(y)

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(Xs, y_enc, test_size=0.2, stratify=y_enc, random_state=42)

        clf = LogisticRegression(solver='saga', multi_class='multinomial', max_iter=1000)
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"Accuracy on holdout: {acc:.4f}")
        print(classification_report(y_test, preds, target_names=le.classes_))

        models_dir_path = Path(models)
        models_dir_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, models_dir_path / "classifier.joblib")
        joblib.dump(le, models_dir_path / "label_encoder.joblib")
        joblib.dump(scaler, models_dir_path / "scaler.joblib")
        # compute and save per-class centroids (normalized) for open-set/unknown checks
        centroids = {}
        for cls in le.classes_:
            mask = (y == cls)
            if mask.sum() == 0:
                continue
            vec = X[mask].mean(axis=0)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            centroids[cls] = vec
        joblib.dump(centroids, models_dir_path / "centroids.joblib")
        print("Saved classifier and artifacts to", models_dir_path)

    _train_with_args()
