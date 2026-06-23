"""recognition.py
Fonctions pour charger les modèles (MTCNN + InceptionResnetV1), extraire embeddings
et prédire avec un classifieur scikit-learn sauvegardé.
"""
from typing import Optional, Tuple
import os
import numpy as np
from PIL import Image

try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
except Exception:
    MTCNN = None
    InceptionResnetV1 = None

try:
    import joblib
    from sklearn.preprocessing import StandardScaler
except Exception:
    joblib = None
    StandardScaler = None


class FaceRecognition:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.device = "cpu"
        self.mtcnn = None
        self.resnet = None
        self.classifier = None
        self.label_encoder = None
        self.scaler = None
        self._load_models()

    def _load_models(self):
        # Lazy imports to avoid hard failures on missing libs at import-time
        if MTCNN is None or InceptionResnetV1 is None:
            print("facenet-pytorch n'est pas installé. Installez-le pour utiliser la reconnaissance.")
            return
        self.mtcnn = MTCNN(keep_all=False, device=self.device)
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # Load classifier if exists
        clf_path = os.path.join(self.models_dir, "classifier.joblib")
        le_path = os.path.join(self.models_dir, "label_encoder.joblib")
        scaler_path = os.path.join(self.models_dir, "scaler.joblib")
        centroids_path = os.path.join(self.models_dir, "centroids.joblib")
        if os.path.exists(clf_path) and joblib is not None:
            self.classifier = joblib.load(clf_path)
        if os.path.exists(le_path) and joblib is not None:
            self.label_encoder = joblib.load(le_path)
        if os.path.exists(scaler_path) and joblib is not None:
            self.scaler = joblib.load(scaler_path)
        if os.path.exists(centroids_path) and joblib is not None:
            try:
                self.centroids = joblib.load(centroids_path)
            except Exception:
                self.centroids = None
        else:
            self.centroids = None

    def extract_embedding(self, img: Image.Image) -> Optional[np.ndarray]:
        if self.mtcnn is None or self.resnet is None:
            return None
        # mtcnn returns a cropped, aligned face tensor
        face = self.mtcnn(img)
        if face is None:
            return None
        # face shape: (3,160,160) tensor
        with np.errstate(all='ignore'):
            emb = self.resnet(face.unsqueeze(0)).detach().cpu().numpy()[0]
        return emb

    def predict(self, img: Image.Image, proba_threshold: float = 0.7) -> Tuple[Optional[str], Optional[float]]:
        """Retourne (label, proba) si confidence suffisante, sinon (None, None)."""
        emb = self.extract_embedding(img)
        if emb is None:
            return None, None
        X = emb.reshape(1, -1)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        if self.classifier is None or self.label_encoder is None:
            return None, None
        # thresholds for open-set rejection
        P_TH = proba_threshold
        SIM_TH = 0.65
        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(X)[0]
            idx = int(np.argmax(probs))
            proba = float(probs[idx])
            label = self.label_encoder.inverse_transform([idx])[0]
            # immediate accept if model predicts explicit 'unknown' label
            if label == 'unknown' or label == 'UNKNOWN' or label == '__unknown__':
                return 'unknown', proba
            # check probability threshold
            if proba < P_TH:
                return None, float(proba)
            # if centroids available, check cosine similarity
            if self.centroids is not None and label in self.centroids:
                qn = emb / np.linalg.norm(emb)
                cent = self.centroids[label]
                sim = float(np.dot(qn, cent))
                if sim < SIM_TH:
                    return None, float(proba)
            return label, proba
        else:
            pred = self.classifier.predict(X)[0]
            label = self.label_encoder.inverse_transform([pred])[0]
            return label, 1.0


def match_by_distance(query_emb: np.ndarray, embeddings: np.ndarray, labels: list, metric: str = "cosine"):
    """Compute simple nearest neighbor by cosine or euclidean. Returns (best_label, best_score).
    best_score is similarity for cosine (higher better) or negative distance for euclidean (higher better).
    """
    if metric == "cosine":
        # normalize
        q = query_emb / np.linalg.norm(query_emb)
        E = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        sims = E.dot(q)
        idx = int(np.argmax(sims))
        return labels[idx], float(sims[idx])
    else:
        dists = np.linalg.norm(embeddings - query_emb, axis=1)
        idx = int(np.argmin(dists))
        return labels[idx], -float(dists[idx])
