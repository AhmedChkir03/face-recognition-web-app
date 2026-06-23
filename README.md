# FaceID - Application de reconnaissance faciale (MVP)

But : application locale (Gradio) pour enrôlement d'élèves (10 images) et reconnaissance supervisée.

Stack recommandée : Python 3.9+, facenet-pytorch (MTCNN + InceptionResnetV1) pour embeddings, scikit-learn (LogisticRegression) pour classifieur, Gradio pour UI.

Installation (Windows - bash):

```bash
python -m venv venv
source venv/Scripts/activate
pip install --upgrade pip
pip install -r requirements.txt
# Si besoin (roues CPU PyTorch) :
# pip install torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu
```

Arborescence:
```
app/
  main.py        # UI Gradio
  enroll.py      # utilitaire d'enrôlement
  train.py       # extraction embeddings + entraînement
  recognition.py # inference
  utils.py
data/
  dataset/{student_id}/img_01.jpg ...
models/
  classifier.joblib
  label_encoder.joblib
  scaler.joblib
requirements.txt
README.md
```

Usage rapide:
1. Enrôler des élèves : placer 8-12 images par élève dans `data/dataset/{student_id}/` ou utiliser l'onglet `Inscription` de l'UI.
2. Entraîner le classifieur : `venv/Scripts/python.exe app/train.py --data-dir data/dataset --models-dir models --augmentations-per-image 8`.
3. Lancer l'application : `venv/Scripts/python.exe -m app.main` puis ouvrir le lien Gradio.
activate ven :"source venv/Scripts/activate"
Notes:
- Ce code est un MVP fonctionnel. Tu devras ajuster seuils, augmenter le dataset, et éventuellement utiliser `SGDClassifier.partial_fit` si tu veux des mises à jour incrémentales sans ré-entrainer.
- Pour de meilleures performances sur CPU Intel (Iris Xe), regarde Intel Extension for PyTorch ou conversion OpenVINO (optionnel).

