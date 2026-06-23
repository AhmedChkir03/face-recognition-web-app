"""main.py
Gradio UI: Inscription (upload only) et Reconnaissance (upload).
This is the simpler UI before camera was added.
"""
from pathlib import Path
from typing import List, Optional
from PIL import Image

import gradio as gr

from .enroll import save_images_for_student, validate_faces
from .recognition import FaceRecognition
from .utils import read_student_meta
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "dataset"
MODELS_DIR = BASE_DIR / "models"

fr = FaceRecognition(models_dir=str(MODELS_DIR))


def enroll_student(student_id: str, name: str, files: List[str]):
    """Enroll a student using uploaded image files (no webcam capture).
    files: list of file paths (gr.File with type='filepath')
    """
    if not student_id:
        return "Erreur: renseigner un identifiant d'eleve (student_id)."
    if not files or len(files) < 5:
        return "Erreur: envoyer au moins 5 images (10 recommandé) via upload."

    images = []
    for fp in files:
        try:
            img = Image.open(fp).convert('RGB')
            images.append(img)
        except Exception:
            return f"Erreur: impossible d'ouvrir le fichier {fp}."

    valid = validate_faces(images)
    if not all(valid):
        return "Attention: certaines images n'ont pas de visage détecté. Veuillez vérifier."

    out = save_images_for_student(student_id, images, name=name, base_dir=str(DATA_DIR))
    return f"Enrôlement sauvegardé pour {student_id} dans {out}"


def recognize_image(img: Image.Image):
    if img is None:
        return "Aucune image reçue"
    label, proba = fr.predict(img, proba_threshold=0.7)
    if label is None:
        return "Non reconnu (proba insuffisante ou pas d'artefacts entrainés)."

    l = str(label).lower()
    if l in ("unknown", "__unknown__", "unknow"):
        return f"unknown (confiance={proba:.2f})"

    meta = read_student_meta(label, dataset_dir=str(DATA_DIR))
    if meta and 'name' in meta:
        name = meta.get('name')
        parts = name.split()
        prenom = parts[0].capitalize() if parts else ''
        nom = ' '.join(p.capitalize() for p in parts[1:]) if len(parts) > 1 else ''
        display_name = f"{prenom} {nom}".strip()
        return f"Reconnu: {display_name} (ID: {label}) (confiance={proba:.2f})"

    return f"{label} (confiance={proba:.2f})"


with gr.Blocks(title="FaceID - Classe") as demo:
    gr.Markdown("""# Application de reconnaissance faciale - Classe
Inscription: upload 8-12 images. Reconnaissance: upload d'image.
""")

    with gr.Tab("Inscription"):
        with gr.Row():
            student_id = gr.Textbox(label="ID étudiant (unique)")
            name = gr.Textbox(label="Nom et prénom")

        files = gr.File(label="Uploader plusieurs images (ctrl/cmd+click)", file_count="multiple", type="filepath")
        enroll_btn = gr.Button("Enrôler")
        # Entrainer button placed above the result label per request
        train_btn = gr.Button("Entrainer")
        enroll_out = gr.Textbox(label="Résultat")
        enroll_btn.click(fn=enroll_student, inputs=[student_id, name, files], outputs=[enroll_out])

        def train_model() -> str:
            """Run the training script using the same Python interpreter and return a status message.

            This executes `app/train.py` with default args and waits for completion.
            """
            try:
                train_script = str(BASE_DIR / "app" / "train.py")
                cmd = [sys.executable, train_script, "--data-dir", str(DATA_DIR), "--models-dir", str(MODELS_DIR), "--augmentations-per-image", "8"]
                # Run and capture output; this will block until training finishes.
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0:
                    try:
                        # reload models in the running FaceRecognition instance so new classes are available
                        fr._load_models()
                    except Exception:
                        # non-fatal: still report success but warn in message
                        return "Entraînement terminé avec succès (échec du rechargement des modèles en mémoire). Redémarrez l'application si nécessaire."
                    return "Entraînement terminé avec succès et modèles rechargés."
                else:
                    # include stderr for debugging
                    return f"Erreur lors de l'entraînement:\n{proc.stderr.strip()}"
            except Exception as e:
                return f"Erreur interne lors du lancement de l'entraînement: {e}"

        train_btn.click(fn=train_model, inputs=[], outputs=[enroll_out])

    with gr.Tab("Reconnaissance"):
        img_in = gr.Image(label="Image / Upload")
        recog_btn = gr.Button("Scanner")
        recog_out = gr.Textbox(label="Résultat")
        recog_btn.click(fn=recognize_image, inputs=[img_in], outputs=[recog_out])


if __name__ == "__main__":
    demo.launch(share=False)


def serve(share: bool = False):
    """Programmatic entrypoint for launcher scripts or PyInstaller bundles.

    Call `serve()` to start the Gradio app from another script (e.g. `run_app.py`).
    """
    demo.launch(share=share)
