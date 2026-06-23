"""main_fixed.py
Cleaned Gradio UI for enrollment and recognition.
This file replicates the intended behavior of app/main.py but with fixed indentation and formatting.
"""
import os
from pathlib import Path
from typing import List
from PIL import Image

import gradio as gr

from enroll import save_images_for_student, validate_faces
from recognition import FaceRecognition
from utils import read_student_meta
import io
from typing import Optional

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "dataset"
MODELS_DIR = BASE_DIR / "models"

fr = FaceRecognition(models_dir=str(MODELS_DIR))


def enroll_student(student_id: str, name: str, files: List[str], captures: Optional[list] = None):
    # captures: list of PIL.Image captured from webcam (if any)
    if not student_id:
        return "Erreur: renseigner un identifiant d'eleve (student_id)."
    # allow enrollment either via uploaded files or via captured webcam images
    images = []
    if files and len(files) > 0:
        # files is a list of file paths (strings) when using type='filepath'
        for fp in files:
            try:
                img = Image.open(fp).convert('RGB')
                images.append(img)
            except Exception:
                return f"Erreur: impossible d'ouvrir le fichier {fp}."
    elif captures and len(captures) > 0:
        # captures are already PIL.Image objects from Gradio webcam
        images = captures
    else:
        return "Erreur: envoyer au moins 5 images (10 recommandé) via upload ou camera."

    valid = validate_faces(images)
    if not all(valid):
        return "Attention: certaines images n'ont pas de visage détecté. Veuillez vérifier."      
    out = save_images_for_student(student_id, images, name=name, base_dir=str(DATA_DIR))
    return f"Enrôlement sauvegardé pour {student_id} dans {out}"


def add_capture(img: Image.Image, captures: list):
    """Add a webcam capture to the captures list and return updated list for state and gallery."""
    imgs = captures or []
    if img is None:
        return imgs, imgs
    try:
        pil = img.convert('RGB') if hasattr(img, 'convert') else Image.fromarray(img)
        imgs = imgs + [pil]
    except Exception:
        return captures or [], captures or []
    return imgs, imgs


def recognize_image(img: Image.Image):
    if img is None:
        return "Aucune image reçue"
    label, proba = fr.predict(img, proba_threshold=0.7)
    if label is None:
        return "Non reconnu (proba insuffisante ou pas d'artefacts entrainés)."
    # If explicit unknown, return simple message
    l = str(label).lower()
    if l in ('unknown', '__unknown__', 'unknow'):
        return f"unknown (confiance={proba:.2f})"
    # Otherwise, try to read student's meta.txt to display first name, last name and id
    meta = read_student_meta(label, dataset_dir=str(DATA_DIR))
    if meta and 'name' in meta:
        # assume name is 'prenom nom' or similar
        name = meta.get('name')
        parts = name.split()
        prenom = parts[0].capitalize() if parts else ''
        nom = ' '.join(p.capitalize() for p in parts[1:]) if len(parts) > 1 else ''
        display_name = f"{prenom} {nom}".strip()
        return f"Reconnu: {display_name} (ID: {label}) (confiance={proba:.2f})"
    # fallback: show label (id)
    return f"{label} (confiance={proba:.2f})"


with gr.Blocks(title="FaceID - Classe") as demo:
    gr.Markdown("""# Application de reconnaissance faciale - Classe
Inscription: upload 8-12 images. Reconnaissance: webcam ou upload.
""")

    with gr.Tab("Inscription"):
        with gr.Row():
            student_id = gr.Textbox(label="ID étudiant (unique)")
            name = gr.Textbox(label="Nom et prénom")

        # gr.File returns file paths with type="filepath" in this Gradio version
        files = gr.File(label="Uploader plusieurs images (ctrl/cmd+click)", file_count="multiple", type="filepath")
        captures_state = gr.State([])

        with gr.Row():
            webcam = gr.Image(label="Camera")
            capture_btn = gr.Button("Capturer")
            # Auto-capture controls: client-side JS will simulate clicks on the Capturer button
            auto_html = gr.HTML("""
                <div style='margin-top:6px'>
                    <button id='auto_capture_ui' style='padding:6px 10px;margin-right:8px'>Auto-capture 10</button>
                    <button id='cancel_auto_ui' style='padding:6px 10px'>Annuler</button>
                </div>
                <script>
                (function(){
                    let timers = [];
                    function findCapturerButton(){
                        const btns = Array.from(document.querySelectorAll('button'));
                        return btns.find(b=>b.innerText && b.innerText.trim().toLowerCase().includes('capturer'));
                    }
                    document.getElementById('auto_capture_ui').addEventListener('click', function(){
                        const capturer = findCapturerButton();
                        if(!capturer){ alert('Bouton Capturer introuvable'); return; }
                        // take 10 captures at 400ms intervals
                        const N = 10; const interval = 400;
                        for(let i=0;i<N;i++){
                            const t = setTimeout(()=>{ capturer.click(); }, i*interval);
                            timers.push(t);
                        }
                    });
                    document.getElementById('cancel_auto_ui').addEventListener('click', function(){ timers.forEach(t=>clearTimeout(t)); timers = []; });
                })();
                </script>
            """)

        captured_gallery = gr.Gallery(label="Captures", columns=5)
        capture_btn.click(fn=add_capture, inputs=[webcam, captures_state], outputs=[captures_state, captured_gallery])

        enroll_btn = gr.Button("Enrôler")
        enroll_out = gr.Textbox(label="Résultat")
        enroll_btn.click(fn=enroll_student, inputs=[student_id, name, files, captures_state], outputs=[enroll_out])

    with gr.Tab("Reconnaissance"):
        # Basic image input (upload). Webcam capture might not be available in this Gradio version.
        img_in = gr.Image(label="Webcam / Upload")
        recog_btn = gr.Button("Scanner")
        recog_out = gr.Textbox(label="Résultat")
        recog_btn.click(fn=recognize_image, inputs=[img_in], outputs=[recog_out])


if __name__ == "__main__":
    demo.launch(share=False)
