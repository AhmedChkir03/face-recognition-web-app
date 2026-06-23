"""Launcher script for packaging and local runs.

Checks required directories and starts the Gradio app via `app.main.serve()`.
Designed for PyInstaller one-folder builds: use `pyinstaller --add-data "models;models" run_app.py`.
"""
import sys
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Ensure models and data directories exist (creates if missing)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Lancement de l'application FaceID...")
print(f"Base dir: {BASE_DIR}")

# Import and call the serve entrypoint from app.main
try:
    # adjust import path when running from bundled one-folder
    sys.path.insert(0, str(BASE_DIR))
    from app import main
    if hasattr(main, 'serve'):
        main.serve()
    else:
        # fallback: run the main module as a script
        script = str(BASE_DIR / 'app' / 'main.py')
        os.execv(sys.executable, [sys.executable, script])
except Exception as e:
    print("Erreur lors du lancement de l'application:", e)
    raise
