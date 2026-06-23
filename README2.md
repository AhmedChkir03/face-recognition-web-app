Créer et activer l'environnement virtuel (cmd.exe)

Créer venv:

python -m venv venv

Activer venv (cmd.exe):

venv\Scripts\activate

Installer les dépendances

pip install --upgrade pip
pip install -r requirements.txt

i l'installation de torch échoue, prends la commande recommandée sur https://pytorch.org/ ; pour CPU-only exemple :

pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu

Lancer l'application Gradio (option 1 — via module app)
Après activation :

python -m app.main

ou, si tu veux être explicite avec le venv :



venv\Scripts\python.exe -m app.main
python app\train.py --data-dir data\dataset --models-dir models --augmentations-per-image 8