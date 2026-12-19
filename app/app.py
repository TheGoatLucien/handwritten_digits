"""Application Flask (jours 12 et 13, fiches 22 à 24) : reconnaître un chiffre manuscrit.

  - le modèle models/best.keras est chargé UNE fois, au démarrage (pas à chaque requête)
  - route "/"        : affiche templates/index.html (formulaire d'envoi)
  - route "/predict" : valide l'image (présente, lisible, 28 x 28), la prépare comme à
                       l'entraînement, renvoie le chiffre prédit + les 10 probabilités
                       (erreur -> code 400 + message clair)
  - bonus : route "/predict_dessin" pour un chiffre dessiné dans la page, avec ou sans
            correction (app/dessin.py), et enregistrement du dessin dans data/dessins/

Lancer depuis la racine du dépôt :  flask --app app/app run
"""

import base64
import io
import os
from pathlib import Path

# Comme dans les notebooks : à mettre AVANT d'importer TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from tensorflow import keras

from app.dessin import DessinVide, brut, corriger, decouper

# Chemin construit à partir de ce fichier : ça marche quel que soit le dossier de lancement
RACINE = Path(__file__).resolve().parent.parent
CHEMIN_MODELE = RACINE / "models" / "best.keras"
TAILLE = (28, 28)  # format MNIST : 28 x 28 pixels, chiffre blanc sur fond noir
DOSSIER_DESSINS = RACINE / "data" / "dessins"  # les dessins enregistrés : <vrai chiffre>_<n>.png

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # on refuse les fichiers de plus de 2 Mo

# Chargé une seule fois, quand l'application démarre
model = keras.models.load_model(CHEMIN_MODELE)
print(f"Modèle chargé une fois au démarrage : {CHEMIN_MODELE.name}")


class EntreeInvalide(Exception):
    """L'image envoyée ne convient pas : le message est affiché à l'utilisateur."""


def ouvrir_image(fichier):
    """Ouvre le fichier envoyé avec Pillow."""
    if fichier is None or fichier.filename == "":
        raise EntreeInvalide("Aucun fichier reçu : choisis une image avant d'envoyer.")
    try:
        image = Image.open(fichier.stream)
        image.load()  # lit vraiment les pixels (un fichier abîmé échoue ici)
    except (UnidentifiedImageError, OSError):
        raise EntreeInvalide("Ce fichier n'est pas une image lisible (PNG ou JPEG attendu).")
    return image


def lire_image(fichier):
    """Ouvre l'image et vérifie qu'elle est au format MNIST (28 x 28)."""
    image = ouvrir_image(fichier)
    if image.size != TAILLE:
        largeur, hauteur = image.size
        raise EntreeInvalide(
            f"L'image fait {largeur} x {hauteur} pixels : il faut une image de 28 x 28 pixels "
            "(format MNIST)."
        )
    return image


def preparer(image):
    """Exactement le même prétraitement qu'à l'entraînement (src/data.py)."""
    gris = image.convert("L")                         # niveaux de gris, 1 seul canal
    pixels = np.asarray(gris, dtype="float32") / 255  # pixels entre 0 et 1
    return pixels.reshape(1, 28, 28, 1)               # 1 image, 28 x 28, 1 canal


def predire(image):
    """Renvoie le chiffre prédit, sa probabilité et les 10 probabilités (en float Python).

    Fonction séparée pour pouvoir la réutiliser (bonus : chiffre dessiné dans un canvas).
    """
    # predict() utilise le modèle en mode prédiction : les couches d'augmentation
    # (rotation, décalage) du début du modèle ne font alors rien
    probas = model.predict(preparer(image), verbose=0)[0]
    probabilites = [float(p) for p in probas]  # float32 NumPy -> float Python (pour le JSON)
    chiffre = int(np.argmax(probas))
    return {"prediction": chiffre, "confiance": probabilites[chiffre], "probabilites": probabilites}


def veut_du_json():
    """La page (avec fetch) demande du JSON ; un formulaire envoyé sans JavaScript demande du HTML."""
    choix = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return choix != "text/html"


def repondre(resultat=None, erreur=None):
    code = 400 if erreur else 200
    if veut_du_json():
        return jsonify(resultat if resultat else {"erreur": erreur}), code
    return render_template("index.html", resultat=resultat, erreur=erreur), code


@app.route("/")
def accueil():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        image = lire_image(request.files.get("file"))
    except EntreeInvalide as e:
        return repondre(erreur=str(e))
    return repondre(resultat=predire(image))



# --- Bonus (jour 13) : le chiffre dessiné dans la page ---

def enregistrer_dessin(dessin, vrai_chiffre):
    """Garde le dessin d'origine (sans correction) avec son vrai chiffre, pour le notebook 4."""
    if vrai_chiffre not in list("0123456789"):
        raise EntreeInvalide("Pour enregistrer le dessin, indique le vrai chiffre (de 0 à 9).")
    DOSSIER_DESSINS.mkdir(parents=True, exist_ok=True)
    n = 1
    while (DOSSIER_DESSINS / f"{vrai_chiffre}_{n}.png").exists():
        n += 1  # premier numéro libre : on n'écrase jamais un dessin
    chemin = DOSSIER_DESSINS / f"{vrai_chiffre}_{n}.png"
    dessin.save(chemin)
    return chemin.name


@app.route("/predict_dessin", methods=["POST"])
def predict_dessin():
    """Formulaire attendu : file (le PNG du dessin, taille libre), corrige ("1" ou "0"),
    enregistrer ("1" pour garder le dessin) et vrai_chiffre (si on l'enregistre)."""
    enregistre = None
    try:
        dessin = ouvrir_image(request.files.get("file"))
        try:
            decouper(dessin)
        except DessinVide:
            raise EntreeInvalide("Le cadre est vide : dessine un chiffre d'abord.")
        if request.form.get("enregistrer") == "1":
            enregistre = enregistrer_dessin(dessin, request.form.get("vrai_chiffre", ""))
    except EntreeInvalide as e:
        return jsonify(erreur=str(e)), 400

    image = corriger(dessin) if request.form.get("corrige", "1") == "1" else brut(dessin)
    resultat = predire(image)
    # On renvoie aussi l'image 28 x 28, pour montrer ce que le modèle voit vraiment
    tampon = io.BytesIO()
    image.save(tampon, format="PNG")
    resultat["image_preparee"] = "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()
    resultat["enregistre"] = enregistre
    resultat["nb_dessins"] = len(list(DOSSIER_DESSINS.glob("[0-9]_*.png")))
    return jsonify(resultat)


@app.errorhandler(413)
def fichier_trop_gros(_erreur):
    # Flask refuse lui-même les fichiers trop gros : on renvoie un message clair
    return repondre(erreur="Fichier trop lourd (2 Mo au maximum).")[0], 413
