"""Tests pytest de l'application (jour 13, fiche 23). Lancer depuis la racine : pytest -v

Le client de test de Flask envoie de fausses requêtes à l'application, sans lancer de serveur.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

import app.app as module
from app.dessin import corriger

IMAGES = Path(__file__).parent / "images"


@pytest.fixture
def client():
    module.app.config["TESTING"] = True
    return module.app.test_client()


def en_png(image):
    tampon = io.BytesIO()
    image.save(tampon, format="PNG")
    return tampon.getvalue()


def envoyer(client, contenu, route="/predict", **champs):
    return client.post(route, data={"file": (io.BytesIO(contenu), "envoi.png"), **champs})


# --- 1. Une image MNIST connue est bien classée ---

@pytest.mark.parametrize("nom", ["7_0.png", "2_1.png", "5_8.png"])
def test_image_connue_bien_classee(client, nom):
    reponse = envoyer(client, (IMAGES / nom).read_bytes())
    assert reponse.status_code == 200
    assert reponse.get_json()["prediction"] == int(nom[0])  # le vrai chiffre est dans le nom


# --- 2. Une entrée invalide est refusée avec un message (code 400) ---

@pytest.mark.parametrize("donnees", [
    pytest.param({"file": (io.BytesIO(b"bonjour"), "texte.txt")}, id="fichier texte"),
    pytest.param({"file": (io.BytesIO(en_png(Image.new("L", (100, 100)))), "grande.png")}, id="image 100x100"),
    pytest.param({}, id="aucun fichier"),
])
def test_entree_invalide_refusee(client, donnees):
    reponse = client.post("/predict", data=donnees)
    assert reponse.status_code == 400
    assert reponse.get_json()["erreur"]


# --- 3. Les 10 probabilités somment à 1 ---

def test_probabilites_somment_a_1(client):
    probabilites = envoyer(client, (IMAGES / "7_0.png").read_bytes()).get_json()["probabilites"]
    assert len(probabilites) == 10
    assert sum(probabilites) == pytest.approx(1.0, abs=1e-5)


# --- Bonus : le chiffre dessiné ---

def faux_dessin(nom="7_0.png", cote=280, coin=(0, 0)):
    """Imite un dessin : un chiffre MNIST agrandi sur un cadre noir de 280 x 280."""
    dessin = Image.new("L", (280, 280), 0)
    dessin.paste(Image.open(IMAGES / nom).convert("L").resize((cote, cote)), coin)
    return dessin


def test_page_affichee(client):
    assert client.get("/").status_code == 200


def test_cadre_vide_refuse(client):
    reponse = envoyer(client, en_png(Image.new("L", (280, 280), 0)), "/predict_dessin")
    assert reponse.status_code == 400
    assert "dessine un chiffre d'abord" in reponse.get_json()["erreur"]


@pytest.mark.parametrize("nom", ["7_0.png", "2_1.png", "5_8.png"])
def test_chiffre_agrandi_bien_classe(client, nom):
    reponse = envoyer(client, en_png(faux_dessin(nom)), "/predict_dessin", corrige="1")
    assert reponse.status_code == 200
    assert reponse.get_json()["prediction"] == int(nom[0])


def test_dessin_corrige_ressemble_a_mnist():
    petit_dans_un_coin = faux_dessin(cote=120, coin=(150, 10))
    for dessin in (petit_dans_un_coin, ImageOps.invert(petit_dans_un_coin)):  # fond noir, fond blanc
        image = corriger(dessin)
        pixels = np.asarray(image, dtype="float64")
        assert image.size == (28, 28)
        assert pixels[0, 0] == 0  # fond noir
        lignes, colonnes = np.indices(pixels.shape)
        assert ((lignes + 0.5) * pixels).sum() / pixels.sum() == pytest.approx(14, abs=1)    # centré
        assert ((colonnes + 0.5) * pixels).sum() / pixels.sum() == pytest.approx(14, abs=1)


def test_enregistrer_un_dessin(client, tmp_path, monkeypatch):
    # On écrit dans un dossier temporaire, pour ne pas toucher aux vrais dessins
    monkeypatch.setattr(module, "DOSSIER_DESSINS", tmp_path)
    dessin = en_png(faux_dessin())
    # sans le vrai chiffre : refusé, et rien n'est écrit
    assert envoyer(client, dessin, "/predict_dessin", enregistrer="1").status_code == 400
    assert list(tmp_path.iterdir()) == []
    for _ in range(2):
        envoyer(client, dessin, "/predict_dessin", enregistrer="1", vrai_chiffre="7")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["7_1.png", "7_2.png"]
