"""Bonus (jour 13, fiche 24) : rendre un chiffre dessiné à la souris semblable à une image MNIST.

Une image MNIST fait 28 x 28, trait blanc sur fond noir, avec un chiffre qui tient dans un carré
de 20 x 20 pixels et qui est placé selon son centre de masse. Un dessin fait à la souris est plus
grand, et le chiffre peut être petit ou dans un coin.

Trois versions, une correction de plus à chaque fois, pour mesurer l'effet de chacune :
  - brut     : on réduit seulement le dessin à 28 x 28 (aucune correction)
  - recadrer : fond noir si besoin + chiffre découpé, ramené à 20 pixels et placé au milieu
  - corriger : pareil, mais placé selon son centre de masse, comme dans MNIST
"""

import numpy as np
from PIL import Image, ImageOps

SEUIL = 30  # au-dessus de cette valeur (sur 255), un pixel fait partie du trait


class DessinVide(Exception):
    """Il n'y a aucun trait sur le dessin."""


def en_gris(dessin):
    """Niveaux de gris. Les pixels transparents d'un PNG deviennent noirs, comme le fond MNIST."""
    rgba = dessin.convert("RGBA")
    fond = Image.new("RGBA", rgba.size, "black")
    return Image.alpha_composite(fond, rgba).convert("L")


def fond_noir(gris):
    """Inverse les couleurs si le fond est clair (on regarde la moyenne du bord de l'image)."""
    p = np.asarray(gris)
    bord = np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]])
    return ImageOps.invert(gris) if bord.mean() > 127 else gris


def decouper(dessin):
    """Garde le rectangle qui entoure le chiffre et le réduit : son plus grand côté fait 20 pixels."""
    gris = fond_noir(en_gris(dessin))
    boite = gris.point(lambda v: 255 if v > SEUIL else 0).getbbox()
    if boite is None:
        raise DessinVide()
    chiffre = gris.crop(boite)
    echelle = 20 / max(chiffre.size)
    taille = tuple(max(1, round(cote * echelle)) for cote in chiffre.size)
    return chiffre.resize(taille, Image.Resampling.LANCZOS)


def coller(chiffre, gauche, haut):
    """Colle le chiffre sur un carré noir de 28 x 28, sans dépasser du bord."""
    gauche = min(max(gauche, 0), 28 - chiffre.width)
    haut = min(max(haut, 0), 28 - chiffre.height)
    image = Image.new("L", (28, 28), 0)
    image.paste(chiffre, (gauche, haut))
    return image


def brut(dessin):
    return en_gris(dessin).resize((28, 28), Image.Resampling.LANCZOS)


def recadrer(dessin):
    chiffre = decouper(dessin)
    return coller(chiffre, (28 - chiffre.width) // 2, (28 - chiffre.height) // 2)


def corriger(dessin):
    chiffre = decouper(dessin)
    poids = np.asarray(chiffre, dtype="float64")
    lignes, colonnes = np.indices(poids.shape)
    # + 0,5 : le centre d'un pixel ; 14 : le milieu d'une image de 28 pixels
    centre_x = ((colonnes + 0.5) * poids).sum() / poids.sum()
    centre_y = ((lignes + 0.5) * poids).sum() / poids.sum()
    return coller(chiffre, round(14 - centre_x), round(14 - centre_y))
