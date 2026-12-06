"""Étape 1 : prétraitement des images de formes (forme blanche sur fond noir).

Lancer :  python pretraitement.py
Produit une planche « avant / après » dans le dossier resultats.
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_IMAGES = RACINE / 'Formes' / 'Formes'
DOSSIER_RESULTATS = RACINE / 'resultats'

SEUIL = 127     # au-dessus : forme, en dessous : fond
TAILLE = 256    # côté de l'image normalisée
MARGE = 8       # bord noir conservé autour de la forme


def binariser(gris):
    """Noir et blanc strict : le JPEG a créé des niveaux de gris intermédiaires."""
    return gris > SEUIL


def garder_plus_grande_composante(masque):
    """Supprime les petits morceaux isolés (8-connexité) et ne garde que la forme principale."""
    etiquettes, nombre = ndi.label(masque, structure=np.ones((3, 3)))
    if nombre <= 1:
        return masque
    aires = np.bincount(etiquettes.ravel())[1:]       # l'étiquette 0 est le fond
    return etiquettes == (np.argmax(aires) + 1)


def boucher_trous(masque):
    """Les trous parasites créeraient de fausses boucles dans le squelette."""
    return ndi.binary_fill_holes(masque)


def normaliser_taille(masque):
    """Recadre sur la forme puis la centre dans une image TAILLE x TAILLE, sans la déformer.

    Les descripteurs ne dépendent alors plus de la position ni de l'échelle de la forme.
    """
    lignes, colonnes = np.nonzero(masque)
    forme = masque[lignes.min():lignes.max() + 1, colonnes.min():colonnes.max() + 1]
    h, w = forme.shape
    echelle = (TAILLE - 2 * MARGE) / max(h, w)        # même facteur en hauteur et en largeur
    nh, nw = max(1, round(h * echelle)), max(1, round(w * echelle))
    redim = Image.fromarray(forme.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.BILINEAR)
    sortie = np.zeros((TAILLE, TAILLE), dtype=bool)
    y, x = (TAILLE - nh) // 2, (TAILLE - nw) // 2
    sortie[y:y + nh, x:x + nw] = np.asarray(redim) > SEUIL
    return sortie


def lisser_contour(masque):
    """Filtre médian 5x5 : enlève les dents d'escalier, qui créent de fausses branches au squelette."""
    return ndi.median_filter(masque.astype(np.uint8), size=5).astype(bool)


def mettre_en_blanc_sur_noir(gris):
    """La base contient des formes blanches sur fond noir : un dessin noir sur fond clair est inversé."""
    bord = np.concatenate([gris[0], gris[-1], gris[:, 0], gris[:, -1]])
    return 255 - gris if (bord > SEUIL).mean() > 0.5 else gris


def pretraiter_tableau(gris):
    """Chaîne complète : image en niveaux de gris (tableau uint8) -> masque booléen TAILLE x TAILLE."""
    masque = binariser(mettre_en_blanc_sur_noir(np.asarray(gris, dtype=np.uint8)))
    if not masque.any() or masque.all():
        raise ValueError('aucune forme détectée')
    masque = boucher_trous(garder_plus_grande_composante(masque))
    masque = normaliser_taille(masque)
    masque = lisser_contour(masque)
    # le lissage peut détacher un détail très fin : on nettoie une dernière fois
    return boucher_trous(garder_plus_grande_composante(masque))


def pretraiter(chemin):
    """Chaîne complète : fichier image -> masque booléen TAILLE x TAILLE."""
    return pretraiter_tableau(np.asarray(Image.open(chemin).convert('L')))


def classe_de(chemin):
    """« apple-12.jpg » -> « apple »."""
    return re.sub(r'-\d+$', '', Path(chemin).stem)


def lister_images():
    """Chemins de toutes les images, triés par classe puis par numéro."""
    def cle(chemin):
        numero = re.search(r'(\d+)$', chemin.stem)
        return classe_de(chemin), int(numero.group(1)) if numero else 0
    return sorted(DOSSIER_IMAGES.glob('*.jpg'), key=cle)


def planche_controle(exemples, sortie):
    """Image « avant (haut) / après (bas) » pour quelques exemples."""
    case = 200
    planche = Image.new('RGB', (case * len(exemples), 2 * case + 20), (180, 60, 60))
    dessin = ImageDraw.Draw(planche)
    for k, chemin in enumerate(exemples):
        avant = Image.open(chemin).convert('L')
        avant.thumbnail((case - 6, case - 6))
        planche.paste(avant, (k * case + 3, 3))
        apres = Image.fromarray(pretraiter(chemin).astype(np.uint8) * 255).resize((case - 6, case - 6))
        planche.paste(apres, (k * case + 3, case + 3))
        dessin.text((k * case + 6, 2 * case + 5), chemin.stem, fill=(255, 255, 255))
    planche.save(sortie)


if __name__ == '__main__':
    images = lister_images()
    morceaux, trous = 0, 0
    for chemin in images:
        m = pretraiter(chemin)
        assert m.shape == (TAILLE, TAILLE) and m.any(), f'masque invalide : {chemin.name}'
        morceaux += ndi.label(m, structure=np.ones((3, 3)))[1] != 1
        trous += (boucher_trous(m) & ~m).any()
    print(f'{len(images)} images prétraitées')
    print(f'images avec plusieurs morceaux : {morceaux} | images avec des trous : {trous}')

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    noms = ['apple-1', 'bat-1', 'bird-4', 'camel-2', 'carriage-01', 'children-1', 'classic-1']
    planche_controle([DOSSIER_IMAGES / f'{n}.jpg' for n in noms], DOSSIER_RESULTATS / 'controle_pretraitement.png')
    print('planche :', DOSSIER_RESULTATS / 'controle_pretraitement.png')
