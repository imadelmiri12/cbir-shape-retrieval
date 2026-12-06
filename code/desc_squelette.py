"""Étape 3 : descripteurs calculés à partir du squelette de la forme.

Entrée : un masque booléen 256x256 produit par pretraitement.py.
Lancer :  python desc_squelette.py
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from pretraitement import (DOSSIER_RESULTATS, classe_de, lister_images, normaliser_taille, pretraiter)

LONGUEUR_ELAGAGE = 10   # une branche plus courte (en pixels) est considérée comme du bruit
RAYON_ORIENTATION = 5   # voisinage utilisé pour estimer la direction locale
N_BINS_EPAISSEUR = 8
N_BINS_ORIENTATION = 6
N_BINS_REPARTITION = 8
# les 8 voisins d'un pixel, dans l'ordre du tour
VOISINS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def nombre_de_croisements(squelette):
    """Pour chaque pixel du squelette : nombre de passages 0 -> 1 en faisant le tour des 8 voisins.

    1 = extrémité, 2 = milieu d'une branche, 3 ou plus = jonction.
    """
    s = np.pad(squelette, 1)
    tour = np.array([s[1 + dy:s.shape[0] - 1 + dy, 1 + dx:s.shape[1] - 1 + dx] for dy, dx in VOISINS])
    return ((~tour) & np.roll(tour, -1, axis=0)).sum(0) * squelette


def elaguer(squelette, longueur=LONGUEUR_ELAGAGE):
    """Supprime les petites branches parasites : extrémité -> jonction en moins de `longueur` pixels."""
    s = squelette.copy()
    cn = nombre_de_croisements(s)
    jonctions = set(zip(*np.nonzero(cn >= 3)))
    for depart in zip(*np.nonzero(cn == 1)):
        chemin, courant = [depart], depart
        while len(chemin) <= longueur:
            y, x = courant
            suivants = [(y + dy, x + dx) for dy, dx in VOISINS
                        if 0 <= y + dy < s.shape[0] and 0 <= x + dx < s.shape[1]
                        and s[y + dy, x + dx] and (y + dy, x + dx) not in chemin]
            if any(v in jonctions for v in suivants):    # branche courte arrivée à une jonction
                for p in chemin:
                    s[p] = False
                break
            if not suivants:
                break
            courant = min(suivants, key=lambda v: abs(v[0] - y) + abs(v[1] - x))   # voisin direct d'abord
            chemin.append(courant)
    return skeletonize(s)


def squelette_de(masque):
    return elaguer(skeletonize(masque))


def longueur_totale(s):
    """Longueur du squelette : 1 par pas horizontal ou vertical, racine de 2 par pas diagonal."""
    droit = (s[:, 1:] & s[:, :-1]).sum() + (s[1:] & s[:-1]).sum()
    # un pas diagonal ne compte que s'il n'existe pas déjà un chemin en « escalier »
    d1 = s[1:, 1:] & s[:-1, :-1] & ~s[1:, :-1] & ~s[:-1, 1:]
    d2 = s[1:, :-1] & s[:-1, 1:] & ~s[1:, 1:] & ~s[:-1, :-1]
    return droit + np.sqrt(2) * (d1.sum() + d2.sum())


def points_remarquables(s):
    """(nombre d'extrémités, nombre de jonctions). Les pixels de jonction voisins comptent pour un."""
    cn = nombre_de_croisements(s)
    return int((cn == 1).sum()), int(ndi.label(cn >= 3, structure=np.ones((3, 3)))[1])


def topologie(s):
    extremites, jonctions = points_remarquables(s)
    return np.array([extremites, jonctions, extremites / (jonctions + 1)], dtype=float)


def longueurs(s, aire):
    """Longueur totale et longueur moyenne d'une branche, rapportées à la taille de la forme."""
    jonctions = ndi.binary_dilation(nombre_de_croisements(s) >= 3, structure=np.ones((3, 3)))
    branches = ndi.label(s & ~jonctions, structure=np.ones((3, 3)))[1]
    total = longueur_totale(s)
    return np.array([total, total / max(branches, 1)]) / np.sqrt(aire)


def epaisseur(s, masque):
    """Le long du squelette, la distance au bord donne la demi-épaisseur locale de la forme."""
    d = ndi.distance_transform_edt(masque)[s]
    histogramme = np.histogram(d / d.max(), bins=N_BINS_EPAISSEUR, range=(0, 1))[0] / d.size
    aire = masque.sum()
    return np.concatenate([histogramme, [d.mean() / np.sqrt(aire), d.max() / np.sqrt(aire), d.std() / d.mean()]])


def orientations(s, masque):
    """Directions locales du squelette, mesurées par rapport à l'axe principal de la forme.

    L'angle est replié entre 0° et 90° : le résultat ne change ni par rotation ni par miroir.
    """
    ys, xs = np.nonzero(masque)
    valeurs, vecteurs = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
    axe = np.arctan2(vecteurs[1, 1], vecteurs[0, 1])
    points = np.column_stack(np.nonzero(s))[:, ::-1].astype(float)      # (x, y)
    angles = []
    for p in points:
        proches = points[np.abs(points - p).max(1) <= RAYON_ORIENTATION]
        if len(proches) < 3:
            continue
        _, v = np.linalg.eigh(np.cov(proches.T))
        ecart = abs(np.arctan2(v[1, 1], v[0, 1]) - axe) % np.pi
        angles.append(min(ecart, np.pi - ecart))
    histogramme = np.histogram(angles, bins=N_BINS_ORIENTATION, range=(0, np.pi / 2))[0]
    return histogramme / max(len(angles), 1)


def repartition(s, masque):
    """Distances des pixels du squelette au centre de la forme : structure ramassée ou étalée ?"""
    ys, xs = np.nonzero(masque)
    cy, cx = ys.mean(), xs.mean()
    rayon_max = np.hypot(ys - cy, xs - cx).max()
    y, x = np.nonzero(s)
    histogramme = np.histogram(np.hypot(y - cy, x - cx) / rayon_max, bins=N_BINS_REPARTITION, range=(0, 1))[0]
    return histogramme / max(len(y), 1)


def descripteurs_squelette(masque):
    """Les 5 descripteurs du squelette d'un masque, rangés par nom (30 valeurs au total)."""
    s = squelette_de(masque)
    return {'topologie': topologie(s),
            'longueur': longueurs(s, masque.sum()),
            'epaisseur': epaisseur(s, masque),
            'orientation': orientations(s, masque),
            'repartition': repartition(s, masque)}


def tester_formes_connues():
    """Formes dont on connaît la réponse : une barre (2 extrémités) et une croix (4 extrémités)."""
    barre = np.zeros((256, 256), bool)
    barre[118:138, 30:226] = True
    croix = barre | barre.T
    for nom, forme, attendu in (('barre', barre, 2), ('croix', croix, 4)):
        extremites, jonctions = points_remarquables(squelette_de(forme))
        print(f'  {nom} : {extremites} extrémités (attendu {attendu}), {jonctions} jonction(s)')
        assert extremites == attendu, f'{nom} : nombre d\'extrémités inattendu'


def planche(noms, sortie):
    """Formes avec leur squelette en rouge."""
    case, images = 256, []
    for chemin in (p for n in noms for p in lister_images() if p.stem == n):
        masque = pretraiter(chemin)
        rgb = np.stack([masque * 255] * 3, axis=-1).astype(np.uint8)
        rgb[ndi.binary_dilation(squelette_de(masque))] = (220, 20, 20)
        images.append((chemin.stem, Image.fromarray(rgb)))
    colonnes = 4
    lignes = (len(images) + colonnes - 1) // colonnes
    toile = Image.new('RGB', (colonnes * (case + 6), lignes * (case + 20)), (40, 90, 160))
    dessin = ImageDraw.Draw(toile)
    for k, (nom, image) in enumerate(images):
        x, y = (k % colonnes) * (case + 6), (k // colonnes) * (case + 20)
        toile.paste(image, (x, y))
        dessin.text((x + 4, y + case + 4), nom, fill=(255, 255, 255))
    toile.save(sortie)


if __name__ == '__main__':
    print('Test sur des formes connues :')
    tester_formes_connues()

    images = lister_images()
    tous = [descripteurs_squelette(pretraiter(p)) for p in images]
    vecteurs = np.array([np.concatenate(list(d.values())) for d in tous])
    assert np.isfinite(vecteurs).all(), 'valeur invalide dans un descripteur'
    print(f'\n{vecteurs.shape[0]} images, vecteur de squelette de {vecteurs.shape[1]} valeurs')
    print('tailles :', {k: len(v) for k, v in tous[0].items()})

    print('\nMoyennes par classe :')
    print(f'{"classe":10s} extrémités  jonctions  longueur')
    classes = np.array([classe_de(p) for p in images])
    topo = np.array([d['topologie'] for d in tous])
    long_ = np.array([d['longueur'] for d in tous])
    for c in dict.fromkeys(classes):
        sel = classes == c
        print(f'{c:10s} {topo[sel, 0].mean():9.1f} {topo[sel, 1].mean():10.1f} {long_[sel, 0].mean():9.2f}')

    masque = pretraiter(next(p for p in images if p.stem == 'camel-2'))
    reference = descripteurs_squelette(masque)
    print('\nÉcart relatif après transformation (camel-2) :')
    for nom, variante in {'miroir': masque[:, ::-1], 'rotation 90°': np.rot90(masque),
                          'moitié': masque[::2, ::2]}.items():
        d = descripteurs_squelette(normaliser_taille(variante))
        print(f'  {nom:13s}', ' | '.join(f'{k} {np.linalg.norm(d[k] - v) / np.linalg.norm(v):6.1%}'
                                          for k, v in reference.items()))

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    sortie = DOSSIER_RESULTATS / 'controle_squelette.png'
    planche(['apple-1', 'bat-1', 'bird-4', 'camel-2', 'carriage-01', 'children-1', 'chopper-01', 'classic-1'], sortie)
    print('\nplanche :', sortie)
