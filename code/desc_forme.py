"""Étape 2 : descripteurs calculés à partir de la forme et de son contour.

Entrée : un masque booléen 256x256 produit par pretraitement.py.
Lancer :  python desc_forme.py
"""
from math import factorial

import cv2
import numpy as np
from scipy import ndimage as ndi

from pretraitement import classe_de, lister_images, normaliser_taille, pretraiter

N_POINTS = 128      # points gardés sur le contour
N_FREQ = 10         # fréquences de Fourier gardées de chaque côté
N_BINS_RADIAL = 16  # cases de l'histogramme radial
N_POINTS_RADIAL = 512   # plus de points : l'histogramme dépend moins de l'échantillonnage
ORDRE_ZERNIKE = 8       # ordre maximal des moments de Zernike
N_BINS_COURBURE = 12    # cases de l'histogramme de courbure
N_BINS_CORDES = 16      # cases de l'histogramme des cordes


def extraire_contour(masque):
    """Contour extérieur de la forme : tableau (n, 2) de points (x, y)."""
    contours, _ = cv2.findContours(masque.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)


def echantillonner(contour, n=N_POINTS):
    """n points régulièrement espacés le long du contour (même nombre pour toutes les images)."""
    ferme = np.vstack([contour, contour[:1]])
    longueur = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ferme, axis=0), axis=1))])
    positions = np.linspace(0, longueur[-1], n, endpoint=False)
    return np.column_stack([np.interp(positions, longueur, ferme[:, k]) for k in (0, 1)])


def geometrie(masque, contour):
    """5 mesures simples, toutes sans unité (donc indépendantes de la taille)."""
    c = contour.astype(np.float32)
    aire, perimetre = cv2.contourArea(c), cv2.arcLength(c, True)
    enveloppe = cv2.convexHull(c)                       # « élastique » tendu autour de la forme
    largeur, hauteur = cv2.minAreaRect(c)[1]            # plus petit rectangle englobant, même incliné
    m = cv2.moments(masque.astype(np.uint8), binaryImage=True)
    axes = np.linalg.eigvalsh([[m['mu20'], m['mu11']], [m['mu11'], m['mu02']]])   # petit, grand
    return np.array([
        4 * np.pi * aire / perimetre ** 2,              # circularité : proche de 1 pour un disque
        np.sqrt(axes[0] / axes[1]),                     # élongation : 1 = rond, proche de 0 = allongé
        aire / cv2.contourArea(enveloppe),              # solidité : 1 = aucun creux
        aire / (largeur * hauteur),                     # rectangularité : 1 = rectangle plein
        cv2.arcLength(enveloppe, True) / perimetre,     # convexité : petite si le contour est découpé
    ])


def cordes(contour):
    """Distribution des cordes : histogramme des distances entre toutes les paires de points du contour.

    Ces distances ne changent pas quand la forme est déplacée, tournée ou vue en miroir ;
    on divise par la plus longue corde pour ne pas dépendre de la taille.
    """
    p = echantillonner(contour)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)[np.triu_indices(len(p), 1)]     # chaque paire une fois
    return np.histogram(d / d.max(), bins=N_BINS_CORDES, range=(0, 1))[0] / d.size


def fourier(contour):
    """Descripteurs de Fourier : le contour est vu comme un signal complexe z = x + iy.

    - on ignore la fréquence 0          -> indépendant de la position
    - on ne garde que les modules       -> indépendant de la rotation, du point de départ et du miroir
    - on divise par la fréquence principale -> indépendant de la taille
    """
    p = echantillonner(contour)
    module = np.abs(np.fft.fft(p[:, 0] + 1j * p[:, 1]))
    gardes = np.concatenate([module[1:N_FREQ + 1], module[-N_FREQ:][::-1]])   # +1..+10 puis -1..-10
    return gardes / max(module[1], module[-1])


def signature_radiale(masque, contour):
    """Histogramme des distances entre le centre de la forme et les points du contour."""
    m = cv2.moments(masque.astype(np.uint8), binaryImage=True)
    centre = np.array([m['m10'] / m['m00'], m['m01'] / m['m00']])
    r = np.linalg.norm(echantillonner(contour, N_POINTS_RADIAL) - centre, axis=1)
    histogramme = np.histogram(r / r.max(), bins=N_BINS_RADIAL, range=(0, 1))[0]
    return histogramme / N_POINTS_RADIAL


def zernike(masque, ordre=ORDRE_ZERNIKE):
    """Moments de Zernike : projection de la forme sur des polynômes orthogonaux du disque unité.

    Seul le module est gardé (invariant à la rotation et au miroir) ; la forme est centrée et
    ramenée au disque de rayon 1 (invariant à la position et à la taille).
    """
    y, x = np.nonzero(masque)
    x, y = x - x.mean(), y - y.mean()
    r = np.hypot(x, y)
    r, theta = r / r.max(), np.arctan2(y, x)
    moments = []
    for n in range(2, ordre + 1):
        for m in range(n % 2, n + 1, 2):                    # n - m doit être pair
            radial = sum((-1) ** s * factorial(n - s)
                         / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s))
                         * r ** (n - 2 * s) for s in range((n - m) // 2 + 1))
            moments.append((n + 1) / np.pi * abs((radial * np.exp(-1j * m * theta)).mean()))
    return np.array(moments)


def courbure(contour):
    """Histogramme des changements de direction le long du contour (parties droites, creux, pointes)."""
    p = ndi.gaussian_filter1d(echantillonner(contour, 256), 2, axis=0, mode='wrap')   # lissage anti-bruit
    pas = np.roll(p, -1, axis=0) - p
    direction = np.arctan2(pas[:, 1], pas[:, 0])
    virage = np.angle(np.exp(1j * (np.roll(direction, -1) - direction)))             # entre -pi et pi
    histogramme = np.histogram(np.clip(virage, -0.4, 0.4), bins=N_BINS_COURBURE, range=(-0.4, 0.4))[0]
    return histogramme / len(virage)


def descripteurs_forme(masque):
    """Les 6 descripteurs de forme d'un masque, rangés par nom (92 valeurs au total)."""
    contour = extraire_contour(masque)
    return {'geometrie': geometrie(masque, contour),
            'cordes': cordes(contour),
            'fourier': fourier(contour),
            'radial': signature_radiale(masque, contour),
            'zernike': zernike(masque),
            'courbure': courbure(contour)}


def verifier_invariances():
    """Compare chaque descripteur avant et après miroir, rotation de 90° et réduction de moitié."""
    masque = pretraiter(next(p for p in lister_images() if p.stem == 'camel-2'))
    reference = descripteurs_forme(masque)
    variantes = {'miroir': masque[:, ::-1], 'rotation 90°': np.rot90(masque), 'moitié': masque[::2, ::2]}
    print('\nÉcart relatif après transformation (0 % = descripteur parfaitement invariant) :')
    for nom, variante in variantes.items():
        d = descripteurs_forme(normaliser_taille(variante))
        ecarts = {k: np.linalg.norm(d[k] - v) / np.linalg.norm(v) for k, v in reference.items()}
        print(f'  {nom:13s}', ' | '.join(f'{k} {e:6.1%}' for k, e in ecarts.items()))


if __name__ == '__main__':
    images = lister_images()
    tous = [descripteurs_forme(pretraiter(p)) for p in images]
    vecteurs = np.array([np.concatenate(list(d.values())) for d in tous])
    assert np.isfinite(vecteurs).all(), 'valeur invalide dans un descripteur'
    print(f'{vecteurs.shape[0]} images, vecteur de forme de {vecteurs.shape[1]} valeurs')
    print('tailles :', {k: len(v) for k, v in tous[0].items()})

    print('\nMesures géométriques moyennes par classe :')
    print(f'{"classe":10s} circul. élong. solid. rectang. convex.')
    classes = np.array([classe_de(p) for p in images])
    geo = np.array([d['geometrie'] for d in tous])
    for c in dict.fromkeys(classes):
        print(f'{c:10s} ' + '   '.join(f'{v:.2f}' for v in geo[classes == c].mean(0)))
    verifier_invariances()
