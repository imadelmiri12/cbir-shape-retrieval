"""Description multi-échelle : chaque forme est aussi décrite à des niveaux de détail plus grossiers.

Le contour est vu comme un signal complexe x + iy. En ne gardant que ses k premières fréquences
de Fourier, on efface les petits détails (dents, festons des ailes, doigts) et on garde l'allure générale.
Avec k = 8, 12 et 16, une forme est décrite à 4 niveaux : originale, puis de plus en plus simplifiée.

Intérêt : deux formes de la même classe dessinées avec plus ou moins de détails se ressemblent
davantage une fois simplifiées, et le squelette d'une forme lissée n'a plus de fausses branches.
"""
import cv2
import numpy as np

from desc_forme import echantillonner, extraire_contour
from pretraitement import pretraiter_tableau

NIVEAUX = (8, 12, 16)                                  # nombre de fréquences de Fourier gardées
SUFFIXES = {0: '', 8: '@8', 12: '@12', 16: '@16'}       # 0 = forme originale ; suffixe des colonnes de l'index
POINTS_CONTOUR = 512


def version_lissee(masque, k):
    """Forme dont le contour est reconstruit avec ses k premières fréquences de Fourier seulement."""
    p = echantillonner(extraire_contour(masque), POINTS_CONTOUR)
    spectre = np.fft.fft(p[:, 0] + 1j * p[:, 1])
    garde = np.zeros_like(spectre)
    garde[:k + 1], garde[-k:] = spectre[:k + 1], spectre[-k:]          # fréquences 0..k et -k..-1
    contour = np.fft.ifft(garde)
    image = np.zeros(masque.shape, np.uint8)
    cv2.fillPoly(image, [np.column_stack([contour.real, contour.imag]).round().astype(np.int32)], 255)
    return pretraiter_tableau(image)                    # même normalisation que toutes les autres formes


def versions(masque):
    """{niveau: masque} : la forme originale (niveau 0) puis ses versions lissées."""
    return {0: masque, **{k: version_lissee(masque, k) for k in NIVEAUX}}
