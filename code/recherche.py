"""Étape 4 : recherche des images les plus similaires à une image requête.

Exemples :
    python recherche.py camel-2
    python recherche.py bat-5 --vecteur squelette --k 15
    python recherche.py apple-3 --vecteur concat --distance manhattan --image
    python recherche.py "C:\\chemin\\vers\\une_image.png"
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist

from desc_forme import descripteurs_forme
from desc_squelette import descripteurs_squelette
from echelles import SUFFIXES, versions
from pretraitement import DOSSIER_RESULTATS, classe_de, lister_images, pretraiter

FICHIER_INDEX = DOSSIER_RESULTATS / 'index.npz'
FORME = ['geometrie', 'cordes', 'fourier', 'radial', 'zernike', 'courbure']
SQUELETTE = ['topologie', 'longueur', 'epaisseur', 'orientation', 'repartition']
BLOCS = {'forme': FORME, 'squelette': SQUELETTE, 'concat': FORME + SQUELETTE}
VUES = list(SUFFIXES.values())                         # '', '@8', '@12', '@16' : original puis versions lissées
COLONNES = [bloc + s for s in VUES for bloc in BLOCS['concat']]      # tout ce que contient l'index
DISTANCES = ('euclidienne', 'manhattan', 'cosinus')
METRIQUES = {'euclidienne': 'euclidean', 'manhattan': 'cityblock', 'cosinus': 'cosine'}


def decrire(source):
    """Descripteurs d'une image (chemin, ou masque déjà prétraité) aux 4 niveaux de détail.

    Clés : « geometrie » pour la forme originale, « geometrie@8 » pour la version à 8 fréquences, etc.
    """
    masque = pretraiter(source) if isinstance(source, (str, Path)) else source
    resultat = {}
    for niveau, m in versions(masque).items():
        for bloc, valeurs in {**descripteurs_forme(m), **descripteurs_squelette(m)}.items():
            resultat[bloc + SUFFIXES[niveau]] = valeurs
    return resultat


def construire_index():
    """Calcule les descripteurs de toute la base et les enregistre (à faire une seule fois)."""
    images = lister_images()
    print(f'Indexation de {len(images)} images (4 niveaux de détail chacune)...')
    tous = [decrire(p) for p in images]
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    np.savez(FICHIER_INDEX, noms=[p.stem for p in images], **{c: np.array([d[c] for d in tous]) for c in COLONNES})


def charger_index(recalculer=False):
    """Renvoie (noms, classes, colonnes) ; construit l'index s'il n'existe pas ou s'il est d'une ancienne version."""
    if recalculer or not FICHIER_INDEX.exists() or set(COLONNES) - set(np.load(FICHIER_INDEX).files):
        construire_index()
    donnees = np.load(FICHIER_INDEX)
    noms = [str(n) for n in donnees['noms']]
    return noms, np.array([classe_de(n) for n in noms]), {c: donnees[c] for c in COLONNES}


def normaliser(base, colonne, valeurs, reference=None):
    """z-score avec les statistiques de la base, puis poids 1/racine(n).

    Le z-score met toutes les valeurs à la même échelle ; le poids fait que chaque descripteur pèse
    autant, qu'il ait 5 ou 23 valeurs. `reference` : colonne dont on prend les statistiques.
    """
    ref = base[reference or colonne]
    moyenne, ecart = ref.mean(0), ref.std(0)
    ecart = np.where(ecart < 1e-8, 1.0, ecart)          # colonne constante : on ne divise pas par ~0
    return (np.atleast_2d(valeurs) - moyenne) / ecart / np.sqrt(ref.shape[1])


def distance_forme(base, requetes, blocs, distance):
    """Vecteur de forme. La requête est comparée à chaque version (originale et lissées) d'une image
    de la base, et l'on garde la plus proche : un dessin aux contours simples retrouve ainsi
    les formes détaillées de sa classe (les ailes dentelées de la base ressemblent à des ailes lisses)."""
    q = np.hstack([normaliser(base, b, requetes[b]) for b in blocs])
    vues = [np.hstack([normaliser(base, b, base[b + s], reference=b) for b in blocs]) for s in VUES]
    return np.min([cdist(q, v, METRIQUES[distance]) for v in vues], axis=0)


def distance_squelette(base, requetes, blocs, distance):
    """Vecteur du squelette : descripteurs du squelette aux 4 niveaux de détail mis bout à bout.
    Les squelettes des formes lissées n'ont pas les fausses branches dues aux petites irrégularités."""
    colonnes = [b + s for s in VUES for b in blocs]
    q = np.hstack([normaliser(base, c, requetes[c]) for c in colonnes])
    x = np.hstack([normaliser(base, c, base[c]) for c in colonnes])
    return cdist(q, x, METRIQUES[distance])


def matrice_distances(base, requetes, vecteur, distance):
    """Distances (requêtes x images de la base).

    vecteur : 'forme', 'squelette', 'concat', ou le nom d'un seul descripteur.
    requetes : descripteurs d'une requête (valeurs 1D) ou de plusieurs (lignes), par exemple `base` elle-même.
    """
    blocs = BLOCS.get(vecteur, [vecteur])
    forme = [b for b in blocs if b in FORME]
    squelette = [b for b in blocs if b in SQUELETTE]
    if not squelette:
        return distance_forme(base, requetes, forme, distance)
    if not forme:
        return distance_squelette(base, requetes, squelette, distance)
    # concaténation : chaque famille est divisée par sa distance moyenne dans la base, pour peser autant
    hors_diagonale = ~np.eye(len(base[FORME[0]]), dtype=bool)
    moyenne_forme = distance_forme(base, base, forme, distance)[hors_diagonale].mean()
    moyenne_squelette = distance_squelette(base, base, squelette, distance)[hors_diagonale].mean()
    return (distance_forme(base, requetes, forme, distance) / moyenne_forme
            + distance_squelette(base, requetes, squelette, distance) / moyenne_squelette)


def rechercher(requete, vecteur='concat', distance='manhattan', k=10, index=None):
    """requete = nom d'une image de la base (« camel-2 ») ou chemin d'une image.

    Renvoie [(nom, distance)] des k images les plus proches (la requête elle-même est exclue).
    """
    noms, _, base = index or charger_index()
    if requete in noms:
        brut = {c: base[c][noms.index(requete)] for c in base}
    elif Path(requete).is_file():
        brut = decrire(Path(requete))
    else:
        raise SystemExit(f'Image introuvable : {requete}. Exemple de nom : camel-2')
    d = matrice_distances(base, brut, vecteur, distance)[0]
    ordre = [i for i in np.argsort(d, kind='stable') if noms[i] != requete]
    return [(noms[i], float(d[i])) for i in ordre[:k]]


def classe_probable(voisins):
    """Vote des voisins [(classe, distance)] : chacun pèse 1/distance², les plus proches comptent davantage.

    Renvoie (classe gagnante, part du vote entre 0 et 1, nombre de voisins de cette classe).
    """
    votes = {}
    for classe, d in voisins:
        votes[classe] = votes.get(classe, 0) + 1 / (d ** 2 + 1e-9)
    gagnant = max(votes, key=votes.get)
    return gagnant, votes[gagnant] / sum(votes.values()), sum(c == gagnant for c, _ in voisins)


def planche_resultats(requete, resultats, sortie):
    """Image : la requête (cadre bleu) puis les résultats (vert = même classe, rouge = autre classe)."""
    chemins = {p.stem: p for p in lister_images()}
    chemin_requete = chemins.get(requete, Path(requete))
    elements = [(chemin_requete, 'REQUETE', (40, 90, 200))]
    for rang, (nom, d) in enumerate(resultats, 1):
        bon = classe_de(nom) == classe_de(chemin_requete)
        elements.append((chemins[nom], f'{rang}. {nom}  {d:.2f}', (40, 150, 60) if bon else (200, 50, 50)))
    case, colonnes = 150, 6
    lignes = (len(elements) + colonnes - 1) // colonnes
    toile = Image.new('RGB', (colonnes * case, lignes * (case + 16)), (255, 255, 255))
    dessin = ImageDraw.Draw(toile)
    for k, (chemin, texte, couleur) in enumerate(elements):
        x, y = (k % colonnes) * case, (k // colonnes) * (case + 16)
        dessin.rectangle([x + 1, y + 1, x + case - 2, y + case + 14], fill=couleur)
        vignette = Image.fromarray(pretraiter(chemin).astype(np.uint8) * 255).resize((case - 10, case - 10))
        toile.paste(vignette, (x + 5, y + 5))
        dessin.text((x + 6, y + case - 1), texte, fill=(255, 255, 255))
    toile.save(sortie)


def main():
    analyse = argparse.ArgumentParser(description='Recherche d\'images par la forme.')
    analyse.add_argument('requete', help='nom d\'une image de la base (camel-2) ou chemin d\'une image')
    analyse.add_argument('--vecteur', choices=list(BLOCS), default='concat', help='défaut : concat')
    analyse.add_argument('--distance', choices=DISTANCES, default='manhattan')
    analyse.add_argument('--k', type=int, default=10, help='nombre de résultats')
    analyse.add_argument('--image', action='store_true', help='affiche et enregistre une planche des résultats')
    analyse.add_argument('--recalculer', action='store_true', help='reconstruit l\'index')
    a = analyse.parse_args()

    index = charger_index(a.recalculer)
    resultats = rechercher(a.requete, a.vecteur, a.distance, a.k, index)
    classe = classe_de(a.requete)
    connue = a.requete in index[0] and (index[1] == classe).sum() > 1      # image de la base, classe connue
    print(f'\nRequête : {a.requete} | vecteur : {a.vecteur} | distance : {a.distance}\n')
    print(f'{"rang":>4}  {"image":14s} {"distance":>8}  {"même classe" if connue else "classe"}')
    for rang, (nom, d) in enumerate(resultats, 1):
        colonne = ('oui' if classe_de(nom) == classe else '-') if connue else classe_de(nom)
        print(f'{rang:4d}  {nom:14s} {d:8.3f}  {colonne}')
    if connue:
        bons = sum(classe_de(n) == classe for n, _ in resultats)
        print(f'\nPrécision@{len(resultats)} : {bons}/{len(resultats)} = {bons / len(resultats):.0%}')
    else:
        gagnant, part, nombre = classe_probable([(classe_de(n), d) for n, d in resultats])
        print(f'\nClasse la plus probable : {gagnant} ({nombre} voisins sur {len(resultats)}, {part:.0%} du vote)')
    if a.image:
        sortie = DOSSIER_RESULTATS / f'recherche_{Path(a.requete).stem}_{a.vecteur}.png'
        planche_resultats(a.requete, resultats, sortie)
        print('planche :', sortie)
        Image.open(sortie).show()          # ouvre la figure dans la visionneuse du système


if __name__ == '__main__':
    main()
