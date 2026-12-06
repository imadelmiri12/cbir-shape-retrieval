"""Étape 5 : performances du système, chaque image de la base servant de requête.

Mesures (une image est « pertinente » si elle est de la même classe que la requête) :
- P@k        : part d'images pertinentes parmi les k premiers résultats ;
- mAP        : moyenne, sur les requêtes, de la précision calculée à chaque image pertinente trouvée ;
- bull's-eye : part de la classe retrouvée dans les 40 premiers (requête comprise), mesure usuelle sur MPEG-7.

Les classes d'une seule image (car) restent dans la base mais ne servent pas de requête.

Lancer :  python evaluation.py            (--afficher pour ouvrir la figure)
"""
import argparse
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pretraitement import DOSSIER_RESULTATS
from recherche import BLOCS, DISTANCES, charger_index, matrice_distances

VECTEURS = ('forme', 'squelette', 'concat')
DESCRIPTEURS = BLOCS['concat']
MESURES = ('P@5', 'P@10', 'P@19', 'mAP', "bull's-eye")
DISTANCE_REFERENCE = 'manhattan'   # la meilleure ; utilisée pour les tableaux détaillés


def evaluer(D, classes):
    """D : distances entre toutes les images de la base (ligne i = image i prise comme requête).

    Renvoie (indices des requêtes, tableau requêtes x mesures)."""
    requetes, lignes = [], []
    for i in range(len(classes)):
        if (classes == classes[i]).sum() < 2:               # aucune image à retrouver
            continue
        d = D[i].copy()
        d[i] = -np.inf                                      # la requête passe en tête, puis on l'écarte
        ordre = np.argsort(d, kind='stable')
        pertinent = classes[ordre] == classes[i]
        sans_requete = pertinent[1:]
        rangs = np.flatnonzero(sans_requete) + 1            # positions (à partir de 1) des bonnes images
        precision_moyenne = np.mean(np.arange(1, len(rangs) + 1) / rangs)
        lignes.append([sans_requete[:5].mean(), sans_requete[:10].mean(), sans_requete[:19].mean(),
                       precision_moyenne, pertinent[:40].sum() / pertinent.sum()])
        requetes.append(i)
    return np.array(requetes), np.array(lignes)


def figure(classes_triees, par_classe, global_, sortie):
    figure_, (a, b) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [1, 2.2]})
    couleurs = ('#2f6fd0', '#e8700d', '#22a049')
    barres = a.bar(VECTEURS, [100 * global_[v][3] for v in VECTEURS], color=couleurs)
    a.bar_label(barres, fmt='%.1f')
    a.set_title(f'mAP globale (%), distance {DISTANCE_REFERENCE}')
    a.set_ylim(0, 105)
    x = np.arange(len(classes_triees))
    for k, (v, c) in enumerate(zip(VECTEURS, couleurs)):
        b.bar(x + (k - 1) * 0.27, 100 * par_classe[v], 0.27, label=v, color=c)
    b.set_xticks(x, classes_triees)
    b.set_title('mAP par classe (%)')
    b.set_ylim(0, 115)
    b.legend(ncol=3, loc='upper center')
    figure_.tight_layout()
    figure_.savefig(sortie, dpi=130)


def main():
    analyse = argparse.ArgumentParser(description='Évaluation du système.')
    analyse.add_argument('--afficher', action='store_true', help='ouvre la figure')
    a = analyse.parse_args()

    noms, classes, base = charger_index()
    entete = f'{"":22s}' + ''.join(f'{m:>12s}' for m in MESURES)
    lignes_csv = [['vecteur', 'distance', *MESURES]]

    print(f'\n1) Comparaison des vecteurs et des distances\n{entete}')
    for vecteur in VECTEURS:
        for distance in DISTANCES:
            moyenne = evaluer(matrice_distances(base, base, vecteur, distance), classes)[1].mean(0)
            print(f'{vecteur:10s}{distance:12s}' + ''.join(f'{v:12.1%}' for v in moyenne))
            lignes_csv.append([vecteur, distance, *np.round(100 * moyenne, 2)])

    print(f'\n2) Chaque descripteur seul (distance {DISTANCE_REFERENCE})\n{entete}')
    for bloc in DESCRIPTEURS:
        moyenne = evaluer(matrice_distances(base, base, bloc, DISTANCE_REFERENCE), classes)[1].mean(0)
        famille = 'forme' if bloc in BLOCS['forme'] else 'squelette'
        print(f'{famille:10s}{bloc:12s}' + ''.join(f'{v:12.1%}' for v in moyenne))
        lignes_csv.append([bloc, DISTANCE_REFERENCE, *np.round(100 * moyenne, 2)])

    par_classe, global_ = {}, {}
    triees = [c for c in dict.fromkeys(classes) if (classes == c).sum() > 1]
    for vecteur in VECTEURS:
        requetes, valeurs = evaluer(matrice_distances(base, base, vecteur, DISTANCE_REFERENCE), classes)
        global_[vecteur] = valeurs.mean(0)
        par_classe[vecteur] = np.array([valeurs[classes[requetes] == c, 3].mean() for c in triees])

    print(f'\n3) mAP par classe (distance {DISTANCE_REFERENCE})')
    print(f'{"classe":12s}' + ''.join(f'{v:>12s}' for v in VECTEURS))
    for k, c in enumerate(triees):
        print(f'{c:12s}' + ''.join(f'{par_classe[v][k]:12.1%}' for v in VECTEURS))

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    with open(DOSSIER_RESULTATS / 'evaluation.csv', 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f, delimiter=';').writerows(lignes_csv)
    sortie = DOSSIER_RESULTATS / 'evaluation.png'
    figure(triees, par_classe, global_, sortie)
    print(f'\n{len(requetes)} requêtes évaluées.\ntableau : {DOSSIER_RESULTATS / "evaluation.csv"}\nfigure  : {sortie}')
    if a.afficher:
        Image.open(sortie).show()


if __name__ == '__main__':
    main()
