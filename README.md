# CBIR par la forme

Système d'**indexation et de recherche d'images par le contenu** (*Content-Based Image Retrieval*) fondé **uniquement sur la forme**. À partir d'une image requête, il retrouve les images les plus similaires d'une base de 180 silhouettes, en comparant des descripteurs de **forme/contour** et de **squelette**.

> Mini-projet individuel — Master IASD (Intelligence Artificielle et Systèmes Décisionnels), FST Tanger, module *Multimedia Mining and Indexing*, 2025–2026.

## Résultats

Évaluation sur **179 requêtes** (chaque image de la base sert de requête ; `car-01`, seule de sa classe, est exclue).

| Vecteur | Distance | P@10 | mAP | Bull's-eye |
|---|---|---|---|---|
| Forme | Manhattan | 96,9 % | 93,9 % | 97,7 % |
| Squelette | Manhattan | 95,4 % | 92,0 % | 95,7 % |
| **Forme + squelette** | **Manhattan** | **98,4 %** | **96,2 %** | **98,7 %** |

La combinaison forme + squelette est la meilleure pour les trois distances testées (euclidienne, Manhattan, cosinus).

> Les descripteurs et la distance ont été choisis en évaluant sur la même base de 180 images : les scores sur de nouvelles images seraient plus faibles.

## Architecture

```mermaid
flowchart TD
    BASE["<b>Formes/Formes/</b><br/>180 images binaires"]:::data
    REQ["<b>Image requête</b><br/>base ou fichier externe"]:::data
    PRE["<b>pretraitement.py</b><br/>masque binaire 256×256, centré, même échelle"]:::code
    ECH["<b>echelles.py</b><br/>4 niveaux de détail (lissage du contour par Fourier)"]:::code
    DF["<b>desc_forme.py</b><br/>6 descripteurs, 92 valeurs"]:::code
    DS["<b>desc_squelette.py</b><br/>5 descripteurs, 30 valeurs par niveau"]:::code
    REC["<b>recherche.py</b><br/>index, 3 vecteurs, 3 distances, tri des résultats"]:::code
    IDX[("index.npz<br/>cache")]:::data
    EVA["<b>evaluation.py</b><br/>P@k, mAP, bull's-eye"]:::use
    WEB["<b>interface.py</b><br/>interface web Flask"]:::use
    CLI["<b>Terminal</b><br/>python recherche.py"]:::use

    BASE --> PRE
    REQ --> PRE
    PRE --> ECH
    ECH --> DF
    ECH --> DS
    DF --> REC
    DS --> REC
    REC <--> IDX
    REC --> EVA
    REC --> WEB
    REC --> CLI

    classDef code fill:#E8F0FB,stroke:#003366,color:#003366;
    classDef data fill:#F1F1F1,stroke:#888888,color:#333333;
    classDef use fill:#E3F4EC,stroke:#228B5E,color:#145A3C;
```

Bleu : modules de code. Gris : données. Vert : modes d'utilisation.

## Principe

1. **Prétraitement** : inversion si le fond est clair, binarisation, plus grande composante connexe, bouchage des trous, recadrage à 256×256 sans déformation, filtre médian.
2. **Multi-échelle** : chaque forme est décrite à 4 niveaux de détail, l'originale puis son contour lissé par Fourier (K = 16, 12, 8).
3. **Descripteurs** : 6 descripteurs de forme et de contour, 5 descripteurs du squelette.
4. **Vecteurs** : forme, squelette ou concaténation des deux, normalisés (centrage-réduction, poids 1/√n par descripteur).
5. **Distances** : euclidienne, Manhattan ou cosinus ; les résultats sont triés par distance croissante.
6. **Classe probable** : pour une image externe, vote des k voisins pondéré par 1/d².

### Descripteurs

| Famille | Descripteur | Valeurs |
|---|---|---|
| Forme | Géométrie (circularité, élongation, solidité, rectangularité, convexité) | 5 |
| Forme | Distribution des cordes | 16 |
| Forme | Descripteurs de Fourier | 20 |
| Forme | Signature radiale | 16 |
| Forme | Moments de Zernike | 23 |
| Forme | Courbure | 12 |
| Squelette | Topologie (extrémités, jonctions) | 3 |
| Squelette | Longueur | 2 |
| Squelette | Épaisseur (transformée de distance) | 11 |
| Squelette | Orientation | 6 |
| Squelette | Répartition autour du centre | 8 |

Les descripteurs de forme sont invariants à la translation, à l'échelle, à la rotation et au miroir (la courbure l'est moins).

## Organisation du dépôt

```text
.
├── code/
│   ├── pretraitement.py     Prétraitement des images
│   ├── desc_forme.py        6 descripteurs de forme et de contour, vérification des invariances
│   ├── desc_squelette.py    Squelette, élagage et 5 descripteurs du squelette
│   ├── echelles.py          Lissage du contour par Fourier (4 niveaux de détail)
│   ├── recherche.py         Index, vecteurs, distances et recherche en ligne de commande
│   ├── evaluation.py        P@k, mAP, bull's-eye, tableaux et figure
│   └── interface.py         Interface web optionnelle (Flask)
├── Formes/Formes/           Base d'images (à ajouter, voir ci-dessous)
└── resultats/               Créé automatiquement (index, figures, évaluation)
```

## Installation

Python 3.10 ou plus récent.

```bash
pip install numpy scipy opencv-python scikit-image matplotlib pillow flask
```

Versions utilisées : NumPy 2.2, SciPy 1.15, OpenCV 5.0, scikit-image 0.25, Matplotlib 3.10, Pillow 11.1, Flask 3.1.

### La base d'images

La base (180 images binaires JPEG, formes blanches sur fond noir) n'est pas incluse dans ce dépôt : elle est fournie dans le cadre du cours. Placez-la ainsi :

```text
Formes/Formes/apple-1.jpg
Formes/Formes/apple-2.jpg
...
```

La classe d'une image est donnée par son nom de fichier (`apple-12.jpg` → `apple`). Classes : apple, bat, bell, bird, camel, car, carriage, children, chopper, classic.

## Utilisation

Depuis le dossier `code` :

```bash
cd code
```

**Rechercher les images proches d'une image de la base**

```bash
python recherche.py bat-5 --vecteur concat --distance manhattan --k 10
```

```text
Requête : bat-5 | vecteur : concat | distance : manhattan
rang  image    distance  même classe
   1  bat-4       0.315  oui
   2  bat-19      0.686  oui
 ...
Précision@10 : 10/10 = 100%
```

**Rechercher à partir d'une image quelconque** (le système annonce la classe la plus probable)

```bash
python recherche.py "C:\chemin\vers\image.png" --vecteur concat
```

Options de `recherche.py` : `--vecteur {forme,squelette,concat}` (défaut `concat`), `--distance {euclidienne,manhattan,cosinus}` (défaut `manhattan`), `--k N`, `--image` (planche des résultats), `--recalculer` (reconstruit l'index).

L'index est construit automatiquement au premier lancement (quelques instants).

**Évaluer le système**

```bash
python evaluation.py
```

Affiche les tableaux (vecteurs × distances, chaque descripteur seul, mAP par classe) et écrit `resultats/evaluation.csv` et `resultats/evaluation.png`.

**Interface web (optionnelle)**

```bash
python interface.py
```

Ouvrir ensuite <http://127.0.0.1:5000> : envoi d'une image ou choix dans la base, choix du vecteur (ou comparaison des trois), de la distance et du nombre de résultats, page d'évaluation.

## Limites

- Une pose absente de la base (par exemple une chauve-souris vue de face, ailes levées) n'est pas reconnue.
- Seule la silhouette est utilisée : les détails intérieurs sont ignorés.
- Évaluation optimiste : choix faits sur la base de test.

## Auteur

ELMIRI Imad 
