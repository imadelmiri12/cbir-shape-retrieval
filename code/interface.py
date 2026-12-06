"""Interface web (optionnelle) du système de recherche par la forme.

Lancer :  python interface.py        puis ouvrir http://127.0.0.1:5000

Elle réutilise exactement le code de recherche.py et evaluation.py : mêmes calculs qu'en ligne de commande.
"""
import base64
import io
import uuid
from collections import OrderedDict
from functools import lru_cache

import numpy as np
from flask import Flask, abort, render_template_string, request, send_file, url_for
from PIL import Image
from scipy import ndimage as ndi

from desc_squelette import points_remarquables, squelette_de
from echelles import SUFFIXES
from evaluation import MESURES, VECTEURS, evaluer
from pretraitement import SEUIL, classe_de, lister_images, pretraiter, pretraiter_tableau
from recherche import BLOCS, DISTANCES, charger_index, classe_probable, decrire, matrice_distances

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024          # 10 Mo par image envoyée

NOMS, CLASSES, BASE = charger_index()
CHEMINS = {p.stem: p for p in lister_images()}
LIBELLES = {'forme': 'Forme et contour', 'squelette': 'Squelette', 'concat': 'Forme + squelette'}
ENVOIS = OrderedDict()      # dernières images envoyées : on peut changer les réglages sans les renvoyer


# ------------------------------------------------------------------ images

@lru_cache(maxsize=None)
def masque_de(nom):
    return pretraiter(CHEMINS[nom])


def en_png(tableau):
    tampon = io.BytesIO()
    Image.fromarray(tableau).save(tampon, 'PNG')
    return tampon.getvalue()


def etapes(masque):
    """(image du masque, image du masque avec le squelette tracé en rouge, squelette)."""
    s = squelette_de(masque)
    rgb = colorer(masque)
    rgb[ndi.binary_dilation(s)] = TEINTE_SQUELETTE
    return en_png(colorer(masque)), en_png(rgb), s


FOND_IMAGE, TEINTE_FORME, TEINTE_SQUELETTE = (0, 0, 0), (255, 255, 255), (220, 30, 40)


def colorer(masque):
    """Forme blanche sur fond noir, comme les images de la base."""
    return np.where(masque[..., None], TEINTE_FORME, FOND_IMAGE).astype(np.uint8)


def en_uri(octets):
    return 'data:image/png;base64,' + base64.b64encode(octets).decode()


@app.route('/image/<nom>/<genre>')
def image(nom, genre):
    if nom not in CHEMINS or genre not in ('originale', 'masque', 'squelette'):
        abort(404)                                           # seules les images de la base sont servies
    if genre == 'originale':
        gris = np.asarray(Image.open(CHEMINS[nom]).convert('L'))
        return send_file(io.BytesIO(en_png(colorer(gris > SEUIL))), mimetype='image/png')
    masque_png, squelette_png, _ = etapes(masque_de(nom))
    return send_file(io.BytesIO(masque_png if genre == 'masque' else squelette_png), mimetype='image/png',
                     max_age=0)


# ------------------------------------------------------------------ recherche

def lire_envoi(fichier):
    """Image envoyée par l'utilisateur -> (masque prétraité, image d'origine en PNG).

    Même prétraitement que la base ; un dessin noir sur fond clair est inversé automatiquement.
    """
    image_envoyee = Image.open(fichier.stream)
    apercu = image_envoyee.convert('RGB')                   # affichée telle quelle, avec ses couleurs
    apercu.thumbnail((512, 512))
    return pretraiter_tableau(np.asarray(image_envoyee.convert('L'))), en_png(np.asarray(apercu))


def classer(brut, vecteur, distance, k, exclure=None):
    d = matrice_distances(BASE, brut, vecteur, distance)[0]
    ordre = [i for i in np.argsort(d, kind='stable') if NOMS[i] != exclure]
    return [(NOMS[i], str(CLASSES[i]), float(d[i])) for i in ordre[:k]]


@app.route('/', methods=['GET', 'POST'])
def accueil():
    valeurs = request.form if request.method == 'POST' else request.args
    vecteur = valeurs.get('vecteur') if valeurs.get('vecteur') in (*BLOCS, 'comparer') else 'concat'
    distance = valeurs.get('distance') if valeurs.get('distance') in DISTANCES else 'manhattan'
    k = min(max(valeurs.get('k', 12, type=int), 1), 40)
    nom = valeurs.get('q') if valeurs.get('q') in CHEMINS else None
    jeton = valeurs.get('jeton') if valeurs.get('jeton') in ENVOIS else None
    envoi = request.files.get('fichier')

    requete, brut, erreur, masque = None, None, None, None
    if envoi and envoi.filename:
        try:
            masque_envoye, originale = lire_envoi(envoi)
            jeton, nom = uuid.uuid4().hex, None
            ENVOIS[jeton] = (envoi.filename, masque_envoye, originale)
            while len(ENVOIS) > 20:
                ENVOIS.popitem(last=False)
        except (OSError, ValueError, Image.DecompressionBombError):
            jeton, nom = None, None
            erreur = 'Image illisible ou sans forme. Envoyez une forme nette, unie, sur un fond uni.'
    if nom:
        jeton, masque = None, masque_de(nom)
        brut = {b: BASE[b][NOMS.index(nom)] for b in BASE}
        requete = {'nom': nom, 'classe': classe_de(nom),
                   'originale': url_for('image', nom=nom, genre='originale')}
    elif jeton:
        fichier, masque, originale = ENVOIS[jeton]
        brut = decrire(masque)                              # 4 niveaux de détail, comme la base
        requete = {'nom': fichier, 'classe': None, 'originale': en_uri(originale)}

    groupes = []
    if requete:
        masque_png, squelette_png, s = etapes(masque)
        extremites, jonctions = points_remarquables(s)
        geo = brut['geometrie']
        requete.update(masque=en_uri(masque_png), squelette=en_uri(squelette_png),
                       jauges={'Circularité': float(geo[0]), 'Élongation': float(geo[1]), 'Solidité': float(geo[2])},
                       extremites=extremites, jonctions=jonctions)
        for v in (VECTEURS if vecteur == 'comparer' else (vecteur,)):
            resultats = classer(brut, v, distance, k, exclure=nom)
            groupe = {'vecteur': v, 'titre': LIBELLES[v], 'resultats': resultats}
            if requete['classe'] and (CLASSES == requete['classe']).sum() > 1:
                bons = sum(c == requete['classe'] for _, c, _ in resultats)
                groupe['pct'] = round(100 * bons / len(resultats))
                groupe['score'] = f'{bons} / {len(resultats)} de la même classe'
            else:
                # image inconnue : vote des voisins, chacun pesant 1/distance² (les plus proches comptent davantage)
                gagnant, part, nombre = classe_probable([(c, d) for _, c, d in resultats])
                groupe['pct'] = round(100 * part)
                groupe['score'] = (f'classe la plus probable : {gagnant} ({nombre} voisins sur {len(resultats)}). '
                                   'Le % est la part du vote (poids 1/distance²), pas une précision')
            groupes.append(groupe)

    galerie = {}
    for n in NOMS:
        galerie.setdefault(classe_de(n), []).append(n)
    return render_template_string(PAGE_ACCUEIL, galerie=galerie, requete=requete, groupes=groupes, erreur=erreur,
                                  vecteur=vecteur, distance=distance, k=k, nom=nom, jeton=jeton, libelles=LIBELLES,
                                  distances=DISTANCES, hasard=str(np.random.choice(NOMS)), total=len(NOMS),
                                  n_desc=len(BLOCS['concat']), n_niv=len(SUFFIXES))


# ------------------------------------------------------------------ évaluation

@lru_cache(maxsize=None)
def resultats_evaluation():
    tableau, par_classe = [], {}
    triees = [c for c in dict.fromkeys(CLASSES.tolist()) if (CLASSES == c).sum() > 1]
    for v in VECTEURS:
        for d in DISTANCES:
            requetes, valeurs = evaluer(matrice_distances(BASE, BASE, v, d), CLASSES)
            tableau.append((v, d, [float(x) for x in valeurs.mean(0)]))
            if d == 'manhattan':
                for c in triees:
                    par_classe.setdefault(c, {})[v] = float(valeurs[CLASSES[requetes] == c, 3].mean())
    return tableau, par_classe


@app.route('/evaluation')
def evaluation():
    tableau, par_classe = resultats_evaluation()
    meilleur = max(tableau, key=lambda ligne: ligne[2][3])
    par_vecteur = {v: max((l for l in tableau if l[0] == v), key=lambda l: l[2][3]) for v in VECTEURS}
    return render_template_string(PAGE_EVALUATION, tableau=tableau, par_classe=par_classe, mesures=MESURES,
                                  meilleur=meilleur, par_vecteur=par_vecteur, libelles=LIBELLES)


# ------------------------------------------------------------------ pages

STYLE = """
<style>
:root{--fond:#f7fbfd;--doux-fond:#eef7f6;--carte:#ffffff;--texte:#2d3a45;--doux:#74828f;--bord:#e0edf0;
  --principal:#12998f;--clair:#d8f3ef;--accent:#ff7f6e;--survol:#ffc857;--vert:#2fb574;--rouge:#f26d6d;
  --forme:#12998f;--squelette:#f4795f;--concat:#8e7cf0;color-scheme:light}
*{box-sizing:border-box}html{scroll-behavior:smooth}[hidden]{display:none!important}
body{margin:0;font-family:'Segoe UI',system-ui,sans-serif;background:var(--fond);color:var(--texte)}
header{position:relative;color:var(--texte);padding:22px 28px 54px;background:linear-gradient(120deg,#d9f5f0,#e8f1ff 55%,#ffeadf)}
.haut{position:relative;display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;max-width:1360px;margin:auto}
h1{margin:0;font-size:1.65rem}header p{margin:4px 0 0;opacity:.9}
nav a{color:var(--texte);text-decoration:none;padding:9px 20px;border-radius:30px;background:#ffffffb3;margin-left:6px;font-weight:600;transition:.2s}
nav a:hover{background:#fff}nav a.actif{background:var(--principal);color:#fff}
main{max-width:1360px;margin:-34px auto 40px;padding:0 20px;position:relative}
.carte{background:var(--carte);border:1px solid var(--bord);border-radius:20px;padding:18px;box-shadow:0 10px 30px #12998f14;
  animation:monte .45s ease both}
@keyframes monte{from{transform:translateY(16px);opacity:.2}}
h2{font-size:1.05rem;margin:0 0 12px}
.disposition{display:grid;grid-template-columns:320px minmax(0,1fr);gap:18px;align-items:start}
.colonne{display:flex;flex-direction:column;gap:18px;min-width:0}
@media (min-width:900px){.lateral{position:sticky;top:14px;max-height:calc(100vh - 28px);overflow-y:auto;border-radius:20px}}
@media (max-width:899px){.disposition{grid-template-columns:minmax(0,1fr)}}
.groupe{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--doux);margin:14px 0 6px;font-weight:700}
.choix{display:flex;flex-wrap:wrap;gap:6px}
.choix input{position:absolute;opacity:0;pointer-events:none}
.choix span{display:block;padding:7px 13px;border-radius:30px;border:2px solid var(--bord);cursor:pointer;font-size:.85rem;font-weight:600;transition:.18s}
.choix span:hover{border-color:var(--principal);transform:translateY(-2px)}
.choix input:checked+span{background:var(--principal);border-color:transparent;color:#fff}
.choix input:focus-visible+span{outline:3px solid var(--survol)}
input[type=range]{width:100%;accent-color:var(--accent)}
.depot{display:block;border:2px dashed var(--principal);border-radius:16px;padding:16px;text-align:center;cursor:pointer;font-size:.86rem;transition:.2s}
.depot:hover,.depot.survol{background:#12998f14;transform:scale(1.02)}
.depot input{position:absolute;opacity:0;width:1px;height:1px}
.bouton{display:block;text-align:center;font:inherit;font-weight:700;border:0;border-radius:30px;padding:11px;cursor:pointer;color:#fff;
  text-decoration:none;background:var(--accent);transition:.2s;margin-top:12px}
.bouton:hover{transform:translateY(-2px);box-shadow:0 8px 20px #ff7f6e55}
.base summary{cursor:pointer;font-weight:700;font-size:1.05rem;color:var(--principal)}
.base[open] summary{margin-bottom:12px}
.onglets{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.onglets button{font:inherit;font-size:.82rem;font-weight:600;border:0;border-radius:30px;padding:7px 14px;cursor:pointer;
  background:var(--doux-fond);color:var(--texte);transition:.18s}
.onglets button:hover{transform:translateY(-2px)}.onglets button.actif{background:var(--principal);color:#fff}
.vignettes{display:flex;gap:8px;overflow-x:auto;padding:6px 2px}
.vignettes a{flex:0 0 auto;border-radius:14px;border:3px solid transparent;overflow:hidden;line-height:0;transition:.2s}
.vignettes a:hover{transform:translateY(-4px) scale(1.06);border-color:var(--survol)}.vignettes a.choisi{border-color:var(--accent)}
.vignettes img{width:76px;height:76px;object-fit:contain;background:var(--doux-fond)}
.etapes{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}
figure{margin:0;text-align:center}figcaption{font-size:.76rem;color:var(--doux);margin-top:5px}
.etapes figure:first-child img{background:#fff;border:1px solid var(--bord)}
.etapes img{width:158px;height:158px;object-fit:contain;background:var(--doux-fond);border-radius:14px;transition:.25s}
.etapes img:hover{transform:scale(1.06)}
.mesures{flex:1;min-width:210px}
.jauge{font-size:.82rem;margin-bottom:9px}.jauge div{display:flex;justify-content:space-between}
.piste{height:9px;border-radius:9px;background:var(--doux-fond);overflow:hidden}
.piste i{display:block;height:100%;border-radius:9px;width:var(--w);background:var(--principal);animation:remplit 1s ease both}
@keyframes remplit{from{width:0}}
.pastilles{display:flex;gap:8px}.pastilles span{background:var(--doux-fond);border-radius:12px;padding:7px 12px;font-size:.78rem}
.pastilles b{display:block;font-size:1.25rem;color:var(--accent)}
.titre{display:flex;align-items:center;gap:14px;margin-bottom:14px}
.titre h2{margin:0;color:var(--c)}.titre small{color:var(--doux)}
.anneau{--p:0;width:64px;height:64px;border-radius:50%;flex:0 0 auto;display:grid;place-items:center;
  background:conic-gradient(var(--c) calc(var(--p)*1%),var(--doux-fond) 0);animation:tourne 1.1s ease both}
.anneau span{width:48px;height:48px;border-radius:50%;background:var(--carte);display:grid;place-items:center;font-weight:800;font-size:.86rem}
@property --p{syntax:'<number>';inherits:false;initial-value:0}
@keyframes tourne{from{--p:0}}
.forme{--c:var(--forme)}.squelette{--c:var(--squelette)}.concat{--c:var(--concat)}
.grille{display:grid;grid-template-columns:repeat(auto-fill,minmax(122px,1fr));gap:11px}
.resultat{position:relative;border-radius:15px;overflow:hidden;text-decoration:none;color:inherit;background:var(--doux-fond);
  border-bottom:5px solid var(--bord);animation:apparait .45s ease both;animation-delay:calc(var(--i)*45ms);transition:transform .2s,box-shadow .2s}
@keyframes apparait{from{opacity:0;transform:scale(.75)}}
.resultat:hover{transform:translateY(-6px);box-shadow:0 12px 24px #12998f26}
.resultat.bon{border-bottom-color:var(--vert)}.resultat.mauvais{border-bottom-color:var(--rouge)}
.resultat img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:var(--doux-fond)}
.resultat em{position:absolute;top:7px;left:7px;font-style:normal;font-weight:800;font-size:.75rem;border-radius:20px;padding:2px 9px;color:#fff;background:var(--principal)}
.resultat.bon em{background:var(--vert)}.resultat.mauvais em{background:var(--rouge)}
.resultat span{display:block;font-size:.74rem;padding:6px 8px}
.accueil{text-align:center;padding:46px 20px}.accueil strong{font-size:1.3rem}
.chiffres{display:flex;justify-content:center;gap:14px;flex-wrap:wrap;margin-top:22px}
.chiffres div{min-width:130px;border-radius:18px;padding:16px;color:#fff;animation:monte .6s ease both}
.chiffres b{display:block;font-size:2rem}.chiffres div:nth-child(1){background:var(--principal)}
.chiffres div:nth-child(2){background:var(--accent);animation-delay:.1s}.chiffres div:nth-child(3){background:var(--accent);animation-delay:.2s}
.chiffres div:nth-child(4){background:var(--concat);animation-delay:.3s}
.erreur{border-color:var(--rouge);color:var(--rouge);font-weight:600}
.trois{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:18px;margin-bottom:18px}
.score{display:flex;gap:14px;align-items:center}.score.top{border:3px solid var(--c)}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:10px;border-bottom:1px solid var(--bord);text-align:right}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}tr.top{background:#12a56a24;font-weight:700}
tbody tr{transition:.15s}tbody tr:hover{background:#12998f10}.defile{overflow-x:auto}
.classes{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}
.classes>div{background:var(--doux-fond);border-radius:14px;padding:12px}
.barre{display:grid;grid-template-columns:66px 1fr 46px;gap:8px;align-items:center;font-size:.76rem;margin-top:6px}
.barre .piste{background:var(--carte)}.barre .piste i{background:var(--c)}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.depot{display:flex;flex-direction:column;align-items:center;gap:6px;padding:44px 20px;border:2px dashed var(--principal);font-size:1rem}
.depot strong{font-size:1.2rem}.depot small{color:var(--doux)}.depot .icone{font-size:2.4rem;line-height:1;color:var(--principal)}
.depot.compact{flex-direction:row;justify-content:center;gap:12px;padding:12px;flex-wrap:wrap}
.depot.compact strong{font-size:.95rem}.depot.compact .icone{font-size:1.3rem}
.resultat img,.etapes img{background:#000}
.sources{display:flex;gap:8px;flex-wrap:wrap}
.sources button{font:inherit;font-weight:700;border:2px solid var(--principal);background:var(--carte);color:var(--principal);
  border-radius:30px;padding:9px 20px;cursor:pointer}
.sources button.actif{background:var(--principal);color:#fff}
.choisir{display:grid;grid-template-columns:repeat(auto-fill,minmax(84px,1fr));gap:8px}
.choisir a{display:block;text-align:center;font-size:.7rem;color:var(--doux);text-decoration:none;border:3px solid transparent;border-radius:12px;padding:2px;transition:.18s}
.choisir a:hover{border-color:var(--survol);transform:translateY(-3px)}.choisir a.choisi{border-color:var(--accent)}
.choisir img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#000;border-radius:8px}
</style>
"""

ENTETE = """<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Recherche par la forme</title>""" + STYLE + """
</head><body><header>
<div class="haut"><div><h1>Recherche d'images par la forme</h1><p>Forme, contour et squelette</p></div>
<nav><a href="/" class="{{ 'actif' if request.path == '/' }}">Recherche</a>
<a href="/evaluation" class="{{ 'actif' if request.path == '/evaluation' }}">Évaluation</a></nav></div></header><main>"""

PAGE_ACCUEIL = ENTETE + """
<div class="disposition">
<aside class="lateral">
  <form class="carte" id="formulaire" method="post" action="/#resultats" enctype="multipart/form-data">
    <h2>Réglages</h2>
    <div class="groupe">Vecteur</div>
    <div class="choix">
      {% for v, t in libelles.items() %}<label><input type="radio" name="vecteur" value="{{ v }}" {{ 'checked' if v == vecteur }}><span>{{ t }}</span></label>{% endfor %}
      <label><input type="radio" name="vecteur" value="comparer" {{ 'checked' if vecteur == 'comparer' }}><span>Comparer les trois</span></label>
    </div>
    <div class="groupe">Distance</div>
    <div class="choix">
      {% for d in distances %}<label><input type="radio" name="distance" value="{{ d }}" {{ 'checked' if d == distance }}><span>{{ d }}</span></label>{% endfor %}
    </div>
    <div class="groupe">Nombre de résultats : <output id="kv">{{ k }}</output></div>
    <input type="range" name="k" id="k" min="4" max="40" value="{{ k }}" aria-label="Nombre de résultats">
    <input type="hidden" name="q" value="{{ nom or '' }}">
    <input type="hidden" name="jeton" value="{{ jeton or '' }}">
    <noscript><button class="bouton">Rechercher</button></noscript>
  </form>
</aside>

<div class="colonne">
  <div class="sources" role="tablist">
    <button type="button" class="actif" data-panneau="depot">Envoyer une image</button>
    <button type="button" data-panneau="base">Choisir dans la base ({{ total }})</button>
  </div>
  <label class="carte depot {{ 'compact' if requete }}" id="depot">
    <span class="icone" aria-hidden="true">&#8679;</span>
    <strong>{{ 'Envoyer une autre image' if requete else 'Envoyez une image pour trouver les formes similaires' }}</strong>
    <small>glissez-la ici ou cliquez pour la choisir</small>
    <input type="file" name="fichier" id="fichier" accept="image/*" form="formulaire">
  </label>
  <section class="carte" id="base" hidden>
    {% set ouverte = requete.classe if requete and requete.classe else (galerie.keys() | list | first) %}
    <div class="onglets">
      {% for c, liste in galerie.items() %}<button type="button" data-classe="{{ c }}" class="{{ 'actif' if c == ouverte }}">{{ c }} · {{ liste | length }}</button>{% endfor %}
    </div>
    {% for c, liste in galerie.items() %}
    <div class="choisir" data-liste="{{ c }}" {{ 'hidden' if c != ouverte }}>
      {% for n in liste %}<a href="{{ url_for('accueil', q=n, vecteur=vecteur, distance=distance, k=k) }}#resultats" data-nom="{{ n }}"
        class="{{ 'choisi' if n == nom }}"><img src="{{ url_for('image', nom=n, genre='masque', v=4) }}" alt="{{ n }}" loading="lazy"><span>{{ n }}</span></a>{% endfor %}
    </div>
    {% endfor %}
  </section>

  {% if erreur %}<div class="carte erreur" id="resultats">{{ erreur }}</div>{% endif %}

  {% if requete %}
  <section class="carte" id="resultats">
    <h2>Requête : {{ requete.nom }}{% if requete.classe %} (classe {{ requete.classe }}){% endif %}</h2>
    <div class="etapes">
      <figure><img src="{{ requete.originale }}" alt="originale"><figcaption>1. Image d'origine</figcaption></figure>
      <figure><img src="{{ requete.masque }}" alt="prétraitée"><figcaption>2. Prétraitement</figcaption></figure>
      <figure><img src="{{ requete.squelette }}" alt="squelette"><figcaption>3. Squelette</figcaption></figure>
      <div class="mesures">
        {% for t, v in requete.jauges.items() %}
        <div class="jauge"><div><span>{{ t }}</span><b>{{ '%.2f' % v }}</b></div><div class="piste"><i style="--w:{{ [100 * v, 100] | min | round }}%"></i></div></div>
        {% endfor %}
        <div class="pastilles"><span><b>{{ requete.extremites }}</b>extrémités</span><span><b>{{ requete.jonctions }}</b>jonctions</span></div>
      </div>
    </div>
  </section>

  {% for g in groupes %}
  <section class="carte {{ g.vecteur }}">
    <div class="titre">
      <div class="anneau" style="--p:{{ g.pct }}"><span>{{ g.pct }}%</span></div>
      <div><h2>{{ g.titre }}</h2><small>{{ g.score }} · distance {{ distance }}</small></div>
    </div>
    <div class="grille">
      {% for n, c, d in g.resultats %}
      <a class="resultat {% if requete.classe %}{{ 'bon' if c == requete.classe else 'mauvais' }}{% endif %}" style="--i:{{ loop.index0 }}"
         href="{{ url_for('accueil', q=n, vecteur=vecteur, distance=distance, k=k) }}#resultats" title="Chercher avec cette image">
        <em>{{ loop.index }}</em>
        <img src="{{ url_for('image', nom=n, genre='masque', v=4) }}" alt="{{ n }}">
        <span><b>{{ n }}</b><br>distance {{ '%.2f' % d }}</span>
      </a>
      {% endfor %}
    </div>
  </section>
  {% endfor %}
  {% elif not erreur %}
  <section class="carte accueil">
    <strong>La recherche se fait parmi les images de la base</strong>
    <div class="chiffres">
      <div><b data-compte="{{ total }}">{{ total }}</b>images</div>
      <div><b data-compte="{{ n_desc }}">{{ n_desc }}</b>descripteurs</div>
      <div><b data-compte="{{ n_niv }}">{{ n_niv }}</b>niveaux de détail</div>
      <div><b data-compte="3">3</b>distances</div>
    </div>
  </section>
  {% endif %}
</div>
</div>
</main>
<script>
const formulaire = document.getElementById('formulaire'), fichier = document.getElementById('fichier'),
      depot = document.getElementById('depot');
const aUneRequete = () => formulaire.q.value || formulaire.jeton.value;
formulaire.querySelectorAll('input[type=radio], #k').forEach(e => e.addEventListener('change', () => {
  if (aUneRequete()) formulaire.submit();
}));
const montrer = id => {
  document.querySelectorAll('[data-panneau]').forEach(b => b.classList.toggle('actif', b.dataset.panneau === id));
  depot.hidden = id !== 'depot';
  document.getElementById('base').hidden = id !== 'base';
};
document.querySelectorAll('[data-panneau]').forEach(b => b.addEventListener('click', () => montrer(b.dataset.panneau)));
document.querySelectorAll('[data-classe]').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('[data-classe]').forEach(x => x.classList.toggle('actif', x === b));
  document.querySelectorAll('[data-liste]').forEach(l => l.hidden = l.dataset.liste !== b.dataset.classe);
}));
document.querySelectorAll('[data-nom]').forEach(a => a.addEventListener('click', () => {
  a.href = '/?' + new URLSearchParams({q: a.dataset.nom, vecteur: formulaire.vecteur.value,
    distance: formulaire.distance.value, k: formulaire.k.value}) + '#resultats';
}));
document.getElementById('k').addEventListener('input', e => document.getElementById('kv').textContent = e.target.value);
fichier.addEventListener('change', () => { if (fichier.files.length) formulaire.submit(); });
['dragenter', 'dragover'].forEach(n => depot.addEventListener(n, e => { e.preventDefault(); depot.classList.add('survol'); }));
['dragleave', 'drop'].forEach(n => depot.addEventListener(n, e => { e.preventDefault(); depot.classList.remove('survol'); }));
depot.addEventListener('drop', e => { fichier.files = e.dataTransfer.files; formulaire.submit(); });
if (!matchMedia('(prefers-reduced-motion: reduce)').matches)
  document.querySelectorAll('[data-compte]').forEach(e => {
    const fin = +e.dataset.compte, debut = performance.now();
    const pas = t => { const p = Math.min((t - debut) / 900, 1); e.textContent = Math.round(fin * p); if (p < 1) requestAnimationFrame(pas); };
    requestAnimationFrame(pas);
  });
</script></body></html>"""

PAGE_EVALUATION = ENTETE + """
<div class="trois">
  {% for v, ligne in par_vecteur.items() %}
  <section class="carte score {{ v }} {{ 'top' if v == meilleur[0] }}">
    <div class="anneau" style="--p:{{ (100 * ligne[2][3]) | round }}"><span>{{ '%.1f' % (100 * ligne[2][3]) }}</span></div>
    <div><h2 style="color:var(--c);margin:0">{{ libelles[v] }}</h2>
      <small>meilleure mAP (%), distance {{ ligne[1] }}{% if v == meilleur[0] %}<br><b>meilleure configuration</b>{% endif %}</small></div>
  </section>
  {% endfor %}
</div>
<section class="carte" style="margin-bottom:18px">
  <h2>Toutes les configurations</h2>
  <div class="defile"><table>
    <thead><tr><th>Vecteur</th><th>Distance</th>{% for m in mesures %}<th>{{ m }}</th>{% endfor %}</tr></thead>
    <tbody>{% for v, d, valeurs in tableau %}
    <tr class="{{ 'top' if v == meilleur[0] and d == meilleur[1] }}"><td>{{ libelles[v] }}</td><td>{{ d }}</td>
      {% for x in valeurs %}<td>{{ '%.1f' % (100 * x) }} %</td>{% endfor %}</tr>
    {% endfor %}</tbody>
  </table></div>
</section>
<section class="carte">
  <h2>mAP par classe (distance de Manhattan)</h2>
  <div class="classes">
    {% for c, valeurs in par_classe.items() %}
    <div><b>{{ c }}</b>
      {% for v, x in valeurs.items() %}
      <div class="barre {{ v }}"><span>{{ v }}</span><span class="piste"><i style="--w:{{ (100 * x) | round(1) }}%;display:block"></i></span><span>{{ '%.1f' % (100 * x) }}</span></div>
      {% endfor %}
    </div>
    {% endfor %}
  </div>
</section>
</main></body></html>"""


if __name__ == '__main__':
    print('Interface : http://127.0.0.1:5000   (Ctrl+C pour arrêter)')
    app.run(port=5000)
