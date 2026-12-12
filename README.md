# Conseiller de destinations — Clustering × Tool use

Projet du module *Introduction à l'apprentissage automatique* (BUT 3 informatique), **sujet 4**.

> Des villes sont regroupées selon leur climat sur plusieurs années. Un agent recommande une destination en appelant
> des outils : recherche dans les groupes, météo prévue via une API.

L'utilisateur pose une question en langage naturel (« Je veux du soleil en avril sans avoir trop chaud, où aller ? »).
Un LLM choisit et appelle nos outils : les groupes de climat issus d'un **K-Means**, le climat moyen d'une ville et
les prévisions **Open-Meteo**. Il rédige ensuite une recommandation fondée uniquement sur ces résultats.

La démarche détaillée, étape par étape, est dans [docs/feuille_de_route.md](docs/feuille_de_route.md).

---

## Installation et lancement

Python 3.10 ou plus récent. Depuis la racine du dépôt :

```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows : .venv\Scripts\activate
uv pip install -r requirements.txt
cp .env.example .env               # puis mettre sa clé d'API dans .env
streamlit run app.py
```

**La clé d'API** n'est ni dans le code ni dans le dépôt : elle est lue dans le fichier `.env`, exclu par le `.gitignore`.
Nous utilisons **Google Gemini** (`gemini-3.5-flash-lite`) avec une clé gratuite créée sur
[aistudio.google.com](https://aistudio.google.com) (voir `.env.example`). On peut aussi utiliser un autre
fournisseur compatible OpenAI, ou Ollama en local, en changeant les trois lignes du `.env` (voir `Fournisseurs_LLM.md`
et `Installer_Ollama.md` dans le dépôt du cours). Le modèle doit savoir appeler des outils.

Les données et le modèle sont fournis dans le dépôt. Pour tout **régénérer** :

```bash
python src/recuperer_meteo.py      # télécharge l'historique (long : quota de l'API gratuite)
python src/preparer_donnees.py     # construit les tableaux mensuel et clustering
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_clustering.ipynb   # entraîne et sauvegarde le K-Means
jupyter nbconvert --to notebook --execute --inplace 02_eval_agent.ipynb   # évalue l'agent (clé d'API nécessaire)
```

Test de l'agent en ligne de commande : `python -m src.agent`.

## Organisation du dépôt

| Fichier | Rôle |
|---|---|
| `data/villes.csv` | 🛠️ les 50 villes et leurs coordonnées (rédigé par nous) |
| `src/recuperer_meteo.py` | téléchargement de l'historique Open-Meteo 2015-2024 |
| `src/preparer_donnees.py` | agrégation : `climat_mensuel.csv` (outils) et `variables_clustering.csv` (K-Means) |
| `notebooks/01_clustering.ipynb` | standardisation, choix de `k`, K-Means, ACP, personas, **expérience 1**, sauvegarde `joblib` |
| `src/outils.py` | les 6 outils : fonctions Python + descriptions JSON Schema |
| `src/agent.py` | la boucle de l'agent (`appeler`, `executer`, `discuter`), reprise du TP7 |
| `notebooks/02_eval_agent.ipynb` | **expérience 2** : 30 questions annotées, comparaison de descriptions d'outils |
| `app.py` | l'application Streamlit |
| `modeles/` | le K-Means sauvegardé et les résultats des expériences |

## Données, source et licence

| Donnée | Source | Licence |
|---|---|---|
| Historique journalier 2015-2024 : températures moyenne, min. et max., pluie, durée d'ensoleillement | [Open-Meteo](https://open-meteo.com/), API historique (réanalyse ERA5 de Copernicus) | CC BY 4.0, *Weather data by Open-Meteo.com* |
| Prévisions météo (7 jours) | [Open-Meteo](https://open-meteo.com/), API de prévision, interrogée en direct | CC BY 4.0, gratuit pour un usage non commercial |
| Liste des 50 villes et coordonnées | rédigée par nous : préfectures et grandes villes de France métropolitaine réparties sur tout le territoire | — |

Volume : 50 villes × 3 653 jours = 182 650 lignes. Les DOM sont exclus : leur climat tropical formerait un groupe à lui seul.

## Rôle de chaque notion

Notre sujet suit le schéma « **le modèle devient un outil du LLM** ».

```
 question en           ┌──────────────┐  decrire_groupes(mois=4)     ┌─────────────────────────┐
 langage naturel  ───▶ │     LLM      │ ───────────────────────────▶ │ K-Means (chargé, joblib)│
                       │   (agent)    │  villes_du_groupe(1, 4)      │ + climat mensuel        │
 recommandation   ◀─── │              │ ───────────────────────────▶ ├─────────────────────────┤
 justifiée             └──────────────┘  meteo_prevue("Nice", 3)     │ API Open-Meteo          │
                                       ───────────────────────────▶  └─────────────────────────┘
```

| | Clustering (IA prédictive, non supervisée — TP1) | Tool use (IA générative — TP7) |
|---|---|---|
| Ce qu'il fait | regroupe les villes au **climat semblable**, sans étiquette | comprend la demande, **choisit** l'outil, **extrait** les arguments (mois, ville), **rédige** la réponse |
| Sans lui | l'agent n'a plus de familles de climat à proposer : il ne peut que lire des chiffres ville par ville | plus de conseiller : il faut lire soi-même les centroïdes et les tableaux |

**Climat ≠ météo.** Le *climat*, c'est la moyenne sur 10 ans : c'est ce qu'utilise le clustering, pour « où partir en
août ? ». La *météo*, ce sont les prévisions des 7 prochains jours (Open-Meteo), pour « et ce week-end ? ». Le prompt
système demande à l'agent de les distinguer.

**Les outils** (tous en lecture seule, selon le principe du moindre privilège) :

| Outil | Ce qu'il renvoie |
|---|---|
| `decrire_groupes(mois)` | chaque groupe : nom, nombre de villes, exemples, climat moyen du mois |
| `villes_du_groupe(groupe, mois)` | les villes d'un groupe avec leur climat du mois, triées par température |
| `climat_ville(ville, mois)` | le climat moyen d'une ville pour un mois, et son groupe |
| `villes_similaires(ville, n)` | les `n` villes les plus proches dans l'espace standardisé du K-Means (distance euclidienne) |
| `meteo_prevue(ville, jours)` | les prévisions Open-Meteo, de 1 à 7 jours |
| `date_du_jour()` | la date, pour interpréter « demain », « ce week-end » |

**Les garde-fous** du TP7 :
- les arguments sont vérifiés dans le code (mois entre 1 et 12, groupe existant, ville de notre liste, accents tolérés) ;
- une erreur est renvoyée au modèle sous forme de texte, sans faire planter l'application ;
- la boucle est limitée à `max_etapes = 6` ;
- la température demandée est 0, mais d'après la documentation de Google, notre modèle Gemini **ignore** ce réglage ;
- chaque appel d'outil est journalisé et affiché dans l'application, sous chaque réponse.

## Expérience 1 — le clustering

Détail et graphiques : [notebooks/01_clustering.ipynb](notebooks/01_clustering.ipynb).

**Les variables.** Une ligne par ville : t_max, t_min, heures de soleil par jour et part de jours de pluie, **pour
chacune des 4 saisons**, soit 16 variables, toutes **standardisées**. Sans standardisation, les températures portent
91 % de la variance totale et la pluie 0,1 % : le K-Means ignorerait la pluie (piège des échelles, TP1 §2.2). La
latitude et la longitude ne sont **pas** utilisées : on veut des groupes de climat, pas de géographie.

**A. Choix de `k`** (K-Means, `n_init=10`, `random_state=42`) :

| k | 2 | 3 | **4** | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| inertie | 369 | 269 | **226** | 193 | 170 | 142 | 122 | 103 | 93 |
| silhouette | 0,540 | 0,337 | **0,365** | 0,320 | 0,288 | 0,298 | 0,344 | 0,333 | 0,319 |

- Le coude n'est pas marqué.
- `k = 2` a la meilleure silhouette, mais il sépare seulement la Méditerranée du reste : inutile pour conseiller.
- On retient **`k = 4`**, le pic suivant, qui donne quatre groupes interprétables.
- Une silhouette de 0,37 reste moyenne : les climats français forment un continuum.

**B. Variables saisonnières (16) contre moyennes annuelles (4)** :

| | silhouette à k = 4 |
|---|---|
| saisons | 0,365 |
| annuel | 0,408 |

La version annuelle a une meilleure silhouette, mais elle met **Brest avec Strasbourg et Lille**. Sur l'année, Brest
et Strasbourg n'ont que 1,3 °C (t_max) et 2,4 °C (t_min) d'écart, mais 5,8 °C pour les minimales d'hiver et 6,1 °C pour
les maximales d'été. On garde donc les saisons. Des silhouettes
calculées dans des espaces de dimensions différentes ne se comparent pas directement : c'est l'interprétation qui tranche.

**C. K-Means contre CAH (ward)** : 45 villes sur 50 sont classées pareil (en associant au mieux les groupes), et les
silhouettes valent 0,365 contre 0,374. Le groupe océanique est le plus fragile : la CAH n'y garde que Brest et Le Havre.

**Les 4 groupes (personas)** :

| Groupe | Villes | Profil (par rapport à la moyenne) |
|---|---|---|
| tempéré du Nord et de l'Est, hivers frais | 26 (Paris, Lille, Strasbourg, Dijon, Clermont-Ferrand…) | hivers les plus froids (t_min 1,9 °C), peu de soleil l'hiver |
| méditerranéen chaud et sec | 7 (Nice, Marseille, Perpignan, Ajaccio…) | le plus chaud et le plus ensoleillé, 13 % de jours de pluie l'été |
| océanique doux et humide | 7 (Brest, Nantes, La Rochelle, Bayonne, Pau…) | hivers doux (t_min 4,7 °C), étés frais (23 °C), le plus pluvieux |
| Sud intérieur, étés chauds | 10 (Bordeaux, Toulouse, Lyon, Grenoble, Albi…) | étés chauds (27,6 °C), hivers frais |

Sur la carte, les groupes sont **géographiquement cohérents**, alors que le K-Means n'a jamais vu les coordonnées.

Les cas limites :
- **Nantes** a une silhouette négative : elle est en moyenne plus proche du groupe Nord-Est que du sien ;
- **Gap** et **Chambéry**, villes de montagne, sont rangées dans « Sud intérieur ».

L'ACP sur 2 axes conserve 83 % de la variance. Elle ne sert qu'à visualiser.

## Expérience 2 — l'agent

Le notebook `02_eval_agent.ipynb` mesure trois choses, comme dans le TP7 (section 7) :

1. le **taux de bon premier outil**, sur **30 questions annotées**, dont 5 où il ne faut appeler aucun outil
   (dont une question hors zone, New York) et un mois implicite (« Noël » → 12) ;
2. les **arguments corrects** (bon mois, bonne ville), sur les questions où on les a annotés ;
3. les **recommandations conformes** : sur 8 demandes de séjour, toutes les villes citées appartiennent-elles au groupe
   de la ville de référence annotée ?

**La comparaison** porte sur les mêmes outils avec des descriptions **précises** (unités, quand les utiliser,
exemples) ou **vagues** (« Climat d'une ville. »), comme `estimer_valeur` contre `estimer_valeur_brut` au TP7.

| Mesure | Descriptions précises | Descriptions vagues |
|---|---|---|
| Bon premier outil (30 questions) | **100 %** (30/30) | 77 % (23/30) |
| Arguments corrects (20 questions annotées) | **100 %** (20/20) | 65 % (13/20) |
| Tokens d'entrée par appel | 1 010 | 466 |
| Recommandations conformes (8 demandes) | **8/8** | — |

*Modèle : `gemini-3.5-flash-lite`, exécution du 12 décembre 2026.* Avec 30 questions, une erreur
vaut environ 3 points : un écart de quelques points ne serait pas significatif, mais ici l'écart est de 23 points.

**Ce que montrent les erreurs.** Avec les descriptions vagues, les 7 erreurs sont toutes du même type : le modèle
appelle d'abord `date_du_jour` au lieu de `decrire_groupes` (6 questions « où partir en août / en février… ») ou
de `climat_ville` (Toulouse). Sans la précision « climat moyen sur 10 ans, à utiliser pour un mois donné », il ne
sait pas que le mois suffit et croit avoir besoin de la date. Les arguments faux en découlent : quand le premier outil
est faux, ses arguments le sont aussi. Les questions sans outil (« aucun ») et la question hors zone sont bien
traitées dans les deux versions.

**Le coût.** Les descriptions précises doublent les tokens d'entrée (1 010 contre 466) à **chaque** appel. Le gain
(+23 points sur le choix de l'outil, +35 sur les arguments) justifie largement ce coût.

**Les recommandations** : sur les 8 demandes de séjour, toutes les villes citées appartiennent au groupe attendu
(par exemple Nîmes et Perpignan pour « chaud et sec en août », Brest et Le Havre pour « de la fraîcheur en juillet »).
8 demandes, c'est peu : ce résultat montre que l'agent lit correctement les résultats du clustering, pas qu'il ne se
trompe jamais.

## Limites constatées

- **10 ans de données** : un été exceptionnel, comme la canicule de 2022, pèse dans la moyenne, et le climat change ;
  ces moyennes ne sont pas des « normales » officielles sur 30 ans.
- **Un point par ville** : il ne représente pas toute la région (montagne, littoral).
- **La réanalyse ERA5**, avec une maille d'environ 25 km, est imprécise en montagne et sur les côtes. La durée
  d'ensoleillement d'Open-Meteo est estimée, pas mesurée.
- **K-Means** affecte chaque ville à un groupe, même une ville atypique. Les villes « frontières » (silhouette proche
  de 0) changent de groupe selon `k` ou l'algorithme. Les noms des groupes sont **notre interprétation**.
- **La silhouette** ne se compare pas vraiment entre deux jeux de variables de dimensions différentes (expérience B).
- **L'agent** :
  - les prévisions sont limitées à 7 jours ;
  - le LLM peut mal lire un résultat (prendre aujourd'hui pour demain) ;
  - il n'est pas strictement reproductible ;
  - chaque question coûte plusieurs allers-retours avec l'API, donc du temps, des tokens et des erreurs 429 possibles.
- **L'évaluation de l'agent** : les questions et leurs annotations ont été rédigées avec un assistant de programmation,
  après les descriptions des outils. C'est un biais possible : le TP7 conseille l'inverse.
- **Le périmètre** : le climat n'est qu'un critère (pas de prix, d'activités ni de transport), et seules 50 villes
  de métropole sont couvertes.
