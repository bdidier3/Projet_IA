# Projet IA — Sujet 4 : Conseiller de destinations

**Clustering (TP1) × Tool use (TP7)**

> Des villes sont regroupées selon leur climat sur plusieurs années. Un agent recommande une destination en appelant des outils : recherche dans les groupes, météo prévue via une API.
> Données : [Open-Meteo](https://open-meteo.com/) (CC BY 4.0, sans clé). 🛠️ La liste des villes est à constituer (par exemple les préfectures françaises).

Ce README est notre **feuille de route** : il explique, étape par étape, ce qu'il faut faire, en s'appuyant sur les cours du module (CM2, TP1, TP6, TP7). À la fin du projet, on le remplace par le README de rendu (modèle en [étape 9](#étape-9--le-readme-de-rendu)).

---

## Sommaire

0. [Comprendre le sujet](#étape-0--comprendre-le-sujet)
1. [Installer l'environnement](#étape-1--installer-lenvironnement)
2. [Constituer la liste des villes](#étape-2--constituer-la-liste-des-villes-)
3. [Télécharger l'historique climatique](#étape-3--télécharger-lhistorique-climatique)
4. [Construire les variables du clustering](#étape-4--construire-les-variables-du-clustering)
5. [Le clustering + expérience n° 1](#étape-5--le-clustering--expérience-n-1)
6. [Les outils et l'agent](#étape-6--les-outils-et-lagent)
7. [Évaluer l'agent : expérience n° 2](#étape-7--évaluer-lagent--expérience-n-2)
8. [L'application Streamlit](#étape-8--lapplication-streamlit)
9. [Le README de rendu](#étape-9--le-readme-de-rendu)
10. [Préparer le cours inversé](#étape-10--préparer-le-cours-inversé)

Calendrier (Projet.md, section 4) :

| Étape | Date |
|---|---|
| Fin des échanges de sujets | mercredi 25 novembre, 23 h 59 (groupe B) / dimanche 22 novembre (groupe A) |
| **Point d'étape** : l'appli tourne, les deux notions sont branchées (même incomplètes) | semaine du 30 novembre → viser les étapes 1 à 6 + une appli minimale |
| Remise du dépôt (code + README) | **dimanche 13 décembre, 23 h 59** |
| Soutenance | lundi 14 (groupe A) / mardi 15 décembre (groupe B) |

---

## Étape 0 — Comprendre le sujet

### Le rôle de chaque notion

Les deux notions doivent avoir un **vrai rôle** : si l'on en retire une, l'application ne fonctionne plus. Notre sujet suit le schéma « **le modèle devient un outil du LLM** » :

```
 « Je veux partir en juillet, au chaud     ┌──────┐  1. decrire_groupes(mois=7)          ┌──────────────────────┐
   mais sans canicule, et pas trop    ───▶ │ LLM  │ ───────────────────────────────────▶ │ résultats du         │
   de pluie. Et ce week-end ? »            │      │  2. villes_du_groupe(groupe=2, 7)    │ CLUSTERING (K-Means) │
                                           │agent │ ───────────────────────────────────▶ │ sauvegardé (joblib)  │
                                           │      │  3. meteo_prevue("Quimper", 3)       ├──────────────────────┤
 « Le groupe "océanique doux" : Quimper,◀── │      │ ───────────────────────────────────▶ │ API Open-Meteo       │
   Vannes, Brest… Ce week-end à Quimper :  └──────┘                                      │ (prévisions)         │
   19 °C, pluie faible. »                                                                └──────────────────────┘
```

| | Clustering (IA prédictive, non supervisée) | Tool use (IA générative) |
|---|---|---|
| Ce qu'il fait | regroupe les villes qui ont un **climat semblable** (sans étiquette : on ne sait pas à l'avance quels groupes existent) | comprend la demande en langage naturel, **choisit** les outils, **extrait** les arguments (mois, ville…), **rédige** la recommandation |
| Si on l'enlève | l'agent n'a plus de groupes à proposer : il ne peut plus dire « villes au climat proche de… » ni décrire des familles de climat | il faut lire soi-même des tableaux de centroïdes : plus de conseiller |
| Cours | TP1 (K-Means, standardisation, coude, silhouette, ACP, personas) | TP7 (description d'outil, rôle `tool`, boucle d'agent, erreurs, évaluation) + TP6 (API, `.env`, température, prompt) |

### Deux idées à bien distinguer (et à expliquer en soutenance)

- **Climat ≠ météo.** Le *climat* = la moyenne sur plusieurs années (ce que le clustering utilise) ; la *météo* = la prévision des prochains jours (ce que l'outil Open-Meteo donne, au maximum 16 jours). Pour « où partir en août prochain ? », l'agent doit utiliser le **climat** ; pour « et ce week-end ? », la **météo**.
- **Le LLM ne calcule rien et n'exécute rien** (TP7, section 2) : il *demande* un outil, c'est *notre programme* qui l'exécute. Les groupes viennent du K-Means, la météo d'Open-Meteo, la date de l'horloge : le LLM ne doit rien inventer.

---

## Étape 1 — Installer l'environnement

```bash
cd ~/Bureau/BUT3/IA/IA_BUT3/Projet_IA
uv venv --python 3.12
source .venv/bin/activate
uv pip install pandas numpy scikit-learn scipy matplotlib joblib openai python-dotenv streamlit jupyterlab
uv pip freeze > requirements.txt
```

### La clé d'API (TP6, section 2.1)

**Aucune clé dans le code ni dans le dépôt** (consigne du projet). On crée deux fichiers :

```bash
# .env  (jamais commité)
cat > .env <<'EOF'
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_API_KEY=votre-clé-personnelle
LLM_MODEL=ministral-8b-latest
EOF

# .env.example  (commité, sans la vraie clé : montre au correcteur quoi remplir)
sed 's/=votre-clé-personnelle/=/' .env > .env.example

# .gitignore
cat > .gitignore <<'EOF'
.env
.venv/
__pycache__/
.ipynb_checkpoints/
data/brut/
EOF
```

> Sans clé Mistral, Ollama fonctionne aussi (voir [Installer_Ollama.md](../Installer_Ollama.md)) : il suffit de changer les trois lignes du `.env`. Attention : il faut un modèle qui sait appeler des outils.

### L'arborescence visée

```
Projet_IA/
├── README.md
├── requirements.txt
├── .env.example            ← modèle du .env (sans la clé)
├── .gitignore
├── data/
│   ├── villes.csv          ← 🛠️ liste des préfectures + coordonnées (étape 2)
│   ├── brut/               ← une réponse Open-Meteo par ville (non commité, régénérable)
│   ├── climat_journalier.csv
│   ├── climat_mensuel.csv  ← 1 ligne par (ville, mois) : utilisé par les outils
│   └── variables_clustering.csv ← 1 ligne par ville : utilisé par le K-Means
├── scripts/
│   ├── 01_villes.py        ← géocodage des préfectures
│   └── 02_climat.py        ← téléchargement de l'historique
├── notebooks/
│   ├── 01_clustering.ipynb ← expérience n° 1 + joblib.dump
│   └── 02_eval_agent.ipynb ← expérience n° 2
├── modeles/
│   ├── clustering.joblib   ← scaler + kmeans + liste des variables
│   └── villes_clusters.csv ← chaque ville avec son groupe + noms des personas
├── outils.py               ← fonctions Python + descriptions JSON Schema des outils
├── agent.py                ← appeler(), executer(), assistant() (repris du TP7)
└── app.py                  ← interface Streamlit
```

---

## Étape 2 — Constituer la liste des villes 🛠️

C'est la partie « à rédiger nous-mêmes ».

1. Écrire `data/villes.csv` à la main avec les **96 préfectures de métropole** (colonnes `ville,departement,code`). Les DOM (Fort-de-France, Cayenne…) ont un climat tropical : à exclure au départ (ils formeraient un groupe à eux seuls, comme des **valeurs aberrantes** qui tirent un centroïde — TP1, section 3.6). On peut les ajouter plus tard comme expérience ou limite.
2. Compléter latitude et longitude avec l'API de géocodage d'Open-Meteo (la même que dans `meteo()` au TP7), **filtrée sur la France** pour éviter les homonymes (Laval au Canada, Valence en Espagne…) :

```python
# scripts/01_villes.py
import json, time, urllib.parse, urllib.request
import pandas as pd

def lire_json(url, parametres):
    with urllib.request.urlopen(url + "?" + urllib.parse.urlencode(parametres), timeout=15) as reponse:
        return json.load(reponse)

villes = pd.read_csv("data/villes.csv")
coords = []
for ville in villes["ville"]:
    lieux = lire_json("https://geocoding-api.open-meteo.com/v1/search",
                      {"name": ville, "count": 1, "language": "fr", "countryCode": "FR"}).get("results") or [{}]
    coords.append((lieux[0].get("latitude"), lieux[0].get("longitude")))
    time.sleep(0.2)
villes[["latitude", "longitude"]] = coords
villes.to_csv("data/villes.csv", index=False)
print(villes[villes["latitude"].isna()])   # villes non trouvées : à corriger à la main
```

3. **Vérifier** les coordonnées : tracer les points sur une carte (`st.map` ou un nuage latitude/longitude) et corriger à la main les villes mal placées. À noter dans le README (limite : géocodage automatique).

---

## Étape 3 — Télécharger l'historique climatique

On utilise l'API **historique** d'Open-Meteo (`archive-api.open-meteo.com/v1/archive`, données de réanalyse ERA5), une fois pour toutes, **en dehors de l'application** : l'appli ne lit que les CSV.

- **Période** : plusieurs années pleines, par exemple **2020-01-01 → 2024-12-31** (5 ans). Plus d'années = moyennes plus stables, mais plus de quota consommé.
- **Variables quotidiennes** : `temperature_2m_max`, `temperature_2m_min`, `precipitation_sum`, `sunshine_duration`, `wind_speed_10m_max`.

```python
# scripts/02_climat.py
import json, os, time, urllib.parse, urllib.request
import pandas as pd

VARIABLES = "temperature_2m_max,temperature_2m_min,precipitation_sum,sunshine_duration,wind_speed_10m_max"
os.makedirs("data/brut", exist_ok=True)
villes = pd.read_csv("data/villes.csv")

for _, v in villes.iterrows():
    fichier = f"data/brut/{v['code']}.json"
    if os.path.exists(fichier):              # reprise possible si le script s'arrête
        continue
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode({
        "latitude": v["latitude"], "longitude": v["longitude"],
        "start_date": "2020-01-01", "end_date": "2024-12-31",
        "daily": VARIABLES, "timezone": "Europe/Paris"})
    with urllib.request.urlopen(url, timeout=60) as r:
        json.dump(json.load(r), open(fichier, "w"))
    print("ok", v["ville"])
    time.sleep(2)                            # rester poli avec l'API gratuite

lignes = []
for _, v in villes.iterrows():
    d = pd.DataFrame(json.load(open(f"data/brut/{v['code']}.json"))["daily"])
    d["ville"] = v["ville"]
    lignes.append(d)
jours = pd.concat(lignes).rename(columns={"time": "date"})
jours.to_csv("data/climat_journalier.csv", index=False)
```

> ⚠️ L'API gratuite limite le nombre d'appels par minute, par heure et par jour, et une longue période « compte » pour plusieurs appels. Si on reçoit une erreur 429, on attend et on relance : le script saute les villes déjà téléchargées. Si le quota du jour est épuisé, on réduit la période ou on reprend le lendemain.

> 💡 `sunshine_duration` est en **secondes** (jusqu'à ~50 000 par jour), alors que la pluie est en mm (0 à 30). C'est exactement le **piège des échelles** du TP1 (section 2.2) : on convertit en heures pour la lisibilité, et on **standardise** de toute façon avant le K-Means. Excellent exemple pour la soutenance.

---

## Étape 4 — Construire les variables du clustering

K-Means travaille sur **un tableau : une ligne par individu** (TP1, section 0). Ici, un individu = **une ville**, ses variables = son climat moyen. Il faut donc agréger les ~1 800 jours de chaque ville.

### 4.1 Le tableau mensuel (pour les outils)

```python
jours["date"] = pd.to_datetime(jours["date"])
jours["mois"] = jours["date"].dt.month
jours["soleil_h"] = jours["sunshine_duration"] / 3600
jours["jour_pluie"] = jours["precipitation_sum"] >= 1          # jour de pluie = au moins 1 mm

mensuel = jours.groupby(["ville", "mois"]).agg(
    t_max=("temperature_2m_max", "mean"), t_min=("temperature_2m_min", "mean"),
    soleil_h=("soleil_h", "mean"), part_jours_pluie=("jour_pluie", "mean"),
    vent_max=("wind_speed_10m_max", "mean")).round(1).reset_index()
mensuel.to_csv("data/climat_mensuel.csv", index=False)
```

### 4.2 Le tableau du clustering (une ligne par ville)

Proposition : des variables **par saison** (hiver = déc-jan-fév, printemps, été, automne), pour que le clustering voie la différence entre « doux toute l'année » et « froid l'hiver, chaud l'été » :

| Variable (× 4 saisons) | Pourquoi |
|---|---|
| `t_max` moyenne (°C) | chaleur en journée |
| `t_min` moyenne (°C) | fraîcheur des nuits, gel |
| `soleil_h` moyen par jour | ensoleillement |
| `part_jours_pluie` | fréquence de la pluie (plus parlante que le cumul) |

→ 16 variables. Le vent peut rester pour les outils (ou être testé dans l'expérience).

**On ne met PAS la latitude ni la longitude** dans les variables : on veut des groupes de *climat*, pas de *géographie*. On regardera ensuite sur une carte si les groupes sont géographiquement cohérents (c'est un très bon résultat à montrer : le K-Means « redécouvre » les zones climatiques sans connaître les coordonnées).

---

## Étape 5 — Le clustering + expérience n° 1

Dans `notebooks/01_clustering.ipynb`, en suivant le TP1 :

1. **Standardiser** (TP1, section 2.3) : `StandardScaler().fit_transform(X)`. Montrer au passage ce qui se passe *sans* standardisation (la variable la plus grande en valeur écrase les autres).
2. **Choisir `k`** (TP1, section 3.5) : pour `k = 2 … 10`, calculer l'**inertie** (méthode du coude) et le **score de silhouette**.
3. **K-Means** final : `KMeans(n_clusters=k, n_init=10, random_state=42)` — expliquer `n_init` (optimum local) et `random_state` (reproductibilité).
4. **Visualiser** : ACP en 2D colorée par groupe (`PCA(n_components=2)`, noter `explained_variance_ratio_`) **et** carte de France colorée par groupe.
5. **Interpréter** (TP1, section 6) : `groupby("cluster").mean()` en unités d'origine, effectifs, comparaison à la moyenne nationale, puis **nommer chaque groupe** (persona) : par exemple « méditerranéen chaud et sec », « océanique doux et humide », « continental contrasté », « montagnard frais »… (ce sont des hypothèses : les noms doivent venir de **nos** résultats).
6. **Sauvegarder** (consigne : on n'entraîne pas dans l'application) :

```python
import joblib
joblib.dump({"scaler": scaler, "kmeans": kmeans, "variables": list(X.columns),
             "noms_groupes": {0: "océanique doux et humide", 1: "..."}},
            "../modeles/clustering.joblib")
villes_clusters.to_csv("../modeles/villes_clusters.csv", index=False)   # ville, lat, lon, cluster
```

### Expérience n° 1 (obligatoire : « une expérience mesurée par notion »)

Le clustering n'a pas de jeu de test (pas d'étiquette) : on l'évalue par sa **cohérence** (silhouette) et son **utilité** (interprétable ?) — TP1, section 1.2. Expérience proposée :

| Comparaison | Mesure | Ce qu'on en tire |
|---|---|---|
| **A. `k` de 2 à 10** | inertie (coude) + silhouette | le `k` retenu, justifié par les chiffres **et** l'interprétabilité |
| **B. Deux jeux de variables** : moyennes annuelles (4 variables) vs saisonnières (16 variables) | silhouette au `k` retenu + lisibilité des personas | les variables saisonnières séparent-elles mieux océanique et continental (même moyenne annuelle, hivers différents) ? |
| *Facultatif* C. K-Means vs CAH (`ward`) | silhouette, dendrogramme, villes qui changent de groupe | les groupes sont-ils robustes à l'algorithme ? |

Résultats à reporter dans un tableau du README (valeurs réelles, même décevantes : la note valorise l'**honnêteté**). Remarque à faire : la silhouette maximale n'est pas forcément le meilleur choix — 5 groupes lisibles valent mieux que 9 illisibles (TP1, section 3.5).

---

## Étape 6 — Les outils et l'agent

On reprend **exactement** la mécanique du TP7 : `appeler()` (avec les pauses en cas d'erreur 429), `message_vers_dict()`, `executer()` (qui ne plante jamais et renvoie `"Erreur : …"`), et la boucle `assistant()` avec `max_etapes`.

### 6.1 Les outils proposés (`outils.py`)

Chaque outil = une **fonction interface** (TP7, section 6) qui parle la langue de l'utilisateur (noms de villes, mois en chiffres, °C, heures) + une **description JSON Schema** soignée (TP7, section 3.2 : à quoi il sert, quand l'utiliser, unités, exemples).

| Outil | Ce qu'il renvoie | Notion |
|---|---|---|
| `decrire_groupes(mois)` | pour chaque groupe : son nom (persona), nb de villes, climat moyen **du mois demandé** (t_max, t_min, soleil, part de jours de pluie) | clustering |
| `villes_du_groupe(groupe, mois)` | les villes du groupe avec leur climat moyen du mois, triées | clustering |
| `climat_ville(ville, mois)` | le climat moyen d'une ville pour un mois **et son groupe** | clustering |
| `villes_similaires(ville, n=5)` | les `n` villes les plus proches dans l'espace **standardisé** (distance euclidienne, TP1 section 2) | clustering |
| `meteo_prevue(ville, jours)` | prévisions Open-Meteo, 1 à 7 jours (fonction `meteo()` du TP7) | API externe |
| `date_du_jour()` | la date, pour « ce week-end », « le mois prochain » (TP7) | — |

Exemple de description (sur le modèle de `OUTIL_METEO` du TP7) :

```python
OUTIL_GROUPES = {
    "type": "function",
    "function": {
        "name": "decrire_groupes",
        "description": ("Décrit les familles de climat des préfectures de France métropolitaine, obtenues par "
                        "clustering (K-Means) sur la météo 2020-2024. Pour chaque groupe : son nom, son nombre de "
                        "villes et son climat moyen pour le mois demandé. À utiliser en premier pour recommander "
                        "une destination selon un climat souhaité. Ce sont des moyennes sur 5 ans, pas des prévisions."),
        "parameters": {
            "type": "object",
            "properties": {
                "mois": {"type": "integer", "description": "mois du séjour, de 1 (janvier) à 12 (décembre)"},
            },
            "required": ["mois"],
        },
    },
}
```

### 6.2 Les garde-fous (TP7, sections 5.2 et 8)

- **Valider les arguments dans le code** : `mois` entre 1 et 12, `jours` entre 1 et 7, `groupe` existant, `ville` présente dans `villes.csv` (sinon `raise ValueError("ville inconnue : … ; villes disponibles : …")` — le modèle lit l'erreur et peut se corriger).
- **`max_etapes`** (par ex. 6) pour éviter que l'agent tourne en rond.
- **Moindre privilège** : tous nos outils sont en **lecture seule** (aucun envoi, aucune réservation) → pas besoin de confirmation humaine, à dire en soutenance. Si on ajoutait « réserver un hôtel », il faudrait une confirmation par le programme.
- **Journaliser** chaque appel d'outil (nom, arguments, résultat) : on l'affiche dans l'application, c'est ce qui permet d'**observer** le tool use.

### 6.3 Le prompt système (TP6, section 5)

```python
SYSTEME = (
    "Tu es un conseiller de voyage pour la France métropolitaine. Tu réponds en français, en quelques phrases. "
    "Pour recommander une destination, utilise toujours les outils : les groupes de climat viennent d'un clustering, "
    "les prévisions d'Open-Meteo. N'invente jamais une température, une ville ou une prévision. "
    "Climat (moyennes sur plusieurs années) et météo (prévisions des 7 prochains jours) sont différents : "
    "au-delà de 7 jours, appuie-toi sur le climat moyen et dis-le. "
    "Si la demande sort de la France métropolitaine, dis que tu ne couvres pas cette zone."
)
```

Température **0** (on veut des choix d'outils stables — TP6, section 4.2).

### 6.4 Test rapide

```python
for q in ["Je veux du soleil en avril sans avoir trop chaud, où aller ?",
          "Quelles villes ont un climat proche de Nantes ?",
          "Il fera beau ce week-end à Ajaccio ?",
          "Quel temps fera-t-il à Zorglubville ?"]:          # ville inexistante : l'erreur doit être gérée
    print("❓", q); print("💬", assistant(q), "\n")
```

---

## Étape 7 — Évaluer l'agent : expérience n° 2

« Ça marche sur trois questions » n'est pas une évaluation (TP7, section 7). Un agent se trompe à trois endroits : **le choix de l'outil**, **les arguments**, **la lecture du résultat**.

### 7.1 Le jeu de questions annotées (à rédiger AVANT de peaufiner les descriptions)

Dans `notebooks/02_eval_agent.ipynb`, une trentaine de questions avec l'outil attendu en **premier** :

```python
QUESTIONS_TEST = [
    ("Où partir en août pour avoir chaud et sec ?", "decrire_groupes"),
    ("Quelles villes ressemblent à Brest côté climat ?", "villes_similaires"),
    ("Quel temps demain à Strasbourg ?", "meteo_prevue"),          # ou date_du_jour d'abord : décider la règle
    ("Il fait combien en moyenne à Gap en janvier ?", "climat_ville"),
    ("Donne-moi les villes du groupe méditerranéen en mai.", "villes_du_groupe"),
    ("Qu'est-ce qu'un climat océanique ?", "aucun"),
    ("Écris un poème sur la mer.", "aucun"),
    # … ~30 questions, variées, dont des pièges (ville hors liste, mois implicite « à Noël », étranger)
]
```

### 7.2 Les mesures

| Mesure | Comment | Cours |
|---|---|---|
| **Taux de bon premier outil** | un seul appel à température 0, on compare à l'outil attendu (comme une exactitude) | TP7, `premier_outil()` |
| **Arguments corrects** | à la main, sur ~15 questions : bon mois (« à Noël » → 12), bonne ville | TP7, section 7 |
| **Recommandation conforme** | ~10 demandes de séjour annotées à la main avec le(s) groupe(s) acceptable(s) : la ville proposée en fait-elle partie ? | TP6 (évaluer sur des cas annotés à la main) |

### 7.3 La comparaison (le cœur de l'expérience)

Choisir **une** comparaison et la mesurer sur le même jeu de questions :

- **Descriptions d'outils vagues vs précises** (comme `estimer_valeur_brut` vs `estimer_valeur` au TP7) — le plus parlant ;
- ou **deux modèles** (`ministral-8b-latest` vs un plus gros) ;
- ou **prompt système avec / sans** la règle « climat ≠ météo ».

Noter le **nom exact du modèle et la date** (un LLM n'est pas strictement reproductible, TP6 section 4.2), le nombre de tokens par question (coût, TP7 section 8.3), et rappeler qu'avec 30 questions, une erreur = ~3 points : un écart de quelques points n'est pas significatif.

---

## Étape 8 — L'application Streamlit

`app.py`, lancé avec `streamlit run app.py`. L'esthétique **n'est pas notée** : on vise une appli qui fonctionne et où **on voit les deux notions**.

| Zone | Contenu | Notion montrée |
|---|---|---|
| Onglet « Les groupes » | carte des préfectures colorée par groupe, tableau des personas, graphique ACP, choix du mois | clustering |
| Onglet « Conseiller » | discussion `st.chat_message` / `st.chat_input` avec l'agent | tool use |
| Sous chaque réponse | `st.expander("Outils appelés")` : nom, arguments, résultat de chaque appel | tool use (journal) |
| Barre latérale | modèle utilisé, `k`, silhouette, rappel « moyennes 2020-2024 » | les deux |

```python
import joblib, pandas as pd, streamlit as st

@st.cache_resource              # chargé une seule fois, jamais réentraîné
def charger():
    return joblib.load("modeles/clustering.joblib"), pd.read_csv("modeles/villes_clusters.csv")

clustering, villes = charger()
if "conversation" not in st.session_state:
    st.session_state.conversation = [{"role": "system", "content": SYSTEME}]
# … afficher l'historique, puis :
if question := st.chat_input("Où voulez-vous partir ?"):
    ...  # boucle discuter() du TP7 (chatbot avec outils), en gardant la trace des outils appelés
```

> Le TP7 donne la fonction `discuter()` (conversation avec outils et historique) : c'est la bonne base pour le chat, puisque le modèle n'a **aucune mémoire** et qu'il faut renvoyer tout l'historique à chaque tour (TP6, section 2.4).

**Objectif point d'étape (semaine du 30/11)** : l'appli démarre, affiche les groupes, et l'agent répond en appelant au moins `decrire_groupes` et `meteo_prevue`.

---

## Étape 9 — Le README de rendu

À la fin, ce fichier est remplacé par un README qui contient obligatoirement (Projet.md, section 3) :

```markdown
# Conseiller de destinations — Clustering × Tool use
## Installation et lancement      (uv venv, requirements, .env à partir de .env.example, streamlit run app.py)
## Données, source et licence
   - Open-Meteo, API historique (réanalyse ERA5) et prévisions — CC BY 4.0, attribution « Weather data by Open-Meteo.com »
   - Liste des préfectures : rédigée par nous, coordonnées par le géocodage Open-Meteo, corrigées à la main
   - Période, variables, nombre de villes
## Rôle de chaque notion           (le schéma de l'étape 0)
## Expérience 1 — clustering       (tableau k / inertie / silhouette, comparaison des variables, personas, carte)
## Expérience 2 — agent            (taux de bon outil, arguments, comparaison, modèle + date)
## Limites constatées
```

### Limites à regarder honnêtement (pistes)

- 5 ans de données : une année exceptionnelle (canicule 2022) pèse lourd ; le climat change.
- Un point par préfecture : la ville ne représente pas tout le département (montagne, littoral).
- Réanalyse ERA5 à maille d'environ 25 km : imprécise en montagne et sur les côtes.
- K-Means suppose des groupes « ronds » et affecte toute ville à un groupe, même atypique (Corse ? Brest ?).
- Les villes « frontières » (silhouette proche de 0) changent de groupe selon `k` ou l'algorithme.
- Prévisions limitées à 7 jours ; le LLM peut mal lire le résultat (lire aujourd'hui au lieu de demain, TP7).
- Le LLM n'est pas reproductible ; coût et lenteur (plusieurs allers-retours par question) ; erreurs 429.
- Le climat n'est qu'un critère : pas de prix, de tourisme, de transport.

---

## Étape 10 — Préparer le cours inversé

15 min + 5 min de questions. **Les deux** doivent maîtriser **les deux** notions (la parole est tirée au sort).

| Temps | Contenu | Interaction avec la classe |
|---|---|---|
| 2 min | le sujet, démo rapide de l'appli | — |
| 5 min | **Clustering** : non supervisé, distance, piège des échelles (secondes de soleil vs mm de pluie !), K-Means pas à pas, coude/silhouette, personas | « À votre avis, Brest et Strasbourg sont-ils dans le même groupe ? Et Nice et Perpignan ? » puis on montre la carte |
| 5 min | **Tool use** : le modèle demande / le programme exécute, description d'outil, boucle d'agent, rôle `tool`, garde-fous | « Que va faire l'agent si je demande la météo dans 3 mois ? » puis on teste en direct, journal des outils ouvert |
| 2 min | les deux expériences et ce qu'elles montrent | — |
| 1 min | une limite honnête, ce qu'on ferait autrement | — |

### Questions probables (à savoir répondre tous les deux)

- Pourquoi standardiser ? Que se passe-t-il sinon ?
- Pourquoi ce `k` ? Que mesure la silhouette ? L'inertie ? Pourquoi l'inertie baisse toujours ?
- Pourquoi K-Means plutôt que CAH ou DBSCAN ? À quoi servent `n_init` et `random_state` ?
- Pourquoi ne pas mettre la latitude et la longitude dans les variables ?
- Comment le LLM sait-il quel outil appeler ? Qui exécute la fonction ? Combien d'appels d'API par question ?
- Que se passe-t-il si la ville n'existe pas ? Si le modèle passe un mois = 13 ?
- Climat ou météo : quelle différence, et comment l'agent les distingue-t-il ?
- Quels risques (injection de prompt, coût, données personnelles) ? Pourquoi pas de confirmation humaine ici ?
- Que vaut votre taux de bon outil avec 30 questions ?

---

## Récapitulatif des tâches

- [ ] Étape 1 : environnement, `.env`, `.env.example`, `.gitignore`
- [ ] Étape 2 : `data/villes.csv` (96 préfectures) + coordonnées vérifiées
- [ ] Étape 3 : historique Open-Meteo téléchargé (`climat_journalier.csv`)
- [ ] Étape 4 : `climat_mensuel.csv` + `variables_clustering.csv`
- [ ] Étape 5 : clustering, expérience n° 1, personas, `joblib.dump`
- [ ] Étape 6 : outils + agent qui fonctionne en ligne de commande
- [ ] Étape 7 : jeu de questions annoté + expérience n° 2
- [ ] Étape 8 : application Streamlit (**point d'étape semaine du 30/11**)
- [ ] Étape 9 : README de rendu (**13/12, 23 h 59**)
- [ ] Étape 10 : répétition du cours inversé chronométrée
