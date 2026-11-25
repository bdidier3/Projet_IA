
"""Les outils de l'agent (TP7) : des fonctions Python + leur description JSON Schema.

Chaque outil est une « fonction interface » (TP7, section 6) : elle parle la langue de l'utilisateur
(nom de ville, mois de 1 à 12, °C, heures), vérifie ses arguments et lève une erreur claire sinon.
Tous les outils sont en LECTURE SEULE (moindre privilège, TP7 section 8.2).

Le clustering n'est jamais réentraîné ici : on charge ce que le notebook 01_clustering a sauvegardé.
"""

import datetime
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
MODELE = joblib.load(BASE_DIR / "modeles" / "clustering.joblib")      # scaler, kmeans, variables, noms
VILLES = pd.read_csv(BASE_DIR / "modeles" / "villes_clusters.csv")     # ville, lat, lon, groupe, nom_groupe
MENSUEL = pd.read_csv(BASE_DIR / "data" / "climat_mensuel.csv")        # climat moyen par (ville, mois)
VARIABLES = pd.read_csv(BASE_DIR / "data" / "variables_clustering.csv").set_index("ville")

# Coordonnées des villes dans l'espace standardisé (celui du K-Means), pour villes_similaires
X_STANDARDISE = pd.DataFrame(MODELE["scaler"].transform(VARIABLES[MODELE["variables"]]),
                             index=VARIABLES.index)

NOMS_MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
             "septembre", "octobre", "novembre", "décembre"]
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
COLONNES_CLIMAT = ["t_max", "t_min", "pluie_mm", "part_jours_pluie", "soleil_h"]
ARRONDIS = {"t_max": 1, "t_min": 1, "pluie_mm": 1, "part_jours_pluie": 2, "soleil_h": 1}


# --- Vérification des arguments (ils sont écrits par le LLM : on ne leur fait pas confiance) ---

def simplifier(texte):
    """« Besançon » → « besancon », « Saint-Étienne » → « saint etienne » (pour comparer les noms)."""
    sans_accents = unicodedata.normalize("NFKD", str(texte)).encode("ascii", "ignore").decode()
    return sans_accents.lower().replace("-", " ").strip()


def trouver_ville(ville):
    """Renvoie le nom de la ville tel qu'il est écrit dans nos données, ou lève une erreur."""
    noms = {simplifier(v): v for v in VILLES["ville"]}
    if simplifier(ville) not in noms:
        raise ValueError(f"ville inconnue : {ville}. Villes disponibles : {', '.join(sorted(VILLES['ville']))}")
    return noms[simplifier(ville)]


def verifier_mois(mois):
    mois = int(mois)
    if not 1 <= mois <= 12:
        raise ValueError("le mois doit être un entier de 1 (janvier) à 12 (décembre)")
    return mois


def verifier_groupe(groupe):
    groupe = int(groupe)
    if groupe not in set(VILLES["groupe"]):
        raise ValueError(f"groupe inconnu : {groupe}. Groupes existants : {sorted(set(VILLES['groupe']))}")
    return groupe


def climat_du_mois(mois):
    """Climat moyen de toutes les villes pour un mois, avec leur groupe."""
    return MENSUEL[MENSUEL["mois"] == mois].merge(VILLES[["ville", "groupe", "nom_groupe"]], on="ville")


# --- Les fonctions des outils ---

def date_du_jour():
    """Renvoie la date du jour (repris du TP7)."""
    j = datetime.date.today()
    return f"{JOURS[j.weekday()]} {j.day} {NOMS_MOIS[j.month - 1]} {j.year} ({j.isoformat()})"


def decrire_groupes(mois):
    """Pour chaque groupe de climat : son nom, ses villes et son climat moyen du mois demandé."""
    mois = verifier_mois(mois)
    donnees = climat_du_mois(mois)
    groupes = []
    for (groupe, nom), villes in donnees.groupby(["groupe", "nom_groupe"]):
        groupes.append({
            "groupe": int(groupe),
            "nom": nom,
            "nb_villes": len(villes),
            "exemples": list(villes["ville"].head(4)),
            "climat_moyen": {c: round(float(villes[c].mean()), ARRONDIS[c]) for c in COLONNES_CLIMAT},
        })
    return {"mois": NOMS_MOIS[mois - 1], "periode": "moyennes 2015-2024", "groupes": groupes}


def villes_du_groupe(groupe, mois):
    """Les villes d'un groupe avec leur climat moyen du mois, de la plus chaude à la plus fraîche."""
    groupe, mois = verifier_groupe(groupe), verifier_mois(mois)
    donnees = climat_du_mois(mois)
    villes = donnees[donnees["groupe"] == groupe].sort_values("t_max", ascending=False)
    return {"groupe": groupe, "nom": villes["nom_groupe"].iloc[0], "mois": NOMS_MOIS[mois - 1],
            "villes": villes[["ville"] + COLONNES_CLIMAT].to_dict(orient="records")}


def climat_ville(ville, mois):
    """Le climat moyen d'une ville pour un mois, et le groupe de climat auquel elle appartient."""
    ville, mois = trouver_ville(ville), verifier_mois(mois)
    ligne = climat_du_mois(mois).set_index("ville").loc[ville]
    return {"ville": ville, "mois": NOMS_MOIS[mois - 1], "groupe": int(ligne["groupe"]),
            "nom_groupe": ligne["nom_groupe"], **ligne[COLONNES_CLIMAT].to_dict(),
            "periode": "moyennes 2015-2024"}


def villes_similaires(ville, n=5):
    """Les n villes au climat le plus proche (distance euclidienne dans l'espace standardisé, TP1 section 2)."""
    ville = trouver_ville(ville)
    n = max(1, min(int(n), 10))
    distances = np.sqrt(((X_STANDARDISE - X_STANDARDISE.loc[ville]) ** 2).sum(axis=1))
    proches = distances.drop(ville).sort_values().head(n)
    groupes = VILLES.set_index("ville")
    return {"ville": ville, "groupe": int(groupes.loc[ville, "groupe"]),
            "villes_proches": [{"ville": v, "distance": round(float(d), 2),
                                "groupe": int(groupes.loc[v, "groupe"])} for v, d in proches.items()]}


def meteo_prevue(ville, jours=3):
    """Prévisions Open-Meteo pour aujourd'hui et les jours suivants (fonction meteo() du TP7)."""
    ville = trouver_ville(ville)
    jours = max(1, min(int(jours), 7))
    lieu = VILLES.set_index("ville").loc[ville]
    reponse = requests.get("https://api.open-meteo.com/v1/forecast", timeout=15, params={
        "latitude": lieu["latitude"], "longitude": lieu["longitude"], "timezone": "Europe/Paris",
        "forecast_days": jours,
        "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,precipitation_probability_max"})
    reponse.raise_for_status()
    p = reponse.json()["daily"]
    previsions = [{"date": d, "t_min": tmin, "t_max": tmax, "pluie_mm": pluie, "proba_pluie": proba}
                  for d, tmin, tmax, pluie, proba in zip(p["time"], p["temperature_2m_min"], p["temperature_2m_max"],
                                                          p["precipitation_sum"], p["precipitation_probability_max"])]
    return {"ville": ville, "previsions": previsions}


# --- Les descriptions des outils, envoyées au LLM (TP7, section 3) ---

def outil(nom, description, proprietes=None, obligatoires=None):
    """Petite aide pour écrire une description d'outil au format attendu par l'API."""
    return {"type": "function", "function": {
        "name": nom, "description": description,
        "parameters": {"type": "object", "properties": proprietes or {}, "required": obligatoires or []}}}


PARAM_MOIS = {"type": "integer", "description": "mois du séjour, de 1 (janvier) à 12 (décembre). Noël = 12"}
PARAM_VILLE = {"type": "string", "description": "nom d'une ville de notre liste, par exemple Brest ou Nice"}

OUTILS = [
    outil("date_du_jour",
          "Donne la date d'aujourd'hui. À utiliser pour comprendre « demain », « ce week-end », « le mois prochain »."),
    outil("decrire_groupes",
          "Décrit les familles de climat des villes de France métropolitaine, obtenues par clustering (K-Means) "
          "sur la météo 2015-2024. Pour chaque groupe : son numéro, son nom, son nombre de villes, des exemples "
          "et son climat moyen du mois demandé. À utiliser en premier pour recommander une destination selon un "
          "climat souhaité. Ce sont des moyennes sur 10 ans, pas des prévisions.",
          {"mois": PARAM_MOIS}, ["mois"]),
    outil("villes_du_groupe",
          "Liste les villes d'un groupe de climat avec leur climat moyen du mois (t_max et t_min en °C, pluie_mm = "
          "cumul du mois en mm, part_jours_pluie entre 0 et 1, soleil_h = heures de soleil par jour). À utiliser "
          "après decrire_groupes pour choisir une ville précise dans un groupe.",
          {"groupe": {"type": "integer", "description": "numéro du groupe, donné par decrire_groupes"},
           "mois": PARAM_MOIS}, ["groupe", "mois"]),
    outil("climat_ville",
          "Donne le climat moyen d'une ville pour un mois (moyennes 2015-2024 : t_max et t_min en °C, pluie en mm "
          "sur le mois, part de jours de pluie, heures de soleil par jour) et son groupe de climat.",
          {"ville": PARAM_VILLE, "mois": PARAM_MOIS}, ["ville", "mois"]),
    outil("villes_similaires",
          "Donne les villes dont le climat ressemble le plus à celui d'une ville donnée, sur toute l'année "
          "(plus la distance est petite, plus le climat est proche).",
          {"ville": PARAM_VILLE, "n": {"type": "integer", "description": "nombre de villes à renvoyer, de 1 à 10"}},
          ["ville"]),
    outil("meteo_prevue",
          "Prévisions météo réelles d'une ville, à partir d'aujourd'hui et pour 7 jours au maximum : t_min et t_max "
          "(°C), pluie (mm), probabilité de pluie (%). À utiliser seulement pour les 7 prochains jours ; au-delà, "
          "utiliser le climat moyen.",
          {"ville": PARAM_VILLE,
           "jours": {"type": "integer", "description": "nombre de jours de prévision, de 1 (aujourd'hui seulement) à 7 ; "
                                                       "pour demain il en faut 2"}},
          ["ville"]),
]

FONCTIONS = {"date_du_jour": date_du_jour, "decrire_groupes": decrire_groupes, "villes_du_groupe": villes_du_groupe,
             "climat_ville": climat_ville, "villes_similaires": villes_similaires, "meteo_prevue": meteo_prevue}
