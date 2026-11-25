
"""Étape 4 : transforme l'historique journalier en deux tableaux.

- data/climat_mensuel.csv       : 1 ligne par (ville, mois), utilisé par les outils de l'agent ;
- data/variables_clustering.csv : 1 ligne par ville, utilisé par le K-Means (TP1, section 0 :
  un individu = une ligne, ici une ville décrite par son climat moyen).
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FICHIER_HISTORIQUE = BASE_DIR / "data" / "meteo_historique.csv"
FICHIER_VILLES = BASE_DIR / "data" / "villes.csv"
FICHIER_MENSUEL = BASE_DIR / "data" / "climat_mensuel.csv"
FICHIER_CLUSTERING = BASE_DIR / "data" / "variables_clustering.csv"

# Un jour de pluie = au moins 1 mm (convention de Météo-France)
SEUIL_JOUR_PLUIE = 1.0

SAISONS = {12: "hiver", 1: "hiver", 2: "hiver",
           3: "printemps", 4: "printemps", 5: "printemps",
           6: "ete", 7: "ete", 8: "ete",
           9: "automne", 10: "automne", 11: "automne"}


def charger_historique():
    jours = pd.read_csv(FICHIER_HISTORIQUE, parse_dates=["time"])
    jours = jours.rename(columns={"time": "date"})
    jours["annee"] = jours["date"].dt.year
    jours["mois"] = jours["date"].dt.month
    jours["saison"] = jours["mois"].map(SAISONS)
    # sunshine_duration est en secondes (jusqu'à ~50 000 par jour) : on passe en heures
    jours["soleil_h"] = jours["sunshine_duration"] / 3600
    jours["jour_pluie"] = jours["precipitation_sum"] >= SEUIL_JOUR_PLUIE
    return jours


def climat_mensuel(jours):
    """Climat moyen de chaque ville pour chaque mois de l'année (moyenne sur toutes les années)."""
    moyennes = jours.groupby(["ville", "mois"]).agg(
        t_moy=("temperature_2m_mean", "mean"),
        t_max=("temperature_2m_max", "mean"),
        t_min=("temperature_2m_min", "mean"),
        soleil_h=("soleil_h", "mean"),
        part_jours_pluie=("jour_pluie", "mean"),
    )
    # Cumul de pluie du mois : on somme chaque mois de chaque année, puis on fait la moyenne des années
    cumul = (jours.groupby(["ville", "annee", "mois"])["precipitation_sum"].sum()
             .groupby(["ville", "mois"]).mean().rename("pluie_mm"))
    mensuel = moyennes.join(cumul).reset_index()
    # Une décimale suffit, sauf pour la part de jours de pluie (entre 0 et 1) : deux décimales
    return mensuel.round({"t_moy": 1, "t_max": 1, "t_min": 1, "soleil_h": 1,
                          "part_jours_pluie": 2, "pluie_mm": 1})


def variables_clustering(jours):
    """Une ligne par ville : 4 variables climatiques pour chacune des 4 saisons (16 variables)."""
    par_saison = jours.groupby(["ville", "saison"]).agg(
        t_max=("temperature_2m_max", "mean"),
        t_min=("temperature_2m_min", "mean"),
        soleil_h=("soleil_h", "mean"),
        part_jours_pluie=("jour_pluie", "mean"),
    )
    tableau = par_saison.unstack("saison")
    tableau.columns = [f"{variable}_{saison}" for variable, saison in tableau.columns]
    ordre = [f"{v}_{s}" for v in ["t_max", "t_min", "soleil_h", "part_jours_pluie"]
             for s in ["hiver", "printemps", "ete", "automne"]]
    return tableau[ordre].round(3).reset_index()


if __name__ == "__main__":
    jours = charger_historique()
    villes = pd.read_csv(FICHIER_VILLES)
    manquantes = sorted(set(villes["ville"]) - set(jours["ville"]))
    if manquantes:
        print(f"Attention : {len(manquantes)} villes sans historique : {', '.join(manquantes)}")

    mensuel = climat_mensuel(jours)
    mensuel.to_csv(FICHIER_MENSUEL, index=False)
    print(f"{FICHIER_MENSUEL.name} : {len(mensuel)} lignes ({mensuel['ville'].nunique()} villes x 12 mois)")

    variables = variables_clustering(jours)
    variables.to_csv(FICHIER_CLUSTERING, index=False)
    print(f"{FICHIER_CLUSTERING.name} : {variables.shape[0]} villes x {variables.shape[1] - 1} variables")
