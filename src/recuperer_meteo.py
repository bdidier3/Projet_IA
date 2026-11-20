
import requests
import pandas as pd
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FICHIER_VILLES = BASE_DIR / "data" / "villes.csv"
FICHIER_SORTIE = BASE_DIR / "data" / "meteo_historique.csv"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

DATE_DEBUT = "2015-01-01"
DATE_FIN = "2024-12-31"

VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_min",
    "temperature_2m_max",
    "precipitation_sum",
    "sunshine_duration"
]


def charger_villes():
    return pd.read_csv(
        FICHIER_VILLES,
        dtype={"code_postal": str}
    )


def recuperer_meteo_ville(ville):
    """Récupère les données météo avec gestion des erreurs 429."""

    params = {
        "latitude": ville["latitude"],
        "longitude": ville["longitude"],
        "start_date": DATE_DEBUT,
        "end_date": DATE_FIN,
        "daily": ",".join(VARIABLES),
        "timezone": "Europe/Paris"
    }

    for tentative in range(6):

        try:
            response = requests.get(
                API_URL,
                params=params,
                timeout=60
            )

            # Limite de requêtes atteinte
            if response.status_code == 429:

                attente = response.headers.get("Retry-After")

                if attente:
                    attente = float(attente)
                else:
                    attente = min(60, 5 * (2 ** tentative))

                print(
                    f"  -> Limite API atteinte. "
                    f"Nouvel essai dans {attente} secondes..."
                )

                time.sleep(attente)
                continue

            response.raise_for_status()

            donnees = response.json()

            if "daily" not in donnees:
                raise ValueError("Données météo absentes.")

            meteo = pd.DataFrame(donnees["daily"])

            meteo.insert(0, "ville", ville["ville"])
            meteo.insert(1, "code_postal", ville["code_postal"])

            return meteo

        except requests.RequestException as erreur:

            if tentative == 5:
                raise

            attente = min(60, 5 * (2 ** tentative))

            print(f"  -> Erreur réseau : {erreur}")
            print(f"  -> Nouvel essai dans {attente} secondes")

            time.sleep(attente)

    raise RuntimeError(
        f"Impossible de récupérer les données de {ville['ville']}"
    )


def sauvegarder_donnees(meteo):
    """Enregistre les données dans le CSV."""

    if FICHIER_SORTIE.exists() and FICHIER_SORTIE.stat().st_size > 0:

        anciennes_donnees = pd.read_csv(
            FICHIER_SORTIE,
            dtype={"code_postal": str}
        )

        # Remplacement éventuel des données de la ville
        anciennes_donnees = anciennes_donnees[
            anciennes_donnees["ville"] != meteo["ville"].iloc[0]
        ]

        meteo = pd.concat(
            [anciennes_donnees, meteo],
            ignore_index=True
        )

    meteo.to_csv(FICHIER_SORTIE, index=False)


def recuperer_toutes_les_villes():

    villes = charger_villes()

    if FICHIER_SORTIE.exists():

        donnees_existantes = pd.read_csv(
            FICHIER_SORTIE,
            usecols=["ville"]
        )

        villes_terminees = set(donnees_existantes["ville"].unique())

    else:
        villes_terminees = set()

    for index, ville in villes.iterrows():

        nom = ville["ville"]

        if nom in villes_terminees:
            print(f"[{index + 1}/{len(villes)}] {nom} déjà récupérée, passage.")
            continue

        print(f"[{index + 1}/{len(villes)}] Récupération de {nom}...")

        meteo = recuperer_meteo_ville(ville)

        # Sauvegarde immédiate
        sauvegarder_donnees(meteo)

        print(f"  -> {len(meteo)} journées enregistrées.")

        # Pause entre les requêtes
        time.sleep(2)

    # Bilan final
    resultat = pd.read_csv(FICHIER_SORTIE)

    print("\nRécupération terminée !")
    print(f"Nombre de villes : {resultat['ville'].nunique()}")
    print(f"Nombre de journées : {len(resultat)}")
    print(f"Fichier : {FICHIER_SORTIE}")


if __name__ == "__main__":
    recuperer_toutes_les_villes()
