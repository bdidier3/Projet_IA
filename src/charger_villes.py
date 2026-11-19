
import pandas as pd
from pathlib import Path


# Chemin vers le fichier CSV
BASE_DIR = Path(__file__).resolve().parent.parent
FICHIER_VILLES = BASE_DIR / "data" / "villes.csv"


def charger_villes():
    """Charge les villes françaises depuis le fichier CSV."""

    villes = pd.read_csv(FICHIER_VILLES)

    return villes


def verifier_villes(villes):
    """Vérifie la qualité des données."""

    colonnes_attendues = [
        "ville",
        "code_postal",
        "latitude",
        "longitude"
    ]

    # Vérification des colonnes
    for colonne in colonnes_attendues:
        if colonne not in villes.columns:
            raise ValueError(f"Colonne manquante : {colonne}")

    # Vérification des valeurs manquantes
    if villes.isnull().any().any():
        raise ValueError("Certaines données sont manquantes.")

    # Vérification des doublons
    if villes["ville"].duplicated().any():
        raise ValueError("Des villes sont présentes plusieurs fois.")

    # Vérification des coordonnées
    if not villes["latitude"].between(-90, 90).all():
        raise ValueError("Latitude invalide.")

    if not villes["longitude"].between(-180, 180).all():
        raise ValueError("Longitude invalide.")

    print("Toutes les vérifications sont réussies !")


if __name__ == "__main__":
    villes = charger_villes()

    verifier_villes(villes)

    print(f"\nNombre de villes : {len(villes)}")
    print(villes.to_string(index=False))
