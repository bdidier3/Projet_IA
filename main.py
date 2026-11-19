
from src.charger_villes import charger_villes, verifier_villes


def main():
    villes = charger_villes()

    verifier_villes(villes)

    print("\n--- VILLES DISPONIBLES ---")
    print(villes[["ville", "latitude", "longitude"]])

    print(f"\nTotal : {len(villes)} villes")


if __name__ == "__main__":
    main()
