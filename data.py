import os
import time
import requests
from tqdm import tqdm
from PIL import Image
from io import BytesIO

# ======================================
#              CONFIG
# ======================================

# Dossier où seront stockées les images
OUTPUT_DIR = "dataset_original3/train"

# Nombre d'images à télécharger par espèce (300, 500 ou 1000 selon patience)
IMAGES_PER_SPECIES = 120

# Pause entre chaque requête pour éviter le rate-limit de l'API
SLEEP_BETWEEN_REQUESTS = 1

# ======================================
#              ESPÈCES DE MANCHOTS
#  clé = nom commun (pour dossier)
#  valeur = nom scientifique (pour iNaturalist)
# ======================================
PENGUINS = {
    "Emperor_Penguin": "Aptenodytes forsteri",
    "King_Penguin": "Aptenodytes patagonicus",
    "Adelie_Penguin": "Pygoscelis adeliae",
    "Gentoo_Penguin": "Pygoscelis papua",
    "Chinstrap_Penguin": "Pygoscelis antarcticus",
    "Little_Penguin": "Eudyptula minor",
    "Galapagos_Penguin": "Spheniscus mendiculus",
    "Humboldt_Penguin": "Spheniscus humboldti",
    "African_Penguin": "Spheniscus demersus",
    "Magellanic_Penguin": "Spheniscus magellanicus",
    "Yellow-eyed_Penguin": "Megadyptes antipodes",
    "Macaroni_Penguin": "Eudyptes chrysolophus",
    "Royal_Penguin": "Eudyptes schlegeli",
    "Southern_Rockhopper_Penguin": "Eudyptes chrysocome",
    "Fiordland_Penguin": "Eudyptes pachyrhynchus",
    "Snares_Penguin": "Eudyptes robustus",
}

# ======================================
#              FONCTIONS
# ======================================

def get_observations(scientific_name, page=1, per_page=30):
    """
    Récupère les observations depuis l'API iNaturalist
    Args:
        scientific_name (str): nom scientifique de l'espèce
        page (int): page actuelle pour pagination
        per_page (int): nombre d'observations par page
    Returns:
        list: liste de dictionnaires d'observations
    """
    url = "https://api.inaturalist.org/v1/observations"
    params = {
        "taxon_name": scientific_name,
        "quality_grade": "research",  # images validées par chercheurs
        "photos": "true",
        "page": page,
        "per_page": per_page,
        "order": "desc",
        "order_by": "created_at"
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()["results"]


def download_image(url, save_path):
    """
    Télécharge et sauvegarde une image
    Args:
        url (str): URL de l'image
        save_path (str): chemin local où sauvegarder l'image
    """
    r = requests.get(url, timeout=30)
    img = Image.open(BytesIO(r.content)).convert("RGB")
    img.save(save_path, "JPEG", quality=95)


# ======================================
#              BOUCLE PRINCIPALE
# ======================================

for species, scientific_name in PENGUINS.items():
    print(f"\n🐧 Téléchargement : {species} ({scientific_name})")

    # Crée le dossier de l'espèce si inexistant
    species_dir = os.path.join(OUTPUT_DIR, species)
    os.makedirs(species_dir, exist_ok=True)

    downloaded = 0  # compteur d'images téléchargées
    page = 1        # page pour pagination iNaturalist

    # Progress bar pour visualiser l'avancement
    with tqdm(total=IMAGES_PER_SPECIES) as pbar:
        while downloaded < IMAGES_PER_SPECIES:
            observations = get_observations(scientific_name, page=page)

            # S'il n'y a plus d'observations disponibles, on sort
            if not observations:
                print("⚠️ Plus d'observations disponibles")
                break

            # Parcours des observations pour télécharger les images
            for obs in observations:
                if downloaded >= IMAGES_PER_SPECIES:
                    break

                photos = obs.get("photos", [])
                if not photos:
                    continue

                photo = photos[0]
                img_url = photo["url"].replace("square", "original")  # version haute qualité

                img_name = f"{species}{downloaded:05d}.jpg"
                img_path = os.path.join(species_dir, img_name)

                try:
                    download_image(img_url, img_path)
                    downloaded += 1
                    pbar.update(1)
                except Exception as e:
                    print(f"⚠️ Erreur téléchargement : {e}")
                    continue

            page += 1
            time.sleep(SLEEP_BETWEEN_REQUESTS)  # pause pour éviter blocage API

    print(f"✅ {downloaded} images téléchargées pour {species}")

print("\n🎉 Téléchargement terminé pour toutes les espèces !")
