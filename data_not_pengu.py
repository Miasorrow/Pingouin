import os
import time
import requests
from tqdm import tqdm
from PIL import Image
from io import BytesIO

"""
CONFIG
"""
OUTPUT_DIR = "dataset_original3/train/Not_Penguin"
IMAGES_TOTAL = 200         # total d'images non-manchots
SLEEP_BETWEEN_REQUESTS = 1

"""
REQUÊTES VARIÉES (mélange volontaire)
Le modèle doit juste apprendre : "ce n'est PAS un manchot"
"""
QUERIES = [
    # Oiseaux
    "seagull",
    "albatross",
    "cormorant",
    "pelican",
    "bird",

    # Mammifères
    "seal",
    "sea lion",
    "walrus",
    "dog",
    "cat",
    "horse",

    # Humains
    "human",
    "person",
    "people",

    # Environnement / bruit visuel
    "ice landscape",
    "snow landscape",
    "rock formation",
    "mountain",
    "ocean",
    "beach"
]

"""
FONCTIONS
"""
def get_observations(query, page=1, per_page=30):
    url = "https://api.inaturalist.org/v1/observations"
    params = {
        "q": query,
        "quality_grade": "research",
        "photos": "true",
        "page": page,
        "per_page": per_page
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()["results"]

def download_image(url, save_path):
    r = requests.get(url, timeout=30)
    img = Image.open(BytesIO(r.content)).convert("RGB")
    img.save(save_path, "JPEG", quality=95)

"""
MAIN
"""
os.makedirs(OUTPUT_DIR, exist_ok=True)

downloaded = 0
query_index = 0
page = 1

with tqdm(total=IMAGES_TOTAL) as pbar:
    while downloaded < IMAGES_TOTAL:
        query = QUERIES[query_index]

        observations = get_observations(query, page=page)

        if not observations:
            # changer de requête si plus de résultats
            query_index = (query_index + 1) % len(QUERIES)
            page = 1
            continue

        for obs in observations:
            if downloaded >= IMAGES_TOTAL:
                break

            photos = obs.get("photos", [])
            if not photos:
                continue

            photo = photos[0]
            img_url = photo["url"].replace("square", "original")

            img_name = f"not_penguin_{downloaded:06d}.jpg"
            img_path = os.path.join(OUTPUT_DIR, img_name)

            try:
                download_image(img_url, img_path)
                downloaded += 1
                pbar.update(1)
            except Exception:
                continue

        page += 1
        time.sleep(SLEEP_BETWEEN_REQUESTS)

print("\n🎉 Dataset Not_Penguin prêt !")
print(f"📸 Total images : {downloaded}")
