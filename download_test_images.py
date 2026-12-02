
from pathlib import Path
from io import BytesIO
import hashlib
import json
import time

import requests
from PIL import Image, UnidentifiedImageError

# Project paths
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
TEST_DIR = ROOT / "real_test"
MANIFEST_FILE = ROOT / "real_test_manifest.json"

TARGET_PER_CLASS = 5
API_URL = "https://api.openverse.org/v1/images/"

# Folder name -> search terms
plant={
    "Amla": "Phyllanthus emblica amla fruit tree||Emblica officinalis amla leaves",
    "Amruta_Balli": "Tinospora cordifolia giloy guduchi||heart leaved moonseed medicinal plant",
    "Ashoka": "Saraca asoca ashoka tree leaves||Saraca indica medicinal tree",
    "Ashwagandha": "Withania somnifera ashwagandha leaves||Indian ginseng plant",
    "Bamboo": "bamboo plant leaves||Bambusa bamboo tree",
    "Betel": "Piper betle betel leaf vine||betel leaves plant",
    "Betel_Nut": "Areca catechu areca nut palm||betel nut palm tree",
    "Brahmi": "Bacopa monnieri brahmi leaves||water hyssop medicinal plant",
    "Castor": "Ricinus communis castor plant leaves||castor oil plant",
    "Doddapatre": "Coleus amboinicus Indian borage leaves||Plectranthus amboinicus plant",
    "Insulin": "Costus igneus insulin plant leaves||Chamaecostus cuspidatus plant",
    "Jasmine": "Jasminum jasmine flowering plant||jasmine leaves vine",
    "Lemon_grass": "Cymbopogon citratus lemongrass leaves||lemon grass medicinal plant",
    "Mango": "Mangifera indica mango tree leaves||mango plant leaves",
    "Mint": "Mentha mint herb leaves||peppermint spearmint plant",
    "Nagadali": "Duranta erecta golden dewdrop plant||Duranta erecta leaves",
    "Neem": "Azadirachta indica neem tree leaves||neem medicinal plant",
    "Nithyapushpa": "Catharanthus roseus Madagascar periwinkle||Vinca rosea periwinkle leaves",
    "Nooni": "Morinda citrifolia noni tree leaves||Indian mulberry plant",
    "Pepper": "Piper nigrum black pepper vine||black pepper plant leaves",
    "Wood_sorel": "Oxalis corniculata creeping wood sorrel||Oxalis plant leaves"
}


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

session = requests.Session()
session.headers.update({
    "User-Agent": "MedicinalPlantStudentProject/1.0"
})


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_hashes(folder):
    """Read image hashes from a folder, including subfolders."""
    hashes = set()
    if not folder.exists():
        return hashes

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                hashes.add(sha256(path.read_bytes()))
            except OSError:
                pass
    return hashes


def load_manifest():
    if not MANIFEST_FILE.exists():
        return []

    try:
        return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        print("Warning: manifest could not be read; starting a new one.")
        return []


def save_manifest(records):
    MANIFEST_FILE.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )



def search_images(query, page):
    all_results = []

    # Search each alternative name.
    for term in query.split("||"):
        params = {
            "q": term.strip(),
            "page": page,
            "page_size": 20,
            "license": "cc0,by,by-sa,by-nc,by-nc-sa,by-nd,by-nc-nd",
        }

        try:
            response = session.get(
                API_URL, params=params, timeout=30
            )
            response.raise_for_status()
            all_results.extend(
                response.json().get("results", [])
            )
        except (requests.RequestException, ValueError) as exc:
            print(f"  Search failed for '{term.strip()}': {exc}")

        time.sleep(0.5)

    return all_results


def download_image(item):
    # Try the original image URL first, then the preview URL.
    for url in (item.get("url"), item.get("thumbnail")):
        if not url:
            continue
        try:
            response = session.get(url, timeout=25)
            response.raise_for_status()
            raw = response.content

            if len(raw) < 1000:
                continue

            with Image.open(BytesIO(raw)) as image:
                image.load()
                if image.width < 128 or image.height < 128:
                    continue

                # Return validated image bytes and original-file hash.
                return image.convert("RGB").copy(), sha256(raw)

        except (
            requests.RequestException,
            UnidentifiedImageError,
            OSError,
            ValueError,
        ):
            continue

    return None, None


def main():
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    # Avoid exact duplicates from training images and existing test files.
    seen_hashes = file_hashes(DATASET_DIR)
    seen_hashes.update(file_hashes(TEST_DIR))

    records = load_manifest()

    # Preserve duplicate history across reruns, since saved images are
    # converted to JPEG and may no longer have their original file hash.
    for record in records:
        original_hash = record.get("original_sha256")
        if original_hash:
            seen_hashes.add(original_hash)

    print("=" * 60)
    print("MEDICINAL PLANT TEST IMAGE COLLECTOR")
    print("=" * 60)
    print("Target:", TARGET_PER_CLASS, "images per class")
    print("Existing dataset hashes loaded:", len(seen_hashes))
    print("Only openly licensed CC0, CC BY and CC BY-SA results requested.")
    print()

    for class_name, query in plant.items():
        folder = TEST_DIR / class_name
        folder.mkdir(parents=True, exist_ok=True)

        existing = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if len(existing) >= TARGET_PER_CLASS:
            print(f"[SKIP] {class_name}: already has {len(existing)} images")
            continue

        saved = len(existing)
        print(f"\n[{class_name}] Existing: {saved}/{TARGET_PER_CLASS}")

        # Search two pages if necessary.
        for page in (1, 2, 3, 4, 5):
            if saved >= TARGET_PER_CLASS:
                break

            try:
                results = search_images(query, page)
            except (requests.RequestException, ValueError) as exc:
                print("  Search failed:", exc)
                break

            for item in results:
                if saved >= TARGET_PER_CLASS:
                    break

                image, original_hash = download_image(item)
                if image is None:
                    continue

                if original_hash in seen_hashes:
                    continue

                # Find an unused filename without overwriting any file.
                index = 1
                while True:
                    destination = folder / f"{class_name}_{index:02d}.jpg"
                    if not destination.exists():
                        break
                    index += 1

                try:
                    image.save(destination, format="JPEG", quality=92)
                except OSError as exc:
                    print("  Could not save image:", exc)
                    continue

                seen_hashes.add(original_hash)
                saved += 1

                records.append({
                    "class": class_name,
                    "filename": str(destination.relative_to(ROOT)),
                    "title": item.get("title"),
                    "creator": item.get("creator"),
                    "license": item.get("license"),
                    "license_version": item.get("license_version"),
                    "source_page": item.get("foreign_landing_url"),
                    "image_url": item.get("url"),
                    "original_sha256": original_hash,
                })

                save_manifest(records)
                print(f"  Downloaded {saved}/{TARGET_PER_CLASS}")

            # Be polite to the public API.
            time.sleep(1)

        if saved < TARGET_PER_CLASS:
            print(
                f"  NOTE: only {saved} images available for {class_name}. "
                "You can review this class and try again later."
            )

    print("\n" + "=" * 60)
    print("FINAL COUNTS")
    print("=" * 60)

    total = 0
    for class_name in plant:
        folder = TEST_DIR / class_name
        count = sum(
            1 for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        total += count
        status = "OK" if count >= TARGET_PER_CLASS else "NEEDS MORE"
        print(f"{class_name}: {count} [{status}]")

    print("-" * 60)
    print(f"Total test images: {total}")
    print("Target total:", len(plant) * TARGET_PER_CLASS)
    print("Source/licence manifest:", MANIFEST_FILE)
    print("Review the photos and labels before trusting test accuracy.")


if __name__ == "__main__":
    main()
