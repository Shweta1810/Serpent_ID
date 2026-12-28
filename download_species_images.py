"""
SerpentID - Licensed Snake Image Downloader

Downloads licensed, research-grade snake photographs from the iNaturalist API.
Uses the species listed in:
    data/Indian_Snake_Identification_Dataset_56_Species.xlsx

Default target: 50 unique images per species folder.
Existing images are preserved and are never overwritten or deleted.

Run:
    python download_species_images.py

Optional:
    python download_species_images.py --target-per-species 50 --max-observations 1000
"""

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

try:
    from PIL import Image
except ImportError:
    Image = None


ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "data" / "Indian_Snake_Identification_Dataset_56_Species.xlsx"
IMAGE_ROOT = ROOT / "Snake_Images"
MANIFEST = IMAGE_ROOT / "image_attribution_manifest.csv"

API = "https://api.inaturalist.org/v1"
ALLOWED = {"cc0", "cc-by", "cc-by-sa", "cc-by-nc"}
HEADERS = {
    "User-Agent": "SerpentID-Educational-Prototype/2.0 (licensed image research)"
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def slug(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def request_json(url, params=None):
    for attempt in range(5):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=35)
            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", "8"))
                print(f"  Rate limited; waiting {wait} seconds...")
                time.sleep(max(wait, 3))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            if attempt == 4:
                print(f"  API request failed: {exc}")
                return None
            wait = 2 + attempt * 3
            print(f"  Request failed; retrying in {wait} seconds...")
            time.sleep(wait)
    return None


def exact_taxon(scientific_name):
    data = request_json(
        f"{API}/taxa/autocomplete",
        {"q": scientific_name, "per_page": 20, "rank": "species"},
    )
    if isinstance(data, dict):
        taxa = data.get("results", [])
    elif isinstance(data, list):
        taxa = data
    else:
        return None

    target = scientific_name.strip().casefold()
    for taxon in taxa:
        if isinstance(taxon, dict):
            if str(taxon.get("name", "")).strip().casefold() == target:
                return taxon
    return None


def load_manifest():
    if not MANIFEST.exists():
        return []
    try:
        return pd.read_csv(MANIFEST).fillna("").to_dict("records")
    except Exception as exc:
        print(f"Warning: could not read old manifest: {exc}")
        return []


def save_manifest(records):
    if records:
        pd.DataFrame(records).to_csv(MANIFEST, index=False)


def find_species_folder(scientific_name):
    """Find an existing folder without creating case-only duplicates."""
    target = slug(scientific_name)
    if IMAGE_ROOT.exists():
        for folder in IMAGE_ROOT.iterdir():
            if folder.is_dir() and slug(folder.name) == target:
                return folder
    folder = IMAGE_ROOT / target
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def image_files(folder):
    if not folder.exists():
        return []
    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def file_sha256(path):
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def image_is_valid_bytes(content):
    if len(content) < 3000:
        return False
    if Image is None:
        # Content type and file size are checked even when Pillow is unavailable.
        return True
    try:
        from io import BytesIO
        with Image.open(BytesIO(content)) as img:
            img.verify()
        return True
    except Exception:
        return False


def download_image(image_url, destination):
    try:
        response = requests.get(image_url, headers=HEADERS, timeout=40)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if not content_type.startswith("image/"):
            print("    Skipped: URL did not return an image.")
            return None
        content = response.content
        if not image_is_valid_bytes(content):
            print("    Skipped: invalid or very small image.")
            return None

        digest = hashlib.sha256(content).hexdigest()
        destination.write_bytes(content)
        return digest
    except requests.RequestException as exc:
        print(f"    Download failed: {exc}")
        return None


def convert_image_url(photo_url):
    return re.sub(r"/square\.", "/large.", photo_url)


def main():
    parser = argparse.ArgumentParser(
        description="Download licensed snake photographs from iNaturalist."
    )
    parser.add_argument(
        "--target-per-species", type=int, default=50,
        help="Target total unique images in each species folder (default: 50)."
    )
    parser.add_argument(
        "--max-observations", type=int, default=1000,
        help="Maximum observations examined per species (default: 1000)."
    )
    parser.add_argument(
        "--delay", type=float, default=1.1,
        help="Pause between API requests in seconds (default: 1.1)."
    )
    args = parser.parse_args()

    if args.target_per_species < 1 or args.max_observations < 1 or args.delay < 0:
        parser.error("Target and max observations must be positive; delay cannot be negative.")

    if not WORKBOOK.exists():
        sys.exit(f"Workbook not found: {WORKBOOK}")

    IMAGE_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        species_df = pd.read_excel(WORKBOOK, sheet_name="Snake Reference").fillna("")
    except Exception as exc:
        sys.exit(f"Could not read species workbook: {exc}")

    required = {"Common name", "Scientific name"}
    if not required.issubset(species_df.columns):
        sys.exit(f"Workbook must contain columns: {sorted(required)}")

    manifest = load_manifest()
    seen_urls = {
        str(row.get("photo_url", "")).strip()
        for row in manifest if str(row.get("photo_url", "")).strip()
    }

    # Hash every existing image first, so the downloader avoids re-adding
    # identical files, including duplicates already present in another folder.
    global_hashes = set()
    folder_hashes = {}
    for folder in IMAGE_ROOT.iterdir():
        if not folder.is_dir():
            continue
        hashes = set()
        for path in image_files(folder):
            digest = file_sha256(path)
            if digest:
                hashes.add(digest)
                global_hashes.add(digest)
        folder_hashes[folder.resolve()] = hashes

    added_total = 0
    no_taxon = []
    below_target = []

    print("\n==============================================")
    print("       SERPENTID LICENSED IMAGE COLLECTOR")
    print("==============================================")
    print(f"Species in workbook: {len(species_df)}")
    print(f"Target per species: {args.target_per_species}")
    print("Allowed licences:", ", ".join(sorted(ALLOWED)))
    print("Existing images will be preserved.")
    if Image is None:
        print("Note: Pillow is not installed; basic file checks will be used.")
    print()

    for index, row in species_df.iterrows():
        common = str(row.get("Common name", "")).strip()
        scientific = str(row.get("Scientific name", "")).strip()
        if not scientific:
            continue

        folder = find_species_folder(scientific)
        folder_key = folder.resolve()
        current_hashes = folder_hashes.setdefault(folder_key, set())
        current_count = len(current_hashes)

        print(f"\n[{index + 1}/{len(species_df)}] {common} ({scientific})")
        print(f"  Existing unique images: {current_count}")

        if current_count >= args.target_per_species:
            print("  Target already reached; skipping.")
            continue

        taxon = exact_taxon(scientific)
        time.sleep(args.delay)
        if not taxon or not taxon.get("id"):
            print("  Exact species taxon not found.")
            no_taxon.append(scientific)
            below_target.append((scientific, current_count))
            continue

        taxon_id = taxon["id"]
        remaining = args.target_per_species - current_count
        saved_here = 0
        examined = 0
        page = 1

        while examined < args.max_observations and saved_here < remaining:
            per_page = min(200, args.max_observations - examined)
            observations = request_json(
                f"{API}/observations",
                {
                    "taxon_id": taxon_id,
                    "photos": "true",
                    "quality_grade": "research",
                    "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc",
                    "per_page": per_page,
                    "page": page,
                    "order_by": "votes",
                    "order": "desc",
                },
            )
            time.sleep(args.delay)

            if not isinstance(observations, dict):
                break
            results = observations.get("results", [])
            if not isinstance(results, list) or not results:
                break

            examined += len(results)
            for observation in results:
                if not isinstance(observation, dict):
                    continue
                for photo in observation.get("photos", []) or []:
                    if not isinstance(photo, dict):
                        continue
                    license_code = str(photo.get("license_code") or "").lower()
                    photo_url = str(photo.get("url") or "").strip()
                    if license_code not in ALLOWED or not photo_url or photo_url in seen_urls:
                        continue

                    image_url = convert_image_url(photo_url)
                    extension = Path(urlparse(image_url).path).suffix.lower()
                    if extension not in IMAGE_EXTS:
                        extension = ".jpg"

                    photo_id = str(photo.get("id") or hashlib.sha1(
                        image_url.encode("utf-8")
                    ).hexdigest()[:12])
                    destination = folder / f"inat_{photo_id}{extension}"

                    if destination.exists():
                        seen_urls.add(photo_url)
                        continue

                    print(f"  Downloading photo {photo_id} ({license_code})...")
                    digest = download_image(image_url, destination)
                    if not digest:
                        continue

                    # Do not keep identical image bytes in multiple species folders.
                    if digest in global_hashes:
                        try:
                            destination.unlink()
                        except OSError:
                            pass
                        seen_urls.add(photo_url)
                        continue

                    user = observation.get("user") or {}
                    if not isinstance(user, dict):
                        user = {}
                    observation_id = observation.get("id", "")
                    attribution = photo.get("attribution") or (
                        f"Photo by {user.get('login', 'unknown contributor')}"
                    )

                    manifest.append({
                        "common_name_in_workbook": common,
                        "scientific_name_in_workbook": scientific,
                        "inat_taxon_name": taxon.get("name", ""),
                        "inat_taxon_id": taxon_id,
                        "photo_id": photo_id,
                        "photo_url": photo_url,
                        "download_url": image_url,
                        "local_path": str(destination.relative_to(ROOT)),
                        "photo_license": license_code,
                        "attribution": attribution,
                        "observer": user.get("login", ""),
                        "observation_id": observation_id,
                        "observation_url": (
                            f"https://www.inaturalist.org/observations/{observation_id}"
                        ),
                        "sha256": digest,
                        "downloaded_at_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                    })
                    seen_urls.add(photo_url)
                    global_hashes.add(digest)
                    current_hashes.add(digest)
                    saved_here += 1
                    added_total += 1
                    save_manifest(manifest)

                    if saved_here >= remaining:
                        break
                if saved_here >= remaining:
                    break

            page += 1
            if len(results) < per_page:
                break

        final_count = len(current_hashes)
        print(
            f"  Added {saved_here}; total unique images now: {final_count}/"
            f"{args.target_per_species}"
        )
        if final_count < args.target_per_species:
            below_target.append((scientific, final_count))
        save_manifest(manifest)

    save_manifest(manifest)

    print("\n==============================================")
    print("                 SUMMARY")
    print("==============================================")
    print(f"Species processed: {len(species_df)}")
    print(f"New images downloaded: {added_total}")
    print(f"Target per species: {args.target_per_species}")
    print(f"Species below target: {len(below_target)}")
    if below_target:
        print("\nSpecies still below target:")
        for name, count in below_target:
            print(f"  - {name}: {count} images")
    if no_taxon:
        print("\nSpecies not matched exactly by iNaturalist:")
        for name in no_taxon:
            print(f"  - {name}")
    print(f"\nImage folder: {IMAGE_ROOT}")
    print(f"Attribution manifest: {MANIFEST}")
    print("\nFinished. Existing images were not deleted or overwritten.")
    print(
        "Important: downloaded labels still need manual/visual review before "
        "using this dataset for model training."
    )


if __name__ == "__main__":
    main()
