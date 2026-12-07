"""Download and extract the PlantVillage color dataset from Hugging Face (mohanty/PlantVillage)."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

HF_BASE = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
ZIP_PATH = DATA_DIR / "data.zip"


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """Download a file with resume/progress bar support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        head = requests.head(url, allow_redirects=True, timeout=30)
        expected = int(head.headers.get("content-length", 0))
        if expected and dest.stat().st_size == expected:
            print(f"[skip] {dest.name} already downloaded ({expected / (1024**2):.1f} MB)")
            return

    with requests.get(url, stream=True, allow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def extract_color_images(zip_path: Path, target_dir: Path) -> int:
    """Extract only raw/color/ images from PlantVillage data.zip."""
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        color_members = [
            m for m in zf.infolist()
            if m.filename.startswith("raw/color/") and not m.is_dir()
        ]
        print(f"Found {len(color_members)} color images inside archive.")
        for member in tqdm(color_members, desc="Extracting raw/color"):
            out_path = target_dir / member.filename
            if out_path.exists() and out_path.stat().st_size == member.file_size:
                extracted += 1
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            extracted += 1
    return extracted


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for split_name in ("color_train.txt", "color_test.txt"):
        download_file(f"{HF_BASE}/splits/{split_name}", SPLITS_DIR / split_name)

    color_dir = DATA_DIR / "raw" / "color"
    existing_count = sum(1 for _ in color_dir.rglob("*") if _.is_file()) if color_dir.exists() else 0
    if existing_count >= 54000:
        print(f"[skip] Color dataset already extracted ({existing_count} files).")
        return

    download_file(f"{HF_BASE}/data.zip", ZIP_PATH)
    count = extract_color_images(ZIP_PATH, DATA_DIR)
    print(f"Extracted {count} color images to {color_dir}")

    # Remove the 2 GB zip after successful extraction to keep workspace clean
    if count >= 54000 and ZIP_PATH.exists():
        ZIP_PATH.unlink()
        print(f"Removed temporary archive {ZIP_PATH}")


if __name__ == "__main__":
    main()
