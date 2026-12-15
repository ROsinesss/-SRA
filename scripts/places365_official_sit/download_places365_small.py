"""Download and extract Places365-Standard small images.

The official Places365 small variant uses 256x256 images, which matches the
ImageNet-256 latent-space SiT/DispLoss setup used by this project. Metadata and
checksums follow torchvision.datasets.Places365.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE_URL = "http://data.csail.mit.edu/places/places365/"

FILES = {
    "devkit-standard": {
        "filename": "filelist_places365-standard.tar",
        "md5": "35a0585fee1fa656440f3ab298f8479c",
        "extract": True,
    },
    "train-standard": {
        "filename": "train_256_places365standard.tar",
        "md5": "53ca1c756c3d1e7809517cc47c5561c5",
        "extract": True,
    },
    "val": {
        "filename": "val_256.tar",
        "md5": "e27b17d8d44f4af9a78502beb927f808",
        "extract": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/places365")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train-standard"],
        choices=["train-standard", "val"],
        help="Image splits to download. Devkit/categories are always downloaded.",
    )
    parser.add_argument("--no_extract", action="store_true")
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument("--chunk_mb", type=int, default=16)
    return parser.parse_args()


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_md5(path: Path, expected: str) -> bool:
    if not path.exists():
        return False
    actual = md5sum(path)
    ok = actual.lower() == expected.lower()
    print(f"[md5] {path.name}: {actual} {'ok' if ok else 'MISMATCH'}")
    return ok


def download_with_resume(url: str, dest: Path, expected_md5: str, chunk_size: int) -> None:
    if dest.exists() and check_md5(dest, expected_md5):
        print(f"[skip] already downloaded: {dest}")
        return
    if dest.exists():
        print(f"[warn] existing file failed md5 and will be replaced: {dest}")
        dest.unlink()

    part = dest.with_suffix(dest.suffix + ".part")
    downloaded = part.stat().st_size if part.exists() else 0
    headers = {}
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
        print(f"[resume] {part.name} from byte {downloaded}")

    req = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and part.exists():
            part.rename(dest)
            if check_md5(dest, expected_md5):
                return
        raise

    status = getattr(response, "status", response.getcode())
    if downloaded > 0 and status == 200:
        print("[resume] server ignored Range; restarting download")
        part.unlink(missing_ok=True)
        downloaded = 0

    total_header = response.headers.get("Content-Length")
    remaining = int(total_header) if total_header else 0
    total = downloaded + remaining if remaining else 0
    mode = "ab" if downloaded > 0 else "wb"
    last_report = time.time()
    written = downloaded

    with part.open(mode) as f:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
            now = time.time()
            if now - last_report >= 30:
                if total:
                    pct = 100.0 * written / total
                    print(f"[download] {dest.name}: {written / 1e9:.2f}/{total / 1e9:.2f} GB ({pct:.1f}%)", flush=True)
                else:
                    print(f"[download] {dest.name}: {written / 1e9:.2f} GB", flush=True)
                last_report = now

    part.rename(dest)
    if not check_md5(dest, expected_md5):
        raise RuntimeError(f"MD5 mismatch after download: {dest}")


def extract_tar(path: Path, root: Path, force: bool) -> None:
    marker = root / f".extracted_{path.name}"
    if marker.exists() and not force:
        print(f"[skip] already extracted: {path.name}")
        return
    print(f"[extract] {path} -> {root}")
    with tarfile.open(path, "r:*") as tar:
        tar.extractall(root)
    marker.write_text("ok\n")


def normalize_train_dir(root: Path) -> None:
    src = root / "data_256"
    dst = root / "data_256_standard"
    if dst.exists():
        return
    if src.exists():
        print(f"[rename] {src.name} -> {dst.name}")
        shutil.move(str(src), str(dst))


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    chunk_size = max(1, args.chunk_mb) * 1024 * 1024

    # The devkit tar contains categories_places365.txt and split file lists.
    keys = ["devkit-standard"] + list(args.splits)
    for key in keys:
        info = FILES[key]
        filename = info["filename"]
        path = root / filename
        url = BASE_URL + filename
        print(f"[file] {key}: {url}")
        if args.force_download and path.exists():
            path.unlink()
        download_with_resume(url, path, info["md5"], chunk_size)
        if info["extract"] and not args.no_extract:
            if args.force_extract:
                marker = root / f".extracted_{path.name}"
                marker.unlink(missing_ok=True)
            extract_tar(path, root, force=args.force_extract)
            if key == "train-standard":
                normalize_train_dir(root)

    print(f"[done] Places365 small data root: {root.resolve()}")
    print("[done] expected train dir: data_256_standard")
    print("[done] expected val dir: val_256")


if __name__ == "__main__":
    main()
