#!/usr/bin/env python3
"""Download and extract the official ChEMBL 36 SQLite dump."""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the ChEMBL 36 SQLite dump.")
    parser.add_argument(
        "--url",
        default="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_36/chembl_36_sqlite.tar.gz",
        help="Official ChEMBL SQLite tarball URL.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "raw" / "chembl36"),
        help="Directory where the archive and extracted database will be stored.",
    )
    return parser.parse_args()


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        print("Archive already exists: %s" % output_path)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, output_path.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)


def extract_archive(archive_path: Path, output_dir: Path) -> None:
    db_path = output_dir / "chembl_36" / "chembl_36_sqlite" / "chembl_36.db"
    if db_path.exists():
        print("SQLite database already extracted: %s" % db_path)
        return
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(path=output_dir)


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    archive_path = output_dir / "chembl_36_sqlite.tar.gz"
    download_file(args.url, archive_path)
    print("Downloaded archive: %s" % archive_path)
    extract_archive(archive_path, output_dir)
    print("Extraction complete under: %s" % output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
