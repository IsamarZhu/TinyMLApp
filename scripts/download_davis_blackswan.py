#!/usr/bin/env python3
"""Extract the blackswan sequence from the official DAVIS 2017 TrainVal ZIP."""

import argparse
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile


OFFICIAL_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
IMAGES = PurePosixPath("DAVIS/JPEGImages/480p/blackswan")
MASKS = PurePosixPath("DAVIS/Annotations/480p/blackswan")
VALIDATION_SPLIT = "DAVIS/ImageSets/2017/val.txt"


def download_file(url, path):
    # macOS curl uses the system trust store, including locally trusted CAs.
    result = subprocess.run([
        "curl", "--fail", "--location", "--show-error", "--silent", "--retry", "2",
        "--connect-timeout", "20", "--output", str(path), url,
    ], check=False)
    if result.returncode:
        raise OSError(f"Could not download {url} (curl exit {result.returncode}).")


def extract_sequence(archive_path, output):
    with ZipFile(archive_path) as archive:
        members = [PurePosixPath(name) for name in archive.namelist()]
        images = sorted(p for p in members if p.parent == IMAGES and p.suffix == ".jpg")
        masks = sorted(p for p in members if p.parent == MASKS and p.suffix == ".png")
        if len(images) != 50 or [p.stem for p in images] != [p.stem for p in masks]:
            raise ValueError("Expected 50 matching blackswan frames and masks in the DAVIS 2017 ZIP.")
        if "blackswan" not in archive.read(VALIDATION_SPLIT).decode("utf-8").split():
            raise ValueError("The DAVIS 2017 validation split is missing blackswan.")

        for member in [*images, *masks, PurePosixPath(VALIDATION_SPLIT)]:
            destination = output.joinpath(*member.parts[1:])
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member.as_posix()) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the DAVIS data")
    parser.add_argument("--archive", type=Path, help="Use an official ZIP you already downloaded")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        archive_path = args.archive
        if archive_path is None:
            archive_path = stage / "DAVIS-2017-trainval-480p.zip"
            print("Downloading the official DAVIS 2017 TrainVal 480p ZIP (about 794 MiB)...", flush=True)
            download_file(OFFICIAL_URL, archive_path)
        extracted = stage / "DAVIS"
        extract_sequence(archive_path, extracted)
        extracted.rename(output)

    print(f"Extracted 50 blackswan frames and masks to {output}")


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, KeyError, OSError, ValueError) as error:
        sys.exit(f"DAVIS download or extraction failed: {error}")
