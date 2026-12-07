#!/usr/bin/env python3
"""Pack external assets for Drive, or download verified archives into this checkout."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "assets-manifest.json"
DEMO_ARCHIVE = "tracking-demo.zip"
DEMO_REFERENCES = ("DemoReferenceMetadata.json", "DemoReferenceEvery1.bin", "DemoReferenceEvery3.bin")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pack():
    groups = {
        "app-models.zip": sorted((ROOT / "TinyMLApp").rglob("*.mlpackage")),
        "tracking-demo.zip": [ROOT / "TinyMLApp/TrackingDemo"],
        "conversion-models.zip": sorted((ROOT / "coreML conversion").rglob("*.mlpackage")),
    }
    output = ROOT / "asset-uploads"
    output.mkdir(exist_ok=True)
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"archives": []}
    old_urls = {item["name"]: item.get("url", "") for item in old["archives"]}
    archives = []
    for name, folders in groups.items():
        if not folders or any(not folder.is_dir() for folder in folders):
            raise ValueError(f"Missing source folders for {name}")
        path = output / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for folder in folders:
                for file in sorted(folder.rglob("*")):
                    if file.is_file() and file.name != ".DS_Store":
                        archive.write(file, file.relative_to(ROOT).as_posix())
        archives.append({"name": name, "url": old_urls.get(name, ""),
                         "sha256": sha256(path), "bytes": path.stat().st_size,
                         "paths": [folder.relative_to(ROOT).as_posix() for folder in folders]})
        print(f"Upload {path.relative_to(ROOT)} ({path.stat().st_size / 1024**2:.1f} MiB)")
    MANIFEST.write_text(json.dumps({**old, "archives": archives}, indent=2) + "\n")
    print("Paste each Drive sharing URL into assets-manifest.json, then commit that manifest.")


def install_archive(item, cache, force):
    destinations = [ROOT / path for path in item["paths"]]
    if not force and any(path.exists() for path in destinations):
        raise ValueError(f"{item['name']}: destination exists; use --force to replace asset folders")
    archive_path = cache / item["name"]
    if not archive_path.exists() or sha256(archive_path) != item["sha256"]:
        if not item["url"]:
            raise ValueError(f"Add the Drive URL for {item['name']} to assets-manifest.json")
        # gdown handles Drive's large-file confirmation page.
        subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", item["url"],
                        "-O", str(archive_path)], check=True)
    if sha256(archive_path) != item["sha256"]:
        raise ValueError(f"Checksum mismatch: {item['name']}; nothing extracted")
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                    raise ValueError("Unsafe archive path")
                if not any(path == PurePosixPath(base) or PurePosixPath(base) in path.parents
                           for base in item["paths"]):
                    raise ValueError(f"Unexpected archive member: {member.filename}")
            archive.extractall(stage)
        for destination, relative in zip(destinations, item["paths"]):
            source = stage / relative
            if not source.is_dir():
                raise ValueError(f"Archive is missing {relative}")
        for destination, relative in zip(destinations, item["paths"]):
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                shutil.rmtree(destination)
            shutil.move(str(stage / relative), str(destination))
    print(f"Installed {item['name']}")


def install_demo(item, cache, force):
    demo = ROOT / item["paths"][0]
    if force or not demo.exists():
        install_archive(item, cache, force)
    if not all((demo / name).is_file() for name in ("labels.bin", "tracker_44.bin", "refiner_44.bin")):
        raise ValueError("Demo inputs are incomplete. Run download --demo-only --force to restore them.")
    if all((demo / name).is_file() for name in DEMO_REFERENCES):
        return

    # The original Drive ZIP predates comparison against PyTorch.
    with zipfile.ZipFile(ROOT / "scripts/demo-references.zip") as archive:
        files = {name: archive.read(name) for name in DEMO_REFERENCES}
    for name, content in files.items():
        (demo / name).write_bytes(content)
    print("Installed bundled demo PyTorch references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "download"])
    parser.add_argument("--force", action="store_true", help="Replace existing asset folders")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--include-conversion", action="store_true", help="Also install conversion models")
    scope.add_argument("--demo-only", action="store_true", help="Install or repair only the bundled replay")
    args = parser.parse_args()
    if args.command == "pack":
        pack()
        return
    manifest = json.loads(MANIFEST.read_text())
    cache = ROOT / ".asset-cache"
    cache.mkdir(exist_ok=True)
    for item in manifest["archives"]:
        name = item["name"]
        if name == DEMO_ARCHIVE:
            install_demo(item, cache, args.force)
        elif not args.demo_only and (name != "conversion-models.zip" or args.include_conversion):
            install_archive(item, cache, args.force)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
