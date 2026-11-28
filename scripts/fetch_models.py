#!/usr/bin/env python3
"""Download models listed in models/manifest.yaml into a ComfyUI models/ directory."""
import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent


def verify_sha256(path: Path, expected: str | None) -> None:
    if not expected:
        print(f"  [warn] no sha256 recorded for {path.name}, skipping verification")
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"sha256 mismatch for {path.name}: expected {expected}, got {digest}")


def fetch_one(entry: dict, models_root: Path) -> None:
    name = entry["name"]
    dest_dir = models_root / entry["dest"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{name}] downloading {entry['repo_id']}:{entry['filename']}")
    downloaded = hf_hub_download(
        repo_id=entry["repo_id"],
        filename=entry["filename"],
        revision=entry.get("revision", "main"),
    )
    downloaded_path = Path(downloaded)
    verify_sha256(downloaded_path, entry.get("sha256"))

    if downloaded_path.suffix == ".zip":
        print(f"  unzipping into {dest_dir}")
        with zipfile.ZipFile(downloaded_path) as zf:
            zf.extractall(dest_dir)
    else:
        target = dest_dir / Path(entry["filename"]).name
        shutil.copyfile(downloaded_path, target)
        print(f"  saved to {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-root", required=True, help="path to ComfyUI's models/ directory")
    parser.add_argument("--manifest", default=REPO_ROOT / "models" / "manifest.yaml")
    parser.add_argument("--skip-optional", action="store_true")
    parser.add_argument("--only", nargs="*", help="only fetch these model names")
    args = parser.parse_args()

    manifest = yaml.safe_load(Path(args.manifest).read_text())
    models_root = Path(args.models_root)

    for entry in manifest["models"]:
        if args.only and entry["name"] not in args.only:
            continue
        if args.skip_optional and entry.get("optional"):
            continue
        try:
            fetch_one(entry, models_root)
        except Exception as exc:
            print(f"[{entry['name']}] FAILED: {exc}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
