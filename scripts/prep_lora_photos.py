#!/usr/bin/env python3
"""Prepare per-person LoRA training photos: face-aware square crop, quality flags, captions.

Reads source_photos/lora_training/<person>/ and writes 1024x1024 crops plus .txt
captions to outputs/lora_data/<person>/. Images that fail checks are skipped and
listed in report.txt so you can replace them.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
OUT_SIZE = 1024
MIN_FACE_PX = 200      # face bbox width in the original image
BLUR_THRESHOLD = 60.0  # variance of Laplacian on the face region
CROP_SCALE = 3.2       # crop side = face height * this (head + shoulders)
DUP_HAMMING = 4        # average-hash distance treated as near-duplicate


def ahash(img: Image.Image) -> int:
    small = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float32)
    bits = (small > small.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def square_crop_box(bbox, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + (y2 - y1) * 0.15  # bias down to include chin/neck
    side = min(max(x2 - x1, y2 - y1) * CROP_SCALE, w, h)
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    return int(left), int(top), int(left + side), int(top + side)


def process_person(app: FaceAnalysis, person: str, src: Path, dst: Path, trigger: str) -> list[str]:
    dst.mkdir(parents=True, exist_ok=True)
    report, seen, kept = [], [], 0
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)
    for path in files:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        w, h = img.size
        faces = app.get(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        if not faces:
            report.append(f"SKIP {path.name}: no face detected")
            continue
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        face = faces[0]
        x1, y1, x2, y2 = face.bbox
        if len(faces) > 1:
            second = faces[1].bbox
            if (second[2] - second[0]) > 0.5 * (x2 - x1):
                report.append(f"SKIP {path.name}: multiple prominent faces, crop the other person out")
                continue
        if x2 - x1 < MIN_FACE_PX:
            report.append(f"SKIP {path.name}: face too small ({int(x2 - x1)}px wide)")
            continue
        region = cv2.cvtColor(
            np.asarray(img)[max(int(y1), 0):int(y2), max(int(x1), 0):int(x2)], cv2.COLOR_RGB2GRAY
        )
        if cv2.Laplacian(region, cv2.CV_64F).var() < BLUR_THRESHOLD:
            report.append(f"SKIP {path.name}: face looks blurry")
            continue

        crop = img.crop(square_crop_box(face.bbox, w, h)).resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)
        digest = ahash(crop)
        if any(bin(digest ^ s).count("1") <= DUP_HAMMING for s in seen):
            report.append(f"SKIP {path.name}: near-duplicate of an earlier photo")
            continue
        seen.append(digest)

        kept += 1
        stem = f"{person}_{kept:03d}"
        crop.save(dst / f"{stem}.jpg", quality=95)
        (dst / f"{stem}.txt").write_text(f"photo of {trigger}\n")

    report.insert(0, f"{person}: kept {kept} of {len(files)} photos")
    if kept < 15:
        report.append(f"WARN {person}: only {kept} usable photos, aim for 15-30+")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=REPO_ROOT / "source_photos" / "lora_training")
    ap.add_argument("--dst", type=Path, default=REPO_ROOT / "outputs" / "lora_data")
    ap.add_argument("--people", nargs="+", default=["lavanya", "manikanta"])
    args = ap.parse_args()

    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    lines = []
    for person in args.people:
        src = args.src / person
        if not src.is_dir():
            lines.append(f"{person}: missing folder {src}")
            continue
        lines += process_person(app, person, src, args.dst / person, trigger=f"sks_{person}")
    args.dst.mkdir(parents=True, exist_ok=True)
    (args.dst / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
