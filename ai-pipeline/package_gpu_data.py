"""Package minimal GPU training dataset bundle (`tez_gpu_data.zip`) for Colab/EVREN.

Includes ONLY:
  - ai-pipeline/data/splits/*.csv
  - ai-pipeline/data/processed/yolo_5cls/ (images, labels, data.yaml)
  - Exact raw image paths referenced by the 4 biometric manifests

Downscales huge camera images (> max_dim px) to save ~75% upload bandwidth/time
while keeping plenty of resolution for 416x416 detection and 112x112 recognition.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path
from typing import Set

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "ai-pipeline" / "data" / "splits"
YOLO_DIR = REPO_ROOT / "ai-pipeline" / "data" / "processed" / "yolo_5cls"


def _encode_image_bytes(path: Path, max_dim: int, jpeg_quality: int = 92) -> bytes:
    if max_dim <= 0:
        return path.read_bytes()
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return path.read_bytes()
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_dim:
        return path.read_bytes()
    scale = max_dim / float(long_edge)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    return buf.tobytes() if ok else path.read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description="Create compact tez_gpu_data.zip for Colab/EVREN.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "tez_gpu_data.zip")
    parser.add_argument(
        "--max-dim",
        type=int,
        default=1280,
        help="Resize images larger than this long-edge (0 = lossless raw copy).",
    )
    args = parser.parse_args()

    files_to_pack: Set[Path] = set()

    # 1. Split CSV manifests
    for csv_path in sorted(SPLITS_DIR.glob("*.csv")):
        files_to_pack.add(csv_path)

    # 2. Biometric manifest images
    for sp in ("cattle_muzzle", "cattle_face", "sheep_face", "goat_face"):
        manifest = SPLITS_DIR / f"{sp}_manifest.csv"
        if not manifest.exists():
            continue
        with manifest.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = REPO_ROOT / row["image_path"]
                if p.exists():
                    files_to_pack.add(p)

    # 3. Unified 5-class YOLO dataset
    if YOLO_DIR.exists():
        for p in YOLO_DIR.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".txt", ".yaml", ".json"}:
                files_to_pack.add(p)

    sorted_files = sorted(files_to_pack)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    raw_bytes = 0
    written = 0
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, p in enumerate(sorted_files, 1):
            rel = p.relative_to(REPO_ROOT).as_posix()
            raw_bytes += p.stat().st_size
            if p.suffix.lower() in img_exts:
                data = _encode_image_bytes(p, max_dim=args.max_dim)
            else:
                data = p.read_bytes()
            zf.writestr(rel, data)
            written += 1
            if idx % 2000 == 0 or idx == len(sorted_files):
                print(f"Packed {idx}/{len(sorted_files)} files...")

    out_mb = args.out.stat().st_size / (1024 * 1024)
    raw_mb = raw_bytes / (1024 * 1024)
    print(f"Done: {args.out} ({out_mb:.1f} MB vs {raw_mb:.1f} MB raw, {written} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
