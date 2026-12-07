"""
Faz 0 — Veri Seti Geometrisi, Birey Sayısı ve Kalite Ön Denetim Scripti.

Kullanım:
    python ai-pipeline/scripts/inspect_datasets.py --data-root data/raw
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Pillow kurulu değil. Kurmak için: pip install pillow"
    ) from exc

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def scan_dataset(dataset_dir: Path) -> Dict:
    """Bir veri seti klasörünü tarar; görsel sayısı, çözünürlükler ve olası birey klasörlerini raporlar."""
    if not dataset_dir.exists():
        return {"name": dataset_dir.name, "status": "MISSING", "path": str(dataset_dir)}

    image_paths: List[Path] = [
        p for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    label_paths: List[Path] = [
        p for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".xml", ".json", ".csv"}
    ]

    if not image_paths:
        return {
            "name": dataset_dir.name,
            "status": "EMPTY (no images found)",
            "path": str(dataset_dir),
            "label_files": len(label_paths),
        }

    widths: List[int] = []
    heights: List[int] = []
    modes: Counter = Counter()
    corrupted: List[str] = []
    parent_counts: Counter = Counter()

    for img_path in image_paths:
        parent_counts[img_path.parent.relative_to(dataset_dir).as_posix()] += 1
        try:
            with Image.open(img_path) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
                modes[im.mode] += 1
        except Exception as err:
            corrupted.append(f"{img_path.name}: {err}")

    def stats(vals: List[int]) -> Dict[str, float]:
        if not vals:
            return {}
        s = sorted(vals)
        n = len(s)
        return {
            "min": s[0],
            "median": s[n // 2],
            "max": s[-1],
            "mean": round(sum(s) / n, 1),
        }

    # Yaprak klasörleri birey/sınıf adayı olarak özetle
    leaf_dirs = {k: v for k, v in parent_counts.items() if v > 0}
    below_80 = sum(1 for w, h in zip(widths, heights) if min(w, h) < 80)

    return {
        "name": dataset_dir.name,
        "status": "OK",
        "total_images": len(image_paths),
        "corrupted_images": len(corrupted),
        "corrupted_samples": corrupted[:5],
        "label_or_meta_files": len(label_paths),
        "leaf_folders_count": len(leaf_dirs),
        "images_per_folder_min_max": (
            [min(leaf_dirs.values()), max(leaf_dirs.values())] if leaf_dirs else [0, 0]
        ),
        "width_px": stats(widths),
        "height_px": stats(heights),
        "min_side_below_80px": below_80,
        "color_modes": dict(modes),
        "sample_folders": sorted(leaf_dirs.keys())[:8],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ham veri seti ön denetim aracı")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw"),
        help="Ham veri setlerinin bulunduğu kök klasör (varsayılan: data/raw)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw_inspection_report.json"),
        help="JSON rapor çıktı yolu",
    )
    args = parser.parse_args()

    if not args.data_root.exists():
        print(f"Klasör bulunamadı: {args.data_root}")
        return

    subdirs = sorted([d for d in args.data_root.iterdir() if d.is_dir()])
    if not subdirs:
        print(f"{args.data_root} altında henüz alt klasör yok.")
        return

    reports = [scan_dataset(d) for d in subdirs]
    for rep in reports:
        print("=" * 60)
        print(json.dumps(rep, indent=2, ensure_ascii=False))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 60)
    print(f"Rapor kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
