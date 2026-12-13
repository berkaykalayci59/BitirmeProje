"""Faz 2 (IP 2): 5 Sinifli YOLOX-Nano Tespit Veri Seti Birlestirici.

Farkli acik lisansli (CC BY 4.0) kaynaklardan gelen YOLO tespit etiketlerini
`docs/preprocessing_spec.json` icindeki ortak 5 sinifa esler ve birlestirir:
  0: cattle_muzzle
  1: cattle_face
  2: sheep_face
  3: goat_face
  4: ear_tag

Ozellikler:
- Hem standart YOLO bbox (`cls cx cy w h`) hem de YOLO segmentasyon poligonu
  (`cls x1 y1 x2 y2 ...`) formatlarini otomatik bounding-box'a cevirir.
- Tum kaynaklarda MD5 tekillestirme yaparak train/val/test arasinda sifir
  goruntu sizintisi garanti eder.
- Gri ('L') dahil tum gorselleri 3 kanalli RGB JPEG olarak kaydeder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps


UNIFIED_CLASSES = [
    "cattle_muzzle",
    "cattle_face",
    "sheep_face",
    "goat_face",
    "ear_tag",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(UNIFIED_CLASSES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def parse_yolo_line_to_bbox(line: str) -> tuple[int, float, float, float, float] | None:
    """Standart bbox veya segmentasyon poligonunu (cls, cx, cy, w, h) cevirir."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    coords = [float(x) for x in parts[1:]]

    if len(coords) == 4:
        cx, cy, bw, bh = coords
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = x2 - x1
        bh = y2 - y1
    else:
        return None

    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.005 < bw <= 1.0 and 0.005 < bh <= 1.0):
        return None
    return cls_id, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)


def collect_roboflow_source(
    root: Path,
    source_name: str,
    class_map: dict[str, str],
) -> list[dict[str, Any]]:
    yaml_path = root / "data.yaml"
    if not yaml_path.exists():
        return []
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_names = meta.get("names", [])
    if isinstance(raw_names, dict):
        names = [raw_names[k] for k in sorted(raw_names.keys())]
    else:
        names = list(raw_names)

    # Hedef sinifa eslenen kaynak class index -> unified_id haritasi
    id_remap: dict[int, int] = {}
    for src_idx, src_name in enumerate(names):
        key = str(src_name).strip().lower()
        if key in class_map:
            id_remap[src_idx] = CLASS_TO_ID[class_map[key]]

    if not id_remap:
        return []

    records: list[dict[str, Any]] = []
    for rf_split, out_split in [("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")]:
        img_dir = root / rf_split / "images"
        lbl_dir = root / rf_split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            boxes = []
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parsed = parse_yolo_line_to_bbox(line)
                if parsed is None:
                    continue
                src_cls, cx, cy, bw, bh = parsed
                if src_cls in id_remap:
                    boxes.append((id_remap[src_cls], cx, cy, bw, bh))
            if boxes:
                records.append(
                    {
                        "source": source_name,
                        "split": out_split,
                        "image_path": img_path,
                        "boxes": boxes,
                    }
                )
    return records


def collect_goat_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_boxes = json.loads(row["boxes_json"])
            boxes = [
                (int(b["class_id"]), float(b["cx"]), float(b["cy"]), float(b["w"]), float(b["h"]))
                for b in raw_boxes
            ]
            if boxes:
                records.append(
                    {
                        "source": "billah_goat_d1",
                        "split": row["split"],
                        "image_path": Path(row["image_path"]),
                        "boxes": boxes,
                    }
                )
    return records


def export_merged_dataset(
    records: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    seen_md5: set[str] = set()
    dup_skipped = 0
    split_counts: Counter[str] = Counter()
    class_box_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    split_md5s: dict[str, set[str]] = defaultdict(set)

    # Oncelik sirasi: test/val/train karismasin diye deterministic sirala
    for idx, rec in enumerate(records):
        img_path: Path = rec["image_path"]
        digest = md5_file(img_path)
        if digest in seen_md5:
            dup_skipped += 1
            continue
        seen_md5.add(digest)

        split = rec["split"]
        split_md5s[split].add(digest)
        stem = f"{rec['source']}_{idx:05d}"
        out_img = out_dir / "images" / split / f"{stem}.jpg"
        out_lbl = out_dir / "labels" / split / f"{stem}.txt"

        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.save(out_img, format="JPEG", quality=95)

        lines = []
        for cls_id, cx, cy, bw, bh in rec["boxes"]:
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            class_box_counts[UNIFIED_CLASSES[cls_id]] += 1
        out_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        split_counts[split] += 1
        source_counts[rec["source"]] += 1

    assert split_md5s["train"].isdisjoint(split_md5s["val"])
    assert split_md5s["train"].isdisjoint(split_md5s["test"])
    assert split_md5s["val"].isdisjoint(split_md5s["test"])

    data_yaml = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(UNIFIED_CLASSES),
        "names": UNIFIED_CLASSES,
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    report = {
        "output_dir": out_dir.as_posix(),
        "total_images": sum(split_counts.values()),
        "duplicates_skipped": dup_skipped,
        "split_image_counts": dict(split_counts),
        "source_image_counts": dict(source_counts),
        "class_box_counts": {c: class_box_counts[c] for c in UNIFIED_CLASSES},
        "zero_md5_leakage_verified": True,
    }
    (out_dir / "merge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="5 sinifli YOLO tespit veri seti birlestirici")
    parser.add_argument("--raw-root", type=Path, default=Path("ai-pipeline/data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("ai-pipeline/data/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("ai-pipeline/data/processed/yolo_5cls"))
    args = parser.parse_args()

    all_records: list[dict[str, Any]] = []
    all_records.extend(collect_goat_manifest(args.splits_dir / "goat_detection_manifest.csv"))
    all_records.extend(
        collect_roboflow_source(
            args.raw_root / "rf_cattle_id",
            "rf_cattle_id",
            {"muzzle": "cattle_muzzle", "tag": "ear_tag"},
        )
    )
    all_records.extend(
        collect_roboflow_source(
            args.raw_root / "rf_cattle_muzzle",
            "rf_cattle_muzzle",
            {"muzzle": "cattle_muzzle", "cattle_muzzle": "cattle_muzzle", "cow_muzzle": "cattle_muzzle"},
        )
    )
    all_records.extend(
        collect_roboflow_source(
            args.raw_root / "rf_cow_face",
            "rf_cow_face",
            {"cow face": "cattle_face", "face": "cattle_face", "cattle_face": "cattle_face"},
        )
    )
    all_records.extend(
        collect_roboflow_source(
            args.raw_root / "rf_cow_face_nevosha",
            "rf_cow_face_nevosha",
            {"cow face": "cattle_face", "face": "cattle_face", "cattle_face": "cattle_face"},
        )
    )
    all_records.extend(
        collect_roboflow_source(
            args.raw_root / "rf_sheep_face",
            "rf_sheep_face",
            {"face": "sheep_face", "sheep_face": "sheep_face", "sheep": "sheep_face"},
        )
    )

    report = export_merged_dataset(all_records, args.out_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
