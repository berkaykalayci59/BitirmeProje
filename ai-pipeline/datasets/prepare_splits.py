"""Faz 1 (IP 1): Kimlik Sizintisiz (Identity-Disjoint) Veri Bolme ve Manifest Uretici.

Amac:
1. Sigir (cmpd300_face + cmpd300_muzzle) veri setindeki orijinal train/val/test
   ayrimindaki "ayni inegin hem egitimde hem testte olmasi" (closed-set leakage)
   hatasini tamamen ortadan kaldirmak.
2. Birey (animal_id) bazli %70 Train / %15 Val / %15 Test ayrimi yapmak;
   Val ve Test icinde ise "Kayitli (gallery + probe_known)" ve
   "Acik Kume Yabanci (probe_unknown)" alt kumeleri olusturmak.
3. Kopya/bozuk goruntuleri (MD5 + opsiyonel dHash) temizlemek ve gri ('L')
   goruntuleri raporlamak.
4. Keci tespit (billah_goat/dataset_1) YOLO etiketlerini tek sinif sozlesmesine
   (goat_face -> id 3) esleyerek egitim/dogrulama/test manifestleri uretmek.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GOAT_FACE_DETECTOR_CLASS_ID = 3  # docs/preprocessing_spec.json -> classes[3] == "goat_face"


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash_64(path: Path, hash_size: int = 8) -> int:
    """64-bit difference hash (dHash): yakin kopya kare tespiti icin hizli imza."""
    with Image.open(path) as im:
        gray = ImageOps.exif_transpose(im).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    return bits


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def inspect_image_meta(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as im:
        im_t = ImageOps.exif_transpose(im)
        w, h = im_t.size
        return int(w), int(h), str(im.mode)


def collect_cmpd_images(split_root: Path) -> dict[str, dict[str, Path]]:
    """FaceSplit/{train,val,test}/{id}/<img> altindan id -> {stem: path} toplar."""
    by_id: dict[str, dict[str, Path]] = defaultdict(dict)
    for orig_split in ("train", "val", "test"):
        sp_dir = split_root / orig_split
        if not sp_dir.exists():
            continue
        for id_dir in sorted(sp_dir.iterdir()):
            if not id_dir.is_dir():
                continue
            for img_path in sorted(id_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    by_id[id_dir.name][img_path.stem] = img_path
    return dict(sorted(by_id.items()))


def partition_id_list(
    animal_ids: list[str],
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[list[str], list[str], list[str]]:
    ids = list(animal_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    train_ids = sorted(ids[:n_train])
    val_ids = sorted(ids[n_train : n_train + n_val])
    test_ids = sorted(ids[n_train + n_val :])
    return train_ids, val_ids, test_ids


def split_known_unknown(ids: list[str], unknown_ratio: float = 1.0 / 3.0) -> tuple[set[str], set[str]]:
    if len(ids) <= 1:
        return set(ids), set()
    n_unknown = max(1, int(round(len(ids) * unknown_ratio)))
    if n_unknown >= len(ids):
        n_unknown = len(ids) - 1
    known = set(ids[: len(ids) - n_unknown])
    unknown = set(ids[len(ids) - n_unknown :])
    return known, unknown


def rel_posix(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def deduplicate_paired_cattle(
    face_by_id: dict[str, dict[str, Path]],
    muzzle_by_id: dict[str, dict[str, Path]],
    repo_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], int]:
    """Eslesmis sigir yuz + burun verisinde tam MD5 kopyalarini temizler, dHash=0 seri kareleri sayar."""
    common_ids = sorted(set(face_by_id) & set(muzzle_by_id))
    cleaned: dict[str, list[dict[str, Any]]] = {}
    removed: list[dict[str, Any]] = []
    seen_global_md5: set[str] = set()
    burst_dhash_zero_count = 0

    for cid in common_ids:
        stems = sorted(set(face_by_id[cid]) & set(muzzle_by_id[cid]))
        kept_rows: list[dict[str, Any]] = []
        id_dhashes_face: list[int] = []
        for stem in stems:
            f_path = face_by_id[cid][stem]
            m_path = muzzle_by_id[cid][stem]
            f_md5 = md5_file(f_path)
            m_md5 = md5_file(m_path)
            pair_sig = f"{f_md5}:{m_md5}"

            # Tam kopya (MD5 eslesmesi) temizle (orn. ID 108 IMG_0880 == IMG_0881)
            if f_md5 in seen_global_md5 or m_md5 in seen_global_md5:
                removed.append(
                    {
                        "animal_id": cid,
                        "stem": stem,
                        "reason": "exact_md5_duplicate",
                        "face_path": rel_posix(f_path, repo_root),
                        "muzzle_path": rel_posix(m_path, repo_root),
                    }
                )
                continue

            f_dhash = dhash_64(f_path)
            if any(hamming_dist(f_dhash, prev) == 0 for prev in id_dhashes_face):
                burst_dhash_zero_count += 1

            fw, fh, f_mode = inspect_image_meta(f_path)
            mw, mh, m_mode = inspect_image_meta(m_path)
            seen_global_md5.add(f_md5)
            seen_global_md5.add(m_md5)
            id_dhashes_face.append(f_dhash)
            kept_rows.append(
                {
                    "animal_id": cid,
                    "stem": stem,
                    "face_path": rel_posix(f_path, repo_root),
                    "muzzle_path": rel_posix(m_path, repo_root),
                    "face_md5": f_md5,
                    "muzzle_md5": m_md5,
                    "face_w": fw,
                    "face_h": fh,
                    "face_mode": f_mode,
                    "muzzle_w": mw,
                    "muzzle_h": mh,
                    "muzzle_mode": m_mode,
                    "pair_sig": pair_sig,
                }
            )
        cleaned[cid] = kept_rows
    return cleaned, removed, burst_dhash_zero_count


def assign_split_and_roles(
    records_by_id: dict[str, list[dict[str, Any]]],
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    gallery_per_known_id: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    val_known, val_unknown = split_known_unknown(val_ids)
    test_known, test_unknown = split_known_unknown(test_ids)

    split_lookup: dict[str, str] = {}
    for cid in train_ids:
        split_lookup[cid] = "train"
    for cid in val_ids:
        split_lookup[cid] = "val"
    for cid in test_ids:
        split_lookup[cid] = "test"

    rows: list[dict[str, Any]] = []
    role_counts: dict[str, int] = defaultdict(int)

    for cid, items in sorted(records_by_id.items()):
        split = split_lookup[cid]
        for idx, item in enumerate(items):
            if split == "train":
                role = "train"
            elif (split == "val" and cid in val_unknown) or (split == "test" and cid in test_unknown):
                role = "probe_unknown"
            else:
                role = "gallery" if idx < min(gallery_per_known_id, max(1, len(items) - 1)) else "probe_known"
            row = {**item, "split": split, "role": role}
            rows.append(row)
            role_counts[f"{split}:{role}"] += 1

    meta = {
        "train_ids": len(train_ids),
        "val_ids_total": len(val_ids),
        "val_known_ids": len(val_known),
        "val_unknown_ids": len(val_unknown),
        "test_ids_total": len(test_ids),
        "test_known_ids": len(test_known),
        "test_unknown_ids": len(test_unknown),
        "role_image_counts": dict(sorted(role_counts.items())),
    }
    return rows, meta


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def prepare_cattle(
    raw_root: Path,
    splits_dir: Path,
    repo_root: Path,
    seed: int,
    gallery_k: int,
) -> dict[str, Any]:
    face_by_id = collect_cmpd_images(raw_root / "cmpd300_face" / "FaceSplit")
    muzzle_by_id = collect_cmpd_images(raw_root / "cmpd300_muzzle" / "MuzzleSplit")
    cleaned, removed, burst_dhash_zero = deduplicate_paired_cattle(face_by_id, muzzle_by_id, repo_root)

    train_ids, val_ids, test_ids = partition_id_list(sorted(cleaned.keys()), seed=seed)
    paired_rows, meta = assign_split_and_roles(cleaned, train_ids, val_ids, test_ids, gallery_k)

    # Zero-leakage assertions
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    md5_by_split: dict[str, set[str]] = defaultdict(set)
    for r in paired_rows:
        md5_by_split[r["split"]].add(r["face_md5"])
        md5_by_split[r["split"]].add(r["muzzle_md5"])
    assert md5_by_split["train"].isdisjoint(md5_by_split["val"])
    assert md5_by_split["train"].isdisjoint(md5_by_split["test"])
    assert md5_by_split["val"].isdisjoint(md5_by_split["test"])

    write_csv(
        splits_dir / "cattle_paired_manifest.csv",
        [
            "animal_id", "split", "role", "stem",
            "face_path", "muzzle_path",
            "face_w", "face_h", "face_mode",
            "muzzle_w", "muzzle_h", "muzzle_mode",
            "face_md5", "muzzle_md5",
        ],
        paired_rows,
    )

    face_rows = [
        {
            "species": "cattle_face",
            "animal_id": r["animal_id"],
            "split": r["split"],
            "role": r["role"],
            "image_path": r["face_path"],
            "width": r["face_w"],
            "height": r["face_h"],
            "color_mode": r["face_mode"],
            "needs_detector_crop": False,
            "md5": r["face_md5"],
        }
        for r in paired_rows
    ]
    muzzle_rows = [
        {
            "species": "cattle_muzzle",
            "animal_id": r["animal_id"],
            "split": r["split"],
            "role": r["role"],
            "image_path": r["muzzle_path"],
            "width": r["muzzle_w"],
            "height": r["muzzle_h"],
            "color_mode": r["muzzle_mode"],
            "needs_detector_crop": False,
            "md5": r["muzzle_md5"],
        }
        for r in paired_rows
    ]
    emb_fields = [
        "species", "animal_id", "split", "role", "image_path",
        "width", "height", "color_mode", "needs_detector_crop", "md5",
    ]
    write_csv(splits_dir / "cattle_face_manifest.csv", emb_fields, face_rows)
    write_csv(splits_dir / "cattle_muzzle_manifest.csv", emb_fields, muzzle_rows)

    return {
        **meta,
        "total_paired_images": len(paired_rows),
        "removed_duplicates_count": len(removed),
        "burst_near_dup_dhash0_count": burst_dhash_zero,
        "removed_duplicates": removed,
        "zero_leakage_verified": True,
    }


def prepare_small_ruminant_ids(
    sources: list[tuple[Path, str, str]],
    species: str,
    manifest_name: str,
    splits_dir: Path,
    repo_root: Path,
    seed: int,
    gallery_k: int,
) -> dict[str, Any]:
    """Klasor-bazli koyun/keci birey verilerini tek bir kimlik sizintisiz manifestte toplar."""
    records_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_md5: set[str] = set()
    removed: list[dict[str, Any]] = []
    source_counts: dict[str, int] = defaultdict(int)

    for root, prefix, sub_dir in sources:
        if not root.exists():
            continue
        for id_dir in sorted(root.iterdir()):
            if not id_dir.is_dir():
                continue
            img_folder = id_dir / sub_dir if sub_dir else id_dir
            if not img_folder.exists():
                continue
            cid = f"{prefix}_{id_dir.name}"
            for img_path in sorted(img_folder.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                digest = md5_file(img_path)
                if digest in seen_md5:
                    removed.append(
                        {"animal_id": cid, "path": rel_posix(img_path, repo_root), "reason": "exact_md5"}
                    )
                    continue
                seen_md5.add(digest)
                w, h, mode = inspect_image_meta(img_path)
                records_by_id[cid].append(
                    {
                        "species": species,
                        "animal_id": cid,
                        "image_path": rel_posix(img_path, repo_root),
                        "width": w,
                        "height": h,
                        "color_mode": mode,
                        "needs_detector_crop": True,  # Tam sahne -> YOLOX-Nano ile yuz kirpmasi gerekir
                        "md5": digest,
                    }
                )
                source_counts[prefix] += 1

    train_ids, val_ids, test_ids = partition_id_list(
        sorted(records_by_id.keys()), seed=seed, train_ratio=0.70, val_ratio=0.15
    )
    rows, meta = assign_split_and_roles(records_by_id, train_ids, val_ids, test_ids, gallery_k)
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    write_csv(
        splits_dir / manifest_name,
        [
            "species", "animal_id", "split", "role", "image_path",
            "width", "height", "color_mode", "needs_detector_crop", "md5",
        ],
        rows,
    )
    return {
        **meta,
        "total_images": len(rows),
        "source_image_counts": dict(source_counts),
        "removed_exact_dups": len(removed),
        "needs_detector_crop": True,
        "zero_leakage_verified": True,
    }


def prepare_goat_detection(
    raw_root: Path,
    splits_dir: Path,
    repo_root: Path,
    seed: int,
) -> dict[str, Any]:
    d1_dir = raw_root / "billah_goat" / "dataset_1" / "upload"
    items: list[dict[str, Any]] = []
    seen_md5: set[str] = set()
    skipped_no_face = 0
    grayscale_count = 0

    for img_path in sorted(d1_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            continue

        face_boxes = []
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = [float(x) for x in parts[1:]]
            # billah_goat/dataset_1 classes.txt: 0 == face
            if cls_id == 0 and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and bw > 0.0 and bh > 0.0:
                face_boxes.append(
                    {
                        "class_id": GOAT_FACE_DETECTOR_CLASS_ID,
                        "class_name": "goat_face",
                        "cx": round(cx, 6),
                        "cy": round(cy, 6),
                        "w": round(bw, 6),
                        "h": round(bh, 6),
                    }
                )

        if not face_boxes:
            skipped_no_face += 1
            continue

        digest = md5_file(img_path)
        if digest in seen_md5:
            continue
        seen_md5.add(digest)

        w, h, mode = inspect_image_meta(img_path)
        if mode != "RGB":
            grayscale_count += 1

        items.append(
            {
                "image_path": rel_posix(img_path, repo_root),
                "label_path": rel_posix(lbl_path, repo_root),
                "width": w,
                "height": h,
                "color_mode": mode,
                "num_goat_face_boxes": len(face_boxes),
                "boxes_json": json.dumps(face_boxes, separators=(",", ":")),
                "md5": digest,
            }
        )

    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))

    split_counts: dict[str, int] = defaultdict(int)
    for idx, item in enumerate(items):
        if idx < n_train:
            sp = "train"
        elif idx < n_train + n_val:
            sp = "val"
        else:
            sp = "test"
        item["split"] = sp
        split_counts[sp] += 1

    write_csv(
        splits_dir / "goat_detection_manifest.csv",
        [
            "split", "image_path", "label_path", "width", "height",
            "color_mode", "num_goat_face_boxes", "boxes_json", "md5",
        ],
        items,
    )
    return {
        "total_images_with_face": len(items),
        "skipped_without_face_box": skipped_no_face,
        "non_rgb_images_to_convert": grayscale_count,
        "split_counts": dict(split_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Faz 1 kimlik sizintisiz veri bolme araci")
    parser.add_argument("--raw-root", type=Path, default=Path("ai-pipeline/data/raw"))
    parser.add_argument("--splits-dir", type=Path, default=Path("ai-pipeline/data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gallery-k", type=int, default=3)
    args = parser.parse_args()

    repo_root = Path(".").resolve()
    args.splits_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "seed": args.seed,
        "gallery_per_known_id": args.gallery_k,
        "cattle_cmpd300": prepare_cattle(args.raw_root, args.splits_dir, repo_root, args.seed, args.gallery_k),
        "sheep_ids_mendeley": prepare_small_ruminant_ids(
            [(args.raw_root / "mendeley_sheep_id", "mendeley_sheep", "image")],
            species="sheep_face",
            manifest_name="sheep_face_manifest.csv",
            splits_dir=args.splits_dir,
            repo_root=repo_root,
            seed=args.seed,
            gallery_k=args.gallery_k,
        ),
        "goat_ids_merged": prepare_small_ruminant_ids(
            [
                (args.raw_root / "billah_goat" / "dataset_2" / "1selected", "billah_goat", ""),
                (args.raw_root / "mendeley_goat_id", "mendeley_goat", "image"),
            ],
            species="goat_face",
            manifest_name="goat_face_manifest.csv",
            splits_dir=args.splits_dir,
            repo_root=repo_root,
            seed=args.seed,
            gallery_k=args.gallery_k,
        ),
        "goat_detection_billah_d1": prepare_goat_detection(args.raw_root, args.splits_dir, repo_root, args.seed),
    }

    report_path = args.splits_dir / "split_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifestler olusturuldu -> {args.splits_dir}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
