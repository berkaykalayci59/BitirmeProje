"""Faz 1 Dogrulama Scripti: Kimlik Sizintisi + On-Isleme Sozlesme Testi.

`prepare_splits.py` ciktilari ile `preprocess.py` fonksiyonlarinin
`docs/preprocessing_spec.json` kurallarina tam uydugunu test eder.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from preprocess import (
    PreprocessSpec,
    letterbox_rgb,
    load_rgb_image,
    mask_ear_tags,
    passes_quality_gate,
    preprocess_roi_for_embedder,
)


def read_manifest(path: Path) -> list[dict[str, str]]:
    assert path.exists(), f"Manifest bulunamadi: {path}"
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_identity_disjoint(rows: list[dict[str, str]], name: str) -> None:
    ids_by_split: dict[str, set[str]] = defaultdict(set)
    md5_by_split: dict[str, set[str]] = defaultdict(set)
    known_val, unknown_val = set(), set()
    known_test, unknown_test = set(), set()

    for r in rows:
        sp = r["split"]
        cid = r["animal_id"]
        role = r["role"]
        ids_by_split[sp].add(cid)
        if "md5" in r:
            md5_by_split[sp].add(r["md5"])
        if sp == "val":
            if role in ("gallery", "probe_known"):
                known_val.add(cid)
            elif role == "probe_unknown":
                unknown_val.add(cid)
        elif sp == "test":
            if role in ("gallery", "probe_known"):
                known_test.add(cid)
            elif role == "probe_unknown":
                unknown_test.add(cid)

    assert ids_by_split["train"].isdisjoint(ids_by_split["val"]), f"{name}: train/val ID sizintisi!"
    assert ids_by_split["train"].isdisjoint(ids_by_split["test"]), f"{name}: train/test ID sizintisi!"
    assert ids_by_split["val"].isdisjoint(ids_by_split["test"]), f"{name}: val/test ID sizintisi!"
    assert known_val.isdisjoint(unknown_val), f"{name}: val known/unknown ID cakismasi!"
    assert known_test.isdisjoint(unknown_test), f"{name}: test known/unknown ID cakismasi!"
    if md5_by_split["train"]:
        assert md5_by_split["train"].isdisjoint(md5_by_split["val"]), f"{name}: MD5 train/val sizintisi!"
        assert md5_by_split["train"].isdisjoint(md5_by_split["test"]), f"{name}: MD5 train/test sizintisi!"
        assert md5_by_split["val"].isdisjoint(md5_by_split["test"]), f"{name}: MD5 val/test sizintisi!"

    print(
        f"[OK] {name}: train={len(ids_by_split['train'])} ID, "
        f"val={len(known_val)} known + {len(unknown_val)} unknown, "
        f"test={len(known_test)} known + {len(unknown_test)} unknown (0 sizinti)"
    )


def main() -> None:
    splits_dir = Path("ai-pipeline/data/splits")
    cattle_paired = read_manifest(splits_dir / "cattle_paired_manifest.csv")
    cattle_face = read_manifest(splits_dir / "cattle_face_manifest.csv")
    cattle_muzzle = read_manifest(splits_dir / "cattle_muzzle_manifest.csv")
    sheep_face = read_manifest(splits_dir / "sheep_face_manifest.csv")
    goat_face = read_manifest(splits_dir / "goat_face_manifest.csv")
    goat_det = read_manifest(splits_dir / "goat_detection_manifest.csv")

    check_identity_disjoint(cattle_face, "cattle_face")
    check_identity_disjoint(cattle_muzzle, "cattle_muzzle")
    check_identity_disjoint(sheep_face, "sheep_face")
    check_identity_disjoint(goat_face, "goat_face")

    # Sigir yuz ve burun birebir eslesme kontrolu
    assert [(r["animal_id"], r["split"], r["role"]) for r in cattle_face] == [
        (r["animal_id"], r["split"], r["role"]) for r in cattle_muzzle
    ], "cattle_face ve cattle_muzzle split uyusmuyor!"
    assert len(cattle_paired) == len(cattle_face) == len(cattle_muzzle)
    print(f"[OK] cattle_paired cross-modal parity: {len(cattle_paired)} cift")

    # Keci detection YOLO box kontrolu
    det_md5s: dict[str, set[str]] = defaultdict(set)
    gray_samples = []
    for r in goat_det:
        det_md5s[r["split"]].add(r["md5"])
        boxes = json.loads(r["boxes_json"])
        assert len(boxes) >= 1
        for b in boxes:
            assert b["class_id"] == 3 and b["class_name"] == "goat_face"
            assert 0.0 <= b["cx"] <= 1.0 and 0.0 <= b["cy"] <= 1.0
        if r["color_mode"] != "RGB":
            gray_samples.append(r["image_path"])
    assert det_md5s["train"].isdisjoint(det_md5s["val"])
    assert det_md5s["train"].isdisjoint(det_md5s["test"])
    print(f"[OK] goat_detection: {len(goat_det)} goruntu, gri ornekler={len(gray_samples)}")

    # Preprocess pipeline dogrulamasi
    spec = PreprocessSpec.from_json()
    assert spec.detector_size == (416, 416)
    assert spec.embedder_size == (112, 112)

    # 1) Gri ('L') keci detection goruntusunu RGB 416x416 letterbox cevir
    sample_det_path = gray_samples[0] if gray_samples else goat_det[0]["image_path"]
    det_rgb = load_rgb_image(sample_det_path)
    assert det_rgb.ndim == 3 and det_rgb.shape[2] == 3 and det_rgb.dtype == np.uint8
    lb_img, scale, px, py = letterbox_rgb(det_rgb, spec.detector_size, spec.detector_pad_value)
    assert lb_img.shape == (416, 416, 3) and lb_img.dtype == np.uint8

    # 2) Sigir burun goruntusunde CLAHE + mask + kalite kapisi + 112x112 [-1, 1] normalize testi
    muzzle_rgb = load_rgb_image(cattle_muzzle[0]["image_path"])
    ok_real, qg_info = passes_quality_gate(muzzle_rgb, spec)
    assert ok_real, f"Ornek burun goruntusu kalite kapisindan gecemedi: {qg_info}"
    masked = mask_ear_tags(muzzle_rgb, [(0, 0, 10, 10)])
    assert masked.shape == muzzle_rgb.shape
    emb_in = preprocess_roi_for_embedder(muzzle_rgb, spec)
    assert emb_in.shape == (112, 112, 3) and emb_in.dtype == np.float32
    assert float(emb_in.min()) >= -1.0001 and float(emb_in.max()) <= 1.0001

    # 3) Bulanik sahte goruntu kalite kapisindan reddedilmeli
    blurry = np.full((100, 100, 3), 128, dtype=np.uint8)
    ok_blur, _ = passes_quality_gate(blurry, spec)
    assert not ok_blur

    print("[OK] preprocess.py sozlesme testleri gecti ->", qg_info)


if __name__ == "__main__":
    main()
