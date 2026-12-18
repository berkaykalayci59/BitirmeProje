"""Auto-crop sheep_face and goat_face ROIs using trained YOLOX-Nano + Quality Gate.

Removes background/handler clothes/Crocs before Faz 3 embedder training.
Enforces docs/preprocessing_spec.json quality gate:
    - min_roi_confidence >= 0.75
    - min_roi_width_px >= 80
    - min_roi_height_px >= 80
    - min_laplacian_variance >= 60.0
Also masks any detected ear_tag (class 4) overlapping the face ROI.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

AI_PIPELINE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = AI_PIPELINE_DIR.parent
if str(AI_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_PIPELINE_DIR))

from datasets.preprocess import (
    PreprocessSpec,
    letterbox_rgb,
    load_rgb_image,
    mask_ear_tags,
    passes_quality_gate,
)
from detector.model import YOLOXNano, postprocess_detections

SPECIES_TO_CLS = {
    "sheep_face": 2,
    "goat_face": 3,
}
EAR_TAG_CLS = 4


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def crop_manifest(
    model: YOLOXNano,
    device: torch.device,
    spec: PreprocessSpec,
    manifest_path: Path,
    species: str,
    out_img_root: Path,
    out_manifest_path: Path,
    min_conf: float,
    margin_ratio: float = 0.05,
    max_rows: int = 0,
) -> Dict[str, object]:
    target_cls = SPECIES_TO_CLS[species]
    input_size = model.input_size

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if max_rows > 0:
        rows = rows[:max_rows]

    stats: Counter[str] = Counter()
    kept_rows: List[Dict[str, str]] = []

    for row in rows:
        img_rel = Path(row["image_path"])
        img_path = img_rel if img_rel.is_absolute() else (REPO_ROOT / img_rel)
        if not img_path.exists():
            stats["missing_file"] += 1
            continue

        rgb = load_rgb_image(img_path)
        orig_h, orig_w = rgb.shape[:2]
        lb_rgb, scale, pad_x, pad_y = letterbox_rgb(rgb, target_size=(input_size, input_size), pad_value=114)
        tensor = torch.from_numpy(lb_rgb.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            raw_preds = model(tensor)
        low_thresh = min(min_conf, 0.30)
        det = postprocess_detections(raw_preds, input_size=input_size, conf_thresh=low_thresh, nms_thresh=0.45)[0]

        all_boxes = det["boxes_xyxy"]
        all_scores = det["scores"]
        all_labels = det["labels"]

        # Exclude full-frame cattle_face (cls=1) or degenerate >75% frame boxes and tiny <28px patches
        bw_lb = all_boxes[:, 2] - all_boxes[:, 0]
        bh_lb = all_boxes[:, 3] - all_boxes[:, 1]
        img_area_lb = max(float(orig_w * scale * orig_h * scale), 1.0)
        area_frac = (bw_lb * bh_lb) / img_area_lb
        valid_geom = (bw_lb >= 28.0) & (bh_lb >= 28.0) & (area_frac <= 0.75)

        # Tier 1: exact target species face >= min_conf
        t1 = valid_geom & (all_labels == target_cls) & (all_scores >= min_conf)
        # Tier 2: small-ruminant face {sheep_face=2, goat_face=3} >= min_conf (never cls=1 cattle_face)
        any_sr_face = (all_labels == 2) | (all_labels == 3)
        t2 = valid_geom & any_sr_face & (all_scores >= min_conf)
        # Tier 3: small-ruminant face >= 0.30
        t3 = valid_geom & any_sr_face & (all_scores >= low_thresh)

        if t1.any():
            sel_boxes, sel_scores = all_boxes[t1], all_scores[t1]
            stats["strict_target"] += 1
        elif t2.any():
            sel_boxes, sel_scores = all_boxes[t2], all_scores[t2]
            stats["fallback_other_face"] += 1
        elif t3.any():
            sel_boxes, sel_scores = all_boxes[t3], all_scores[t3]
            stats["fallback_low_conf_face"] += 1
        else:
            sel_boxes, sel_scores = None, None

        if sel_boxes is not None:
            best_idx = int(torch.argmax(sel_scores).item())
            bx1, by1, bx2, by2 = sel_boxes[best_idx].cpu().tolist()

            # Map from letterboxed 416x416 back to original image coordinates
            ox1 = (bx1 - pad_x) / scale
            oy1 = (by1 - pad_y) / scale
            ox2 = (bx2 - pad_x) / scale
            oy2 = (by2 - pad_y) / scale

            bw = ox2 - ox1
            bh = oy2 - oy1
            ox1 = max(0, int(round(ox1 - bw * margin_ratio)))
            oy1 = max(0, int(round(oy1 - bh * margin_ratio)))
            ox2 = min(orig_w, int(round(ox2 + bw * margin_ratio)))
            oy2 = min(orig_h, int(round(oy2 + bh * margin_ratio)))
        else:
            # Tier 4: centered head-region fallback (excludes handler torso at top and feet at bottom)
            ox1 = int(round(orig_w * 0.18))
            ox2 = int(round(orig_w * 0.82))
            oy1 = int(round(orig_h * 0.18))
            oy2 = int(round(orig_h * 0.78))
            stats["fallback_center_crop"] += 1

        if ox2 <= ox1 or oy2 <= oy1:
            stats["rejected_invalid_box"] += 1
            continue

        roi_rgb = rgb[oy1:oy2, ox1:ox2].copy()

        # Mask any ear tags inside the cropped face ROI
        tag_mask = det["labels"] == EAR_TAG_CLS
        if tag_mask.any():
            ear_boxes_local: List[Tuple[float, float, float, float]] = []
            for tb in det["boxes_xyxy"][tag_mask].cpu().tolist():
                tx1 = (tb[0] - pad_x) / scale - ox1
                ty1 = (tb[1] - pad_y) / scale - oy1
                tx2 = (tb[2] - pad_x) / scale - ox1
                ty2 = (tb[3] - pad_y) / scale - oy1
                if tx2 > 0 and ty2 > 0 and tx1 < (ox2 - ox1) and ty1 < (oy2 - oy1):
                    ear_boxes_local.append((tx1, ty1, tx2, ty2))
            if ear_boxes_local:
                roi_rgb = mask_ear_tags(roi_rgb, ear_boxes_local)
                stats["ear_tags_masked"] += len(ear_boxes_local)

        ok, q_info = passes_quality_gate(roi_rgb, spec)
        if not ok:
            if not q_info.get("size_ok", True):
                stats["rejected_too_small"] += 1
            elif not q_info.get("sharpness_ok", True):
                stats["rejected_blurry_laplacian"] += 1
            else:
                stats["rejected_quality_gate"] += 1
            continue

        save_dir = out_img_root / species / row["split"] / row["animal_id"]
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"{img_path.stem}_crop.jpg"
        cv2.imwrite(str(save_path), cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        new_row = dict(row)
        try:
            new_row["image_path"] = save_path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            new_row["image_path"] = str(save_path)
        new_row["width"] = str(roi_rgb.shape[1])
        new_row["height"] = str(roi_rgb.shape[0])
        new_row["needs_detector_crop"] = "False"
        new_row["md5"] = _md5_file(save_path)
        kept_rows.append(new_row)
        stats["kept"] += 1

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "species",
        "animal_id",
        "split",
        "role",
        "image_path",
        "width",
        "height",
        "color_mode",
        "needs_detector_crop",
        "md5",
    ]
    with out_manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)

    return {
        "species": species,
        "input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "stats": dict(stats),
        "out_manifest": str(out_manifest_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Crop sheep_face and goat_face ROIs with YOLOX-Nano.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=AI_PIPELINE_DIR / "data" / "splits",
    )
    parser.add_argument(
        "--out-splits-dir",
        type=Path,
        default=None,
        help="Optional separate output directory for cropped manifests (defaults to --splits-dir).",
    )
    parser.add_argument(
        "--out-img-root",
        type=Path,
        default=AI_PIPELINE_DIR / "data" / "processed" / "cropped_faces",
    )
    parser.add_argument("--species", choices=["sheep_face", "goat_face", "both"], default="both")
    parser.add_argument("--min-conf", type=float, default=0.75)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional cap for smoke testing.")
    args = parser.parse_args()

    out_splits_dir = args.out_splits_dir or args.splits_dir
    spec = PreprocessSpec.from_json()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = YOLOXNano(
        num_classes=int(ckpt.get("num_classes", 5)),
        input_size=int(ckpt.get("input_size", 416)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    targets = ["sheep_face", "goat_face"] if args.species == "both" else [args.species]
    reports = []
    for sp in targets:
        in_manifest = args.splits_dir / f"{sp}_manifest.csv"
        out_manifest = out_splits_dir / f"{sp}_cropped_manifest.csv"
        rep = crop_manifest(
            model=model,
            device=device,
            spec=spec,
            manifest_path=in_manifest,
            species=sp,
            out_img_root=args.out_img_root,
            out_manifest_path=out_manifest,
            min_conf=args.min_conf,
            max_rows=args.max_rows,
        )
        reports.append(rep)
        print(f"[{sp}] kept {rep['kept_rows']}/{rep['input_rows']} -> {rep['stats']}")

    report_path = args.out_img_root / "crop_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
