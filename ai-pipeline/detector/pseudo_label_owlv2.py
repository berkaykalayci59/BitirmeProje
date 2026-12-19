"""Teacher-Student pseudo-labeling for small-ruminant TRAIN portraits using Apache 2.0 OWLv2.

Generates bounding boxes strictly for `split == "train"` rows of:
  - mendeley_sheep_id -> class 2 (sheep_face)
  - mendeley_goat_id  -> class 3 (goat_face)

Safeguards:
  1. Zero val/test leakage: strictly skips any non-train row and cross-checks MD5 against
     existing `yolo_5cls/{val,test}` images.
  2. Geometry filter: rejects full-frame body boxes (>65% area), tiny patches (<2% area),
     and extreme aspect ratios (outside [0.40, 2.50]).
  3. Idempotent: removes previous `pseudo_mendeley_*` files in train before writing.
  4. Auditability: emits `pseudo_label_report.json` and a 24-tile `pseudo_label_check.jpg` montage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_PIPELINE_DIR = REPO_ROOT / "ai-pipeline"

SPECIES_CONFIG = {
    "sheep_face": {
        "class_id": 2,
        "manifest": AI_PIPELINE_DIR / "data" / "splits" / "sheep_face_manifest.csv",
        "source_filter": "mendeley_sheep_id",
        "prompts": ["sheep face", "sheep head"],
        "prefix": "pseudo_mendeley_sheep",
    },
    "goat_face": {
        "class_id": 3,
        "manifest": AI_PIPELINE_DIR / "data" / "splits" / "goat_face_manifest.csv",
        "source_filter": "mendeley_goat_id",
        "prompts": ["goat face", "goat head"],
        "prefix": "pseudo_mendeley_goat",
    },
}


def _md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _collect_existing_md5s(img_dir: Path) -> Set[str]:
    hashes: Set[str] = set()
    if not img_dir.exists():
        return hashes
    for p in img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            hashes.add(_md5_file(p))
    return hashes


def _cleanup_old_pseudo_files(yolo_dir: Path, prefixes: Sequence[str]) -> int:
    removed = 0
    for sub in ("images/train", "labels/train"):
        d = yolo_dir / sub
        if not d.exists():
            continue
        for pref in prefixes:
            for p in d.glob(f"{pref}_*"):
                if p.is_file():
                    p.unlink()
                    removed += 1
    return removed


def select_best_face_box(
    boxes_xyxy: Sequence[Sequence[float]],
    scores: Sequence[float],
    img_w: int,
    img_h: int,
    score_thresh: float = 0.12,
    min_area_frac: float = 0.02,
    max_area_frac: float = 0.65,
    min_aspect: float = 0.40,
    max_aspect: float = 2.50,
) -> Tuple[Tuple[float, float, float, float], float] | None:
    """Returns highest-scoring geometrically valid (cx, cy, w, h) normalized box, or None."""
    img_area = max(float(img_w * img_h), 1.0)
    best: Tuple[Tuple[float, float, float, float], float] | None = None
    best_score = -1.0

    for box, score in zip(boxes_xyxy, scores):
        sc = float(score)
        if sc < score_thresh:
            continue
        x1 = max(0.0, min(float(img_w), float(box[0])))
        y1 = max(0.0, min(float(img_h), float(box[1])))
        x2 = max(0.0, min(float(img_w), float(box[2])))
        y2 = max(0.0, min(float(img_h), float(box[3])))
        bw, bh = x2 - x1, y2 - y1
        if bw < 20.0 or bh < 20.0:
            continue
        area_frac = (bw * bh) / img_area
        if not (min_area_frac <= area_frac <= max_area_frac):
            continue
        aspect = bw / max(bh, 1e-6)
        if not (min_aspect <= aspect <= max_aspect):
            continue
        if sc > best_score:
            best_score = sc
            ncx = ((x1 + x2) * 0.5) / img_w
            ncy = ((y1 + y2) * 0.5) / img_h
            nw = bw / img_w
            nh = bh / img_h
            best = ((ncx, ncy, nw, nh), sc)
    return best


def _resize_max_dim(bgr: np.ndarray, max_dim: int) -> np.ndarray:
    if max_dim <= 0:
        return bgr
    h, w = bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_dim:
        return bgr
    scale = max_dim / float(long_edge)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _post_process_owlv2(processor, outputs, target_sizes, threshold: float):
    if hasattr(processor, "post_process_grounded_object_detection"):
        return processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )
    return processor.post_process_object_detection(
        outputs=outputs,
        threshold=threshold,
        target_sizes=target_sizes,
    )


def _save_montage(tiles: List[np.ndarray], out_path: Path, cols: int = 6) -> None:
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0].shape[:2]
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((th, tw, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[i * cols : (i + 1) * cols]) for i in range(rows)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate OWLv2 pseudo-labels for small-ruminant train portraits.")
    parser.add_argument("--yolo-dir", type=Path, default=AI_PIPELINE_DIR / "data" / "processed" / "yolo_5cls")
    parser.add_argument("--out-dir", type=Path, default=AI_PIPELINE_DIR / "export" / "pseudo_labels")
    parser.add_argument("--model-id", type=str, default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--score-thresh", type=float, default=0.12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-dim", type=int, default=800)
    parser.add_argument("--include-billah", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-species", type=int, default=0, help="0=all train rows, >0=cap for smoke test.")
    parser.add_argument("--backup-zip", type=Path, default=None, help="Optional lightweight zip path for Drive backup.")
    args = parser.parse_args()

    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading OWLv2 teacher model: {args.model_id} on {device}")
    processor = Owlv2Processor.from_pretrained(args.model_id)
    model = Owlv2ForObjectDetection.from_pretrained(args.model_id).to(device)
    model.eval()

    img_train_dir = args.yolo_dir / "images" / "train"
    lbl_train_dir = args.yolo_dir / "labels" / "train"
    img_train_dir.mkdir(parents=True, exist_ok=True)
    lbl_train_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Anti-leakage: MD5 hashes of existing val/test splits MUST NOT enter train
    blocked_md5 = _collect_existing_md5s(args.yolo_dir / "images" / "val") | _collect_existing_md5s(
        args.yolo_dir / "images" / "test"
    )
    print(f"Loaded {len(blocked_md5)} val/test MD5 hashes for leakage protection.")

    removed = _cleanup_old_pseudo_files(args.yolo_dir, [cfg["prefix"] for cfg in SPECIES_CONFIG.values()])
    if removed:
        print(f"Cleaned {removed} previous pseudo_mendeley_* files.")

    report: Dict[str, object] = {
        "model_id": args.model_id,
        "score_thresh": args.score_thresh,
        "blocked_val_test_md5": len(blocked_md5),
        "species": {},
    }
    montage_tiles: List[np.ndarray] = []
    created_label_paths: List[Path] = []

    for sp_name, cfg in SPECIES_CONFIG.items():
        manifest_path: Path = cfg["manifest"]
        cls_id: int = int(cfg["class_id"])
        prompts: List[str] = list(cfg["prompts"])
        prefix: str = str(cfg["prefix"])
        source_filter: str = str(cfg["source_filter"])

        rows: List[Dict[str, str]] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("split") != "train":
                    continue
                if sp_name == "goat_face" and not args.include_billah and source_filter not in r["image_path"]:
                    continue
                if sp_name == "sheep_face" and source_filter not in r["image_path"]:
                    continue
                rows.append(r)

        if args.max_per_species > 0:
            rows = rows[: args.max_per_species]

        stats: Counter[str] = Counter()
        sp_tiles: List[np.ndarray] = []
        valid_scores: List[float] = []

        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            batch_imgs: List[Image.Image] = []
            batch_bgrs: List[np.ndarray] = []
            batch_meta: List[Tuple[Dict[str, str], Path, str]] = []

            for r in batch_rows:
                p = REPO_ROOT / r["image_path"]
                if not p.exists():
                    stats["missing_file"] += 1
                    continue
                md5 = _md5_file(p)
                if md5 in blocked_md5:
                    stats["skipped_val_test_leakage"] += 1
                    continue
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    stats["unreadable"] += 1
                    continue
                bgr = _resize_max_dim(bgr, args.max_dim)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                batch_bgrs.append(bgr)
                batch_imgs.append(Image.fromarray(rgb))
                batch_meta.append((r, p, md5))

            if not batch_imgs:
                continue

            inputs = processor(
                text=[prompts] * len(batch_imgs),
                images=batch_imgs,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = model(**inputs)
                else:
                    outputs = model(**inputs)

            target_sizes = torch.tensor([[im.height, im.width] for im in batch_imgs], device=device)
            results = _post_process_owlv2(processor, outputs, target_sizes=target_sizes, threshold=args.score_thresh)

            for (r, p, md5), bgr, res in zip(batch_meta, batch_bgrs, results):
                h, w = bgr.shape[:2]
                boxes = res["boxes"].detach().cpu().tolist()
                scores = res["scores"].detach().cpu().tolist()
                sel = select_best_face_box(boxes, scores, w, h, score_thresh=args.score_thresh)
                if sel is None:
                    stats["rejected_no_valid_box"] += 1
                    continue

                (ncx, ncy, nw, nh), best_sc = sel
                out_stem = f"{prefix}_{r['animal_id']}_{p.stem}_{md5[:6]}"
                out_img = img_train_dir / f"{out_stem}.jpg"
                out_lbl = lbl_train_dir / f"{out_stem}.txt"

                cv2.imwrite(str(out_img), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                out_lbl.write_text(f"{cls_id} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")
                created_label_paths.append(out_lbl)
                valid_scores.append(best_sc)
                stats["accepted"] += 1

                if len(sp_tiles) < 12 or rng.random() < 0.03:
                    vis = cv2.resize(bgr, (220, 220))
                    vx1 = int(round((ncx - nw * 0.5) * 220))
                    vy1 = int(round((ncy - nh * 0.5) * 220))
                    vx2 = int(round((ncx + nw * 0.5) * 220))
                    vy2 = int(round((ncy + nh * 0.5) * 220))
                    cv2.rectangle(vis, (vx1, vy1), (vx2, vy2), (0, 255, 0), 2)
                    label_tag = "S" if cls_id == 2 else "G"
                    cv2.putText(vis, f"{label_tag} s={best_sc:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    if len(sp_tiles) < 12:
                        sp_tiles.append(vis)
                    else:
                        sp_tiles[rng.randrange(12)] = vis

            done = min(start + args.batch_size, len(rows))
            if done % 200 == 0 or done == len(rows):
                print(f"[{sp_name}] {done}/{len(rows)} | accepted={stats['accepted']} rejected={stats['rejected_no_valid_box']}")

        mean_sc = round(float(np.mean(valid_scores)), 4) if valid_scores else 0.0
        min_sc = round(float(np.min(valid_scores)), 4) if valid_scores else 0.0
        report["species"][sp_name] = {
            "total_train_candidates": len(rows),
            "stats": dict(stats),
            "acceptance_rate": round(stats["accepted"] / max(len(rows), 1), 4),
            "score_mean": mean_sc,
            "score_min": min_sc,
        }
        montage_tiles.extend(sp_tiles)

    report_path = args.out_dir / "pseudo_label_report.json"
    montage_path = args.out_dir / "pseudo_label_check.jpg"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_montage(montage_tiles, montage_path, cols=6)
    print(f"Wrote {report_path} and {montage_path}")
    print(json.dumps(report, indent=2))

    if args.backup_zip is not None:
        args.backup_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.backup_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(report_path, arcname=report_path.name)
            if montage_path.exists():
                zf.write(montage_path, arcname=montage_path.name)
            for lp in created_label_paths:
                zf.write(lp, arcname=f"labels/{lp.name}")
        size_mb = args.backup_zip.stat().st_size / (1024 * 1024)
        print(f"Saved lightweight pseudo-label backup: {args.backup_zip} ({size_mb:.2f} MB, {len(created_label_paths)} labels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
