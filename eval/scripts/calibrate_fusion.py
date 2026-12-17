"""Faz 4: Calibrate Open-Set thresholds & Cattle Muzzle+Face fusion weights using INT8 TFLite models.

Evaluates exported INT8 TFLite models directly via ai_edge_litert on zero-leakage
val/test splits (gallery, probe_known, probe_unknown), optimizes tau on val for
FAR <= target_far (default 3%), evaluates on held-out test, and writes
model_metadata.json matching docs/model_metadata.example.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from ai_edge_litert.interpreter import Interpreter

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_PIPELINE_DIR = REPO_ROOT / "ai-pipeline"
if str(AI_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_PIPELINE_DIR))

from datasets.preprocess import PreprocessSpec, load_rgb_image, preprocess_roi_for_embedder


def load_tflite_runner(model_path: Path) -> Tuple[Interpreter, str]:
    interp = Interpreter(model_path=str(model_path), num_threads=4)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    return interp, in_det["dtype"].__name__


def embed_manifest_split(
    interp: Interpreter,
    manifest_path: Path,
    split: str,
    spec: PreprocessSpec,
) -> Dict[str, List[Tuple[str, str, np.ndarray]]]:
    """Compute L2-normalized 512-d embeddings grouped by role -> list[(animal_id, stem, vec)]."""
    in_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]

    out: Dict[str, List[Tuple[str, str, np.ndarray]]] = defaultdict(list)
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            p = REPO_ROOT / row["image_path"]
            if not p.exists():
                continue
            rgb = load_rgb_image(p)
            nhwc = preprocess_roi_for_embedder(rgb, spec=spec)[None, ...]
            interp.set_tensor(in_idx, nhwc)
            interp.invoke()
            raw = interp.get_tensor(out_idx)[0].astype(np.float32)
            vec = raw / max(float(np.linalg.norm(raw)), 1e-12)
            out[row["role"]].append((row["animal_id"], p.stem, vec))
    return out


def compute_centroids(gallery_items: List[Tuple[str, str, np.ndarray]]) -> Tuple[List[str], np.ndarray]:
    grouped: Dict[str, List[np.ndarray]] = defaultdict(list)
    for aid, _, vec in gallery_items:
        grouped[aid].append(vec)
    ids = sorted(grouped.keys())
    mat = []
    for aid in ids:
        mean_v = np.mean(np.stack(grouped[aid], axis=0), axis=0)
        mean_v = mean_v / max(float(np.linalg.norm(mean_v)), 1e-12)
        mat.append(mean_v)
    return ids, np.stack(mat, axis=0)


def eval_scores(
    known_sims: np.ndarray,
    known_pred_ids: List[str],
    known_true_ids: List[str],
    unknown_sims: np.ndarray,
    tau: float,
) -> Dict[str, float]:
    n_k = len(known_true_ids)
    n_u = len(unknown_sims)
    raw_top1 = sum(1 for p, t in zip(known_pred_ids, known_true_ids) if p == t) / max(n_k, 1)
    accepted_correct = sum(
        1 for p, t, s in zip(known_pred_ids, known_true_ids, known_sims) if s >= tau and p == t
    )
    open_top1 = accepted_correct / max(n_k, 1)
    far = float(np.sum(unknown_sims >= tau)) / max(n_u, 1)
    trr = 1.0 - far
    return {
        "tau": round(float(tau), 4),
        "raw_top1": round(raw_top1, 4),
        "open_top1": round(open_top1, 4),
        "FAR": round(far, 4),
        "TRR": round(trr, 4),
        "n_known": n_k,
        "n_unknown": n_u,
    }


def _calibration_score(m: Dict[str, float], target_far: float, tau: float) -> float:
    """Strongly penalizes FAR > target_far and breaks ties toward safer higher tau."""
    penalty = max(0.0, m["FAR"] - target_far) * 100.0
    return m["open_top1"] + 0.5 * m["TRR"] + 0.01 * tau - penalty


def calibrate_single_modality(
    val_data: Dict[str, List[Tuple[str, str, np.ndarray]]],
    target_far: float = 0.03,
) -> float:
    gal_ids, gal_mat = compute_centroids(val_data["gallery"])
    id_to_idx = {aid: i for i, aid in enumerate(gal_ids)}

    k_sims, k_preds, k_trues = [], [], []
    for aid, _, vec in val_data["probe_known"]:
        sims = gal_mat @ vec
        best_i = int(np.argmax(sims))
        k_sims.append(float(sims[best_i]))
        k_preds.append(gal_ids[best_i])
        k_trues.append(aid)

    u_sims = [float(np.max(gal_mat @ vec)) for _, _, vec in val_data["probe_unknown"]]
    k_sims_arr = np.array(k_sims, dtype=np.float32)
    u_sims_arr = np.array(u_sims, dtype=np.float32)

    best_tau = 0.65
    best_score = -1e9
    for tau in np.linspace(0.30, 0.90, 121):
        m = eval_scores(k_sims_arr, k_preds, k_trues, u_sims_arr, float(tau))
        score = _calibration_score(m, target_far, float(tau))
        if score > best_score:
            best_score = score
            best_tau = float(tau)
    return round(best_tau, 4)


def evaluate_single_with_tau(
    data: Dict[str, List[Tuple[str, str, np.ndarray]]],
    tau: float,
) -> Dict[str, float]:
    gal_ids, gal_mat = compute_centroids(data["gallery"])
    k_sims, k_preds, k_trues = [], [], []
    for aid, _, vec in data["probe_known"]:
        sims = gal_mat @ vec
        best_i = int(np.argmax(sims))
        k_sims.append(float(sims[best_i]))
        k_preds.append(gal_ids[best_i])
        k_trues.append(aid)
    u_sims = [float(np.max(gal_mat @ vec)) for _, _, vec in data["probe_unknown"]]
    return eval_scores(np.array(k_sims), k_preds, k_trues, np.array(u_sims), tau)


def pair_cattle_modalities(
    muzzle_items: List[Tuple[str, str, np.ndarray]],
    face_items: List[Tuple[str, str, np.ndarray]],
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Pair muzzle & face vectors by (animal_id, stem) with per-ID sequential fallback."""
    f_by_key = {(aid, stem): vec for aid, stem, vec in face_items}
    f_by_aid: Dict[str, List[np.ndarray]] = defaultdict(list)
    for aid, _, vec in face_items:
        f_by_aid[aid].append(vec)

    paired: List[Tuple[str, np.ndarray, np.ndarray]] = []
    used_idx: Dict[str, int] = defaultdict(int)
    for aid, stem, m_vec in muzzle_items:
        f_vec = f_by_key.get((aid, stem))
        if f_vec is None and f_by_aid[aid]:
            i = used_idx[aid] % len(f_by_aid[aid])
            f_vec = f_by_aid[aid][i]
            used_idx[aid] += 1
        if f_vec is not None:
            paired.append((aid, m_vec, f_vec))
    return paired


def eval_hybrid_scores(
    gal_ids: List[str],
    m_mat: np.ndarray,
    f_mat: np.ndarray,
    known_pairs: List[Tuple[str, np.ndarray, np.ndarray]],
    unknown_pairs: List[Tuple[str, np.ndarray, np.ndarray]],
    w_muzzle: float,
    tau: float,
) -> Dict[str, float]:
    w_face = 1.0 - w_muzzle
    k_sims, k_preds, k_trues = [], [], []
    for aid, mv, fv in known_pairs:
        sims = w_muzzle * (m_mat @ mv) + w_face * (f_mat @ fv)
        bi = int(np.argmax(sims))
        k_sims.append(float(sims[bi]))
        k_preds.append(gal_ids[bi])
        k_trues.append(aid)

    u_sims = [
        float(np.max(w_muzzle * (m_mat @ mv) + w_face * (f_mat @ fv)))
        for _, mv, fv in unknown_pairs
    ]
    return eval_scores(np.array(k_sims), k_preds, k_trues, np.array(u_sims), tau)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate thresholds, cattle fusion, and emit model_metadata.json.")
    parser.add_argument("--detector-tflite", type=Path, default=AI_PIPELINE_DIR / "export" / "detector" / "yolox_nano_5cls_int8.tflite")
    parser.add_argument("--embedder-dir", type=Path, default=AI_PIPELINE_DIR / "export" / "embedder")
    parser.add_argument("--splits-dir", type=Path, default=AI_PIPELINE_DIR / "data" / "splits")
    parser.add_argument("--out-dir", type=Path, default=AI_PIPELINE_DIR / "export" / "release")
    parser.add_argument("--target-far", type=float, default=0.03)
    args = parser.parse_args()

    spec = PreprocessSpec.from_json()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve manifests (prefer cropped manifests for sheep_face / goat_face)
    manifest_map = {
        "cattle_muzzle": args.splits_dir / "cattle_muzzle_manifest.csv",
        "cattle_face": args.splits_dir / "cattle_face_manifest.csv",
        "sheep_face": (
            args.splits_dir / "sheep_face_cropped_manifest.csv"
            if (args.splits_dir / "sheep_face_cropped_manifest.csv").exists()
            else args.splits_dir / "sheep_face_manifest.csv"
        ),
        "goat_face": (
            args.splits_dir / "goat_face_cropped_manifest.csv"
            if (args.splits_dir / "goat_face_cropped_manifest.csv").exists()
            else args.splits_dir / "goat_face_manifest.csv"
        ),
    }

    det_dtype = "float32"
    if args.detector_tflite.exists():
        _, det_dtype = load_tflite_runner(args.detector_tflite)

    thresholds: Dict[str, float] = {}
    eval_report: Dict[str, object] = {}
    embedder_meta: Dict[str, object] = {}
    cached_embeddings: Dict[str, Dict[str, Dict[str, List[Tuple[str, str, np.ndarray]]]]] = {}

    for sp in ("cattle_muzzle", "cattle_face", "sheep_face", "goat_face"):
        tflite_path = args.embedder_dir / f"mfn_{sp}_int8.tflite"
        if not tflite_path.exists():
            print(f"SKIP {sp}: missing {tflite_path}")
            thresholds[sp] = 0.65
            continue

        interp, in_dtype = load_tflite_runner(tflite_path)
        val_emb = embed_manifest_split(interp, manifest_map[sp], "val", spec)
        test_emb = embed_manifest_split(interp, manifest_map[sp], "test", spec)
        cached_embeddings[sp] = {"val": val_emb, "test": test_emb}

        tau = calibrate_single_modality(val_emb, target_far=args.target_far)
        val_m = evaluate_single_with_tau(val_emb, tau)
        test_m = evaluate_single_with_tau(test_emb, tau)
        thresholds[sp] = tau
        eval_report[sp] = {"val": val_m, "test": test_m}
        embedder_meta[sp] = {
            "filename": tflite_path.name,
            "input_shape": [1, 112, 112, 3],
            "input_dtype": in_dtype,
            "embedding_dim": 512,
            "l2_normalized": True,
            "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 3),
            "version": "v1.0.0",
        }
        print(f"[{sp}] tau={tau:.4f} | TEST open_top1={test_m['open_top1']:.4f} raw_top1={test_m['raw_top1']:.4f} FAR={test_m['FAR']:.4f} TRR={test_m['TRR']:.4f}")

    # Cattle Muzzle + Face Hybrid Fusion calibration
    best_w_muzzle = 0.70
    best_hybrid_tau = 0.65
    if "cattle_muzzle" in cached_embeddings and "cattle_face" in cached_embeddings:
        cm_val = cached_embeddings["cattle_muzzle"]["val"]
        cf_val = cached_embeddings["cattle_face"]["val"]
        m_ids, m_mat = compute_centroids(cm_val["gallery"])
        f_ids, f_mat = compute_centroids(cf_val["gallery"])
        common_ids = sorted(set(m_ids) & set(f_ids))
        m_idx = [m_ids.index(i) for i in common_ids]
        f_idx = [f_ids.index(i) for i in common_ids]
        m_mat_c, f_mat_c = m_mat[m_idx], f_mat[f_idx]

        val_k_pairs = pair_cattle_modalities(cm_val["probe_known"], cf_val["probe_known"])
        val_u_pairs = pair_cattle_modalities(cm_val["probe_unknown"], cf_val["probe_unknown"])

        best_score = -1e9
        for w in np.linspace(0.50, 0.85, 8):
            for tau in np.linspace(0.30, 0.90, 61):
                hm = eval_hybrid_scores(common_ids, m_mat_c, f_mat_c, val_k_pairs, val_u_pairs, float(w), float(tau))
                score = _calibration_score(hm, args.target_far, float(tau))
                if score > best_score:
                    best_score = score
                    best_w_muzzle = round(float(w), 2)
                    best_hybrid_tau = round(float(tau), 4)

        # Evaluate on test
        cm_test = cached_embeddings["cattle_muzzle"]["test"]
        cf_test = cached_embeddings["cattle_face"]["test"]
        tm_ids, tm_mat = compute_centroids(cm_test["gallery"])
        tf_ids, tf_mat = compute_centroids(cf_test["gallery"])
        t_common = sorted(set(tm_ids) & set(tf_ids))
        tm_mat_c = tm_mat[[tm_ids.index(i) for i in t_common]]
        tf_mat_c = tf_mat[[tf_ids.index(i) for i in t_common]]
        test_k_pairs = pair_cattle_modalities(cm_test["probe_known"], cf_test["probe_known"])
        test_u_pairs = pair_cattle_modalities(cm_test["probe_unknown"], cf_test["probe_unknown"])
        hybrid_test_m = eval_hybrid_scores(t_common, tm_mat_c, tf_mat_c, test_k_pairs, test_u_pairs, best_w_muzzle, best_hybrid_tau)
        eval_report["cattle_hybrid"] = {"w_muzzle": best_w_muzzle, "test": hybrid_test_m}
        print(f"[cattle_hybrid w={best_w_muzzle:.2f}] tau={best_hybrid_tau:.4f} | TEST open_top1={hybrid_test_m['open_top1']:.4f} FAR={hybrid_test_m['FAR']:.4f} TRR={hybrid_test_m['TRR']:.4f}")

    thresholds["cattle_hybrid"] = best_hybrid_tau

    metadata = {
        "metadata_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preprocessing_spec_version": "1.0.0",
        "detector": {
            "filename": "yolox_nano_5cls_int8.tflite",
            "license": "Apache-2.0",
            "input_shape": [1, 416, 416, 3],
            "input_dtype": det_dtype,
            "classes": ["cattle_muzzle", "cattle_face", "sheep_face", "goat_face", "ear_tag"],
            "conf_threshold": 0.50,
            "nms_iou_threshold": 0.45,
        },
        "embedders": embedder_meta,
        "matching": {
            "cattle_hybrid_weights": {
                "muzzle": best_w_muzzle,
                "face": round(1.0 - best_w_muzzle, 2),
            },
            "thresholds": thresholds,
        },
    }

    (args.out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (args.out_dir / "eval_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_dir / 'model_metadata.json'} and eval_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
