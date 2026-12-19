#!/usr/bin/env bash
set -euo pipefail

# End-to-End GPU Pipeline (Google Colab T4 / EVREN / RTX 3050)
# Usage: bash ai-pipeline/run_gpu_pipeline.sh [PYTHON_BIN]

PY="${1:-python3}"
BACKUP_DIR="${BACKUP_DIR:-}"

backup_to_drive() {
  local subdir="$1"
  shift
  if [[ -n "$BACKUP_DIR" ]]; then
    mkdir -p "$BACKUP_DIR/$subdir"
    for f in "$@"; do
      [[ -e "$f" ]] && cp -f "$f" "$BACKUP_DIR/$subdir/" || true
    done
    echo "Backed up $# item(s) to $BACKUP_DIR/$subdir/"
  fi
}

if [[ "${RUN_OWLV2_PSEUDO:-0}" == "1" ]]; then
  echo "=== [Stage 0/4] Teacher-Student OWLv2 Pseudo-Labeling (TRAIN split only) ==="
  PSEUDO_ZIP_ARGS=()
  if [[ -n "$BACKUP_DIR" ]]; then
    mkdir -p "$BACKUP_DIR/pseudo_labels"
    PSEUDO_ZIP_ARGS=(--backup-zip "$BACKUP_DIR/pseudo_labels/pseudo_mendeley_owlv2.zip")
  fi
  "$PY" ai-pipeline/detector/pseudo_label_owlv2.py \
    --yolo-dir ai-pipeline/data/processed/yolo_5cls \
    --out-dir ai-pipeline/export/pseudo_labels \
    --score-thresh "${OWLV2_SCORE_THRESH:-0.12}" \
    "${PSEUDO_ZIP_ARGS[@]}"
  backup_to_drive "pseudo_labels" ai-pipeline/export/pseudo_labels/pseudo_label_report.json ai-pipeline/export/pseudo_labels/pseudo_label_check.jpg
fi

DETECTOR_RETRAINED=0
echo "=== [Stage 1/4] YOLOX-Nano 5-Class Training + INT8 Export ==="
if [[ "${SKIP_DETECTOR_TRAIN:-0}" != "1" ]] || [[ ! -f "ai-pipeline/export/detector/yolox_nano_5cls_best.pt" ]]; then
  DET_INIT_ARGS=()
  if [[ -n "${DETECTOR_INIT_WEIGHTS:-}" ]] && [[ -f "${DETECTOR_INIT_WEIGHTS}" ]]; then
    DET_INIT_ARGS=(--init-weights "${DETECTOR_INIT_WEIGHTS}")
    echo "Fine-tuning YOLOX-Nano from: ${DETECTOR_INIT_WEIGHTS}"
  fi
  "$PY" ai-pipeline/detector/train.py \
    --data-dir ai-pipeline/data/processed/yolo_5cls \
    --out-dir ai-pipeline/export/detector \
    --epochs "${DETECTOR_EPOCHS:-60}" \
    --batch-size "${DETECTOR_BATCH_SIZE:-16}" \
    --lr "${DETECTOR_LR:-1e-3}" \
    "${DET_INIT_ARGS[@]}"
  DETECTOR_RETRAINED=1
else
  echo "Skipping detector/train.py (using existing yolox_nano_5cls_best.pt)"
fi

if [[ "$DETECTOR_RETRAINED" == "0" ]] && [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/detector/yolox_nano_5cls_int8.tflite" ]]; then
  echo "Skipping detector/export_tflite.py (existing yolox_nano_5cls_int8.tflite found)"
else
  "$PY" ai-pipeline/detector/export_tflite.py \
    --checkpoint ai-pipeline/export/detector/yolox_nano_5cls_best.pt \
    --data-dir ai-pipeline/data/processed/yolo_5cls \
    --out-dir ai-pipeline/export/detector \
    --min-cosine 0.98
fi
backup_to_drive "checkpoints" ai-pipeline/export/detector/yolox_nano_5cls_best.pt ai-pipeline/export/detector/yolox_nano_5cls_last.pt ai-pipeline/export/detector/yolox_nano_5cls_int8.tflite

echo "=== [Stage 2/4] Cropping Sheep & Goat Face ROIs (YOLOX-Nano + Quality Gate) ==="
if [[ "$DETECTOR_RETRAINED" == "0" ]] && [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/data/splits/sheep_face_cropped_manifest.csv" ]] && [[ -f "ai-pipeline/data/splits/goat_face_cropped_manifest.csv" ]]; then
  echo "Skipping crop_small_ruminants.py (cropped manifests already exist)"
else
  "$PY" ai-pipeline/detector/crop_small_ruminants.py \
    --checkpoint ai-pipeline/export/detector/yolox_nano_5cls_best.pt \
    --splits-dir ai-pipeline/data/splits \
    --out-img-root ai-pipeline/data/processed/cropped_faces \
    --species both \
    --min-conf 0.55
fi

echo "=== [Stage 3/4] Training 4x MobileFaceNet + CurricularFace & INT8 Export ==="
# 3a. Cattle Muzzle (cropped, HorizontalFlip=False)
if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_cattle_muzzle_best.pt" ]]; then
  echo "Skipping cattle_muzzle train (existing mfn_cattle_muzzle_best.pt found)"
else
  "$PY" ai-pipeline/embedder/train.py \
    --species cattle_muzzle \
    --manifest ai-pipeline/data/splits/cattle_muzzle_manifest.csv \
    --out-dir ai-pipeline/export/embedder \
    --epochs 45 --batch-size 32 --lr 1e-3
fi

if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_cattle_muzzle_int8.tflite" ]]; then
  echo "Skipping cattle_muzzle export (existing mfn_cattle_muzzle_int8.tflite found)"
else
  "$PY" ai-pipeline/embedder/export_tflite.py \
    --checkpoint ai-pipeline/export/embedder/mfn_cattle_muzzle_best.pt \
    --manifest ai-pipeline/data/splits/cattle_muzzle_manifest.csv \
    --species cattle_muzzle \
    --out-dir ai-pipeline/export/embedder \
    --min-cosine 0.995
fi
backup_to_drive "checkpoints" ai-pipeline/export/embedder/mfn_cattle_muzzle_best.pt ai-pipeline/export/embedder/mfn_cattle_muzzle_int8.tflite

# 3b. Cattle Face (cropped, HorizontalFlip=False)
if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_cattle_face_best.pt" ]]; then
  echo "Skipping cattle_face train (existing mfn_cattle_face_best.pt found)"
else
  "$PY" ai-pipeline/embedder/train.py \
    --species cattle_face \
    --manifest ai-pipeline/data/splits/cattle_face_manifest.csv \
    --out-dir ai-pipeline/export/embedder \
    --epochs 45 --batch-size 32 --lr 1e-3
fi

if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_cattle_face_int8.tflite" ]]; then
  echo "Skipping cattle_face export (existing mfn_cattle_face_int8.tflite found)"
else
  "$PY" ai-pipeline/embedder/export_tflite.py \
    --checkpoint ai-pipeline/export/embedder/mfn_cattle_face_best.pt \
    --manifest ai-pipeline/data/splits/cattle_face_manifest.csv \
    --species cattle_face \
    --out-dir ai-pipeline/export/embedder \
    --min-cosine 0.995
fi
backup_to_drive "checkpoints" ai-pipeline/export/embedder/mfn_cattle_face_best.pt ai-pipeline/export/embedder/mfn_cattle_face_int8.tflite

# 3c. Sheep Face (ROI-cropped, ImageNet-pretrained MobileNetV2, HorizontalFlip=True)
if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_sheep_face_best.pt" ]]; then
  echo "Skipping sheep_face train (existing mfn_sheep_face_best.pt found)"
else
  "$PY" ai-pipeline/embedder/train.py \
    --species sheep_face \
    --manifest ai-pipeline/data/splits/sheep_face_cropped_manifest.csv \
    --out-dir ai-pipeline/export/embedder \
    --backbone "${SR_BACKBONE:-mobilenet_v2}" \
    --margin "${SR_MARGIN:-0.35}" \
    --scale "${SR_SCALE:-32.0}" \
    --backbone-lr-mult "${SR_BACKBONE_LR_MULT:-0.3}" \
    --epochs "${SR_EPOCHS:-45}" --batch-size 32 --lr "${SR_SHEEP_LR:-1e-3}" \
    --init-weights ai-pipeline/export/embedder/mfn_cattle_face_best.pt
fi

if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_sheep_face_int8.tflite" ]]; then
  echo "Skipping sheep_face export (existing mfn_sheep_face_int8.tflite found)"
else
  "$PY" ai-pipeline/embedder/export_tflite.py \
    --checkpoint ai-pipeline/export/embedder/mfn_sheep_face_best.pt \
    --manifest ai-pipeline/data/splits/sheep_face_cropped_manifest.csv \
    --species sheep_face \
    --out-dir ai-pipeline/export/embedder \
    --min-cosine 0.995
fi
backup_to_drive "checkpoints" ai-pipeline/export/embedder/mfn_sheep_face_best.pt ai-pipeline/export/embedder/mfn_sheep_face_int8.tflite

# 3d. Goat Face (ROI-cropped, Sheep -> Goat transfer learning, ID-balanced, HorizontalFlip=True)
if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_goat_face_best.pt" ]]; then
  echo "Skipping goat_face train (existing mfn_goat_face_best.pt found)"
else
  "$PY" ai-pipeline/embedder/train.py \
    --species goat_face \
    --manifest ai-pipeline/data/splits/goat_face_cropped_manifest.csv \
    --out-dir ai-pipeline/export/embedder \
    --backbone "${SR_BACKBONE:-mobilenet_v2}" \
    --margin "${SR_MARGIN:-0.35}" \
    --scale "${SR_SCALE:-32.0}" \
    --backbone-lr-mult "${SR_BACKBONE_LR_MULT:-0.3}" \
    --epochs "${SR_EPOCHS:-45}" --batch-size 32 --lr "${SR_GOAT_LR:-7e-4}" \
    --balance-ids \
    --init-weights ai-pipeline/export/embedder/mfn_sheep_face_best.pt
fi

if [[ "${RESUME_EXISTING:-0}" == "1" ]] && [[ -f "ai-pipeline/export/embedder/mfn_goat_face_int8.tflite" ]]; then
  echo "Skipping goat_face export (existing mfn_goat_face_int8.tflite found)"
else
  "$PY" ai-pipeline/embedder/export_tflite.py \
    --checkpoint ai-pipeline/export/embedder/mfn_goat_face_best.pt \
    --manifest ai-pipeline/data/splits/goat_face_cropped_manifest.csv \
    --species goat_face \
    --out-dir ai-pipeline/export/embedder \
    --min-cosine 0.995
fi
backup_to_drive "checkpoints" ai-pipeline/export/embedder/mfn_goat_face_best.pt ai-pipeline/export/embedder/mfn_goat_face_int8.tflite

echo "=== [Stage 4/4] Calibrating Thresholds, Hybrid Fusion & Bundling Release ==="
mkdir -p ai-pipeline/export/release
"$PY" eval/scripts/calibrate_fusion.py \
  --detector-tflite ai-pipeline/export/detector/yolox_nano_5cls_int8.tflite \
  --embedder-dir ai-pipeline/export/embedder \
  --splits-dir ai-pipeline/data/splits \
  --out-dir ai-pipeline/export/release \
  --target-far "${TARGET_FAR:-0.025}"

cp ai-pipeline/export/detector/yolox_nano_5cls_int8.tflite ai-pipeline/export/release/
cp ai-pipeline/export/embedder/mfn_*_int8.tflite ai-pipeline/export/release/
backup_to_drive "release" ai-pipeline/export/release/*

echo "=== ALL DONE! Release files in ai-pipeline/export/release/ ==="
ls -lh ai-pipeline/export/release/
