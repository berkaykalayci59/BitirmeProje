"""Train Apache 2.0 YOLOX-Nano on the unified 5-class livestock detection dataset."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

AI_PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_PIPELINE_DIR))

from detector.dataset import YOLODetectionDataset, yolo_collate_fn
from detector.model import (
    UNIFIED_CLASSES,
    YOLOXLoss,
    YOLOXNano,
    box_iou_xyxy,
    postprocess_detections,
)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_detector(
    model: YOLOXNano,
    criterion: YOLOXLoss,
    loader: DataLoader,
    device: torch.device,
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.25,
    max_batches: int = 0,
) -> Dict[str, object]:
    model.eval()
    val_loss = 0.0
    n_batches = 0

    num_classes = len(UNIFIED_CLASSES)
    gt_counts = [0] * num_classes
    det_records: List[List[Tuple[float, int]]] = [[] for _ in range(num_classes)]  # (score, is_tp)

    for imgs, targets in loader:
        imgs = imgs.to(device)
        dev_targets = [(b.to(device), l.to(device)) for b, l in targets]
        raw_preds = model(imgs)
        loss, _ = criterion(raw_preds, dev_targets)
        val_loss += float(loss.item())
        n_batches += 1

        preds = postprocess_detections(raw_preds, input_size=model.input_size, conf_thresh=conf_thresh, nms_thresh=0.45)
        for pred, (gt_boxes, gt_labels) in zip(preds, dev_targets):
            for c in range(num_classes):
                gt_c_mask = gt_labels == c
                gt_c_boxes = gt_boxes[gt_c_mask]
                gt_counts[c] += int(gt_c_boxes.shape[0])

                p_c_mask = pred["labels"] == c
                p_c_boxes = pred["boxes_xyxy"][p_c_mask]
                p_c_scores = pred["scores"][p_c_mask]
                if p_c_boxes.shape[0] == 0:
                    continue

                order = p_c_scores.argsort(descending=True)
                matched = set()
                for idx in order.tolist():
                    score = float(p_c_scores[idx].item())
                    if gt_c_boxes.shape[0] == 0:
                        det_records[c].append((score, 0))
                        continue
                    ious = box_iou_xyxy(p_c_boxes[idx : idx + 1], gt_c_boxes)[0]
                    best_iou, best_gt = torch.max(ious, dim=0)
                    gt_i = int(best_gt.item())
                    if float(best_iou.item()) >= iou_thresh and gt_i not in matched:
                        matched.add(gt_i)
                        det_records[c].append((score, 1))
                    else:
                        det_records[c].append((score, 0))

        if max_batches > 0 and n_batches >= max_batches:
            break

    per_class_ap: Dict[str, float] = {}
    valid_aps: List[float] = []
    for c, name in enumerate(UNIFIED_CLASSES):
        n_gt = gt_counts[c]
        recs = sorted(det_records[c], key=lambda x: x[0], reverse=True)
        if n_gt == 0 or not recs:
            per_class_ap[name] = 0.0
            if n_gt > 0:
                valid_aps.append(0.0)
            continue
        tps = np.array([r[1] for r in recs], dtype=np.float32)
        fps = 1.0 - tps
        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)
        recalls = tp_cum / float(n_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        ap = compute_ap(recalls, precisions)
        per_class_ap[name] = round(ap, 4)
        valid_aps.append(ap)

    map50 = float(np.mean(valid_aps)) if valid_aps else 0.0
    return {
        "val_loss": round(val_loss / max(n_batches, 1), 4),
        "mAP50": round(map50, 4),
        "per_class_AP50": per_class_ap,
        "gt_counts": {UNIFIED_CLASSES[c]: gt_counts[c] for c in range(num_classes)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOX-Nano 5-class detector.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=AI_PIPELINE_DIR / "data" / "processed" / "yolo_5cls",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=AI_PIPELINE_DIR / "export" / "detector",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--input-size", type=int, default=416)
    parser.add_argument("--init-weights", type=Path, default=None, help="Optional checkpoint path for fine-tuning.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=(0 if os.name == "nt" else 2),
        help="DataLoader worker count (Linux/Colab default 2 speeds up training).",
    )
    parser.add_argument("--no-oversample", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke-test cap per epoch.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = YOLODetectionDataset(args.data_dir, split="train", input_size=args.input_size, augment=True, seed=args.seed)
    val_ds = YOLODetectionDataset(args.data_dir, split="val", input_size=args.input_size, augment=False, seed=args.seed)

    pin_mem = torch.cuda.is_available()
    if args.no_oversample:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=yolo_collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )
    else:
        weights = train_ds.compute_sample_weights(power=0.5, max_weight=5.0)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=yolo_collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=yolo_collate_fn,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = YOLOXNano(num_classes=len(UNIFIED_CLASSES), input_size=args.input_size).to(device)
    if args.init_weights and args.init_weights.exists():
        state = torch.load(args.init_weights, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state"] if "model_state" in state else state)
        print(f"Loaded init weights for fine-tuning: {args.init_weights}")
    criterion = YOLOXLoss(num_classes=len(UNIFIED_CLASSES), input_size=args.input_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"YOLOX-Nano params: {n_params:,} | device: {device} | train: {len(train_ds)} | val: {len(val_ds)}")
    print(f"Train class box counts: {dict(sorted(train_ds.class_counts.items()))} | oversample={not args.no_oversample}")

    best_score = -1.0
    best_loss = float("inf")
    history: List[Dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        steps = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            dev_targets = [(b.to(device), l.to(device)) for b, l in targets]

            optimizer.zero_grad()
            raw_preds = model(imgs)
            loss, _ = criterion(raw_preds, dev_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1
            if args.max_steps > 0 and steps >= args.max_steps:
                break

        scheduler.step()
        train_loss = running_loss / max(steps, 1)

        max_val_batches = 2 if args.max_steps > 0 else 0
        val_metrics = evaluate_detector(model, criterion, val_loader, device, max_batches=max_val_batches)
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            **val_metrics,
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "sec": round(elapsed, 2),
        }
        history.append(row)
        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} mAP50={row['mAP50']:.4f} "
            f"AP={row['per_class_AP50']} ({elapsed:.1f}s)"
        )

        ckpt = {
            "model_state": model.state_dict(),
            "num_classes": len(UNIFIED_CLASSES),
            "classes": list(UNIFIED_CLASSES),
            "input_size": args.input_size,
            "epoch": epoch,
            "metrics": row,
        }
        torch.save(ckpt, args.out_dir / "yolox_nano_5cls_last.pt")

        is_better = (row["mAP50"] > best_score) or (
            row["mAP50"] == best_score and row["val_loss"] < best_loss
        )
        if is_better:
            best_score = float(row["mAP50"])
            best_loss = float(row["val_loss"])
            torch.save(ckpt, args.out_dir / "yolox_nano_5cls_best.pt")

    (args.out_dir / "train_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint -> {args.out_dir / 'yolox_nano_5cls_best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
