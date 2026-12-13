"""YOLO 5-class dataset loader with minority-class oversampling and cattle flip protection."""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Ensure ai-pipeline/ is importable
AI_PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_PIPELINE_DIR))

from datasets.preprocess import letterbox_rgb, load_rgb_image

CATTLE_CLASS_IDS = {0, 1}  # cattle_muzzle, cattle_face -> NEVER horizontal-flip


class YOLODetectionDataset(Dataset):
    """Reads YOLO-format images & labels, applies letterbox(416x416, 114), and returns CHW float32 [0,1]."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        input_size: int = 416,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.input_size = input_size
        self.augment = augment
        self.rng = random.Random(seed)

        img_dir = self.data_dir / "images" / split
        lbl_dir = self.data_dir / "labels" / split
        if not img_dir.exists():
            raise FileNotFoundError(f"Missing image directory: {img_dir}")

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.samples: List[Tuple[Path, Path, List[Tuple[int, float, float, float, float]]]] = []
        self.class_counts: Counter[int] = Counter()

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes: List[Tuple[int, float, float, float, float]] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(float(parts[0]))
                    cx, cy, w, h = map(float, parts[1:5])
                    if w > 0.0 and h > 0.0:
                        boxes.append((cls_id, cx, cy, w, h))
                        self.class_counts[cls_id] += 1
            self.samples.append((img_path, lbl_path, boxes))

    def __len__(self) -> int:
        return len(self.samples)

    def compute_sample_weights(self, power: float = 0.75, max_weight: float = 15.0) -> torch.DoubleTensor:
        """Upweight images containing rare classes (e.g., cattle_face, sheep_face)."""
        if not self.class_counts:
            return torch.ones(len(self.samples), dtype=torch.double)
        max_cnt = max(self.class_counts.values())
        cls_weight: Dict[int, float] = {
            c: min((max_cnt / max(cnt, 1)) ** power, max_weight)
            for c, cnt in self.class_counts.items()
        }
        weights: List[float] = []
        for _, _, boxes in self.samples:
            if not boxes:
                weights.append(1.0)
            else:
                # Use max rare-class weight present in this image
                w = max(cls_weight.get(b[0], 1.0) for b in boxes)
                weights.append(w)
        return torch.tensor(weights, dtype=torch.double)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        img_path, _, raw_boxes = self.samples[idx]
        img_rgb = load_rgb_image(img_path)
        orig_h, orig_w = img_rgb.shape[:2]

        # Letterbox to 416x416 with pad=114
        lb_rgb, scale, pad_x, pad_y = letterbox_rgb(
            img_rgb, target_size=(self.input_size, self.input_size), pad_value=114
        )

        # Convert normalized YOLO [cx, cy, w, h] -> letterboxed [x1, y1, x2, y2]
        boxes_xyxy: List[List[float]] = []
        labels: List[int] = []
        has_cattle = False
        for cls_id, ncx, ncy, nw, nh in raw_boxes:
            if cls_id in CATTLE_CLASS_IDS:
                has_cattle = True
            cx = ncx * orig_w * scale + pad_x
            cy = ncy * orig_h * scale + pad_y
            bw = nw * orig_w * scale
            bh = nh * orig_h * scale
            x1 = max(0.0, cx - bw * 0.5)
            y1 = max(0.0, cy - bh * 0.5)
            x2 = min(float(self.input_size), cx + bw * 0.5)
            y2 = min(float(self.input_size), cy + bh * 0.5)
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                boxes_xyxy.append([x1, y1, x2, y2])
                labels.append(cls_id)

        if self.augment:
            # Strict rule: NEVER horizontal-flip cattle_muzzle or cattle_face
            if not has_cattle and self.rng.random() < 0.5:
                lb_rgb = np.ascontiguousarray(lb_rgb[:, ::-1, :])
                for b in boxes_xyxy:
                    old_x1, old_x2 = b[0], b[2]
                    b[0] = float(self.input_size) - old_x2
                    b[2] = float(self.input_size) - old_x1

            # Mild brightness/contrast jitter (+/-15%)
            if self.rng.random() < 0.5:
                alpha = self.rng.uniform(0.85, 1.15)
                beta = self.rng.uniform(-12.0, 12.0)
                lb_rgb = np.clip(lb_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Keep [0, 255] float32 CHW to match standard YOLOX & mobile inference_service.dart
        img_tensor = torch.from_numpy(lb_rgb.astype(np.float32)).permute(2, 0, 1).contiguous()
        if boxes_xyxy:
            boxes_t = torch.tensor(boxes_xyxy, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.long)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)

        return img_tensor, (boxes_t, labels_t)


def yolo_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
    imgs = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return imgs, targets
