"""Pure-PyTorch Apache 2.0 YOLOX-Nano detector for 5 livestock biometric classes.

Classes (matching docs/preprocessing_spec.json):
    0: cattle_muzzle
    1: cattle_face
    2: sheep_face
    3: goat_face
    4: ear_tag

Architecture:
    - CSPDarknet-Nano backbone (depth=0.33, width=0.25, depthwise separable 3x3 convs)
    - PAFPN neck (top-down + bottom-up feature fusion at strides 8, 16, 32)
    - Decoupled YOLOXHead (cls + reg + obj branches per stride)
    - Uses ReLU6 activations for rock-solid INT8 TFLite quantization via onnx2tf.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

UNIFIED_CLASSES: Tuple[str, ...] = (
    "cattle_muzzle",
    "cattle_face",
    "sheep_face",
    "goat_face",
    "ear_tag",
)


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        k: int = 3,
        s: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.03)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise separable convolution used in YOLOX-Nano."""

    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1) -> None:
        super().__init__()
        self.dconv = ConvBNAct(in_c, in_c, k=k, s=s, groups=in_c)
        self.pconv = ConvBNAct(in_c, out_c, k=1, s=1, groups=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pconv(self.dconv(x))


class Focus(nn.Module):
    """Space-to-depth 2x downsampling via strided conv (ONNX/TFLite friendly)."""

    def __init__(self, in_c: int, out_c: int, k: int = 3) -> None:
        super().__init__()
        # Using a stride-2 conv avoids Slice/Concat stride artifacts in INT8 TFLite.
        self.conv = ConvBNAct(in_c, out_c, k=k, s=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Bottleneck(nn.Module):
    def __init__(self, in_c: int, out_c: int, shortcut: bool = True, depthwise: bool = True) -> None:
        super().__init__()
        hidden = out_c
        conv_cls = DWConv if depthwise else ConvBNAct
        self.conv1 = ConvBNAct(in_c, hidden, k=1, s=1)
        self.conv2 = conv_cls(hidden, out_c, k=3, s=1)
        self.use_add = shortcut and in_c == out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.use_add else y


class CSPLayer(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        n: int = 1,
        shortcut: bool = True,
        depthwise: bool = True,
    ) -> None:
        super().__init__()
        hidden = out_c // 2
        self.conv1 = ConvBNAct(in_c, hidden, k=1, s=1)
        self.conv2 = ConvBNAct(in_c, hidden, k=1, s=1)
        self.conv3 = ConvBNAct(2 * hidden, out_c, k=1, s=1)
        self.m = nn.Sequential(
            *[Bottleneck(hidden, hidden, shortcut=shortcut, depthwise=depthwise) for _ in range(n)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.m(self.conv1(x))
        x2 = self.conv2(x)
        return self.conv3(torch.cat([x1, x2], dim=1))


class SPPBottleneck(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernels: Tuple[int, ...] = (5, 9, 13)) -> None:
        super().__init__()
        hidden = in_c // 2
        self.conv1 = ConvBNAct(in_c, hidden, k=1, s=1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2) for k in kernels])
        self.conv2 = ConvBNAct(hidden * (len(kernels) + 1), out_c, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        pooled = [x] + [pool(x) for pool in self.m]
        return self.conv2(torch.cat(pooled, dim=1))


class CSPDarknetNano(nn.Module):
    def __init__(self, depth: float = 0.33, width: float = 0.25) -> None:
        super().__init__()
        base_c = int(width * 64)  # 16
        base_d = max(round(depth * 3), 1)  # 1

        self.stem = Focus(3, base_c, k=3)  # /2 -> 16
        self.dark2 = nn.Sequential(
            DWConv(base_c, base_c * 2, k=3, s=2),  # /4 -> 32
            CSPLayer(base_c * 2, base_c * 2, n=base_d, depthwise=True),
        )
        self.dark3 = nn.Sequential(
            DWConv(base_c * 2, base_c * 4, k=3, s=2),  # /8 -> 64
            CSPLayer(base_c * 4, base_c * 4, n=base_d * 3, depthwise=True),
        )
        self.dark4 = nn.Sequential(
            DWConv(base_c * 4, base_c * 8, k=3, s=2),  # /16 -> 128
            CSPLayer(base_c * 8, base_c * 8, n=base_d * 3, depthwise=True),
        )
        self.dark5 = nn.Sequential(
            DWConv(base_c * 8, base_c * 16, k=3, s=2),  # /32 -> 256
            SPPBottleneck(base_c * 16, base_c * 16),
            CSPLayer(base_c * 16, base_c * 16, n=base_d, shortcut=False, depthwise=True),
        )
        self.out_channels = (base_c * 4, base_c * 8, base_c * 16)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.dark2(x)
        c3 = self.dark3(x)
        c4 = self.dark4(c3)
        c5 = self.dark5(c4)
        return c3, c4, c5


class YOLOPAFPN(nn.Module):
    def __init__(self, in_channels: Tuple[int, int, int] = (64, 128, 256), depth: float = 0.33) -> None:
        super().__init__()
        c3, c4, c5 = in_channels
        n = max(round(depth * 3), 1)

        self.lateral_conv0 = ConvBNAct(c5, c4, k=1, s=1)
        self.C3_p4 = CSPLayer(c4 * 2, c4, n=n, shortcut=False, depthwise=True)

        self.reduce_conv1 = ConvBNAct(c4, c3, k=1, s=1)
        self.C3_p3 = CSPLayer(c3 * 2, c3, n=n, shortcut=False, depthwise=True)

        self.bu_conv2 = DWConv(c3, c3, k=3, s=2)
        self.C3_n3 = CSPLayer(c3 * 2, c4, n=n, shortcut=False, depthwise=True)

        self.bu_conv1 = DWConv(c4, c4, k=3, s=2)
        self.C3_n4 = CSPLayer(c4 * 2, c5, n=n, shortcut=False, depthwise=True)

    def forward(
        self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x2, x1, x0 = feats  # /8, /16, /32

        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = F.interpolate(fpn_out0, size=x1.shape[-2:], mode="nearest")
        f_out0 = self.C3_p4(torch.cat([f_out0, x1], dim=1))

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = F.interpolate(fpn_out1, size=x2.shape[-2:], mode="nearest")
        pan_out2 = self.C3_p3(torch.cat([f_out1, x2], dim=1))

        p_out1 = self.bu_conv2(pan_out2)
        pan_out1 = self.C3_n3(torch.cat([p_out1, fpn_out1], dim=1))

        p_out0 = self.bu_conv1(pan_out1)
        pan_out0 = self.C3_n4(torch.cat([p_out0, fpn_out0], dim=1))

        return pan_out2, pan_out1, pan_out0


class YOLOXHead(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        in_channels: Tuple[int, int, int] = (64, 128, 256),
        width: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = (8, 16, 32)
        mid_c = int(256 * width)  # 64

        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        for in_c in in_channels:
            self.stems.append(ConvBNAct(in_c, mid_c, k=1, s=1))
            self.cls_convs.append(
                nn.Sequential(
                    DWConv(mid_c, mid_c, k=3, s=1),
                    DWConv(mid_c, mid_c, k=3, s=1),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    DWConv(mid_c, mid_c, k=3, s=1),
                    DWConv(mid_c, mid_c, k=3, s=1),
                )
            )
            self.cls_preds.append(nn.Conv2d(mid_c, num_classes, kernel_size=1))
            self.reg_preds.append(nn.Conv2d(mid_c, 4, kernel_size=1))
            self.obj_preds.append(nn.Conv2d(mid_c, 1, kernel_size=1))

        self._init_biases()

    def _init_biases(self, prior_prob: float = 1e-2) -> None:
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for cls_pred, obj_pred in zip(self.cls_preds, self.obj_preds):
            nn.init.constant_(cls_pred.bias, bias_val)
            nn.init.constant_(obj_pred.bias, bias_val)

    def forward(self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> List[torch.Tensor]:
        """Returns list of [B, 5 + num_classes, H, W] raw head outputs for strides 8, 16, 32."""
        outputs: List[torch.Tensor] = []
        for idx, x in enumerate(feats):
            stem = self.stems[idx](x)
            cls_feat = self.cls_convs[idx](stem)
            reg_feat = self.reg_convs[idx](stem)

            reg_out = self.reg_preds[idx](reg_feat)  # [B, 4, H, W] (tx, ty, tw, th)
            obj_out = self.obj_preds[idx](reg_feat)  # [B, 1, H, W]
            cls_out = self.cls_preds[idx](cls_feat)  # [B, C, H, W]
            outputs.append(torch.cat([reg_out, obj_out, cls_out], dim=1))
        return outputs


class YOLOXNano(nn.Module):
    """YOLOX-Nano (Apache 2.0) 5-class detector."""

    def __init__(self, num_classes: int = 5, input_size: int = 416) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        self.backbone = CSPDarknetNano(depth=0.33, width=0.25)
        self.neck = YOLOPAFPN(in_channels=self.backbone.out_channels, depth=0.33)
        self.head = YOLOXHead(num_classes=num_classes, in_channels=self.backbone.out_channels, width=0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward returning flattened predictions [B, N_anchors, 5 + C] (raw logits/offsets)."""
        feats = self.neck(self.backbone(x))
        raw_maps = self.head(feats)
        flattened: List[torch.Tensor] = []
        bsz = x.shape[0]
        c_dim = 5 + self.num_classes
        for out in raw_maps:
            # [B, 5+C, H, W] -> [B, H*W, 5+C]
            flattened.append(out.permute(0, 2, 3, 1).reshape(bsz, -1, c_dim))
        return torch.cat(flattened, dim=1)


def build_grid_and_strides(
    input_size: int = 416,
    strides: Sequence[int] = (8, 16, 32),
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns grid_xy [1, N, 2] and stride_vec [1, N, 1] in pixel units."""
    grids = []
    stride_vecs = []
    for s in strides:
        h = input_size // s
        w = input_size // s
        gy, gx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        grid = torch.stack([gx, gy], dim=-1).reshape(1, -1, 2)
        grids.append(grid)
        stride_vecs.append(torch.full((1, h * w, 1), float(s), device=device, dtype=torch.float32))
    return torch.cat(grids, dim=1), torch.cat(stride_vecs, dim=1)


def decode_raw_predictions(
    raw_preds: torch.Tensor,
    input_size: int = 416,
    strides: Sequence[int] = (8, 16, 32),
) -> torch.Tensor:
    """Decode raw [B, N, 5+C] into [B, N, 5+C] with cx, cy, w, h in [0, input_size] and probs."""
    grid, stride_vec = build_grid_and_strides(input_size, strides, device=raw_preds.device)
    xy = (raw_preds[..., 0:2] + grid) * stride_vec
    wh = torch.exp(raw_preds[..., 2:4].clamp(-10.0, 10.0)) * stride_vec
    obj = torch.sigmoid(raw_preds[..., 4:5])
    cls = torch.sigmoid(raw_preds[..., 5:])
    return torch.cat([xy, wh, obj, cls], dim=-1)


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between [N, 4] and [M, 4] xyxy tensors."""
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter + 1e-7
    return inter / union


def nms_boxes(boxes_xyxy: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.45) -> torch.Tensor:
    """Pure-PyTorch NMS returning kept indices."""
    if boxes_xyxy.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes_xyxy.device)
    order = scores.argsort(descending=True)
    keep: List[int] = []
    while order.numel() > 0:
        idx = int(order[0].item())
        keep.append(idx)
        if order.numel() == 1:
            break
        ious = box_iou_xyxy(boxes_xyxy[idx : idx + 1], boxes_xyxy[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long, device=boxes_xyxy.device)


def postprocess_detections(
    raw_preds: torch.Tensor,
    input_size: int = 416,
    conf_thresh: float = 0.50,
    nms_thresh: float = 0.45,
) -> List[Dict[str, torch.Tensor]]:
    """Decode + class-agnostic or per-class NMS for a batch -> list of dicts (boxes_xyxy, scores, labels)."""
    decoded = decode_raw_predictions(raw_preds, input_size=input_size)
    results: List[Dict[str, torch.Tensor]] = []
    for b in range(decoded.shape[0]):
        pred = decoded[b]  # [N, 5+C]
        obj = pred[:, 4:5]
        cls_probs = pred[:, 5:]
        cls_scores, cls_ids = torch.max(obj * cls_probs, dim=1)
        mask = cls_scores >= conf_thresh
        if not mask.any():
            results.append(
                {
                    "boxes_xyxy": torch.zeros((0, 4), device=raw_preds.device),
                    "scores": torch.zeros((0,), device=raw_preds.device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=raw_preds.device),
                }
            )
            continue

        sel = pred[mask]
        scores = cls_scores[mask]
        labels = cls_ids[mask]
        cx, cy, w, h = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
        xyxy = torch.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dim=-1)
        xyxy = xyxy.clamp(0.0, float(input_size))

        # Per-class NMS
        keep_all: List[torch.Tensor] = []
        for cls_id in labels.unique():
            cls_mask = labels == cls_id
            cls_idx = torch.nonzero(cls_mask, as_tuple=False).squeeze(1)
            k = nms_boxes(xyxy[cls_idx], scores[cls_idx], iou_thresh=nms_thresh)
            keep_all.append(cls_idx[k])
        keep = torch.cat(keep_all, dim=0)
        # Sort descending by score
        keep = keep[scores[keep].argsort(descending=True)]
        results.append({"boxes_xyxy": xyxy[keep], "scores": scores[keep], "labels": labels[keep]})
    return results


class YOLOXLoss(nn.Module):
    """Anchor-free center-prior + IoU/BCE loss for YOLOX-Nano."""

    def __init__(self, num_classes: int = 5, input_size: int = 416) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size

    def forward(
        self,
        raw_preds: torch.Tensor,
        targets: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            raw_preds: [B, N, 5 + C]
            targets: list of length B, each (boxes_xyxy [M, 4] in 0..input_size, labels [M])
        """
        device = raw_preds.device
        grid, stride_vec = build_grid_and_strides(self.input_size, (8, 16, 32), device=device)
        grid_cx = (grid[0, :, 0] + 0.5) * stride_vec[0, :, 0]
        grid_cy = (grid[0, :, 1] + 0.5) * stride_vec[0, :, 0]
        stride_flat = stride_vec[0, :, 0]

        decoded_xy = (raw_preds[..., 0:2] + grid) * stride_vec
        decoded_wh = torch.exp(raw_preds[..., 2:4].clamp(-10.0, 10.0)) * stride_vec
        pred_xyxy = torch.cat(
            [decoded_xy - decoded_wh / 2.0, decoded_xy + decoded_wh / 2.0],
            dim=-1,
        )

        total_obj_loss = torch.tensor(0.0, device=device)
        total_box_loss = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)
        num_fg_total = 0

        bsz = raw_preds.shape[0]
        n_anchors = raw_preds.shape[1]

        for b in range(bsz):
            gt_boxes, gt_labels = targets[b]
            obj_target = torch.zeros((n_anchors,), device=device)

            if gt_boxes.numel() > 0:
                gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
                gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
                gt_w = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=1.0)
                gt_h = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=1.0)
                gt_max = torch.maximum(gt_w, gt_h)

                # Assign each GT to anchors whose center falls inside GT box and 2.5*stride radius,
                # matching scale range per FPN level.
                in_box = (
                    (grid_cx[:, None] >= gt_boxes[None, :, 0])
                    & (grid_cx[:, None] <= gt_boxes[None, :, 2])
                    & (grid_cy[:, None] >= gt_boxes[None, :, 1])
                    & (grid_cy[:, None] <= gt_boxes[None, :, 3])
                )
                center_radius = 2.5 * stride_flat[:, None]
                in_center = (
                    (torch.abs(grid_cx[:, None] - gt_cx[None, :]) <= center_radius)
                    & (torch.abs(grid_cy[:, None] - gt_cy[None, :]) <= center_radius)
                )
                # Scale-aware matching: stride 8 (<96px), stride 16 (48..224px), stride 32 (>128px)
                scale_ok = (
                    ((stride_flat[:, None] == 8) & (gt_max[None, :] <= 112.0))
                    | ((stride_flat[:, None] == 16) & (gt_max[None, :] >= 48.0) & (gt_max[None, :] <= 240.0))
                    | ((stride_flat[:, None] == 32) & (gt_max[None, :] >= 112.0))
                )
                fg_matrix = in_box & in_center & scale_ok

                # Ensure every GT has at least its closest anchor at appropriate stride
                for g_idx in range(gt_boxes.shape[0]):
                    if not fg_matrix[:, g_idx].any():
                        dist = (grid_cx - gt_cx[g_idx]) ** 2 + (grid_cy - gt_cy[g_idx]) ** 2
                        best_a = int(torch.argmin(dist).item())
                        fg_matrix[best_a, g_idx] = True

                # If an anchor matches multiple GTs, pick smallest-area GT
                gt_areas = gt_w * gt_h
                fg_mask = fg_matrix.any(dim=1)
                if fg_mask.any():
                    fg_indices = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
                    cost = torch.where(
                        fg_matrix[fg_indices],
                        gt_areas[None, :],
                        torch.full((fg_indices.shape[0], gt_boxes.shape[0]), 1e12, device=device),
                    )
                    matched_gt = torch.argmin(cost, dim=1)

                    obj_target[fg_indices] = 1.0
                    num_fg_total += int(fg_indices.numel())

                    # IoU loss (1 - IoU^2) on matched foreground anchors
                    p_box = pred_xyxy[b, fg_indices]
                    g_box = gt_boxes[matched_gt]
                    lt = torch.max(p_box[:, :2], g_box[:, :2])
                    rb = torch.min(p_box[:, 2:], g_box[:, 2:])
                    wh = (rb - lt).clamp(min=0)
                    inter = wh[:, 0] * wh[:, 1]
                    area_p = (p_box[:, 2] - p_box[:, 0]).clamp(min=0) * (p_box[:, 3] - p_box[:, 1]).clamp(min=0)
                    area_g = (g_box[:, 2] - g_box[:, 0]).clamp(min=0) * (g_box[:, 3] - g_box[:, 1]).clamp(min=0)
                    iou = inter / (area_p + area_g - inter + 1e-7)
                    total_box_loss = total_box_loss + (1.0 - iou * iou).sum()

                    # Classification BCE on matched foreground anchors
                    cls_target = torch.zeros((fg_indices.shape[0], self.num_classes), device=device)
                    cls_target[torch.arange(fg_indices.shape[0], device=device), gt_labels[matched_gt]] = 1.0
                    total_cls_loss = total_cls_loss + F.binary_cross_entropy_with_logits(
                        raw_preds[b, fg_indices, 5:], cls_target, reduction="sum"
                    )

            total_obj_loss = total_obj_loss + F.binary_cross_entropy_with_logits(
                raw_preds[b, :, 4], obj_target, reduction="sum"
            )

        denom = max(num_fg_total, 1)
        loss_box = 5.0 * (total_box_loss / denom)
        loss_obj = 1.0 * (total_obj_loss / denom)
        loss_cls = 1.0 * (total_cls_loss / denom)
        loss = loss_box + loss_obj + loss_cls
        return loss, {
            "loss": float(loss.detach().item()),
            "box": float(loss_box.detach().item()),
            "obj": float(loss_obj.detach().item()),
            "cls": float(loss_cls.detach().item()),
        }
