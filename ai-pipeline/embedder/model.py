"""MobileFaceNet + CurricularFace Mimarisi (TFLite INT8 Uyumlu).

Tasarim Kararlari (Tez & Mobil Uyum):
1. Aktivasyon olarak `PReLU` yerine `ReLU6` kullanilir; TFLite INT8 icinde
   `Conv2D + ReLU6` tek cekirdekte birlesir (fused op) ve ARM islemcide hizlanir.
2. Cikis katmani `Linear + BatchNorm1d` yerine 4D `Conv2d(1x1) + BatchNorm2d` ile
   kurulur; `onnx2tf` donusumunde sekil/kuantalama hatasi cikmaz.
3. L2-normalizasyon (`SQRT`) TFLite grafinin DISINDA tutulur; egitimde
   `CurricularFaceHead` icinde, mobilde Dart tarafinda uygulanir.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: int = 3,
        stride: int = 1,
        padding: int = 1,
        groups: int = 1,
        relu: bool = True,
    ) -> None:
        layers: list[nn.Module] = [
            nn.Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
        ]
        if relu:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.use_residual = (stride == 1) and (in_c == out_c)
        hidden = in_c * expand_ratio
        self.block = nn.Sequential(
            ConvBNReLU(in_c, hidden, kernel=1, stride=1, padding=0, relu=True),
            ConvBNReLU(hidden, hidden, kernel=3, stride=stride, padding=1, groups=hidden, relu=True),
            ConvBNReLU(hidden, out_c, kernel=1, stride=1, padding=0, relu=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class MobileFaceNet(nn.Module):
    """112x112x3 RGB -> 512-d ham (L2-oncesi) biyometrik kimlik vektoru."""

    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(3, 64, kernel=3, stride=2, padding=1, relu=True),           # 56x56
            ConvBNReLU(64, 64, kernel=3, stride=1, padding=1, groups=64, relu=True),  # 56x56
        )

        # (expand_ratio, out_channels, num_blocks, stride)
        cfg = [
            (2, 64, 5, 2),   # 28x28
            (4, 128, 1, 2),  # 14x14
            (2, 128, 6, 1),  # 14x14
            (4, 128, 1, 2),  # 7x7
            (2, 128, 2, 1),  # 7x7
        ]
        blocks: list[nn.Module] = []
        in_c = 64
        for t, c, n, s in cfg:
            for i in range(n):
                blocks.append(InvertedResidual(in_c, c, stride=(s if i == 0 else 1), expand_ratio=t))
                in_c = c
        self.features = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            ConvBNReLU(128, 512, kernel=1, stride=1, padding=0, relu=True),
            # Global Depthwise Convolution (7x7 -> 1x1)
            ConvBNReLU(512, 512, kernel=7, stride=1, padding=0, groups=512, relu=False),
            # 4D-clean projection (Linear + BN1d yerine)
            nn.Conv2d(512, embedding_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.head(x)
        return x.flatten(1)


class MobileNetV2Embedder(nn.Module):
    """ImageNet-pretrained MobileNetV2 -> 512-d raw embedding (TFLite compatible).

    Accepts the locked Dart/Python `[-1, 1]` input contract (`(px - 127.5) / 128.0`)
    and internally remaps to ImageNet normalization via constant `(1, 3, 1, 1)` affine
    buffers so pretrained features activate properly from epoch 1.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        base = mobilenet_v2(weights=weights)
        self.features = base.features
        self.pool = nn.AvgPool2d(kernel_size=4, stride=1)  # 112x112 -> 4x4 -> 1x1
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.head = nn.Sequential(
            nn.Conv2d(1280, embedding_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(embedding_dim),
        )

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        # x = (px - 127.5) / 128.0 -> p01 = x * (128/255) + (127.5/255)
        scale = (128.0 / 255.0) / std
        shift = ((127.5 / 255.0) - mean) / std
        self.register_buffer("in_scale", scale)
        self.register_buffer("in_shift", shift)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.in_scale + self.in_shift
        x = self.features(x)
        x = self.pool(x)
        x = self.drop(x)
        x = self.head(x)
        return x.flatten(1)


def build_embedder(
    backbone: str = "mobilefacenet",
    embedding_dim: int = 512,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    if backbone == "mobilefacenet":
        return MobileFaceNet(embedding_dim=embedding_dim)
    if backbone == "mobilenet_v2":
        return MobileNetV2Embedder(
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported backbone: {backbone}")


class CurricularFaceHead(nn.Module):
    """CurricularFace (CVPR 2020): Zor orneklere adaptif acisal marj kaybi."""

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        margin: float = 0.5,
        scale: float = 64.0,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.m = margin
        self.s = scale
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
        self.register_buffer("t", torch.zeros(1))

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb_norm = F.normalize(embeddings, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(emb_norm, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)

        target_logit = cos_theta.gather(1, labels.view(-1, 1))
        sin_theta = torch.sqrt((1.0 - target_logit.pow(2)).clamp(min=1e-6))
        cos_theta_m = target_logit * self.cos_m - sin_theta * self.sin_m
        final_target_logit = torch.where(
            target_logit > self.threshold,
            cos_theta_m,
            target_logit - self.mm,
        )

        with torch.no_grad():
            self.t = 0.01 * target_logit.mean() + 0.99 * self.t

        hard_mask = cos_theta > final_target_logit
        hard_adjusted = cos_theta * (self.t + cos_theta)
        logits = torch.where(hard_mask, hard_adjusted, cos_theta)
        logits.scatter_(1, labels.view(-1, 1), final_target_logit)
        return logits * self.s
