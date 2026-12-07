"""Ortak Goruntu On-Isleme Modulu (Hat A <-> Hat B Sozlesme Uyumu).

Bu modul `docs/preprocessing_spec.json` icindeki kurallari Python tarafinda
tek bir kaynakta toplar. Egitim, ONNX/TFLite disari aktarimi ve Dart/Flutter
altin referans testleri (`cos > 0.995`) bu fonksiyonlari kullanir.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


DEFAULT_SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "preprocessing_spec.json"


@dataclass(frozen=True)
class PreprocessSpec:
    detector_size: tuple[int, int]
    detector_pad_value: int
    clahe_enabled: bool
    clahe_clip_limit: float
    clahe_tile_grid: tuple[int, int]
    embedder_size: tuple[int, int]
    norm_mean: float
    norm_scale: float
    min_roi_width: int
    min_roi_height: int
    min_laplacian_var: float

    @classmethod
    def from_json(cls, spec_path: Path | str = DEFAULT_SPEC_PATH) -> "PreprocessSpec":
        data = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        det = data["detector"]
        clahe = data["roi_preprocessing"]["clahe"]
        emb = data["embedder"]
        qg = data["quality_gate"]
        return cls(
            detector_size=(int(det["input_width"]), int(det["input_height"])),
            detector_pad_value=int(det["pad_value"]),
            clahe_enabled=bool(clahe["enabled"]),
            clahe_clip_limit=float(clahe["clip_limit"]),
            clahe_tile_grid=(int(clahe["tile_grid_size"][0]), int(clahe["tile_grid_size"][1])),
            embedder_size=(int(emb["input_width"]), int(emb["input_height"])),
            norm_mean=127.5,
            norm_scale=128.0,
            min_roi_width=int(qg["min_roi_width_px"]),
            min_roi_height=int(qg["min_roi_height_px"]),
            min_laplacian_var=float(qg["min_laplacian_variance"]),
        )


def load_rgb_image(image_path: Path | str) -> np.ndarray:
    """Goruntuyu disktan okur, gri ('L') dahil tum modlari 3 kanalli RGB'ye cevirir."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Goruntu okunamadi veya bozuk: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def letterbox_rgb(
    img_rgb: np.ndarray,
    target_size: tuple[int, int] = (416, 416),
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """En-boy oranini bozmadan (YOLOX-Nano sozlesmesi) 416x416 boyuta pad'ler.

    Returns:
        (padded_rgb, scale, pad_left, pad_top)
    """
    target_w, target_h = target_size
    src_h, src_w = img_rgb.shape[:2]
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas, scale, pad_left, pad_top


def apply_clahe_lab(
    roi_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Sert ahir/gunes isigini dengelemek icin yalnizca LAB L kanalina CLAHE uygular."""
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def mask_ear_tags(
    roi_rgb: np.ndarray,
    ear_tag_boxes_xyxy: Iterable[Sequence[int | float]],
) -> np.ndarray:
    """ROI icindeki kupe (ear_tag) bolgelerini ROI ortalama rengi ile maskeler.

    Boylece model hayvani sari kupe renginden/numarasindan ezberlemez.
    """
    boxes = list(ear_tag_boxes_xyxy)
    if not boxes:
        return roi_rgb

    out = roi_rgb.copy()
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True

    if not mask.any():
        return out

    unmasked = out[~mask]
    fill_color = (
        np.round(unmasked.mean(axis=0)).astype(np.uint8)
        if unmasked.size > 0
        else np.array([128, 128, 128], dtype=np.uint8)
    )
    out[mask] = fill_color
    return out


def compute_laplacian_variance(roi_rgb: np.ndarray) -> float:
    """Bulaniklik olcusu (Laplacian varyansi). Dusuk deger bulanik goruntu demektir."""
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def passes_quality_gate(
    roi_rgb: np.ndarray,
    spec: PreprocessSpec | None = None,
) -> tuple[bool, dict[str, float | int | bool]]:
    """Mobil uygulamadaki kalite kapisinin Python karsiligi."""
    cfg = spec or PreprocessSpec.from_json()
    h, w = roi_rgb.shape[:2]
    lap_var = compute_laplacian_variance(roi_rgb)
    ok = (w >= cfg.min_roi_width) and (h >= cfg.min_roi_height) and (lap_var >= cfg.min_laplacian_var)
    return ok, {
        "width": int(w),
        "height": int(h),
        "laplacian_var": round(lap_var, 2),
        "passed": ok,
    }


def preprocess_roi_for_embedder(
    roi_rgb: np.ndarray,
    spec: PreprocessSpec | None = None,
    ear_tag_boxes_xyxy: Iterable[Sequence[int | float]] = (),
    apply_clahe: bool | None = None,
) -> np.ndarray:
    """ROI goruntusunu MobileFaceNet TFLite giris formatina [112, 112, 3] float32 hazirlar."""
    cfg = spec or PreprocessSpec.from_json()
    use_clahe = cfg.clahe_enabled if apply_clahe is None else apply_clahe

    img = mask_ear_tags(roi_rgb, ear_tag_boxes_xyxy)
    if use_clahe:
        img = apply_clahe_lab(img, cfg.clahe_clip_limit, cfg.clahe_tile_grid)
    resized = cv2.resize(img, cfg.embedder_size, interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) - cfg.norm_mean) / cfg.norm_scale
    return normalized
