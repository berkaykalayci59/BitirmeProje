"""Export trained YOLOX-Nano checkpoint -> ONNX (opset 18) -> TFLite INT8 (onnx2tf)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import numpy as np
import onnx
from onnx import shape_inference
import torch
from ai_edge_litert.interpreter import Interpreter

AI_PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(AI_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_PIPELINE_DIR))

from datasets.preprocess import letterbox_rgb, load_rgb_image
from detector.model import YOLOXNano


def build_calib_samples(data_dir: Path, input_size: int = 416, max_samples: int = 50) -> np.ndarray:
    """Build [N, H, W, 3] float32 [0, 255] NHWC calibration samples from val images."""
    val_dir = data_dir / "images" / "val"
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_paths = [p for p in sorted(val_dir.iterdir()) if p.suffix.lower() in exts]
    if not img_paths:
        raise FileNotFoundError(f"No validation images found in {val_dir}")

    step = max(len(img_paths) // max_samples, 1)
    selected = img_paths[::step][:max_samples]

    samples: List[np.ndarray] = []
    for p in selected:
        rgb = load_rgb_image(p)
        lb_rgb, _, _, _ = letterbox_rgb(rgb, target_size=(input_size, input_size), pad_value=114)
        samples.append(lb_rgb.astype(np.float32))
    return np.stack(samples, axis=0).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOX-Nano to INT8 TFLite.")
    parser.add_argument("--checkpoint", type=Path, required=True)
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
    parser.add_argument("--min-cosine", type=float, default=0.98)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    num_classes = int(ckpt.get("num_classes", 5))
    input_size = int(ckpt.get("input_size", 416))

    model = YOLOXNano(num_classes=num_classes, input_size=input_size)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    onnx_path = args.out_dir / f"yolox_nano_{num_classes}cls.onnx"
    dummy = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["predictions"],
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx_model = shape_inference.infer_shapes(onnx_model)
    onnx.save(onnx_model, str(onnx_path))

    calib_nhwc = build_calib_samples(args.data_dir, input_size=input_size, max_samples=50)
    calib_path = args.out_dir / "detector_calib_nhwc.npy"
    np.save(calib_path, calib_nhwc)

    tf_out = args.out_dir / f"tf_yolox_nano_{num_classes}cls"
    if tf_out.exists():
        shutil.rmtree(tf_out)

    onnx2tf_exe = shutil.which("onnx2tf") or str(
        Path(sys.executable).parent / ("onnx2tf.exe" if sys.platform == "win32" else "onnx2tf")
    )
    cmd = [
        onnx2tf_exe,
        "-i", str(onnx_path),
        "-o", str(tf_out),
        "-tb", "tf_converter",
        "-oiqt",
        "-qt", "per-channel",
        "-cind", "input", str(calib_path), "[[0.0]]", "[[1.0]]",
    ]
    subprocess.run(cmd, check=True)

    int8_src = tf_out / f"{onnx_path.stem}_integer_quant.tflite"
    if not int8_src.exists():
        candidates = [
            p for p in tf_out.glob("*_integer_quant.tflite")
            if "full_" not in p.name and "int16" not in p.name
        ]
        if not candidates:
            raise FileNotFoundError(f"No *_integer_quant.tflite found in {tf_out}")
        int8_src = candidates[0]

    final_tflite = args.out_dir / f"yolox_nano_{num_classes}cls_int8.tflite"
    shutil.copy2(int8_src, final_tflite)

    # Golden reference check: PyTorch FP32 vs TFLite INT8 raw predictions
    interp = Interpreter(model_path=str(final_tflite))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    cosines: List[float] = []
    for sample in calib_nhwc[:10]:
        nchw = torch.from_numpy(np.transpose(sample, (2, 0, 1))[None, ...])
        with torch.no_grad():
            pt_flat = model(nchw).numpy().reshape(-1)
        pt_norm = pt_flat / max(np.linalg.norm(pt_flat), 1e-12)

        interp.set_tensor(in_det["index"], sample[None, ...])
        interp.invoke()
        tf_flat = interp.get_tensor(out_det["index"]).reshape(-1)
        tf_norm = tf_flat / max(np.linalg.norm(tf_flat), 1e-12)
        cosines.append(float(np.dot(pt_norm, tf_norm)))

    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    size_mb = final_tflite.stat().st_size / (1024 * 1024)
    print(f"TFLite INT8: {final_tflite} ({size_mb:.3f} MB)")
    print(f"Input:  {in_det['shape'].tolist()} {in_det['dtype'].__name__}")
    print(f"Output: {out_det['shape'].tolist()} {out_det['dtype'].__name__}")
    print(f"PyTorch FP32 vs TFLite INT8 raw-tensor cosine -> Mean: {mean_cos:.6f}, Min: {min_cos:.6f}")

    if mean_cos < args.min_cosine:
        raise RuntimeError(f"Quantization cosine {mean_cos:.4f} < {args.min_cosine}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
