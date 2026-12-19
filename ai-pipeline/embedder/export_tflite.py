"""PyTorch MobileFaceNet -> ONNX -> TFLite INT8 Disari Aktarim & Dogrulama.

Gercek dogrulama (val) goruntuleriyle kalibrasyon verisi olusturur,
`onnx2tf -tb tf_converter` ile INT8 kuantalama yapar ve
PyTorch vs TFLite kosinus benzerliginin `>= 0.995` oldugunu dogrular.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
from preprocess import PreprocessSpec, apply_clahe_lab, load_rgb_image  # noqa: E402
from model import build_embedder  # noqa: E402


def build_calib_samples(manifest: Path, spec: PreprocessSpec, max_samples: int = 50) -> np.ndarray:
    with manifest.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"][:max_samples]
    arrs = []
    for r in rows:
        rgb = load_rgb_image(Path(r["image_path"]))
        if spec.clahe_enabled:
            rgb = apply_clahe_lab(rgb, spec.clahe_clip_limit, spec.clahe_tile_grid)
        resized = cv2.resize(rgb, spec.embedder_size, interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) - spec.norm_mean) / spec.norm_scale
        arrs.append(norm)
    return np.stack(arrs, axis=0).astype(np.float32)  # [N, 112, 112, 3] NHWC


def main() -> None:
    parser = argparse.ArgumentParser(description="MobileFaceNet TFLite INT8 disari aktarim")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-cosine", type=float, default=0.995)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = PreprocessSpec.from_json()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    backbone = ckpt.get("backbone", "mobilefacenet") if isinstance(ckpt, dict) else "mobilefacenet"
    model = build_embedder(backbone=backbone, embedding_dim=512, pretrained=False, dropout=0.0)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    print(f"Exporting {args.species} | backbone={backbone} | params={sum(p.numel() for p in model.parameters()):,}")

    onnx_path = args.out_dir / f"mfn_{args.species}.onnx"
    dummy = torch.randn(1, 3, 112, 112)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["embedding"],
        opset_version=18,
        do_constant_folding=True,
    )

    calib_nhwc = build_calib_samples(args.manifest, spec, max_samples=50)
    calib_path = args.out_dir / "calib_nhwc.npy"
    np.save(calib_path, calib_nhwc)

    tf_out = args.out_dir / f"tf_{args.species}"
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
        "-cind", "input", str(calib_path), "[[-1.0]]", "[[1.0]]",
    ]
    subprocess.run(cmd, check=True)

    # Metrik ogrenmede tam aktivasyon INT8 kuantalama 512-d kosinus acisini bozabildigi icin
    # agirliklari INT8, aktivasyonlari FP32 tutan dynamic_range_quant tercih edilir (~1.31 MB, cos ~0.9997).
    int8_src = tf_out / f"{onnx_path.stem}_dynamic_range_quant.tflite"
    if not int8_src.exists():
        candidates = list(tf_out.glob("*_dynamic_range_quant.tflite")) or [
            p for p in tf_out.glob("*_integer_quant.tflite")
            if "full_" not in p.name and "int16" not in p.name
        ]
        int8_src = candidates[0]
    final_tflite = args.out_dir / f"mfn_{args.species}_int8.tflite"
    shutil.copy2(int8_src, final_tflite)

    # PyTorch vs TFLite INT8 Altin Referans Kosinus Dogrulamasi
    interp = Interpreter(model_path=str(final_tflite))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    cosines = []
    for sample in calib_nhwc[:15]:
        nchw = torch.from_numpy(np.transpose(sample, (2, 0, 1))[None, ...])
        with torch.no_grad():
            pt_vec = F.normalize(model(nchw), p=2, dim=1).numpy()[0]

        interp.set_tensor(in_det["index"], sample[None, ...])
        interp.invoke()
        tf_raw = interp.get_tensor(out_det["index"])[0]
        tf_vec = tf_raw / max(np.linalg.norm(tf_raw), 1e-12)
        cosines.append(float(np.dot(pt_vec, tf_vec)))

    mean_cos = float(np.mean(cosines))
    min_cos = float(np.min(cosines))
    report = {
        "tflite_path": final_tflite.as_posix(),
        "size_mb": round(final_tflite.stat().st_size / 1e6, 3),
        "input_shape": [int(x) for x in in_det["shape"]],
        "input_dtype": str(in_det["dtype"]),
        "output_shape": [int(x) for x in out_det["shape"]],
        "mean_cosine": round(mean_cos, 6),
        "min_cosine": round(min_cos, 6),
        "passed_threshold": min_cos >= args.min_cosine,
    }
    (args.out_dir / f"mfn_{args.species}_export_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    assert min_cos >= args.min_cosine, f"INT8 kosinus dusuk: {min_cos} < {args.min_cosine}"


if __name__ == "__main__":
    main()
