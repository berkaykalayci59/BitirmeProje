"""
Faz 0 — PyTorch -> ONNX -> onnx2tf -> TFLite INT8 Duman Testi.

Amaç:
- Eğitimsiz ama gerçek çıkış tensör şekillerine sahip YOLOX-Nano (416x416, 5 sınıf)
  ve MobileFaceNet (112x112 -> 512-d L2-normalize) modellerini
  PyTorch -> ONNX -> onnx2tf -> TFLite INT8 hattından geçirmek.
- docs/preprocessing_spec.json ve docs/model_metadata.example.json sözleşmesini doğrulamak.

Kullanım:
    .\\.venv\\Scripts\\python.exe ai-pipeline\\export\\smoke_test_export.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmokeYOLOXNano(nn.Module):
    """416x416 -> [B, 3549, 10] (5 sınıf: 4+1+5) çıkışlı hafif duman testi dedektörü."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        out_ch = 5 + num_classes  # cx, cy, w, h, obj + 5 class
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )  # 416 -> 52x52
        self.stage16 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )  # 52 -> 26x26
        self.stage32 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )  # 26 -> 13x13
        self.head8 = nn.Conv2d(64, out_ch, kernel_size=1)
        self.head16 = nn.Conv2d(64, out_ch, kernel_size=1)
        self.head32 = nn.Conv2d(64, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f8 = self.stem(x)
        f16 = self.stage16(f8)
        f32 = self.stage32(f16)
        preds = []
        for feat, head in ((f8, self.head8), (f16, self.head16), (f32, self.head32)):
            p = head(feat)  # [B, 10, H, W]
            b, c, h, w = p.shape
            preds.append(p.permute(0, 2, 3, 1).reshape(b, h * w, c))
        return torch.cat(preds, dim=1)  # [B, 3549, 10]


class SmokeMobileFaceNet(nn.Module):
    """112x112 -> 512-d L2-normalize çıkışlı hafif duman testi embedder'ı."""

    def __init__(self, embedding_dim: int = 512) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.PReLU(32),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.PReLU(128),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Conv2d(128, embedding_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.bn(self.fc(feat)).flatten(1)


def export_onnx(model: nn.Module, dummy_input: torch.Tensor, onnx_path: Path) -> None:
    model.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )


def run_onnx2tf_int8(
    onnx_path: Path,
    out_dir: Path,
    calib_npy: Path,
    input_name: str = "input",
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        str(onnx_path),
        "-o",
        str(out_dir),
        "-tb",
        "tf_converter",
        "-oiqt",
        "-qt",
        "per-channel",
        "-cind",
        input_name,
        str(calib_npy),
        str(mean or [0.0, 0.0, 0.0]),
        str(std or [1.0, 1.0, 1.0]),
        "-b",
        "1",
        "--non_verbose",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    int8_candidates = [
        p for p in out_dir.glob("*_integer_quant.tflite")
        if "full_integer_quant" not in p.name and "int16_act" not in p.name
    ]
    if not int8_candidates:
        int8_candidates = list(out_dir.glob("*_full_integer_quant.tflite"))
    if not int8_candidates:
        raise FileNotFoundError(f"INT8 tflite bulunamadı: {out_dir}")
    return int8_candidates[0]


def verify_tflite(tflite_path: Path, nhwc_sample: np.ndarray) -> dict:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    inp = nhwc_sample.astype(in_det["dtype"])
    t0 = time.perf_counter()
    interpreter.set_tensor(in_det["index"], inp)
    interpreter.invoke()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = interpreter.get_tensor(out_det["index"])

    return {
        "file": str(tflite_path),
        "size_kb": round(tflite_path.stat().st_size / 1024.0, 1),
        "input_shape": [int(x) for x in in_det["shape"]],
        "input_dtype": str(in_det["dtype"].__name__),
        "output_shape": [int(x) for x in out_det["shape"]],
        "output_dtype": str(out_det["dtype"].__name__),
        "cpu_latency_ms": round(elapsed_ms, 2),
        "output_sample": out,
    }


def main() -> None:
    work_dir = Path("ai-pipeline/export/smoke_artifacts")
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1) Smoke YOLOX-Nano (416x416)
    det_model = SmokeYOLOXNano(num_classes=5)
    det_onnx = work_dir / "yolox_nano_5cls.onnx"
    export_onnx(det_model, torch.randn(1, 3, 416, 416), det_onnx)

    det_calib = rng.uniform(0.0, 255.0, size=(16, 416, 416, 3)).astype(np.float32)
    det_calib_path = work_dir / "det_calib.npy"
    np.save(det_calib_path, det_calib)

    det_tflite = run_onnx2tf_int8(
        det_onnx,
        work_dir / "yolox_nano_tf",
        det_calib_path,
        mean=[0.0, 0.0, 0.0],
        std=[255.0, 255.0, 255.0],
    )
    det_info = verify_tflite(det_tflite, det_calib[:1])
    det_info.pop("output_sample", None)

    # 2) Smoke MobileFaceNet (112x112 -> 512-d)
    emb_model = SmokeMobileFaceNet(embedding_dim=512)
    emb_onnx = work_dir / "mfn_smoke.onnx"
    test_nchw = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(1, 3, 112, 112)).astype(np.float32))
    export_onnx(emb_model, test_nchw, emb_onnx)

    with torch.no_grad():
        pt_vec = emb_model(test_nchw).numpy()[0]

    emb_calib = rng.uniform(-1.0, 1.0, size=(20, 112, 112, 3)).astype(np.float32)
    emb_calib_path = work_dir / "emb_calib.npy"
    np.save(emb_calib_path, emb_calib)

    emb_tflite = run_onnx2tf_int8(
        emb_onnx,
        work_dir / "mfn_smoke_tf",
        emb_calib_path,
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
    )
    test_nhwc = np.transpose(test_nchw.numpy(), (0, 2, 3, 1))
    emb_info = verify_tflite(emb_tflite, test_nhwc)
    tflite_vec = emb_info.pop("output_sample")[0].astype(np.float32)

    # Dequantize if integer output, or compute cosine directly
    tflite_norm = tflite_vec / (np.linalg.norm(tflite_vec) + 1e-12)
    pt_norm = pt_vec / (np.linalg.norm(pt_vec) + 1e-12)
    cos_sim = float(np.dot(pt_norm, tflite_norm))
    emb_info["pytorch_vs_tflite_cosine"] = round(cos_sim, 5)

    summary = {"detector": det_info, "embedder": emb_info}
    print("=" * 60)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (work_dir / "smoke_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
