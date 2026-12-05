# AI Pipeline (Hat A)

Bu klasör veri hazırlama, eğitim ve TFLite INT8 dışa aktarım kodlarını içerir.

## Önerilen Alt Klasörler

- `configs/` — Eğitim ve augmentasyon ayarları (`HorizontalFlip` sığır burun için kapalı).
- `datasets/` — İndirme, kimlik-ayrık (`identity-disjoint` %70/%15/%15) bölünme ve CLAHE/küpe maskeleme scriptleri.
- `detector/` — YOLOX-Nano (Apache 2.0, `416x416`, 5 sınıf: `cattle_muzzle`, `cattle_face`, `sheep_face`, `goat_face`, `ear_tag`).
- `embedder/` — 4 ayrıştırılmış `MobileFaceNet + CurricularFace` (`112x112x3` → `512-d` L2-normalize).
- `export/` — `PyTorch -> ONNX -> onnx2tf -> TFLite INT8` dönüşümü ve `model_metadata.json` üretimi.

> Not: Python 3.10 veya 3.11 sanal ortamı kullanılması önerilir (`onnx2tf` / TensorFlow uyumluluğu için).
