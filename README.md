# Akıllı Sürü Yönetim Sistemi (TÜBİTAK 2209-B)

Sığır (burun + yüz), koyun (yüz) ve keçiyi (yüz) internet bağlantısı olmadan akıllı telefon kamerasıyla tanıyan, eşik altı güvenli ret (open-set rejection) ve çevrimdışı sürü sağlık/aşı takibi sunan açık kaynak mobil sistem.

## Klasör Yapısı

- `ai-pipeline/` — **Hat A:** Veri hazırlama, kimlik-ayrık (identity-disjoint) bölünme, CLAHE + küpe maskeleme, YOLOX-Nano (Apache 2.0) eğitimi, 4 ayrı `MobileFaceNet + CurricularFace` modeli ve TFLite INT8 dışa aktarımı.
- `mobile-app/` — **Hat B:** Çevrimdışı Flutter mobil uygulaması (`tflite_flutter`, şifreli SQLite `sqflite_sqlcipher`, yerel bildirimler, KVKK onay ve offline OCR/kayıt akışı).
- `eval/` — **Ortak:** Altın referans (Python ↔ Dart vektör uyumu `> 0.995`), Top-1, TAR@FAR/TRR açık küme değerlendirme ve cihaz hız/boyut benchmark scriptleri.
- `docs/` — **Ortak Sözleşme:** `preprocessing_spec.json`, `db_schema.sql` ve mimari kararlar.

## Temel Hedefler & Kurallar

- **Lisans Uyumu:** Üretim hattında yalnızca **Apache 2.0 / MIT / BSD** uyumlu modeller kullanılır (`YOLOX-Nano`). AGPL-3.0/GPL ağırlıklar ürüne dahil edilmez.
- **Sayısal Hedefler:** Toplam model boyutu `< 30 MB` | Çıkarım süresi `< 300 ms` | `Top-1 ≥ %90` | `FAR < %3` | `TRR ≥ %90`.
- **Veri Kuralı:** Sığır burun izi eğitiminde yatay çevirme (`HorizontalFlip`) **uygulanmaz**.
