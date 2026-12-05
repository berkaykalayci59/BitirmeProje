# Faz 0 — Ortak Başlangıç Kontrol Listesi (Hafta 1–2)

## 1. İdari, Etik ve Saha Hazırlıkları (Ortak)
- [ ] **Düzce Ünv. HADYEK Başvurusu:** Temassız optik fotoğraf çekimi (yemlikte doğal duruş, zorlayıcı sabitleme yok) için *"Etik Kurul Onayı Gerektirmez / Muafiyet Belgesi"* dilekçesi verilir.
- [ ] **İnsan Katılımcı / Anket Etiği:** Çiftlik personelinden alınacak kullanılabilirlik/memnuniyet geri bildirimi için sadece *Bilgilendirilmiş Gönüllü Olur Formu* mu yeterli yoksa ek etik kurul kararı gerekir mi Dr. Öğr. Üyesi Büşra Takgil ile netleştirilir.
- [ ] **ÜniBim Bilişim Görüşmesi:** Sanayi danışmanı bilgilerinin formda tamamlandığı teyit edilir; teslim formatı (bağımsız Flutter uygulaması + Apache 2.0 `.tflite` ağırlıkları + `model_metadata.json` + entegrasyon kılavuzu) yazılı/sözlü netleştirilir.
- [ ] **Çiftlik Protokolü:** Düzce'de en az **45+ hayvan** (15 sığır, 15 koyun, 15 keçi) bulunduran ve **7–14 gün arayla** iki ziyaret + açık veri seti paylaşımı iznine uygun işletmeyle protokol taslağı hazırlanır. Negatif test (`FAR < %3`) için ek **300+ yabancı çift/deneme** planlanır.
- [ ] **EVREN Testi (`evren.ssyz.org.tr`):** İki ekip üyesi de e-Devlet ile giriş yapar; özel PyTorch (`YOLOX-Nano` + `MobileFaceNet + CurricularFace`) eğitim desteği kontrol edilir (yoksa eğitim RTX 3050 + Colab T4'e alınır).

## 2. GitHub ve Ortak Geliştirme Akışı
1. GitHub'da boş bir depo açılır (ör. `akilli-suru-yonetim-sistemi`).
2. Bu klasörden ilk push yapılır:
   ```powershell
   git remote add origin <GITHUB_REPO_URL>
   git push -u origin main
   ```
3. Arkadaşın (`Hat A`) depoyu klonlar; ikiniz ayrı branch'lerde çalışırsınız:
   - **Hat A (AI & Veri):** `hat-a/...` branch'leri (`ai-pipeline/`, `eval/`)
   - **Hat B (Mobil & DB):** `hat-b/...` branch'leri (`mobile-app/`)
4. **Kural:** Ham veri setleri, `.pt`/`.pth`/`.onnx`/`.tflite` ağırlıkları ve `.apk`/`.db` dosyaları GitHub'a **pushlanmaz** (`.gitignore` korumalı). Modeller Google Drive / EVREN üzerinden paylaşılır.

## 3. Ortak Sözleşmeler (Faz 0 Çıkış Kapısı İçin)
- `docs/preprocessing_spec.json` — Ön işleme, CLAHE (`LAB`/`L`), küpe maskeleme, `112×112` normalizasyon ve `HorizontalFlip` yasakları
- `docs/model_metadata.example.json` — Hat A'nın üreteceği ve Hat B'nin telefona yükleyeceği model/eşik sözleşmesi
- `docs/db_schema.sql` — Şifreli yerel SQLite şeması
- **Hafta 2 Ortak Test:** Eğitimsiz boş `YOLOX-Nano` + `MobileFaceNet` -> `TFLite INT8` dönüşümü ve Android'de duman testi.
