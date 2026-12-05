# Değerlendirme ve Doğrulama (eval)

- **Altın Referans Testi:** Python ile Dart/Flutter `512-d` embedding vektörleri arasındaki kosinüs benzerliği `> 0.995` olmalıdır.
- **Açık Küme (Open-Set) Kalibrasyonu:** Bilinen test kimlikleri vs eğitim dışı yabancı bireyler üzerinden tür bazlı eşik (`τ`) ve sığır burun+yüz füzyon katsayıları (`~0.70 / 0.30`) belirlenir.
- **Saha Testi Logları:** Tur 1 (Gün 0 kayıt) ve Tur 2 (7–14 gün sonrası küpe gizli sorgu + negatif eşleştirme) metrik raporları.
