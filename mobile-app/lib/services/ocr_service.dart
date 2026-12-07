import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

/// Resmî kimlik belgesinden/pasaporttan tamamen çevrimdışı küpe numarası çıkaran OCR yardımcısı.
class OfflineOcrService {
  static final RegExp _trTagRegex = RegExp(
    r'TR[\s\-]?\d{2}[\s\-]?\d{6,10}',
    caseSensitive: false,
  );
  static final RegExp _digitsFallbackRegex = RegExp(r'\b\d{10,14}\b');

  /// Görüntüden küpe numarası adayını okur; başarısız olursa null döner (kullanıcı elle girebilir).
  Future<String?> extractEarTagFromImagePath(String imagePath) async {
    final recognizer = TextRecognizer(script: TextRecognitionScript.latin);
    try {
      final inputImage = InputImage.fromFilePath(imagePath);
      final recognized = await recognizer.processImage(inputImage);
      final fullText = recognized.text;

      final trMatch = _trTagRegex.firstMatch(fullText);
      if (trMatch != null) {
        return trMatch.group(0)!.toUpperCase().replaceAll(RegExp(r'\s+'), '');
      }

      final digitsMatch = _digitsFallbackRegex.firstMatch(fullText);
      if (digitsMatch != null) {
        return 'TR${digitsMatch.group(0)}';
      }
      return null;
    } catch (_) {
      return null;
    } finally {
      await recognizer.close();
    }
  }
}
