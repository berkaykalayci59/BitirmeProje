import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

/// Sığır pasaportu / kimlik belgesi OCR ayrıştırma sonucu.
class PassportParseResult {
  const PassportParseResult({
    this.earTagNo,
    this.birthDate,
    this.gender,
    this.breed,
    this.notes,
    required this.rawText,
  });

  final String? earTagNo;
  final String? birthDate; // YYYY-MM-DD
  final String? gender;    // 'female' | 'male'
  final String? breed;
  final String? notes;     // Anne küpe no / pasaport seri no
  final String rawText;

  bool get hasAnyField =>
      earTagNo != null ||
      birthDate != null ||
      gender != null ||
      breed != null ||
      notes != null;
}

/// Saf Dart pasaport OCR metin ayrıştırıcısı (sadece Sığır kayıt akışında kullanılır).
class PassportOcrParser {
  static final RegExp _trTagRegex = RegExp(
    r'TR[\s\-]?\d{2}[\s\-]?\d{6,10}',
    caseSensitive: false,
  );
  static final RegExp _digitsFallbackRegex = RegExp(r'\b\d{10,14}\b');
  static final RegExp _dateRegex = RegExp(
    r'\b(\d{2})[./](\d{2})[./](\d{4})\b',
  );
  static final RegExp _serialRegex = RegExp(
    r'(?:pasaport\s*(?:seri)?\s*(?:no)?|seri\s*(?:no)?)\s*[:.\-]?\s*([A-Z0-9\-]{4,16})',
    caseSensitive: false,
  );

  static const Map<String, String> _breedKeywords = {
    'holstein': 'Holstein',
    'simental': 'Simental',
    'simmental': 'Simental',
    'montofon': 'Montofon',
    'esmer': 'Esmer',
    'yerli kara': 'Yerli Kara',
    'sarole': 'Şarole',
    'şarole': 'Şarole',
    'limuzin': 'Limuzin',
    'angus': 'Angus',
    'jersey': 'Jersey',
    'melez': 'Melez',
  };

  /// Türkçe karakterleri büyük/küçük harf tutarsızlığı olmadan normalize eder.
  static String _normTr(String input) {
    return input
        .replaceAll('İ', 'i')
        .replaceAll('I', 'ı')
        .replaceAll('\u0307', '')
        .toLowerCase();
  }

  static String _cleanTrTag(String raw) {
    return raw.toUpperCase().replaceAll(RegExp(r'[\s\-]+'), '');
  }

  static PassportParseResult parse(String rawText) {
    final normalizedFull = _normTr(rawText);
    final lines = rawText
        .split(RegExp(r'\r?\n'))
        .map((l) => l.trim())
        .where((l) => l.isNotEmpty)
        .toList();

    // 1. Anne küpe no (notes için) ve hayvanın kendi küpe no'su (TR ile başlayan ilk kod)
    String? motherTag;
    for (final line in lines) {
      final normLine = _normTr(line);
      if (normLine.contains('anne') || normLine.contains('ana ')) {
        final m = _trTagRegex.firstMatch(line);
        if (m != null) {
          motherTag = _cleanTrTag(m.group(0)!);
          break;
        }
      }
    }

    String? earTagNo;
    final allTrMatches = _trTagRegex.allMatches(rawText).toList();
    for (final m in allTrMatches) {
      final candidate = _cleanTrTag(m.group(0)!);
      if (motherTag != null && candidate == motherTag && allTrMatches.length > 1) {
        continue;
      }
      earTagNo = candidate;
      break;
    }
    earTagNo ??= allTrMatches.isNotEmpty
        ? _cleanTrTag(allTrMatches.first.group(0)!)
        : null;

    // 2. Doğum tarihi (GG.AA.YYYY veya GG/AA/YYYY -> YYYY-MM-DD)
    String? birthDate;
    for (final line in lines) {
      final normLine = _normTr(line);
      if (normLine.contains('dogum') || normLine.contains('doğum')) {
        birthDate = _extractValidIsoDate(line);
        if (birthDate != null) break;
      }
    }
    birthDate ??= _extractValidIsoDate(rawText);

    // 3. Cinsiyet (Dişi / Erkek -> female / male)
    String? gender;
    if (RegExp(r'\b(dişi|disi)\b').hasMatch(normalizedFull)) {
      gender = 'female';
    } else if (RegExp(r'\berkek\b').hasMatch(normalizedFull)) {
      gender = 'male';
    }

    // 4. Irk eşleştirme
    String? breed;
    for (final entry in _breedKeywords.entries) {
      if (normalizedFull.contains(entry.key)) {
        breed = entry.value;
        break;
      }
    }

    // 5. Pasaport seri no + anne küpe no -> notes
    final notesParts = <String>[];
    if (motherTag != null) {
      notesParts.add('Anne Küpe No: $motherTag');
    }
    for (final line in lines) {
      final serialMatch = _serialRegex.firstMatch(_normTr(line));
      if (serialMatch != null) {
        final origMatch = _serialRegex.firstMatch(line);
        final val = (origMatch?.group(1) ?? serialMatch.group(1) ?? '').trim();
        if (val.isNotEmpty && val != earTagNo) {
          notesParts.add('Pasaport Seri No: ${val.toUpperCase()}');
          break;
        }
      }
    }

    return PassportParseResult(
      earTagNo: earTagNo,
      birthDate: birthDate,
      gender: gender,
      breed: breed,
      notes: notesParts.isEmpty ? null : notesParts.join(' • '),
      rawText: rawText,
    );
  }

  static String? _extractValidIsoDate(String text) {
    for (final m in _dateRegex.allMatches(text)) {
      final day = int.tryParse(m.group(1)!);
      final month = int.tryParse(m.group(2)!);
      final year = int.tryParse(m.group(3)!);
      if (day == null || month == null || year == null) continue;
      if (year < 1990 || year > 2099 || month < 1 || month > 12 || day < 1 || day > 31) {
        continue;
      }
      final dt = DateTime.tryParse(
        '${year.toString().padLeft(4, '0')}-'
        '${month.toString().padLeft(2, '0')}-'
        '${day.toString().padLeft(2, '0')}',
      );
      if (dt != null && dt.year == year && dt.month == month && dt.day == day) {
        return '${year.toString().padLeft(4, '0')}-'
            '${month.toString().padLeft(2, '0')}-'
            '${day.toString().padLeft(2, '0')}';
      }
    }
    return null;
  }
}

/// Resmî kimlik belgesinden/pasaporttan tamamen çevrimdışı OCR okuma servisi.
class OfflineOcrService {
  /// Sığır pasaportu görselinden tüm yapılandırılmış alanları okur.
  Future<PassportParseResult> scanPassportFromImagePath(String imagePath) async {
    final recognizer = TextRecognizer(script: TextRecognitionScript.latin);
    try {
      final inputImage = InputImage.fromFilePath(imagePath);
      final recognized = await recognizer.processImage(inputImage);
      return PassportOcrParser.parse(recognized.text);
    } catch (_) {
      return const PassportParseResult(rawText: '');
    } finally {
      await recognizer.close();
    }
  }

  /// Görüntüden küpe numarası adayını okur; başarısız olursa null döner (kullanıcı elle girebilir).
  Future<String?> extractEarTagFromImagePath(String imagePath) async {
    final recognizer = TextRecognizer(script: TextRecognitionScript.latin);
    try {
      final inputImage = InputImage.fromFilePath(imagePath);
      final recognized = await recognizer.processImage(inputImage);
      final fullText = recognized.text;

      final parsed = PassportOcrParser.parse(fullText);
      if (parsed.earTagNo != null) return parsed.earTagNo;

      final digitsMatch = PassportOcrParser._digitsFallbackRegex.firstMatch(fullText);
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
