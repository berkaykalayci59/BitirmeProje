import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../models/domain_models.dart';

/// Görsel kalite kapısı sonucu (kayıt ve sorgu öncesi netlik/boyut kontrolü).
class QualityCheckResult {
  const QualityCheckResult({
    required this.passed,
    required this.width,
    required this.height,
    required this.laplacianVariance,
    required this.meanBrightness,
    this.reason,
  });

  final bool passed;
  final int width;
  final int height;
  final double laplacianVariance;
  final double meanBrightness;
  final String? reason;
}

/// Model çıkarım sonucu (şimdilik mock veya gerçek TFLite modeli).
class ExtractedBiometrics {
  const ExtractedBiometrics({
    required this.primaryEmbedding,
    required this.primaryModality,
    this.secondaryCattleFaceEmbedding,
    required this.inferenceMs,
    required this.modelVersion,
    required this.quality,
  });

  final Float32List primaryEmbedding;
  final BiometricModality primaryModality;
  final Float32List? secondaryCattleFaceEmbedding;
  final int inferenceMs;
  final String modelVersion;
  final QualityCheckResult quality;
}

/// Ortak sözleşmeden yüklenen ön işleme parametreleri.
class PreprocessingSpec {
  const PreprocessingSpec({
    required this.detectorSize,
    required this.embedderSize,
    required this.minWidthPx,
    required this.minHeightPx,
    required this.minLaplacianVar,
  });

  final int detectorSize;
  final int embedderSize;
  final int minWidthPx;
  final int minHeightPx;
  final double minLaplacianVar;

  static Future<PreprocessingSpec> loadFromAssets() async {
    try {
      final raw = await rootBundle.loadString(
        'assets/specs/preprocessing_spec.json',
      );
      final map = jsonDecode(raw) as Map<String, dynamic>;
      final det = map['detector'] as Map<String, dynamic>;
      final emb = map['embedder'] as Map<String, dynamic>;
      final qg = map['quality_gate'] as Map<String, dynamic>;
      return PreprocessingSpec(
        detectorSize: det['input_width'] as int,
        embedderSize: emb['input_width'] as int,
        minWidthPx: qg['min_roi_width_px'] as int,
        minHeightPx: qg['min_roi_height_px'] as int,
        minLaplacianVar: (qg['min_laplacian_variance'] as num).toDouble(),
      );
    } catch (_) {
      return const PreprocessingSpec(
        detectorSize: 416,
        embedderSize: 112,
        minWidthPx: 80,
        minHeightPx: 80,
        minLaplacianVar: 60.0,
      );
    }
  }
}

/// Görsel kalite kapısı ve `112×112` RGB normalizasyon yardımcıları.
class ImagePreprocessor {
  static QualityCheckResult checkQuality(
    img.Image image, {
    int minWidth = 80,
    int minHeight = 80,
    double minLaplacian = 25.0,
  }) {
    if (image.width < minWidth || image.height < minHeight) {
      return QualityCheckResult(
        passed: false,
        width: image.width,
        height: image.height,
        laplacianVariance: 0,
        meanBrightness: 0,
        reason: 'Görüntü çözünürlüğü çok düşük (${image.width}x${image.height}).',
      );
    }

    final sample = img.copyResize(image, width: 112, height: 112);
    var brightnessSum = 0.0;
    final gray = List<double>.filled(112 * 112, 0);

    for (var y = 0; y < 112; y++) {
      for (var x = 0; x < 112; x++) {
        final px = sample.getPixel(x, y);
        final lum = 0.299 * px.r + 0.587 * px.g + 0.114 * px.b;
        gray[y * 112 + x] = lum;
        brightnessSum += lum;
      }
    }

    final meanBrightness = brightnessSum / (112 * 112);

    // 3x3 Laplacian yanıt varyansı (bulanıklık tespiti)
    var lapSum = 0.0;
    var lapSqSum = 0.0;
    var count = 0;
    for (var y = 1; y < 111; y++) {
      for (var x = 1; x < 111; x++) {
        final center = gray[y * 112 + x];
        final lap =
            gray[(y - 1) * 112 + x] +
            gray[(y + 1) * 112 + x] +
            gray[y * 112 + (x - 1)] +
            gray[y * 112 + (x + 1)] -
            4.0 * center;
        lapSum += lap;
        lapSqSum += lap * lap;
        count++;
      }
    }
    final lapMean = lapSum / count;
    final lapVar = (lapSqSum / count) - (lapMean * lapMean);

    if (meanBrightness < 30) {
      return QualityCheckResult(
        passed: false,
        width: image.width,
        height: image.height,
        laplacianVariance: lapVar,
        meanBrightness: meanBrightness,
        reason: 'Görüntü çok karanlık; lütfen el fenerini açın.',
      );
    }
    if (lapVar < minLaplacian) {
      return QualityCheckResult(
        passed: false,
        width: image.width,
        height: image.height,
        laplacianVariance: lapVar,
        meanBrightness: meanBrightness,
        reason: 'Görüntü bulanık; kamerayı sabit tutup tekrar deneyin.',
      );
    }

    return QualityCheckResult(
      passed: true,
      width: image.width,
      height: image.height,
      laplacianVariance: lapVar,
      meanBrightness: meanBrightness,
    );
  }

  /// Ortak sözleşmeye uygun `(pixel - 127.5) / 128.0` NHWC `112×112×3` tensör üretimi.
  static Float32List toNormalizedInput112(img.Image source) {
    final resized = img.copyResize(
      source,
      width: 112,
      height: 112,
      interpolation: img.Interpolation.linear,
    );
    final tensor = Float32List(112 * 112 * 3);
    var idx = 0;
    for (var y = 0; y < 112; y++) {
      for (var x = 0; x < 112; x++) {
        final px = resized.getPixel(x, y);
        tensor[idx++] = (px.r - 127.5) / 128.0;
        tensor[idx++] = (px.g - 127.5) / 128.0;
        tensor[idx++] = (px.b - 127.5) / 128.0;
      }
    }
    return tensor;
  }
}

/// Hat A modelleri gelene kadar mock, geldiğinde gerçek TFLite ile çalışan soyutlama.
abstract class BiometricInferenceEngine {
  bool get isMock;

  Future<ExtractedBiometrics> extractFromFile({
    required File imageFile,
    required AnimalSpecies species,
  });
}

/// Faz 0–3 arası UI & SQLite testleri için deterministik piksel tabanlı vektör üreticisi.
/// Aynı fotoğraf (veya benzer renk dağılımlı kare) yakın vektörler üretir.
class MockInferenceEngine implements BiometricInferenceEngine {
  @override
  bool get isMock => true;

  @override
  Future<ExtractedBiometrics> extractFromFile({
    required File imageFile,
    required AnimalSpecies species,
  }) async {
    final sw = Stopwatch()..start();
    final bytes = await imageFile.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw StateError('Görüntü çözümlenemedi: ${imageFile.path}');
    }

    final quality = ImagePreprocessor.checkQuality(decoded, minLaplacian: 15.0);
    final input = ImagePreprocessor.toNormalizedInput112(decoded);

    // 112x112x3 girişten deterministik 512-d özet vektör (test/geliştirme amaçlı)
    final raw = Float32List(512);
    final stride = math.max(1, input.length ~/ 512);
    for (var i = 0; i < 512; i++) {
      var acc = 0.0;
      final start = (i * stride) % input.length;
      for (var k = 0; k < stride; k++) {
        acc += input[(start + k) % input.length];
      }
      raw[i] = acc / stride;
    }
    final normalized = l2Normalize(raw);
    sw.stop();

    final modality = switch (species) {
      AnimalSpecies.cattle => BiometricModality.cattleMuzzle,
      AnimalSpecies.sheep => BiometricModality.sheepFace,
      AnimalSpecies.goat => BiometricModality.goatFace,
    };

    return ExtractedBiometrics(
      primaryEmbedding: normalized,
      primaryModality: modality,
      inferenceMs: sw.elapsedMilliseconds,
      modelVersion: 'mock-v0.1.0',
      quality: quality,
    );
  }
}

/// Hat A `.tflite` ağırlıkları `assets/models/` içine eklendiğinde kullanılacak gerçek motor.
class TfliteInferenceEngine implements BiometricInferenceEngine {
  TfliteInferenceEngine._(this._embedders);

  final Map<BiometricModality, Interpreter> _embedders;

  @override
  bool get isMock => false;

  /// `assets/models/` altında model dosyaları yoksa null döner ve Mock'a düşülür.
  static Future<TfliteInferenceEngine?> tryLoadFromAssets() async {
    final paths = <BiometricModality, String>{
      BiometricModality.cattleMuzzle: 'assets/models/mfn_cattle_muzzle_int8.tflite',
      BiometricModality.cattleFace: 'assets/models/mfn_cattle_face_int8.tflite',
      BiometricModality.sheepFace: 'assets/models/mfn_sheep_face_int8.tflite',
      BiometricModality.goatFace: 'assets/models/mfn_goat_face_int8.tflite',
    };

    final loaded = <BiometricModality, Interpreter>{};
    for (final entry in paths.entries) {
      try {
        loaded[entry.key] = await Interpreter.fromAsset(entry.value);
      } catch (_) {
        // Henüz model eklenmemişse atla
      }
    }
    if (loaded.isEmpty) return null;
    return TfliteInferenceEngine._(loaded);
  }

  @override
  Future<ExtractedBiometrics> extractFromFile({
    required File imageFile,
    required AnimalSpecies species,
  }) async {
    final sw = Stopwatch()..start();
    final bytes = await imageFile.readAsBytes();
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw StateError('Görüntü çözümlenemedi: ${imageFile.path}');
    }
    final quality = ImagePreprocessor.checkQuality(decoded);
    final modality = switch (species) {
      AnimalSpecies.cattle => BiometricModality.cattleMuzzle,
      AnimalSpecies.sheep => BiometricModality.sheepFace,
      AnimalSpecies.goat => BiometricModality.goatFace,
    };

    final interpreter = _embedders[modality];
    if (interpreter == null) {
      throw StateError('${modality.dbValue} için .tflite modeli yüklenmedi.');
    }

    final inputFlat = ImagePreprocessor.toNormalizedInput112(decoded);
    final input4d = inputFlat.reshape([1, 112, 112, 3]);
    final output = List.filled(512, 0.0).reshape([1, 512]);
    interpreter.run(input4d, output);
    sw.stop();

    final rawList = (output[0] as List).cast<num>();
    final vec = Float32List(512);
    for (var i = 0; i < 512; i++) {
      vec[i] = rawList[i].toDouble();
    }

    return ExtractedBiometrics(
      primaryEmbedding: l2Normalize(vec),
      primaryModality: modality,
      inferenceMs: sw.elapsedMilliseconds,
      modelVersion: 'tflite-int8',
      quality: quality,
    );
  }

  void dispose() {
    for (final interpreter in _embedders.values) {
      interpreter.close();
    }
  }
}
