import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../models/domain_models.dart';
import 'biometric_matcher.dart';
import 'image_preprocessing.dart';
import 'yolox_decoder.dart';

export 'image_preprocessing.dart'
    show
        CameraFrameFormat,
        CameraPlaneData,
        QualityCheckResult,
        RawCameraFrame;

/// Model çıkarım sonucu (mock veya gerçek 2 aşamalı TFLite hattı).
class ExtractedBiometrics {
  const ExtractedBiometrics({
    required this.primaryEmbedding,
    required this.primaryModality,
    this.secondaryCattleFaceEmbedding,
    required this.inferenceMs,
    required this.modelVersion,
    required this.quality,
    this.detectedBoxes = const [],
    this.framesUsed = 1,
    this.usedMultiFrame3 = false,
  });

  final Float32List primaryEmbedding;
  final BiometricModality primaryModality;
  final Float32List? secondaryCattleFaceEmbedding;
  final int inferenceMs;
  final String modelVersion;
  final QualityCheckResult quality;
  final List<DetectionBox> detectedBoxes;
  final int framesUsed;
  final bool usedMultiFrame3;
}

/// Ortak sözleşmeden (`assets/specs/preprocessing_spec.json`) yüklenen parametreler.
class PreprocessingSpec {
  const PreprocessingSpec({
    required this.detectorSize,
    required this.detectorPadValue,
    required this.confThreshold,
    required this.nmsIouThreshold,
    required this.embedderSize,
    required this.claheEnabled,
    required this.claheClipLimit,
    required this.minWidthPx,
    required this.minHeightPx,
    required this.minLaplacianVar,
  });

  final int detectorSize;
  final int detectorPadValue;
  final double confThreshold;
  final double nmsIouThreshold;
  final int embedderSize;
  final bool claheEnabled;
  final double claheClipLimit;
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
      final roiPrep = map['roi_preprocessing'] as Map<String, dynamic>;
      final clahe = roiPrep['clahe'] as Map<String, dynamic>;
      final emb = map['embedder'] as Map<String, dynamic>;
      final qg = map['quality_gate'] as Map<String, dynamic>;
      return PreprocessingSpec(
        detectorSize: det['input_width'] as int,
        detectorPadValue: (det['pad_value'] as int?) ?? 114,
        confThreshold: (det['conf_threshold'] as num).toDouble(),
        nmsIouThreshold: (det['nms_iou_threshold'] as num).toDouble(),
        embedderSize: emb['input_width'] as int,
        claheEnabled: (clahe['enabled'] as bool?) ?? true,
        claheClipLimit: (clahe['clip_limit'] as num).toDouble(),
        minWidthPx: qg['min_roi_width_px'] as int,
        minHeightPx: qg['min_roi_height_px'] as int,
        minLaplacianVar: (qg['min_laplacian_variance'] as num).toDouble(),
      );
    } catch (_) {
      return const PreprocessingSpec(
        detectorSize: 416,
        detectorPadValue: 114,
        confThreshold: 0.50,
        nmsIouThreshold: 0.45,
        embedderSize: 112,
        claheEnabled: true,
        claheClipLimit: 2.0,
        minWidthPx: 80,
        minHeightPx: 80,
        minLaplacianVar: 60.0,
      );
    }
  }
}

/// Hat A modelleri gelene kadar mock, geldiğinde gerçek TFLite ile çalışan soyutlama.
abstract class BiometricInferenceEngine {
  bool get isMock;
  int get loadedModelCount;
  bool get allFiveModelsLoaded;
  List<String> get loadedModelNames;

  Future<ExtractedBiometrics> extractFromFile({
    required File imageFile,
    required AnimalSpecies species,
  });

  Future<ExtractedBiometrics> extractFromCameraFrame({
    required RawCameraFrame frame,
    required AnimalSpecies species,
  });

  /// `recommended_frames == 3` modlarında ardışık kaliteli kareleri
  /// `BiometricMatcher.computeCentroid(...)` ile birleştirir (MF3 modu).
  Future<ExtractedBiometrics> extractMultiFrameCentroid({
    required List<File> imageFiles,
    required AnimalSpecies species,
  }) async {
    if (imageFiles.isEmpty) {
      throw ArgumentError('En az 1 görsel dosyası gereklidir.');
    }
    if (imageFiles.length == 1) {
      return extractFromFile(imageFile: imageFiles.first, species: species);
    }

    final sw = Stopwatch()..start();
    final extracted = <ExtractedBiometrics>[];
    for (final file in imageFiles.take(3)) {
      extracted.add(await extractFromFile(imageFile: file, species: species));
    }
    sw.stop();

    final qualityPassed = extracted.where((e) => e.quality.passed).toList();
    final pool = qualityPassed.isNotEmpty ? qualityPassed : extracted;
    final primaryModality = pool.first.primaryModality;

    final sameModality = pool
        .where((e) => e.primaryModality == primaryModality)
        .toList();
    final primaryCentroid = BiometricMatcher.computeCentroid(
      sameModality.map((e) => e.primaryEmbedding).toList(),
    );

    final secondaryVecs = pool
        .map((e) => e.secondaryCattleFaceEmbedding)
        .whereType<Float32List>()
        .toList();
    final secondaryCentroid = secondaryVecs.isNotEmpty
        ? BiometricMatcher.computeCentroid(secondaryVecs)
        : null;

    return ExtractedBiometrics(
      primaryEmbedding: primaryCentroid,
      primaryModality: primaryModality,
      secondaryCattleFaceEmbedding: secondaryCentroid,
      inferenceMs: sw.elapsedMilliseconds,
      modelVersion: pool.first.modelVersion,
      quality: pool.first.quality,
      detectedBoxes: pool.first.detectedBoxes,
      framesUsed: pool.length,
      usedMultiFrame3: pool.length >= 3,
    );
  }
}

/// Isolate içinde hazırlanmış tam kare çıktısı (`416x416` letterbox + RGB ham baytlar).
class PreparedCameraFrame {
  const PreparedCameraFrame({
    required this.decodedBytes,
    required this.width,
    required this.height,
    required this.quality,
    required this.letterboxScale,
    required this.padLeft,
    required this.padTop,
    required this.detectorRgbBytes,
    required this.fallbackEmbedderInput,
  });

  final Uint8List decodedBytes;
  final int width;
  final int height;
  final QualityCheckResult quality;
  final double letterboxScale;
  final int padLeft;
  final int padTop;
  final Uint8List detectorRgbBytes;
  final Float32List fallbackEmbedderInput;
}

PreparedCameraFrame _buildPreparedFrameSync(
  img.Image rgb,
  bool applyClahe,
  double minLaplacian,
  int padValue,
) {
  final quality = ImagePreprocessor.checkQuality(
    rgb,
    minLaplacian: minLaplacian,
  );
  final lb = ImagePreprocessor.letterboxRgb(rgb, padValue: padValue);
  final detBytes = ImagePreprocessor.toDetectorUint8Input(lb.image);
  final fallbackInput = ImagePreprocessor.preprocessRoiForEmbedder(
    rgb,
    applyClahe: applyClahe,
  );

  return PreparedCameraFrame(
    decodedBytes: rgb.getBytes(order: img.ChannelOrder.rgb),
    width: rgb.width,
    height: rgb.height,
    quality: quality,
    letterboxScale: lb.scale,
    padLeft: lb.padLeft,
    padTop: lb.padTop,
    detectorRgbBytes: detBytes,
    fallbackEmbedderInput: fallbackInput,
  );
}

/// Canlı kamera karelerini ve dosya görsellerini ana UI thread'ini kilitlemeden
/// arka plan `Isolate`'inde TFLite girişine hazırlar.
class CameraIsolatePreprocessor {
  static Future<PreparedCameraFrame> prepareFromEncodedBytes(
    Uint8List encodedBytes, {
    bool applyClahe = true,
    double minLaplacian = 60.0,
    int padValue = 114,
  }) {
    return Isolate.run(() {
      final decoded = img.decodeImage(encodedBytes);
      if (decoded == null) {
        throw StateError('Görüntü çözümlenemedi.');
      }
      final rgb = decoded.numChannels == 3
          ? decoded
          : decoded.convert(numChannels: 3);
      return _buildPreparedFrameSync(rgb, applyClahe, minLaplacian, padValue);
    });
  }

  /// `YUV420/BGRA → RGB` + `416×416` letterbox (`pad_value: 114`) adımını Isolate'te çalıştırır.
  static Future<PreparedCameraFrame> prepareDetectorInput(
    RawCameraFrame frame, {
    bool applyClahe = true,
    double minLaplacian = 60.0,
    int padValue = 114,
  }) {
    return Isolate.run(() {
      final rgb = ImagePreprocessor.cameraFrameToRgb(frame);
      return _buildPreparedFrameSync(rgb, applyClahe, minLaplacian, padValue);
    });
  }

  /// `ear_tag` maskeleme + `112×112` kırpma + `LAB` `L`-kanalı `CLAHE` adımını Isolate'te çalıştırır.
  static Future<Float32List> prepareEmbedderRoi({
    required PreparedCameraFrame frame,
    required DetectionBox roi,
    required List<DetectionBox> allDetections,
    bool applyClahe = true,
    double claheClipLimit = 2.0,
  }) {
    final relativeEarTags = YoloxDecoder.earTagsRelativeToRoi(roi, allDetections);
    return Isolate.run(() {
      final full = img.Image.fromBytes(
        width: frame.width,
        height: frame.height,
        bytes: frame.decodedBytes.buffer,
        numChannels: 3,
        order: img.ChannelOrder.rgb,
      );
      final x = roi.x1.floor().clamp(0, frame.width - 1);
      final y = roi.y1.floor().clamp(0, frame.height - 1);
      final cropW = roi.width.ceil().clamp(1, frame.width - x);
      final cropH = roi.height.ceil().clamp(1, frame.height - y);
      final cropped = img.copyCrop(full, x: x, y: y, width: cropW, height: cropH);
      return ImagePreprocessor.preprocessRoiForEmbedder(
        cropped,
        earTagBoxesXyxy: relativeEarTags,
        applyClahe: applyClahe,
        claheClipLimit: claheClipLimit,
      );
    });
  }
}

/// Faz 0–3 arası UI & SQLite testleri için `Isolate` + gerçek ön işleme kullanan mock motor.
class MockInferenceEngine extends BiometricInferenceEngine {
  @override
  bool get isMock => true;

  @override
  int get loadedModelCount => 0;

  @override
  bool get allFiveModelsLoaded => false;

  @override
  List<String> get loadedModelNames => const [];

  ExtractedBiometrics _buildMockFromPrepared(
    PreparedCameraFrame prep,
    AnimalSpecies species,
    Stopwatch sw,
  ) {
    final input = prep.fallbackEmbedderInput;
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
      modelVersion: 'mock-v0.3.0',
      quality: prep.quality,
    );
  }

  @override
  Future<ExtractedBiometrics> extractFromFile({
    required File imageFile,
    required AnimalSpecies species,
  }) async {
    final sw = Stopwatch()..start();
    final bytes = await imageFile.readAsBytes();
    final prep = await CameraIsolatePreprocessor.prepareFromEncodedBytes(
      bytes,
      applyClahe: true,
      minLaplacian: 15.0,
    );
    return _buildMockFromPrepared(prep, species, sw);
  }

  @override
  Future<ExtractedBiometrics> extractFromCameraFrame({
    required RawCameraFrame frame,
    required AnimalSpecies species,
  }) async {
    final sw = Stopwatch()..start();
    final prep = await CameraIsolatePreprocessor.prepareDetectorInput(
      frame,
      applyClahe: true,
      minLaplacian: 15.0,
    );
    return _buildMockFromPrepared(prep, species, sw);
  }
}

/// Hat A `.tflite` ağırlıkları `assets/models/` içine eklendiğinde kullanılan
/// 2 aşamalı (YOLOX-Nano -> ROI kırpma + küpe maskeleme + CLAHE -> MobileFaceNet) motor.
typedef RealTfliteBiometricEngine = TfliteInferenceEngine;

class TfliteInferenceEngine extends BiometricInferenceEngine {
  TfliteInferenceEngine._(
    this.detector,
    this._embedders,
    this.spec,
  );

  final Interpreter? detector;
  final Map<BiometricModality, Interpreter> _embedders;
  final PreprocessingSpec spec;

  @override
  bool get isMock => false;

  @override
  int get loadedModelCount => (detector != null ? 1 : 0) + _embedders.length;

  @override
  bool get allFiveModelsLoaded => detector != null && _embedders.length == 4;

  @override
  List<String> get loadedModelNames => [
        if (detector != null) 'yolox_nano_5cls_int8.tflite',
        for (final m in _embedders.keys) 'mfn_${m.dbValue}_int8.tflite',
      ];

  static Future<Interpreter?> _loadAssetInterpreter(
    String assetPath,
  ) async {
    try {
      final options = InterpreterOptions()..threads = 4;
      final interp = await Interpreter.fromAsset(assetPath, options: options);
      options.delete();
      return interp;
    } catch (_) {
      return null;
    }
  }

  /// `assets/models/` altında en az 1 embedder yoksa null döner ve Mock'a düşülür.
  static Future<TfliteInferenceEngine?> tryLoadFromAssets() async {
    final spec = await PreprocessingSpec.loadFromAssets();

    final detector = await _loadAssetInterpreter(
      'assets/models/yolox_nano_5cls_int8.tflite',
    );

    final paths = <BiometricModality, String>{
      BiometricModality.cattleMuzzle: 'assets/models/mfn_cattle_muzzle_int8.tflite',
      BiometricModality.cattleFace: 'assets/models/mfn_cattle_face_int8.tflite',
      BiometricModality.sheepFace: 'assets/models/mfn_sheep_face_int8.tflite',
      BiometricModality.goatFace: 'assets/models/mfn_goat_face_int8.tflite',
    };

    final loaded = <BiometricModality, Interpreter>{};
    for (final entry in paths.entries) {
      final interp = await _loadAssetInterpreter(entry.value);
      if (interp != null) {
        loaded[entry.key] = interp;
      }
    }
    if (loaded.isEmpty) {
      detector?.close();
      return null;
    }
    return TfliteInferenceEngine._(
      detector,
      loaded,
      spec,
    );
  }

  @override
  Future<ExtractedBiometrics> extractFromFile({
    required File imageFile,
    required AnimalSpecies species,
  }) async {
    final sw = Stopwatch()..start();
    final bytes = await imageFile.readAsBytes();
    final prep = await CameraIsolatePreprocessor.prepareFromEncodedBytes(
      bytes,
      applyClahe: spec.claheEnabled,
      minLaplacian: spec.minLaplacianVar,
      padValue: spec.detectorPadValue,
    );
    return _extractFromPrepared(prep, species, sw);
  }

  @override
  Future<ExtractedBiometrics> extractFromCameraFrame({
    required RawCameraFrame frame,
    required AnimalSpecies species,
  }) async {
    final sw = Stopwatch()..start();
    final prep = await CameraIsolatePreprocessor.prepareDetectorInput(
      frame,
      applyClahe: spec.claheEnabled,
      minLaplacian: spec.minLaplacianVar,
      padValue: spec.detectorPadValue,
    );
    return _extractFromPrepared(prep, species, sw);
  }

  Future<ExtractedBiometrics> _extractFromPrepared(
    PreparedCameraFrame prep,
    AnimalSpecies species,
    Stopwatch sw,
  ) async {
    final detections = detector != null
        ? _runDetector(prep)
        : const <DetectionBox>[];

    final defaultModality = switch (species) {
      AnimalSpecies.cattle => BiometricModality.cattleMuzzle,
      AnimalSpecies.sheep => BiometricModality.sheepFace,
      AnimalSpecies.goat => BiometricModality.goatFace,
    };

    if (species == AnimalSpecies.cattle && detections.isNotEmpty) {
      final muzzleBox = _bestBoxFor(detections, DetectorClass.cattleMuzzle);
      final faceBox = _bestBoxFor(detections, DetectorClass.cattleFace);

      Float32List? muzzleVec;
      if (muzzleBox != null && _embedders.containsKey(BiometricModality.cattleMuzzle)) {
        muzzleVec = await _runEmbedderOnRoi(
          prep: prep,
          roi: muzzleBox,
          allDetections: detections,
          modality: BiometricModality.cattleMuzzle,
        );
      }

      Float32List? faceVec;
      if (faceBox != null && _embedders.containsKey(BiometricModality.cattleFace)) {
        faceVec = await _runEmbedderOnRoi(
          prep: prep,
          roi: faceBox,
          allDetections: detections,
          modality: BiometricModality.cattleFace,
        );
      }

      if (muzzleVec != null || faceVec != null) {
        sw.stop();
        return ExtractedBiometrics(
          primaryEmbedding: muzzleVec ?? faceVec!,
          primaryModality: muzzleVec != null
              ? BiometricModality.cattleMuzzle
              : BiometricModality.cattleFace,
          secondaryCattleFaceEmbedding: muzzleVec != null ? faceVec : null,
          inferenceMs: sw.elapsedMilliseconds,
          modelVersion: 'tflite-int8',
          quality: prep.quality,
          detectedBoxes: detections,
        );
      }
    }

    final targetClass = switch (species) {
      AnimalSpecies.cattle => DetectorClass.cattleMuzzle,
      AnimalSpecies.sheep => DetectorClass.sheepFace,
      AnimalSpecies.goat => DetectorClass.goatFace,
    };
    final matchedBox = _bestBoxFor(detections, targetClass);

    final Float32List vec;
    if (matchedBox != null) {
      vec = await _runEmbedderOnRoi(
        prep: prep,
        roi: matchedBox,
        allDetections: detections,
        modality: defaultModality,
      );
    } else {
      vec = _runEmbedderTensor(defaultModality, prep.fallbackEmbedderInput);
    }
    sw.stop();

    return ExtractedBiometrics(
      primaryEmbedding: vec,
      primaryModality: defaultModality,
      inferenceMs: sw.elapsedMilliseconds,
      modelVersion: 'tflite-int8',
      quality: prep.quality,
      detectedBoxes: detections,
    );
  }

  List<DetectionBox> _runDetector(PreparedCameraFrame prep) {
    final det = detector!;
    final inTensor = det.getInputTensor(0);
    if (inTensor.type == TensorType.float32) {
      final f = Float32List(prep.detectorRgbBytes.length);
      for (var i = 0; i < f.length; i++) {
        f[i] = prep.detectorRgbBytes[i].toDouble();
      }
      inTensor.data = f.buffer.asUint8List();
    } else {
      inTensor.data = prep.detectorRgbBytes;
    }

    det.invoke();

    final outBytes = det.getOutputTensor(0).data;
    final outFloats = ByteData.sublistView(outBytes);
    final stride = 5 + YoloxDecoder.numClasses;
    final rawRows = List<List<double>>.generate(
      YoloxDecoder.totalAnchors,
      (anchorIdx) {
        final baseOffset = anchorIdx * stride * 4;
        return List<double>.generate(
          stride,
          (c) => outFloats.getFloat32(baseOffset + c * 4, Endian.host),
        );
      },
    );
    return YoloxDecoder.decodeAndNms(
      rawOutput: rawRows,
      letterbox: LetterboxResult(
        image: img.Image(width: 1, height: 1),
        scale: prep.letterboxScale,
        padLeft: prep.padLeft,
        padTop: prep.padTop,
        srcWidth: prep.width,
        srcHeight: prep.height,
      ),
      confThreshold: spec.confThreshold,
      nmsIouThreshold: spec.nmsIouThreshold,
      applySigmoid: true,
    );
  }

  /// Doğrudan `[112, 112, 3]` normalize edilmiş tensör üzerinde embedding çıkarımı çalıştırır
  /// (Altın referans / cihaz hız testi için).
  Float32List runEmbedderOnNormalizedTensor(
    BiometricModality modality,
    Float32List inputFlat,
  ) => _runEmbedderTensor(modality, inputFlat);

  Future<Float32List> _runEmbedderOnRoi({
    required PreparedCameraFrame prep,
    required DetectionBox roi,
    required List<DetectionBox> allDetections,
    required BiometricModality modality,
  }) async {
    final tensor = await CameraIsolatePreprocessor.prepareEmbedderRoi(
      frame: prep,
      roi: roi,
      allDetections: allDetections,
      applyClahe: spec.claheEnabled,
      claheClipLimit: spec.claheClipLimit,
    );
    return _runEmbedderTensor(modality, tensor);
  }

  Float32List _runEmbedderTensor(
    BiometricModality modality,
    Float32List inputFlat,
  ) {
    final interpreter = _embedders[modality];
    if (interpreter == null) {
      throw StateError('${modality.dbValue} için .tflite modeli yüklenmedi.');
    }
    interpreter.getInputTensor(0).data = inputFlat.buffer.asUint8List(
      inputFlat.offsetInBytes,
      inputFlat.lengthInBytes,
    );
    interpreter.invoke();

    final outBytes = interpreter.getOutputTensor(0).data;
    final bd = ByteData.sublistView(outBytes);
    final vec = Float32List(512);
    for (var i = 0; i < 512; i++) {
      vec[i] = bd.getFloat32(i * 4, Endian.host);
    }
    return l2Normalize(vec);
  }

  DetectionBox? _bestBoxFor(List<DetectionBox> boxes, DetectorClass target) {
    for (final b in boxes) {
      if (b.detectorClass == target) return b;
    }
    return null;
  }

  void dispose() {
    detector?.close();
    for (final interpreter in _embedders.values) {
      interpreter.close();
    }
  }
}
