import 'dart:math' as math;

import 'image_preprocessing.dart';

/// YOLOX-Nano 5 sınıf sözleşmesi (`docs/preprocessing_spec.json`).
enum DetectorClass {
  cattleMuzzle(0, 'cattle_muzzle'),
  cattleFace(1, 'cattle_face'),
  sheepFace(2, 'sheep_face'),
  goatFace(3, 'goat_face'),
  earTag(4, 'ear_tag');

  const DetectorClass(this.classId, this.name);
  final int classId;
  final String name;

  static DetectorClass? fromId(int id) {
    for (final c in DetectorClass.values) {
      if (c.classId == id) return c;
    }
    return null;
  }
}

/// Orijinal görüntü koordinatlarında tespit edilen ROI / küpe kutusu.
class DetectionBox {
  const DetectionBox({
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.confidence,
    required this.detectorClass,
  });

  final double x1;
  final double y1;
  final double x2;
  final double y2;
  final double confidence;
  final DetectorClass detectorClass;

  double get width => math.max(0.0, x2 - x1);
  double get height => math.max(0.0, y2 - y1);
  double get area => width * height;
}

/// YOLOX-Nano `[1, 3549, 10]` (416x416, strides [8, 16, 32], 5 sınıf) çıkış çözücüsü + NMS.
class YoloxDecoder {
  static const List<int> strides = [8, 16, 32];
  static const int totalAnchors = 52 * 52 + 26 * 26 + 13 * 13; // 3549
  static const int numClasses = 5;

  /// Ham YOLOX çıkışını (`[3549][10]`) çözer, letterbox koordinatını orijinal
  /// görüntüye geri eşler ve NMS uygular.
  static List<DetectionBox> decodeAndNms({
    required List<List<double>> rawOutput,
    required LetterboxResult letterbox,
    double confThreshold = 0.50,
    double nmsIouThreshold = 0.45,
    bool applyGridAndExpDecode = true,
    bool applySigmoid = false,
  }) {
    if (rawOutput.length != totalAnchors) {
      throw ArgumentError(
        'YOLOX çıktı boyutu $totalAnchors bekleniyordu, gelen: ${rawOutput.length}',
      );
    }

    final candidates = <DetectionBox>[];
    var anchorIdx = 0;

    for (final stride in strides) {
      final gridSize = 416 ~/ stride;
      for (var gy = 0; gy < gridSize; gy++) {
        for (var gx = 0; gx < gridSize; gx++) {
          final row = rawOutput[anchorIdx++];
          if (row.length < 5 + numClasses) continue;

          final objScore = _toProb(row[4], forceSigmoid: applySigmoid);
          if (objScore < confThreshold) continue;

          var bestCls = -1;
          var bestClsScore = 0.0;
          for (var c = 0; c < numClasses; c++) {
            final clsProb = _toProb(row[5 + c], forceSigmoid: applySigmoid);
            if (clsProb > bestClsScore) {
              bestClsScore = clsProb;
              bestCls = c;
            }
          }

          final score = objScore * bestClsScore;
          if (score < confThreshold || bestCls < 0) continue;
          final detClass = DetectorClass.fromId(bestCls);
          if (detClass == null) continue;

          double cx;
          double cy;
          double w;
          double h;
          if (applyGridAndExpDecode) {
            cx = (row[0] + gx) * stride;
            cy = (row[1] + gy) * stride;
            w = math.exp(row[2].clamp(-10.0, 10.0)) * stride;
            h = math.exp(row[3].clamp(-10.0, 10.0)) * stride;
          } else {
            cx = row[0];
            cy = row[1];
            w = row[2];
            h = row[3];
          }

          final bx1 = ((cx - w / 2.0) - letterbox.padLeft) / letterbox.scale;
          final by1 = ((cy - h / 2.0) - letterbox.padTop) / letterbox.scale;
          final bx2 = ((cx + w / 2.0) - letterbox.padLeft) / letterbox.scale;
          final by2 = ((cy + h / 2.0) - letterbox.padTop) / letterbox.scale;

          final x1 = bx1.clamp(0.0, letterbox.srcWidth.toDouble());
          final y1 = by1.clamp(0.0, letterbox.srcHeight.toDouble());
          final x2 = bx2.clamp(0.0, letterbox.srcWidth.toDouble());
          final y2 = by2.clamp(0.0, letterbox.srcHeight.toDouble());

          if (x2 > x1 + 1 && y2 > y1 + 1) {
            candidates.add(
              DetectionBox(
                x1: x1,
                y1: y1,
                x2: x2,
                y2: y2,
                confidence: score,
                detectorClass: detClass,
              ),
            );
          }
        }
      }
    }

    return _nmsPerClass(candidates, nmsIouThreshold);
  }

  /// Verilen ROI kutusunun yerel koordinat sistemindeki `ear_tag` kutularını döner.
  static List<List<double>> earTagsRelativeToRoi(
    DetectionBox roi,
    List<DetectionBox> allDetections,
  ) {
    final relative = <List<double>>[];
    for (final d in allDetections) {
      if (d.detectorClass != DetectorClass.earTag) continue;
      final ix1 = math.max(roi.x1, d.x1) - roi.x1;
      final iy1 = math.max(roi.y1, d.y1) - roi.y1;
      final ix2 = math.min(roi.x2, d.x2) - roi.x1;
      final iy2 = math.min(roi.y2, d.y2) - roi.y1;
      if (ix2 > ix1 && iy2 > iy1) {
        relative.add([ix1, iy1, ix2, iy2]);
      }
    }
    return relative;
  }

  static double _toProb(double val, {bool forceSigmoid = false}) {
    if (!forceSigmoid && val >= 0.0 && val <= 1.0) return val;
    return 1.0 / (1.0 + math.exp(-val.clamp(-20.0, 20.0)));
  }

  static List<DetectionBox> _nmsPerClass(
    List<DetectionBox> boxes,
    double iouThreshold,
  ) {
    final kept = <DetectionBox>[];
    for (final cls in DetectorClass.values) {
      final clsBoxes =
          boxes.where((b) => b.detectorClass == cls).toList()
            ..sort((a, b) => b.confidence.compareTo(a.confidence));

      final suppressed = List<bool>.filled(clsBoxes.length, false);
      for (var i = 0; i < clsBoxes.length; i++) {
        if (suppressed[i]) continue;
        final a = clsBoxes[i];
        kept.add(a);
        for (var j = i + 1; j < clsBoxes.length; j++) {
          if (!suppressed[j] && _iou(a, clsBoxes[j]) > iouThreshold) {
            suppressed[j] = true;
          }
        }
      }
    }
    kept.sort((a, b) => b.confidence.compareTo(a.confidence));
    return kept;
  }

  static double _iou(DetectionBox a, DetectionBox b) {
    final ix1 = math.max(a.x1, b.x1);
    final iy1 = math.max(a.y1, b.y1);
    final ix2 = math.min(a.x2, b.x2);
    final iy2 = math.min(a.y2, b.y2);
    final inter = math.max(0.0, ix2 - ix1) * math.max(0.0, iy2 - iy1);
    final union = a.area + b.area - inter;
    return union <= 1e-9 ? 0.0 : inter / union;
  }
}
