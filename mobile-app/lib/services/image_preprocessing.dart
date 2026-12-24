import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;

/// Canlı kamera akışı kare formatları.
enum CameraFrameFormat { yuv420, bgra8888 }

/// Isolate sınırından güvenle geçebilen ham kamera düzlemi verisi.
class CameraPlaneData {
  const CameraPlaneData({
    required this.bytes,
    required this.bytesPerRow,
    this.bytesPerPixel,
  });

  final Uint8List bytes;
  final int bytesPerRow;
  final int? bytesPerPixel;
}

/// Isolate içinde ön işleme için ham kamera karesi (`CameraImage` kopyası).
class RawCameraFrame {
  const RawCameraFrame({
    required this.format,
    required this.width,
    required this.height,
    required this.planes,
    this.rotationDegrees = 0,
  });

  final CameraFrameFormat format;
  final int width;
  final int height;
  final List<CameraPlaneData> planes;
  final int rotationDegrees;

  /// `camera` eklentisinden gelen canlı `CameraImage` karesini Isolate'e
  /// gönderilebilir `RawCameraFrame` nesnesine dönüştürür.
  factory RawCameraFrame.fromCameraImage(
    CameraImage image, {
    int rotationDegrees = 0,
  }) {
    final fmt = image.format.group == ImageFormatGroup.bgra8888
        ? CameraFrameFormat.bgra8888
        : CameraFrameFormat.yuv420;
    return RawCameraFrame(
      format: fmt,
      width: image.width,
      height: image.height,
      rotationDegrees: rotationDegrees,
      planes: [
        for (final p in image.planes)
          CameraPlaneData(
            bytes: Uint8List.fromList(p.bytes),
            bytesPerRow: p.bytesPerRow,
            bytesPerPixel: p.bytesPerPixel,
          ),
      ],
    );
  }
}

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

/// Letterbox dönüşüm çıktısı (416x416 canvas ve orijinal koordinata geri dönüş bilgisi).
class LetterboxResult {
  const LetterboxResult({
    required this.image,
    required this.scale,
    required this.padLeft,
    required this.padTop,
    required this.srcWidth,
    required this.srcHeight,
  });

  final img.Image image;
  final double scale;
  final int padLeft;
  final int padTop;
  final int srcWidth;
  final int srcHeight;
}

/// Ortak sözleşme (`docs/preprocessing_spec.json` & `ai-pipeline/datasets/preprocess.py`)
/// ile birebir uyumlu saf Dart görüntü ön-işleme yardımcıları.
class ImagePreprocessor {
  /// Ham kamera karesini (`YUV420` veya `BGRA8888`) RGB `img.Image`'e dönüştürür
  /// ve gerekiyorsa sensör açısına göre (90/180/270) döndürür.
  static img.Image cameraFrameToRgb(RawCameraFrame frame) {
    final base = switch (frame.format) {
      CameraFrameFormat.yuv420 => yuv420ToRgb(frame),
      CameraFrameFormat.bgra8888 => bgra8888ToRgb(frame),
    };
    final angle = ((frame.rotationDegrees % 360) + 360) % 360;
    if (angle == 90 || angle == 180 || angle == 270) {
      return img.copyRotate(base, angle: angle);
    }
    return base;
  }

  /// Android `YUV_420_888` (3 düzlem: Y, U, V) karesini BT.601 ile RGB'ye çevirir.
  static img.Image yuv420ToRgb(RawCameraFrame frame) {
    if (frame.planes.length < 3) {
      throw ArgumentError('YUV420 karesi en az 3 düzlem içermelidir.');
    }
    final w = frame.width;
    final h = frame.height;
    final yPlane = frame.planes[0];
    final uPlane = frame.planes[1];
    final vPlane = frame.planes[2];
    final uvPixelStride = uPlane.bytesPerPixel ?? 1;
    final vPixelStride = vPlane.bytesPerPixel ?? uvPixelStride;

    final out = img.Image(width: w, height: h, numChannels: 3);
    for (var y = 0; y < h; y++) {
      final yRowOffset = y * yPlane.bytesPerRow;
      final uvRow = y >> 1;
      final uRowOffset = uvRow * uPlane.bytesPerRow;
      final vRowOffset = uvRow * vPlane.bytesPerRow;

      for (var x = 0; x < w; x++) {
        final uvCol = x >> 1;
        final yp = yPlane.bytes[yRowOffset + x];
        final up = uPlane.bytes[uRowOffset + uvCol * uvPixelStride] - 128;
        final vp = vPlane.bytes[vRowOffset + uvCol * vPixelStride] - 128;

        final r = (yp + ((1436 * vp) >> 10)).clamp(0, 255);
        final g = (yp - ((352 * up + 731 * vp) >> 10)).clamp(0, 255);
        final b = (yp + ((1815 * up) >> 10)).clamp(0, 255);
        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return out;
  }

  /// `BGRA8888` (tek düzlem) kamera karesini RGB'ye çevirir.
  static img.Image bgra8888ToRgb(RawCameraFrame frame) {
    if (frame.planes.isEmpty) {
      throw ArgumentError('BGRA8888 karesi boş olamaz.');
    }
    final w = frame.width;
    final h = frame.height;
    final plane = frame.planes[0];
    final bpp = plane.bytesPerPixel ?? 4;

    final out = img.Image(width: w, height: h, numChannels: 3);
    for (var y = 0; y < h; y++) {
      final rowOffset = y * plane.bytesPerRow;
      for (var x = 0; x < w; x++) {
        final pxIdx = rowOffset + x * bpp;
        final b = plane.bytes[pxIdx];
        final g = plane.bytes[pxIdx + 1];
        final r = plane.bytes[pxIdx + 2];
        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return out;
  }

  /// En-boy oranını bozmadan `targetWidth x targetHeight` boyuta `padValue` (114) ile pad'ler.
  static LetterboxResult letterboxRgb(
    img.Image src, {
    int targetWidth = 416,
    int targetHeight = 416,
    int padValue = 114,
  }) {
    final srcW = src.width;
    final srcH = src.height;
    final scale = math.min(targetWidth / srcW, targetHeight / srcH);
    final newW = math.max(1, (srcW * scale).round());
    final newH = math.max(1, (srcH * scale).round());

    final resized = img.copyResize(
      src,
      width: newW,
      height: newH,
      interpolation: img.Interpolation.linear,
    );

    final canvas = img.Image(
      width: targetWidth,
      height: targetHeight,
      numChannels: 3,
    );
    img.fill(canvas, color: img.ColorRgb8(padValue, padValue, padValue));

    final padLeft = (targetWidth - newW) ~/ 2;
    final padTop = (targetHeight - newH) ~/ 2;

    img.compositeImage(
      canvas,
      resized,
      dstX: padLeft,
      dstY: padTop,
      blend: img.BlendMode.direct,
    );

    return LetterboxResult(
      image: canvas,
      scale: scale,
      padLeft: padLeft,
      padTop: padTop,
      srcWidth: srcW,
      srcHeight: srcH,
    );
  }

  /// ROI içindeki kulak küpesi (`ear_tag`) kutularını maskelenmemiş piksellerin ortalama
  /// rengiyle doldurur (veri sızıntısını ve küpe ezberlemeyi önler).
  static img.Image maskEarTags(
    img.Image roi,
    List<List<double>> earTagBoxesXyxy,
  ) {
    if (earTagBoxesXyxy.isEmpty) return roi;

    final w = roi.width;
    final h = roi.height;
    final mask = Uint8List(w * h);
    var anyMasked = false;

    for (final box in earTagBoxesXyxy) {
      if (box.length < 4) continue;
      final x1 = box[0].round().clamp(0, w);
      final y1 = box[1].round().clamp(0, h);
      final x2 = box[2].round().clamp(0, w);
      final y2 = box[3].round().clamp(0, h);
      if (x2 > x1 && y2 > y1) {
        anyMasked = true;
        for (var y = y1; y < y2; y++) {
          final rowOffset = y * w;
          for (var x = x1; x < x2; x++) {
            mask[rowOffset + x] = 1;
          }
        }
      }
    }

    if (!anyMasked) return roi;

    var sumR = 0;
    var sumG = 0;
    var sumB = 0;
    var unmaskedCount = 0;

    for (var y = 0; y < h; y++) {
      final rowOffset = y * w;
      for (var x = 0; x < w; x++) {
        if (mask[rowOffset + x] == 0) {
          final px = roi.getPixel(x, y);
          sumR += px.r.toInt();
          sumG += px.g.toInt();
          sumB += px.b.toInt();
          unmaskedCount++;
        }
      }
    }

    final fillR = unmaskedCount > 0 ? (sumR / unmaskedCount).round() : 128;
    final fillG = unmaskedCount > 0 ? (sumG / unmaskedCount).round() : 128;
    final fillB = unmaskedCount > 0 ? (sumB / unmaskedCount).round() : 128;

    final out = roi.clone();
    for (var y = 0; y < h; y++) {
      final rowOffset = y * w;
      for (var x = 0; x < w; x++) {
        if (mask[rowOffset + x] == 1) {
          out.setPixelRgb(x, y, fillR, fillG, fillB);
        }
      }
    }
    return out;
  }

  /// Sert ahır/güneş ışığını dengelemek için yalnızca CIE LAB `L` kanalına CLAHE uygular.
  /// OpenCV `cv2.COLOR_RGB2LAB` + `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` eşdeğeri.
  static img.Image applyClaheLab(
    img.Image roiRgb, {
    double clipLimit = 2.0,
    int tilesX = 8,
    int tilesY = 8,
  }) {
    final w = roiRgb.width;
    final h = roiRgb.height;
    if (w < 2 || h < 2) return roiRgb;

    final lPlane = Uint8List(w * h);
    final aPlane = Float32List(w * h);
    final bPlane = Float32List(w * h);

    for (var y = 0; y < h; y++) {
      final rowOffset = y * w;
      for (var x = 0; x < w; x++) {
        final px = roiRgb.getPixel(x, y);
        final lab = _rgbToLabOpenCv(px.r / 255.0, px.g / 255.0, px.b / 255.0);
        final idx = rowOffset + x;
        lPlane[idx] = lab.$1.round().clamp(0, 255);
        aPlane[idx] = lab.$2;
        bPlane[idx] = lab.$3;
      }
    }

    final lEq = _clahe8BitPlane(
      lPlane,
      width: w,
      height: h,
      clipLimit: clipLimit,
      tilesX: tilesX,
      tilesY: tilesY,
    );

    final out = img.Image(width: w, height: h, numChannels: 3);
    for (var y = 0; y < h; y++) {
      final rowOffset = y * w;
      for (var x = 0; x < w; x++) {
        final idx = rowOffset + x;
        final lStar = (lEq[idx] * 100.0) / 255.0;
        final rgb = _labToRgb(lStar, aPlane[idx], bPlane[idx]);
        out.setPixelRgb(x, y, rgb.$1, rgb.$2, rgb.$3);
      }
    }
    return out;
  }

  /// Görsel kalite kapısı (min çözünürlük, ortalama parlaklık ve Laplacian netlik varyansı).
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
    final gray = Float64List(112 * 112);

    for (var y = 0; y < 112; y++) {
      for (var x = 0; x < 112; x++) {
        final px = sample.getPixel(x, y);
        final lum = 0.299 * px.r + 0.587 * px.g + 0.114 * px.b;
        gray[y * 112 + x] = lum;
        brightnessSum += lum;
      }
    }

    final meanBrightness = brightnessSum / (112 * 112);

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

  /// Detector girişi için `[416, 416, 3]` RGB uint8 (0..255) veya float32 tensor üretir.
  static Uint8List toDetectorUint8Input(img.Image letterboxed416) {
    final w = letterboxed416.width;
    final h = letterboxed416.height;
    final out = Uint8List(w * h * 3);
    var idx = 0;
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        final px = letterboxed416.getPixel(x, y);
        out[idx++] = px.r.toInt();
        out[idx++] = px.g.toInt();
        out[idx++] = px.b.toInt();
      }
    }
    return out;
  }

  /// Embedder (`MobileFaceNet`) için küpe maskeleme + LAB CLAHE + `112×112`
  /// `(pixel - 127.5) / 128.0` NHWC RGB float32 tensor üretimi.
  static Float32List preprocessRoiForEmbedder(
    img.Image roi, {
    List<List<double>> earTagBoxesXyxy = const [],
    bool applyClahe = true,
    double claheClipLimit = 2.0,
    int targetSize = 112,
  }) {
    var processed = maskEarTags(roi, earTagBoxesXyxy);
    if (applyClahe) {
      processed = applyClaheLab(processed, clipLimit: claheClipLimit);
    }
    final resized = _resizeBilinearOpenCv(
      processed,
      targetWidth: targetSize,
      targetHeight: targetSize,
    );
    final tensor = Float32List(targetSize * targetSize * 3);
    var idx = 0;
    for (var y = 0; y < targetSize; y++) {
      for (var x = 0; x < targetSize; x++) {
        final px = resized.getPixel(x, y);
        tensor[idx++] = (px.r - 127.5) / 128.0;
        tensor[idx++] = (px.g - 127.5) / 128.0;
        tensor[idx++] = (px.b - 127.5) / 128.0;
      }
    }
    return tensor;
  }

  static double _srgbToLinear(double c) =>
      c <= 0.04045 ? c / 12.92 : math.pow((c + 0.055) / 1.055, 2.4).toDouble();

  static double _linearToSrgb(double c) {
    final clamped = c.clamp(0.0, 1.0);
    return clamped <= 0.0031308
        ? 12.92 * clamped
        : 1.055 * math.pow(clamped, 1.0 / 2.4).toDouble() - 0.055;
  }

  static double _labF(double t) => t > 0.008856
      ? math.pow(t, 1.0 / 3.0).toDouble()
      : (7.787 * t + 16.0 / 116.0);

  static double _labInvF(double t) {
    final t3 = t * t * t;
    return t3 > 0.008856 ? t3 : (t - 16.0 / 116.0) / 7.787;
  }

  // Returns (L_cv [0..255], a* [-128..127], b* [-128..127])
  static (double, double, double) _rgbToLabOpenCv(double r, double g, double b) {
    final lr = _srgbToLinear(r);
    final lg = _srgbToLinear(g);
    final lb = _srgbToLinear(b);

    // D65 sRGB -> XYZ
    final x = (0.412453 * lr + 0.357580 * lg + 0.180423 * lb) / 0.950456;
    final y = (0.212671 * lr + 0.715160 * lg + 0.072169 * lb) / 1.000000;
    final z = (0.019334 * lr + 0.119193 * lg + 0.950227 * lb) / 1.088754;

    final fy = _labF(y);
    final lStar = y > 0.008856 ? (116.0 * fy - 16.0) : (903.3 * y);
    final aStar = 500.0 * (_labF(x) - fy);
    final bStar = 200.0 * (fy - _labF(z));

    return (lStar * 255.0 / 100.0, aStar, bStar);
  }

  static (int, int, int) _labToRgb(double lStar, double aStar, double bStar) {
    final fy = (lStar + 16.0) / 116.0;
    final fx = aStar / 500.0 + fy;
    final fz = fy - bStar / 200.0;

    final x = _labInvF(fx) * 0.950456;
    final y = (lStar > 8.0 ? math.pow(fy, 3.0).toDouble() : lStar / 903.3);
    final z = _labInvF(fz) * 1.088754;

    final lr = 3.240479 * x - 1.537150 * y - 0.498535 * z;
    final lg = -0.969256 * x + 1.875992 * y + 0.041556 * z;
    final lb = 0.055648 * x - 0.204043 * y + 1.057311 * z;

    final r = (_linearToSrgb(lr) * 255.0).round().clamp(0, 255);
    final g = (_linearToSrgb(lg) * 255.0).round().clamp(0, 255);
    final b = (_linearToSrgb(lb) * 255.0).round().clamp(0, 255);
    return (r, g, b);
  }

  static Uint8List _clahe8BitPlane(
    Uint8List plane, {
    required int width,
    required int height,
    required double clipLimit,
    required int tilesX,
    required int tilesY,
  }) {
    final txCount = math.max(1, tilesX);
    final tyCount = math.max(1, tilesY);
    final tileW = width / txCount;
    final tileH = height / tyCount;

    // Her karo için 256-bin LUT hesapla
    final luts = List<Uint8List>.generate(tyCount * txCount, (tileIdx) {
      final ty = tileIdx ~/ txCount;
      final tx = tileIdx % txCount;

      final x0 = (tx * tileW).floor().clamp(0, width - 1);
      final x1 = ((tx + 1) * tileW).ceil().clamp(x0 + 1, width);
      final y0 = (ty * tileH).floor().clamp(0, height - 1);
      final y1 = ((ty + 1) * tileH).ceil().clamp(y0 + 1, height);

      final hist = Int32List(256);
      var total = 0;
      for (var y = y0; y < y1; y++) {
        final row = y * width;
        for (var x = x0; x < x1; x++) {
          hist[plane[row + x]]++;
          total++;
        }
      }

      if (total == 0) {
        return Uint8List.fromList(List.generate(256, (i) => i));
      }

      final limit = math.max(1, (clipLimit * total / 256.0).floor());
      var excess = 0;
      for (var i = 0; i < 256; i++) {
        if (hist[i] > limit) {
          excess += hist[i] - limit;
          hist[i] = limit;
        }
      }

      final binIncr = excess ~/ 256;
      var rem = excess % 256;
      for (var i = 0; i < 256; i++) {
        hist[i] += binIncr;
      }
      if (rem > 0) {
        final step = math.max(1, 256 ~/ rem);
        var idx = 0;
        while (rem > 0) {
          hist[idx % 256]++;
          idx += step;
          rem--;
        }
      }

      final lut = Uint8List(256);
      var cdf = 0;
      final scale = 255.0 / total;
      for (var i = 0; i < 256; i++) {
        cdf += hist[i];
        lut[i] = (cdf * scale).round().clamp(0, 255);
      }
      return lut;
    });

    // Karo merkezleri arasında OpenCV-uyumlu bilineer interpolasyon
    final out = Uint8List(width * height);
    final invTileW = 1.0 / tileW;
    final invTileH = 1.0 / tileH;
    for (var y = 0; y < height; y++) {
      final tyf = y * invTileH - 0.5;
      var ty0 = tyf.floor();
      final wy = tyf - ty0;
      final ty1 = math.min(ty0 + 1, tyCount - 1);
      if (ty0 < 0) ty0 = 0;

      final rowOffset = y * width;
      for (var x = 0; x < width; x++) {
        final txf = x * invTileW - 0.5;
        var tx0 = txf.floor();
        final wx = txf - tx0;
        final tx1 = math.min(tx0 + 1, txCount - 1);
        if (tx0 < 0) tx0 = 0;

        final v = plane[rowOffset + x];
        final q00 = luts[ty0 * txCount + tx0][v];
        final q10 = luts[ty0 * txCount + tx1][v];
        final q01 = luts[ty1 * txCount + tx0][v];
        final q11 = luts[ty1 * txCount + tx1][v];

        final top = q00 * (1.0 - wx) + q10 * wx;
        final bot = q01 * (1.0 - wx) + q11 * wx;
        out[rowOffset + x] = (top * (1.0 - wy) + bot * wy).round().clamp(0, 255);
      }
    }
    return out;
  }

  /// OpenCV `cv2.resize(..., interpolation=cv2.INTER_LINEAR)` ile birebir uyumlu
  /// piksel-merkezli (`(x + 0.5) * src / dst - 0.5`) bilineer ölçekleme.
  static img.Image _resizeBilinearOpenCv(
    img.Image src, {
    required int targetWidth,
    required int targetHeight,
  }) {
    final sw = src.width;
    final sh = src.height;
    if (sw == targetWidth && sh == targetHeight) return src;

    final out = img.Image(width: targetWidth, height: targetHeight, numChannels: 3);
    final scaleX = sw / targetWidth;
    final scaleY = sh / targetHeight;

    for (var y = 0; y < targetHeight; y++) {
      final sy = (y + 0.5) * scaleY - 0.5;
      final int y0;
      final int y1;
      final double wy;
      if (sy <= 0.0) {
        y0 = 0;
        y1 = 0;
        wy = 0.0;
      } else if (sy >= sh - 1) {
        y0 = sh - 1;
        y1 = sh - 1;
        wy = 0.0;
      } else {
        y0 = sy.floor();
        y1 = y0 + 1;
        wy = sy - y0;
      }

      for (var x = 0; x < targetWidth; x++) {
        final sx = (x + 0.5) * scaleX - 0.5;
        final int x0;
        final int x1;
        final double wx;
        if (sx <= 0.0) {
          x0 = 0;
          x1 = 0;
          wx = 0.0;
        } else if (sx >= sw - 1) {
          x0 = sw - 1;
          x1 = sw - 1;
          wx = 0.0;
        } else {
          x0 = sx.floor();
          x1 = x0 + 1;
          wx = sx - x0;
        }

        final p00 = src.getPixel(x0, y0);
        final p10 = src.getPixel(x1, y0);
        final p01 = src.getPixel(x0, y1);
        final p11 = src.getPixel(x1, y1);

        final w00 = (1.0 - wx) * (1.0 - wy);
        final w10 = wx * (1.0 - wy);
        final w01 = (1.0 - wx) * wy;
        final w11 = wx * wy;

        final r = (p00.r * w00 + p10.r * w10 + p01.r * w01 + p11.r * w11).round().clamp(0, 255);
        final g = (p00.g * w00 + p10.g * w10 + p01.g * w01 + p11.g * w11).round().clamp(0, 255);
        final b = (p00.b * w00 + p10.b * w10 + p01.b * w01 + p11.b * w11).round().clamp(0, 255);
        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return out;
  }
}
