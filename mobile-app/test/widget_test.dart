import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

import 'package:akilli_suru_yonetimi/main.dart';
import 'package:akilli_suru_yonetimi/models/domain_models.dart';
import 'package:akilli_suru_yonetimi/screens/animal_detail_screen.dart';
import 'package:akilli_suru_yonetimi/screens/register_animal_screen.dart';
import 'package:akilli_suru_yonetimi/services/backup_service.dart';
import 'package:akilli_suru_yonetimi/services/biometric_matcher.dart';
import 'package:akilli_suru_yonetimi/services/image_preprocessing.dart';
import 'package:akilli_suru_yonetimi/services/inference_service.dart';
import 'package:akilli_suru_yonetimi/services/ocr_service.dart';
import 'package:akilli_suru_yonetimi/services/yolox_decoder.dart';

Float32List _basisVec(int dim, int index, {double val = 1.0}) {
  final v = Float32List(dim);
  v[index] = val;
  return l2Normalize(v);
}

void main() {
  group('BiometricMatcher Tests', () {
    final now = DateTime(2026, 12, 7);
    const matcher = BiometricMatcher(
      config: MatchingConfig(
        muzzleWeight: 0.70,
        faceWeight: 0.30,
        thresholds: {
          AnimalSpecies.cattle: 0.65,
          AnimalSpecies.sheep: 0.65,
          AnimalSpecies.goat: 0.65,
        },
      ),
    );

    final cattle = Animal(
      id: 'c1',
      species: AnimalSpecies.cattle,
      earTagNo: 'TR-81-0001',
      nameOrCode: 'Sarıkız',
      createdAt: now,
      updatedAt: now,
    );
    final sheep = Animal(
      id: 's1',
      species: AnimalSpecies.sheep,
      earTagNo: 'TR-81-0002',
      createdAt: now,
      updatedAt: now,
    );

    final templates = [
      BiometricTemplate(
        id: 't1',
        animalId: 'c1',
        modality: BiometricModality.cattleMuzzle,
        angleLabel: AngleLabel.front,
        embedding: _basisVec(512, 0),
        modelVersion: 'test',
        capturedAt: now,
      ),
      BiometricTemplate(
        id: 't2',
        animalId: 'c1',
        modality: BiometricModality.cattleFace,
        angleLabel: AngleLabel.front,
        embedding: _basisVec(512, 1),
        modelVersion: 'test',
        capturedAt: now,
      ),
      BiometricTemplate(
        id: 't3',
        animalId: 's1',
        modality: BiometricModality.sheepFace,
        angleLabel: AngleLabel.front,
        embedding: _basisVec(512, 0), // identical vector, different species
        modelVersion: 'test',
        capturedAt: now,
      ),
    ];

    test('species lock isolates cattle vs sheep even with identical vector', () {
      final decision = matcher.match(
        species: AnimalSpecies.goat,
        galleryAnimals: [cattle, sheep],
        galleryTemplates: templates,
        primaryEmbedding: _basisVec(512, 0),
        primaryModality: BiometricModality.goatFace,
      );
      expect(decision.isAccepted, isFalse);
      expect(decision.bestMatch, isNull);
    });

    test('open-set rejection triggers below threshold', () {
      final decision = matcher.match(
        species: AnimalSpecies.sheep,
        galleryAnimals: [cattle, sheep],
        galleryTemplates: templates,
        primaryEmbedding: _basisVec(512, 99),
        primaryModality: BiometricModality.sheepFace,
      );
      expect(decision.isAccepted, isFalse);
      expect(decision.bestMatch?.score, closeTo(0.0, 1e-6));
    });

    test('cattle hybrid fusion weights muzzle (0.70) and face (0.30)', () {
      final decision = matcher.match(
        species: AnimalSpecies.cattle,
        galleryAnimals: [cattle, sheep],
        galleryTemplates: templates,
        primaryEmbedding: _basisVec(512, 0),
        primaryModality: BiometricModality.cattleMuzzle,
        secondaryCattleFaceEmbedding: _basisVec(512, 1),
      );
      expect(decision.isAccepted, isTrue);
      expect(decision.bestMatch?.animal.id, 'c1');
      expect(decision.bestMatch?.score, closeTo(1.0, 1e-5));
      expect(decision.bestMatch?.muzzleScore, closeTo(1.0, 1e-5));
      expect(decision.bestMatch?.faceScore, closeTo(1.0, 1e-5));
    });
  });

  testWidgets('KVKK consent screen requires checkbox before submit', (
    tester,
  ) async {
    await tester.pumpWidget(
      AkilliSuruApp(
        engine: MockInferenceEngine(),
        initialConsentGranted: false,
      ),
    );

    expect(find.text('KVKK Aydınlatma ve Onay'), findsOneWidget);
    final buttonFinder = find.byWidgetPredicate((w) => w is FilledButton);
    final button = tester.widget<FilledButton>(buttonFinder);
    expect(button.onPressed, isNull);

    await tester.ensureVisible(find.byType(CheckboxListTile));
    await tester.tap(find.byType(CheckboxListTile));
    await tester.pump();

    final enabledButton = tester.widget<FilledButton>(buttonFinder);
    expect(enabledButton.onPressed, isNotNull);
  });

  group('ImagePreprocessor & YoloxDecoder Tests', () {
    test('letterboxRgb preserves aspect ratio with 114 padding', () {
      final src = img.Image(width: 200, height: 100, numChannels: 3);
      img.fill(src, color: img.ColorRgb8(255, 0, 0));

      final lb = ImagePreprocessor.letterboxRgb(src);
      expect(lb.image.width, 416);
      expect(lb.image.height, 416);
      expect(lb.padLeft, 0);
      expect(lb.padTop, 104); // (416 - 208) / 2

      // Top padding corner should be (114, 114, 114)
      final padPx = lb.image.getPixel(10, 10);
      expect(padPx.r.toInt(), 114);
      expect(padPx.g.toInt(), 114);
      expect(padPx.b.toInt(), 114);

      // Center pixel should be red
      final centerPx = lb.image.getPixel(208, 208);
      expect(centerPx.r.toInt(), 255);
      expect(centerPx.g.toInt(), 0);
    });

    test('maskEarTags fills bbox with unmasked mean color', () {
      final roi = img.Image(width: 20, height: 20, numChannels: 3);
      img.fill(roi, color: img.ColorRgb8(60, 120, 180));
      // Paint bright yellow ear tag inside [2, 2, 8, 8]
      for (var y = 2; y < 8; y++) {
        for (var x = 2; x < 8; x++) {
          roi.setPixelRgb(x, y, 255, 255, 0);
        }
      }

      final masked = ImagePreprocessor.maskEarTags(roi, [
        [2, 2, 8, 8],
      ]);
      final px = masked.getPixel(4, 4);
      expect(px.r.toInt(), 60);
      expect(px.g.toInt(), 120);
      expect(px.b.toInt(), 180);
    });

    test('applyClaheLab and preprocessRoiForEmbedder output valid [-1,1] tensor', () {
      final roi = img.Image(width: 120, height: 120, numChannels: 3);
      for (var y = 0; y < 120; y++) {
        for (var x = 0; x < 120; x++) {
          roi.setPixelRgb(x, y, (x + y) % 256, (x * 2) % 256, (y * 2) % 256);
        }
      }
      final tensor = ImagePreprocessor.preprocessRoiForEmbedder(roi);
      expect(tensor.length, 112 * 112 * 3);
      for (final v in tensor) {
        expect(v, inInclusiveRange(-1.05, 1.05));
      }
    });

    test('YoloxDecoder decodes grid anchor, applies NMS, and maps back to src', () {
      final src = img.Image(width: 832, height: 832, numChannels: 3);
      final lb = ImagePreprocessor.letterboxRgb(src); // scale = 0.5, pad = 0

      final raw = List.generate(
        YoloxDecoder.totalAnchors,
        (_) => List.filled(10, 0.0),
      );

      // Activate two overlapping cattle_muzzle boxes at stride=8, gx=26, gy=26 (center ~208)
      final idxA = 26 * 52 + 26;
      raw[idxA] = [0.0, 0.0, 2.302585, 2.302585, 0.95, 0.95, 0.0, 0.0, 0.0, 0.0];
      final idxB = 26 * 52 + 27;
      raw[idxB] = [0.0, 0.0, 2.302585, 2.302585, 0.80, 0.90, 0.0, 0.0, 0.0, 0.0];

      // Activate an ear_tag overlapping box A
      final idxTag = 25 * 52 + 26;
      raw[idxTag] = [0.0, 0.0, 0.693147, 0.693147, 0.90, 0.0, 0.0, 0.0, 0.0, 0.90];

      final boxes = YoloxDecoder.decodeAndNms(
        rawOutput: raw,
        letterbox: lb,
        confThreshold: 0.50,
        nmsIouThreshold: 0.45,
      );

      final muzzles = boxes
          .where((b) => b.detectorClass == DetectorClass.cattleMuzzle)
          .toList();
      expect(muzzles.length, 1); // idxB suppressed by NMS
      expect(muzzles.first.confidence, closeTo(0.95 * 0.95, 1e-4));

      final relTags = YoloxDecoder.earTagsRelativeToRoi(muzzles.first, boxes);
      expect(relTags.length, 1);
    });
  });

  group('EncryptedBackupService Tests', () {
    test('AES-256-GCM round-trip encrypts and restores payload', () async {
      final sample = <String, dynamic>{
        'schema_version': 1,
        'animals': [
          {'id': 'a1', 'species': 'cattle', 'ear_tag_no': 'TR-81-0429'},
        ],
        'health_logs': [
          {'id': 'h1', 'animal_id': 'a1', 'title': 'Şap Aşısı'},
        ],
      };

      final encrypted = await EncryptedBackupService.encryptJsonBackup(
        payload: sample,
        passphrase: 'duzce-2209b-test',
      );
      expect(encrypted.length, greaterThan(40));

      final decrypted = await EncryptedBackupService.decryptJsonBackup(
        encryptedBytes: encrypted,
        passphrase: 'duzce-2209b-test',
      );
      expect(decrypted['animals'][0]['ear_tag_no'], 'TR-81-0429');
      expect(decrypted['health_logs'][0]['title'], 'Şap Aşısı');
    });

    test('wrong passphrase or invalid header throws error', () async {
      final encrypted = await EncryptedBackupService.encryptJsonBackup(
        payload: {'animals': []},
        passphrase: 'dogru-parola',
      );

      await expectLater(
        EncryptedBackupService.decryptJsonBackup(
          encryptedBytes: encrypted,
          passphrase: 'yanlis-parola',
        ),
        throwsA(anything),
      );

      final bad = Uint8List.fromList(List.filled(64, 1));
      await expectLater(
        EncryptedBackupService.decryptJsonBackup(
          encryptedBytes: bad,
          passphrase: 'dogru-parola',
        ),
        throwsFormatException,
      );
    });
  });

  group('PassportOcrParser Tests', () {
    test('parses cattle passport fields cleanly', () {
      const sampleText = '''
T.C. TARIM VE ORMAN BAKANLIGI
SIĞIR PASAPORTU
Pasaport Seri No: A459021
Küpe No: TR 81 04291234
Doğum Tarihi: 14.03.2024
Cinsiyeti: DİŞİ
Irkı: SİMENTAL
Anne Küpe No: TR 81 00001122
''';
      final parsed = PassportOcrParser.parse(sampleText);
      expect(parsed.earTagNo, 'TR8104291234');
      expect(parsed.birthDate, '2024-03-14');
      expect(parsed.gender, 'female');
      expect(parsed.breed, 'Simental');
      expect(parsed.notes, contains('TR8100001122'));
      expect(parsed.notes, contains('A459021'));
    });

    test('parses slash dates, male gender, Yerli Kara and handles missing fields', () {
      const partialText = 'TR5900000001  05/11/2023  ERKEK  YERLİ KARA';
      final parsed = PassportOcrParser.parse(partialText);
      expect(parsed.earTagNo, 'TR5900000001');
      expect(parsed.birthDate, '2023-11-05');
      expect(parsed.gender, 'male');
      expect(parsed.breed, 'Yerli Kara');
      expect(parsed.notes, isNull);
    });
  });

  group('RegisterAnimalScreen & Health Reminder Tests', () {
    testWidgets('shows Pasaport Tara OCR only for cattle and updates breed hints', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: RegisterAnimalScreen(
              engine: MockInferenceEngine(),
              onRegistered: () {},
            ),
          ),
        ),
      );

      // Default is cattle: Pasaport Tara (OCR), Cinsiyet, Doğum Tarihi and Simental chip visible
      expect(find.text('Pasaport Tara (OCR)'), findsOneWidget);
      expect(find.text('Simental'), findsOneWidget);
      expect(find.text('Cinsiyet'), findsOneWidget);
      expect(find.text('Doğum Tarihi'), findsOneWidget);

      // Switch to sheep: Pasaport Tara (OCR) hidden, Merinos + OCR + gender/birthDate visible
      await tester.tap(find.text('Koyun'));
      await tester.pumpAndSettle();
      expect(find.text('Pasaport Tara (OCR)'), findsNothing);
      expect(find.text('OCR'), findsOneWidget);
      expect(find.text('Merinos'), findsOneWidget);
      expect(find.text('Cinsiyet'), findsOneWidget);
      expect(find.text('Doğum Tarihi'), findsOneWidget);

      // Switch to goat: Pasaport Tara (OCR) hidden, Kıl Keçisi + OCR + gender/birthDate visible
      await tester.tap(find.text('Keçi'));
      await tester.pumpAndSettle();
      expect(find.text('Pasaport Tara (OCR)'), findsNothing);
      expect(find.text('OCR'), findsOneWidget);
      expect(find.text('Kıl Keçisi'), findsOneWidget);
      expect(find.text('Cinsiyet'), findsOneWidget);
      expect(find.text('Doğum Tarihi'), findsOneWidget);
    });

    test('skips notification scheduling when nextDueDate is null', () async {
      var scheduledCount = 0;
      HealthLog? persisted;

      final logWithoutDate = await createHealthLogWithOptionalReminder(
        animalId: 'a1',
        animalDisplayName: 'TR5900000001',
        recordType: HealthRecordType.vaccination,
        title: 'Şap Aşısı',
        withdrawalDays: 7,
        eventDate: DateTime(2026, 12, 23),
        nextDueDate: null,
        persistLog: (l) async => persisted = l,
        scheduleReminder: ({
          required id,
          required title,
          required body,
          required dueDate,
        }) async {
          scheduledCount++;
        },
      );

      expect(persisted?.title, 'Şap Aşısı');
      expect(logWithoutDate.notificationId, isNull);
      expect(scheduledCount, 0);

      final logWithDate = await createHealthLogWithOptionalReminder(
        animalId: 'a1',
        animalDisplayName: 'TR5900000001',
        recordType: HealthRecordType.insemination,
        title: 'Suni Tohumlama',
        withdrawalDays: 0,
        eventDate: DateTime(2026, 12, 23),
        nextDueDate: DateTime(2027, 1, 15),
        persistLog: (_) async {},
        scheduleReminder: ({
          required id,
          required title,
          required body,
          required dueDate,
        }) async {
          scheduledCount++;
        },
      );

      expect(logWithDate.notificationId, isNotNull);
      expect(scheduledCount, 1);
    });
  });

  group('CameraIsolatePreprocessor Tests', () {
    test('converts YUV420 and BGRA8888 frames in Isolate and extracts ROI', () async {
      const w = 120;
      const h = 100;
      final yPlane = Uint8List(w * h);
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          yPlane[y * w + x] = ((x * 2 + y) % 200) + 30;
        }
      }
      final uvLen = (w ~/ 2) * (h ~/ 2);
      final uPlane = Uint8List.fromList(List.filled(uvLen, 128));
      final vPlane = Uint8List.fromList(List.filled(uvLen, 128));

      final yuvFrame = RawCameraFrame(
        format: CameraFrameFormat.yuv420,
        width: w,
        height: h,
        planes: [
          CameraPlaneData(bytes: yPlane, bytesPerRow: w, bytesPerPixel: 1),
          CameraPlaneData(bytes: uPlane, bytesPerRow: w ~/ 2, bytesPerPixel: 1),
          CameraPlaneData(bytes: vPlane, bytesPerRow: w ~/ 2, bytesPerPixel: 1),
        ],
      );

      final prep = await CameraIsolatePreprocessor.prepareDetectorInput(
        yuvFrame,
        minLaplacian: 5.0,
      );
      expect(prep.width, w);
      expect(prep.height, h);
      expect(prep.detectorRgbBytes.length, 416 * 416 * 3);
      // Letterbox corner padding value == 114
      expect(prep.detectorRgbBytes[0], 114);
      expect(prep.detectorRgbBytes[1], 114);
      expect(prep.detectorRgbBytes[2], 114);

      const roi = DetectionBox(
        x1: 10,
        y1: 10,
        x2: 100,
        y2: 90,
        confidence: 0.92,
        detectorClass: DetectorClass.cattleMuzzle,
      );
      const earTag = DetectionBox(
        x1: 15,
        y1: 15,
        x2: 30,
        y2: 30,
        confidence: 0.88,
        detectorClass: DetectorClass.earTag,
      );

      final roiTensor = await CameraIsolatePreprocessor.prepareEmbedderRoi(
        frame: prep,
        roi: roi,
        allDetections: const [roi, earTag],
      );
      expect(roiTensor.length, 112 * 112 * 3);

      // BGRA8888 frame + MockInferenceEngine.extractFromCameraFrame
      final bgraBytes = Uint8List(w * h * 4);
      for (var i = 0; i < w * h; i++) {
        bgraBytes[i * 4] = 80;      // B
        bgraBytes[i * 4 + 1] = 140; // G
        bgraBytes[i * 4 + 2] = 200; // R
        bgraBytes[i * 4 + 3] = 255; // A
      }
      final bgraFrame = RawCameraFrame(
        format: CameraFrameFormat.bgra8888,
        width: w,
        height: h,
        planes: [
          CameraPlaneData(bytes: bgraBytes, bytesPerRow: w * 4, bytesPerPixel: 4),
        ],
      );

      final mockEngine = MockInferenceEngine();
      final extracted = await mockEngine.extractFromCameraFrame(
        frame: bgraFrame,
        species: AnimalSpecies.cattle,
      );
      expect(extracted.primaryEmbedding.length, 512);
      expect(extracted.primaryModality, BiometricModality.cattleMuzzle);
    });
  });

  group('ModelMetadata & MF3 Integration Tests', () {
    test('MatchingConfig loads calibrated thresholds and weights from assets', () async {
      TestWidgetsFlutterBinding.ensureInitialized();
      final cfg = await MatchingConfig.loadFromAssets();

      expect(cfg.useCentroid, isTrue);
      expect(cfg.muzzleWeight, closeTo(0.55, 1e-6));
      expect(cfg.faceWeight, closeTo(0.45, 1e-6));

      expect(cfg.thresholdForKey('cattle_muzzle', fallbackSpecies: AnimalSpecies.cattle), closeTo(0.45, 1e-6));
      expect(cfg.thresholdForKey('cattle_face', fallbackSpecies: AnimalSpecies.cattle), closeTo(0.395, 1e-6));
      expect(cfg.thresholdForKey('sheep_face', fallbackSpecies: AnimalSpecies.sheep), closeTo(0.415, 1e-6));
      expect(cfg.thresholdForKey('goat_face', fallbackSpecies: AnimalSpecies.goat), closeTo(0.51, 1e-6));
      expect(cfg.thresholdForKey('cattle_hybrid', fallbackSpecies: AnimalSpecies.cattle), closeTo(0.32, 1e-6));

      expect(cfg.thresholdForKey('cattle_muzzle', fallbackSpecies: AnimalSpecies.cattle, multiFrame3: true), closeTo(0.4975, 1e-6));
      expect(cfg.thresholdForKey('cattle_face', fallbackSpecies: AnimalSpecies.cattle, multiFrame3: true), closeTo(0.445, 1e-6));
      expect(cfg.thresholdForKey('sheep_face', fallbackSpecies: AnimalSpecies.sheep, multiFrame3: true), closeTo(0.435, 1e-6));
      expect(cfg.thresholdForKey('goat_face', fallbackSpecies: AnimalSpecies.goat, multiFrame3: true), closeTo(0.5375, 1e-6));

      expect(cfg.recommendedFramesFor(AnimalSpecies.cattle), 1);
      expect(cfg.recommendedFramesFor(AnimalSpecies.cattle, cattleFaceOnly: true), 3);
      expect(cfg.recommendedFramesFor(AnimalSpecies.sheep), 3);
      expect(cfg.recommendedFramesFor(AnimalSpecies.goat), 3);
    });

    test('extractMultiFrameCentroid combines 3 frames and uses MF3 threshold', () async {
      final tmpDir = Directory.systemTemp.createTempSync('asys_mf3_test');
      try {
        final files = <File>[];
        for (var k = 0; k < 3; k++) {
          final sample = img.Image(width: 120, height: 120, numChannels: 3);
          for (var y = 0; y < 120; y++) {
            for (var x = 0; x < 120; x++) {
              sample.setPixelRgb(
                x,
                y,
                (x * 3 + y + k * 5) % 256,
                (y * 2 + x + k * 3) % 256,
                ((x ^ y) + 60) % 256,
              );
            }
          }
          final f = File('${tmpDir.path}/frame_$k.png');
          await f.writeAsBytes(img.encodePng(sample));
          files.add(f);
        }

        final engine = MockInferenceEngine();
        final mf3 = await engine.extractMultiFrameCentroid(
          imageFiles: files,
          species: AnimalSpecies.sheep,
        );
        expect(mf3.framesUsed, 3);
        expect(mf3.usedMultiFrame3, isTrue);
        expect(mf3.primaryEmbedding.length, 512);

        final cfg = await MatchingConfig.loadFromAssets();
        final matcher = BiometricMatcher(config: cfg);
        final now = DateTime(2026, 12, 24);
        final sheep = Animal(
          id: 's-mf3',
          species: AnimalSpecies.sheep,
          earTagNo: 'TR-81-9999',
          createdAt: now,
          updatedAt: now,
        );
        final tpl = BiometricTemplate(
          id: 't-mf3',
          animalId: 's-mf3',
          modality: BiometricModality.sheepFace,
          angleLabel: AngleLabel.front,
          embedding: mf3.primaryEmbedding,
          modelVersion: 'test',
          capturedAt: now,
        );

        final decision = matcher.match(
          species: AnimalSpecies.sheep,
          galleryAnimals: [sheep],
          galleryTemplates: [tpl],
          primaryEmbedding: mf3.primaryEmbedding,
          primaryModality: mf3.primaryModality,
          isMultiFrame3: mf3.usedMultiFrame3,
        );
        expect(decision.isAccepted, isTrue);
        expect(decision.usedMultiFrame3, isTrue);
        expect(decision.thresholdUsed, closeTo(0.435, 1e-6));
      } finally {
        tmpDir.deleteSync(recursive: true);
      }
    });
  });
}
