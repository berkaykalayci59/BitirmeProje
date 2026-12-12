import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

import 'package:akilli_suru_yonetimi/main.dart';
import 'package:akilli_suru_yonetimi/models/domain_models.dart';
import 'package:akilli_suru_yonetimi/services/backup_service.dart';
import 'package:akilli_suru_yonetimi/services/biometric_matcher.dart';
import 'package:akilli_suru_yonetimi/services/image_preprocessing.dart';
import 'package:akilli_suru_yonetimi/services/inference_service.dart';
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
}
