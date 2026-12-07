import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:akilli_suru_yonetimi/main.dart';
import 'package:akilli_suru_yonetimi/models/domain_models.dart';
import 'package:akilli_suru_yonetimi/services/biometric_matcher.dart';
import 'package:akilli_suru_yonetimi/services/inference_service.dart';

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
}
