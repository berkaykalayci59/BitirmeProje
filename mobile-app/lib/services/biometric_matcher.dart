import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;

import '../models/domain_models.dart';

/// Tekil hayvan eşleşme adayı ve benzerlik skoru.
class MatchCandidate {
  const MatchCandidate({
    required this.animal,
    required this.score,
    this.muzzleScore,
    this.faceScore,
  });

  final Animal animal;
  final double score;
  final double? muzzleScore;
  final double? faceScore;
}

/// Açık küme güvenli ret kararı dahil eşleştirme sonucu.
class MatchDecision {
  const MatchDecision({
    required this.isAccepted,
    required this.thresholdUsed,
    required this.speciesEvaluated,
    this.matchedModalityKey,
    this.usedMultiFrame3 = false,
    this.bestMatch,
    this.topCandidates = const [],
    required this.inferenceMs,
  });

  final bool isAccepted;
  final double thresholdUsed;
  final AnimalSpecies speciesEvaluated;
  final String? matchedModalityKey;
  final bool usedMultiFrame3;
  final MatchCandidate? bestMatch;
  final List<MatchCandidate> topCandidates;
  final int inferenceMs;
}

/// Tür/modalite eşikleri, çoklu kare (MF3) ayarları ve sığır hibrit füzyon katsayıları.
class MatchingConfig {
  const MatchingConfig({
    this.muzzleWeight = 0.55,
    this.faceWeight = 0.45,
    this.thresholds = const {
      AnimalSpecies.cattle: 0.45,
      AnimalSpecies.sheep: 0.415,
      AnimalSpecies.goat: 0.51,
    },
    this.modalityThresholds,
    this.multiframe3Thresholds = const {
      'cattle_muzzle': 0.4975,
      'cattle_face': 0.445,
      'sheep_face': 0.435,
      'goat_face': 0.5375,
    },
    this.recommendedFrames = const {
      'cattle_muzzle': 1,
      'cattle_hybrid': 1,
      'cattle_face': 3,
      'sheep_face': 3,
      'goat_face': 3,
    },
    this.useCentroid = true,
  });

  static const Map<String, double> defaultModalityThresholds = {
    'cattle_muzzle': 0.45,
    'cattle_face': 0.395,
    'sheep_face': 0.415,
    'goat_face': 0.51,
    'cattle_hybrid': 0.32,
  };

  final double muzzleWeight;
  final double faceWeight;
  final Map<AnimalSpecies, double> thresholds;
  final Map<String, double>? modalityThresholds;
  final Map<String, double> multiframe3Thresholds;
  final Map<String, int> recommendedFrames;
  final bool useCentroid;

  /// `assets/specs/model_metadata.json` sözleşmesinden kalibre edilmiş değerleri yükler.
  static Future<MatchingConfig> loadFromAssets({
    String assetPath = 'assets/specs/model_metadata.json',
  }) async {
    try {
      final raw = await rootBundle.loadString(assetPath);
      final map = jsonDecode(raw) as Map<String, dynamic>;
      return MatchingConfig.fromMetadataJson(map);
    } catch (_) {
      return const MatchingConfig(
        modalityThresholds: defaultModalityThresholds,
      );
    }
  }

  factory MatchingConfig.fromMetadataJson(Map<String, dynamic> root) {
    final matching = (root['matching'] as Map<String, dynamic>?) ?? const {};
    final weights =
        (matching['cattle_hybrid_weights'] as Map<String, dynamic>?) ??
        const {};
    final rawThresh =
        (matching['thresholds'] as Map<String, dynamic>?) ?? const {};
    final rawMf3 =
        (matching['thresholds_multiframe_3'] as Map<String, dynamic>?) ??
        const {};
    final rawRecFrames =
        (matching['recommended_frames'] as Map<String, dynamic>?) ?? const {};

    final modThresh = <String, double>{...defaultModalityThresholds};
    for (final e in rawThresh.entries) {
      if (e.value is num) modThresh[e.key] = (e.value as num).toDouble();
    }

    final mf3Thresh = <String, double>{
      'cattle_muzzle': 0.4975,
      'cattle_face': 0.445,
      'sheep_face': 0.435,
      'goat_face': 0.5375,
    };
    for (final e in rawMf3.entries) {
      if (e.value is num) mf3Thresh[e.key] = (e.value as num).toDouble();
    }

    final recFrames = <String, int>{
      'cattle_muzzle': 1,
      'cattle_hybrid': 1,
      'cattle_face': 3,
      'sheep_face': 3,
      'goat_face': 3,
    };
    for (final e in rawRecFrames.entries) {
      if (e.value is num) recFrames[e.key] = (e.value as num).toInt();
    }

    return MatchingConfig(
      muzzleWeight: (weights['muzzle'] as num?)?.toDouble() ?? 0.55,
      faceWeight: (weights['face'] as num?)?.toDouble() ?? 0.45,
      thresholds: {
        AnimalSpecies.cattle: modThresh['cattle_muzzle'] ?? 0.45,
        AnimalSpecies.sheep: modThresh['sheep_face'] ?? 0.415,
        AnimalSpecies.goat: modThresh['goat_face'] ?? 0.51,
      },
      modalityThresholds: modThresh,
      multiframe3Thresholds: mf3Thresh,
      recommendedFrames: recFrames,
      useCentroid: true,
    );
  }

  int recommendedFramesFor(AnimalSpecies species, {bool cattleFaceOnly = false}) {
    final key = switch (species) {
      AnimalSpecies.cattle => cattleFaceOnly ? 'cattle_face' : 'cattle_muzzle',
      AnimalSpecies.sheep => 'sheep_face',
      AnimalSpecies.goat => 'goat_face',
    };
    return recommendedFrames[key] ?? 1;
  }

  double thresholdFor(AnimalSpecies species) =>
      thresholds[species] ?? defaultModalityThresholds['cattle_muzzle']!;

  double thresholdForKey(
    String modalityKey, {
    required AnimalSpecies fallbackSpecies,
    bool multiFrame3 = false,
  }) {
    // Özel test konfigürasyonu yalnızca `thresholds` geçildiyse ona saygı duy
    final map = modalityThresholds;
    if (map == null) {
      return thresholdFor(fallbackSpecies);
    }
    if (multiFrame3 && multiframe3Thresholds.containsKey(modalityKey)) {
      return multiframe3Thresholds[modalityKey]!;
    }
    return map[modalityKey] ?? thresholdFor(fallbackSpecies);
  }
}

/// Saf Dart kosinüs benzerliği, tür filtreli arama ve açık küme güvenli ret motoru.
class BiometricMatcher {
  const BiometricMatcher({this.config = const MatchingConfig()});

  final MatchingConfig config;

  static double cosineSimilarity(Float32List a, Float32List b) {
    if (a.length != b.length || a.isEmpty) {
      throw ArgumentError(
        'Vektör boyutları uyuşmuyor: ${a.length} vs ${b.length}',
      );
    }
    var dot = 0.0;
    var normA = 0.0;
    var normB = 0.0;
    for (var i = 0; i < a.length; i++) {
      final va = a[i];
      final vb = b[i];
      dot += va * vb;
      normA += va * va;
      normB += vb * vb;
    }
    final denom = math.sqrt(normA) * math.sqrt(normB);
    if (denom <= 1e-12) return 0.0;
    return (dot / denom).clamp(-1.0, 1.0);
  }

  static Float32List computeCentroid(List<Float32List> vectors) {
    if (vectors.isEmpty) {
      throw ArgumentError('Centroid için en az 1 vektör gerekir.');
    }
    final dim = vectors.first.length;
    final sum = Float32List(dim);
    for (final v in vectors) {
      for (var i = 0; i < dim; i++) {
        sum[i] += v[i];
      }
    }
    return l2Normalize(sum);
  }

  double _scoreAgainstTemplates(
    Float32List query,
    List<BiometricTemplate> templates,
  ) {
    if (templates.isEmpty) return -1.0;
    if (config.useCentroid) {
      final centroid = computeCentroid(
        templates.map((t) => t.embedding).toList(),
      );
      return cosineSimilarity(query, centroid);
    }
    var best = -1.0;
    for (final tpl in templates) {
      final sim = cosineSimilarity(query, tpl.embedding);
      if (sim > best) best = sim;
    }
    return best;
  }

  String _modalityKeyFor({
    required AnimalSpecies species,
    BiometricModality? primaryModality,
    MatchCandidate? best,
  }) {
    if (species == AnimalSpecies.cattle) {
      if (best != null) {
        if (best.muzzleScore != null && best.faceScore != null) {
          return 'cattle_hybrid';
        }
        if (best.muzzleScore != null) return 'cattle_muzzle';
        if (best.faceScore != null) return 'cattle_face';
      }
      if (primaryModality == BiometricModality.cattleFace) {
        return 'cattle_face';
      }
      return 'cattle_muzzle';
    }
    return species == AnimalSpecies.sheep ? 'sheep_face' : 'goat_face';
  }

  /// Tür kilidi altında galeri karşılaştırması ve eşik altı güvenli ret uygular.
  MatchDecision match({
    required AnimalSpecies species,
    required List<Animal> galleryAnimals,
    required List<BiometricTemplate> galleryTemplates,
    Float32List? primaryEmbedding,
    BiometricModality? primaryModality,
    Float32List? secondaryCattleFaceEmbedding,
    bool isMultiFrame3 = false,
    int inferenceMs = 0,
  }) {
    final defaultKey = _modalityKeyFor(
      species: species,
      primaryModality: primaryModality,
    );
    final defaultThreshold = config.thresholdForKey(
      defaultKey,
      fallbackSpecies: species,
      multiFrame3: isMultiFrame3,
    );
    final speciesAnimals = galleryAnimals
        .where((a) => a.isActive && a.species == species)
        .toList();

    if (speciesAnimals.isEmpty ||
        (primaryEmbedding == null && secondaryCattleFaceEmbedding == null)) {
      return MatchDecision(
        isAccepted: false,
        thresholdUsed: defaultThreshold,
        speciesEvaluated: species,
        matchedModalityKey: defaultKey,
        usedMultiFrame3: isMultiFrame3,
        inferenceMs: inferenceMs,
      );
    }

    final templatesByAnimal = <String, List<BiometricTemplate>>{};
    for (final t in galleryTemplates) {
      if (t.modality.species != species) continue;
      templatesByAnimal.putIfAbsent(t.animalId, () => []).add(t);
    }

    final candidates = <MatchCandidate>[];
    for (final animal in speciesAnimals) {
      final animalTemplates = templatesByAnimal[animal.id] ?? const [];
      if (animalTemplates.isEmpty) continue;

      if (species == AnimalSpecies.cattle) {
        final muzzleTemplates = animalTemplates
            .where((t) => t.modality == BiometricModality.cattleMuzzle)
            .toList();
        final faceTemplates = animalTemplates
            .where((t) => t.modality == BiometricModality.cattleFace)
            .toList();

        double? muzzleSim;
        if (primaryEmbedding != null &&
            primaryModality == BiometricModality.cattleMuzzle &&
            muzzleTemplates.isNotEmpty) {
          muzzleSim = _scoreAgainstTemplates(primaryEmbedding, muzzleTemplates);
        }

        double? faceSim;
        final faceQuery = primaryModality == BiometricModality.cattleFace
            ? primaryEmbedding
            : secondaryCattleFaceEmbedding;
        if (faceQuery != null && faceTemplates.isNotEmpty) {
          faceSim = _scoreAgainstTemplates(faceQuery, faceTemplates);
        }

        double? combined;
        if (muzzleSim != null && faceSim != null) {
          final wSum = config.muzzleWeight + config.faceWeight;
          combined =
              (config.muzzleWeight * muzzleSim + config.faceWeight * faceSim) /
              (wSum > 0 ? wSum : 1.0);
        } else {
          combined = muzzleSim ?? faceSim;
        }

        if (combined != null) {
          candidates.add(
            MatchCandidate(
              animal: animal,
              score: combined,
              muzzleScore: muzzleSim,
              faceScore: faceSim,
            ),
          );
        }
      } else {
        final targetModality = species == AnimalSpecies.sheep
            ? BiometricModality.sheepFace
            : BiometricModality.goatFace;
        final matchingTemplates = animalTemplates
            .where((t) => t.modality == targetModality)
            .toList();
        if (primaryEmbedding != null && matchingTemplates.isNotEmpty) {
          final sim = _scoreAgainstTemplates(
            primaryEmbedding,
            matchingTemplates,
          );
          candidates.add(MatchCandidate(animal: animal, score: sim));
        }
      }
    }

    candidates.sort((a, b) => b.score.compareTo(a.score));
    final best = candidates.isNotEmpty ? candidates.first : null;
    final activeKey = _modalityKeyFor(
      species: species,
      primaryModality: primaryModality,
      best: best,
    );
    final activeThreshold = config.thresholdForKey(
      activeKey,
      fallbackSpecies: species,
      multiFrame3: isMultiFrame3,
    );
    final accepted = best != null && best.score >= activeThreshold;

    return MatchDecision(
      isAccepted: accepted,
      thresholdUsed: activeThreshold,
      speciesEvaluated: species,
      matchedModalityKey: activeKey,
      usedMultiFrame3: isMultiFrame3,
      bestMatch: best,
      topCandidates: candidates.take(3).toList(),
      inferenceMs: inferenceMs,
    );
  }
}
