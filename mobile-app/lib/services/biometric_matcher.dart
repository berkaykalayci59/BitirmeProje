import 'dart:math' as math;
import 'dart:typed_data';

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
    this.bestMatch,
    this.topCandidates = const [],
    required this.inferenceMs,
  });

  final bool isAccepted;
  final double thresholdUsed;
  final AnimalSpecies speciesEvaluated;
  final MatchCandidate? bestMatch;
  final List<MatchCandidate> topCandidates;
  final int inferenceMs;
}

/// Tür eşikleri ve sığır hibrit füzyon katsayıları.
class MatchingConfig {
  const MatchingConfig({
    this.muzzleWeight = 0.70,
    this.faceWeight = 0.30,
    this.thresholds = const {
      AnimalSpecies.cattle: 0.65,
      AnimalSpecies.sheep: 0.65,
      AnimalSpecies.goat: 0.65,
    },
    this.useCentroid = false,
  });

  final double muzzleWeight;
  final double faceWeight;
  final Map<AnimalSpecies, double> thresholds;
  final bool useCentroid;

  double thresholdFor(AnimalSpecies species) => thresholds[species] ?? 0.65;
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

  /// Tür kilidi altında galeri karşılaştırması ve eşik altı güvenli ret uygular.
  MatchDecision match({
    required AnimalSpecies species,
    required List<Animal> galleryAnimals,
    required List<BiometricTemplate> galleryTemplates,
    Float32List? primaryEmbedding,
    BiometricModality? primaryModality,
    Float32List? secondaryCattleFaceEmbedding,
    int inferenceMs = 0,
  }) {
    final threshold = config.thresholdFor(species);
    final speciesAnimals = galleryAnimals
        .where((a) => a.isActive && a.species == species)
        .toList();

    if (speciesAnimals.isEmpty ||
        (primaryEmbedding == null && secondaryCattleFaceEmbedding == null)) {
      return MatchDecision(
        isAccepted: false,
        thresholdUsed: threshold,
        speciesEvaluated: species,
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
    final accepted = best != null && best.score >= threshold;

    return MatchDecision(
      isAccepted: accepted,
      thresholdUsed: threshold,
      speciesEvaluated: species,
      bestMatch: best,
      topCandidates: candidates.take(3).toList(),
      inferenceMs: inferenceMs,
    );
  }
}
