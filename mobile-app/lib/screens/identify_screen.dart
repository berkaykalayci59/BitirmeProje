import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../models/domain_models.dart';
import '../services/biometric_matcher.dart';
import '../services/database_service.dart';
import '../services/inference_service.dart';
import 'animal_detail_screen.dart';
import 'camera_capture_screen.dart';

/// Tür kilidi altında canlı kamera / galeri görselinden biyometrik tanıma & güvenli ret ekranı.
class IdentifyScreen extends StatefulWidget {
  const IdentifyScreen({super.key, required this.engine});

  final BiometricInferenceEngine engine;

  @override
  State<IdentifyScreen> createState() => _IdentifyScreenState();
}

class _IdentifyScreenState extends State<IdentifyScreen> {
  final ImagePicker _picker = ImagePicker();
  final BiometricMatcher _matcher = const BiometricMatcher();

  AnimalSpecies _selectedSpecies = AnimalSpecies.cattle;
  bool _busy = false;
  MatchDecision? _decision;
  QualityCheckResult? _quality;
  File? _lastImage;
  String? _error;

  Future<void> _captureAndIdentify(ImageSource source) async {
    setState(() {
      _busy = true;
      _error = null;
    });

    try {
      final File? file;
      if (source == ImageSource.camera) {
        file = await Navigator.of(context).push<File?>(
          MaterialPageRoute(
            builder: (_) => CameraCaptureScreen(species: _selectedSpecies),
          ),
        );
      } else {
        final picked = await _picker.pickImage(
          source: source,
          maxWidth: 1280,
          imageQuality: 90,
        );
        file = picked == null ? null : File(picked.path);
      }

      if (file == null) {
        if (mounted) setState(() => _busy = false);
        return;
      }

      final extracted = await widget.engine.extractFromFile(
        imageFile: file,
        species: _selectedSpecies,
      );

      final db = DatabaseService.instance;
      await db.database;

      final decision = _matcher.match(
        species: _selectedSpecies,
        galleryAnimals: db.cachedAnimals,
        galleryTemplates: db.cachedTemplates,
        primaryEmbedding: extracted.primaryEmbedding,
        primaryModality: extracted.primaryModality,
        secondaryCattleFaceEmbedding: extracted.secondaryCattleFaceEmbedding,
        inferenceMs: extracted.inferenceMs,
      );

      if (mounted) {
        setState(() {
          _lastImage = file;
          _quality = extracted.quality;
          _decision = decision;
        });
      }
    } catch (e) {
      if (mounted) setState(() => _error = 'Tanıma sırasında hata: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final db = DatabaseService.instance;
    final speciesCount = db.cachedAnimals
        .where((a) => a.species == _selectedSpecies)
        .length;

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        if (widget.engine.isMock)
          Container(
            padding: const EdgeInsets.all(10),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: Colors.amber.shade50,
              border: Border.all(color: Colors.amber.shade400),
              borderRadius: BorderRadius.circular(10),
            ),
            child: const Row(
              children: [
                Icon(Icons.science_outlined, color: Colors.amber),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Duman Testi / Mock Modu Aktif (.tflite ağırlıkları bekleniyor)',
                    style: TextStyle(fontSize: 12.5),
                  ),
                ),
              ],
            ),
          ),
        const Text(
          'Hızlı Tür Kilidi',
          style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
        ),
        const SizedBox(height: 8),
        SegmentedButton<AnimalSpecies>(
          segments: AnimalSpecies.values
              .map(
                (s) => ButtonSegment<AnimalSpecies>(
                  value: s,
                  label: Text(s.labelTr),
                  icon: Text(
                    s.speciesEmoji,
                    style: const TextStyle(fontSize: 18),
                  ),
                ),
              )
              .toList(),
          selected: {_selectedSpecies},
          onSelectionChanged: (val) => setState(() {
            _selectedSpecies = val.first;
            _decision = null;
          }),
        ),
        const SizedBox(height: 8),
        Text(
          'Galeride kayıtlı ${_selectedSpecies.labelTr.toLowerCase()} sayısı: $speciesCount',
          style: Theme.of(context).textTheme.bodySmall,
        ),
        const SizedBox(height: 16),
        Row(
          children: [
            Expanded(
              child: SizedBox(
                height: 58,
                child: FilledButton.icon(
                  onPressed: _busy
                      ? null
                      : () => _captureAndIdentify(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Kamera ile Tanı'),
                ),
              ),
            ),
            const SizedBox(width: 10),
            SizedBox(
              height: 58,
              child: OutlinedButton.icon(
                onPressed: _busy
                    ? null
                    : () => _captureAndIdentify(ImageSource.gallery),
                icon: const Icon(Icons.photo_library_outlined),
                label: const Text('Galeri'),
              ),
            ),
          ],
        ),
        const SizedBox(height: 16),
        if (_busy) const Center(child: CircularProgressIndicator()),
        if (_error != null)
          Card(
            color: Colors.red.shade50,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(_error!, style: TextStyle(color: Colors.red.shade900)),
            ),
          ),
        if (_quality != null && !_quality!.passed)
          Card(
            color: Colors.orange.shade50,
            child: ListTile(
              leading: const Icon(Icons.warning_amber, color: Colors.orange),
              title: const Text('Kalite Kapısı Uyarısı'),
              subtitle: Text(_quality!.reason ?? 'Görüntü kalitesi düşük.'),
            ),
          ),
        if (_decision != null) _buildDecisionCard(context, _decision!),
        if (_lastImage != null) ...[
          const SizedBox(height: 12),
          ClipRRect(
            borderRadius: BorderRadius.circular(12),
            child: Image.file(_lastImage!, height: 180, fit: BoxFit.cover),
          ),
        ],
      ],
    );
  }

  Widget _buildDecisionCard(BuildContext context, MatchDecision decision) {
    if (decision.isAccepted && decision.bestMatch != null) {
      final best = decision.bestMatch!;
      final pct = (best.score * 100).toStringAsFixed(1);
      return Card(
        color: Colors.green.shade50,
        shape: RoundedRectangleBorder(
          side: BorderSide(color: Colors.green.shade600, width: 1.5),
          borderRadius: BorderRadius.circular(12),
        ),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Icon(Icons.check_circle, color: Colors.green.shade700),
                  const SizedBox(width: 8),
                  const Text(
                    'KİMLİK DOĞRULANDI',
                    style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Text(
                best.animal.displayName,
                style: Theme.of(context).textTheme.titleLarge,
              ),
              Text(
                'TÜRKVET Küpe: ${best.animal.earTagNo ?? "Belirtilmedi"} • '
                'Benzerlik: %$pct • ${decision.inferenceMs} ms',
              ),
              const SizedBox(height: 12),
              FilledButton.tonalIcon(
                onPressed: () => Navigator.of(context).push(
                  MaterialPageRoute(
                    builder: (_) => AnimalDetailScreen(animal: best.animal),
                  ),
                ),
                icon: const Icon(Icons.medical_information_outlined),
                label: const Text('Sağlık & Aşı Kartını Aç'),
              ),
            ],
          ),
        ),
      );
    }

    final bestScore = decision.bestMatch != null
        ? '%${(decision.bestMatch!.score * 100).toStringAsFixed(1)}'
        : '—';
    return Card(
      color: Colors.red.shade50,
      shape: RoundedRectangleBorder(
        side: BorderSide(color: Colors.red.shade400, width: 1.5),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(Icons.shield_outlined, color: Colors.red.shade700),
                const SizedBox(width: 8),
                const Text(
                  'GÜVENLİ RET (Tanınamadı)',
                  style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              'Benzerlik skoru ($bestScore), güvenlik eşiğinin '
              '(%${(decision.thresholdUsed * 100).toStringAsFixed(0)}) altında kaldı. '
              'Yanlış müdahaleyi önlemek için eşleştirme yapılmadı.',
            ),
            const SizedBox(height: 4),
            Text(
              'Çıkarım süresi: ${decision.inferenceMs} ms',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }
}
