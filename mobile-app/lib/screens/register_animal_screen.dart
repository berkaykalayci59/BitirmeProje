import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:uuid/uuid.dart';

import '../models/domain_models.dart';
import '../services/database_service.dart';
import '../services/inference_service.dart';
import '../services/ocr_service.dart';
import 'camera_capture_screen.dart';

/// 2 Adımlı Hayvan Kayıt (Enrollment) Ekranı:
/// 1) Kimlik Belgesi OCR / Manuel TÜRKVET küpe bilgisi
/// 2) 3 farklı açıdan (Düz, Hafif Sol, Hafif Sağ) biyometrik şablon kaydı
class RegisterAnimalScreen extends StatefulWidget {
  const RegisterAnimalScreen({
    super.key,
    required this.engine,
    required this.onRegistered,
  });

  final BiometricInferenceEngine engine;
  final VoidCallback onRegistered;

  @override
  State<RegisterAnimalScreen> createState() => _RegisterAnimalScreenState();
}

class _RegisterAnimalScreenState extends State<RegisterAnimalScreen> {
  final _earTagCtrl = TextEditingController();
  final _nameCtrl = TextEditingController();
  final _breedCtrl = TextEditingController();
  final _picker = ImagePicker();
  final _ocr = OfflineOcrService();
  final _uuid = const Uuid();

  AnimalSpecies _species = AnimalSpecies.cattle;
  bool _busy = false;
  final Map<AngleLabel, ExtractedBiometrics> _captured = {};

  static const _requiredAngles = [
    AngleLabel.front,
    AngleLabel.left,
    AngleLabel.right,
  ];

  @override
  void dispose() {
    _earTagCtrl.dispose();
    _nameCtrl.dispose();
    _breedCtrl.dispose();
    super.dispose();
  }

  Future<void> _scanPassportWithOcr() async {
    setState(() => _busy = true);
    try {
      final picked = await _picker.pickImage(
        source: ImageSource.camera,
        maxWidth: 1600,
      );
      if (picked == null) return;
      final tag = await _ocr.extractEarTagFromImagePath(picked.path);
      if (!mounted) return;
      if (tag != null) {
        _earTagCtrl.text = tag;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('OCR ile küpe no okundu: $tag')),
        );
      } else {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Belge okunamadı, lütfen küpe numarasını elle girin.'),
          ),
        );
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _captureAngle(AngleLabel angle, ImageSource source) async {
    setState(() => _busy = true);
    try {
      final File? file;
      if (source == ImageSource.camera) {
        file = await Navigator.of(context).push<File?>(
          MaterialPageRoute(
            builder: (_) => CameraCaptureScreen(
              species: _species,
              angleLabel: angle,
            ),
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

      if (file == null) return;

      final res = await widget.engine.extractFromFile(
        imageFile: file,
        species: _species,
      );

      if (!mounted) return;
      if (!res.quality.passed) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              res.quality.reason ?? 'Kalite kontrolünden geçemedi, tekrar çekin.',
            ),
          ),
        );
        return;
      }

      setState(() => _captured[angle] = res);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _saveAnimal() async {
    if (_captured.length < _requiredAngles.length || _busy) return;
    setState(() => _busy = true);
    try {
      final now = DateTime.now();
      final animalId = _uuid.v4();
      final animal = Animal(
        id: animalId,
        species: _species,
        earTagNo: _earTagCtrl.text.trim().isEmpty
            ? null
            : _earTagCtrl.text.trim(),
        nameOrCode: _nameCtrl.text.trim().isEmpty ? null : _nameCtrl.text.trim(),
        breed: _breedCtrl.text.trim().isEmpty ? null : _breedCtrl.text.trim(),
        createdAt: now,
        updatedAt: now,
      );

      final templates = _captured.entries
          .map(
            (e) => BiometricTemplate(
              id: _uuid.v4(),
              animalId: animalId,
              modality: e.value.primaryModality,
              angleLabel: e.key,
              embedding: e.value.primaryEmbedding,
              modelVersion: e.value.modelVersion,
              qualityScore: e.value.quality.laplacianVariance,
              capturedAt: now,
            ),
          )
          .toList();

      await DatabaseService.instance.insertAnimalWithTemplates(
        animal: animal,
        templates: templates,
      );

      if (!mounted) return;
      setState(() {
        _captured.clear();
        _earTagCtrl.clear();
        _nameCtrl.clear();
        _breedCtrl.clear();
      });
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Hayvan şifreli veri tabanına kaydedildi.')),
      );
      widget.onRegistered();
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final readyToSave = _captured.length == _requiredAngles.length && !_busy;

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        const Text(
          '1. Adım: Hayvan Bilgileri ve Küpe (TÜRKVET)',
          style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
        ),
        const SizedBox(height: 8),
        SegmentedButton<AnimalSpecies>(
          segments: AnimalSpecies.values
              .map(
                (s) => ButtonSegment<AnimalSpecies>(
                  value: s,
                  label: Text(s.labelTr),
                ),
              )
              .toList(),
          selected: {_species},
          onSelectionChanged: (v) => setState(() {
            _species = v.first;
            _captured.clear();
          }),
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            Expanded(
              child: TextField(
                controller: _earTagCtrl,
                decoration: const InputDecoration(
                  labelText: 'TÜRKVET Küpe No (Örn: TR-81-0429)',
                  border: OutlineInputBorder(),
                ),
              ),
            ),
            const SizedBox(width: 8),
            SizedBox(
              height: 56,
              child: OutlinedButton.icon(
                onPressed: _busy ? null : _scanPassportWithOcr,
                icon: const Icon(Icons.document_scanner_outlined),
                label: const Text('OCR'),
              ),
            ),
          ],
        ),
        const SizedBox(height: 10),
        TextField(
          controller: _nameCtrl,
          decoration: const InputDecoration(
            labelText: 'Çiftlik Adı / Kodu (Opsiyonel)',
            border: OutlineInputBorder(),
          ),
        ),
        const SizedBox(height: 10),
        TextField(
          controller: _breedCtrl,
          decoration: InputDecoration(
            labelText: 'Irk',
            hintText: 'Örn: ${_species.exampleBreeds.first}',
            border: const OutlineInputBorder(),
          ),
        ),
        const SizedBox(height: 6),
        Align(
          alignment: Alignment.centerLeft,
          child: Text(
            '${_species.labelTr} ırk örnekleri (seçmek için dokunun):',
            style: Theme.of(context).textTheme.bodySmall,
          ),
        ),
        const SizedBox(height: 6),
        Wrap(
          spacing: 6,
          runSpacing: 6,
          children: _species.exampleBreeds
              .map(
                (breed) => ActionChip(
                  label: Text(breed),
                  onPressed: _busy
                      ? null
                      : () => setState(() => _breedCtrl.text = breed),
                ),
              )
              .toList(),
        ),
        const SizedBox(height: 20),
        const Text(
          '2. Adım: 3 Açıdan Biyometrik Kayıt (Küpe Takılıyken)',
          style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
        ),
        const SizedBox(height: 8),
        for (final angle in _requiredAngles)
          Card(
            child: ListTile(
              leading: Icon(
                _captured.containsKey(angle)
                    ? Icons.check_circle
                    : Icons.radio_button_unchecked,
                color: _captured.containsKey(angle) ? Colors.green : Colors.grey,
              ),
              title: Text('${angle.labelTr} Açısı'),
              subtitle: Text(
                _captured.containsKey(angle)
                    ? 'Kaydedildi (${_captured[angle]!.inferenceMs} ms)'
                    : 'Henüz çekilmedi',
              ),
              trailing: Wrap(
                spacing: 4,
                children: [
                  IconButton(
                    tooltip: 'Kameradan Çek',
                    onPressed: _busy
                        ? null
                        : () => _captureAngle(angle, ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                  ),
                  IconButton(
                    tooltip: 'Galeriden Seç',
                    onPressed: _busy
                        ? null
                        : () => _captureAngle(angle, ImageSource.gallery),
                    icon: const Icon(Icons.photo_outlined),
                  ),
                ],
              ),
            ),
          ),
        const SizedBox(height: 16),
        SizedBox(
          height: 56,
          child: FilledButton.icon(
            onPressed: readyToSave ? _saveAnimal : null,
            icon: const Icon(Icons.save_outlined),
            label: Text(
              readyToSave
                  ? 'Hayvanı Şifreli Kaydet'
                  : 'Devam etmek için 3 açıyı tamamlayın (${_captured.length}/3)',
            ),
          ),
        ),
      ],
    );
  }
}
