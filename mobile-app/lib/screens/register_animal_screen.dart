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
/// 1) Kimlik Bilgileri (Sığır sekmesine özel Pasaport Tara OCR + manuel TÜRKVET küpe no)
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
  final _birthDateCtrl = TextEditingController();
  final _notesCtrl = TextEditingController();
  final _picker = ImagePicker();
  final _ocr = OfflineOcrService();
  final _uuid = const Uuid();

  AnimalSpecies _species = AnimalSpecies.cattle;
  String _gender = 'unknown';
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
    _birthDateCtrl.dispose();
    _notesCtrl.dispose();
    super.dispose();
  }

  /// Sadece Sığır sekmesinde sunulan çevrimdışı pasaport OCR ayrıştırıcısı.
  Future<void> _scanCattlePassportWithOcr() async {
    if (_species != AnimalSpecies.cattle) return;
    setState(() => _busy = true);
    try {
      final picked = await _picker.pickImage(
        source: ImageSource.camera,
        maxWidth: 1600,
      );
      if (picked == null) return;
      final parsed = await _ocr.scanPassportFromImagePath(picked.path);
      if (!mounted) return;

      if (!parsed.hasAnyField) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text(
              'Pasaport bilgileri okunamadı, lütfen alanları elle girin.',
            ),
          ),
        );
        return;
      }

      setState(() {
        if (parsed.earTagNo != null) _earTagCtrl.text = parsed.earTagNo!;
        if (parsed.birthDate != null) _birthDateCtrl.text = parsed.birthDate!;
        if (parsed.gender != null) _gender = parsed.gender!;
        if (parsed.breed != null) _breedCtrl.text = parsed.breed!;
        if (parsed.notes != null) {
          final existing = _notesCtrl.text.trim();
          _notesCtrl.text = existing.isEmpty
              ? parsed.notes!
              : '$existing • ${parsed.notes!}';
        }
      });

      final filled = <String>[
        if (parsed.earTagNo != null) 'Küpe',
        if (parsed.birthDate != null) 'Doğum Tarihi',
        if (parsed.gender != null) 'Cinsiyet',
        if (parsed.breed != null) 'Irk',
        if (parsed.notes != null) 'Notlar',
      ];
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Pasaporttan okundu: ${filled.join(', ')}'),
        ),
      );
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  /// Koyun ve keçi kulak küpesinden çevrimdışı OCR ile küpe numarası okur.
  Future<void> _scanEarTagWithOcr() async {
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
        setState(() => _earTagCtrl.text = tag);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('OCR ile küpe no okundu: $tag')),
        );
      } else {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Küpe okunamadı, lütfen numarayı elle girin.'),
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
        gender: _gender,
        birthDate: _birthDateCtrl.text.trim().isEmpty
            ? null
            : _birthDateCtrl.text.trim(),
        notes: _notesCtrl.text.trim().isEmpty ? null : _notesCtrl.text.trim(),
        createdAt: now,
        updatedAt: now,
      );

      final templates = <BiometricTemplate>[
        for (final e in _captured.entries) ...[
          BiometricTemplate(
            id: _uuid.v4(),
            animalId: animalId,
            modality: e.value.primaryModality,
            angleLabel: e.key,
            embedding: e.value.primaryEmbedding,
            modelVersion: e.value.modelVersion,
            qualityScore: e.value.quality.laplacianVariance,
            capturedAt: now,
          ),
          if (e.value.secondaryCattleFaceEmbedding != null)
            BiometricTemplate(
              id: _uuid.v4(),
              animalId: animalId,
              modality: BiometricModality.cattleFace,
              angleLabel: e.key,
              embedding: e.value.secondaryCattleFaceEmbedding!,
              modelVersion: e.value.modelVersion,
              qualityScore: e.value.quality.laplacianVariance,
              capturedAt: now,
            ),
        ],
      ];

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
        _birthDateCtrl.clear();
        _notesCtrl.clear();
        _gender = 'unknown';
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
    final breedHint = _species.exampleBreeds.take(3).join(', ');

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
                  icon: Text(
                    s.speciesEmoji,
                    style: const TextStyle(fontSize: 18),
                  ),
                ),
              )
              .toList(),
          selected: {_species},
          onSelectionChanged: (v) => setState(() {
            _species = v.first;
            _captured.clear();
          }),
        ),
        if (_species == AnimalSpecies.cattle) ...[
          const SizedBox(height: 12),
          SizedBox(
            height: 48,
            child: FilledButton.tonalIcon(
              onPressed: _busy ? null : _scanCattlePassportWithOcr,
              icon: const Icon(Icons.document_scanner_outlined),
              label: const Text('Pasaport Tara (OCR)'),
            ),
          ),
        ],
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
            if (_species != AnimalSpecies.cattle) ...[
              const SizedBox(width: 8),
              SizedBox(
                height: 56,
                child: OutlinedButton.icon(
                  onPressed: _busy ? null : _scanEarTagWithOcr,
                  icon: const Icon(Icons.document_scanner_outlined),
                  label: const Text('OCR'),
                ),
              ),
            ],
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
            labelText: 'Irk (Örn: $breedHint)',
            border: const OutlineInputBorder(),
          ),
        ),
        const SizedBox(height: 6),
        Wrap(
          spacing: 6,
          runSpacing: 4,
          children: [
            for (final b in _species.exampleBreeds.take(4))
              ActionChip(
                label: Text(b, style: const TextStyle(fontSize: 12)),
                visualDensity: VisualDensity.compact,
                onPressed: () => setState(() => _breedCtrl.text = b),
              ),
          ],
        ),
        const SizedBox(height: 10),
        Row(
          children: [
            Expanded(
              child: DropdownButtonFormField<String>(
                initialValue: _gender,
                decoration: const InputDecoration(
                  labelText: 'Cinsiyet',
                  border: OutlineInputBorder(),
                ),
                items: const [
                  DropdownMenuItem(value: 'unknown', child: Text('Belirtilmedi')),
                  DropdownMenuItem(value: 'female', child: Text('Dişi')),
                  DropdownMenuItem(value: 'male', child: Text('Erkek')),
                ],
                onChanged: (v) => setState(() => _gender = v ?? 'unknown'),
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: TextField(
                controller: _birthDateCtrl,
                decoration: InputDecoration(
                  labelText: 'Doğum Tarihi',
                  hintText: 'YYYY-AA-GG',
                  border: const OutlineInputBorder(),
                  suffixIcon: IconButton(
                    tooltip: 'Takvimden Seç',
                    icon: const Icon(Icons.calendar_today_outlined),
                    onPressed: () async {
                      final picked = await showDatePicker(
                        context: context,
                        initialDate: DateTime.now(),
                        firstDate: DateTime(2005),
                        lastDate: DateTime.now(),
                      );
                      if (picked != null && mounted) {
                        setState(() {
                          _birthDateCtrl.text =
                              picked.toIso8601String().substring(0, 10);
                        });
                      }
                    },
                  ),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 10),
        TextField(
          controller: _notesCtrl,
          decoration: InputDecoration(
            labelText: _species == AnimalSpecies.cattle
                ? 'Notlar (Anne Küpe / Pasaport Seri No vb.)'
                : 'Notlar (Opsiyonel)',
            border: const OutlineInputBorder(),
          ),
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
