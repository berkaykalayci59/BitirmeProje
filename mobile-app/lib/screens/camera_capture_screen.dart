import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../models/domain_models.dart';

/// Karanlık ahır ve mera koşulları için el feneri (Torch) destekli,
/// tek elle / eldivenle kullanılabilen canlı çekim ekranı (`frameCount == 3` iken ardışık 3 kare).
class CameraCaptureScreen extends StatefulWidget {
  const CameraCaptureScreen({
    super.key,
    required this.species,
    this.angleLabel,
    this.frameCount = 1,
  });

  final AnimalSpecies species;
  final AngleLabel? angleLabel;
  final int frameCount;

  /// Tek kare veya 3 ardışık kare (MF3 modu) çekip dosya listesi döndürür.
  static Future<List<File>> captureFrames(
    BuildContext context, {
    required AnimalSpecies species,
    int frameCount = 1,
    AngleLabel? angleLabel,
  }) async {
    final result = await Navigator.of(context).push<Object?>(
      MaterialPageRoute(
        builder: (_) => CameraCaptureScreen(
          species: species,
          angleLabel: angleLabel,
          frameCount: frameCount,
        ),
      ),
    );
    if (result is List<File>) return result;
    if (result is File) return [result];
    return const [];
  }

  @override
  State<CameraCaptureScreen> createState() => _CameraCaptureScreenState();
}

class _CameraCaptureScreenState extends State<CameraCaptureScreen>
    with WidgetsBindingObserver {
  CameraController? _controller;
  bool _initializing = true;
  bool _capturing = false;
  int _capturedSoFar = 0;
  bool _torchOn = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCamera();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) {
      ctrl.dispose();
    } else if (state == AppLifecycleState.resumed) {
      _initCamera();
    }
  }

  Future<void> _initCamera() async {
    setState(() {
      _initializing = true;
      _error = null;
    });
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        if (mounted) {
          setState(() {
            _error = 'Cihazda kullanılabilir kamera bulunamadı.';
            _initializing = false;
          });
        }
        return;
      }

      final backCamera = cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );

      final ctrl = CameraController(
        backCamera,
        ResolutionPreset.high,
        enableAudio: false,
      );
      await ctrl.initialize();
      await ctrl.setFlashMode(FlashMode.off);

      if (!mounted) {
        await ctrl.dispose();
        return;
      }
      setState(() {
        _controller = ctrl;
        _torchOn = false;
        _initializing = false;
      });
    } catch (e) {
      if (mounted) {
        setState(() {
          _error = 'Kamera başlatılamadı: $e';
          _initializing = false;
        });
      }
    }
  }

  Future<void> _toggleTorch() async {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized) return;
    final next = !_torchOn;
    try {
      await ctrl.setFlashMode(next ? FlashMode.torch : FlashMode.off);
      if (mounted) setState(() => _torchOn = next);
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('El feneri açılamadı: $e')),
      );
    }
  }

  Future<void> _capture() async {
    final ctrl = _controller;
    if (ctrl == null || !ctrl.value.isInitialized || _capturing) return;
    final targetCount = widget.frameCount < 1 ? 1 : widget.frameCount;
    setState(() {
      _capturing = true;
      _capturedSoFar = 0;
    });
    try {
      final files = <File>[];
      for (var i = 0; i < targetCount; i++) {
        final xfile = await ctrl.takePicture();
        files.add(File(xfile.path));
        if (mounted) {
          setState(() => _capturedSoFar = i + 1);
        }
        if (i + 1 < targetCount) {
          await Future<void>.delayed(const Duration(milliseconds: 180));
        }
      }
      if (_torchOn) {
        await ctrl.setFlashMode(FlashMode.off);
      }
      if (!mounted) return;
      if (targetCount == 1) {
        Navigator.of(context).pop(files.first);
      } else {
        Navigator.of(context).pop(files);
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _capturing = false;
          _capturedSoFar = 0;
        });
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Fotoğraf çekilemedi: $e')),
        );
      }
    }
  }

  String get _framingHint {
    final angleText = widget.angleLabel == null
        ? ''
        : ' (${widget.angleLabel!.labelTr} Açısı)';
    return switch (widget.species) {
      AnimalSpecies.cattle =>
        'Sığır Burun/Yüz$angleText: Yemlikte sabit dururken 20–40 cm yakından ortalayın.',
      AnimalSpecies.sheep =>
        'Koyun Yüzü$angleText: 1–2 m mesafeden yüzü çerçevenin içine alın.',
      AnimalSpecies.goat =>
        'Keçi Yüzü$angleText: 1–2 m mesafeden yüzü çerçevenin içine alın.',
    };
  }

  @override
  Widget build(BuildContext context) {
    final ctrl = _controller;

    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        backgroundColor: Colors.black87,
        foregroundColor: Colors.white,
        title: Text('${widget.species.labelTr} Çekimi'),
        actions: [
          IconButton(
            tooltip: _torchOn ? 'El Fenerini Kapat' : 'El Fenerini Aç',
            onPressed: _toggleTorch,
            icon: Icon(
              _torchOn ? Icons.flashlight_on : Icons.flashlight_off,
              color: _torchOn ? Colors.amber : Colors.white,
            ),
          ),
        ],
      ),
      body: SafeArea(
        child: _initializing
            ? const Center(child: CircularProgressIndicator())
            : _error != null
            ? Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(
                        Icons.no_photography_outlined,
                        color: Colors.white70,
                        size: 56,
                      ),
                      const SizedBox(height: 12),
                      Text(
                        _error!,
                        style: const TextStyle(color: Colors.white),
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 16),
                      FilledButton(
                        onPressed: () => Navigator.of(context).pop(null),
                        child: const Text('Geri Dön'),
                      ),
                    ],
                  ),
                ),
              )
            : Stack(
                fit: StackFit.expand,
                children: [
                  if (ctrl != null && ctrl.value.isInitialized)
                    Center(child: CameraPreview(ctrl)),
                  // Ortalanmış ROI çerçeve rehberi
                  Center(
                    child: Container(
                      width: 260,
                      height: 260,
                      decoration: BoxDecoration(
                        border: Border.all(
                          color: Colors.greenAccent.withValues(alpha: 0.85),
                          width: 2.5,
                        ),
                        borderRadius: BorderRadius.circular(20),
                      ),
                    ),
                  ),
                  // Üst bilgilendirme şeridi
                  Positioned(
                    top: 12,
                    left: 16,
                    right: 16,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 10,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.65),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: Text(
                        _capturing && widget.frameCount > 1
                            ? '3 Kare Modu (MF3) çekiliyor: $_capturedSoFar/${widget.frameCount}'
                            : widget.frameCount > 1
                            ? '$_framingHint\n(3 Kare MF3 Modu Aktif)'
                            : _framingHint,
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 13,
                        ),
                        textAlign: TextAlign.center,
                      ),
                    ),
                  ),
                  // Alt eldiven dostu büyük deklanşör ve el feneri butonu
                  Positioned(
                    bottom: 24,
                    left: 24,
                    right: 24,
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                      children: [
                        IconButton.filledTonal(
                          onPressed: _toggleTorch,
                          iconSize: 28,
                          style: IconButton.styleFrom(
                            backgroundColor: _torchOn
                                ? Colors.amber
                                : Colors.white24,
                            foregroundColor: _torchOn
                                ? Colors.black
                                : Colors.white,
                            minimumSize: const Size(56, 56),
                          ),
                          icon: Icon(
                            _torchOn
                                ? Icons.flashlight_on
                                : Icons.flashlight_off,
                          ),
                        ),
                        GestureDetector(
                          onTap: _capturing ? null : _capture,
                          child: Container(
                            width: 78,
                            height: 78,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              color: _capturing ? Colors.grey : Colors.white,
                              border: Border.all(
                                color: Colors.greenAccent,
                                width: 4,
                              ),
                            ),
                            child: _capturing
                                ? const Padding(
                                    padding: EdgeInsets.all(22),
                                    child: CircularProgressIndicator(),
                                  )
                                : const Icon(
                                    Icons.camera_alt,
                                    size: 34,
                                    color: Colors.black87,
                                  ),
                          ),
                        ),
                        const SizedBox(width: 56),
                      ],
                    ),
                  ),
                ],
              ),
      ),
    );
  }
}
