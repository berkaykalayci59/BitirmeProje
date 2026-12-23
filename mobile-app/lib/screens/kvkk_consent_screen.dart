import 'package:flutter/material.dart';

import '../models/domain_models.dart';
import '../services/database_service.dart';

/// İlk açılışta 6698 sayılı KVKK kapsamında aydınlatma ve açık rıza ekranı.
class KvkkConsentScreen extends StatefulWidget {
  const KvkkConsentScreen({super.key, required this.onAccepted});

  final VoidCallback onAccepted;

  @override
  State<KvkkConsentScreen> createState() => _KvkkConsentScreenState();
}

class _KvkkConsentScreenState extends State<KvkkConsentScreen> {
  final _farmerController = TextEditingController();
  final _farmController = TextEditingController();
  bool _checked = false;
  bool _saving = false;

  @override
  void dispose() {
    _farmerController.dispose();
    _farmController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_checked || _saving) return;
    setState(() => _saving = true);
    try {
      await DatabaseService.instance.saveKvkkConsent(
        KvkkConsent(
          consentVersion: '1.0',
          accepted: true,
          farmerName: _farmerController.text.trim().isEmpty
              ? null
              : _farmerController.text.trim(),
          farmName: _farmController.text.trim().isEmpty
              ? null
              : _farmController.text.trim(),
          acceptedAt: DateTime.now(),
        ),
      );
      widget.onAccepted();
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('KVKK Aydınlatma ve Onay')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
            Center(
              child: ClipRRect(
                borderRadius: BorderRadius.circular(20),
                child: Image.asset(
                  'assets/images/app_logo.png',
                  width: 88,
                  height: 88,
                  fit: BoxFit.cover,
                ),
              ),
            ),
            const SizedBox(height: 12),
            Text(
              'Kişisel Verilerin Korunması (6698 Sayılı Kanun)',
              style: theme.textTheme.titleLarge?.copyWith(
                fontWeight: FontWeight.bold,
              ),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 16),
            const Card(
              child: Padding(
                padding: EdgeInsets.all(16),
                child: Text(
                  'Bu uygulama tamamen çevrimdışı çalışır. Hayvan biyometrik profilleri, '
                  'TÜRKVET küpe numaraları, sağlık kayıtları ve isteğe bağlı işletme/yetiştirici '
                  'bilgileri yalnızca bu cihaz üzerindeki AES-256 (SQLCipher) şifreli yerel '
                  'veri tabanında saklanır; hiçbir uzak sunucuya veya üçüncü tarafa aktarılmaz.\n\n'
                  'Uygulama resmî TÜRKVET/HBS kaydının yerini almaz; günlük sürü takibinde '
                  'tamamlayıcı araç olarak kullanılır.',
                ),
              ),
            ),
            const SizedBox(height: 16),
            TextField(
              controller: _farmerController,
              decoration: const InputDecoration(
                labelText: 'Yetiştirici Adı Soyadı (Opsiyonel)',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _farmController,
              decoration: const InputDecoration(
                labelText: 'İşletme Adı (Opsiyonel)',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 12),
            CheckboxListTile(
              value: _checked,
              onChanged: (v) => setState(() => _checked = v ?? false),
              controlAffinity: ListTileControlAffinity.leading,
              title: const Text(
                'Aydınlatma metnini okudum; verilerin cihazda şifreli olarak '
                'işlenmesine açık rıza veriyorum.',
              ),
            ),
            const SizedBox(height: 16),
            SizedBox(
              height: 54,
              child: FilledButton.icon(
                onPressed: _checked && !_saving ? _submit : null,
                icon: const Icon(Icons.check_circle_outline),
                label: Text(_saving ? 'Kaydediliyor...' : 'Onayla ve Başla'),
              ),
            ),
          ],
          ),
        ),
      ),
    );
  }
}
