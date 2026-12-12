import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';

import '../services/backup_service.dart';
import '../services/database_service.dart';

/// Şifreli `.enc` yedek dışa aktarma ve geri yükleme penceresi.
Future<bool> showBackupRestoreDialog(BuildContext context) async {
  final changed = await showDialog<bool>(
    context: context,
    builder: (_) => const _BackupRestoreDialog(),
  );
  return changed ?? false;
}

class _BackupRestoreDialog extends StatefulWidget {
  const _BackupRestoreDialog();

  @override
  State<_BackupRestoreDialog> createState() => _BackupRestoreDialogState();
}

class _BackupRestoreDialogState extends State<_BackupRestoreDialog> {
  final _passCtrl = TextEditingController();
  bool _replaceExisting = false;
  bool _busy = false;
  String? _status;
  bool _isError = false;

  @override
  void dispose() {
    _passCtrl.dispose();
    super.dispose();
  }

  Future<void> _exportBackup() async {
    final pass = _passCtrl.text.trim();
    if (pass.length < 4) {
      setState(() {
        _isError = true;
        _status = 'Parola en az 4 karakter olmalıdır.';
      });
      return;
    }

    setState(() {
      _busy = true;
      _status = null;
      _isError = false;
    });

    try {
      final payload = await DatabaseService.instance.exportAllDataAsJson();
      final encBytes = await EncryptedBackupService.encryptJsonBackup(
        payload: payload,
        passphrase: pass,
      );

      final now = DateTime.now();
      final stamp =
          '${now.year}${now.month.toString().padLeft(2, '0')}${now.day.toString().padLeft(2, '0')}';
      final savedUri = await FilePicker.saveFile(
        dialogTitle: 'Şifreli Yedek Dosyasını Kaydet',
        fileName: 'akilli_suru_yedek_$stamp.enc',
        bytes: encBytes,
      );

      if (!mounted) return;
      if (savedUri == null) {
        setState(() => _status = 'Yedekleme iptal edildi.');
        return;
      }

      final animalCount = (payload['animals'] as List).length;
      setState(() {
        _isError = false;
        _status = 'Şifreli yedek kaydedildi ($animalCount hayvan).';
      });
    } catch (e) {
      if (mounted) {
        setState(() {
          _isError = true;
          _status = 'Yedekleme hatası: $e';
        });
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _importBackup() async {
    final pass = _passCtrl.text.trim();
    if (pass.length < 4) {
      setState(() {
        _isError = true;
        _status = 'Yedeği açmak için parolayı girin (en az 4 karakter).';
      });
      return;
    }

    setState(() {
      _busy = true;
      _status = null;
      _isError = false;
    });

    try {
      final picked = await FilePicker.pickFile(
        dialogTitle: 'Şifreli (.enc) Yedek Seçin',
      );
      if (picked == null) {
        if (mounted) setState(() => _status = 'Dosya seçimi iptal edildi.');
        return;
      }

      final bytes = await picked.readAsBytes();

      final payload = await EncryptedBackupService.decryptJsonBackup(
        encryptedBytes: bytes,
        passphrase: pass,
      );

      final counts = await DatabaseService.instance.importAllDataFromJson(
        payload,
        replaceExisting: _replaceExisting,
      );

      if (!mounted) return;
      Navigator.of(context).pop(true);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Yedek geri yüklendi: ${counts.animals} hayvan, '
            '${counts.templates} şablon, ${counts.healthLogs} sağlık kaydı.',
          ),
        ),
      );
    } catch (e) {
      if (mounted) {
        setState(() {
          _isError = true;
          _status = 'Geri yükleme başarısız (parola yanlış veya dosya bozuk): $e';
        });
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Şifreli Yerel Yedekleme (.enc)'),
      content: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            const Text(
              'Veriler AES-256-GCM ile şifrelenir. Telefon değişikliğinde '
              'yedek dosyasını geri yüklemek için aynı parolayı kullanın.',
              style: TextStyle(fontSize: 13),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: _passCtrl,
              obscureText: true,
              decoration: const InputDecoration(
                labelText: 'Yedek Parolası',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 8),
            CheckboxListTile(
              contentPadding: EdgeInsets.zero,
              value: _replaceExisting,
              onChanged: (v) => setState(() => _replaceExisting = v ?? false),
              title: const Text(
                'Geri yüklerken mevcut kayıtların üzerine yaz',
                style: TextStyle(fontSize: 13),
              ),
            ),
            if (_status != null) ...[
              const SizedBox(height: 8),
              Text(
                _status!,
                style: TextStyle(
                  fontSize: 12.5,
                  color: _isError ? Colors.red.shade700 : Colors.green.shade700,
                ),
              ),
            ],
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: _busy ? null : () => Navigator.of(context).pop(false),
          child: const Text('Kapat'),
        ),
        OutlinedButton.icon(
          onPressed: _busy ? null : _importBackup,
          icon: const Icon(Icons.restore),
          label: const Text('Geri Yükle'),
        ),
        FilledButton.icon(
          onPressed: _busy ? null : _exportBackup,
          icon: const Icon(Icons.save_alt),
          label: const Text('Dışa Aktar'),
        ),
      ],
    );
  }
}
