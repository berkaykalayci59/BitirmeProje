import 'package:flutter/material.dart';
import 'package:uuid/uuid.dart';

import '../models/domain_models.dart';
import '../services/database_service.dart';
import '../services/notification_service.dart';

/// Hayvan dijital sağlık kartı, arınma süresi ve yerel aşı/tohumlama hatırlatmaları.
class AnimalDetailScreen extends StatefulWidget {
  const AnimalDetailScreen({super.key, required this.animal});

  final Animal animal;

  @override
  State<AnimalDetailScreen> createState() => _AnimalDetailScreenState();
}

class _AnimalDetailScreenState extends State<AnimalDetailScreen> {
  final _uuid = const Uuid();
  List<HealthLog> _logs = [];
  int _templateCount = 0;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    final db = DatabaseService.instance;
    final logs = await db.getHealthLogsForAnimal(widget.animal.id);
    final templates = await db.getTemplatesForAnimal(widget.animal.id);
    if (!mounted) return;
    setState(() {
      _logs = logs;
      _templateCount = templates.length;
      _loading = false;
    });
  }

  Future<void> _addHealthDialog() async {
    var type = HealthRecordType.vaccination;
    final titleCtrl = TextEditingController();
    final medCtrl = TextEditingController();
    final withdrawalCtrl = TextEditingController(text: '0');
    DateTime? nextDue;

    final saved = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Yeni Sağlık / Aşı Kaydı'),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                DropdownButtonFormField<HealthRecordType>(
                  initialValue: type,
                  decoration: const InputDecoration(labelText: 'Kayıt Türü'),
                  items: HealthRecordType.values
                      .map(
                        (t) => DropdownMenuItem(value: t, child: Text(t.labelTr)),
                      )
                      .toList(),
                  onChanged: (v) => setLocal(() => type = v ?? type),
                ),
                const SizedBox(height: 8),
                TextField(
                  controller: titleCtrl,
                  decoration: const InputDecoration(
                    labelText: 'İşlem Başlığı (Örn: Şap Aşısı)',
                  ),
                ),
                const SizedBox(height: 8),
                TextField(
                  controller: medCtrl,
                  decoration: const InputDecoration(
                    labelText: 'İlaç / Aşı Adı (Opsiyonel)',
                  ),
                ),
                const SizedBox(height: 8),
                TextField(
                  controller: withdrawalCtrl,
                  keyboardType: TextInputType.number,
                  decoration: const InputDecoration(
                    labelText: 'Arınma Süresi (Gün)',
                  ),
                ),
                const SizedBox(height: 8),
                ListTile(
                  contentPadding: EdgeInsets.zero,
                  title: Text(
                    nextDue == null
                        ? 'Hatırlatma Tarihi Seç (Opsiyonel)'
                        : 'Hatırlatma: ${nextDue!.toIso8601String().substring(0, 10)}',
                  ),
                  trailing: const Icon(Icons.calendar_today_outlined),
                  onTap: () async {
                    final picked = await showDatePicker(
                      context: ctx,
                      initialDate: DateTime.now().add(const Duration(days: 7)),
                      firstDate: DateTime.now(),
                      lastDate: DateTime.now().add(const Duration(days: 730)),
                    );
                    if (picked != null) setLocal(() => nextDue = picked);
                  },
                ),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx, false),
              child: const Text('İptal'),
            ),
            FilledButton(
              onPressed: () {
                if (titleCtrl.text.trim().isEmpty) return;
                Navigator.pop(ctx, true);
              },
              child: const Text('Kaydet'),
            ),
          ],
        ),
      ),
    );

    if (saved == true) {
      final now = DateTime.now();
      final notifId = nextDue != null ? now.millisecondsSinceEpoch % 100000 : null;
      final log = HealthLog(
        id: _uuid.v4(),
        animalId: widget.animal.id,
        recordType: type,
        title: titleCtrl.text.trim(),
        medicineOrVaccine:
            medCtrl.text.trim().isEmpty ? null : medCtrl.text.trim(),
        withdrawalDays: int.tryParse(withdrawalCtrl.text.trim()) ?? 0,
        eventDate: now,
        nextDueDate: nextDue,
        notificationId: notifId,
        createdAt: now,
      );
      await DatabaseService.instance.insertHealthLog(log);

      if (nextDue != null && notifId != null) {
        await NotificationService.instance.requestAndroidPermissionIfNeeded();
        await NotificationService.instance.scheduleReminder(
          id: notifId,
          title: '${widget.animal.displayName}: ${log.title}',
          body: 'Planlanan ${type.labelTr.toLowerCase()} kontrol zamanı geldi.',
          dueDate: nextDue!,
        );
      }
      _load();
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text(widget.animal.displayName)),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _addHealthDialog,
        icon: const Icon(Icons.add),
        label: const Text('Sağlık Kaydı'),
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Tür: ${widget.animal.species.labelTr}'),
                        Text(
                          'TÜRKVET Küpe No: ${widget.animal.earTagNo ?? "Belirtilmedi"}',
                        ),
                        Text('Irk: ${widget.animal.breed ?? "Belirtilmedi"}'),
                        Text('Kayıtlı Biyometrik Şablon: $_templateCount adet'),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                const Text(
                  'Aşı, Tedavi ve Tohumlama Geçmişi',
                  style: TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
                ),
                const SizedBox(height: 8),
                if (_logs.isEmpty)
                  const Card(
                    child: Padding(
                      padding: EdgeInsets.all(16),
                      child: Text('Henüz sağlık kaydı eklenmemiş.'),
                    ),
                  )
                else
                  for (final log in _logs)
                    Card(
                      child: ListTile(
                        leading: const Icon(Icons.medical_services_outlined),
                        title: Text('${log.recordType.labelTr}: ${log.title}'),
                        subtitle: Text(
                          'Tarih: ${log.eventDate.toIso8601String().substring(0, 10)}'
                          '${log.withdrawalDays > 0 ? " • Arınma: ${log.withdrawalDays} gün" : ""}'
                          '${log.nextDueDate != null ? "\nHatırlatma: ${log.nextDueDate!.toIso8601String().substring(0, 10)}" : ""}',
                        ),
                      ),
                    ),
              ],
            ),
    );
  }
}
