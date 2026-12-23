import 'package:flutter/material.dart';
import 'package:uuid/uuid.dart';

import '../models/domain_models.dart';
import '../services/database_service.dart';
import '../services/notification_service.dart';

typedef ReminderScheduler =
    Future<void> Function({
      required int id,
      required String title,
      required String body,
      required DateTime dueDate,
    });

/// Sağlık/tohumlama kaydı oluşturur ve yalnızca `nextDueDate != null` ise
/// yerel hatırlatma bildirimini tetikler.
Future<HealthLog> createHealthLogWithOptionalReminder({
  required String animalId,
  required String animalDisplayName,
  required HealthRecordType recordType,
  required String title,
  required int withdrawalDays,
  required DateTime eventDate,
  DateTime? nextDueDate,
  Future<void> Function(HealthLog log)? persistLog,
  ReminderScheduler? scheduleReminder,
}) async {
  final now = DateTime.now();
  final notifId = nextDueDate != null
      ? (now.millisecondsSinceEpoch % 100000)
      : null;

  final log = HealthLog(
    id: const Uuid().v4(),
    animalId: animalId,
    recordType: recordType,
    title: title.trim(),
    withdrawalDays: withdrawalDays,
    eventDate: eventDate,
    nextDueDate: nextDueDate,
    notificationId: notifId,
    createdAt: now,
  );

  final saveFn = persistLog ?? DatabaseService.instance.insertHealthLog;
  await saveFn(log);

  // Önemli kural: next_due_date boşsa bildirim servisi kesinlikle tetiklenmez.
  if (nextDueDate != null && notifId != null) {
    if (scheduleReminder != null) {
      await scheduleReminder(
        id: notifId,
        title: '$animalDisplayName: ${log.title}',
        body: 'Planlanan ${recordType.labelTr.toLowerCase()} kontrol zamanı geldi.',
        dueDate: nextDueDate,
      );
    } else {
      await NotificationService.instance.requestAndroidPermissionIfNeeded();
      await NotificationService.instance.scheduleReminder(
        id: notifId,
        title: '$animalDisplayName: ${log.title}',
        body: 'Planlanan ${recordType.labelTr.toLowerCase()} kontrol zamanı geldi.',
        dueDate: nextDueDate,
      );
    }
  }

  return log;
}

/// Hayvan dijital sağlık kartı, arınma süresi ve isteğe bağlı yerel hatırlatmalar.
class AnimalDetailScreen extends StatefulWidget {
  const AnimalDetailScreen({super.key, required this.animal});

  final Animal animal;

  @override
  State<AnimalDetailScreen> createState() => _AnimalDetailScreenState();
}

class _AnimalDetailScreenState extends State<AnimalDetailScreen> {
  late Animal _animal = widget.animal;
  List<HealthLog> _logs = [];
  int _templateCount = 0;
  bool _loading = true;

  static const _exitReasons = <String>[
    'Ölüm',
    'Satış',
    'Kesim',
    'Kayıp',
    'Diğer',
  ];

  static const _quickPresets = <(String, HealthRecordType)>[
    ('Şap Aşısı', HealthRecordType.vaccination),
    ('Brusella', HealthRecordType.vaccination),
    ('LSD / Çiçek', HealthRecordType.vaccination),
    ('Suni Tohumlama', HealthRecordType.insemination),
    ('Antibiyotik Tedavisi', HealthRecordType.treatment),
  ];

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    final db = DatabaseService.instance;
    final all = await db.getAnimals(isActive: null);
    final refreshed = all.where((a) => a.id == _animal.id).firstOrNull;
    final logs = await db.getHealthLogsForAnimal(_animal.id);
    final templates = await db.getTemplatesForAnimal(_animal.id);
    if (!mounted) return;
    setState(() {
      if (refreshed != null) _animal = refreshed;
      _logs = logs;
      _templateCount = templates.length;
      _loading = false;
    });
  }

  String _genderLabel(String gender) => switch (gender) {
        'female' => 'Dişi',
        'male' => 'Erkek',
        _ => 'Belirtilmedi',
      };

  Future<void> _deactivateAnimalDialog() async {
    var reason = _exitReasons.first;
    final noteCtrl = TextEditingController();
    var exitDate = DateTime.now();

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Hayvanı Kayıttan Düş'),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const Text(
                  'Hayvan aktif sürüden ve biyometrik tanıma galerisinden '
                  'çıkarılır; geçmiş sağlık kayıtları saklanır ve bekleyen '
                  'hatırlatmalar iptal edilir.',
                  style: TextStyle(fontSize: 13),
                ),
                const SizedBox(height: 12),
                DropdownButtonFormField<String>(
                  initialValue: reason,
                  decoration: const InputDecoration(
                    labelText: 'Düşüm Nedeni',
                    border: OutlineInputBorder(),
                  ),
                  items: _exitReasons
                      .map((r) => DropdownMenuItem(value: r, child: Text(r)))
                      .toList(),
                  onChanged: (v) => setLocal(() => reason = v ?? reason),
                ),
                const SizedBox(height: 10),
                ListTile(
                  contentPadding: EdgeInsets.zero,
                  title: Text(
                    'Tarih: ${exitDate.toIso8601String().substring(0, 10)}',
                  ),
                  trailing: const Icon(Icons.event),
                  onTap: () async {
                    final picked = await showDatePicker(
                      context: ctx,
                      initialDate: exitDate,
                      firstDate: DateTime(2020),
                      lastDate: DateTime.now(),
                    );
                    if (picked != null) setLocal(() => exitDate = picked);
                  },
                ),
                TextField(
                  controller: noteCtrl,
                  decoration: const InputDecoration(
                    labelText: 'Açıklama (Opsiyonel)',
                    border: OutlineInputBorder(),
                  ),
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
              style: FilledButton.styleFrom(backgroundColor: Colors.red.shade700),
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('Kayıttan Düş'),
            ),
          ],
        ),
      ),
    );

    if (confirmed == true) {
      final notifIds = await DatabaseService.instance.deactivateAnimal(
        animalId: _animal.id,
        reason: reason,
        note: noteCtrl.text,
        exitDate: exitDate,
      );
      for (final id in notifIds) {
        await NotificationService.instance.cancelReminder(id);
      }
      if (!mounted) return;
      await _load();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('${_animal.displayName} kayıttan düşüldü ($reason).')),
      );
    }
  }

  Future<void> _reactivateAnimal() async {
    await DatabaseService.instance.reactivateAnimal(_animal.id);
    if (!mounted) return;
    await _load();
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text('${_animal.displayName} tekrar aktif sürüye alındı.')),
    );
  }

  Future<void> _addHealthDialog() async {
    var type = HealthRecordType.vaccination;
    final titleCtrl = TextEditingController();
    final withdrawalCtrl = TextEditingController(text: '0');
    var eventDate = DateTime.now();
    DateTime? nextDue;

    final saved = await showDialog<bool>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setLocal) => AlertDialog(
          title: const Text('Hızlı Aşı / İşlem Kaydı'),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                // 1. Zorunlu Alan: Hayvan (otomatik seçili)
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 8,
                  ),
                  decoration: BoxDecoration(
                    color: Theme.of(ctx).colorScheme.surfaceContainerHighest,
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: Row(
                    children: [
                      Text(
                        widget.animal.species.speciesEmoji,
                        style: const TextStyle(fontSize: 18),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          'Hayvan: ${widget.animal.displayName}',
                          style: const TextStyle(fontWeight: FontWeight.w600),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 12),
                // 2. Zorunlu Alan: Aşı / İşlem Adı + Hızlı Seçim
                Wrap(
                  spacing: 6,
                  runSpacing: 4,
                  children: [
                    for (final preset in _quickPresets)
                      ActionChip(
                        label: Text(
                          preset.$1,
                          style: const TextStyle(fontSize: 12),
                        ),
                        visualDensity: VisualDensity.compact,
                        onPressed: () => setLocal(() {
                          titleCtrl.text = preset.$1;
                          type = preset.$2;
                        }),
                      ),
                  ],
                ),
                const SizedBox(height: 8),
                TextField(
                  controller: titleCtrl,
                  decoration: const InputDecoration(
                    labelText: 'Aşı / İşlem Adı *',
                    hintText: 'Örn: Şap Aşısı, Brusella, Suni Tohumlama',
                    border: OutlineInputBorder(),
                  ),
                ),
                const SizedBox(height: 10),
                // 3. Zorunlu Alan: Etki / Arındırma Süresi (gün)
                TextField(
                  controller: withdrawalCtrl,
                  keyboardType: TextInputType.number,
                  decoration: const InputDecoration(
                    labelText: 'Etki / Arındırma Süresi (gün) *',
                    border: OutlineInputBorder(),
                  ),
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  children: [
                    for (final days in const [0, 7, 14, 21])
                      ActionChip(
                        label: Text('$days gün', style: const TextStyle(fontSize: 12)),
                        visualDensity: VisualDensity.compact,
                        onPressed: () => setLocal(
                          () => withdrawalCtrl.text = '$days',
                        ),
                      ),
                  ],
                ),
                const SizedBox(height: 8),
                // Yapılış Tarihi (varsayılan: Bugün)
                ListTile(
                  contentPadding: EdgeInsets.zero,
                  title: Text(
                    'Yapılış Tarihi: ${eventDate.toIso8601String().substring(0, 10)} (Bugün)',
                  ),
                  trailing: const Icon(Icons.event),
                  onTap: () async {
                    final picked = await showDatePicker(
                      context: ctx,
                      initialDate: eventDate,
                      firstDate: DateTime(2020),
                      lastDate: DateTime.now().add(const Duration(days: 30)),
                    );
                    if (picked != null) setLocal(() => eventDate = picked);
                  },
                ),
                // Sonraki Tekrar Tarihi (tamamen opsiyonel)
                ListTile(
                  contentPadding: EdgeInsets.zero,
                  title: Text(
                    nextDue == null
                        ? 'Sonraki Tekrar / Hatırlatma (Opsiyonel)'
                        : 'Hatırlatma: ${nextDue!.toIso8601String().substring(0, 10)}',
                  ),
                  subtitle: Text(
                    nextDue == null
                        ? 'Boş bırakılırsa bildirim kurulmaz'
                        : 'Seçilen tarihte yerel bildirim gönderilir',
                    style: const TextStyle(fontSize: 12),
                  ),
                  trailing: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (nextDue != null)
                        IconButton(
                          tooltip: 'Tarihi Temizle',
                          onPressed: () => setLocal(() => nextDue = null),
                          icon: const Icon(Icons.clear),
                        ),
                      const Icon(Icons.notifications_none),
                    ],
                  ),
                  onTap: () async {
                    final picked = await showDatePicker(
                      context: ctx,
                      initialDate:
                          nextDue ?? DateTime.now().add(const Duration(days: 30)),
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
      await createHealthLogWithOptionalReminder(
        animalId: _animal.id,
        animalDisplayName: _animal.displayName,
        recordType: type,
        title: titleCtrl.text.trim(),
        withdrawalDays: int.tryParse(withdrawalCtrl.text.trim()) ?? 0,
        eventDate: eventDate,
        nextDueDate: nextDue,
      );
      _load();
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text(_animal.displayName),
        actions: [
          if (_animal.isActive)
            IconButton(
              tooltip: 'Kayıttan Düş (Ölüm / Satış / Kesim)',
              onPressed: _deactivateAnimalDialog,
              icon: const Icon(Icons.person_remove_outlined),
            )
          else
            IconButton(
              tooltip: 'Tekrar Aktife Al',
              onPressed: _reactivateAnimal,
              icon: const Icon(Icons.restore_from_trash_outlined),
            ),
        ],
      ),
      floatingActionButton: _animal.isActive
          ? FloatingActionButton.extended(
              onPressed: _addHealthDialog,
              icon: const Icon(Icons.add),
              label: const Text('Aşı / İşlem Ekle'),
            )
          : null,
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : ListView(
              padding: const EdgeInsets.all(16),
              children: [
                if (!_animal.isActive)
                  Card(
                    color: Colors.red.shade50,
                    child: ListTile(
                      leading: Icon(Icons.info_outline, color: Colors.red.shade700),
                      title: const Text('Kayıttan Düşüldü (Pasif)'),
                      subtitle: const Text(
                        'Bu hayvan kamera eşleştirmesinde yer almaz; geçmişi salt okunurdur.',
                      ),
                      trailing: TextButton(
                        onPressed: _reactivateAnimal,
                        child: const Text('Aktife Al'),
                      ),
                    ),
                  ),
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Tür: ${_animal.species.labelTr}'),
                        Text(
                          'TÜRKVET Küpe No: ${_animal.earTagNo ?? "Belirtilmedi"}',
                        ),
                        Text('Irk: ${_animal.breed ?? "Belirtilmedi"}'),
                        Text('Cinsiyet: ${_genderLabel(_animal.gender)}'),
                        if (_animal.birthDate != null)
                          Text('Doğum Tarihi: ${_animal.birthDate}'),
                        if (_animal.notes != null)
                          Text('Notlar: ${_animal.notes}'),
                        Text('Kayıtlı Biyometrik Şablon: $_templateCount adet'),
                        if (_animal.isActive) ...[
                          const SizedBox(height: 10),
                          OutlinedButton.icon(
                            onPressed: _deactivateAnimalDialog,
                            icon: const Icon(Icons.remove_circle_outline),
                            label: const Text('Kayıttan Düş (Ölüm / Satış / Kesim)'),
                          ),
                        ],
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
