import 'package:flutter/material.dart';

import '../models/domain_models.dart';
import '../services/database_service.dart';
import '../services/health_notification_test_helper.dart';
import 'animal_detail_screen.dart';

/// Kayıtlı sürü listesi ve yaklaşan yerel bildirim özeti.
class HerdListScreen extends StatefulWidget {
  const HerdListScreen({super.key});

  @override
  State<HerdListScreen> createState() => _HerdListScreenState();
}

class _HerdListScreenState extends State<HerdListScreen> {
  AnimalSpecies? _filter;
  bool _showInactive = false;
  String _query = '';
  List<Animal> _animals = [];
  List<HealthLog> _upcoming = [];
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _reload();
  }

  Future<void> _reload() async {
    setState(() => _loading = true);
    final animals = await DatabaseService.instance.getAnimals(
      species: _filter,
      isActive: !_showInactive,
    );
    final upcoming = await DatabaseService.instance.getUpcomingReminders();
    if (!mounted) return;
    setState(() {
      _animals = animals;
      _upcoming = upcoming;
      _loading = false;
    });
  }

  Future<void> _seedDemoCattle() async {
    final res = await HealthNotificationTestHelper.seedDemoCattle();
    await _reload();
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          res.created
              ? 'Test hayvanı eklendi: ${res.animal.earTagNo} (Sığır)'
              : 'Test hayvanı zaten mevcut: ${res.animal.earTagNo}',
        ),
      ),
    );
  }

  Future<void> _runNotificationSelfTest() async {
    final report =
        await HealthNotificationTestHelper.verifyHealthAndNotifications();
    await _reload();
    if (!mounted) return;

    final hh = report.scheduledAt.hour.toString().padLeft(2, '0');
    final mm = report.scheduledAt.minute.toString().padLeft(2, '0');
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Sağlık & Bildirim Doğrulama'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Hayvan: ${report.animal.earTagNo} (${report.animal.species.labelTr})'),
            const SizedBox(height: 10),
            Text(
              '${report.nullRulePassed ? "✅" : "❌"} next_due_date = boş:\n'
              '   Bildirim ID: ${report.nullDateLogNotificationId ?? "null"} • '
              'Bekleyen: ${report.pendingBefore} → ${report.pendingAfterNullDate}',
            ),
            const SizedBox(height: 8),
            Text(
              '${report.oneMinuteRulePassed ? "✅" : "❌"} next_due_date = +1 dk ($hh:$mm):\n'
              '   Bildirim ID: ${report.oneMinuteLogNotificationId} • '
              'Bekleyen: ${report.pendingAfterOneMinuteDate}\n'
              '   (Uçak modunda ~1 dk içinde yerel bildirim düşer)',
            ),
          ],
        ),
        actions: [
          FilledButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Tamam'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final filtered = _animals.where((a) {
      if (_query.isEmpty) return true;
      final q = _query.toLowerCase();
      return a.displayName.toLowerCase().contains(q) ||
          (a.earTagNo?.toLowerCase().contains(q) ?? false) ||
          (a.breed?.toLowerCase().contains(q) ?? false);
    }).toList();

    return RefreshIndicator(
      onRefresh: _reload,
      child: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          if (_upcoming.isNotEmpty)
            Card(
              color: Colors.blue.shade50,
              child: ListTile(
                leading: const Icon(Icons.notifications_active_outlined),
                title: Text('Yaklaşan Sağlık Takibi (${_upcoming.length})'),
                subtitle: Text(
                  '${_upcoming.first.title} • '
                  '${_upcoming.first.nextDueDate!.toIso8601String().substring(0, 10)}',
                ),
              ),
            ),
          const SizedBox(height: 8),
          Card(
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Wrap(
                spacing: 8,
                runSpacing: 6,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  const Icon(Icons.science_outlined, size: 18),
                  const Text(
                    'Test Yardımcısı:',
                    style: TextStyle(fontWeight: FontWeight.w600, fontSize: 13),
                  ),
                  ActionChip(
                    avatar: const Icon(Icons.add, size: 16),
                    label: const Text(
                      'Örnek Ekle (TR5900000001)',
                      style: TextStyle(fontSize: 12),
                    ),
                    onPressed: _seedDemoCattle,
                  ),
                  ActionChip(
                    avatar: const Icon(Icons.notifications_active_outlined, size: 16),
                    label: const Text(
                      'Bildirim Testi (Boş + 1 Dk)',
                      style: TextStyle(fontSize: 12),
                    ),
                    onPressed: _runNotificationSelfTest,
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 8),
          TextField(
            decoration: const InputDecoration(
              prefixIcon: Icon(Icons.search),
              hintText: 'Küpe no, ad veya ırk ara...',
              border: OutlineInputBorder(),
            ),
            onChanged: (v) => setState(() => _query = v.trim()),
          ),
          const SizedBox(height: 10),
          Wrap(
            spacing: 8,
            children: [
              ChoiceChip(
                label: const Text('Tümü'),
                selected: _filter == null,
                onSelected: (_) {
                  setState(() => _filter = null);
                  _reload();
                },
              ),
              for (final s in AnimalSpecies.values)
                ChoiceChip(
                  label: Text(s.labelTr),
                  selected: _filter == s,
                  onSelected: (_) {
                    setState(() => _filter = s);
                    _reload();
                  },
                ),
              FilterChip(
                label: const Text('Kayıttan Düşülenler'),
                selected: _showInactive,
                onSelected: (v) {
                  setState(() => _showInactive = v);
                  _reload();
                },
              ),
            ],
          ),
          const SizedBox(height: 12),
          if (_loading)
            const Center(child: CircularProgressIndicator())
          else if (filtered.isEmpty)
            const Padding(
              padding: EdgeInsets.symmetric(vertical: 32),
              child: Center(
                child: Text(
                  'Kayıtlı hayvan bulunamadı. "Kayıt" sekmesinden yeni hayvan ekleyin.',
                  textAlign: TextAlign.center,
                ),
              ),
            )
          else
            for (final animal in filtered)
              Card(
                child: ListTile(
                  leading: CircleAvatar(
                    child: Text(animal.species.labelTr.substring(0, 1)),
                  ),
                  title: Text(animal.displayName),
                  subtitle: Text(
                    '${animal.species.labelTr} • '
                    'Küpe: ${animal.earTagNo ?? "Yok"} • '
                    '${animal.breed ?? "Irk belirtilmedi"}',
                  ),
                  trailing: const Icon(Icons.chevron_right),
                  onTap: () async {
                    await Navigator.of(context).push(
                      MaterialPageRoute(
                        builder: (_) => AnimalDetailScreen(animal: animal),
                      ),
                    );
                    _reload();
                  },
                ),
              ),
        ],
      ),
    );
  }
}
