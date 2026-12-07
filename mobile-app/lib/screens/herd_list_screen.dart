import 'package:flutter/material.dart';

import '../models/domain_models.dart';
import '../services/database_service.dart';
import 'animal_detail_screen.dart';

/// Kayıtlı sürü listesi ve yaklaşan yerel bildirim özeti.
class HerdListScreen extends StatefulWidget {
  const HerdListScreen({super.key});

  @override
  State<HerdListScreen> createState() => _HerdListScreenState();
}

class _HerdListScreenState extends State<HerdListScreen> {
  AnimalSpecies? _filter;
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
    final animals = await DatabaseService.instance.getAnimals(species: _filter);
    final upcoming = await DatabaseService.instance.getUpcomingReminders();
    if (!mounted) return;
    setState(() {
      _animals = animals;
      _upcoming = upcoming;
      _loading = false;
    });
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
