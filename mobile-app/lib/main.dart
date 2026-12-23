import 'package:flutter/material.dart';

import 'screens/backup_dialog.dart';
import 'screens/herd_list_screen.dart';
import 'screens/identify_screen.dart';
import 'screens/kvkk_consent_screen.dart';
import 'screens/register_animal_screen.dart';
import 'services/database_service.dart';
import 'services/inference_service.dart';
import 'services/notification_service.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await NotificationService.instance.init();
  final tflite = await TfliteInferenceEngine.tryLoadFromAssets();
  final BiometricInferenceEngine engine = tflite ?? MockInferenceEngine();

  final consent = await DatabaseService.instance.getLatestKvkkConsent();
  final hasConsent = consent != null && consent.accepted;

  runApp(
    AkilliSuruApp(
      engine: engine,
      initialConsentGranted: hasConsent,
    ),
  );
}

class AkilliSuruApp extends StatefulWidget {
  const AkilliSuruApp({
    super.key,
    required this.engine,
    required this.initialConsentGranted,
  });

  final BiometricInferenceEngine engine;
  final bool initialConsentGranted;

  @override
  State<AkilliSuruApp> createState() => _AkilliSuruAppState();
}

class _AkilliSuruAppState extends State<AkilliSuruApp> {
  late bool _consentGranted = widget.initialConsentGranted;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Akıllı Sürü Yönetimi',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF1B5E20)),
        useMaterial3: true,
      ),
      home: _consentGranted
          ? MainShell(engine: widget.engine)
          : KvkkConsentScreen(
              onAccepted: () => setState(() => _consentGranted = true),
            ),
    );
  }
}

/// 3 ana modülü (Tanıma, Sürü & Sağlık, Hayvan Kayıt) barındıran çevrimdışı ana kabuk.
class MainShell extends StatefulWidget {
  const MainShell({super.key, required this.engine});

  final BiometricInferenceEngine engine;

  @override
  State<MainShell> createState() => _MainShellState();
}

class _MainShellState extends State<MainShell> {
  int _index = 0;
  int _herdVersion = 0;

  @override
  Widget build(BuildContext context) {
    final titles = ['Biyometrik Tanıma', 'Sürü & Sağlık', 'Yeni Hayvan Kayıt'];
    final pages = [
      IdentifyScreen(engine: widget.engine),
      HerdListScreen(key: ValueKey(_herdVersion)),
      RegisterAnimalScreen(
        engine: widget.engine,
        onRegistered: () => setState(() {
          _herdVersion++;
          _index = 1;
        }),
      ),
    ];

    return Scaffold(
      appBar: AppBar(
        leading: Padding(
          padding: const EdgeInsets.all(8),
          child: ClipRRect(
            borderRadius: BorderRadius.circular(10),
            child: Image.asset(
              'assets/images/app_logo.png',
              fit: BoxFit.cover,
            ),
          ),
        ),
        title: Text(titles[_index]),
        actions: [
          IconButton(
            tooltip: 'Şifreli Yedekle / Geri Yükle',
            onPressed: () async {
              final changed = await showBackupRestoreDialog(context);
              if (changed && mounted) {
                setState(() => _herdVersion++);
              }
            },
            icon: const Icon(Icons.backup_outlined),
          ),
          const Padding(
            padding: EdgeInsets.only(right: 12),
            child: Chip(
              avatar: Icon(Icons.offline_bolt, size: 16),
              label: Text('Çevrimdışı', style: TextStyle(fontSize: 12)),
            ),
          ),
        ],
      ),
      body: pages[_index],
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (i) => setState(() => _index = i),
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.qr_code_scanner),
            label: 'Tanıma',
          ),
          NavigationDestination(
            icon: Icon(Icons.pets),
            label: 'Sürü & Sağlık',
          ),
          NavigationDestination(
            icon: Icon(Icons.add_a_photo_outlined),
            label: 'Kayıt',
          ),
        ],
      ),
    );
  }
}
