import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:path/path.dart' as p;
import 'package:sqflite_sqlcipher/sqflite.dart';

import '../models/domain_models.dart';

/// Şifreli yerel SQLite (SQLCipher) ve RAM önbellek yöneticisi.
class DatabaseService {
  DatabaseService._();
  static final DatabaseService instance = DatabaseService._();

  static const _dbName = 'akilli_suru_encrypted.db';
  static const _keyStorageKey = 'sqlcipher_master_key_v1';
  static const _storage = FlutterSecureStorage();

  Database? _db;

  // Açılışta ve eklemelerde RAM'e yüklenen hafif önbellek
  List<Animal> _cachedAnimals = [];
  List<BiometricTemplate> _cachedTemplates = [];

  List<Animal> get cachedAnimals => List.unmodifiable(_cachedAnimals);
  List<BiometricTemplate> get cachedTemplates =>
      List.unmodifiable(_cachedTemplates);

  Future<Database> get database async {
    if (_db != null && _db!.isOpen) return _db!;
    _db = await _openEncryptedDb();
    await refreshBiometricCache();
    return _db!;
  }

  Future<String> _getOrCreatePassphrase() async {
    var existing = await _storage.read(key: _keyStorageKey);
    if (existing != null && existing.isNotEmpty) return existing;

    final rng = Random.secure();
    final bytes = List<int>.generate(32, (_) => rng.nextInt(256));
    final generated = bytes
        .map((b) => b.toRadixString(16).padLeft(2, '0'))
        .join();
    await _storage.write(key: _keyStorageKey, value: generated);
    return generated;
  }

  Future<Database> _openEncryptedDb() async {
    final dbDir = await getDatabasesPath();
    final path = p.join(dbDir, _dbName);
    final password = await _getOrCreatePassphrase();

    return openDatabase(
      path,
      version: 1,
      password: password,
      onConfigure: (db) async {
        await db.execute('PRAGMA foreign_keys = ON;');
      },
      onCreate: (db, version) async {
        await db.execute('''
          CREATE TABLE IF NOT EXISTS kvkk_consent (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            consent_version TEXT NOT NULL,
            accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
            farmer_name TEXT,
            farm_name TEXT,
            accepted_at TEXT NOT NULL
          );
        ''');

        await db.execute('''
          CREATE TABLE IF NOT EXISTS animals (
            id TEXT PRIMARY KEY,
            species TEXT NOT NULL CHECK (species IN ('cattle', 'sheep', 'goat')),
            ear_tag_no TEXT,
            name_or_code TEXT,
            breed TEXT,
            gender TEXT CHECK (gender IN ('female', 'male', 'unknown')),
            birth_date TEXT,
            notes TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
          );
        ''');
        await db.execute(
          'CREATE INDEX IF NOT EXISTS idx_animals_species ON animals(species);',
        );
        await db.execute(
          'CREATE INDEX IF NOT EXISTS idx_animals_ear_tag ON animals(ear_tag_no);',
        );

        await db.execute('''
          CREATE TABLE IF NOT EXISTS biometric_templates (
            id TEXT PRIMARY KEY,
            animal_id TEXT NOT NULL,
            modality TEXT NOT NULL CHECK (modality IN ('cattle_muzzle', 'cattle_face', 'sheep_face', 'goat_face')),
            angle_label TEXT NOT NULL CHECK (angle_label IN ('front', 'left', 'right', 'other')),
            embedding BLOB NOT NULL,
            model_version TEXT NOT NULL,
            quality_score REAL,
            captured_at TEXT NOT NULL,
            FOREIGN KEY (animal_id) REFERENCES animals(id) ON DELETE CASCADE
          );
        ''');
        await db.execute(
          'CREATE INDEX IF NOT EXISTS idx_templates_animal ON biometric_templates(animal_id);',
        );
        await db.execute(
          'CREATE INDEX IF NOT EXISTS idx_templates_modality ON biometric_templates(modality);',
        );

        await db.execute('''
          CREATE TABLE IF NOT EXISTS health_logs (
            id TEXT PRIMARY KEY,
            animal_id TEXT NOT NULL,
            record_type TEXT NOT NULL CHECK (record_type IN ('vaccination', 'treatment', 'insemination', 'checkup')),
            title TEXT NOT NULL,
            medicine_or_vaccine TEXT,
            dose TEXT,
            withdrawal_days INTEGER DEFAULT 0,
            event_date TEXT NOT NULL,
            next_due_date TEXT,
            notification_id INTEGER,
            notes TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (animal_id) REFERENCES animals(id) ON DELETE CASCADE
          );
        ''');
        await db.execute(
          'CREATE INDEX IF NOT EXISTS idx_health_animal ON health_logs(animal_id);',
        );
        await db.execute(
          'CREATE INDEX IF NOT EXISTS idx_health_next_due ON health_logs(next_due_date);',
        );
      },
    );
  }

  Future<void> refreshBiometricCache() async {
    final db = _db;
    if (db == null || !db.isOpen) return;

    final animalRows = await db.query(
      'animals',
      where: 'is_active = 1',
      orderBy: 'created_at DESC',
    );
    final templateRows = await db.rawQuery('''
      SELECT bt.*
      FROM biometric_templates bt
      INNER JOIN animals a ON a.id = bt.animal_id
      WHERE a.is_active = 1
    ''');

    _cachedAnimals = animalRows.map(Animal.fromMap).toList();
    _cachedTemplates = templateRows.map(BiometricTemplate.fromMap).toList();
  }

  // --- KVKK Onayı ---
  Future<KvkkConsent?> getLatestKvkkConsent() async {
    final db = await database;
    final rows = await db.query(
      'kvkk_consent',
      orderBy: 'id DESC',
      limit: 1,
    );
    if (rows.isEmpty) return null;
    return KvkkConsent.fromMap(rows.first);
  }

  Future<void> saveKvkkConsent(KvkkConsent consent) async {
    final db = await database;
    await db.insert('kvkk_consent', consent.toMap());
  }

  // --- Hayvanlar & Biyometrik Şablonlar ---
  Future<void> insertAnimalWithTemplates({
    required Animal animal,
    required List<BiometricTemplate> templates,
  }) async {
    final db = await database;
    await db.transaction((txn) async {
      await txn.insert(
        'animals',
        animal.toMap(),
        conflictAlgorithm: ConflictAlgorithm.replace,
      );
      for (final tpl in templates) {
        await txn.insert(
          'biometric_templates',
          tpl.toMap(),
          conflictAlgorithm: ConflictAlgorithm.replace,
        );
      }
    });
    await refreshBiometricCache();
  }

  Future<List<Animal>> getAnimals({
    AnimalSpecies? species,
    bool? isActive = true,
  }) async {
    final db = await database;
    final whereClauses = <String>[];
    final whereArgs = <Object?>[];

    if (isActive != null) {
      whereClauses.add('is_active = ?');
      whereArgs.add(isActive ? 1 : 0);
    }
    if (species != null) {
      whereClauses.add('species = ?');
      whereArgs.add(species.dbValue);
    }

    final rows = await db.query(
      'animals',
      where: whereClauses.isEmpty ? null : whereClauses.join(' AND '),
      whereArgs: whereArgs.isEmpty ? null : whereArgs,
      orderBy: 'created_at DESC',
    );
    return rows.map(Animal.fromMap).toList();
  }

  /// Hayvanı ölüm, satış, kesim gibi bir nedenle aktif sürüden düşer (`is_active = 0`).
  /// Geçmiş sağlık kayıtları korunur; RAM önbelleğinden otomatik çıkarılır ve
  /// iptal edilmesi gereken bildirim kimlikleri döndürülür.
  Future<List<int>> deactivateAnimal({
    required String animalId,
    required String reason,
    String? note,
    DateTime? exitDate,
  }) async {
    final db = await database;
    final now = DateTime.now();
    final dateStr = (exitDate ?? now).toIso8601String().substring(0, 10);

    final notifIds = <int>[];
    await db.transaction((txn) async {
      final animalRows = await txn.query(
        'animals',
        where: 'id = ?',
        whereArgs: [animalId],
        limit: 1,
      );
      if (animalRows.isEmpty) return;

      final existingNotes = (animalRows.first['notes'] as String?)?.trim();
      final detail = note?.trim();
      final exitEntry = detail == null || detail.isEmpty
          ? 'Kayıttan Düşüm ($reason • $dateStr)'
          : 'Kayıttan Düşüm ($reason • $dateStr): $detail';
      final updatedNotes = (existingNotes == null || existingNotes.isEmpty)
          ? exitEntry
          : '$existingNotes\n$exitEntry';

      await txn.update(
        'animals',
        {
          'is_active': 0,
          'notes': updatedNotes,
          'updated_at': now.toIso8601String(),
        },
        where: 'id = ?',
        whereArgs: [animalId],
      );

      final logRows = await txn.query(
        'health_logs',
        columns: ['notification_id'],
        where: 'animal_id = ? AND notification_id IS NOT NULL',
        whereArgs: [animalId],
      );
      for (final row in logRows) {
        final nid = row['notification_id'] as int?;
        if (nid != null) notifIds.add(nid);
      }
    });

    await refreshBiometricCache();
    return notifIds;
  }

  /// Yanlışlıkla kayıttan düşülen bir hayvanı tekrar aktif sürüye alır.
  Future<void> reactivateAnimal(String animalId) async {
    final db = await database;
    await db.update(
      'animals',
      {
        'is_active': 1,
        'updated_at': DateTime.now().toIso8601String(),
      },
      where: 'id = ?',
      whereArgs: [animalId],
    );
    await refreshBiometricCache();
  }

  Future<List<BiometricTemplate>> getTemplatesForAnimal(String animalId) async {
    final db = await database;
    final rows = await db.query(
      'biometric_templates',
      where: 'animal_id = ?',
      whereArgs: [animalId],
      orderBy: 'captured_at DESC',
    );
    return rows.map(BiometricTemplate.fromMap).toList();
  }

  Future<void> deleteAnimal(String animalId) async {
    final db = await database;
    await db.delete('animals', where: 'id = ?', whereArgs: [animalId]);
    await refreshBiometricCache();
  }

  // --- Sağlık Kayıtları ---
  Future<void> insertHealthLog(HealthLog log) async {
    final db = await database;
    await db.insert(
      'health_logs',
      log.toMap(),
      conflictAlgorithm: ConflictAlgorithm.replace,
    );
  }

  Future<List<HealthLog>> getHealthLogsForAnimal(String animalId) async {
    final db = await database;
    final rows = await db.query(
      'health_logs',
      where: 'animal_id = ?',
      whereArgs: [animalId],
      orderBy: 'event_date DESC',
    );
    return rows.map(HealthLog.fromMap).toList();
  }

  Future<List<HealthLog>> getUpcomingReminders() async {
    final db = await database;
    final todayIso = DateTime.now().toIso8601String().substring(0, 10);
    final rows = await db.rawQuery(
      '''
      SELECT hl.*
      FROM health_logs hl
      INNER JOIN animals a ON a.id = hl.animal_id
      WHERE a.is_active = 1
        AND hl.next_due_date IS NOT NULL
        AND hl.next_due_date >= ?
      ORDER BY hl.next_due_date ASC
      LIMIT 50
      ''',
      [todayIso],
    );
    return rows.map(HealthLog.fromMap).toList();
  }

  // --- Şifreli Yedekleme İçin Dışa / İçe Aktarım ---
  Future<Map<String, dynamic>> exportAllDataAsJson() async {
    final db = await database;
    final animals = await db.query('animals');
    final templates = await db.query('biometric_templates');
    final healthLogs = await db.query('health_logs');
    final consents = await db.query('kvkk_consent');

    final serializedTemplates = templates.map((row) {
      final copy = Map<String, Object?>.from(row);
      final blob = row['embedding'] as Uint8List;
      copy['embedding'] = base64Encode(blob);
      return copy;
    }).toList();

    return {
      'schema_version': 1,
      'exported_at': DateTime.now().toIso8601String(),
      'animals': animals,
      'biometric_templates': serializedTemplates,
      'health_logs': healthLogs,
      'kvkk_consent': consents,
    };
  }

  Future<({int animals, int templates, int healthLogs, int consents})>
  importAllDataFromJson(
    Map<String, dynamic> data, {
    bool replaceExisting = false,
  }) async {
    final db = await database;
    final animals = ((data['animals'] as List?) ?? const [])
        .cast<Map<String, dynamic>>();
    final templates = ((data['biometric_templates'] as List?) ?? const [])
        .cast<Map<String, dynamic>>();
    final healthLogs = ((data['health_logs'] as List?) ?? const [])
        .cast<Map<String, dynamic>>();
    final consents = ((data['kvkk_consent'] as List?) ?? const [])
        .cast<Map<String, dynamic>>();

    await db.transaction((txn) async {
      if (replaceExisting) {
        await txn.delete('health_logs');
        await txn.delete('biometric_templates');
        await txn.delete('animals');
        if (consents.isNotEmpty) {
          await txn.delete('kvkk_consent');
        }
      }

      for (final row in animals) {
        await txn.insert(
          'animals',
          Map<String, Object?>.from(row),
          conflictAlgorithm: ConflictAlgorithm.replace,
        );
      }

      for (final row in templates) {
        final copy = Map<String, Object?>.from(row);
        copy['embedding'] = base64Decode(row['embedding'] as String);
        await txn.insert(
          'biometric_templates',
          copy,
          conflictAlgorithm: ConflictAlgorithm.replace,
        );
      }

      for (final row in healthLogs) {
        await txn.insert(
          'health_logs',
          Map<String, Object?>.from(row),
          conflictAlgorithm: ConflictAlgorithm.replace,
        );
      }

      for (final row in consents) {
        await txn.insert(
          'kvkk_consent',
          Map<String, Object?>.from(row),
          conflictAlgorithm: ConflictAlgorithm.replace,
        );
      }
    });

    await refreshBiometricCache();
    return (
      animals: animals.length,
      templates: templates.length,
      healthLogs: healthLogs.length,
      consents: consents.length,
    );
  }
}
