import 'dart:math' as math;
import 'dart:typed_data';

import 'package:uuid/uuid.dart';

import '../models/domain_models.dart';
import '../screens/animal_detail_screen.dart';
import 'database_service.dart';
import 'notification_service.dart';

/// 4. Madde doğrulama raporu:
/// - `next_due_date` boşken bildirim kurulmadığını
/// - 1 dakika sonrasına tarih verildiğinde bekleyen bildirimlere eklendiğini doğrular.
class NotificationTestReport {
  const NotificationTestReport({
    required this.animal,
    required this.pendingBefore,
    required this.pendingAfterNullDate,
    required this.pendingAfterOneMinuteDate,
    required this.nullDateLogNotificationId,
    required this.oneMinuteLogNotificationId,
    required this.oneMinuteNotificationPresent,
    required this.scheduledAt,
  });

  final Animal animal;
  final int pendingBefore;
  final int pendingAfterNullDate;
  final int pendingAfterOneMinuteDate;
  final int? nullDateLogNotificationId;
  final int? oneMinuteLogNotificationId;
  final bool oneMinuteNotificationPresent;
  final DateTime scheduledAt;

  bool get nullRulePassed =>
      nullDateLogNotificationId == null &&
      pendingAfterNullDate == pendingBefore;

  bool get oneMinuteRulePassed =>
      oneMinuteLogNotificationId != null && oneMinuteNotificationPresent;
}

/// Tek tıkla örnek test hayvanı (`TR5900000001`, Sığır) ekler ve
/// uçak modunda bildirim kurallarını doğrulayan test yardımcısıdır.
class HealthNotificationTestHelper {
  static const String demoEarTagNo = 'TR5900000001';

  static Float32List _deterministicDemoVector(int seed) {
    final rng = math.Random(seed);
    final raw = Float32List(512);
    for (var i = 0; i < 512; i++) {
      raw[i] = rng.nextDouble() * 2.0 - 1.0;
    }
    return l2Normalize(raw);
  }

  /// Tek tıkla `TR5900000001` (Sığır / Simental) test hayvanını ekler;
  /// zaten varsa mevcut kaydı döner.
  static Future<({Animal animal, bool created})> seedDemoCattle({
    DatabaseService? dbService,
  }) async {
    final db = dbService ?? DatabaseService.instance;
    final existing = await db.getAnimals(species: AnimalSpecies.cattle);
    for (final a in existing) {
      if (a.earTagNo == demoEarTagNo) {
        return (animal: a, created: false);
      }
    }

    const uuid = Uuid();
    final now = DateTime.now();
    final animalId = uuid.v4();
    final animal = Animal(
      id: animalId,
      species: AnimalSpecies.cattle,
      earTagNo: demoEarTagNo,
      nameOrCode: 'Test Sığır 01',
      breed: 'Simental',
      gender: 'female',
      birthDate: '2024-03-14',
      notes: 'Otomatik test hayvanı (Sağlık & Bildirim doğrulaması)',
      createdAt: now,
      updatedAt: now,
    );

    final angles = [AngleLabel.front, AngleLabel.left, AngleLabel.right];
    final templates = <BiometricTemplate>[
      for (var i = 0; i < angles.length; i++)
        BiometricTemplate(
          id: uuid.v4(),
          animalId: animalId,
          modality: BiometricModality.cattleMuzzle,
          angleLabel: angles[i],
          embedding: _deterministicDemoVector(5900 + i),
          modelVersion: 'demo-seed-v1',
          qualityScore: 85.0,
          capturedAt: now,
        ),
    ];

    await db.insertAnimalWithTemplates(animal: animal, templates: templates);
    return (animal: animal, created: true);
  }

  /// Örnek hayvan üzerinde iki durumu sırayla doğrular:
  /// 1) `next_due_date == null` -> bildirim planlanmaz
  /// 2) `next_due_date = now + 1 dk` -> uçak modunda yerel bildirim planlanır
  static Future<NotificationTestReport> verifyHealthAndNotifications({
    DatabaseService? dbService,
  }) async {
    final db = dbService ?? DatabaseService.instance;
    final seeded = await seedDemoCattle(dbService: db);
    final animal = seeded.animal;

    await NotificationService.instance.requestAndroidPermissionIfNeeded();
    final beforeList = await NotificationService.instance
        .getPendingNotifications();
    final pendingBefore = beforeList.length;

    // 1. Test: next_due_date boş -> bildirim kurulmamalı
    final nullLog = await createHealthLogWithOptionalReminder(
      animalId: animal.id,
      animalDisplayName: animal.displayName,
      recordType: HealthRecordType.vaccination,
      title: 'Şap Aşısı (Bildirimsiz Test)',
      withdrawalDays: 7,
      eventDate: DateTime.now(),
      nextDueDate: null,
      persistLog: db.insertHealthLog,
    );
    final afterNullList = await NotificationService.instance
        .getPendingNotifications();

    // 2. Test: 1 dakika sonrasına bildirim -> uçak modunda bekleyen listeye eklenmeli
    final oneMinuteLater = DateTime.now().add(const Duration(minutes: 1));
    final oneMinLog = await createHealthLogWithOptionalReminder(
      animalId: animal.id,
      animalDisplayName: animal.displayName,
      recordType: HealthRecordType.insemination,
      title: 'Suni Tohumlama (1 Dk Bildirim Testi)',
      withdrawalDays: 0,
      eventDate: DateTime.now(),
      nextDueDate: oneMinuteLater,
      persistLog: db.insertHealthLog,
      scheduleReminder: ({
        required id,
        required title,
        required body,
        required dueDate,
      }) => NotificationService.instance.scheduleReminder(
        id: id,
        title: title,
        body: body,
        dueDate: dueDate,
        useExactDateTime: true,
      ),
    );
    final afterOneMinList = await NotificationService.instance
        .getPendingNotifications();

    final present = oneMinLog.notificationId != null &&
        afterOneMinList.any((n) => n.id == oneMinLog.notificationId);

    return NotificationTestReport(
      animal: animal,
      pendingBefore: pendingBefore,
      pendingAfterNullDate: afterNullList.length,
      pendingAfterOneMinuteDate: afterOneMinList.length,
      nullDateLogNotificationId: nullLog.notificationId,
      oneMinuteLogNotificationId: oneMinLog.notificationId,
      oneMinuteNotificationPresent: present,
      scheduledAt: oneMinuteLater,
    );
  }
}
