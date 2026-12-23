import 'package:flutter_local_notifications/flutter_local_notifications.dart';
import 'package:timezone/data/latest_all.dart' as tz_data;
import 'package:timezone/timezone.dart' as tz;

/// İnternet bağlantısı olmadan yerel aşı/ilaç/tohumlama hatırlatmaları planlar.
class NotificationService {
  NotificationService._();
  static final NotificationService instance = NotificationService._();

  final FlutterLocalNotificationsPlugin _plugin =
      FlutterLocalNotificationsPlugin();
  bool _initialized = false;

  Future<void> init() async {
    if (_initialized) return;
    tz_data.initializeTimeZones();
    try {
      tz.setLocalLocation(tz.getLocation('Europe/Istanbul'));
    } catch (_) {
      tz.setLocalLocation(tz.UTC);
    }

    const androidSettings = AndroidInitializationSettings('@mipmap/ic_launcher');
    const settings = InitializationSettings(android: androidSettings);
    await _plugin.initialize(settings);
    _initialized = true;
  }

  Future<void> requestAndroidPermissionIfNeeded() async {
    await init();
    final androidImpl = _plugin
        .resolvePlatformSpecificImplementation<
          AndroidFlutterLocalNotificationsPlugin
        >();
    await androidImpl?.requestNotificationsPermission();
  }

  /// `useExactDateTime == false` iken seçilen günün 09:00'ına kurar;
  /// `true` iken (ör. 1 dakikalık test hatırlatması) doğrudan verilen saat/dakikaya kurar.
  Future<void> scheduleReminder({
    required int id,
    required String title,
    required String body,
    required DateTime dueDate,
    bool useExactDateTime = false,
  }) async {
    await init();
    final scheduled = useExactDateTime
        ? tz.TZDateTime.from(dueDate, tz.local)
        : tz.TZDateTime(
            tz.local,
            dueDate.year,
            dueDate.month,
            dueDate.day,
            9,
            0,
          );
    if (scheduled.isBefore(tz.TZDateTime.now(tz.local))) return;

    const details = NotificationDetails(
      android: AndroidNotificationDetails(
        'suru_saglik_hatirlatici',
        'Sürü Sağlık Hatırlatıcıları',
        channelDescription:
            'Yaklaşan aşı, tedavi ve tohumlama tarihleri için çevrimdışı bildirimler',
        importance: Importance.high,
        priority: Priority.high,
      ),
    );

    await _plugin.zonedSchedule(
      id,
      title,
      body,
      scheduled,
      details,
      androidScheduleMode: AndroidScheduleMode.inexactAllowWhileIdle,
    );
  }

  Future<List<PendingNotificationRequest>> getPendingNotifications() async {
    await init();
    return _plugin.pendingNotificationRequests();
  }

  Future<void> cancelReminder(int id) async {
    await init();
    await _plugin.cancel(id);
  }
}
