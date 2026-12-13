import 'dart:math' as math;
import 'dart:typed_data';

/// Desteklenen çiftlik hayvanı türleri.
enum AnimalSpecies {
  cattle('cattle', 'Sığır'),
  sheep('sheep', 'Koyun'),
  goat('goat', 'Keçi');

  const AnimalSpecies(this.dbValue, this.labelTr);
  final String dbValue;
  final String labelTr;

  /// Türü temsil eden basit görsel/simge (pati ikonu yerine).
  String get speciesEmoji => switch (this) {
        AnimalSpecies.cattle => '🐄',
        AnimalSpecies.sheep => '🐑',
        AnimalSpecies.goat => '🐐',
      };

  /// Kayıt ekranında türe göre sunulan örnek ırklar.
  List<String> get exampleBreeds => switch (this) {
        AnimalSpecies.cattle => const [
            'Simental',
            'Holstein',
            'Montofon',
            'Limuzin',
            'Şarole',
            'Hereford',
            'Yerli Kara',
          ],
        AnimalSpecies.sheep => const [
            'Merinos',
            'Akkaraman',
            'Morkaraman',
            'İvesi',
            'Karayaka',
            'Kıvırcık',
            'Sakız',
          ],
        AnimalSpecies.goat => const [
            'Kıl Keçisi',
            'Saanen',
            'Ankara Keçisi',
            'Kilis',
            'Halep',
            'Boer',
            'Malta',
          ],
      };

  static AnimalSpecies fromDb(String value) {
    return AnimalSpecies.values.firstWhere(
      (s) => s.dbValue == value,
      orElse: () => AnimalSpecies.cattle,
    );
  }
}

/// Tür bazlı ayrıştırılmış biyometrik modaliteler.
enum BiometricModality {
  cattleMuzzle('cattle_muzzle', 'Sığır Burun İzi', AnimalSpecies.cattle),
  cattleFace('cattle_face', 'Sığır Yüzü', AnimalSpecies.cattle),
  sheepFace('sheep_face', 'Koyun Yüzü', AnimalSpecies.sheep),
  goatFace('goat_face', 'Keçi Yüzü', AnimalSpecies.goat);

  const BiometricModality(this.dbValue, this.labelTr, this.species);
  final String dbValue;
  final String labelTr;
  final AnimalSpecies species;

  static BiometricModality fromDb(String value) {
    return BiometricModality.values.firstWhere(
      (m) => m.dbValue == value,
      orElse: () => BiometricModality.cattleMuzzle,
    );
  }
}

/// Kayıt sırasında çekilen açı etiketleri.
enum AngleLabel {
  front('front', 'Düz'),
  left('left', 'Hafif Sol'),
  right('right', 'Hafif Sağ'),
  other('other', 'Diğer');

  const AngleLabel(this.dbValue, this.labelTr);
  final String dbValue;
  final String labelTr;

  static AngleLabel fromDb(String value) {
    return AngleLabel.values.firstWhere(
      (a) => a.dbValue == value,
      orElse: () => AngleLabel.other,
    );
  }
}

/// Sağlık ve sürü yönetim kayıt türleri.
enum HealthRecordType {
  vaccination('vaccination', 'Aşı'),
  treatment('treatment', 'Tedavi'),
  insemination('insemination', 'Tohumlama'),
  checkup('checkup', 'Kontrol');

  const HealthRecordType(this.dbValue, this.labelTr);
  final String dbValue;
  final String labelTr;

  static HealthRecordType fromDb(String value) {
    return HealthRecordType.values.firstWhere(
      (r) => r.dbValue == value,
      orElse: () => HealthRecordType.checkup,
    );
  }
}

/// 6698 sayılı KVKK aydınlatma ve açık rıza kaydı.
class KvkkConsent {
  const KvkkConsent({
    this.id,
    required this.consentVersion,
    required this.accepted,
    this.farmerName,
    this.farmName,
    required this.acceptedAt,
  });

  final int? id;
  final String consentVersion;
  final bool accepted;
  final String? farmerName;
  final String? farmName;
  final DateTime acceptedAt;

  Map<String, Object?> toMap() => {
        if (id != null) 'id': id,
        'consent_version': consentVersion,
        'accepted': accepted ? 1 : 0,
        'farmer_name': farmerName,
        'farm_name': farmName,
        'accepted_at': acceptedAt.toIso8601String(),
      };

  factory KvkkConsent.fromMap(Map<String, Object?> map) => KvkkConsent(
        id: map['id'] as int?,
        consentVersion: map['consent_version'] as String,
        accepted: (map['accepted'] as int) == 1,
        farmerName: map['farmer_name'] as String?,
        farmName: map['farm_name'] as String?,
        acceptedAt: DateTime.parse(map['accepted_at'] as String),
      );
}

/// Hayvan kimlik profili (TÜRKVET küpe numarası opsiyonel/tamamlayıcı alan).
class Animal {
  const Animal({
    required this.id,
    required this.species,
    this.earTagNo,
    this.nameOrCode,
    this.breed,
    this.gender = 'unknown',
    this.birthDate,
    this.notes,
    this.isActive = true,
    required this.createdAt,
    required this.updatedAt,
  });

  final String id;
  final AnimalSpecies species;
  final String? earTagNo;
  final String? nameOrCode;
  final String? breed;
  final String gender;
  final String? birthDate;
  final String? notes;
  final bool isActive;
  final DateTime createdAt;
  final DateTime updatedAt;

  String get displayName {
    if (nameOrCode != null && nameOrCode!.trim().isNotEmpty) {
      return nameOrCode!.trim();
    }
    if (earTagNo != null && earTagNo!.trim().isNotEmpty) {
      return earTagNo!.trim();
    }
    return '${species.labelTr} (${id.substring(0, 6)})';
  }

  Map<String, Object?> toMap() => {
        'id': id,
        'species': species.dbValue,
        'ear_tag_no': earTagNo,
        'name_or_code': nameOrCode,
        'breed': breed,
        'gender': gender,
        'birth_date': birthDate,
        'notes': notes,
        'is_active': isActive ? 1 : 0,
        'created_at': createdAt.toIso8601String(),
        'updated_at': updatedAt.toIso8601String(),
      };

  factory Animal.fromMap(Map<String, Object?> map) => Animal(
        id: map['id'] as String,
        species: AnimalSpecies.fromDb(map['species'] as String),
        earTagNo: map['ear_tag_no'] as String?,
        nameOrCode: map['name_or_code'] as String?,
        breed: map['breed'] as String?,
        gender: (map['gender'] as String?) ?? 'unknown',
        birthDate: map['birth_date'] as String?,
        notes: map['notes'] as String?,
        isActive: ((map['is_active'] as int?) ?? 1) == 1,
        createdAt: DateTime.parse(map['created_at'] as String),
        updatedAt: DateTime.parse(map['updated_at'] as String),
      );
}

/// 512-boyutlu L2-normalize edilmiş biyometrik öznitelik şablonu.
class BiometricTemplate {
  const BiometricTemplate({
    required this.id,
    required this.animalId,
    required this.modality,
    required this.angleLabel,
    required this.embedding,
    required this.modelVersion,
    this.qualityScore,
    required this.capturedAt,
  });

  final String id;
  final String animalId;
  final BiometricModality modality;
  final AngleLabel angleLabel;
  final Float32List embedding;
  final String modelVersion;
  final double? qualityScore;
  final DateTime capturedAt;

  Map<String, Object?> toMap() => {
        'id': id,
        'animal_id': animalId,
        'modality': modality.dbValue,
        'angle_label': angleLabel.dbValue,
        'embedding': float32ToBytes(embedding),
        'model_version': modelVersion,
        'quality_score': qualityScore,
        'captured_at': capturedAt.toIso8601String(),
      };

  factory BiometricTemplate.fromMap(Map<String, Object?> map) =>
      BiometricTemplate(
        id: map['id'] as String,
        animalId: map['animal_id'] as String,
        modality: BiometricModality.fromDb(map['modality'] as String),
        angleLabel: AngleLabel.fromDb(map['angle_label'] as String),
        embedding: bytesToFloat32(map['embedding'] as Uint8List),
        modelVersion: map['model_version'] as String,
        qualityScore: (map['quality_score'] as num?)?.toDouble(),
        capturedAt: DateTime.parse(map['captured_at'] as String),
      );
}

/// Hayvan sağlık, aşı, tedavi ve tohumlama kaydı.
class HealthLog {
  const HealthLog({
    required this.id,
    required this.animalId,
    required this.recordType,
    required this.title,
    this.medicineOrVaccine,
    this.dose,
    this.withdrawalDays = 0,
    required this.eventDate,
    this.nextDueDate,
    this.notificationId,
    this.notes,
    required this.createdAt,
  });

  final String id;
  final String animalId;
  final HealthRecordType recordType;
  final String title;
  final String? medicineOrVaccine;
  final String? dose;
  final int withdrawalDays;
  final DateTime eventDate;
  final DateTime? nextDueDate;
  final int? notificationId;
  final String? notes;
  final DateTime createdAt;

  Map<String, Object?> toMap() => {
        'id': id,
        'animal_id': animalId,
        'record_type': recordType.dbValue,
        'title': title,
        'medicine_or_vaccine': medicineOrVaccine,
        'dose': dose,
        'withdrawal_days': withdrawalDays,
        'event_date': eventDate.toIso8601String(),
        'next_due_date': nextDueDate?.toIso8601String(),
        'notification_id': notificationId,
        'notes': notes,
        'created_at': createdAt.toIso8601String(),
      };

  factory HealthLog.fromMap(Map<String, Object?> map) => HealthLog(
        id: map['id'] as String,
        animalId: map['animal_id'] as String,
        recordType: HealthRecordType.fromDb(map['record_type'] as String),
        title: map['title'] as String,
        medicineOrVaccine: map['medicine_or_vaccine'] as String?,
        dose: map['dose'] as String?,
        withdrawalDays: (map['withdrawal_days'] as int?) ?? 0,
        eventDate: DateTime.parse(map['event_date'] as String),
        nextDueDate: map['next_due_date'] != null
            ? DateTime.parse(map['next_due_date'] as String)
            : null,
        notificationId: map['notification_id'] as int?,
        notes: map['notes'] as String?,
        createdAt: DateTime.parse(map['created_at'] as String),
      );
}

Uint8List float32ToBytes(Float32List vec) {
  return vec.buffer.asUint8List(vec.offsetInBytes, vec.lengthInBytes);
}

Float32List bytesToFloat32(Uint8List bytes) {
  final copy = Uint8List.fromList(bytes);
  return copy.buffer.asFloat32List();
}

Float32List l2Normalize(Float32List vec) {
  var sumSq = 0.0;
  for (var i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  if (sumSq <= 1e-12) {
    return Float32List.fromList(vec);
  }
  final norm = math.sqrt(sumSq);
  final out = Float32List(vec.length);
  for (var i = 0; i < vec.length; i++) {
    out[i] = vec[i] / norm;
  }
  return out;
}
