import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:cryptography/cryptography.dart';

/// Telefon değişimi veya veri kaybına karşı sürü + sağlık kayıtlarını
/// AES-256-GCM + PBKDF2-HMAC-SHA256 ile şifreli `.enc` yedek dosyasına dönüştürür.
class EncryptedBackupService {
  static const String magicHeader = 'ASYSENC1'; // 8 byte
  static const int saltLength = 16;
  static const int nonceLength = 12;
  static const int macLength = 16;
  static const int pbkdf2Iterations = 50000;

  static final AesGcm _aesGcm = AesGcm.with256bits();
  static final Pbkdf2 _pbkdf2 = Pbkdf2(
    macAlgorithm: Hmac.sha256(),
    iterations: pbkdf2Iterations,
    bits: 256,
  );

  static Uint8List _randomBytes(int length) {
    final rng = Random.secure();
    return Uint8List.fromList(
      List<int>.generate(length, (_) => rng.nextInt(256)),
    );
  }

  /// JSON haritasını parolayla türetilen AES-256-GCM anahtarıyla şifreler.
  /// Çıktı düzeni: `[ASYSENC1 (8B)] [salt (16B)] [nonce (12B)] [ciphertext] [mac (16B)]`.
  static Future<Uint8List> encryptJsonBackup({
    required Map<String, dynamic> payload,
    required String passphrase,
  }) async {
    if (passphrase.trim().length < 4) {
      throw ArgumentError('Yedekleme parolası en az 4 karakter olmalıdır.');
    }

    final plainBytes = utf8.encode(jsonEncode(payload));
    final salt = _randomBytes(saltLength);
    final nonce = _randomBytes(nonceLength);

    final secretKey = await _pbkdf2.deriveKeyFromPassword(
      password: passphrase,
      nonce: salt,
    );

    final secretBox = await _aesGcm.encrypt(
      plainBytes,
      secretKey: secretKey,
      nonce: nonce,
    );

    final headerBytes = utf8.encode(magicHeader);
    final builder = BytesBuilder(copy: false)
      ..add(headerBytes)
      ..add(salt)
      ..add(nonce)
      ..add(secretBox.cipherText)
      ..add(secretBox.mac.bytes);
    return builder.toBytes();
  }

  /// `.enc` yedek baytlarını parolayla çözer; parola yanlış veya dosya bozuksa hata fırlatır.
  static Future<Map<String, dynamic>> decryptJsonBackup({
    required Uint8List encryptedBytes,
    required String passphrase,
  }) async {
    const minLen = 8 + saltLength + nonceLength + macLength;
    if (encryptedBytes.length <= minLen) {
      throw const FormatException('Geçersiz veya eksik yedek dosyası.');
    }

    final header = utf8.decode(
      encryptedBytes.sublist(0, 8),
      allowMalformed: true,
    );
    if (header != magicHeader) {
      throw const FormatException('Bu dosya Akıllı Sürü (.enc) yedeği değil.');
    }

    var offset = 8;
    final salt = encryptedBytes.sublist(offset, offset + saltLength);
    offset += saltLength;
    final nonce = encryptedBytes.sublist(offset, offset + nonceLength);
    offset += nonceLength;

    final macStart = encryptedBytes.length - macLength;
    final cipherText = encryptedBytes.sublist(offset, macStart);
    final macBytes = encryptedBytes.sublist(macStart);

    final secretKey = await _pbkdf2.deriveKeyFromPassword(
      password: passphrase,
      nonce: salt,
    );

    final secretBox = SecretBox(
      cipherText,
      nonce: nonce,
      mac: Mac(macBytes),
    );

    final clearBytes = await _aesGcm.decrypt(secretBox, secretKey: secretKey);
    final decoded = jsonDecode(utf8.decode(clearBytes));
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('Yedek içeriği geçersiz.');
    }
    return decoded;
  }
}
