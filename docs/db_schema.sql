-- Akıllı Sürü Yönetim Sistemi — Şifreli Yerel SQLite (SQLCipher) Şeması (v1.0)

PRAGMA foreign_keys = ON;

-- 1. KVKK (6698 Sayılı Kanun) Aydınlatma ve Açık Rıza Kaydı
CREATE TABLE IF NOT EXISTS kvkk_consent (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    consent_version TEXT NOT NULL,
    accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
    farmer_name TEXT,
    farm_name TEXT,
    accepted_at TEXT NOT NULL
);

-- 2. Hayvan Kimlik Profilleri (TÜRKVET küpe numarası opsiyonel/manuel tamamlayıcı alan)
CREATE TABLE IF NOT EXISTS animals (
    id TEXT PRIMARY KEY, -- UUID
    species TEXT NOT NULL CHECK (species IN ('cattle', 'sheep', 'goat')),
    ear_tag_no TEXT,     -- Resmi TÜRKVET küpe no (elle veya offline OCR ile)
    name_or_code TEXT,
    breed TEXT,
    gender TEXT CHECK (gender IN ('female', 'male', 'unknown')),
    birth_date TEXT,     -- ISO-8601 (YYYY-MM-DD)
    notes TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_animals_species ON animals(species);
CREATE INDEX IF NOT EXISTS idx_animals_ear_tag ON animals(ear_tag_no);

-- 3. Biyometrik Öznitelik Şablonları (512-d L2-normalize float32 -> 2048 byte BLOB)
CREATE TABLE IF NOT EXISTS biometric_templates (
    id TEXT PRIMARY KEY, -- UUID
    animal_id TEXT NOT NULL,
    modality TEXT NOT NULL CHECK (modality IN ('cattle_muzzle', 'cattle_face', 'sheep_face', 'goat_face')),
    angle_label TEXT NOT NULL CHECK (angle_label IN ('front', 'left', 'right', 'other')),
    embedding BLOB NOT NULL, -- 512 x float32 (2048 bytes)
    model_version TEXT NOT NULL,
    quality_score REAL,
    captured_at TEXT NOT NULL,
    FOREIGN KEY (animal_id) REFERENCES animals(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_templates_animal ON biometric_templates(animal_id);
CREATE INDEX IF NOT EXISTS idx_templates_modality ON biometric_templates(modality);

-- 4. Sağlık, Aşı, Tohumlama ve Tedavi Kayıtları (Yerel Bildirim Destekli)
CREATE TABLE IF NOT EXISTS health_logs (
    id TEXT PRIMARY KEY, -- UUID
    animal_id TEXT NOT NULL,
    record_type TEXT NOT NULL CHECK (record_type IN ('vaccination', 'treatment', 'insemination', 'checkup')),
    title TEXT NOT NULL,
    medicine_or_vaccine TEXT,
    dose TEXT,
    withdrawal_days INTEGER DEFAULT 0, -- İlaç/antibiyotik arınma süresi (gün)
    event_date TEXT NOT NULL,          -- ISO-8601
    next_due_date TEXT,                -- Yaklaşan hatırlatma / yerel bildirim tarihi
    notification_id INTEGER,
    notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (animal_id) REFERENCES animals(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_health_animal ON health_logs(animal_id);
CREATE INDEX IF NOT EXISTS idx_health_next_due ON health_logs(next_due_date);
