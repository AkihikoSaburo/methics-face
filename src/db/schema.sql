-- methics-face database schema.
-- Idempotent: dijalankan otomatis saat startup (src/db/pool.py), aman diulang.
-- Hanya NIM + embedding yang disimpan. Data mahasiswa tetap di methics utama.

CREATE EXTENSION IF NOT EXISTS vector;

-- Grup mahasiswa kembar (verifikasi sekunder dikerjakan di methics utama).
CREATE TABLE IF NOT EXISTS twin_group (
    id         BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS face_subject (
    nim           VARCHAR(20) PRIMARY KEY,
    twin_group_id BIGINT REFERENCES twin_group(id) ON DELETE SET NULL,
    enrolled_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Banyak embedding per NIM. Selalu filter dengan model_id recognizer aktif.
CREATE TABLE IF NOT EXISTS face_embedding (
    id         BIGSERIAL PRIMARY KEY,
    nim        VARCHAR(20) NOT NULL REFERENCES face_subject(nim) ON DELETE CASCADE,
    model_id   TEXT NOT NULL,
    embedding  vector(512) NOT NULL,
    pose       TEXT,
    quality    REAL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_face_embedding_model ON face_embedding (model_id);
CREATE INDEX IF NOT EXISTS idx_face_embedding_nim ON face_embedding (nim);
CREATE INDEX IF NOT EXISTS idx_face_subject_twin_group ON face_subject (twin_group_id);
-- Index vektor (HNSW) belum perlu untuk skala kampus: sequential scan sudah cukup cepat.

-- Hasil scan absensi yang menunggu dikirim ke web service (POST /scans, docs/scan-flow.md).
-- Disimpan dulu sebelum dikirim supaya tidak hilang walau web service / service ini mati.
CREATE TABLE IF NOT EXISTS scan_outbox (
    scan_id         UUID PRIMARY KEY,
    device_id       VARCHAR(40) NOT NULL,
    captured_at     TIMESTAMPTZ NOT NULL,
    payload         JSONB NOT NULL,
    state           TEXT NOT NULL DEFAULT 'pending'
                    CHECK (state IN ('pending', 'delivered', 'failed')),
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_error      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_scan_outbox_due
    ON scan_outbox (next_attempt_at) WHERE state = 'pending';

-- Last successful POST /devices/ping per device (no device registry yet:
-- a row is created on the first ping of a device allowed by DEVICE_IDS).
CREATE TABLE IF NOT EXISTS device_status (
    device_id  VARCHAR(40) PRIMARY KEY,
    last_seen  TIMESTAMPTZ NOT NULL
);
