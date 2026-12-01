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
