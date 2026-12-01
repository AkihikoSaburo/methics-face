# HANDOFF — methics-face

Catatan serah-terima untuk sesi berikutnya. Baca ini + `.agents/rules/project.md` sebelum mulai.

> Terakhir diperbarui: 30 November 2026 (akhir sesi). Langkah 1–4 selesai; berikutnya **langkah 5** (Bagian 4).

## 0. Mulai dari sini (sesi berikutnya)

1. **Cek commit:** langkah 4 (`/identify`) + dokumen (`docs/web-service.md`, `docs/konfirmasi.md`, `docs/penjelasan.md`, HANDOFF) **belum di-commit** saat sesi ditutup; user yang commit sendiri. Jalankan `git status` dulu.
2. **⚠️ Produksi membalas 502** (`https://api.algorithmics.web.id/health` dan `/docs`, dicek 30 Nov 2026 di akhir sesi). Penyebab belum diketahui; asisten tidak diizinkan SSH ke VPS pada sesi itu. Minta user cek `systemctl status methics-face` / `journalctl -u methics-face`. Kemungkinan: service mati/crash setelah deploy, atau DB tidak terjangkau (startup fail-fast).
3. **Sebelum deploy langkah 3–4 ke VPS:** nginx `client_max_body_size` masih 10M → naikkan ≥ `VIDEO_MAX_MB` (mis. `60M`). `.env` VPS boleh tidak ditambah variabel baru (semua punya default).
4. Lanjut **langkah 5** (Bagian 4), lalu **langkah 6** (README, `.agents/rules/project.md`).

## 1. Konteks singkat

`methics-face` adalah microservice face recognition (FastAPI) untuk project utama **methics** (<https://github.com/cujud/methics>), tugas mata kuliah PTC semester 5, **prototype untuk expo**. Pipeline: detect (SCRFD) → pilih wajah utama → align (5-pt, 112×112) → embed (ArcFace 512-d, L2-normalized) → PostgreSQL + pgvector.

- Divisi: **IoT** (ESP32-CAM + layar), **Software Engineering** (web service + mobile), dan divisi user (**Sistem Cerdas**, usulan nama: "Computer Vision") yang memegang repo ini.
- **Kamera absensi = ESP32-CAM** (resolusi kecil). Kamera register belum diputuskan divisi SE; user ingin ESP32-CAM juga. Threshold kualitas harus dikalibrasi dengan foto ESP32 asli.
- Production di **VPS tanpa Docker** (systemd), lihat Bagian 3a. `docker-compose.yml` hanya untuk tes lokal.

## 2. Status kode saat ini

**Endpoint:**

| Endpoint | Status | Keterangan |
|---|---|---|
| `GET /health` | ada | publik; belum ada field `database` (langkah 5) |
| `GET /models`, `POST /models/download`, `POST /models/switch` | ada | tidak berubah |
| `POST /identify` | **baru (langkah 4)** | menggantikan `/embed` (sudah dihapus) |
| `POST /register` | **baru (langkah 3b)** | video; menggantikan `/register` lama (`student_id`, 1–6 foto, stateless) |
| `POST /register-image` | **baru (langkah 3a)** | 1–6 foto, fail-fast |
| `GET/DELETE /subjects/{nim}` | belum | langkah 5 |

**Struktur:**
```
app/            main.py, deps.py, schemas.py, routers/{system,models,identify,register}.py
src/
  config.py
  inference/    backend.py, model_manager.py, detectors/{base,scrfd}.py, recognizers/{base,arcface}.py
  face/         geometry.py, aligner.py, selector.py, quality.py, pipeline.py
  enrollment/   service.py (enroll_images, enroll_video), video_reader.py
  identification/ service.py (identify, decide)
  db/           schema.sql, pool.py, repository.py
tests/          test_selector, test_quality, test_enrollment, test_enrollment_video,
                test_identify, test_model_manager (59 tes, fake pipeline + fake repo, tanpa model/DB)
docs/           penjelasan.md (pendamping SRS), web-service.md (panduan tim web service),
                konfirmasi.md (keputusan & usulan QR), benchmark-model.md
```

**Catatan teknis penting:**
- `FacePipeline`: `detect()` (SCRFD saja), `select_primary()`, `align_face()`, `embed_aligned()`, `embed_face()`, `process_primary_face()` → `PrimaryFaceResult(status="ok"|"no_face"|"ambiguous")`, `process_image()` (lama, embed semua wajah, sudah tidak dipakai router). Atribut: `det_model_id`, `rec_model_id` (id relatif, dipakai sebagai `model_id` di DB), `sim_threshold` (dari `models_config.json`, fallback `SIM_THRESHOLD`).
- **Invarian:** gambar/frame tanpa wajah, wajah ambigu, atau kualitas buruk **tidak boleh masuk ArcFace**. Semua service memisahkan tahap detect dari tahap embed.
- Detector/recognizer dipilih lewat registry berdasarkan `architecture` di `models_config.json`.
- `src/face/__init__.py` **sengaja tidak** me-re-export pipeline (circular import). Import dari `src` atau `src.face.pipeline`.
- Tidak ada global `pipeline` di app. Pakai `get_loaded_pipeline()` / `get_active_pipeline()`.
- Endpoint berat (`/identify`, `/register`, `/register-image`) sudah `def` (threadpool).
- Status HTTP 413/422 ditulis sebagai **angka**, karena nama konstanta Starlette berbeda antar versi (`HTTP_422_UNPROCESSABLE_ENTITY` deprecated di versi baru).
- **Bug lama sudah diperbaiki:** `models_config.json` dulu tidak pernah terbaca (lookup pakai path absolut). Sekarang `ModelManager.resolve_model_id()` memetakan path di dalam `models_dir` ke id repo; model tanpa entri config mencetak warning.
- **Menjalankan tes di Linux:** `.venv` di repo adalah venv **Windows**. Buat venv sendiri (mis. di scratchpad): `python3 -m venv <dir> && <dir>/bin/pip install -r requirements.txt pytest httpx`, lalu `<dir>/bin/python -m pytest tests -q`. `tests/testing.py` bukan tes pytest (butuh file model).

## 3. Keputusan yang sudah disepakati

**Database:** PostgreSQL + pgvector, psycopg v3 + SQL langsung (tanpa ORM). Hanya NIM + embedding yang disimpan; data mahasiswa, jadwal, absensi, dan logika QR tetap di methics utama. Skema: `src/db/schema.sql` (`twin_group`, `face_subject`, `face_embedding` dengan `model_id`, `vector(512)`, `pose`, `quality`). Selalu filter `model_id = rec_model_id`. Ganti recognizer = semua mahasiswa enroll ulang (embedding lama tetap disimpan per `model_id`). Similarity = `-(embedding <#> q)`. HNSW belum perlu.

**Pemilihan wajah utama** (`src/face/selector.py`): skor = `PRIMARY_SIZE_WEIGHT`(0.6)·ukuran + 0.4·sentralitas; ukuran = √area relatif ke wajah terbesar; confidence detektor tidak dipakai. Frame dengan banyak wajah **tidak ditolak**. Ambigu = wajah ke-2 ukurannya ≥ `PRIMARY_AMBIGUITY_SIZE_RATIO` (0.8) **dan** selisih skor < `PRIMARY_AMBIGUITY_MARGIN` (0.10).

**`/identify`** (`src/identification/service.py`):
- Tanpa wajah → **422 `No face detected`**; wajah utama ambigu → **422 `multiple faces`** (keputusan user). ArcFace tidak jalan.
- kNN top-`IDENTIFY_TOP_K` (20) → skor per NIM = embedding terdekat → `decide()`:
  - top < threshold → `no_match` (`similarity` tetap diisi skor terbaik untuk kalibrasi). **Mahasiswa belum register selalu `no_match`** (disepakati).
  - top di grup kembar → `twin` (selalu, walau margin lolos); `candidates` = seluruh grup (similarity anggota di luar top-K = `null`), `needs_secondary_verification: true`.
  - NIM lain yang **juga ≥ threshold** dan selisih < `IDENTIFY_MARGIN` (0.05) → `ambiguous` (`nim` null, `candidates` = NIM berdekatan). NIM di bawah threshold bukan pesaing.
  - selain itu `match` (`candidates: []`).
- Respons: `status, nim, similarity, candidates, needs_secondary_verification, confidence, model_id, processing_time_ms`. Vektor tidak pernah keluar.
- ❌ **Tidak dipakai:** filter kandidat per jadwal kelas (`allowed_nims`) — prototype expo. Bisa ditambah nanti sebagai parameter opsional.

**Register** (`src/enrollment/service.py`), respons `EnrollmentResponse` (`status` `registered`/`possible_duplicate`/`failed` dengan HTTP 200, `reason`, `detail`, `num_embeddings`, `similar_subjects`, `image_issues`, `video`). Input: form `nim` (`^[A-Za-z0-9._-]{1,20}$`, **bukan** `student_id`), `confirm_twin_of`, `conf_threshold`.
- **`/register-image`:** 1–6 foto, **fail-fast**: detect + wajah utama + kualitas di SEMUA foto dulu; satu foto gagal (`no_face`, `ambiguous_face` — keputusan user, `low_quality`) → `failed` + `image_issues`, tanpa ArcFace → ArcFace → konsistensi (tiap embedding vs rata-rata lainnya ≥ `ENROLL_CONSISTENCY_THRESHOLD` 0.35, gagal = `inconsistent_identity`).
- **`/register` (video):** upload di-stream ke file sementara (`VIDEO_MAX_MB` 50 → 413), sampling `VIDEO_SAMPLE_FPS` (5) sampai `VIDEO_MAX_SECONDS` (20). Frame gagal **dilewati**. Hanya crop aligned 112×112 yang disimpan di RAM. Berhenti awal `no_face` kalau belum ada wajah sampai `VIDEO_NO_FACE_GRACE_SECONDS` (2). Frame layak < `ENROLL_MIN_EMBEDDINGS` (3) → `failed` tanpa ArcFace. ArcFace hanya pada pool beragam-pose maks 2×`ENROLL_MAX_EMBEDDINGS` (16). Identitas dominan pakai **anchor medoid** (bukan frame awal — penyimpangan dari rencana awal, supaya orang lewat di awal tidak jadi anchor). Simpan `ENROLL_MAX_EMBEDDINGS` (8) beragam pose.
- **Duplikat/kembar:** NIM lain ≥ `DUPLICATE_THRESHOLD` (0.50) → `possible_duplicate` + `similar_subjects` (NIM sendiri, grup kembarnya, dan grup `confirm_twin_of` dikecualikan). Operator kirim ulang dengan `confirm_twin_of` → kedua NIM masuk `twin_group`. `confirm_twin_of` yang belum terdaftar → `twin_not_found`.
- Penyimpanan atomik `replace_embeddings` (ganti embedding lama untuk `model_id` yang sama). Kolom `quality` = confidence detektor; `pose` = label `front/left/right/up/down` (orientasi gambar).
- **Kualitas** (`src/face/quality.py`, hanya untuk register): `MIN_FACE_SIZE` 80 px, `BLUR_THRESHOLD` 60 (variansi Laplacian pada crop yang di-resize ke 112×112 — bisa terlalu ketat untuk wajah kecil ESP32 karena di-upscale), `ENROLL_MAX_YAW` 45°, `ENROLL_MAX_PITCH` 35° (estimasi kasar dari 5 landmark).

Semua angka threshold di atas **masih usulan**, perlu kalibrasi dengan foto ESP32-CAM asli. Semua ada di `.env.example`.

## 3a. Deployment VPS, model, dan benchmark

Dokumen lengkap: `docs/benchmark-model.md`.

**VPS produksi** (`akihikosaburo@172.197.177.240`, host `kuroka`, Azure):
- Ubuntu 24.04, AMD EPYC 7763, **2 vCPU = 1 core fisik + SMT**, AVX2 (tanpa AVX-512/VNNI/FP16), RAM 3,8 GB tanpa swap.
- Service `methics-face.service` (systemd, `User=root`, `EnvironmentFile=/opt/methics-face/.env`, uvicorn `--host 0.0.0.0 --port 8000`, `Restart=on-failure`). Kode di `/opt/methics-face`, venv Python 3.12.
- PostgreSQL 16 + pgvector native, listen `127.0.0.1:5432`.
- nginx: `api.algorithmics.web.id` (443, cert origin Cloudflare) → `127.0.0.1:8000`. Port 8000 ditutup di firewall Azure. `API_TOKEN` terisi.
- **Kode di VPS terakhir diketahui = commit database (`775e24f`)**; langkah 2–4 belum dideploy (belum diverifikasi).

**Catatan ops:**
- **Wajib sebelum deploy video:** nginx `client_max_body_size 10M` → mis. `60M`. `proxy_read_timeout` default 60 s cukup (video 20 s ≈ ±10 s proses).
- Opsional: `--host 127.0.0.1` di unit service; batasi 443 ke IP Cloudflare; jangan jalan sebagai root.

**Benchmark di VPS** (OpenVINO, batch 1):
| Model | Latensi |
|---|---|
| ArcFace R50 (`arcface_r50_fp16`) | 130 ms (ORT 136–147) |
| ArcFace R100 (`arcface_webface42m`) | 245 ms (ORT 255) |
| SCRFD 2.5G @640 / @480 / @320 | 77 / 43 / 19 ms |
- Perkiraan `/identify` ≈ 210 ms (R50) / 320 ms (R100). `/register` video 20 s ≈ 8 s SCRFD + 2 s ArcFace.
- `NUM_THREADS` biarkan otomatis. Batching ArcFace tidak mempercepat.
- `arcface_r50_fp16` bobotnya FP32 (174 MB). `arcface_webface42m` = ResNet-100, entrinya sudah di `models_config.json` (commit `3c3c461`); `norm_type`/`sim_threshold` masih asumsi.
- **Rekomendasi R100**, menunggu evaluasi foto asli. Service VPS masih R50.

**Rencana benchmark ujian:** akurasi (LFW / CFP-FP / AgeDB-30 + data sendiri: histogram genuine vs impostor, EER, rank-1, kasus kembar), efisiensi di VPS (latensi mean/p95, RAM, OpenVINO vs ORT, end-to-end `/identify`), model pembanding (MobileFaceNet, R50, R100, AdaFace IR-101, opsional FaceNet; detektor SCRFD 2.5G/10G, YOLO-FaceV2). Adil: detektor/aligner/foto sama, threshold per model pada FAR yang sama. Langkah: `tests/benchmark/` → R50 vs R100 → tetapkan model → kalibrasi threshold (pakai foto ESP32) → model lain.

## 4. Daftar pekerjaan (urut)

1. ✅ Database (`775e24f`).
2. ✅ Wajah utama (`cda67da`).
3. ✅ Register: 3a `/register-image` + fix `models_config.json` (`37be2c9`), 3b `/register` video (`c287962`).
4. ✅ Identifikasi `/identify`, hapus `/embed` (**belum di-commit**; `git rm app/routers/embed.py` sudah di-stage).
5. **Subject & sistem (berikutnya):** `GET /subjects/{nim}` (pakai `repository.get_subject`, tanpa vektor: `twin_nims`, jumlah embedding per `model_id`, waktu), `DELETE /subjects/{nim}` (`repository.delete_subject`), field `database` di `/health` (`repository.ping()`). Fungsi DB-nya sudah ada.
6. **Docs:** README (masih menyebut `/embed` dan `/register` lama), `.agents/rules/project.md` (bagian "Bukan tanggung jawab service ini" masih menyebut matching & penyimpanan embedding — sudah tidak benar). `docs/penjelasan.md` dan `docs/web-service.md` **sudah** diupdate sesi ini; update lagi setelah langkah 5.
7. **Opsional / menunggu keputusan:**
   - Kalibrasi threshold dengan foto/video ESP32 (script pengukur ukuran wajah, blur, pose). Mungkin ubah pengukuran blur ke resolusi asli.
   - Kalau ESP32 dipakai untuk register: ESP32 hanya streaming JPEG/MJPEG, bukan file video → opsi `/register` menerima banyak JPEG (pakai `enroll_video` dengan iterator frame).
   - Kalau SE pakai HP/webcam untuk register: opsi downscale + re-encode JPEG di server agar mirip ESP32 (mis. `ENROLL_DOWNSCALE_MAX_SIDE`, `ENROLL_JPEG_QUALITY`), default mati.

## 5. Belum diputuskan

- Verifikasi **QR Code** untuk `ambiguous` (usulan user) dan `twin` (usulan asisten): masih didiskusikan tim. Detail + pertanyaan terbuka di `docs/konfirmasi.md`. Tidak mengubah methics-face.
- Kamera untuk register (ESP32-CAM vs HP/webcam) — keputusan divisi SE.
- Nilai threshold final (kalibrasi).
- Model recognizer final: R50 atau R100.
- Ukuran input SCRFD final (640 / 480 / 320). Perubahan `models_config.json` menunggu persetujuan user.

## 6. Aturan & catatan kerja

- Ikuti `.agents/rules/project.md`: tampilkan **plan dulu** sebelum mengubah banyak file, jangan ubah `models_config.json` atau skema respons API tanpa diminta, jangan unduh/baca file model, beri type hint + docstring, output perubahan ringkas.
- **User commit sendiri.** Asisten memberi rekomendasi pesan commit (bahasa Indonesia). Jangan commit/push tanpa diminta.
- Setelah fitur selesai, update `docs/penjelasan.md` (pendamping SRS, bahasa Indonesia formal) dan `docs/web-service.md` (panduan tim web service).
- **Lingkungan:** sesi terakhir berjalan di **Linux** (Claude Code, shell tersedia). Laptop user juga punya setup Windows + PowerShell + Scoop (venv Python 3.12; jangan Python 3.15 karena OpenVINO belum ada wheel-nya).
- **VPS:** perubahan di VPS hanya atas permintaan user. User lebih suka mengurus file model di VPS sendiri. SSH dari asisten bisa ditolak oleh mode izin; kalau begitu minta user menjalankan perintahnya.
- **Git remote:** `origin` GitHub via SSH (`git@github.com:AkihikoSaburo/methics-face.git`) + push kedua ke Gitea `https://git.algorithmics.web.id/hutao/methics-face.git` (gagal: butuh token atau port SSH yang benar).
- `.gitignore` **tidak lagi** mengabaikan `docs/` (file di `docs/` ikut ter-commit). `.agents/` masih diabaikan.
- Jangan hapus `__init__.py`. File-file itu berisi re-export dan registry adapter.
