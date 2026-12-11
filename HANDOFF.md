# HANDOFF — methics-face

Catatan serah-terima untuk sesi berikutnya. Baca ini + `.agents/rules/project.md` sebelum mulai.

> Terakhir diperbarui: 7 Desember 2026. Fitur sampai benchmark LFW sudah di-commit (`e6af4cb`). **`POST /scans` + outbox + worker pengiriman ke web service sudah diimplementasikan (7 Des 2026), 192 tes lolos, belum di-commit dan belum di-deploy.** Liveness (jarak + pasangan flash) sudah ada dalam **mode catat** (hanya log, 8 Des 2026). Kontrak alur ada di `docs/scan-flow.md`. **Berikutnya:** deploy + uji SQL outbox di PostgreSQL asli (Bagian 4, langkah 1).

## 0. Mulai dari sini

1. `git status`. Cek apakah implementasi `/scans` (7 Des 2026) dan `docs/iot-system.md` sudah di-commit. User yang commit sendiri.
2. `docs/iot-system.md` (dokumen divisi IoT) sudah ditambahkan lagi oleh user (7 Des 2026). Isinya masih alur lama (scan ke web service, `DEVICE_TOKEN` global sebagai Bearer); alur baru ada di `scan-flow.md`.
3. SQL di `src/db/outbox.py` (lease `FOR UPDATE SKIP LOCKED`, `make_interval`) **belum pernah dijalankan ke PostgreSQL asli** (docker daemon lokal mati). Uji dulu sebelum/ saat deploy.

## 1. Konteks

`methics-face` adalah microservice face recognition (FastAPI) untuk project **methics** (<https://github.com/cujud/methics>), tugas PTC semester 5, **prototype untuk expo**. Pipeline: detect (SCRFD) → pilih wajah utama → align (5 titik, 112×112) → embed (ArcFace 512-d) → PostgreSQL + pgvector.

- Divisi: **IoT** (ESP32-CAM + ESP32 DevKit + layar), **Software Engineering** (web service + mobile), **Sistem Cerdas** (user, pemegang repo ini).
- **Perangkat IoT (dari dokumen IoT, 4 Des 2026):** ESP32-CAM AI-Thinker, sensor **OV3660**, ada PSRAM, flash LED. ESP32 DevKit + TFT ILI9341 240×320 (preview 240×240 + area teks 240×80). CAM → DevKit lewat **WiFi** (MJPEG, header `X-Name`/`X-Nim`/`X-Msg`). Trigger scan otomatis (ultrasonik ≤ 30 cm). Satu scan = **4 foto VGA 640×480**. Firmware memakai `setInsecure` (sertifikat TLS tidak diverifikasi); WiFi CAM lemah (RSSI −75 s/d −79).
- **Kamera register berbeda dari kamera absensi**, jadi foto/frame register diperkecil ke VGA (`src/enrollment/camera.py`, `ENROLL_CAMERA_RESOLUTION=640x480`).
- Produksi di VPS tanpa Docker (Bagian 3c). `docker-compose.yml` hanya untuk tes lokal.

## 2. Status kode

| Endpoint | Keterangan |
|---|---|
| `GET /health` | publik; `status` model + `database` (`ok`/`unreachable`) |
| `GET /models`, `POST /models/download`, `POST /models/switch` | manajemen model |
| `POST /scans` | **dari ESP32-CAM**, auth HMAC `DEVICE_SECRET` (bukan Bearer); 1–4 foto → `accepted` (+`scan_id`) / `retake` (+`reason`,`message`); hasil identifikasi masuk `scan_outbox` lalu dikirim worker ke web service |
| `POST /identify` | 1 foto → `match`/`twin`/`ambiguous`/`no_match`; 422 `No face detected` / `multiple faces` |
| `POST /register` | video |
| `POST /register-image` | 1–6 foto, fail-fast |
| `GET/DELETE /subjects/{nim}` | status daftar wajah / hapus |

Semua endpoint kecuali `/health` dan `/scans` memakai `Authorization: Bearer <API_TOKEN>` (satu token, dipegang web service).

```
app/            main.py, deps.py, schemas.py, routers/{system,models,scans,identify,register,subjects}.py
src/
  config.py
  inference/    backend.py, model_manager.py, detectors/{base,scrfd}.py, recognizers/{base,arcface}.py
  face/         geometry.py, aligner.py, selector.py, quality.py, pipeline.py
  enrollment/   service.py, video_reader.py, camera.py
  identification/ service.py (identify, identify_embedding, decide)
  scan/         auth.py (HMAC), service.py (cek kualitas + identifikasi), delivery.py (worker kirim)
  db/           schema.sql, pool.py, repository.py, outbox.py
tests/          192 tes pytest (fake pipeline + fake repo, tanpa model/DB)
  benchmark/    lfw.py (benchmark LFW, bukan tes pytest)
bench/results/  hasil benchmark (JSON); bench/lfw dan bench/cache di-gitignore
docs/           penjelasan.md (pendamping SRS), web-service.md (panduan web service),
                konfirmasi.md (keputusan + QR), benchmark-model.md, scan-flow.md (alur scan baru)
```

**Catatan teknis:**
- `FacePipeline`: `detect()`, `select_primary()`, `align_face()`, `embed_aligned()`, `embed_face()`, `process_primary_face()` → `PrimaryFaceResult(status="ok"|"no_face"|"ambiguous", selection, face)`. `selection.candidates` berisi semua wajah (bbox, det_score) urut skor. Atribut `rec_model_id` (dipakai sebagai `model_id` di DB) dan `sim_threshold`.
- **Invarian:** foto tanpa wajah, wajah ambigu, atau kualitas buruk **tidak boleh masuk ArcFace**. Tahap detect selalu dipisah dari tahap embed.
- `src/face/__init__.py` sengaja tidak me-re-export pipeline (circular import). Tidak ada global `pipeline`; pakai `get_loaded_pipeline()` / `get_active_pipeline()`.
- Endpoint berat dan endpoint yang query DB memakai `def` (threadpool), bukan `async`.
- Status HTTP ditulis sebagai angka (nama konstanta Starlette berbeda antar versi).
- `Settings` adalah frozen dataclass yang dibaca dari env saat import; override env harus sebelum `import src.*`.
- `repository.delete_subject` membubarkan grup kembar yang tinggal < 2 anggota (baru dites dengan repo palsu).
- **Menjalankan tes:** `.venv` di repo Python 3.14 tanpa pytest, jangan dipakai untuk tes. Pakai **Python 3.12** (sama dengan VPS; di 3.14 bug anotasi lolos tes tapi crash di produksi): `uv venv -p 3.12 <dir> && uv pip install --python <dir>/bin/python -r requirements.txt pytest httpx`, lalu `<dir>/bin/python -m pytest tests -q` dan `<dir>/bin/python -c "import app.main"`.

## 3. Keputusan yang sudah disepakati

### 3a. Inti (sudah diimplementasikan)

- **Database:** PostgreSQL + pgvector, psycopg v3, SQL langsung. Hanya NIM + embedding (per `model_id`) yang disimpan; data mahasiswa, jadwal, absensi, dan QR ada di web service. Ganti recognizer = semua mahasiswa enroll ulang. Similarity = `-(embedding <#> q)`.
- **Wajah utama** (`selector.py`): skor = 0,6·ukuran + 0,4·sentralitas. Banyak wajah tidak ditolak; ambigu bila wajah ke-2 ukurannya ≥ 0,8× **dan** selisih skor < 0,10.
- **`/identify` (`decide()`):** kNN top-20, skor per NIM → `no_match` (< threshold, termasuk yang belum register), `twin` (top di grup kembar, selalu), `ambiguous` (NIM lain ≥ threshold dalam margin 0,05), selain itu `match`. Vektor tidak pernah keluar.
- **Register:** `/register-image` fail-fast (`no_face`, `ambiguous_face`, `low_quality`, `inconsistent_identity`); `/register` video (sampling 5 fps, maks 20 s, anchor medoid, simpan 8 embedding beragam pose). Duplikat ≥ 0,50 → `possible_duplicate`; kembar dikonfirmasi lewat `confirm_twin_of`.
- **Kualitas** (`quality.py`): ukuran wajah ≥ 80 px, blur (variansi Laplacian) ≥ 60, yaw ≤ 45°, pitch ≤ 35°. **Belum ada cek kecerahan.**
- Semua threshold **masih usulan**, menunggu kalibrasi foto ESP32 asli. Semua ada di `.env.example`.

### 3b. Alur scan baru (4–7 Des 2026, SUDAH diimplementasikan 7 Des, detail di `docs/scan-flow.md`)

- **Bounding box di layar IoT: dibatalkan.** Patch percobaan (`face`/`image_size` di `/identify`) sudah di-revert, tidak perlu dikerjakan.
- ESP32-CAM kirim 1–4 foto **langsung** ke `POST /scans` (methics-face). Web service tidak lagi menerima foto.
- **Sinkron:** cek kualitas tiap foto + konsistensi orang (pakai ArcFace) → `200 {status: accepted, scan_id, frames_used}` atau `200 {status: retake, reason, message}`. Reason: `invalid_image`, `no_face`, `multiple_faces`, `too_far`, `blurry`, `bad_pose`, `inconsistent_identity`. Target ±1 dtk di server.
- **Latar belakang:** cari di DB → kirim ke web service `POST /api/v1/face-results` (payload: `scan_id`, `device_id`, `captured_at`, `status`, `nim`, `similarity`, `candidates`, `needs_secondary_verification`, `model_id`, `frames_used`). Semua status dikirim, termasuk `no_match`. Hasil disimpan dulu di tabel **outbox** Postgres; kirim ulang bertahap sampai 24 jam. `2xx`/`409` = selesai, `4xx` lain = berhenti, `5xx`/timeout 5 dtk = ulangi. Auth: `Bearer METHICS_FACE_TOKEN` buatan web service.
- `twin` **dan** `ambiguous` → verifikasi QR (web service membuat token QR). IoT polling `GET /api/v1/scans/{scan_id}` ke web service (bukan web service POST ke IoT, karena perangkat di belakang NAT).
- `class_id` tidak dikirim IoT; usulan: web service menentukan kelas dari `device_id` + `captured_at`.
- **Auth perangkat (diputuskan 7 Des 2026):** **satu `DEVICE_SECRET` bersama** untuk semua perangkat, dari `.env`; tidak pernah dikirim. Header `X-Device-Id`, `X-Device-Timestamp` (Unix detik, toleransi ±5 menit), `X-Device-Signature` = hex HMAC-SHA256(secret, `timestamp\ndevice_id\ncaptured_at\ndistance_cm\nflash\nframes_sha256`, format 6 baris sejak 7 Des 2026); tanda tangan yang sama ditolak (anti-replay). Secret hanya untuk `/scans`. `device_id` hanya label, tidak dicek ke daftar perangkat.
- **Secret per perangkat + API `/devices`: ditunda** (user: belum perlu untuk saat ini). Format tanda tangan sengaja tetap sama supaya bisa ditambahkan nanti tanpa ubah firmware.
- **Secret format hex** (`openssl rand -hex 32`, 64 karakter hex huruf kecil, disepakati user). **Kunci HMAC = string secret apa adanya (ASCII), tidak di-decode hex.**
- **Implementasi (7 Des):** `src/scan/{auth,service,delivery}.py`, `src/db/outbox.py`, tabel `scan_outbox`, `app/routers/scans.py`, `tests/test_scan.py`. Keputusan implementasi:
  - Identifikasi (1 kueri kNN pakai **rata-rata embedding** foto yang lolos) dikerjakan **sebelum** membalas `accepted`, lalu payload disimpan di outbox; yang di latar belakang hanya pengiriman. Jadi embedding tidak perlu disimpan.
  - ArcFace hanya pada 2 frame terbaik (`SCAN_EMBED_FRAMES`).
  - Foto gagal dilewati; `retake` bila tidak ada yang lolos, alasan dari foto yang paling jauh lolos (`invalid_image` < `no_face` < `multiple_faces` < `too_far` < `blurry` < `bad_pose`). 2 frame terpilih orangnya beda → `inconsistent_identity`.
  - Ambang kualitas & konsistensi = sama dengan register (`MIN_FACE_SIZE`, `BLUR_THRESHOLD`, `ENROLL_MAX_YAW/PITCH`, `ENROLL_CONSISTENCY_THRESHOLD`).
  - **Cek blur dinormalkan kontras (8 Des 2026):** `blur_score` = 1000 × var(Laplacian) / var(intensitas) (lantai var 25), `BLUR_THRESHOLD` default 60 → **35**. Alasan: 4 foto asli ESP32 di `samples/` (gelap, kecerahan ±30/255) selalu `blurry` (skor lama 18–20) padahal fokus; skor baru 49–58 → lolos. Foto yang sama diburamkan σ 1,5 / 3 px → 27 / 14 (tetap ditolak). LFW: median ±74, persentil 10 ±36. Berlaku juga untuk register. Masih perlu dikalibrasi dengan lebih banyak foto (baru 4 foto, satu adegan, lewat WhatsApp). Foto sampel tetap terlalu gelap + kehijauan → sudah disarankan ke IoT (exposure/AWB, file asli bukan WhatsApp).
  - Anti-replay di **memori proses** (aman untuk 1 worker uvicorn; kalau VPS pakai >1 worker perlu pindah ke DB).
  - `DEVICE_SECRET` kosong → `503 device_auth_not_configured`. `FACE_RESULTS_URL` kosong → worker tidak jalan, hasil tetap di outbox.
  - Env baru: `DEVICE_SECRET`, `DEVICE_TIMESTAMP_TOLERANCE`, `SCAN_MAX_IMAGES`, `SCAN_MAX_IMAGE_KB` (300), `FACE_RESULTS_URL` (URL lengkap), `FACE_RESULTS_TOKEN`, `FACE_RESULTS_TIMEOUT`, `FACE_RESULTS_MAX_AGE_HOURS`.
  - Pengiriman pakai `urllib` (tanpa dependensi baru).
- **`POST /devices/ping`** (8 Des 2026, diminta user, kontrak diadaptasi dari format web service): HMAC atas `timestamp\ndevice_id\nping`, tanpa body; replay cache sendiri. 200 `{status, device_id, last_seen, message}` + upsert `device_status(device_id, last_seen)`. Error `{"error": {code, message}}`: 401 (kode auth asli, bukan `invalid_token`; secret kosong juga 401 `device_auth_not_configured`), 403 `unknown_device`, 500 `database_error`. Karena belum ada registri perangkat, 403 memakai allowlist env **`DEVICE_IDS`** (kosong = semua diterima; berlaku juga untuk `/scans`). Baris `device_status` dibuat saat ping pertama. `/scans` belum memperbarui `last_seen`.

## 3c. Deployment, model, dan benchmark

Detail: `docs/benchmark-model.md`.

- **VPS** (`akihikosaburo@172.197.177.240`, Azure): Ubuntu 24.04, 2 vCPU (1 core fisik), AVX2, RAM 3,8 GB. Service systemd `methics-face.service` (`/opt/methics-face`, venv Python 3.12, `EnvironmentFile=/opt/methics-face/.env`). PostgreSQL 16 + pgvector di `127.0.0.1`. nginx `api.algorithmics.web.id` → `127.0.0.1:8000` (Cloudflare).
- **5 Des 2026:** `/health` produksi 200, model R50, `database: ok`, runtime OpenVINO. Commit persis yang terpasang di VPS belum dicek.
- **Sebelum deploy fitur video** (kalau belum): nginx `client_max_body_size` ≥ `VIDEO_MAX_MB` (mis. `60M`).
- **Latensi VPS (OpenVINO):** ArcFace R50 130 ms, R100 245 ms; SCRFD 2.5G @640/@480/@320 = 77/43/19 ms. `/identify` ≈ 210 ms (R50) / 320 ms (R100).
- **LFW (3 Des 2026):** R100 unggul (verifikasi 99,83% vs 99,70%; rank-1 97,84% vs 96,87%; FPIR 0,39% sudah tercapai di thr 0,35). `norm_type` R100 terkonfirmasi, pgvector = numpy exact. Rekomendasi **R100**, tapi VPS masih R50 sampai ada foto ESP32 asli.
- Benchmark di VPS dijalankan dari folder terpisah `~/methics-face-bench` dengan DB `methics_face_bench`; folder `models/` harus berisi symlink per subfolder (kalau seluruh `models` di-symlink, cache OpenVINO gagal ditulis dan diam-diam pindah ke ONNX Runtime).

## 4. Daftar pekerjaan (urut)

1. **Deploy `/scans`** (kode + dokumen selesai 7 Des 2026):
   1. Uji SQL `src/db/outbox.py` ke PostgreSQL asli (tabel dibuat otomatis oleh `schema.sql` saat startup).
   2. Di VPS: isi `DEVICE_SECRET` di `/opt/methics-face/.env`, cek jumlah worker uvicorn (anti-replay in-memory), cek nginx `client_max_body_size` ≥ 4×300 KB.
   3. `DEVICE_SECRET` sudah dibuat user (7 Des 2026), **tidak disimpan di repo/dokumen**; isi di `.env` VPS dan serahkan ke tim IoT lewat jalur pribadi. Isi `FACE_RESULTS_URL`/`FACE_RESULTS_TOKEN` setelah web service siap.
2. **Optimasi latensi `/scans`** (dicatat user 7 Des 2026, belum dikerjakan; efeknya lebih besar daripada ganti model):
   1. **SCRFD @320** (sekarang @640). Di jarak ≤ 30 cm wajah lebarnya ratusan piksel, jadi input 640 berlebihan; hemat ±58 ms per frame (77 → 19 ms di VPS). **Wajib cek recall di foto asli ESP32** dulu. Mengubah ukuran input = ubah `models_config.json` → perlu persetujuan user.
   2. ~~Jangan embed keempat frame~~ → **selesai 7 Des 2026**: `check_frames()` hanya meng-embed `SCAN_EMBED_FRAMES` (default 2) frame terbaik menurut `frame_rank()` (det_score × ketajaman). `frames_used` = jumlah frame yang di-embed. Dengan 1 frame, cek konsistensi dilewati. Saat kalibrasi: bandingkan skor ke NIM benar antara rata-rata 2 vs 4 frame; kalau selisih < 0,01, tetap 2. Alasan memilih 2: frame burst hampir identik, dan R100×2 (±490 ms) ≈ R50×4 (±520 ms), jadi membuka jalan ke R100.
3. **Liveness** (diputuskan arah 7 Des 2026; langkah 1–4 selesai 8 Des 2026 dalam mode catat, tinggal kalibrasi + tahap 2): dokumen untuk IoT `docs/panduan-iot-scan.md` (kontrak firmware lengkap + liveness). Yang perlu dikerjakan di server agar cocok dengan dokumen itu:
   1. ~~Field baru + format tanda tangan 6 baris~~ → **selesai 7 Des 2026**: `distance_cm` (Form, default `""`, angka ≤ 2 desimal atau kosong → selain itu 400) dan `flash` (wajib, `[01]+`, panjang = jumlah foto → selain itu 400), keduanya ikut `string_to_sign`. Divalidasi **setelah** cek tanda tangan. Nilainya baru dicatat di log, belum masuk payload outbox/web service. Tes memuat data uji dari `panduan-iot-scan.md` Bagian 4. Firmware dengan format lama → 401 `invalid_signature`.
   2. ~~Prioritas frame `flash=0`~~ → **selesai**: `check_frames(..., flash)` hanya meng-embed frame `0` yang lolos kualitas; frame `1` dipakai hanya kalau tidak ada frame `0` yang lolos.
   3. ~~Cek jarak~~ → **selesai** (`src/scan/liveness.py`): median jarak antar mata (landmark, dikoreksi yaw, maks 2×) dari frame `0` × `distance_cm` / `LIVENESS_FOCAL_PX`; lolos bila `LIVENESS_EYE_CM_MIN`–`MAX` (5–8 cm). `LIVENESS_FOCAL_PX=480` masih **tebakan** (dari "±100 px di 30 cm"); kalibrasi dari data set A. **Dimatikan 8 Des 2026** (`LIVENESS_DISTANCE_ENABLED=false`, default): alat IoT belum punya casing, wajah sulit diposisikan di depan HC-SR04. Angka tetap di log, verdict `skipped`; keseluruhan liveness saat ini praktis = cek flash. Aktifkan lagi setelah casing jadi.
   4. ~~Cek flash~~ → **selesai**: pasangan berurutan beda flash (`01` atau `10`, tidak tumpang tindih; sejak 8 Des urutan bebas) yang keduanya ada wajah; log juga memuat `flash_seq` dan `faces` (mask foto yang ada wajahnya) untuk mendiagnosis `flash_pairs=0`; per pasangan gain = rata-rata gray kotak wajah flash / tanpa flash, glare = tambahan porsi piksel ≥ 250. Ambil median gain dan glare maksimum; lolos bila gain ≥ `LIVENESS_FLASH_MIN_GAIN` (1,15) dan glare ≤ `LIVENESS_FLASH_MAX_GLARE` (0,02). Ambang tebakan, kalibrasi dari data set B/C.
   - Hasil: tiap cek `pass`/`fail`/`skipped`; keseluruhan `fail` bila ada yang gagal, `pass` bila ada yang lolos, `unknown` bila keduanya dilewati. Hanya dihitung untuk scan `accepted`; galat di liveness dicatat dan tidak memengaruhi scan.
   - **Log** (diputuskan user 8 Des 2026: skor disimpan di log dulu, belum ke web service/outbox): `Liveness scan=<id> device=<id> nim=<nim> liveness=... distance=... flash=... distance_cm=... eye_px=... eye_cm=... flash_pairs=... flash_gain=... flash_glare=...`. Untuk kalibrasi cukup `journalctl -u methics-face | grep "Liveness scan="`.
   5. Tahap 1 **mode catat** (sudah jalan, hanya log), tahap 2 menolak (`retake` `liveness_failed` atau QR, belum diputuskan) setelah kalibrasi dengan data set B/C dari IoT.
   - Ultrasonik HC-SR04 ada di **DevKit** (GPIO26/27), kamera di ESP32-CAM → jarak harus diteruskan ke CAM saat capture (ditanyakan ke IoT).
   - Opsional: model pasif MiniFASNet sebagai sinyal ketiga, hanya kalau terbukti bagus di foto OV3660.
4. **Kalibrasi** dengan foto ESP32-CAM asli (sudah diminta ke divisi IoT, 5–10 foto): threshold kualitas, threshold pengenalan, putuskan R50 vs R100. Pertimbangkan cek kecerahan.
5. **Tes integrasi DB:** `delete_subject` (terutama hapus anggota kembar), `get_subject`, `ping` ke PostgreSQL asli.
6. Opsional: CFP-FP/AgeDB-30, script efisiensi, model pembanding (MobileFaceNet, AdaFace).

## 5. Belum diputuskan / menunggu tim lain

- **9 Des 2026:** `/scans` sudah jalan di produksi (kata user). Sisa pekerjaan ada di SE + IoT, terutama `twin`/`ambiguous`. Kontrak usulan ditulis di `docs/verifikasi-qr.md` (sesi verifikasi QR di web service, `state` polling, `POST /api/v1/attendance/qr-verify`, `ambiguous` = layar QR, QR digambar DevKit dari string web service). Menunggu persetujuan tim SE/IoT.

- **Web service:** path + token `POST /api/v1/face-results`; arti `class_id` dan apakah bisa diturunkan dari `device_id` + `captured_at`; format `GET /api/v1/scans/{scan_id}` dan daftar `state`; batas kirim ulang 24 jam / sahnya scan terlambat; format dan masa berlaku QR.
- **IoT:** siapa yang polling (CAM atau DevKit); contoh foto asli.
- **Semua:** liveness (anti foto/layar HP) belum ada; apakah diterima untuk expo.
- Threshold final, model final (R50/R100), ukuran input SCRFD (perubahan `models_config.json` perlu persetujuan user).

## 6. Aturan kerja

- Ikuti `.agents/rules/project.md`: plan dulu sebelum mengubah banyak file, jangan ubah `models_config.json` atau skema respons API tanpa diminta, jangan unduh/baca file model, beri type hint + docstring.
- **User commit sendiri.** Beri rekomendasi pesan commit (bahasa Indonesia). Jangan commit/push tanpa diminta.
- Langkah yang sudah disepakati langsung dikerjakan dengan default aman; sebutkan default yang dipilih di ringkasan.
- Setelah fitur selesai, update `docs/penjelasan.md` (bahasa Indonesia formal) dan `docs/web-service.md`.
- **VPS:** ubah hanya atas permintaan user. User mengurus file model di VPS sendiri. Kalau SSH ditolak mode izin, minta user menjalankan perintahnya.
- **Git remote:** `origin` GitHub (`git@github.com:AkihikoSaburo/methics-face.git`); push kedua ke Gitea `git.algorithmics.web.id` gagal (butuh token / port SSH).
- `.agents/` di-gitignore. Jangan hapus `__init__.py` (berisi re-export dan registry).
