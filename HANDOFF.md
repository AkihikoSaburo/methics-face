# HANDOFF — methics-face

Catatan serah-terima untuk sesi berikutnya. Baca ini + `.agents/rules/project.md` sebelum mulai.

> Terakhir diperbarui: 3 Desember 2026. Langkah 1–6 selesai (commit `a0a48bd`) + downscale register ke VGA ESP32 dan benchmark LFW `tests/benchmark/lfw.py` (**belum di-commit**). Benchmark LFW R50 vs R100 sudah jalan di laptop + VPS: **R100 unggul, `norm_type` R100 terkonfirmasi, pgvector terbukti benar**. Berikutnya: foto ESP32 asli untuk keputusan model + kalibrasi threshold (Bagian 4, langkah 7).

## 0. Mulai dari sini (sesi berikutnya)

1. **Cek commit:** langkah 5–6 sudah di-commit (`a0a48bd`). Fitur downscale register (`src/enrollment/camera.py`, `tests/test_camera.py`, `.env.example` lengkap, docs) **belum di-commit** saat sesi ditutup; user yang commit sendiri. Jalankan `git status` dulu. **History git sudah ditulis ulang:** langkah 1–4 sekarang satu commit `f75534d` ("add postgresql database support"); hash lama di dokumen ini (`775e24f`, `cda67da`, `37be2c9`, `c287962`, `3c3c461`) sudah tidak ada.
2. **⚠️ Produksi membalas 502** (`https://api.algorithmics.web.id/health` dan `/docs`, dicek 30 Nov 2026 di akhir sesi). Penyebab belum diketahui; asisten tidak diizinkan SSH ke VPS pada sesi itu. Minta user cek `systemctl status methics-face` / `journalctl -u methics-face`. Kemungkinan: service mati/crash setelah deploy, atau DB tidak terjangkau (startup fail-fast).
3. **Sebelum deploy langkah 3–4 ke VPS:** nginx `client_max_body_size` masih 10M → naikkan ≥ `VIDEO_MAX_MB` (mis. `60M`). `.env` VPS boleh tidak ditambah variabel baru (semua punya default).
4. Lanjut **langkah 7**: benchmark LFW sudah selesai (hasil di `docs/benchmark-model.md` Bagian 4). Sisa: foto ESP32 asli (tanyakan ke user), CFP-FP/AgeDB-30, lalu putuskan R50 vs R100 dan kalibrasi threshold.
5. **Password DB VPS** (user `methics_face`) sempat ditulis langsung di command line VPS dan di chat (3 Des 2026). Sarankan user menggantinya (`ALTER USER ... PASSWORD`, update `/opt/methics-face/.env`, restart service).

## 1. Konteks singkat

`methics-face` adalah microservice face recognition (FastAPI) untuk project utama **methics** (<https://github.com/cujud/methics>), tugas mata kuliah PTC semester 5, **prototype untuk expo**. Pipeline: detect (SCRFD) → pilih wajah utama → align (5-pt, 112×112) → embed (ArcFace 512-d, L2-normalized) → PostgreSQL + pgvector.

- Divisi: **IoT** (ESP32-CAM + layar), **Software Engineering** (web service + mobile), dan divisi user (**Sistem Cerdas**, usulan nama: "Computer Vision") yang memegang repo ini.
- **Kamera absensi = ESP32-CAM** (resolusi kecil). **Kamera register BERBEDA** (dipastikan 2 Des 2026), jadi semua frame/foto register diperkecil ke resolusi ESP32 sebelum diproses (`src/enrollment/camera.py`, `ENROLL_CAMERA_RESOLUTION` default `640x480` = VGA, framesize ESP32-CAM yang dipakai (dikonfirmasi divisi IoT 2 Des 2026), `ENROLL_JPEG_QUALITY` default 0/mati). Threshold kualitas harus dikalibrasi dengan foto ESP32 asli.
- Production di **VPS tanpa Docker** (systemd), lihat Bagian 3a. `docker-compose.yml` hanya untuk tes lokal.

## 2. Status kode saat ini

**Endpoint:**

| Endpoint | Status | Keterangan |
|---|---|---|
| `GET /health` | ada | publik; field `database` (`ok`/`unreachable`, langkah 5). `status` tetap hanya status model |
| `GET /models`, `POST /models/download`, `POST /models/switch` | ada | tidak berubah |
| `POST /identify` | ada (langkah 4) | menggantikan `/embed` (file `embed.py` dihapus di langkah 5) |
| `POST /register` | ada (langkah 3b) | video; menggantikan `/register` lama (`student_id`, 1–6 foto, stateless) |
| `POST /register-image` | ada (langkah 3a) | 1–6 foto, fail-fast |
| `GET/DELETE /subjects/{nim}` | **baru (langkah 5)** | `app/routers/subjects.py`. GET: `twin_nims`, `embeddings` per `model_id`, `active_model_id`, `enrolled_for_active_model`, waktu; 404 kalau tidak ada. DELETE: 200 `{nim, deleted, twin_group_dissolved}`; 404 kalau tidak ada |

**Struktur:**
```
app/            main.py, deps.py, schemas.py, routers/{system,models,identify,register,subjects}.py
src/
  config.py
  inference/    backend.py, model_manager.py, detectors/{base,scrfd}.py, recognizers/{base,arcface}.py
  face/         geometry.py, aligner.py, selector.py, quality.py, pipeline.py
  enrollment/   service.py (enroll_images, enroll_video), video_reader.py
  identification/ service.py (identify, decide)
  db/           schema.sql, pool.py, repository.py
tests/          test_selector, test_quality, test_enrollment, test_enrollment_video,
                test_identify, test_model_manager, test_subjects, test_camera, test_benchmark_lfw
                (98 tes, fake pipeline + fake repo, tanpa model/DB)
  benchmark/    lfw.py (benchmark LFW: verify 1:1 + identify 1:N via DB; bukan tes pytest)
bench/          lfw/ + cache/ di-gitignore; results/ (JSON/PNG) ikut git; results/vps = hasil VPS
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
- **`repository.delete_subject(nim)`** mengembalikan `None` (tidak ada) atau list NIM yang grup kembarnya dibubarkan. Grup kembar yang tinggal < 2 anggota setelah delete dibubarkan dalam transaksi yang sama; kalau tidak, sisa anggota selalu dapat `twin` di `/identify` (bug yang diperbaiki di langkah 5). SQL ini baru dites dengan repo palsu, **belum** dengan PostgreSQL asli.
- `/health` dan `/subjects` memakai `def` (bukan `async`) karena query DB blocking. Saat DB mati, `/health` menunggu sampai `DB_CONNECT_TIMEOUT` (5 s).
- Status HTTP 413/422 ditulis sebagai **angka**, karena nama konstanta Starlette berbeda antar versi (`HTTP_422_UNPROCESSABLE_ENTITY` deprecated di versi baru).
- **Bug lama sudah diperbaiki:** `models_config.json` dulu tidak pernah terbaca (lookup pakai path absolut). Sekarang `ModelManager.resolve_model_id()` memetakan path di dalam `models_dir` ke id repo; model tanpa entri config mencetak warning.
- **Menjalankan tes di Linux:** `.venv` di repo adalah venv **Windows**. Buat venv **Python 3.12** (sama dengan VPS; di 3.14 bug anotasi lolos tes tapi crash di produksi): `uv venv -p 3.12 <dir> && VIRTUAL_ENV=<dir> uv pip install -r requirements.txt pytest httpx`, lalu `<dir>/bin/python -m pytest tests -q` dan `<dir>/bin/python -c "import app.main"`. `tests/testing.py` bukan tes pytest (butuh file model).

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
- `arcface_r50_fp16` bobotnya FP32 (174 MB). `arcface_webface42m` = ResNet-100, entrinya sudah di `models_config.json`; `norm_type`/`sim_threshold` masih asumsi.
- **2 Des 2026:** `arcface_webface42m.onnx` sudah ada di `models/face_recognition/` lokal. Backbone diverifikasi dari graf ONNX: R50 = 53 Conv / 43,6 jt param, R100 = 103 Conv / 65,2 jt param, keduanya FP32, tanpa node normalisasi di graf (detail di `docs/benchmark-model.md` 2.1). Default `.env`/`config.py` masih R50.
- **Rekomendasi R100**, menunggu evaluasi foto asli. Service VPS masih R50.

**Benchmark LFW (3 Des 2026, detail `docs/benchmark-model.md` Bagian 4):**
| | R50 | R100 |
|---|---|---|
| Verifikasi 10-fold | 99,70% | 99,83% |
| EER | 0,33% | 0,27% |
| 1:N match benar / no_match (thr 0,45) | 96,87% / 2,59% | 97,84% / 1,65% |
| Unknown lolos (FPIR) | 0,39% @ thr ≥ 0,45 | 0,39% @ thr ≥ 0,35 |
- Laptop dan VPS identik. `norm_type: insightface` R100 terkonfirmasi. pgvector = numpy exact (0 mismatch), query ±10 ms untuk 1.509 orang.
- Kasus salah orang / unknown lolos yang tersisa kemungkinan besar label noise LFW (Sepp = Joseph Blatter, foto berdua), sama di kedua model dan tidak turun saat threshold naik.
- R100 memberi ruang threshold lebih lebar (FPIR sudah minimum di 0,35). Threshold final tetap dari foto ESP32.
- **Cara jalan di VPS:** folder terpisah `~/methics-face-bench` (rsync tanpa `.venv/.git/bench/models/.env`), venv `/opt/methics-face/.venv`, dataset diunduh langsung di VPS, DB terpisah `methics_face_bench` (`CREATE EXTENSION vector` via user `postgres`). Folder `models/` harus folder sendiri berisi symlink `face_detection/` + `face_recognition/` dan jalankan dengan `MODELS_DIR=models`. Kalau seluruh `models` di-symlink, cache OpenVINO milik root tidak bisa ditulis → diam-diam fallback ke ONNX Runtime.
- `Settings` adalah **frozen dataclass** yang dibaca dari env saat import. Override (mis. `DATABASE_URL`, `INFERENCE_BACKEND`) harus di-set ke `os.environ` sebelum `import src.*`.

**Rencana benchmark ujian:** akurasi (LFW / CFP-FP / AgeDB-30 + data sendiri: histogram genuine vs impostor, EER, rank-1, kasus kembar), efisiensi di VPS (latensi mean/p95, RAM, OpenVINO vs ORT, end-to-end `/identify`), model pembanding (MobileFaceNet, R50, R100, AdaFace IR-101, opsional FaceNet; detektor SCRFD 2.5G/10G, YOLO-FaceV2). Adil: detektor/aligner/foto sama, threshold per model pada FAR yang sama. Langkah: `tests/benchmark/` → R50 vs R100 → tetapkan model → kalibrasi threshold (pakai foto ESP32) → model lain.

## 4. Daftar pekerjaan (urut)

1. ✅ Database (`775e24f`).
2. ✅ Wajah utama (`cda67da`).
3. ✅ Register: 3a `/register-image` + fix `models_config.json` (`37be2c9`), 3b `/register` video (`c287962`).
   (Langkah 1–4 sekarang tergabung di commit `f75534d`.)
4. ✅ Identifikasi `/identify`, hapus `/embed`.
5. ✅ Subject & sistem: `GET/DELETE /subjects/{nim}`, field `database` di `/health`, fix pembubaran grup kembar saat delete, hapus `app/routers/embed.py` (2 Des 2026).
6. ✅ Docs: README, `.agents/rules/project.md`, `docs/penjelasan.md` (4.6, 4.7 baru, tabel endpoint, galat 404), `docs/web-service.md` (Bagian 7 baru `/subjects`, `/health.database`), `docs/benchmark-model.md` (verifikasi backbone).
7. **Benchmark akurasi (sedang berjalan):** ✅ `tests/benchmark/lfw.py` + LFW R50 vs R100 di laptop dan VPS (3 Des 2026; R100 unggul, `norm_type` terkonfirmasi). ⏳ Foto ESP32 asli (belum ada; tanyakan ke user) → tetapkan model → kalibrasi threshold. ⏳ Opsional: CFP-FP/AgeDB-30, script efisiensi, MobileFaceNet/AdaFace.
8. **Tes integrasi DB (disarankan):** `replace_embeddings` + `search_nearest` + `get_twin_members` sudah teruji ke PostgreSQL asli lewat benchmark LFW di VPS. Sisa: `delete_subject`, `get_subject`, `ping`, terutama kasus hapus anggota kembar. Docker di laptop mati (butuh `sudo systemctl start docker`).
9. **Opsional / menunggu keputusan:**
   - Kalibrasi threshold dengan foto/video ESP32 (script pengukur ukuran wajah, blur, pose). Mungkin ubah pengukuran blur ke resolusi asli.
   - ✅ Downscale register ke resolusi ESP32 (`CameraProfile`, 2 Des 2026). Framesize ESP32 = **VGA 640×480** (dikonfirmasi), sama dengan default. Masih belum diketahui: `jpeg_quality` ESP32; kalau perlu meniru kompresinya, nyalakan `ENROLL_JPEG_QUALITY`.

## 5. Belum diputuskan

- Verifikasi **QR Code** untuk `ambiguous` (usulan user) dan `twin` (usulan asisten): masih didiskusikan tim. Detail + pertanyaan terbuka di `docs/konfirmasi.md`. Tidak mengubah methics-face.
- `jpeg_quality` ESP32-CAM (opsional, untuk `ENROLL_JPEG_QUALITY`) — tanya divisi IoT.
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
- `.gitignore` **tidak lagi** mengabaikan `docs/` (diperbaiki user 2 Des 2026; sempat kembali diabaikan setelah history ditulis ulang). `.agents/` masih diabaikan.
- **Kerja langkah yang sudah disepakati:** kalau user bilang "lanjutkan langkah N", langsung kerjakan dengan default aman tanpa banyak pertanyaan; sebutkan pilihan default di ringkasan.
- Jangan hapus `__init__.py`. File-file itu berisi re-export dan registry adapter.
