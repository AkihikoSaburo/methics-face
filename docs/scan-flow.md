# Alur Scan Absensi Wajah (Kontrak IoT, methics-face, Web Service)

Dokumen ini untuk **Divisi IoT**, **Divisi Software Engineering (Web Service)**, dan **Divisi Sistem Cerdas (methics-face)**. Isinya alur scan absensi yang baru dan format data antar ketiga pihak.

> Status: **draf usulan**, 7 Desember 2026. Bagian bertanda **[DISEPAKATI?]** masih menunggu konfirmasi tim terkait. `POST /scans` dan pengiriman hasil ke web service **sudah diimplementasikan** di methics-face (belum di-deploy); endpoint web service di Bagian 5–6 masih menunggu tim web service.
> Dokumen terkait: [`iot-system.md`](iot-system.md) (sistem IoT), [`web-service.md`](web-service.md) (API methics-face yang sudah ada), [`konfirmasi.md`](konfirmasi.md) (verifikasi QR).

---

## 1. Ringkasan

ESP32-CAM mengirim 4 foto **langsung ke methics-face**, tidak lagi lewat web service. methics-face langsung menjawab apakah foto **layak** (`accepted`) atau perlu **diambil ulang** (`retake`). Kalau layak, methics-face mengidentifikasi wajah di belakang layar lalu mengirim hasilnya ke web service. Web service yang memutuskan absensi (hadir, perlu QR, dan seterusnya), dan IoT mengambil hasil akhir itu dari web service.

**Yang berubah dari alur lama:**

| Dulu | Sekarang |
|---|---|
| ESP32-CAM kirim 4 foto ke `POST /api/v1/scans` (web service), lalu web service meneruskan ke methics-face | ESP32-CAM kirim 4 foto ke `POST /scans` **(methics-face)** |
| IoT menunggu satu response berisi hasil akhir (sampai 25 dtk) | IoT langsung dapat `accepted`/`retake` (±1 dtk), lalu **polling** hasil akhir ke web service |
| Web service menerima foto | Web service **tidak menerima foto**, hanya hasil identifikasi (JSON) dari methics-face |
| `class_id` dikirim oleh IoT | Tidak dikirim IoT; web service menentukan kelas dari `device_id` + `captured_at` **[DISEPAKATI?]** |
| `DEVICE_TOKEN` dikirim sebagai `Bearer` ke web service | `DEVICE_SECRET` (satu untuk semua perangkat) **hanya untuk tanda tangan HMAC**, tidak dikirim |

---

## 2. Alur

```
 ESP32-CAM                         methics-face                         Web service
 ─────────                         ────────────                         ───────────
 1. POST /scans (4 foto) ────────► 2. cek kualitas tiap foto
                                      (deteksi, ukuran, blur, pose,
                                       konsistensi orang)
   ◄──── retake + alasan ───────── foto tidak layak → selesai
   ◄──── accepted + scan_id ────── foto layak
                                   3. cari di database (beberapa ms),
                                      simpan hasil di outbox
                                   4. (latar belakang)
                                      POST /api/v1/face-results ────────► 5. simpan, tentukan:
                                      (kirim ulang kalau gagal)              hadir / perlu QR /
                                                                             tidak dikenali / ...
 6. GET /api/v1/scans/{scan_id} ────────────────────────────────────────► (pending dulu)
    tiap ±1 dtk                    ◄──────────────────────────────────── 7. hasil akhir
 8. tampilkan di layar (HADIR / QR / TIDAK DIKENALI / ...)
```

```mermaid
sequenceDiagram
    participant CAM as ESP32-CAM
    participant MF as methics-face
    participant WS as Web service
    CAM->>MF: POST /scans (1-4 foto, HMAC)
    alt foto tidak layak
        MF-->>CAM: 200 {status: retake, reason}
    else foto layak
        MF->>MF: identifikasi + simpan di outbox
        MF-->>CAM: 200 {status: accepted, scan_id}
        MF->>WS: POST /api/v1/face-results {scan_id, status, nim, ...} (latar belakang)
        WS-->>MF: 2xx
    end
    loop sampai ada hasil / batas waktu
        CAM->>WS: GET /api/v1/scans/{scan_id}
        WS-->>CAM: pending / hadir / perlu_qr / ...
    end
```

**Kenapa IoT polling, bukan web service yang POST ke IoT:** perangkat berada di WiFi kampus/hotspot (di belakang NAT), sehingga server di internet tidak bisa menghubungi ESP32 secara langsung. Perangkat yang harus memulai koneksi.

### Pembagian tugas

| Pihak | Tugas |
|---|---|
| **ESP32-CAM** | Ambil 4 foto VGA, tanda tangani request, kirim ke methics-face. `retake` → ambil ulang. `accepted` → polling hasil ke web service, teruskan ke DevKit lewat header stream |
| **DevKit** | Tampilkan preview, banner hasil, dan QR (tidak berubah dari `iot-system.md`) |
| **methics-face** | Autentikasi perangkat, cek kualitas foto, identifikasi, kirim hasil ke web service (dengan kirim ulang) |
| **Web service** | Terima hasil, tentukan kelas dan status absensi, buat token QR untuk `twin`/`ambiguous`, sediakan hasil untuk di-polling IoT |

---

## 3. Autentikasi perangkat ke methics-face

### Ringkasan kredensial

Prinsipnya: **pihak yang menerima request yang membuat kredensial**, karena pihak itu yang memverifikasinya.

| Kredensial | Dipakai oleh → ke | Dibuat oleh | Diserahkan ke |
|---|---|---|---|
| `DEVICE_SECRET` (satu untuk semua perangkat) | ESP32-CAM → methics-face (`POST /scans`) | methics-face (konfigurasi server) | Tim IoT |
| `METHICS_FACE_TOKEN` | methics-face → web service (`POST /api/v1/face-results`) | Web service | methics-face (konfigurasi server) |
| Token perangkat web service (`DEVICE_TOKEN` + HMAC, sudah ada) | IoT → web service (`GET /api/v1/scans/{scan_id}`, ping) | Web service | Tim IoT |
| Token API methics-face (sudah ada) | Web service → methics-face (`/register`, `/subjects`, ...) | methics-face | Web service |

Token QR untuk `twin`/`ambiguous` **bukan** kredensial perangkat: itu kode sekali pakai buatan web service untuk verifikasi mahasiswa lewat aplikasi.

### Secret perangkat

Untuk tahap prototipe, **semua perangkat memakai satu secret yang sama** (`DEVICE_SECRET`), dibuat oleh Divisi Sistem Cerdas dan disimpan di konfigurasi server methics-face. Formatnya 64 karakter heksadesimal huruf kecil (`openssl rand -hex 32`), diserahkan ke tim IoT lewat jalur pribadi. Belum ada pendaftaran perangkat: `device_id` hanya label yang diteruskan ke web service, tidak dicek ke daftar perangkat.

- Secret **tidak pernah dikirim** lewat jaringan saat scan. Perangkat hanya mengirim tanda tangan HMAC. Ini penting karena firmware saat ini memakai `setInsecure` (sertifikat server tidak diverifikasi), sehingga token yang dikirim apa adanya bisa disadap.
- Secret perangkat **hanya** bisa memanggil `POST /scans`. Tidak bisa dipakai untuk `/register`, `/identify`, `/subjects`, dan endpoint lain (yang tetap memakai token API milik web service).
- Konsekuensi satu secret bersama: kalau secret bocor, semua perangkat harus diganti secret-nya, dan perangkat mana pun bisa mengaku sebagai `device_id` lain. Untuk expo dengan sedikit perangkat, ini diterima. Secret per perangkat bisa ditambahkan nanti tanpa mengubah format tanda tangan.

**Di sisi perangkat:** secret sebaiknya disimpan di NVS (`Preferences`), tidak di-hardcode di kode yang masuk repo.

### Tanda tangan request

> **Diperbarui 7 Des 2026:** untuk liveness, `string_to_sign` sekarang memuat `distance_cm` dan `flash`. Format lama (tanpa dua baris itu) ditolak dengan `invalid_signature`. Contoh kode firmware dan data uji ada di [`panduan-iot-scan.md`](panduan-iot-scan.md).

Skemanya sama dengan yang sudah dipakai IoT untuk web service, dengan isi yang disesuaikan.

| Header | Isi |
|---|---|
| `X-Device-Id` | ID perangkat, mis. `ESP32-CAM-A1` (1–40 karakter: huruf/angka/titik/garis bawah/strip) |
| `X-Device-Timestamp` | Waktu Unix dalam **detik** (dari NTP) |
| `X-Device-Signature` | `hex(HMAC-SHA256(DEVICE_SECRET, string_to_sign))`, huruf kecil |

```
string_to_sign = timestamp + "\n" + device_id + "\n" + captured_at + "\n" +
                 distance_cm + "\n" + flash + "\n" + frames_sha256
frames_sha256  = hex(SHA-256(byte foto ke-1 || byte foto ke-2 || ...)), huruf kecil, urut sesuai urutan field `image`
```

Contoh: `1796457662\nESP32-CAM-A1\n2026-12-05T08:01:02Z\n28.4\n0101\n9f2c...e1`

**Kunci HMAC adalah string secret apa adanya** (64 karakter ASCII), **bukan** hasil decode hex-nya. `captured_at`, `distance_cm`, dan `flash` di `string_to_sign` harus sama persis (byte per byte) dengan nilai field yang dikirim. Bila `distance_cm` kosong, barisnya tetap ada sebagai string kosong (dua `\n` berurutan). Contoh di ESP32 (mbedtls):

```cpp
mbedtls_md_hmac_starts(&ctx, (const uint8_t*)secret.c_str(), secret.length());
mbedtls_md_hmac_update(&ctx, (const uint8_t*)msg.c_str(), msg.length());
```

methics-face menolak request bila:
- tanda tangan salah,
- selisih `X-Device-Timestamp` dengan jam server lebih dari **5 menit** (jam perangkat harus sinkron NTP),
- tanda tangan yang sama sudah pernah dipakai (mencegah request lama dikirim ulang).

---

## 4. `POST /scans` (ESP32-CAM ke methics-face)

### Request

`multipart/form-data`, header autentikasi seperti di Bagian 3.

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `captured_at` | string | ya | Waktu foto diambil, RFC 3339 UTC, mis. `2026-12-05T08:01:02Z` |
| `distance_cm` | string | ya* | Jarak HC-SR04 saat foto diambil dalam cm, mis. `28.4` (angka, maks. 2 desimal). *Kirim `""` bila pembacaan gagal |
| `flash` | string | ya | Satu `0`/`1` per foto, urut sesuai `image` (`0` = tanpa flash, `1` = dengan flash), mis. `0101`. Panjangnya harus sama dengan jumlah `image` |
| `image` | file JPEG | ya, 1–4 kali | Foto absensi. Disarankan **VGA 640x480**, maksimal **300 KB per foto** |

Tidak ada `device_id` di body (sudah di header) dan tidak ada `class_id`.

### Response: selalu HTTP 200 untuk hasil cek kualitas

Foto layak:
```json
{
  "status": "accepted",
  "scan_id": "4f0c9a1e-7b2d-4c55-9d1e-2a8f3b6c7d90",
  "frames_used": 3
}
```

Foto perlu diambil ulang:
```json
{
  "status": "retake",
  "reason": "blurry",
  "message": "Foto buram, tahan posisi"
}
```

| Field | Arti |
|---|---|
| `status` | `accepted` atau `retake` |
| `scan_id` | (`accepted`) ID scan (UUID). Dipakai IoT untuk polling hasil ke web service |
| `frames_used` | (`accepted`) Jumlah foto yang dipakai untuk identifikasi (1–2: foto terbaik yang lolos cek kualitas) |
| `reason` | (`retake`) Kode alasan, lihat tabel di bawah |
| `message` | (`retake`) Teks pendek siap tampil di layar (±30 karakter) |

### Kapan `accepted`, kapan `retake`

Setiap foto diperiksa: ada wajah utama, wajah cukup besar, tidak buram, dan tidak terlalu menoleh/menunduk. Foto yang gagal dilewati. Pengenalan wajah hanya dijalankan pada **maksimal 2 foto terbaik** yang lolos (peringkat: skor deteksi × ketajaman), karena keempat foto diambil beruntun dan hampir identik. Hasilnya `accepted` bila **minimal 1 foto lolos** dan, kalau 2 foto dipakai, keduanya berisi **orang yang sama** (identifikasi memakai rata-rata embedding foto yang dipakai). Selain itu `retake`. Alasannya diambil dari foto yang **paling mendekati lolos**, dengan urutan pemeriksaan `invalid_image` → `no_face` → `multiple_faces` → `too_far` → `blurry` → `bad_pose`. Contoh: 3 foto tanpa wajah + 1 foto buram menghasilkan `blurry`.

| `reason` | Penyebab | `message` (usulan) |
|---|---|---|
| `invalid_image` | File bukan JPEG atau rusak | `Gagal membaca foto, coba lagi` |
| `no_face` | Tidak ada wajah di semua foto | `Wajah tidak terlihat` |
| `multiple_faces` | Ada 2 wajah sama dominan | `Satu orang saja di depan kamera` |
| `too_far` | Wajah terlalu kecil (terlalu jauh) | `Mendekat ke kamera` |
| `blurry` | Semua wajah buram | `Foto buram, tahan posisi` |
| `bad_pose` | Kepala terlalu menoleh/menunduk | `Hadap lurus ke kamera` |
| `inconsistent_identity` | 2 foto terbaik berisi orang berbeda | `Satu orang saja di depan kamera` |

> Ambang kualitas (ukuran minimal wajah, ketajaman, sudut kepala) masih akan **dikalibrasi** dengan foto asli ESP32-CAM (OV3660 + flash). Belum ada cek kecerahan tersendiri: foto yang terlalu gelap/terang biasanya muncul sebagai `no_face` atau `blurry`.

Saran perilaku IoT saat `retake`: tampilkan `message`, jeda ±2 dtk, ambil ulang. Maksimal 3 percobaan, sama dengan perilaku sekarang di `iot-system.md`.

### Error

| HTTP | `detail` | Penyebab | Tindakan IoT |
|---|---|---|---|
| 400 | (pesan) | Tidak ada foto, lebih dari 4 foto, `captured_at`/`distance_cm` salah format, `flash` tidak sesuai jumlah foto | Perbaiki firmware |
| 422 | (daftar field) | Field wajib (`captured_at`, `flash`, `image`) tidak dikirim | Perbaiki firmware |
| 401 | `invalid_signature` / `timestamp_out_of_range` / `replayed_request` | Tanda tangan salah atau header `X-Device-*` tidak ada, jam perangkat tidak sinkron, atau request dikirim ulang persis sama | Cek secret dan NTP. Kirim ulang dengan timestamp baru |
| 413 | `file_too_large` | Foto melebihi batas | Turunkan resolusi/kualitas JPEG |
| 503 | `service_unavailable` | Model belum siap atau database bermasalah | Tampilkan "Layanan wajah tidak aktif", coba lagi beberapa detik kemudian (dengan timestamp baru) |
| 503 | `device_auth_not_configured` | `DEVICE_SECRET` belum diisi di server | Hubungi Divisi Sistem Cerdas |

Target waktu response: **±1 detik** untuk 4 foto VGA di server (belum termasuk upload lewat WiFi).

---

## 5. `POST /api/v1/face-results` (methics-face ke web service)

Endpoint ini **disediakan oleh web service**. Nama dan path hanya usulan **[DISEPAKATI?]**.

### Request

```http
POST {FACE_RESULTS_URL}
Authorization: Bearer <METHICS_FACE_TOKEN>
Content-Type: application/json
```

```json
{
  "scan_id": "4f0c9a1e-7b2d-4c55-9d1e-2a8f3b6c7d90",
  "device_id": "ESP32-CAM-A1",
  "captured_at": "2026-12-05T08:01:02Z",
  "status": "twin",
  "nim": "D121211001",
  "similarity": 0.74,
  "candidates": [
    {"nim": "D121211001", "similarity": 0.74},
    {"nim": "D121211002", "similarity": 0.72}
  ],
  "needs_secondary_verification": true,
  "model_id": "face_recognition/arcface_r50_fp16.onnx",
  "frames_used": 3
}
```

| Field | Arti |
|---|---|
| `scan_id` | ID unik scan. **Kunci idempotensi**: scan yang sama bisa terkirim lebih dari sekali |
| `device_id` | Perangkat yang memotret. Dipakai web service untuk menentukan ruangan/kelas |
| `captured_at` | Waktu foto diambil (dari perangkat). **Pakai ini**, bukan waktu terima, untuk menentukan kelas dan keterlambatan |
| `status` | `match`, `twin`, `ambiguous`, atau `no_match` (arti sama dengan `/identify`, lihat `web-service.md` Bagian 4) |
| `nim` | `match`/`twin`: NIM teridentifikasi; selain itu `null` |
| `similarity` | Skor kemiripan terbaik (0–1) |
| `candidates` | `twin`: seluruh grup kembar; `ambiguous`: NIM dengan skor berdekatan; selain itu `[]` |
| `needs_secondary_verification` | `true` untuk `twin` dan `ambiguous` (perlu verifikasi QR) |
| `model_id` | Model pengenal yang dipakai |
| `frames_used` | Jumlah foto yang dipakai |

Semua status dikirim, **termasuk `no_match`**, supaya IoT bisa menampilkan "tidak dikenali". Scan yang `retake` **tidak** dikirim (tidak ada `scan_id`).

`twin` dan `ambiguous` sama-sama berarti **jangan langsung catat absensi**; lakukan verifikasi QR (alur QR di `konfirmasi.md` Bagian 4).

### Response yang diharapkan dari web service

| Response | Arti bagi methics-face |
|---|---|
| `2xx` | Diterima, selesai |
| `409` | `scan_id` sudah pernah diterima. Dianggap selesai |
| `4xx` lain | Ditolak permanen (data salah). Tidak dikirim ulang, dicatat di log methics-face |
| `5xx`, timeout (5 dtk), atau koneksi gagal | Dikirim ulang nanti |

Permintaan untuk web service:
1. **Balas cepat** (di bawah 5 dtk): simpan dulu, proses berat belakangan.
2. **Wajib cek `scan_id`**: kalau sudah ada, jangan catat ulang; balas `2xx` atau `409`.
3. **Kiriman bisa terlambat** kalau web service sempat down (lihat di bawah). Tentukan sendiri apakah scan yang terlambat masih berlaku, berdasarkan `captured_at`.

### Pengiriman ulang

Hasil disimpan dulu di database methics-face sebelum dikirim, sehingga tidak hilang walau web service atau methics-face sempat mati. Jeda pengiriman ulang bertahap: 2 dtk, 10 dtk, 30 dtk, 2 mnt, 5 mnt, lalu tiap 10 mnt, sampai maksimal **24 jam** setelah scan. Setelah itu dihentikan dan dicatat sebagai gagal **[DISEPAKATI?]**.

### Autentikasi methics-face ke web service

Token tetap `METHICS_FACE_TOKEN` dibuat oleh web service dan disimpan di konfigurasi methics-face sebagai `FACE_RESULTS_TOKEN` (`Authorization: Bearer ...`). URL lengkap endpoint disimpan sebagai `FACE_RESULTS_URL`; selama kosong, hasil tetap disimpan di outbox tetapi tidak dikirim. Karena ini komunikasi server ke server lewat HTTPS dengan sertifikat yang diverifikasi, token bearer sudah cukup.

---

## 6. `GET /api/v1/scans/{scan_id}` (IoT ke web service)

Endpoint ini **disediakan oleh web service**; bagian ini hanya usulan agar IoT dan web service sepakat **[DISEPAKATI?]**. Autentikasi memakai skema perangkat yang sudah ada antara IoT dan web service.

```json
{ "state": "pending" }
```
```json
{ "state": "hadir", "name": "Budi Santoso", "nim": "D121211001", "message": "Absen tercatat" }
```
```json
{ "state": "perlu_qr", "qr": "methics://verify?token=8f3k...", "expires_at": "2026-12-05T08:02:05Z" }
```

| `state` (usulan) | Asal | Tampilan IoT (`iot-system.md` Bagian 6) |
|---|---|---|
| `pending` | Hasil methics-face belum sampai | Tetap "Memverifikasi..." |
| `hadir` | `match`, lolos aturan kelas | Banner HADIR + nama + NIM |
| `perlu_qr` | `twin` atau `ambiguous` | Layar QR |
| `tidak_dikenali` | `no_match` | Banner TIDAK DIKENALI |
| `sudah_absen`, `bukan_jadwal`, `bukan_peserta_kelas`, ... | `match`, tapi ditolak aturan web service | Banner sesuai pesan dari web service |

Saran polling: tiap **1 dtk**, maksimal **20 dtk**. Bila masih `pending`, tampilkan "Hasil belum tersedia" lalu kembali ke preview. Absensi **tetap bisa tercatat** belakangan, karena methics-face terus mengirim ulang.

Setelah QR dipindai di HP, layar perlu tahu hasil akhirnya. Usulan: IoT melanjutkan polling scan yang sama sampai `state` berubah dari `perlu_qr` menjadi `hadir` atau kedaluwarsa. Kontrak lengkap (sesi verifikasi, daftar `state`, endpoint aplikasi, tampilan IoT): [`verifikasi-qr.md`](verifikasi-qr.md).

---

## 7. Checklist perubahan per tim

**IoT**
- [ ] Ganti tujuan scan dari `POST /api/v1/scans` (web service) ke `POST /scans` (methics-face)
- [ ] Tanda tangan baru (Bagian 3) dengan `DEVICE_SECRET` dan header `X-Device-Id`, tanpa `Authorization: Bearer`; hapus `class_id` dan `liveness_passed` dari request
- [ ] Simpan secret di NVS (bukan hardcode di kode yang masuk repo)
- [ ] Tangani `retake` (tampilkan `message`, ambil ulang)
- [ ] Setelah `accepted`: polling `GET /api/v1/scans/{scan_id}` ke web service, teruskan hasil ke DevKit
- [ ] Kirimkan 5–10 contoh foto asli untuk kalibrasi ambang kualitas dan pengenalan

**Web service**
- [ ] Sediakan `POST /api/v1/face-results` (Bagian 5) dan token `METHICS_FACE_TOKEN`
- [ ] Idempotensi berdasarkan `scan_id`
- [ ] Tentukan kelas dari `device_id` + `captured_at`
- [ ] Sediakan `GET /api/v1/scans/{scan_id}` untuk IoT (Bagian 6), termasuk token QR untuk `twin`/`ambiguous`

**methics-face**
- [x] `POST /scans`: autentikasi HMAC, cek kualitas multi-foto, `accepted`/`retake`
- [x] Identifikasi + pengiriman ke web service di latar belakang dengan pengiriman ulang
- [ ] Deploy ke VPS, isi `DEVICE_SECRET`, `FACE_RESULTS_URL`, `FACE_RESULTS_TOKEN`
- [ ] Kalibrasi ambang kualitas dengan foto asli ESP32-CAM

---

## 8. Yang masih perlu disepakati

| # | Pertanyaan | Pihak |
|---|---|---|
| 1 | Path, format, dan token `POST /api/v1/face-results` | Web service |
| 2 | Apa sebenarnya `class_id`, dan apakah bisa diturunkan dari `device_id` + `captured_at` | Web service |
| 3 | Format `GET /api/v1/scans/{scan_id}` dan daftar `state` | Web service + IoT |
| 4 | Batas pengiriman ulang 24 jam, dan apakah scan yang terlambat masih dianggap sah | Web service |
| 5 | Format isi QR dan masa berlakunya | Web service + IoT |
| 6 | Yang melakukan polling: ESP32-CAM (punya `scan_id`) atau DevKit | IoT |
| 7 | Liveness (jarak + flash) sudah ada dalam mode catat (hanya log, tidak menolak). Kapan mulai menolak, dan dengan `retake` atau QR | Semua |
| 8 | Secret per perangkat + API pendaftaran perangkat (ditunda; sekarang satu `DEVICE_SECRET` bersama) | Sistem Cerdas + IoT |
