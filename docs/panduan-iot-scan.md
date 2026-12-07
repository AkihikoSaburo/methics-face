# Panduan Integrasi ESP32-CAM ke methics-face (Scan Absensi + Liveness)

Untuk: **Divisi IoT**. Dari: **Divisi Sistem Cerdas (methics-face)**. Tanggal: 7 Desember 2026.

Dokumen ini menjelaskan apa yang perlu diubah di firmware supaya ESP32-CAM mengirim foto absensi **langsung ke methics-face**, termasuk dua pemeriksaan **liveness** (anti wajah di layar HP): **jarak ultrasonik** dan **pasangan foto tanpa/dengan flash**. Kontrak lengkap tiga pihak (IoT, methics-face, web service) ada di [`scan-flow.md`](scan-flow.md).

> **Status server (8 Des 2026):** `POST /scans` di methics-face sudah menerima field `distance_cm` dan `flash` serta memakai format tanda tangan di dokumen ini (data uji Bagian 4 sudah lolos di server). Cek flash sudah berjalan dalam **tahap 1 (mode catat)**: hasilnya hanya dicatat di log server dan **tidak menolak siapa pun** (lihat Bagian 6). Pengenalan wajah sudah memakai foto tanpa flash (`0`). **Cek jarak sementara dimatikan** karena perangkat belum punya casing (lihat 6.1); `distance_cm` boleh dikirim `""` untuk sekarang.

---

## 1. Ringkasan perubahan firmware

| Sekarang (`iot-system.md`) | Baru |
|---|---|
| Scan dikirim ke web service `POST /api/v1/scans` | Scan dikirim ke **methics-face** `POST https://api.algorithmics.web.id/scans` |
| `Authorization: Bearer <DEVICE_TOKEN>` | **Tidak ada** header `Authorization`. Hanya tanda tangan HMAC dengan `DEVICE_SECRET` (secret tidak pernah dikirim) |
| Field `device_id`, `class_id`, `liveness_passed` di body | `device_id` pindah ke header `X-Device-Id`; `class_id` dan `liveness_passed` **dihapus** |
| Flash menyala untuk keempat foto | Foto **bergantian tanpa/dengan flash** (`0101`), exposure dikunci |
| Tidak ada data jarak | Kirim **`distance_cm`** dari HC-SR04 saat foto diambil |
| Menunggu hasil akhir sampai 25 dtk | Jawaban `accepted`/`retake` ±1 dtk, lalu **polling** hasil akhir ke web service |

Komunikasi DevKit ↔ web service (ping, QR) dan DevKit ↔ ESP32-CAM (preview) **tidak berubah**.

---

## 2. Alur baru

```
 ESP32-CAM                          methics-face                        Web service
 1. ambil 4 foto VGA (0101 flash)
    + distance_cm
 2. POST /scans (HMAC) ───────────► cek tanda tangan, kualitas foto,
                                    liveness, identifikasi
   ◄──── retake + message ───────── foto tidak layak → ambil ulang
   ◄──── accepted + scan_id ─────── layak; hasil dikirim ke web service ──►
 3. GET /api/v1/scans/{scan_id} ──────────────────────────────────────────► hasil akhir
    tiap ±1 dtk, maks 20 dtk      ◄──────────────────────────────────────── (hadir / QR / ...)
 4. teruskan hasil ke DevKit (header stream X-Name / X-Nim / X-Msg)
```

Polling `GET /api/v1/scans/{scan_id}` adalah endpoint **web service** (format masih disepakati dengan tim web service, `scan-flow.md` Bagian 6), memakai autentikasi perangkat yang sudah ada antara IoT dan web service.

---

## 3. Kredensial: `DEVICE_SECRET`

- Satu secret untuk **semua** ESP32-CAM, 64 karakter heksadesimal huruf kecil.
- **Dikirim terpisah** oleh Divisi Sistem Cerdas lewat pesan pribadi. **Tidak** ditulis di dokumen ini, **tidak** boleh masuk repo / grup / screenshot.
- Simpan di **NVS** (`Preferences`), bukan di kode. Contoh mode setup lewat serial:

```cpp
#include <Preferences.h>
Preferences prefs;

// Perintah serial: "SECRET <64 hex>"  dan  "DEVICEID ESP32-CAM-A1"
void handleSerialSetup(const String& line) {
  prefs.begin("methics", false);
  if (line.startsWith("SECRET ")) prefs.putString("dev_secret", line.substring(7));
  if (line.startsWith("DEVICEID ")) prefs.putString("dev_id", line.substring(9));
  prefs.end();
}

String loadSecret() {
  prefs.begin("methics", true);
  String s = prefs.getString("dev_secret", "");
  prefs.end();
  return s;
}
```

- Secret **hanya** untuk `POST /scans` ke methics-face. Token web service (`DEVICE_TOKEN`) tetap dipakai untuk endpoint web service.

---

## 4. Request `POST /scans`

```
POST https://api.algorithmics.web.id/scans
Content-Type: multipart/form-data; boundary=...
X-Device-Id: ESP32-CAM-A1
X-Device-Timestamp: 1796457662
X-Device-Signature: 4bca4635...73f1
```

### Field multipart

| Field | Wajib | Isi |
|---|---|---|
| `captured_at` | ya | Waktu foto **pertama** diambil, RFC 3339 UTC dari NTP, mis. `2026-12-05T08:01:02Z` |
| `distance_cm` | ya* | Jarak HC-SR04 saat foto diambil, satu angka desimal, mis. `28.4`. *Kirim string kosong `""` bila pembacaan gagal (timeout/di luar jangkauan); scan tetap diproses tanpa cek jarak |
| `flash` | ya | Satu karakter per foto, urut sesuai urutan `image`: `0` = tanpa flash, `1` = dengan flash. Normalnya `0101` |
| `image` | ya, 4× | Foto JPEG **VGA 640×480**, maks **300 KB** per foto. Nama file bebas (`frame-1.jpg` ... `frame-4.jpg`) |

Kirim field teks **sebelum** bagian `image`. Panjang `flash` harus sama dengan jumlah `image`.

### Header

| Header | Isi |
|---|---|
| `X-Device-Id` | ID perangkat, 1–40 karakter `A-Z a-z 0-9 . _ -`, mis. `ESP32-CAM-A1` |
| `X-Device-Timestamp` | Waktu Unix **detik** saat request dibuat (NTP). Selisih dengan jam server maks **±5 menit** |
| `X-Device-Signature` | `hex(HMAC-SHA256(DEVICE_SECRET, string_to_sign))`, huruf kecil |

### Tanda tangan

```
string_to_sign = timestamp   + "\n" +
                 device_id   + "\n" +
                 captured_at + "\n" +
                 distance_cm + "\n" +
                 flash       + "\n" +
                 frames_sha256

frames_sha256 = hex(SHA-256(foto1 || foto2 || foto3 || foto4))   // byte JPEG digabung sesuai urutan upload, huruf kecil
```

Aturan penting:
- **Kunci HMAC = string secret apa adanya** (64 karakter ASCII). **Jangan** di-decode dari hex ke 32 byte.
- `captured_at`, `distance_cm`, dan `flash` di `string_to_sign` harus **sama persis byte per byte** dengan nilai field yang dikirim (termasuk `""` untuk `distance_cm` kosong, sehingga ada dua `\n` berurutan).
- Tanda tangan yang sama **hanya diterima sekali**. Kalau request perlu dikirim ulang (mis. koneksi putus), buat **timestamp baru** dan tanda tangan baru; `captured_at` dan foto tetap sama.

### Contoh kode (Arduino / mbedtls)

Memakai API `mbedtls_md` supaya sama di arduino-esp32 v2 dan v3.

```cpp
#include "mbedtls/md.h"

static String toHex(const uint8_t* b, size_t n) {
  static const char* h = "0123456789abcdef";
  String s; s.reserve(n * 2);
  for (size_t i = 0; i < n; i++) { s += h[b[i] >> 4]; s += h[b[i] & 0x0f]; }
  return s;
}

// SHA-256 dari semua frame, digabung sesuai urutan upload
String framesSha256(camera_fb_t* fbs[], int n) {
  uint8_t out[32];
  mbedtls_md_context_t ctx; mbedtls_md_init(&ctx);
  mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 0);
  mbedtls_md_starts(&ctx);
  for (int i = 0; i < n; i++) mbedtls_md_update(&ctx, fbs[i]->buf, fbs[i]->len);
  mbedtls_md_finish(&ctx, out);
  mbedtls_md_free(&ctx);
  return toHex(out, 32);
}

String hmacSha256Hex(const String& key, const String& msg) {
  uint8_t out[32];
  mbedtls_md_context_t ctx; mbedtls_md_init(&ctx);
  mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 1);
  mbedtls_md_hmac_starts(&ctx, (const uint8_t*)key.c_str(), key.length());  // key = string hex apa adanya
  mbedtls_md_hmac_update(&ctx, (const uint8_t*)msg.c_str(), msg.length());
  mbedtls_md_hmac_finish(&ctx, out);
  mbedtls_md_free(&ctx);
  return toHex(out, 32);
}

// Pemakaian:
// String msg = String(ts) + "\n" + deviceId + "\n" + capturedAt + "\n" +
//              distanceStr + "\n" + flashStr + "\n" + framesSha256(fbs, 4);
// String sig = hmacSha256Hex(loadSecret(), msg);
```

### Data uji (untuk memastikan implementasi benar)

Pakai secret **contoh** ini (bukan secret asli):

| | Nilai |
|---|---|
| secret | `0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef` |
| timestamp | `1796457662` |
| device_id | `ESP32-CAM-A1` |
| captured_at | `2026-12-05T08:01:02Z` |
| distance_cm | `28.4` |
| flash | `0101` |
| isi 4 "foto" | byte ASCII `frame-1`, `frame-2`, `frame-3`, `frame-4` |
| **frames_sha256** | `86ed9b6c6a5d1fcf3265ad237e8ea4af9f35c5c6b05df8f1ce6eeda8271d6dfb` |
| **signature** | `4bca46357e35834e629ec16782a2c5203aa2657393e32fe2198ab9c8519a73f1` |

Kalau firmware menghasilkan dua nilai terakhir yang sama persis, implementasi HMAC sudah benar.

---

## 5. Response

### HTTP 200: hasil cek foto

```json
{ "status": "accepted", "scan_id": "4f0c9a1e-7b2d-4c55-9d1e-2a8f3b6c7d90", "frames_used": 2 }
```
```json
{ "status": "retake", "reason": "blurry", "message": "Foto buram, tahan posisi" }
```

- `accepted`: tampilkan "Memverifikasi...", lalu polling hasil akhir ke web service memakai `scan_id`.
- `retake`: tampilkan **`message` apa adanya** di area teks (±30 karakter), jeda ±2 dtk, ambil ulang. Maksimal 3 percobaan.
- **Jangan hardcode daftar `reason`.** Saat ini: `invalid_image`, `no_face`, `multiple_faces`, `too_far`, `blurry`, `bad_pose`, `inconsistent_identity`. Nanti bisa bertambah (mis. `liveness_failed`); firmware cukup menampilkan `message`.

### Error

| HTTP | `detail` | Arti | Tindakan |
|---|---|---|---|
| 400 | (pesan) | Field salah format, jumlah foto salah, `flash` tidak sesuai jumlah foto | Perbaiki firmware |
| 422 | (daftar field) | Field wajib (`captured_at`, `flash`, `image`) tidak dikirim | Perbaiki firmware |
| 401 | `invalid_signature` | Tanda tangan salah atau header `X-Device-*` tidak ada | Cek secret dan `string_to_sign` (pakai data uji Bagian 4) |
| 401 | `timestamp_out_of_range` | Jam perangkat beda > 5 menit dari server | Sinkronkan NTP, kirim ulang dengan timestamp baru |
| 401 | `replayed_request` | Tanda tangan yang sama dikirim dua kali | Kirim ulang dengan timestamp baru |
| 403 | `unknown_device` | `device_id` tidak ada di daftar perangkat server (hanya bila daftar diisi) | Minta Divisi Sistem Cerdas mendaftarkan `device_id` |
| 413 | `file_too_large` | Foto > 300 KB | Naikkan angka `jpeg_quality` (= kualitas lebih rendah) |
| 503 | `service_unavailable` / `device_auth_not_configured` | Server belum siap / secret belum diisi di server | Tampilkan "Layanan wajah tidak aktif", coba lagi beberapa detik kemudian |

Timeout klien yang disarankan untuk `/scans`: **10 detik** (server ±1 dtk + upload 4 foto lewat WiFi yang lemah).

### Ping ke server: `POST /devices/ping`

Untuk mengecek bahwa perangkat bisa menjangkau methics-face, secret-nya benar, dan jamnya sinkron, misalnya saat boot setelah NTP atau secara berkala. Server menyimpan waktu ping terakhir (`last_seen`) per perangkat.

```
POST https://api.algorithmics.web.id/devices/ping
X-Device-Id:        ESP32-CAM-A1
X-Device-Timestamp: 1796457662
X-Device-Signature: hex(HMAC-SHA256(DEVICE_SECRET, string_to_sign))

string_to_sign = timestamp + "\n" + device_id + "\n" + "ping"
```

Tanpa body. Header dan aturan sama seperti `/scans` (kunci = string secret apa adanya, toleransi jam ±5 menit, tanda tangan tidak boleh dipakai dua kali). Bedanya hanya `string_to_sign`, yang diakhiri teks tetap `ping`.

Data uji: secret, timestamp, dan device_id sama dengan data uji Bagian 4 → signature `7da620a76821f72804c63ac97f0888d202911ca3e1032a879a38839e7c467923`.

**200 OK:**
```json
{
  "status": "ok",
  "device_id": "ESP32-CAM-A1",
  "last_seen": "2026-12-08T10:15:30Z",
  "message": "Perangkat berhasil terhubung dan status aktif."
}
```
`last_seen` adalah jam server (UTC); bisa dipakai untuk mengecek jam perangkat.

**Error** (format `{"error": {"code", "message"}}`):

| HTTP | `code` | Arti |
|---|---|---|
| 401 | `invalid_signature` | Tanda tangan salah atau header `X-Device-*` tidak ada |
| 401 | `timestamp_out_of_range` | Jam perangkat beda > 5 menit dari server |
| 401 | `replayed_request` | Tanda tangan yang sama dikirim dua kali |
| 401 | `device_auth_not_configured` | `DEVICE_SECRET` belum diisi di server |
| 403 | `unknown_device` | `device_id` tidak ada di daftar perangkat server (hanya bila daftar diisi) |
| 500 | `database_error` | Gagal menyimpan `last_seen` |

Contoh:
```json
{ "error": { "code": "unknown_device", "message": "Perangkat tidak terdaftar." } }
```

Catatan: format error ping (`error.code`) berbeda dari `/scans` (`detail`).

---

## 6. Liveness (anti wajah di layar HP)

Ancaman yang ingin dicegah: orang lain menyodorkan **HP berisi foto/video wajah** mahasiswa untuk titip absen. Kami memakai dua pemeriksaan yang memanfaatkan hardware yang sudah ada. Keduanya dihitung di **server**; tugas firmware adalah **mengambil data dengan benar**.

### 6.1 Jarak ultrasonik vs ukuran wajah

> **Status (8 Des 2026): dimatikan sementara.** Perangkat belum punya casing, jadi wajah sulit diposisikan tepat di depan sensor ultrasonik. Firmware boleh mengirim `distance_cm` = `""` (tetap ikut tanda tangan sebagai baris kosong). Kalau angka jarak tetap dikirim, server hanya mencatatnya. Cek ini diaktifkan lagi setelah casing jadi dan kamera + HC-SR04 terpasang sejajar.

**Prinsip.** Kamera fokus tetap, jadi ukuran wajah di foto berbanding terbalik dengan jarak. Jarak antar mata orang dewasa hampir sama (±6–7 cm). Di 30 cm, wajah asli menghasilkan jarak antar mata sekitar ±100 px di foto VGA. Wajah di layar HP **jauh lebih kecil dari wajah asli**, jadi di 30 cm hanya ±30–50 px. Supaya terlihat sebesar wajah asli, HP harus didekatkan ke ±10–15 cm, dan ultrasonik akan membaca jarak sedekat itu. Server membandingkan ukuran wajah di foto dengan `distance_cm`; kalau tidak cocok, kemungkinan besar bukan wajah asli.

**Yang perlu dilakukan firmware:**
1. **Waktu pengukuran:** `distance_cm` harus mewakili jarak **saat foto diambil**, bukan saat trigger awal. Ambil ±5 pembacaan HC-SR04 selama/tepat sebelum burst foto (rentang ≤ 300 ms), kirim **median**-nya. Abaikan pembacaan timeout.
2. **Sensor ada di DevKit, kamera di ESP32-CAM.** Nilai jarak harus sampai ke ESP32-CAM sebelum request ditandatangani (mis. DevKit mengirim jarak terbaru ke CAM saat memicu capture). Mohon kabari mekanisme yang dipilih.
3. **Posisi fisik:** HC-SR04 dan lensa kamera menghadap arah yang sama, sedekat mungkin, di bidang yang sama. Ukur dan laporkan selisih posisinya (cm, maju/mundur dan samping) karena dipakai di kalibrasi. Setelah dikalibrasi, **posisi jangan diubah**.
4. Kirim satu angka desimal (`28.4`). Di luar 5–100 cm atau gagal baca: kirim `""`.

**Kelemahan yang diketahui:** tablet/laptop yang menampilkan wajah seukuran asli, atau foto cetak seukuran wajah, bisa lolos pemeriksaan ini. Pemeriksaan flash (6.2) menutup sebagian celah itu.

### 6.2 Pasangan foto tanpa flash dan dengan flash

**Prinsip.** Wajah asli memantulkan cahaya flash secara merata (difus): wajah jadi jelas lebih terang dan muncul bayangan di sekitar hidung/pipi. Layar HP **memancarkan cahaya sendiri** di balik kaca: isi layar hampir tidak bertambah terang, dan flash hanya membuat **titik silau** tajam di kaca. Server membandingkan foto tanpa flash dan dengan flash yang berurutan.

**Urutan burst: `0101`** (tanpa, dengan, tanpa, dengan). Bergantian supaya setiap pasangan berdekatan waktunya (gerakan kecil tidak mengganggu perbandingan).

**Syarat yang wajib dipenuhi firmware:**
1. **Kunci exposure, gain, dan white balance selama burst.** Kalau kamera menyesuaikan otomatis, foto dengan flash akan digelapkan kembali dan perbedaannya hilang. Urutan yang disarankan (esp32-camera `sensor_t`):
   ```cpp
   sensor_t* s = esp_camera_sensor_get();
   // 1. Biarkan auto aktif saat flash MATI sampai exposure stabil (ambil & buang beberapa frame).
   // 2. Kunci nilai saat ini:
   s->set_exposure_ctrl(s, 0);   // AEC off
   s->set_gain_ctrl(s, 0);       // AGC off
   s->set_whitebal(s, 0);        // AWB off
   // 3. Ambil burst 0101.
   // 4. Kembalikan ke auto setelah selesai:
   s->set_exposure_ctrl(s, 1); s->set_gain_ctrl(s, 1); s->set_whitebal(s, 1);
   ```
   **Perlu dicek di OV3660:** apakah mematikan AEC/AGC mempertahankan nilai terakhir, atau mereset ke nilai default. Kalau mereset, set nilai manual (`set_aec_value`, `set_agc_gain`) dari hasil pembacaan/eksperimen. Mohon laporkan hasilnya.
2. **Buang frame basi setelah mengubah flash.** Driver kamera menyimpan frame di buffer; frame pertama setelah LED dinyalakan/dimatikan bisa saja terekspos **sebelum** perubahan. Setelah toggle flash, buang 1 frame (atau pakai `CAMERA_GRAB_LATEST` dan beri jeda ±1 periode frame) sebelum mengambil frame yang dikirim.
3. **Kecerahan flash tetap.** Pakai duty PWM (LEDC, GPIO4) yang **sama** setiap scan. Jangan 100% kalau wajah di 30 cm jadi putih terbakar (overexposed); mulai dari ±30–50% lalu disesuaikan saat kalibrasi. Catat nilai duty yang dipakai.
4. **Burst cepat.** Keempat foto sebaiknya selesai ≤ 1 dtik supaya orangnya tidak banyak bergerak.
5. GPIO4 juga dipakai jalur data kartu SD (mode 4-bit). Kalau memakai SD, gunakan mode 1-bit.

**Foto mana yang dipakai untuk pengenalan wajah?** Server memprioritaskan foto **tanpa flash** (`0`), karena foto pendaftaran diambil tanpa flash. Foto dengan flash dipakai untuk cek liveness, dan baru dipakai untuk pengenalan kalau foto tanpa flash terlalu gelap/buram.

**Kelemahan yang diketahui:** pencahayaan ruangan yang sangat terang mengecilkan efek flash. Foto cetak memantulkan flash mirip kulit, tetapi foto cetak kecil gagal di pemeriksaan jarak (6.1).

### 6.3 Tahapan penerapan

1. **Tahap 1, mode catat (expo awal, sudah berjalan):** server menghitung skor liveness dan mencatatnya di log server, **tanpa menolak**. Skor belum diteruskan ke web service. Tujuannya mengumpulkan data dan menghindari mahasiswa asli tertolak.
2. **Tahap 2, mode tegas (setelah kalibrasi):** scan yang gagal liveness ditolak (`retake` dengan `reason: liveness_failed`) atau diarahkan ke verifikasi QR. Mana yang dipakai masih diputuskan bersama web service. Firmware tidak perlu perubahan khusus selama selalu menampilkan `message` (Bagian 5).

---

## 7. Data kalibrasi yang kami butuhkan

Ambang liveness dan kualitas harus dikalibrasi dengan **kamera dan lokasi asli**. Mohon kirim (Google Drive / zip), satu folder per sesi, berisi JPEG asli (bukan screenshot) dan satu file catatan (`.csv`/`.json`) per scan: `distance_cm`, `flash`, nilai duty flash, kondisi cahaya.

| Set | Isi | Jumlah |
|---|---|---|
| A. Sudut pandang kamera | Foto penggaris/kertas berpola menempel di dinding pada jarak 20, 30, 40 cm (jarak diukur manual dari lensa) | 3 foto |
| B. Wajah asli | 5–10 orang × jarak ±20 / 25 / 30 cm × cahaya ruangan terang dan redup, burst `0101` lengkap | ±60 scan |
| C. Serangan HP | Foto wajah anggota tim di layar 2–3 HP berbeda, kecerahan layar 50% dan 100%, didekatkan sampai wajah tampak seukuran wajah asli, burst `0101` | ±20 scan |
| D. (Opsional) | Tablet/laptop menampilkan wajah seukuran asli; foto cetak | ±10 scan |

Set B juga dipakai untuk kalibrasi ambang kualitas dan pengenalan (sebelumnya sudah diminta 5–10 foto asli).

---

## 8. Checklist firmware

- [ ] Kirim scan ke `POST https://api.algorithmics.web.id/scans`, bukan web service
- [ ] Hapus `Authorization: Bearer`, `device_id`, `class_id`, `liveness_passed` dari request scan
- [ ] Header `X-Device-Id`, `X-Device-Timestamp`, `X-Device-Signature` sesuai Bagian 4; lolos data uji
- [ ] `DEVICE_SECRET` dan `device_id` disimpan di NVS lewat mode setup
- [ ] NTP tersinkron sebelum scan pertama
- [ ] (Opsional) `POST /devices/ping` saat boot / berkala; lolos data uji ping
- [ ] Burst `0101` dengan exposure/gain/white balance terkunci dan frame basi dibuang
- [ ] `distance_cm` = median HC-SR04 saat burst, diteruskan dari DevKit ke CAM
- [ ] Tangani `retake` (tampilkan `message`), `accepted` (polling web service), error 401/413/503
- [ ] Timeout `/scans` 10 dtik; kirim ulang dengan timestamp baru
- [ ] Kirim data kalibrasi (Bagian 7)

## 9. Pertanyaan untuk Divisi IoT

1. Bagaimana nilai jarak dari DevKit sampai ke ESP32-CAM tepat saat capture, dan berapa jeda waktunya?
2. Apakah OV3660 di firmware kalian bisa mengunci exposure/gain/white balance di antara foto (hasil uji 6.2 poin 1)?
3. Berapa selisih posisi HC-SR04 terhadap lensa kamera?
4. Berapa lama burst 4 foto VGA saat ini (dari foto 1 sampai 4)?
5. Yang melakukan polling hasil ke web service: ESP32-CAM (yang memegang `scan_id`) atau DevKit?
