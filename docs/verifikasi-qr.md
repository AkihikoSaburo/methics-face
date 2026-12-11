# Penanganan `twin` dan `ambiguous`: Verifikasi QR (Kontrak Web Service, IoT, Aplikasi)

Dokumen ini untuk **Divisi Software Engineering** (web service + aplikasi mahasiswa) dan **Divisi IoT**. Isinya apa yang harus dibuat masing-masing tim ketika methics-face mengirim hasil `twin` atau `ambiguous`.

> Status: **draf usulan**, 9 Desember 2026. Bagian bertanda **[DISEPAKATI?]** masih menunggu konfirmasi. Keputusan dasar sudah disepakati 5 Des 2026: `twin` dan `ambiguous` **sama-sama** diverifikasi lewat QR yang dipindai dengan aplikasi methics (sudah login), dan IoT mengetahui hasil dengan **polling** ke web service.
> Dokumen terkait: [`scan-flow.md`](scan-flow.md) (alur scan + format `face-results`), [`konfirmasi.md`](konfirmasi.md) (latar belakang alasan QR), [`iot-system.md`](iot-system.md) (sistem IoT saat ini).

---

## 1. Ringkasan

| Pihak | Yang dibuat |
|---|---|
| **methics-face** (sudah jalan) | Mengirim `status: twin/ambiguous`, `candidates`, `needs_secondary_verification: true` ke `POST /api/v1/face-results` |
| **Web service** | Membuat **sesi verifikasi** (token QR), menyajikannya di `GET /api/v1/scans/{scan_id}`, menyediakan endpoint verifikasi untuk aplikasi |
| **ESP32-CAM** | Polling `GET /api/v1/scans/{scan_id}`, meneruskan isi QR + sisa waktu ke DevKit, **terus polling** sampai hasil akhir |
| **DevKit** | Menggambar QR dari string yang diterima (bukan membuat token sendiri), hitung mundur, tampilkan hasil akhir |
| **Aplikasi methics** | Scan QR, kirim token + identitas login ke web service, tampilkan hasil |

**Perubahan dari rancangan IoT saat ini** (`iot-system.md`):

| Saat ini di `iot-system.md` | Usulan |
|---|---|
| `ambiguous` → banner "DITINJAU PETUGAS" | `ambiguous` → **layar QR**, sama persis dengan `twin` |
| QR dibuat DevKit, berganti tiap 30 dtk | Token QR dibuat **web service** (terikat ke `scan_id` dan kandidat). DevKit hanya menggambar string yang diterima |
| Kembar dikenali dari `result=verifikasi_tambahan` / teks `reviewReason` | Dikenali dari `state: "perlu_qr"` di response polling |

Alasan token dibuat web service: hanya web service yang tahu **siapa saja kandidatnya**. QR buatan DevKit tidak bisa membuktikan bahwa yang memindai adalah salah satu kandidat, sehingga siapa pun yang login bisa mengklaim absensi.

---

## 2. Alur lengkap

```mermaid
sequenceDiagram
    actor M as Mahasiswa
    participant CAM as ESP32-CAM
    participant DK as DevKit (layar)
    participant MF as methics-face
    participant WS as Web service
    participant App as Aplikasi methics

    CAM->>MF: POST /scans (4 foto)
    MF-->>CAM: accepted, scan_id
    CAM->>DK: "Memverifikasi..."
    MF->>WS: POST /face-results {status: ambiguous, candidates:[A,B]}
    WS->>WS: buat sesi verifikasi (token, kandidat, kedaluwarsa 60 dtk)
    loop tiap 1 dtk
        CAM->>WS: GET /scans/{scan_id}
        WS-->>CAM: state: perlu_qr, qr, expires_in
    end
    CAM->>DK: X-Qr + X-Qr-Exp
    DK->>M: Tampilkan QR + hitung mundur
    M->>App: Pindai QR
    App->>WS: POST /attendance/qr-verify {token} + login (NIM A)
    WS->>WS: token berlaku? A ∈ kandidat? → catat A, tutup sesi
    WS-->>App: hadir
    CAM->>WS: GET /scans/{scan_id} (masih polling)
    WS-->>CAM: state: hadir, name, nim
    CAM->>DK: banner HADIR
```

---

## 3. Web service

### 3.1 Saat menerima `face-results` dengan `twin`/`ambiguous`

1. Simpan hasil (idempoten berdasarkan `scan_id`, lihat `scan-flow.md` Bagian 5).
2. Tentukan kelas dari `device_id` + `captured_at`.
3. **Saring kandidat**: buang NIM yang bukan peserta kelas itu dan NIM yang sudah tercatat hadir di sesi kelas ini.
   - Sisa **0** kandidat → state `bukan_peserta_kelas` (atau `sudah_absen` bila semuanya sudah hadir). Tidak ada QR.
   - Sisa **≥ 1** kandidat → **tetap minta QR, walaupun hanya 1**. Jangan langsung mencatat kandidat tunggal: pada `ambiguous`, orang di depan kamera bisa saja orang lain yang mirip; pada `twin`, kembarannya bisa saja sedang absen di kelas lain.
4. **Kiriman terlambat**: bila hasil diterima lebih dari **20 dtk** setelah `captured_at` (web service sempat down, methics-face mengirim ulang), jangan buat QR (perangkat sudah berhenti polling, mahasiswa sudah pergi). Simpan dengan state `kedaluwarsa` **[DISEPAKATI?]**.
5. Buat **sesi verifikasi**:

| Kolom | Isi |
|---|---|
| `token` | Acak ≥ 128 bit (mis. `secrets.token_urlsafe(16)` / `crypto.randomBytes(16)`), bukan NIM/nomor urut. Cukup simpan hash-nya |
| `scan_id` | Scan asal |
| `device_id`, `class_session_id` | Perangkat dan pertemuan kelas |
| `candidates` | NIM hasil saringan langkah 3 |
| `expires_at` | `sekarang + 60 dtk` **[DISEPAKATI?]** |
| `state` | `menunggu` → `terverifikasi` / `kedaluwarsa` / `dibatalkan` |
| `verified_nim` | NIM yang berhasil memverifikasi |

6. **Satu sesi aktif per perangkat**: bila ada sesi `menunggu` lain dari `device_id` yang sama, ubah menjadi `dibatalkan`. Dengan begitu QR lama yang masih terpotret tidak bisa dipakai lagi.

### 3.2 `GET /api/v1/scans/{scan_id}` (polling IoT)

Autentikasi memakai skema perangkat yang sudah ada antara IoT dan web service. Web service sebaiknya juga mengecek bahwa `scan_id` itu berasal dari `device_id` yang memanggil.

**Menunggu QR dipindai:**
```json
{
  "state": "perlu_qr",
  "qr": "methics://verify?t=Q2sD9kq1v8mZpX4b",
  "expires_in": 47,
  "message": "Pindai QR dengan aplikasi methics"
}
```

- `qr`: string yang langsung digambar menjadi QR. Pakai skema pendek supaya muat di QR versi kecil dan mudah dipindai dari layar 240×320 (≤ 50 karakter → QR versi 3–4).
- `expires_in`: **sisa detik**, bukan jam absolut. Jam DevKit tidak perlu sinkron dan hitung mundur cukup dimulai dari angka ini.

**Hasil akhir** (polling berhenti):

| `state` | Kapan | Field tambahan | Tampilan IoT |
|---|---|---|---|
| `pending` | Hasil methics-face belum sampai | – | "Memverifikasi..." |
| `perlu_qr` | Sesi `menunggu` | `qr`, `expires_in`, `message` | Layar QR + hitung mundur |
| `hadir` | `match`, **atau** QR berhasil diverifikasi | `name`, `nim`, `message`, `method` (`wajah` / `wajah_qr`) | Banner HADIR |
| `qr_kedaluwarsa` | Waktu QR habis tanpa verifikasi | `message` | Banner "Waktu habis, silakan absen ulang" |
| `dibatalkan` | Ada scan baru di perangkat yang sama | – | (tidak ditampilkan, scan lama ditinggal) |
| `tidak_dikenali` | `no_match` | `message` | Banner TIDAK DIKENALI |
| `sudah_absen`, `bukan_jadwal`, `bukan_peserta_kelas` | Aturan web service | `message` | Banner sesuai `message` |

**Privasi**: pada `perlu_qr`, **jangan** kirim nama atau NIM kandidat ke perangkat. Layar di kelas bisa dilihat orang lain, dan nama kandidat juga bisa jadi petunjuk bagi orang yang mencoba titip absen.

### 3.3 `POST /api/v1/attendance/qr-verify` (dari aplikasi)

Path hanya usulan **[DISEPAKATI?]**.

```http
POST /api/v1/attendance/qr-verify
Authorization: Bearer <JWT login mahasiswa>
Content-Type: application/json

{ "token": "Q2sD9kq1v8mZpX4b" }
```

NIM diambil dari **JWT/sesi login**, tidak pernah dari body.

| HTTP | `code` | Kondisi | Pesan di aplikasi |
|---|---|---|---|
| 200 | `hadir` | Berhasil; balas juga nama mata kuliah + waktu | "Absensi berhasil" |
| 404 | `qr_tidak_valid` | Token tidak dikenal | "QR tidak valid" |
| 410 | `qr_kedaluwarsa` | Lewat `expires_at` | "QR kedaluwarsa, silakan absen ulang di perangkat" |
| 409 | `qr_sudah_dipakai` | Sesi sudah `terverifikasi`/`dibatalkan` | "QR sudah digunakan" |
| 403 | `bukan_kandidat` | NIM login tidak ada di `candidates` | "Anda tidak dapat memverifikasi absensi ini" |

**Wajib atomik**: dua HP bisa memindai QR yang sama hampir bersamaan. Pakai satu pernyataan bersyarat, misalnya:

```sql
UPDATE verification_sessions
   SET state = 'terverifikasi', verified_nim = $nim, verified_at = now()
 WHERE token_hash = $hash
   AND state = 'menunggu'
   AND expires_at > now()
   AND $nim = ANY(candidates)
RETURNING scan_id, class_session_id;
```

Bila tidak ada baris yang berubah, baca ulang sesinya untuk menentukan kode error yang tepat. MongoDB: `findOneAndUpdate` dengan filter yang sama. Setelah berhasil, catat absensi dengan `method = "wajah_qr"`.

Disarankan ada batas percobaan per akun (mis. 10/menit) supaya token tidak bisa ditebak dengan mencoba-coba.

### 3.4 Jalur cadangan (mahasiswa tanpa HP)

Usulan minimal untuk expo **[DISEPAKATI?]**: sesi yang `qr_kedaluwarsa` tampil di dasbor dosen/petugas sebagai "perlu ditinjau" (scan_id, waktu, perangkat, kandidat). Dosen dapat mencatat hadir secara manual dengan `method = "manual"`. Tidak perlu tampilan khusus di IoT.

---

## 4. IoT

### 4.1 Polling (ESP32-CAM)

Usulan: **ESP32-CAM yang polling**, karena hanya CAM yang memegang `scan_id`. Hasilnya diteruskan ke DevKit lewat header stream yang sudah ada **[DISEPAKATI?]** (pertanyaan terbuka no. 5 di `panduan-iot-scan.md`).

```
setelah accepted:
  deadline = now + 20 dtk
  loop tiap 1 dtk:
    r = GET /api/v1/scans/{scan_id}
    pending           → lanjut (sampai deadline, lalu "Hasil belum tersedia")
    perlu_qr          → kirim QR ke DevKit (sekali, atau ulang bila qr berubah)
                        deadline = now + expires_in + 5 dtk
                        polling diperlambat ke tiap 2 dtk
    selain itu        → kirim hasil ke DevKit, selesai
```

- Selama QR tampil, **jangan memulai scan baru** (perangkat tetap terkunci seperti perilaku "scan dikunci sampai orang pergi"). Sebaiknya pemicu ultrasonik diabaikan sampai hasil akhir keluar.
- Bila koneksi putus saat polling QR, lanjutkan polling. QR di layar tetap berlaku sampai `expires_in` habis.

### 4.2 Header CAM → DevKit

Tambahan header di stream MJPEG (yang sudah ada: `X-Name`, `X-Nim`, `X-Msg`):

| Header | Isi |
|---|---|
| `X-State` | `state` dari web service (`perlu_qr`, `hadir`, `qr_kedaluwarsa`, ...) |
| `X-Qr` | String QR (hanya saat `perlu_qr`) |
| `X-Qr-Exp` | Sisa detik saat header dikirim |

### 4.3 Tampilan (DevKit)

| Kondisi | Tampilan | Buzzer |
|---|---|---|
| `perlu_qr` (twin **dan** ambiguous) | Layar penuh putih, QR di tengah, "Pindai QR dengan aplikasi methics", bar sisa waktu. **Tanpa nama/NIM** | 2 bip |
| `hadir` setelah QR | Banner HADIR + nama + NIM (sama dengan `match`) | 1 bip panjang |
| `qr_kedaluwarsa` | Banner oranye "Waktu habis, absen ulang" | 3 bip pendek |

QR digambar di DevKit dengan pustaka QR ringan (mis. `ricmoo/QRCode`), ECC level **M**, dengan *quiet zone* putih minimal 4 modul. Ukuran modul ≥ 4 px supaya mudah dipindai kamera HP dari layar TFT.

---

## 5. Aplikasi mahasiswa

1. Menu "Scan QR Absensi" (wajib login).
2. Baca QR. Bila skemanya bukan `methics://verify`, tolak di aplikasi.
3. Kirim `token` ke `POST /api/v1/attendance/qr-verify` dengan token login.
4. Tampilkan pesan sesuai `code` (tabel 3.3).

---

## 6. Menguji alur ini (termasuk untuk demo expo)

`ambiguous` sulit dimunculkan dengan sengaja (butuh dua orang yang benar-benar mirip). Untuk menguji dan untuk demo, pakai **`twin`**, karena alur IoT/web service-nya identik:

1. Daftarkan orang X dengan NIM `T001` (`/register-image`).
2. Daftarkan **foto orang X yang sama** dengan NIM `T002` dan `confirm_twin_of=T001` (respons pertama akan `possible_duplicate`; kirim ulang dengan `confirm_twin_of`).
3. Scan X di perangkat → methics-face mengirim `status: twin`, `candidates: [T001, T002]`.
4. Login di aplikasi sebagai `T001` atau `T002` → pindai QR → harus `hadir`. Login sebagai NIM lain → harus `bukan_kandidat`.
5. Setelah selesai: `DELETE /subjects/T002` (grup kembar otomatis bubar).

Kasus yang perlu dicoba web service: QR dipindai setelah 60 dtk (410), QR dipindai dua kali (409), dua scan berturut-turut di perangkat yang sama (sesi lama `dibatalkan`), dan `face-results` yang sama dikirim dua kali (tidak membuat dua sesi).

---

## 7. Checklist

**Web service**
- [ ] Tabel/koleksi sesi verifikasi (3.1), satu sesi aktif per perangkat
- [ ] Saring kandidat per peserta kelas + yang sudah hadir; tetap QR walau sisa 1
- [ ] `GET /api/v1/scans/{scan_id}` dengan `state` di 3.2, tanpa nama kandidat saat `perlu_qr`
- [ ] `POST /api/v1/attendance/qr-verify` atomik, NIM dari login
- [ ] (Opsional) dasbor "perlu ditinjau" untuk jalur manual

**IoT**
- [ ] `ambiguous` memakai layar QR yang sama dengan `twin` (hapus banner "DITINJAU PETUGAS")
- [ ] QR digambar dari string `qr` milik web service (tidak membuat token sendiri)
- [ ] Polling diteruskan setelah `perlu_qr` sampai hasil akhir; perangkat terkunci selama QR tampil
- [ ] Header `X-State`, `X-Qr`, `X-Qr-Exp` dari CAM ke DevKit

**Aplikasi**
- [ ] Menu scan QR + panggilan `qr-verify` + pesan per `code`

---

## 8. Yang masih perlu disepakati

| # | Pertanyaan | Pihak | Usulan |
|---|---|---|---|
| 1 | Masa berlaku QR | Web service + IoT | 60 dtk |
| 2 | Path `qr-verify` dan format isi QR | Web service + aplikasi | `POST /api/v1/attendance/qr-verify`, `methics://verify?t=<token>` |
| 3 | Yang polling: CAM atau DevKit | IoT | CAM |
| 4 | Batas keterlambatan `face-results` sebelum QR tidak dibuat | Web service | 20 dtk dari `captured_at` |
| 5 | Jalur cadangan tanpa HP | Web service + dosen | Dasbor "perlu ditinjau", catat manual |
