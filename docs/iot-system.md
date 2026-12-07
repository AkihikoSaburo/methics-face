# Dokumentasi Sistem IoT Absensi Wajah

Status: firmware ditulis dan sebagian diuji (preview, layar, flash, ping). Alur scan otomatis ke `/api/v1/scans` dan layar hasil/QR **belum diuji di perangkat**. Bagian bertanda **[ISI]** perlu dilengkapi tim (belum diketahui dari kode).

## 1. Hardware
- Board kamera: ESP32-CAM AI-Thinker, dipasang di board pembawa ESP32-CAM-MB (USB). Sensor kamera: **OV3660** (informasi pemasang; sketch mencetak `[CAM] sensor PID=...` saat boot untuk memastikan). Ada PSRAM (dipakai untuk buffer frame).
- Board utama: ESP32 DevKit, modul: **[ISI]** (WROOM / WROVER), PSRAM: **[ISI]** (sketch layar tidak membutuhkan PSRAM; buffer JPEG 44 KB di heap biasa).
- Layar: TFT 2,8" ILI9341 (library TFT_eSPI), resolusi total 240 x 320, orientasi portrait (rotasi 2). Panel memakai `invertDisplay(1)` agar warna benar.
  - Area preview: 240x240, posisi di layar: x=0, y=0 (bagian atas).
  - Area teks: 240x80, posisi y=240 sampai 320. Judul "Absensi Wajah" di y=262, teks status di y=300. Banner hasil (HADIR dll.) menimpa area ini mulai y=242.
- Komponen lain: sensor ultrasonik HC-SR04 (TRIG GPIO26, ECHO GPIO27, ambang 30 cm), buzzer aktif (GPIO22), LED flash putih bawaan ESP32-CAM (GPIO4), backlight TFT (GPIO32). Tidak ada tombol/RFID.

## 2. Komunikasi ESP32-CAM <-> DevKit
- Media: **Wi-Fi (satu jaringan)**, HTTP di atas TCP port 80. DevKit membuka `GET http://esp32cam.local/stream?k=<PREVIEW_KEY>` (alamat dicari lewat mDNS; bisa diganti IP tetap). Tidak ada UART/SPI antar-board.
- Format frame preview: **MJPEG** (JPEG per frame, multipart/x-mixed-replace), resolusi 240x240, kualitas JPEG 8 (angka kecil = lebih bagus). Header tambahan per frame: `X-Face` (kotak wajah), `X-Res`, `X-Seq`, `X-Name`, `X-Nim`, `X-Msg` (hasil absensi).
- fps nyata: **belum diukur**. Perkiraan 8-15 fps (dibatasi Wi-Fi, decode JPEG dan pengolahan warna di sisi layar). **[ISI]** setelah penghitung FPS ditambahkan.
- Foto untuk absensi **tidak** dikirim lewat DevKit atau lewat cara yang sama. ESP32-CAM mengirim langsung ke server. Resolusi **VGA 640x480**, kualitas JPEG 10, 4 frame per scan.

## 3. Preview vs foto absensi
- Preview 240x240 adalah mode resolusi sensor (`FRAMESIZE_240X240`), bukan crop yang kami buat sendiri. Apakah sensor memotong atau meregang gambar ke rasio 1:1 **[ISI]** (belum diverifikasi).
- Foto yang dikirim ke server: 640x480 (rasio 4:3). Framing **tidak sama** dengan preview (rasio dan lebar sudut pandang bisa berbeda).
- Offset dan skala dari foto ke layar: **belum didefinisikan**. Untuk kotak wajah, server diminta mengembalikan koordinat pada gambar yang dikirim, lalu firmware menskalakannya ke 240x240.

## 4. Alur absensi
- Trigger capture: **otomatis**. Mode saat ini: orang berdiri 3 dtik di depan layar yang aktif. Mode berikutnya (setelah endpoint face-box ada): wajah terdeteksi stabil 1,5 dtik.
- Urutan langkah:
  1. Mahasiswa mendekat; ultrasonik membaca jarak <= 30 cm dua kali berturut-turut.
  2. Backlight menyala, buzzer 2 bip, layar menampilkan preview kamera.
  3. Setelah pemicu terpenuhi, layar menampilkan "Memverifikasi...". Kamera pindah ke VGA, flash menyala, 4 frame diambil.
  4. Kamera mengirim ke `POST /api/v1/scans` dan menunggu jawaban.
  5. Hasil dikirim ke layar lewat header stream dan ditampilkan (lihat bagian 6) dengan bunyi buzzer sesuai hasil.
  6. Kembali ke preview. Bila hasilnya berhasil (hadir / ditinjau / kembar), scan dikunci sampai orang pergi.
  7. Mahasiswa kembar: layar penuh menampilkan QR (valid per 30 dtik, tampil 60 dtik) untuk dipindai dengan HP.
- Lama hasil ditampilkan: banner 4,5 dtik; layar QR 60 dtik. Layar mati 20 dtik setelah deteksi terakhir.
- Bila gagal / timeout: banner merah atau oranye/kuning 4,5 dtik, lalu coba lagi setelah jeda 3 dtik, maksimal 3 percobaan. Setelah itu terkunci sampai stream ditutup (layar mati, lalu orang datang lagi).

## 5. Komunikasi DevKit <-> Web service
(Scan dikirim oleh ESP32-CAM, bukan DevKit. DevKit hanya mengirim heartbeat dan membuat QR.)
- Protokol: HTTPS (TLS; saat ini `setInsecure`, sertifikat server tidak diverifikasi, bisa diganti dengan root CA).
- Endpoint:
  - `POST /api/v1/scans` (scan absensi)
  - `POST /api/v1/devices/ping` (heartbeat tiap 60 dtik; dari CAM dan DevKit)
  - `POST /api/v1/devices/face-box` (**belum ada di backend**, rencana, untuk kotak wajah)
- Format request scan: `multipart/form-data` dengan field `device_id`, `class_id` (saat ini kosong), `captured_at` (RFC3339 UTC dari NTP), `liveness_passed=false`, dan 4 bagian `image` (`frame-1.jpg` ... `frame-4.jpg`).
- Header: `Authorization: Bearer <DEVICE_TOKEN>`, `X-Device-Timestamp`, `X-Device-Signature` = HMAC-SHA256(DEVICE_TOKEN, `timestamp\ndevice_id\nclass_id\ncaptured_at\nliveness\nframesHash`).
- Response yang dipakai (202/200, JSON): `result` (`hadir`, `perlu_ditinjau`, `tidak_terdaftar`, `wajah_tidak_terdeteksi`, atau `verifikasi_tambahan` bila ditambahkan), `name`, `nim`, `reviewReason`, `message`. Kembar dikenali dari `result=verifikasi_tambahan` atau `reviewReason` yang memuat "verifikasi tambahan" / "kembar".
- Timeout dan retry: timeout scan 25 dtik; bila koneksi gagal diulang sekali; bila hasil gagal, hingga 3 percobaan scan per kehadiran.
- Autentikasi perangkat: satu `DEVICE_TOKEN` global untuk semua perangkat + tanda tangan HMAC + timestamp. Setiap `device_id` harus terdaftar di koleksi `devices` (`ESP32-CAM-A1` dan `ESP32-QR-A1`). Jawaban 401 = token salah, 403 = perangkat belum terdaftar.

## 6. Tampilan layar
| Kondisi | Tampilan | Buzzer |
|---|---|---|
| Menunggu / ada orang | Preview kamera + "Hadapkan wajah ke kamera" | 2 bip pendek saat layar menyala |
| Wajah terdeteksi (butuh face-box) | Kotak hijau di preview + "Wajah terdeteksi" | tidak ada |
| Memverifikasi | "Memverifikasi..." di bawah preview | tidak ada |
| match (`hadir`) | Banner hijau tua, "HADIR", nama, NIM; bingkai hijau di preview | 1 bip panjang |
| twin | Layar penuh putih berisi QR "Pindai QR dengan HP" + bar sisa waktu | 2 bip |
| ambiguous (`perlu_ditinjau`) | Banner biru tua, "DITINJAU PETUGAS" (+ nama bila ada) | 2 bip sedang |
| no_match (`tidak_terdaftar`) | Banner oranye, "TIDAK DIKENALI" | 3 bip pendek |
| tidak ada wajah | Banner kuning, "WAJAH TIDAK TERBACA / Hadap kamera, coba lagi" | 2 bip pendek |
| banyak wajah | **Belum ada tampilan khusus**; bergantung pada kode hasil server **[ISI]** | - |
| error jaringan / server | Banner merah, mis. "Server tidak terjangkau", "Token perangkat salah", "Perangkat belum terdaftar", "Layanan wajah tidak aktif" | 1 bip panjang |
| Wi-Fi putus | "Menyambung Wi-Fi" | tidak ada |
- Mockup/foto layar: **[ISI]** (lampirkan foto TFT setelah fitur diuji).

## 7. Pemasangan di lokasi
- Jumlah perangkat: **[ISI]** (saat ini 1 stasiun = 1 DevKit + 1 ESP32-CAM). Lokasi: **[ISI]**.
- Tinggi kamera dan jarak wajah ke kamera: **[ISI]**. Sensor ultrasonik memicu pada <= 30 cm.
- Pencahayaan: **[ISI]**. Flash LED menyala saat memotret; hindari cahaya kuat dari belakang.
- Koneksi internet: saat pengembangan memakai hotspot HP; sinyal di CAM lemah (RSSI -75 sampai -79 dBm). Di lokasi: **[ISI]**.

## 8. Kendala dan kebutuhan dari kami
- Kendala yang sudah ditemui:
  - Wi-Fi lemah di sisi CAM: stream putus, `cam_hal: FB-OVF`, error HTTP -1/-5/-11.
  - fps preview belum terukur; warna perlu penyetelan (OV3660 lebih pekat, panel TFT sempat terbalik warnanya).
  - Endpoint kotak wajah belum ada di backend, sehingga pemicu masih memakai timer.
  - Scan 4 frame VGA lewat Wi-Fi lemah berisiko lambat (belum diuji).
- Yang kami butuhkan dari API methics-face:
  1. Endpoint ringan `POST /api/v1/devices/face-box`: kirim 1 JPEG, balas 204 (tanpa wajah) atau `{"iw","ih","x","y","w","h"}` untuk wajah terbesar, latensi di bawah sekitar 400 ms.
  2. Kode hasil khusus untuk kembar (mis. `verifikasi_tambahan`) pada `/api/v1/scans`, supaya perangkat tahu kapan menampilkan QR.
  3. Kepastian apakah `class_id` boleh kosong, dan kode hasil untuk "banyak wajah".
  4. Field `name` dan `nim` pada respons `hadir` (dipakai untuk ditampilkan di layar); konfirmasi nama field-nya.
  5. Perkiraan waktu proses `/api/v1/scans` untuk 4 frame VGA, agar timeout bisa disetel.
