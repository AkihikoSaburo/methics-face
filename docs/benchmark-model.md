# Pemilihan Model dan Rencana Benchmark

Dokumen ini mendampingi `penjelasan.md`. Isinya: hasil pengukuran performa model di server produksi, alasan pemilihan model pengenalan wajah, dan rencana benchmark yang akan dipresentasikan saat ujian.

> Status: **rencana + hasil awal (efisiensi)**. Benchmark akurasi belum dijalankan. Angka akurasi akan ditambahkan setelah evaluasi selesai.

---

## 1. Lingkungan Pengujian

| Komponen | Spesifikasi |
|---|---|
| Server | VPS Microsoft Azure (Ubuntu 24.04.5 LTS) |
| CPU | AMD EPYC 7763, **2 vCPU = 1 core fisik + SMT** |
| Instruksi CPU | AVX2, FMA. **Tidak ada** AVX-512, VNNI, FP16, maupun BF16 |
| RAM | 3,8 GB, tanpa swap |
| Runtime | Python 3.12.3, OpenVINO 2026.5, ONNX Runtime 1.32 |
| Deployment | systemd (`methics-face.service`) di belakang nginx (HTTPS, Cloudflare), PostgreSQL 16 + pgvector lokal |

Pola beban: **1 alat IoT**, jadi request datang satu per satu (tidak paralel). Status sistem: prototipe.

---

## 2. Hasil Pengukuran Efisiensi (30 November 2026)

Semua pengukuran berupa latensi satu kali inferensi (*batch* 1), input acak dengan bentuk statis, setelah 5 kali *warm-up*. Proses benchmark berjalan terpisah dari service produksi.

### 2.1 Model pengenalan (ArcFace, input 112×112)

| Model | Backbone | OpenVINO | ONNX Runtime | Ukuran file |
|---|---|---|---|---|
| `arcface_r50_fp16` | ResNet-50 | **130 ms** | 136–147 ms | 174 MB |
| `arcface_webface42m` | ResNet-100 (103 layer konvolusi) | **245 ms** | 255 ms | 261 MB |

Backbone kedua file sudah dicek langsung dari graf ONNX (2 Desember 2026):

| File | Layer Conv | Blok residual | Parameter | Kesimpulan |
|---|---|---|---|---|
| `arcface_r50_fp16` | 53 | 24 (3-4-14-3) | 43,6 juta | IResNet-50 |
| `arcface_webface42m` | 103 | 49 (3-13-30-3) | 65,2 juta | IResNet-100 |

Kedua model berbobot FP32, input `[batch, 3, 112, 112]`, output 512-d, dan tidak memuat node normalisasi (`Sub`/`Mul`) di awal graf, sehingga normalisasi dilakukan di kode. Struktur awal keduanya identik (`Conv → PRelu → BatchNormalization`), jadi `norm_type: insightface` untuk R100 kemungkinan besar benar, tetapi tetap harus dibuktikan dengan foto asli.

### 2.2 Model deteksi (`scrfd_2.5g_bnkps`)

| Ukuran input | OpenVINO | ONNX Runtime |
|---|---|---|
| 640×640 (default) | **77 ms** | 82–84 ms |
| 480×480 | **43 ms** | 47 ms |
| 320×320 | **19 ms** | 21 ms |

### 2.3 Temuan

1. **OpenVINO tetap lebih cepat (5–12%) walaupun CPU-nya AMD.** Plugin CPU OpenVINO memakai AVX2 yang tersedia di semua x86-64 modern. Fitur khusus Intel (AMX, iGPU, NPU) memang tidak terpakai.
2. **Menambah thread tidak membantu.** Dengan `PERFORMANCE_HINT=LATENCY`, OpenVINO otomatis memakai 1 thread (1 core fisik). Memaksa 2 thread dengan *hyper-threading* justru lebih lambat (130 → 137 ms). `NUM_THREADS` dibiarkan otomatis, sehingga vCPU kedua bebas untuk PostgreSQL, uvicorn, dan *decode* gambar.
3. **Batching ArcFace tidak mempercepat.** Batch 4 dan 8 tetap sekitar 125 ms per wajah.
4. **Penamaan "fp16" pada `arcface_r50_fp16` merujuk ke cara training**, yaitu *mixed precision* FP16 (konvensi penamaan InsightFace). Bobot yang disimpan tetap FP32, terlihat dari ukuran file 174 MB. Versi FP16 sungguhan hanya sekitar 85 MB.
5. **CPU ini tidak punya aritmetika FP16 maupun VNNI.** Bobot FP16 tetap dihitung sebagai FP32, dan kuantisasi INT8 diperkirakan hanya memberi keuntungan sekitar 1,2–1,5×.

### 2.4 Estimasi latensi end-to-end

| Konfigurasi | `/identify` (1 foto) | Register video (≈100 frame, 10–12 kandidat) |
|---|---|---|
| SCRFD@640 + R50 | ≈ 210 ms | ≈ 7,7 s deteksi + 1,5 s ArcFace |
| SCRFD@640 + R100 | ≈ 320 ms | ≈ 7,7 s deteksi + 3 s ArcFace |
| SCRFD@480 + R100 | ≈ 290 ms | ≈ 4,3 s deteksi + 3 s ArcFace |

*Kandidat* = frame video yang wajahnya lolos filter kualitas (ukuran, ketajaman, skor deteksi, pose) dan dipilih agar posenya beragam. Hanya kandidat yang diproses ArcFace, karena ArcFace adalah langkah termahal. Meng-embed semua 100 frame dengan R100 akan memakan waktu sekitar 25 detik.

---

## 3. Pemilihan Model Pengenalan: R50 vs R100

**Rekomendasi: ArcFace R100 (`arcface_webface42m`, dilatih pada WebFace42M + MS1MV2).**

| Pertimbangan | Keterangan |
|---|---|
| Latensi | ±320 ms per absensi. Untuk 1 alat dengan request berurutan, ini masih nyaman |
| Akurasi | Backbone lebih dalam dan data latih jauh lebih besar. Lebih tahan terhadap pose miring, pencahayaan buruk, dan wajah mirip |
| Biaya migrasi | Paling murah dilakukan **sekarang**, karena database embedding masih kosong. Embedding disimpan per `model_id`, jadi mengganti model setelah enroll berarti semua mahasiswa harus enroll ulang |
| RAM | Sekitar +100–150 MB dibanding R50, masih aman di 3,8 GB |

**Syarat sebelum dipakai:** evaluasi dengan foto asli harus memastikan:
- `norm_type: insightface` sudah benar, dan
- distribusi skor orang yang sama vs orang berbeda memang lebih terpisah daripada R50.

Normalisasi yang salah tidak menimbulkan error, tetapi hasil pencocokannya buruk.

### 3.1 Kembar identik

Model yang lebih akurat **tidak menyelesaikan** masalah kembar identik. Model terbaik pun umumnya memberi skor kemiripan kembar identik di atas threshold. Karena itu sistem memakai pendekatan berlapis:

1. **Register:** kemiripan tinggi dengan NIM lain menghasilkan `possible_duplicate`. Operator mengonfirmasi lewat `confirm_twin_of`, lalu kedua NIM masuk `twin_group`.
2. **Identifikasi:** hasil match yang termasuk `twin_group` **selalu** berstatus `twin` dengan `needs_secondary_verification: true`.
3. **Verifikasi kedua** (QR, dll.) dilakukan di aplikasi methics utama.

Model yang lebih akurat tetap bermanfaat untuk kembar non-identik, orang yang mirip, dan menekan *false match* secara umum. Benchmark kembar (Bagian 4.1) memberi bukti kuantitatif mengapa verifikasi kedua diperlukan.

---

## 4. Rencana Benchmark untuk Ujian

Benchmark disusun dalam **dua sumbu**, karena pemilihan model pada dasarnya adalah *trade-off* antara akurasi dan biaya komputasi.

### 4.1 Sumbu akurasi

1. **Dataset verifikasi standar:** LFW, CFP-FP (frontal vs profil), AgeDB-30 (beda usia).
   - Metrik: akurasi verifikasi, kurva ROC, **TAR@FAR = 1e-3**.
   - Hasilnya bisa dibandingkan langsung dengan angka di paper.
2. **Data sendiri** (foto teman sekelas, diambil dengan kamera alat IoT asli):
   - histogram skor *genuine* (orang sama) vs *impostor* (orang berbeda), dan **EER**;
   - **akurasi identifikasi 1:N (rank-1)**, sesuai cara kerja `/identify`;
   - **kasus kembar:** posisi skor kembaran terhadap threshold.

### 4.2 Sumbu efisiensi (di VPS produksi)

- Latensi per wajah (mean dan p95), ukuran file, penggunaan RAM.
- OpenVINO vs ONNX Runtime (hasil awal sudah ada di Bagian 2).
- Latensi end-to-end `/identify`.

### 4.3 Model pembanding

Setiap model mewakili **satu variabel**, sehingga perbedaannya bisa dijelaskan sebabnya.

| Model | Variabel yang ditunjukkan | Kebutuhan implementasi |
|---|---|---|
| MobileFaceNet (ArcFace, `w600k_mbf`) | Model **ringan** (±4 MB): berapa akurasi yang dikorbankan demi kecepatan | Format sama dengan ArcFace, cukup entri config |
| ArcFace R50 (`arcface_r50_fp16`) | **Baseline** (model saat ini) | Sudah tersedia |
| ArcFace R100 (`arcface_webface42m`) | **Backbone lebih dalam + data latih lebih besar** | Sudah tersedia |
| AdaFace IR-101 (CVPR 2022) | **Loss function berbeda**. AdaFace unggul pada gambar berkualitas rendah, relevan untuk kamera IoT | Export PyTorch → ONNX + adapter kecil (alignment 112×112 sama). Lisensi MIT |
| FaceNet *(opsional)* | Baseline **klasik** (2015), untuk menunjukkan kemajuan bidang ini | Input 160×160 dan normalisasi berbeda, adapter lebih besar |

Narasi presentasi:
- **MobileFaceNet → R50 → R100:** pengaruh ukuran model dan data latih.
- **ArcFace vs AdaFace:** pengaruh metode training.
- **Efisiensi di VPS:** membenarkan pilihan model akhir.

**Bonus, perbandingan detektor:** SCRFD 2.5G, SCRFD 10G, YOLO-FaceV2 s, dan YOLO-FaceV2 m sudah tersedia di repo Hugging Face `AkihikoSaburo/methics`. Bandingkan latensi dan *recall*-nya, termasuk efek `input_size` 320/480/640, sebagai dasar pemilihan ukuran input SCRFD.

### 4.4 Aturan agar perbandingan adil

- Detektor, aligner, dan himpunan foto **sama** untuk semua model.
- Threshold tiap model ditentukan dengan **kriteria yang sama** (misalnya pada FAR yang sama). Jangan memakai satu angka threshold untuk semua model.
- Pengukuran efisiensi dilakukan di VPS produksi, bukan laptop.

---

## 5. Langkah Selanjutnya

1. Buat `tests/benchmark/`:
   - script evaluasi akurasi (folder `foto/<nama>/*.jpg` dan dataset `.bin` LFW/CFP-FP/AgeDB-30), keluaran tabel + grafik;
   - script efisiensi (latensi, RAM, runtime).
2. Jalankan R50 vs R100 → tetapkan model final → switch service → kalibrasi `sim_threshold`, `IDENTIFY_MARGIN`, `DUPLICATE_THRESHOLD`.
3. Tambahkan MobileFaceNet dan AdaFace untuk kelengkapan benchmark ujian.

**Belum diputuskan / perlu data:**
- Apakah sudah ada kumpulan foto teman sekelas dan pasangan kembar, atau perlu diambil?
- Konfirmasi `norm_type` model `arcface_webface42m` dengan foto asli (backbone R100 sudah terverifikasi, lihat Bagian 2.1).
- Ukuran input SCRFD final (640 / 480 / 320). Perubahan `models_config.json` menunggu persetujuan.
