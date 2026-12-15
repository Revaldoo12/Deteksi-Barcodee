# Deteksi Keaslian Barcode Obat — MVP & Instruction Manual

Aplikasi web *Minimum Viable Product* (MVP) untuk membantu pemeriksaan awal keaslian kemasan obat menggunakan **Computer Vision (MobileNetV2)**, **Validasi Database & NIE BPOM**, serta **Asisten Analisis LLM (Llama)**.

- **Live Web App (Streamlit Cloud):** https://deteksi-barcodee-hyhlzqtu2kcvnba4frg7ks.streamlit.app
- **Mata Kuliah:** COSC6076060 — Artificial Intelligence (Kelompok 2, BINUS University @Medan, SDG #3)

---

## Arsitektur Verifikasi 3-Lapis
1. **Inspeksi Visual (`MobileNetV2` + XAI):**
   - **Multi-Pass ROI Localization (`zxing-cpp`)** memotong area barcode/QR secara otomatis dari foto kemasan.
   - **3-View Test-Time Augmentation (TTA)** (*original*, *autocontrast*, *sharpen*) dengan kalibrasi **Temperature Scaling (`T = 2.0774`)**.
   - **Grad-CAM** menampilkan peta fokus area barcode/QR yang memengaruhi keputusan model, disertai **Forensik Citra** (ketajaman dan kontras).
2. **Validasi Data Terdaftar:**
   - Memeriksa *checksum* matematis **EAN-13**, pola **Nomor Izin Edar (NIE) BPOM**, dan mencocokkan terhadap **11.825 data obat** (`data/Medicine_Details_with_Barcode.csv`) serta *QR Registry* (`data/valid_qr_products.json`).
3. **Ringkasan Klinis Llama & Cek KLIK BPOM:**
   - Menerjemahkan hasil teknis, komposisi, indikasi, dan efek samping ke Bahasa Indonesia melalui **Groq API** atau **Ollama** lokal.
   - Menyediakan **Checklist Fisik Cek KLIK BPOM** dan tautan langsung ke `https://cekbpom.pom.go.id/`.

### Performa Model Terbaru
- **Dataset:** `2.400` gambar (`224x224`, EAN-13 + QR, mencakup augmentasi *shear* dan *glare*) — Train `1.680` / Val `360` / Test `360`.
- **Test Accuracy:** **`97.50%`** | **Test Loss:** **`0.0526`** (`asli` F1 `0.9756`, `palsu` F1 `0.9744`).
- **Artefak Model:** `models/mobilenetv2_barcode.pth` (PyTorch) dan `models/mobilenetv2_barcode.pt` (TorchScript).

---

## Panduan Penggunaan Aplikasi (Instruction Manual)

### A. Mengakses Aplikasi Online
Buka https://deteksi-barcodee-hyhlzqtu2kcvnba4frg7ks.streamlit.app melalui browser laptop maupun ponsel. *(Jika container sempat sleep, tunggu ~15–30 detik hingga aplikasi aktif).*

### B. Langkah Pemeriksaan di Tab `Pemeriksaan Barcode`
1. **Pilih Metode Input (Panel Kiri — Langkah 1):**
   - **Unggah Gambar:** Upload foto barcode/QR (`.png`, `.jpg`, `.jpeg`, maks. 5 MB).
   - **Kamera:** Arahkan kamera perangkat langsung ke barcode/QR kemasan obat.
   - **Pilih Sampel Uji:** Pilih sampel bawaan kategori `asli` atau `palsu` untuk pengujian cepat.
   - **Input Manual / Preset 1-Klik:** Ketik langsung 13 digit **EAN-13** atau **NIE BPOM** di kolom input, atau klik tombol **`Coba NIE Terdaftar`** / **`Coba NIE Palsu`** untuk demo cepat tanpa mengunggah gambar.
2. **Baca Hasil Pemeriksaan (Panel Kanan — Langkah 2):**
   - **Status Akhir:** Menunjukkan **TERVERIFIKASI ASLI**, **TERDAFTAR RESMI**, atau **PALSU / TIDAK TERDAFTAR**.
   - **Telemetry & Forensik Citra:** Menampilkan probabilitas `Asli` vs `Palsu`, status *Checksum* / format NIE, serta skor ketajaman & kontras citra.
   - **Visualisasi Computer Vision:** Buka panel *ROI Bounding Box & Grad-CAM* untuk melihat area barcode yang terkunci dan peta fokus AI.
   - **Dossier Obat & Checklist Cek KLIK:** Menampilkan nama obat, produsen, NIE, komposisi, kegunaan, efek samping, serta *checklist* fisik Cek KLIK BPOM.
3. **Minta Penjelasan Llama:**
   - Klik tombol **`Minta Penjelasan Llama`** untuk mendapatkan ringkasan klinis berbahasa Indonesia.
   - Pengaturan backend (**Groq API** atau **Ollama Lokal**) dapat diakses melalui tombol **`Pengaturan Llama`** di pojok kanan atas.

### C. Tab Lainnya
- **`Katalog Database Obat`:** Cari 11.825 obat berdasarkan nama, produsen, komposisi, nomor EAN-13, atau NIE.
- **`Riwayat Pemeriksaan`:** Lihat ringkasan scan pada sesi aktif dan unduh hasilnya via **`Unduh Riwayat (.csv)`**.
- **`Evaluasi Model`:** Lihat akurasi uji, *loss*, suhu kalibrasi (`T`), status ekspor TorchScript, *Confusion Matrix*, dan kurva pelatihan.

### D. Contoh Kode Uji Siap Pakai
- **EAN-13 Terdaftar:** `8990001000005` (*Avastin 400mg Injection*), `8990001000012` (*Augmentin 625 Duo Tablet*)
- **EAN-13 Tidak Terdaftar:** `1234567890128` (*checksum* valid tapi fiktif), `8990001000001` (*checksum* tidak valid)
- **NIE Terdaftar:** `DKL2600100000A1` (*Avastin 400mg Injection*), `DBL2600100001A1` (*Augmentin 625 Duo Tablet*)
- **NIE Tidak Terdaftar:** `DKL9999999999Z9`, `DBL0000099999X1`

---

## Cara Menjalankan Secara Lokal

1. **Install dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. *(Opsional, jika ingin membangkitkan ulang database & dataset citra)*:
   ```bash
   python scripts/prepare_data.py
   ```
3. *(Opsional, jika ingin melatih & mengkalibrasi ulang model)*:
   ```bash
   python scripts/train_model.py
   ```
4. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app.py
   ```
5. **Konfigurasi Llama (opsional):**
   - **Groq API:** Isi `GROQ_API_KEY` pada `.streamlit/secrets.toml` atau di menu `Pengaturan Llama`.
   - **Ollama Lokal:** Pastikan [Ollama](https://ollama.com) aktif (`ollama run llama3.2`).

---

## Struktur Direktori Utama
- `app.py` — Aplikasi web utama Streamlit (CV inference, ROI, Grad-CAM, validasi database/NIE, Llama, dan UI).
- `scripts/prepare_data.py` — Pembuat database EAN-13 + NIE (`11.825` obat) dan generator `2.400` citra barcode/QR.
- `scripts/train_model.py` — Pelatihan MobileNetV2, kalibrasi *Temperature Scaling*, dan ekspor TorchScript.
- `data/Medicine_Details_with_Barcode.csv` — Basis data referensi obat dengan EAN-13 dan `Registration_Number`.
- `data/valid_qr_products.json` — Registry produk QR resmi.
- `models/` — Bobot model (`.pth`, `.pt`), `metrics.json`, `confusion_matrix.png`, dan `training_history.png`.
- `docs/PROJECT_REPORT_PKM_KC.md` — Laporan proyek lengkap format PKM-KC beserta 7 sitasi ilmiah.
- `docs/FORM_OF_CONTRIBUTORSHIP.md` — Formulir rincian kontribusi 5 anggota Kelompok 2.
