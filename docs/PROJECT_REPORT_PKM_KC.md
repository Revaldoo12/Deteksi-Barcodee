# LAPORAN PROYEK (FORMAT PKM-KC)
## Sistem Deteksi Keaslian Barcode dan QR Code Obat Berbasis Computer Vision (MobileNetV2), Validasi Database-NIE, dan Large Language Model (Llama)

---

### Identitas Tim & Mata Kuliah
- **Mata Kuliah:** COSC6076060 — Artificial Intelligence (Assessment of Learning / AoL)
- **Topik SDG:** SDG #3 — *Good Health and Well-Being* (*Fake Medicine Distribution*)
- **Kelompok:** Kelompok 2 — BINUS University @Medan
- **Anggota Kelompok:**
  1. Frederick Wensley L (`2902639800`)
  2. Louis Alonso (`2902701552`)
  3. Revaldo Jorgen Huang (`2902634680`)
  4. Reino Brillian Toka (`2902643003`)
  5. Sarawana Suraj (`2902691186`)
- **Tautan MVP Live:** https://deteksi-barcodee-hyhlzqtu2kcvnba4frg7ks.streamlit.app
- **Repositori Source Code:** https://github.com/Revaldoo12/Deteksi-Barcodee

---

### Abstrak
Peredaran obat palsu dan substandar masih menjadi ancaman serius bagi keselamatan pasien, terutama di negara berpendapatan rendah dan menengah. Penelitian dan pengembangan ini menghadirkan *Minimum Viable Product* (MVP) berbasis web untuk membantu masyarakat melakukan pemeriksaan awal keaslian kemasan obat melalui barcode EAN-13, QR Code, dan Nomor Izin Edar (NIE). Sistem mengusulkan pendekatan komputasional hibrida **3-lapis**: (1) inspeksi visual kualitas cetak menggunakan **MobileNetV2** dengan lokalisasi *Region of Interest* (ROI), *3-View Test-Time Augmentation* (TTA), kalibrasi *Temperature Scaling*, dan visualisasi *Explainable AI* (**Grad-CAM**); (2) validasi deterministik *checksum* EAN-13, pola NIE BPOM, serta pencocokan terhadap **11.825 data obat** dan *QR Registry*; serta (3) ringkasan farmakologi berbahasa Indonesia menggunakan **Llama** (via Groq API / Ollama) yang dilengkapi *checklist* fisik **Cek KLIK BPOM**. Hasil pengujian pada 360 sampel uji menunjukkan akurasi uji sebesar **97,50%** (*loss* `0,0526`, suhu kalibrasi `T = 2,0774`), serta mampu mendeteksi **10/10** QR asli baru dan menolak QR/kode mulus yang tidak terdaftar di basis data resmi.

---

## BAB 1. PENDAHULUAN

### 1.1 Latar Belakang Masalah
Keamanan produk farmasi berkaitan langsung dengan tujuan Pembangunan Berkelanjutan ke-3 (*SDG #3: Good Health and Well-Being*). Menurut laporan World Health Organization (WHO, 2024), sedikitnya **1 dari 10 produk medis** di negara berpendapatan rendah dan menengah diperkirakan berkualitas substandar atau palsu (*falsified*). Obat palsu (*falsified*) secara sengaja memalsukan identitas, komposisi, atau sumber produk, sedangkan obat substandar gagal memenuhi standar mutu produksi atau penyimpanan (WHO, 2024).

Di Indonesia, peredaran produk berisiko sering dipicu oleh rantai distribusi yang panjang, penjualan daring melalui kanal tidak resmi, serta keterbatasan informasi konsumen dalam memverifikasi keaslian kemasan. Badan Pengawas Obat dan Makanan (BPOM) mengedukasi masyarakat melalui gerakan **Cek KLIK** (*Kemasan, Label, Izin Edar, Kedaluwarsa*) serta menyediakan portal `cekbpom.pom.go.id`. Namun, sebagian konsumen belum terbiasa memeriksa informasi produk secara mandiri sebelum membeli atau mengonsumsi obat.

### 1.2 Rumusan Masalah Spesifik
1. Bagaimana mendeteksi indikasi pemalsuan visual pada cetakan barcode 1D (EAN-13) maupun QR Code kemasan obat (seperti cetakan buram resolusi rendah, garis patah, atau *noise* fotokopi) secara otomatis?
2. Bagaimana mengatasi kelemahan model visual murni apabila pemalsu mencetak ulang barcode/QR dengan printer berkualitas tinggi (*cetakan mulus namun ID fiktif/tidak terdaftar*)?
3. Bagaimana menyajikan hasil teknis AI beserta informasi komposisi dan efek samping obat ke dalam bahasa Indonesia yang mudah dipahami masyarakat awam?

### 1.3 Tujuan dan Luaran MVP
Tujuan proyek ini adalah merancang dan membangun aplikasi web **MVP (*Minimum Viable Product*)** yang dapat diakses langsung melalui peramban untuk membantu pemeriksaan awal keaslian obat melalui pemindaian gambar barcode/QR maupun input nomor registrasi (EAN-13 / NIE), disertai visualisasi bukti fokus AI (*Grad-CAM*) dan panduan tindak lanjut **Cek KLIK BPOM**.

---

## BAB 2. PENDEKATAN KOMPUTASIONAL & SOLUSI YANG DIUSULKAN

Untuk menjawab rumusan masalah di atas, sistem dirancang menggunakan arsitektur **Verifikasi Hibrida 3-Lapis**:

### 2.1 Lapis 1 — Inspeksi Visual Computer Vision (MobileNetV2 + XAI)
- **Backbone MobileNetV2 (*Transfer Learning*):** Menggunakan bobot awal ImageNet dengan 3 blok konvolusi terakhir (`features[-3:]`) dibuka untuk *fine-tuning* bersama *classifier head* (`Dropout 0.25` + `Linear`) guna membedakan kelas `asli` dan `palsu`. Pemilihan MobileNetV2 didasarkan pada efisiensinya yang tinggi pada CPU (Sandler et al., 2018).
- **Multi-Pass ROI Localization (`zxing-cpp`):** Sistem memindai citra masukan secara bertahap (asli, *autocontrast*, *sharpen*), mengekstrak koordinat poligon barcode/QR, lalu memotong area ROI dengan *quiet-zone padding* agar latar belakang kemasan tidak mengganggu klasifikasi CNN.
- **3-View Test-Time Augmentation (TTA):** Saat inferensi, skor probabilitas dirata-ratakan dari 3 varian ROI (*original*, *autocontrast*, *sharpen*) untuk meningkatkan ketahanan terhadap pencahayaan kamera yang bervariasi.
- **Kalibrasi *Temperature Scaling*:** Logits dibagi dengan parameter suhu optimal $T$ yang dipelajari pada *validation set* menggunakan optimasi L-BFGS (Guo et al., 2017) agar probabilitas tidak *overconfident*.
- **Explainable AI (*Grad-CAM*):** Menghitung peta panas atensi dari lapisan konvolusi terakhir `features[-1]` (Selvaraju et al., 2017) untuk memvisualisasikan bagian barcode/QR yang menjadi dasar keputusan model.
- **Forensik Kualitas Citra & Ekspor TorchScript:** Menghitung skor ketajaman (*gradient energy*) dan kontras luminansi, serta mengekspor model ke format **TorchScript** (`mobilenetv2_barcode.pt`) untuk kesiapan produksi.

### 2.2 Lapis 2 — Validasi Deterministik & Basis Data Terdaftar
- **Validasi Checksum EAN-13 & Pola NIE BPOM:** Memeriksa digit pemeriksa matematis 13-digit EAN-13 serta mencocokkan format Nomor Izin Edar (NIE) Indonesia (awalan `DKL`, `DBL`, `GKL`, `TR`, dll.).
- **Pencocokan Basis Data:** Mencocokkan kode dengan **11.825 data obat** (`Medicine_Details_with_Barcode.csv`) dan *QR Registry* (`valid_qr_products.json`). Apabila cetakan visual terlihat mulus namun nomor/ID tidak terdaftar, sistem tetap menolaknya sebagai **PALSU / TIDAK TERDAFTAR**.

### 2.3 Lapis 3 — Ringkasan Klinis Berbasis LLM (Llama) & Cek KLIK BPOM
- **Asisten LLM Llama:** Mengonversi keluaran skor CNN, status database, serta data farmakologi (komposisi, indikasi, efek samping) menjadi ringkasan berbahasa Indonesia beserta 2–3 saran keamanan menggunakan **Llama** (Meta AI, 2024) melalui **Groq API** (cloud) atau **Ollama** (lokal).
- **Checklist Fisik Cek KLIK BPOM:** Menyediakan daftar periksa interaktif *Kemasan, Label, Izin Edar, Kedaluwarsa* dan tautan langsung ke portal resmi `https://cekbpom.pom.go.id/`.

---

## BAB 3. METODOLOGI & IMPLEMENTASI MVP

### 3.1 Dataset dan Augmentasi Realistis
Dataset citra dibangun melalui `scripts/prepare_data.py` sebanyak **2.400 gambar** (`224x224` RGB) yang mencakup barcode 1D **EAN-13** dan **QR Code** secara seimbang:
- **Pembagian Data:** *Training* `1.680` gambar (`840` asli, `840` palsu), *Validation* `360` gambar (`180` asli, `180` palsu), dan *Testing* `360` gambar (`180` asli, `180` palsu).
- **Kelas Asli:** Kombinasi 40% citra digital bersih (*termasuk varian tight-fit*) dan 60% simulasi foto kamera ponsel (rotasi $\pm 8^\circ$, *affine shear* $\pm 0,06$, *directional glare* gradien cahaya, variasi kecerahan/kontras, dan *Gaussian noise*).
- **Kelas Palsu:** Simulasi cacat pemalsuan berupa resolusi rendah/buram (`blur_low_dpi`), garis terputus/tercoret (`broken_lines`), *ink speckle noise*, dan kontras pudar.

### 3.2 Konfigurasi Pelatihan Model
Pelatihan dijalankan melalui `scripts/train_model.py` selama **8 epoch** menggunakan *optimizer* **AdamW** (`lr = 6e-4`, `weight_decay = 1e-4`), `CrossEntropyLoss`, dan pemilihan bobot terbaik berdasarkan akurasi validasi tertinggi sebelum kalibrasi suhu pada *validation set*.

### 3.3 Implementasi Web MVP & Keamanan
Antarmuka web dibangun dengan **Streamlit** (`app.py`) berdesain klinis terang (*Swiss Clinical Precision*) dengan 4 tab utama: *Pemeriksaan Barcode*, *Katalog Database Obat*, *Riwayat Pemeriksaan* (ekspor `.csv`), dan *Evaluasi Model*. Untuk keamanan deployment publik, aplikasi menerapkan pembatasan ukuran unggahan (maks. 5 MB), *rate limiting* per sesi dan global per menit, serta penyimpanan `GROQ_API_KEY` melalui *server-side Secrets*.

---

## BAB 4. HASIL & PEMBAHASAN

### 4.1 Hasil Evaluasi Model MobileNetV2
Evaluasi pada **360 data uji** (180 `asli`, 180 `palsu`) menghasilkan metrik berikut (tercatat di `models/metrics.json`):

| Metrik Evaluasi | Nilai |
| :--- | :--- |
| **Test Accuracy** | **97,50%** (351/360 benar) |
| **Test Loss** | **0,0526** |
| **Best Validation Accuracy** | **98,89%** (Epoch 3 & 4) |
| **Optimal Calibration Temperature ($T$)** | **2,0774** |
| **Precision / Recall / F1 (`asli`)** | `0,9524` / `1,0000` / `0,9756` |
| **Precision / Recall / F1 (`palsu`)** | `1,0000` / `0,9500` / `0,9744` |
| **Confusion Matrix** (`[asli, palsu]`) | `[[180, 0], [9, 171]]` |

Seluruh **180 sampel asli** pada *test set* terdeteksi dengan *recall* **100%** (*zero false negative* pada kelas asli), sementara kelas `palsu` mencapai *precision* **100%**.

### 4.2 Uji Silang Sampel QR Baru (*Unseen*) & Fungsional MVP
- **10/10 QR Mentah Baru:** Seluruh 10 QR produk farmasi dari `data/qr_raw/pharmacy_product_qr_codes` yang belum pernah dilihat saat pelatihan terklasifikasi benar sebagai `asli`.
- **Skenario "Palsu Mulus":** Pada uji `qr_asli_mulus.png`, sistem menghasilkan `asli` (`99,96%`, terdaftar di registry → **TERVERIFIKASI ASLI**). Sebaliknya, pada `qr_palsu_mulus.png` (ID fiktif dengan cetakan tajam), model visual membaca skor mulus (`95,45%`), namun lapisan validasi registry menolaknya sehingga status akhir tetap **PALSU / TIDAK TERDAFTAR**.
- **Pengujian Otomatis (`AppTest`):** Pengujian antarmuka penuh mencakup halaman awal, pemindaian sampel (`Pilih Sampel Uji`), input manual EAN-13 (`8990001000005`), input NIE (`DKL2600100000A1` terdaftar dan `DKL9999999999Z9` tidak terdaftar), serta tombol preset 1-klik berjalan dengan **0 exception** dan **0 error**.

### 4.3 Diskusi & Keterbatasan Sistem
1. **Dataset Citra Sintetis:** Model saat ini dilatih menggunakan citra sintetis dengan augmentasi kamera realistis; pengumpulan dataset foto kemasan obat nyata di apotek akan semakin meningkatkan generalisasi di lapangan.
2. **Akses Data BPOM Real-Time:** Portal `cekbpom.pom.go.id` tidak menyediakan API publik terbuka untuk pengunduhan massal dan dilindungi mekanisme anti-bot/CAPTCHA. Oleh karena itu, MVP ini menggunakan basis data lokal (`11.825` obat) sebagai simulasi terstruktur dan secara eksplisit menyertakan *checklist* **Cek KLIK** serta tautan langsung ke portal resmi BPOM untuk verifikasi akhir.

---

## BAB 5. KESIMPULAN & PENGEMBANGAN LANJUTAN

### 5.1 Kesimpulan
MVP **Deteksi Keaslian Barcode Obat** berhasil menggabungkan *Computer Vision* (**MobileNetV2** + ROI + 3-View TTA + *Temperature Scaling* + **Grad-CAM**), validasi deterministik (`EAN-13`, pola `NIE BPOM`, dan basis data **11.825 obat**), serta asisten bahasa **Llama** untuk mendukung SDG #3 dalam pencegahan distribusi obat palsu. Model mencapai akurasi uji **97,50%**, **10/10** pada uji QR baru, dan telah terpasang daring pada Streamlit Community Cloud.

### 5.2 Pengembangan Lanjutan
1. Pengumpulan dataset foto kemasan obat nyata dari berbagai perangkat kamera ponsel.
2. Integrasi OCR untuk membaca teks Nomor Izin Edar (NIE) dan tanggal kedaluwarsa langsung dari foto kemasan.
3. Kemitraan API resmi dengan instansi regulator (BPOM) serta pengembangan aplikasi seluler lintas platform (Flutter).

---

## DAFTAR PUSTAKA

1. World Health Organization (WHO). (2024). *Substandard and falsified medical products — Fact Sheet*. Diakses dari https://www.who.int/news-room/fact-sheets/detail/substandard-and-falsified-medical-products
2. United Nations (UN). (2024). *Sustainable Development Goal 3: Ensure healthy lives and promote well-being for all at all ages*. Diakses dari https://sdgs.un.org/goals/goal3
3. Badan Pengawas Obat dan Makanan Republik Indonesia (BPOM RI). (2024). *Edukasi Cek KLIK (Kemasan, Label, Izin Edar, Kedaluwarsa) dan Portal Cek Produk BPOM*. Diakses dari https://cekbpom.pom.go.id/
4. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 4510–4520.
5. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626.
6. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 1321–1330.
7. Grattafiori, A., Dubey, A., Jauhri, A., et al. / Meta AI. (2024). The Llama 3 Herd of Models. *arXiv preprint arXiv:2407.21783*.
