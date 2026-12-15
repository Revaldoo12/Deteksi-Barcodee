# FORM OF CONTRIBUTORSHIP
## Project Assessment of Learning (AoL) — COSC6076060: Artificial Intelligence

- **Universitas:** BINUS University @Medan
- **Kelompok:** Kelompok 2
- **Topik SDG:** SDG #3 — *Good Health and Well-Being* (*Fake Medicine Distribution*)
- **Judul Proyek:** Sistem Deteksi Keaslian Barcode & QR Code Obat Berbasis Computer Vision (MobileNetV2), Validasi Database-NIE, dan LLM (Llama)
- **Tautan MVP:** https://deteksi-barcodee-hyhlzqtu2kcvnba4frg7ks.streamlit.app
- **Repositori:** https://github.com/Revaldoo12/Deteksi-Barcodee

---

### Rincian Kontribusi Anggota Kelompok

*(Catatan: Persentase dan rincian di bawah dapat disesuaikan kembali apabila diperlukan sebelum ditandatangani oleh seluruh anggota).*

| No | Nama Lengkap | NIM | Peran Utama | Rincian Kontribusi dalam Pengembangan Proyek | Porsi |
| :-: | :--- | :--- | :--- | :--- | :-: |
| **1** | **Frederick Wensley L** | `2902639800` | *Problem Research & Domain Context* | Riset data WHO terkait obat palsu/substandar, pemetaan masalah ke SDG #3, studi edukasi Cek KLIK BPOM, penyusunan latar belakang masalah dan referensi ilmiah laporan PKM-KC. | 20% |
| **2** | **Louis Alonso** | `2902701552` | *Data Preparation & Validation Logic* | Kurasi dataset katalog obat (`11.825` produk), desain generator dataset sintetis EAN-13 & QR (`2.400` citra) beserta augmentasi kamera (*shear*, *glare*, *noise*), serta perancangan validasi *checksum* EAN-13 & format NIE BPOM. | 20% |
| **3** | **Revaldo Jorgen Huang** | `2902634680` | *AI Lead & Full-Stack Deployment* | Perancangan arsitektur hibrida 3-lapis, *training* & kalibrasi *MobileNetV2* (*Temperature Scaling*, 3-View TTA, Grad-CAM XAI, ekspor TorchScript), integrasi API Llama (Groq/Ollama), pengamanan aplikasi, dan deployment ke Streamlit Cloud. | 20% |
| **4** | **Reino Brillian Toka** | `2902643003` | *UI/UX Design & Presentation Deck* | Perancangan antarmuka klinis web (*Swiss Clinical Precision*), desain alur penggunaan 4 langkah, penyusunan slide presentasi Kelompok 2, serta perapian materi visual demonstrasi MVP. | 20% |
| **5** | **Sarawana Suraj** | `2902691186` | *Quality Assurance & Documentation* | Pengujian fungsional MVP (*AppTest*, uji skenario asli vs palsu mulus, uji kode EAN-13 & NIE), penyusunan *Instruction Manual* (`README.md`), serta finalisasi laporan PKM-KC dan *Form of Contributorship*. | 20% |
| | | | | **Total Kontribusi** | **100%** |

---

### Pernyataan Persetujuan Anggota Kelompok
Kami yang bertanda tangan di bawah ini menyatakan bahwa rincian kontribusi di atas adalah benar, disusun berdasarkan kontribusi nyata masing-masing anggota selama pengerjaan proyek, dan telah disepakati bersama oleh seluruh anggota Kelompok 2.

| No | Nama Anggota | NIM | Tanda Tangan | Tanggal |
| :-: | :--- | :--- | :---: | :---: |
| 1 | Frederick Wensley L | `2902639800` | ______________________ | ____ / ____ / 2026 |
| 2 | Louis Alonso | `2902701552` | ______________________ | ____ / ____ / 2026 |
| 3 | Revaldo Jorgen Huang | `2902634680` | ______________________ | ____ / ____ / 2026 |
| 4 | Reino Brillian Toka | `2902643003` | ______________________ | ____ / ____ / 2026 |
| 5 | Sarawana Suraj | `2902691186` | ______________________ | ____ / ____ / 2026 |
