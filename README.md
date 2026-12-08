# Deteksi Keaslian Barcode Obat (CNN MobileNetV2 + Llama)

Proyek tugas mata kuliah AI untuk mendeteksi keaslian barcode obat menggunakan **Computer Vision (MobileNetV2)**, **Database Referensi Obat** (`Medicine_Details.csv`), dan **Llama** sebagai asisten analisis hasil.

## Struktur Proyek
- `data/Medicine_Details.csv` — Dataset katalog obat asli.
- `data/Medicine_Details_with_Barcode.csv` — Database obat yang sudah dilengkapi barcode EAN-13 unik.
- `scripts/prepare_data.py` — Script pembuat database barcode & generator 1.000 gambar barcode (`train`/`val`/`test`) beserta `dataset/metadata.csv`.
- `scripts/train_model.py` — Script training & evaluasi **MobileNetV2** (menghasilkan `models/mobilenetv2_barcode.pth`, `models/confusion_matrix.png`, `models/training_history.png`, dan `models/metrics.json`).
- `app.py` — Aplikasi web **Streamlit** dengan integrasi **Llama** (Ollama lokal / Groq API).

## Cara Menjalankan
1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Siapkan database & generate dataset gambar:
   ```bash
   python scripts/prepare_data.py
   ```
3. Latih model MobileNetV2:
   ```bash
   python scripts/train_model.py
   ```
4. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```
5. (Opsional untuk Llama lokal) Pastikan [Ollama](https://ollama.com) berjalan dan model sudah ditarik:
   ```bash
   ollama run llama3.2
   ```
