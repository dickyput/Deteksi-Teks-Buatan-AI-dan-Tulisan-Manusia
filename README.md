# Deteksi Teks Buatan AI vs Tulisan Manusia

Proyek Machine Learning (Final Exam) untuk mengklasifikasikan apakah suatu teks ditulis oleh **manusia** atau dihasilkan oleh **AI**, lengkap dengan visualisasi penjelasan kata (**LIME**) dan perbandingan dua arsitektur model.

## 1. Fitur Utama
- **Dua Model Klasifikasi:** Membandingkan performa **BiLSTM** (TensorFlow/Keras) dan **DistilBERT** (Hugging Face Transformers).
- **Dataset Seimbang (60.000 Data):** 30.000 teks tulisan manusia dan 30.000 teks buatan AI (`AI_Human.csv`).
- **Explainable AI (LIME):** Menampilkan sorotan bobot kata yang paling memengaruhi hasil prediksi.
- **Antarmuka Web Interaktif:** Frontend HTML statis (`index.html`) yang terhubung ke backend Flask API (`backend/app.py`).
- **Evaluasi Model:** Menyertakan `metrics.json`, *confusion matrix* BiLSTM (`cm_bilstm.png`), dan DistilBERT (`cm_distilbert.png`).

## 2. Struktur Repositori
```text
├── backend/
│   ├── app.py                # Server Flask API & endpoint /api/predict + /api/metrics
│   ├── Dockerfile            # Konfigurasi Docker (port 7860 untuk Hugging Face Spaces)
│   ├── requirements.txt      # Daftar dependensi Python
│   └── models/
│       ├── metrics.json      # Metrik evaluasi (Accuracy, Precision, Recall, F1-Score)
│       ├── cm_bilstm.png     # Confusion Matrix BiLSTM
│       └── cm_distilbert.png # Confusion Matrix DistilBERT
├── dataset/                  # Tempat menyimpan AI_Human.csv (diabaikan Git)
├── index.html                # Frontend web deteksi teks
├── train_models.py           # Skrip training BiLSTM & DistilBERT
└── README.md
```

## 3. Cara Menjalankan Secara Lokal (VS Code / Windows)

### 3.1 Siapkan Environment & Dependensi
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt pandas matplotlib seaborn accelerate
```

### 3.2 Siapkan Dataset & Training Model
Letakkan `AI_Human.csv` di dalam folder `dataset/`, lalu jalankan:
```powershell
.\.venv\Scripts\python.exe train_models.py
```
> **Catatan:** Untuk *training* 60.000 data penuh, disarankan menggunakan GPU (seperti Google Colab T4) lalu mengekstrak hasil model (`bilstm_model.keras`, `tokenizer.pkl`, dan folder `distilbert/`) ke dalam `backend/models/`.

### 3.3 Jalankan Backend Flask (Terminal 1)
```powershell
.\.venv\Scripts\python.exe backend\app.py
```
Server API akan berjalan di `http://127.0.0.1:5000`.

### 3.4 Jalankan Frontend Web (Terminal 2)
```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
```
Buka `http://127.0.0.1:8000` di browser dan pastikan kolom **URL Backend Flask API** terisi `http://127.0.0.1:5000`.

## 4. Deployment Online
- **Frontend:** GitHub Pages (`index.html`).
- **Backend & Model Besar:** Hugging Face Spaces (Docker SDK, port `7860`). File bobot model (`*.keras`, `*.pkl`, dan `distilbert/`) diabaikan di GitHub karena batas ukuran 100 MB per file.

## 5. Live Demo Link
- **Frontend (GitHub Pages):** `https://dickyput.github.io/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia/`
- **Repositori GitHub:** `https://github.com/dickyput/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia`
