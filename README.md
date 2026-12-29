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
