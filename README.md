# Deteksi Teks Buatan AI vs Tulisan Manusia

Proyek **Machine Learning Final Exam** (Informatics Laboratory, Universitas Muhammadiyah Malang) untuk membangun aplikasi web berbasis AI yang dapat mengklasifikasikan apakah sebuah teks ditulis oleh **manusia** atau dihasilkan oleh **AI**, lengkap dengan perbandingan dua model *Deep Learning* (**BiLSTM** vs **DistilBERT**) serta fitur *Explainable AI* (**LIME**).

---

## 1. Project Description

Perkembangan *Large Language Models* (LLM) membuat teks buatan AI semakin sulit dibedakan dari tulisan manusia. Proyek ini bertujuan untuk:
- Mengembangkan sistem klasifikasi teks otomatis (**Human-Written** vs **AI-Generated**) menggunakan pendekatan *Deep Learning*.
- Membandingkan performa dua arsitektur berbeda: **BiLSTM** (berbasis *Recurrent Neural Network*) dan **DistilBERT** (berbasis *Transformer*).
- Memberikan transparansi hasil prediksi melalui **LIME (Local Interpretable Model-agnostic Explanations)** yang menyoroti kata-kata paling berpengaruh.
- Menyediakan antarmuka web responsif yang mudah digunakan untuk pengujian secara *real-time*.

### Sumber Dataset
- **Dataset:** AI vs Human Text (`AI_Human.csv`)
- **Sumber:** Kaggle — `shanegerami/ai-vs-human-text`
- **Jumlah Data yang Digunakan:** **60.000 data seimbang** (30.000 teks tulisan manusia dengan label `0` dan 30.000 teks buatan AI dengan label `1`), memenuhi syarat minimum 50.000 data teks.
- **Pembagian Data:** 80% Training (48.000), 10% Validation (6.000), dan 10% Testing (6.000) dengan *stratified split*.

---

## 2. Installation Steps

### 2.1 Struktur Repositori
```text
├── backend/
│   ├── app.py                # Server Flask API (/api/predict dan /api/metrics)
│   ├── Dockerfile            # Konfigurasi Docker (port 7860 untuk Hugging Face Spaces)
│   ├── requirements.txt      # Daftar dependensi Python
│   └── models/
│       ├── metrics.json      # Metrik evaluasi (Accuracy, Precision, Recall, F1-Score)
│       ├── cm_bilstm.png     # Confusion Matrix BiLSTM
│       └── cm_distilbert.png # Confusion Matrix DistilBERT
├── dataset/                  # Tempat menyimpan AI_Human.csv (diabaikan Git)
├── index.html                # Antarmuka web frontend
├── train_models.py           # Skrip training BiLSTM & DistilBERT
└── README.md
```

### 2.2 Menjalankan Secara Lokal (VS Code / Windows)

1. **Clone repositori dan buat virtual environment (Python 3.11):**
   ```powershell
   git clone [https://github.com/dickyput/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia.git](https://github.com/dickyput/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia.git)
   cd Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia
   python -m venv .venv
   ```

2. **Instal seluruh dependensi:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt pandas matplotlib seaborn accelerate
   ```

3. **Siapkan dataset & jalankan training model:**
   Letakkan file `AI_Human.csv` ke dalam folder `dataset/`, lalu jalankan:
   ```powershell
   .\.venv\Scripts\python.exe train_models.py
   ```
   > **Catatan:** Untuk *training* 60.000 data penuh, disarankan menggunakan GPU (seperti Google Colab T4), lalu mengekstrak hasil model (`bilstm_model.keras`, `tokenizer.pkl`, dan folder `distilbert/`) ke dalam folder `backend/models/`.

4. **Jalankan Backend Flask API (Terminal 1):**
   ```powershell
   .\.venv\Scripts\python.exe backend\app.py
   ```
   Server API berjalan di `http://127.0.0.1:5000`.

5. **Jalankan Frontend Web (Terminal 2):**
   ```powershell
   .\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
   ```
   Buka `http://127.0.0.1:8000` di browser dan pastikan kolom **URL Backend Flask API** terisi `http://127.0.0.1:5000`.

---

## 3. Model Description

Proyek ini membandingkan dua arsitektur *Deep Learning* untuk tugas klasifikasi biner teks:

### 3.1 BiLSTM (Bidirectional Long Short-Term Memory)
- **Framework:** TensorFlow / Keras.
- **Preprocessing:** *Lowercasing*, pembersihan spasi berlebih, tokenisasi dengan `MAX_WORDS = 20.000`, dan *padding* hingga `MAX_LEN = 200` token.
- **Arsitektur:** Layer `Embedding(20000, 64)` → `Bidirectional(LSTM(64))` → `Dropout(0.3)` → `Dense(32, relu)` → `Dropout(0.2)` → `Dense(1, sigmoid)`.
- **Konfigurasi Training:** Optimizer `Adam`, *loss* `binary_crossentropy`, `epochs = 5`, `batch_size = 128`.
- **Kelebihan:** Ringan dan cepat saat dijalankan pada CPU, mampu membaca konteks urutan kata dari dua arah (maju dan mundur).

### 3.2 DistilBERT (`distilbert-base-uncased`)
- **Framework:** PyTorch & Hugging Face Transformers.
- **Preprocessing:** Tokenisasi menggunakan `DistilBertTokenizerFast` dengan `truncation=True`, `padding=True`, dan `max_length=256`.
- **Arsitektur:** Model *Transformer* terkompresi hasil *knowledge distillation* dari BERT dengan lapisan klasifikasi biner (`num_labels=2`).
- **Konfigurasi Training:** `num_train_epochs = 2`, `per_device_train_batch_size = 32`, `per_device_eval_batch_size = 64`.
- **Kelebihan:** Mampu menangkap hubungan semantik dan konteks kalimat panjang secara mendalam melalui mekanisme *self-attention*.

### 3.3 Explainable AI (LIME)
- Menggunakan `LimeTextExplainer` untuk mengidentifikasi kata-kata kunci yang paling berkontribusi dalam menentukan apakah suatu teks diprediksi sebagai tulisan **Human** atau **AI-Generated**.

---

## 4. Results and Analysis

Evaluasi dilakukan pada **6.000 data uji (test set)** yang belum pernah dilihat oleh model selama proses pelatihan. Angka metrik lengkap juga tersimpan di `backend/models/metrics.json`.

### 4.1 Tabel Perbandingan Metrik Evaluasi

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **BiLSTM** | `lihat metrics.json` | `lihat metrics.json` | `lihat metrics.json` | `lihat metrics.json` |
| **DistilBERT** | `lihat metrics.json` | `lihat metrics.json` | `lihat metrics.json` | `lihat metrics.json` |

### 4.2 Confusion Matrix

| BiLSTM | DistilBERT |
| :---: | :---: |
| ![Confusion Matrix BiLSTM](backend/models/cm_bilstm.png) | ![Confusion Matrix DistilBERT](backend/models/cm_distilbert.png) |

### 4.3 Analisis Performa
- **DistilBERT** unggul dalam memahami konteks semantik yang kompleks dan gaya penulisan paragraf panjang berkat mekanisme *self-attention*, sehingga menghasilkan *false positive* dan *false negative* yang lebih rendah.
- **BiLSTM** menawarkan ukuran model yang jauh lebih ringkas dan waktu inferensi yang lebih cepat dibandingkan DistilBERT, namun keterbatasan panjang urutan kata (`MAX_LEN = 200`) membuatnya sedikit kurang sensitif terhadap pola kalimat panjang yang halus.

---

## 5. Live Demo Link
- **Frontend (GitHub Pages):** `https://dickyput.github.io/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia/`
- **Repositori GitHub:** `https://github.com/dickyput/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia`
- **Backend API:** Dijalankan melalui Flask (`backend/app.py`) secara lokal (`http://127.0.0.1:5000`), melalui *tunnel* `ngrok`, atau di-deploy pada Hugging Face Spaces (Docker SDK, port `7860`).
