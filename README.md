# Deteksi Teks Buatan AI dan Tulisan Manusia (BiLSTM vs. DistilBERT)

## 1. Project Description
Proyek ini bertujuan membangun aplikasi Web AI untuk mendeteksi apakah sebuah teks atau esai ditulis oleh manusia atau dihasilkan oleh AI. Proyek menggunakan 60.000 sampel data seimbang (30.000 Human, 30.000 AI) dari dataset [AI vs Human Text (Kaggle)](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text).

## 2. Installation Steps
1. Unduh dataset `AI_Human.csv` dari Kaggle dan letakkan di folder `dataset/`.
2. Jalankan training model (disarankan menggunakan Google Colab dengan GPU):
```bash
python train_models.py
```
3. Instal dependensi backend dan jalankan server Flask:
```bash
cd backend
pip install -r requirements.txt
python app.py
```
4. Buka `index.html` di browser atau akses melalui GitHub Pages yang sudah terhubung ke URL backend Flask.

## 3. Model Description
- **BiLSTM (Bidirectional LSTM):** Membaca urutan token teks secara dua arah (maju dan mundur) dengan layer Embedding dan Dropout untuk mencegah *overfitting*.
- **DistilBERT:** Model berbasis arsitektur Transformer (*pre-trained*) yang mampu menangkap konteks semantik dan pola kalimat khas AI dengan akurasi tinggi.
- **Explainable AI (LIME):** Menyorot kata-kata kunci yang paling berkontribusi terhadap hasil prediksi AI maupun Manusia pada antarmuka web.

## 4. Results and Analysis
*(Perbarui tabel berikut sesuai hasil file `backend/models/metrics.json` dan tampilkan gambar `cm_bilstm.png` serta `cm_distilbert.png` setelah training selesai)*

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| BiLSTM | ...% | ...% | ...% | ...% |
| DistilBERT | ...% | ...% | ...% | ...% |

## 5. Live Demo Link
- **Frontend (GitHub Pages):** `https://dickyput.github.io/Deteksi-Teks-Buatan-AI-dan-Tulisan-Manusia/`
