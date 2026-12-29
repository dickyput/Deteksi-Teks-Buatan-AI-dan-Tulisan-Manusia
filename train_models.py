import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout

import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments

os.makedirs("backend/models", exist_ok=True)

# ==========================================
# 1. LOAD & SAMPLING 60.000 DATA SEIMBANG
# ==========================================
DATASET_PATH = "dataset/AI_Human.csv"  # Unduh dari Kaggle: shanegerami/ai-vs-human-text
if not os.path.exists(DATASET_PATH) and os.path.exists("AI_Human.csv"):
    DATASET_PATH = "AI_Human.csv"

df = pd.read_csv(DATASET_PATH)  # Kolom: 'text', 'generated' (0=Human, 1=AI)
df = df.dropna(subset=["text", "generated"])

df_human = df[df["generated"] == 0].sample(n=30000, random_state=42)
df_ai = df[df["generated"] == 1].sample(n=30000, random_state=42)
df_bal = pd.concat([df_human, df_ai]).sample(frac=1, random_state=42).reset_index(drop=True)

def clean_text(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()

df_bal["clean_text"] = df_bal["text"].apply(clean_text)

X_train, X_temp, y_train, y_temp = train_test_split(
    df_bal["clean_text"].values,
    df_bal["generated"].astype(int).values,
    test_size=0.2,
    random_state=42,
    stratify=df_bal["generated"].astype(int).values,
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp,
)

print(f"Dataset split -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

def evaluate_and_plot(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Human", "AI"], yticklabels=["Human", "AI"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"backend/models/cm_{name.lower()}.png")
    plt.close()
    print(f"\n=== CLASSIFICATION REPORT ({name}) ===")
    print(classification_report(y_true, y_pred, target_names=["Human", "AI"]))
    return {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
    }

# ==========================================
# 2. MODEL 1: BiLSTM (TensorFlow / Keras)
# ==========================================
MAX_WORDS, MAX_LEN = 20000, 200
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)
joblib.dump(tokenizer, "backend/models/tokenizer.pkl")

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN, padding="post", truncating="post")
X_val_seq = pad_sequences(tokenizer.texts_to_sequences(X_val), maxlen=MAX_LEN, padding="post", truncating="post")
X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN, padding="post", truncating="post")

bilstm = Sequential([
    Embedding(MAX_WORDS, 64, input_length=MAX_LEN),
    Bidirectional(LSTM(64)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid"),
])
bilstm.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
bilstm.fit(X_train_seq, y_train, validation_data=(X_val_seq, y_val), epochs=5, batch_size=128)
bilstm.save("backend/models/bilstm_model.keras")

y_pred_bilstm = (bilstm.predict(X_test_seq).flatten() > 0.5).astype(int)
metrics_bilstm = evaluate_and_plot(y_test, y_pred_bilstm, "BiLSTM")

# ==========================================
# 3. MODEL 2: DistilBERT (HuggingFace)
# ==========================================
bert_tok = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        self.enc = bert_tok(list(texts), truncation=True, padding=True, max_length=256)
        self.labels = list(labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

bert_model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=100,
    fp16=torch.cuda.is_available(),
)
trainer = Trainer(
    model=bert_model,
    args=args,
    train_dataset=TextDataset(X_train, y_train),
    eval_dataset=TextDataset(X_val, y_val),
)
trainer.train()

bert_model.save_pretrained("backend/models/distilbert")
bert_tok.save_pretrained("backend/models/distilbert")

preds_bert = np.argmax(trainer.predict(TextDataset(X_test, y_test)).predictions, axis=1)
metrics_bert = evaluate_and_plot(y_test, preds_bert, "DistilBERT")

# SIMPAN METRIK PERBANDINGAN
with open("backend/models/metrics.json", "w") as f:
    json.dump({"bilstm": metrics_bilstm, "distilbert": metrics_bert}, f, indent=2)

print("Selesai! Hasil evaluasi tersimpan di backend/models/metrics.json:", {"bilstm": metrics_bilstm, "distilbert": metrics_bert})
