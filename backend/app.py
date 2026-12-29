import os
import json
import pickle
import numpy as np
import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from lime.lime_text import LimeTextExplainer

app = Flask(__name__)
CORS(app)

# Path direktori proyek dan folder models
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
MODELS_DIR = os.path.join(BACKEND_DIR, "models")

MAX_LEN = 200
CLASS_NAMES = ["Human-Written", "AI-Generated"]

# Load model BiLSTM & Tokenizer
bilstm_model = None
tokenizer = None
try:
    bilstm_path = os.path.join(MODELS_DIR, "bilstm_model.keras")
    tokenizer_path = os.path.join(MODELS_DIR, "tokenizer.pkl")
    if os.path.exists(bilstm_path) and os.path.exists(tokenizer_path):
        bilstm_model = load_model(bilstm_path)
        with open(tokenizer_path, "rb") as f:
            tokenizer = pickle.load(f)
except Exception as e:
    print(f"[WARNING] Gagal memuat BiLSTM: {e}")

# Load model DistilBERT & Tokenizer
distilbert_model = None
distilbert_tokenizer = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    distilbert_dir = os.path.join(MODELS_DIR, "distilbert")
    if os.path.isdir(distilbert_dir):
        distilbert_tokenizer = DistilBertTokenizerFast.from_pretrained(distilbert_dir)
        distilbert_model = DistilBertForSequenceClassification.from_pretrained(distilbert_dir)
        distilbert_model.to(device)
        distilbert_model.eval()
except Exception as e:
    print(f"[WARNING] Gagal memuat DistilBERT: {e}")

explainer = LimeTextExplainer(class_names=CLASS_NAMES)


def predict_bilstm_proba(texts):
    seqs = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    preds = bilstm_model.predict(padded, verbose=0).flatten()
    return np.vstack([1.0 - preds, preds]).T


def predict_distilbert_proba(texts):
    inputs = distilbert_tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        outputs = distilbert_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
    return probs


# Rute utama: langsung tampilkan halaman web index.html
@app.route("/", methods=["GET"])
def home():
    return send_from_directory(ROOT_DIR, "index.html")


# Rute cek status API (sebelumnya di "/")
@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "status": "ok",
        "message": "AI vs Human Text Detection API Ready",
        "bilstm_loaded": bilstm_model is not None,
        "distilbert_loaded": distilbert_model is not None
    })


@app.route("/api/metrics", methods=["GET"])
def metrics():
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        return jsonify({"error": "File metrics.json tidak ditemukan"}), 404
    with open(metrics_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True) or {}
    text = str(data.get("text", "")).strip()
    model_name = str(data.get("model", "bilstm")).lower()
    use_lime = bool(data.get("use_lime", True))

    if not text:
        return jsonify({"error": "Teks tidak boleh kosong"}), 400

    if model_name == "bilstm":
        if bilstm_model is None or tokenizer is None:
            return jsonify({"error": "Model BiLSTM belum dimuat"}), 500
        proba = predict_bilstm_proba([text])[0]
        predict_fn = predict_bilstm_proba
    elif model_name == "distilbert":
        if distilbert_model is None or distilbert_tokenizer is None:
            return jsonify({"error": "Model DistilBERT belum dimuat"}), 500
        proba = predict_distilbert_proba([text])[0]
        predict_fn = predict_distilbert_proba
    else:
        return jsonify({"error": f"Model '{model_name}' tidak dikenal"}), 400

    prob_human = round(float(proba[0]) * 100, 2)
    prob_ai = round(float(proba[1]) * 100, 2)
    label = "AI-Generated" if prob_ai >= prob_human else "Human-Written"

    lime_result = []
    if use_lime:
        try:
            exp = explainer.explain_instance(
                text,
                predict_fn,
                num_features=8,
                num_samples=100
            )
            lime_result = [
                {"word": word, "weight": round(float(weight), 4)}
                for word, weight in exp.as_list()
            ]
        except Exception as e:
            print(f"[WARNING] LIME gagal: {e}")

    return jsonify({
        "model": model_name,
        "label": label,
        "prob_human": prob_human,
        "prob_ai": prob_ai,
        "lime": lime_result
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
