import os
import re
from typing import List
import torch
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(
    title="Judol Filter Backend API",
    description="REST API klasifikasi promosi judi online menggunakan IndoBERT untuk frontend Streamlit.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Deteksi otomatis lokasi folder 'model'
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR  = os.path.dirname(CURRENT_DIR)

if os.path.exists(os.path.join(CURRENT_DIR, "model")):
    MODEL_PATH = os.path.join(CURRENT_DIR, "model")
elif os.path.exists(os.path.join(PARENT_DIR, "model")):
    MODEL_PATH = os.path.join(PARENT_DIR, "model")
else:
    raise FileNotFoundError(
        f"Folder 'model' tidak ditemukan di {CURRENT_DIR} maupun {PARENT_DIR}"
    )

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model_nlp = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model_nlp.to(device)
model_nlp.eval()


# --- Schema Request & Response ---
class PredictRequest(BaseModel):
    text: str = Field(..., description="Teks pesan atau hasil ekstraksi OCR")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Batas skor minimum untuk dianggap promosi judi")


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., description="Daftar teks dari beberapa frame video")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    label: int
    status: str
    non_promosi_score: float
    promosi_score: float


# --- Fungsi Preprocessing & Inferensi ---
def normalize(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r'!+', '!', text)
    text = re.sub(r'\?+', '?', text)
    text = re.sub(r'\.+', '.', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def run_model(text: str, threshold: float = 0.5) -> dict:
    clean_text = normalize(text)
    if not clean_text:
        return {
            "label": 0,
            "status": "AMAN",
            "non_promosi_score": 1.0,
            "promosi_score": 0.0,
        }

    inputs = tokenizer(
        clean_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model_nlp(**inputs)

    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    non_promosi_score = float(probs[0])
    promosi_score     = float(probs[1])
    is_judi           = promosi_score >= threshold

    return {
        "label": 1 if is_judi else 0,
        "status": "PROMOSI JUDI" if is_judi else "AMAN",
        "non_promosi_score": non_promosi_score,
        "promosi_score": promosi_score,
    }


# --- Endpoints ---
@app.get("/health")
def health_check():
    return {
        "status": "online",
        "device": str(device),
        "model_path": MODEL_PATH
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    return run_model(req.text, req.threshold)


@app.post("/predict/batch", response_model=List[PredictResponse])
def predict_batch(req: BatchPredictRequest):
    return [run_model(t, req.threshold) for t in req.texts]