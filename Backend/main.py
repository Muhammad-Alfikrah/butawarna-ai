"""
main.py — Backend ButaWarna.AI
FastAPI REST API untuk prediksi buta warna

Endpoint:
  GET  /            → health check
  GET  /questions   → ambil 25 soal tes
  POST /predict     → kirim jawaban, dapat hasil prediksi
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
import os

# ── Load model ───────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR   = os.path.join(BASE_DIR, "..", "ml")

model       = joblib.load(os.path.join(ML_DIR, "model.pkl"))
label_names = joblib.load(os.path.join(ML_DIR, "label_names.pkl"))

# ── App ──────────────────────────────────────────────────────────
app = FastAPI(
    title="ButaWarna.AI API",
    description="API deteksi buta warna berbasis AI",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Data soal (25 soal berbasis prinsip Ishihara) ────────────────
QUESTIONS = [
    # Soal merah (0-9)
    {"id": 1,  "category": "merah",       "image_hint": "plate_01", "question": "Angka berapa yang kamu lihat?", "correct_answer": "12"},
    {"id": 2,  "category": "merah",       "image_hint": "plate_02", "question": "Angka berapa yang kamu lihat?", "correct_answer": "8"},
    {"id": 3,  "category": "merah",       "image_hint": "plate_03", "question": "Angka berapa yang kamu lihat?", "correct_answer": "29"},
    {"id": 4,  "category": "merah",       "image_hint": "plate_04", "question": "Angka berapa yang kamu lihat?", "correct_answer": "5"},
    {"id": 5,  "category": "merah",       "image_hint": "plate_05", "question": "Angka berapa yang kamu lihat?", "correct_answer": "3"},
    {"id": 6,  "category": "merah",       "image_hint": "plate_06", "question": "Angka berapa yang kamu lihat?", "correct_answer": "15"},
    {"id": 7,  "category": "merah",       "image_hint": "plate_07", "question": "Angka berapa yang kamu lihat?", "correct_answer": "74"},
    {"id": 8,  "category": "merah",       "image_hint": "plate_08", "question": "Angka berapa yang kamu lihat?", "correct_answer": "6"},
    {"id": 9,  "category": "merah",       "image_hint": "plate_09", "question": "Angka berapa yang kamu lihat?", "correct_answer": "45"},
    {"id": 10, "category": "merah",       "image_hint": "plate_10", "question": "Angka berapa yang kamu lihat?", "correct_answer": "7"},
    # Soal hijau (10-19)
    {"id": 11, "category": "hijau",       "image_hint": "plate_11", "question": "Angka berapa yang kamu lihat?", "correct_answer": "16"},
    {"id": 12, "category": "hijau",       "image_hint": "plate_12", "question": "Angka berapa yang kamu lihat?", "correct_answer": "73"},
    {"id": 13, "category": "hijau",       "image_hint": "plate_13", "question": "Angka berapa yang kamu lihat?", "correct_answer": "2"},
    {"id": 14, "category": "hijau",       "image_hint": "plate_14", "question": "Angka berapa yang kamu lihat?", "correct_answer": "35"},
    {"id": 15, "category": "hijau",       "image_hint": "plate_15", "question": "Angka berapa yang kamu lihat?", "correct_answer": "96"},
    {"id": 16, "category": "hijau",       "image_hint": "plate_16", "question": "Angka berapa yang kamu lihat?", "correct_answer": "54"},
    {"id": 17, "category": "hijau",       "image_hint": "plate_17", "question": "Angka berapa yang kamu lihat?", "correct_answer": "21"},
    {"id": 18, "category": "hijau",       "image_hint": "plate_18", "question": "Angka berapa yang kamu lihat?", "correct_answer": "9"},
    {"id": 19, "category": "hijau",       "image_hint": "plate_19", "question": "Angka berapa yang kamu lihat?", "correct_answer": "63"},
    {"id": 20, "category": "hijau",       "image_hint": "plate_20", "question": "Angka berapa yang kamu lihat?", "correct_answer": "38"},
    # Soal biru-kuning (20-24)
    {"id": 21, "category": "biru_kuning", "image_hint": "plate_21", "question": "Angka berapa yang kamu lihat?", "correct_answer": "13"},
    {"id": 22, "category": "biru_kuning", "image_hint": "plate_22", "question": "Angka berapa yang kamu lihat?", "correct_answer": "42"},
    {"id": 23, "category": "biru_kuning", "image_hint": "plate_23", "question": "Angka berapa yang kamu lihat?", "correct_answer": "57"},
    {"id": 24, "category": "biru_kuning", "image_hint": "plate_24", "question": "Angka berapa yang kamu lihat?", "correct_answer": "18"},
    {"id": 25, "category": "biru_kuning", "image_hint": "plate_25", "question": "Angka berapa yang kamu lihat?", "correct_answer": "66"},
]

# Rekomendasi karir berdasarkan hasil
CAREER_RECOMMENDATIONS = {
    0: {
        "status": "Normal",
        "description": "Penglihatan warna kamu normal. Kamu dapat memilih karir apapun tanpa batasan penglihatan warna.",
        "recommended": ["Pilot", "Dokter", "Desainer Grafis", "Fotografer", "Arsitek", "Semua bidang lainnya"],
        "avoid": []
    },
    1: {
        "status": "Protanopia",
        "description": "Kamu mengalami kesulitan membedakan warna merah. Ini adalah jenis buta warna yang paling umum.",
        "recommended": ["Programmer", "Akuntan", "Penulis", "Musisi", "Matematikawan", "Pengacara"],
        "avoid": ["Pilot", "Masinis", "Desainer Grafis", "Dokter Bedah"]
    },
    2: {
        "status": "Deuteranopia",
        "description": "Kamu mengalami kesulitan membedakan warna hijau. Sering disebut 'buta warna merah-hijau'.",
        "recommended": ["Programmer", "Akuntan", "Penulis", "Musisi", "Analis Data", "Konsultan"],
        "avoid": ["Pilot", "Masinis", "Desainer Grafis", "Dokter Bedah"]
    },
    3: {
        "status": "Tritanopia",
        "description": "Kamu mengalami kesulitan membedakan warna biru dan kuning. Jenis ini lebih jarang terjadi.",
        "recommended": ["Programmer", "Akuntan", "Penulis", "Musisi", "Peneliti", "Engineer"],
        "avoid": ["Desainer Interior", "Fotografer", "Desainer Grafis"]
    }
}

# ── Schema ───────────────────────────────────────────────────────
class AnswerRequest(BaseModel):
    answers: List[str]  # 25 jawaban dari user

class PredictResponse(BaseModel):
    label: int
    status: str
    description: str
    confidence: float
    score_per_category: dict
    recommended_careers: List[str]
    avoid_careers: List[str]

# ── Endpoints ────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "ButaWarna.AI API aktif 👁️", "version": "1.0.0"}


@app.get("/questions")
def get_questions():
    """Ambil daftar 25 soal tes buta warna"""
    return {
        "total": len(QUESTIONS),
        "questions": QUESTIONS
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: AnswerRequest):
    """
    Kirim 25 jawaban user, dapatkan hasil prediksi buta warna.
    answers: list of 25 string (jawaban user per soal)
    """
    if len(req.answers) != 25:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Harus ada tepat 25 jawaban")

    # Bandingkan jawaban user dengan kunci jawaban
    responses = []
    for i, (q, ans) in enumerate(zip(QUESTIONS, req.answers)):
        correct = 1 if ans.strip() == q["correct_answer"] else 0
        responses.append(correct)

    # Hitung skor per kategori
    score_merah       = sum(responses[0:10])
    score_hijau       = sum(responses[10:20])
    score_biru_kuning = sum(responses[20:25])

    # Prediksi model
    X_input = np.array(responses).reshape(1, -1)
    pred_label    = int(model.predict(X_input)[0])
    pred_proba    = model.predict_proba(X_input)[0]
    confidence    = float(pred_proba[pred_label])

    rec = CAREER_RECOMMENDATIONS[pred_label]

    return PredictResponse(
        label=pred_label,
        status=rec["status"],
        description=rec["description"],
        confidence=round(confidence * 100, 2),
        score_per_category={
            "merah":       f"{score_merah}/10",
            "hijau":       f"{score_hijau}/10",
            "biru_kuning": f"{score_biru_kuning}/5"
        },
        recommended_careers=rec["recommended"],
        avoid_careers=rec["avoid"]
    )


# ── LLM Feedback Endpoint ────────────────────────────────────────
from llm import generate_feedback

class FeedbackRequest(BaseModel):
    label: int
    status: str
    confidence: float
    score_per_category: dict

@app.post("/feedback")
def get_feedback(req: FeedbackRequest):
    """
    Generate feedback LLM berbasis hasil prediksi.
    Menjelaskan kondisi medis + rekomendasi karir berbasis referensi ilmiah.
    """
    try:
        feedback = generate_feedback(
            label=req.label,
            status=req.status,
            confidence=req.confidence,
            score_per_category=req.score_per_category
        )
        return {"feedback": feedback}
    except Exception as e:
        return {"feedback": f"Feedback tidak tersedia saat ini: {str(e)}"}