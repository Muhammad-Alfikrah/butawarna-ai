#  ButaWarna.AI

Sistem deteksi dini buta warna berbasis AI yang dapat diakses melalui browser biasa.

## Struktur Project

```
butawarna-ai/
├── ml/
│   ├── dataset/                  ← dataset CSV
│   ├── generate_dataset.py       ← generate synthetic data
│   ├── train.py                  ← latih model
│   ├── model.pkl                 ← model terlatih (output)
│   └── label_names.pkl           ← mapping label (output)
├── backend/
│   └── main.py                   ← FastAPI REST API
├── frontend/                     ← React app (dikerjakan teman)
└── requirements.txt
```

## Cara Menjalankan

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset & latih model
```bash
cd ml
python generate_dataset.py
python train.py
```

### 3. Jalankan backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

API docs otomatis tersedia di: http://localhost:8000/docs

## 📡 API Endpoints

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| GET | `/` | Health check |
| GET | `/questions` | Ambil 25 soal tes |
| POST | `/predict` | Kirim jawaban, dapat hasil |

### Contoh request POST /predict
```json
{
  "answers": ["12","8","29","5","3","15","74","6","45","7",
              "16","73","2","35","96","54","21","9","63","38",
              "13","42","57","18","66"]
}
```

### Contoh response
```json
{
  "label": 0,
  "status": "Normal",
  "description": "Penglihatan warna kamu normal...",
  "confidence": 99.5,
  "score_per_category": {
    "merah": "10/10",
    "hijau": "10/10",
    "biru_kuning": "5/5"
  },
  "recommended_careers": ["Pilot", "Dokter", "Desainer Grafis"],
  "avoid_careers": []
}
```