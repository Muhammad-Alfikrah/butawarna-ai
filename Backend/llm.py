"""
llm.py — LLM Feedback Generator menggunakan Groq
Menghasilkan penjelasan medis + rekomendasi karir berbasis referensi ilmiah
"""

import os
from pathlib import Path
from groq import Groq

# Auto load .env dari root project
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ── Referensi ilmiah per jenis buta warna ────────────────────────
REFERENCES = {
    0: {
        "kondisi": "penglihatan warna normal",
        "referensi": [
            "WHO (2019) - Visual Standards for Occupational Health",
            "American Academy of Ophthalmology (2022) - Color Vision",
        ]
    },
    1: {
        "kondisi": "Protanopia (buta warna merah)",
        "referensi": [
            "Birch (2012) - Worldwide prevalence of red-green color deficiency. JOSA",
            "ICAO Annex 1 (2018) - Personnel Licensing: pilot color vision standards",
            "Peraturan Kemenhub RI No. PM 78 Tahun 2017 - Standar Kesehatan Pengemudi",
            "Cole (2004) - Occupational requirements for color vision. Ophthalmic Physiol Opt",
        ]
    },
    2: {
        "kondisi": "Deuteranopia (buta warna hijau)",
        "referensi": [
            "Birch (2012) - Worldwide prevalence of red-green color deficiency. JOSA",
            "ICAO Annex 1 (2018) - Personnel Licensing: pilot color vision standards",
            "Peraturan Kemenhub RI No. PM 78 Tahun 2017 - Standar Kesehatan Pengemudi",
            "Cole (2004) - Occupational requirements for color vision. Ophthalmic Physiol Opt",
        ]
    },
    3: {
        "kondisi": "Tritanopia (buta warna biru-kuning)",
        "referensi": [
            "Sharpe et al. (1999) - Blue cone monochromacy. Prog Retin Eye Res",
            "Cole (2004) - Occupational requirements for color vision. Ophthalmic Physiol Opt",
            "Kemenkes RI (2020) - Standar Pemeriksaan Kesehatan Mata",
        ]
    }
}


def generate_feedback(label: int, status: str, confidence: float, score_per_category: dict) -> str:
    ref       = REFERENCES.get(label, REFERENCES[0])
    refs_text = "\n".join([f"- {r}" for r in ref["referensi"]])
    skor_text = (
        f"Merah: {score_per_category.get('merah','?')}, "
        f"Hijau: {score_per_category.get('hijau','?')}, "
        f"Biru-Kuning: {score_per_category.get('biru_kuning','?')}"
    )

    prompt = f"""Kamu adalah asisten medis yang ahli di bidang oftalmologi dan kesehatan mata.
Berikan penjelasan yang informatif, empatik, dan berbasis bukti ilmiah dalam Bahasa Indonesia.

Data hasil tes buta warna pengguna:
- Diagnosis: {status} ({ref['kondisi']})
- Tingkat kepercayaan AI: {confidence}%
- Skor per kategori: {skor_text}

Referensi ilmiah yang relevan:
{refs_text}

Tulis feedback dalam format berikut (gunakan emoji yang sesuai):

Penjelasan Kondisi
[Jelaskan apa itu {ref['kondisi']} secara medis, penyebab, dan prevalensinya di Indonesia. 2-3 kalimat.]

Interpretasi Hasil Tes
[Interpretasikan skor per kategori warna. Jelaskan apa artinya skor tersebut. 2-3 kalimat.]

Implikasi Karir
[Jelaskan karir mana yang membutuhkan penglihatan warna normal dan mengapa, berdasarkan regulasi/standar yang berlaku. Sebutkan sumber referensinya. 3-4 kalimat.]

Langkah Selanjutnya
[Berikan 3 saran konkret yang bisa dilakukan pengguna setelah mengetahui hasil ini.]

Disclaimer
Hasil ini merupakan skrining awal berbasis AI dan tidak menggantikan diagnosis dokter mata profesional.

Gunakan bahasa yang mudah dipahami, tidak menghakimi, dan tetap positif."""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800,
        temperature=0.7,
    )
    return response.choices[0].message.content