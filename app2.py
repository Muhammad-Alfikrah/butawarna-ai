"""
app.py — ButaWarna.AI (Streamlit)
Aplikasi deteksi dini buta warna berbasis AI
"""

import streamlit as st
import requests
from PIL import Image
import os
import re

# ── Konfigurasi halaman ──────────────────────────────────────────
st.set_page_config(
    page_title="ButaWarna.AI",
    page_icon="👁️",
    layout="centered"
)

API_URL    = "http://localhost:8000"
PLATES_DIR = os.path.join(os.path.dirname(__file__), "assets", "plates")

# ── CSS light mode ───────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f8fafc; }
    .result-box { padding: 20px; border-radius: 12px; margin: 10px 0; }
    .normal-box  { background-color: #d1fae5; border-left: 5px solid #10b981; }
    .warning-box { background-color: #fef3c7; border-left: 5px solid #f59e0b; }
    .score-card  {
        background: white;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    h1, h2, h3, h4, p, li { color: #1e293b !important; }
    .stMetric label { color: #64748b !important; }

    /* ── Fix ukuran gambar plate ── */
    .plate-wrapper {
        display: flex;
        justify-content: center;
        margin: 12px 0;
    }
    .plate-wrapper img {
        width: 300px !important;
        height: 300px !important;
        border-radius: 50%;
        object-fit: cover;
    }
</style>
""", unsafe_allow_html=True)

# ── Helper ───────────────────────────────────────────────────────
@st.cache_data(ttl=10)
def check_backend():
    try:
        return requests.get(f"{API_URL}/", timeout=3).status_code == 200
    except:
        return False

@st.cache_data
def get_questions():
    try:
        return requests.get(f"{API_URL}/questions", timeout=3).json()["questions"]
    except:
        return None

def get_plate_image(plate_id):
    path = os.path.join(PLATES_DIR, f"plate_{plate_id:02d}.png")
    if os.path.exists(path):
        return Image.open(path)
    return None

# ── Session state ────────────────────────────────────────────────
for key, val in [("page","home"),("answers",{}),("result",None),("soal_index",0)]:
    if key not in st.session_state:
        st.session_state[key] = val

# ════════════════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════════════════
if st.session_state.page == "home":

    st.markdown("# ButaWarna.AI")
    st.markdown("**Deteksi Dini Buta Warna Berbasis Kecerdasan Buatan**")
    st.markdown("*Tes gratis, cepat, dan akurat cukup dari browser kamu*")
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Prevalensi Pria",  "8%",     help="Laki-laki buta warna di Indonesia")
    with col2: st.metric("Akurasi Model",    "100%", help="Akurasi model AI")
    with col3: st.metric("Jumlah Soal",      "25",     help="Berbasis prinsip Ishihara")

    st.divider()
    st.markdown("###  Apa itu Buta Warna?")
    st.info("""
    Buta warna adalah kondisi di mana seseorang kesulitan membedakan warna tertentu.
    Kondisi ini sering tidak disadari dan bisa berdampak pada pilihan karir.

    **Jenis yang dideteksi:**
    - 🔴 **Protanopia**  kesulitan melihat warna merah
    - 🟢 **Deuteranopia**  kesulitan melihat warna hijau
    - 🔵 **Tritanopia**  kesulitan melihat warna biru-kuning
    """)

    st.markdown("###  Cara Kerja")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown("1️\nLihat gambar pola titik")
    with c2: st.markdown("2️\nTebak angka yang terlihat")
    with c3: st.markdown("3️ \nAI analisis jawabanmu")
    with c4: st.markdown("4️ \nDapat hasil + rekomendasi")
    st.divider()

    if not check_backend():
        st.error("⚠️ Backend tidak aktif. Jalankan: `uvicorn main:app --reload --port 8000`")
    else:
        st.success("✅ Sistem siap digunakan")
        if st.button("Mulai Tes Sekarang", type="primary", use_container_width=True):
            st.session_state.page        = "test"
            st.session_state.answers     = {}
            st.session_state.soal_index  = 0
            st.rerun()

# ════════════════════════════════════════════════════════════════
# PAGE: TES
# ════════════════════════════════════════════════════════════════
elif st.session_state.page == "test":

    questions = get_questions()
    if not questions:
        st.error("Gagal memuat soal. Pastikan backend aktif.")
        st.stop()

    total = len(questions)
    idx   = st.session_state.soal_index

    st.progress(idx / total, text=f"Soal {idx + 1} dari {total}")

    if idx < total:
        q = questions[idx]

        if idx < 10:   kat = "🔴 Kategori Merah"
        elif idx < 20: kat = "🟢 Kategori Hijau"
        else:          kat = "🔵 Kategori Biru-Kuning"

        st.markdown(f"### Soal {idx + 1}")
        st.caption(kat)

        # ── Tampilkan gambar plate — ukuran tetap 300×300 px ──
        plate_img = get_plate_image(idx + 1)
        if plate_img:
            # Resize ke 300px sebelum ditampilkan supaya tidak bergantung container
            plate_img_resized = plate_img.resize((300, 300), Image.LANCZOS)

            col_left, col_mid, col_right = st.columns([1, 2, 1])
            with col_mid:
                st.image(
                    plate_img_resized,
                    caption=f"Plate #{idx + 1}",
                    use_container_width=False,   # ← KUNCI: jangan ikuti lebar container
                    width=300                    # ← Ukuran tetap 300px
                )
        else:
            st.warning("Gambar plate tidak ditemukan.")

        st.markdown(f"**{q['question']}**")
        st.caption("Ketik angka yang kamu lihat. Jika tidak terlihat sama sekali, ketik **0**")

        prev_ans = st.session_state.answers.get(idx, "")
        jawaban  = st.text_input("Jawaban kamu:", value=prev_ans, key=f"jawaban_{idx}", placeholder="Contoh: 12")

        col1, col2 = st.columns(2)
        with col1:
            if idx > 0:
                if st.button("⬅ Kembali", use_container_width=True):
                    st.session_state.soal_index -= 1
                    st.rerun()
        with col2:
            label_btn = "Selanjutnya " if idx < total - 1 else " Lihat Hasil"
            if st.button(label_btn, type="primary", use_container_width=True):
                if not jawaban.strip():
                    st.warning("Isi jawaban dulu ya!")
                else:
                    st.session_state.answers[idx] = jawaban.strip()
                    if idx < total - 1:
                        st.session_state.soal_index += 1
                        st.rerun()
                    else:
                        answers_list = [st.session_state.answers.get(i, "0") for i in range(total)]
                        with st.spinner(" AI sedang menganalisis jawaban kamu..."):
                            try:
                                r = requests.post(
                                    f"{API_URL}/predict",
                                    json={"answers": answers_list},
                                    timeout=10
                                )
                                st.session_state.result = r.json()
                                st.session_state.page   = "result"
                                st.rerun()
                            except Exception as e:
                                st.error(f"Gagal menghubungi API: {e}")

# ════════════════════════════════════════════════════════════════
# PAGE: HASIL
# ════════════════════════════════════════════════════════════════
elif st.session_state.page == "result":

    result = st.session_state.result
    if not result:
        st.error("Tidak ada hasil.")
        if st.button("Kembali"):
            st.session_state.page = "home"
            st.rerun()
        st.stop()

    st.markdown("##  Hasil Tes Buta Warna")
    st.divider()

    label  = result["label"]
    status = result["status"]
    conf   = result["confidence"]
    desc   = result["description"]
    scores = result["score_per_category"]
    rec    = result["recommended_careers"]
    avoid  = result["avoid_careers"]

    box_class = "normal-box" if label == 0 else "warning-box"
    icon      = "✅" if label == 0 else "⚠️"

    st.markdown(f"""
    <div class="result-box {box_class}">
        <h2>{icon} {status}</h2>
        <p>{desc}</p>
        <p><b>Tingkat Kepercayaan AI: {conf}%</b></p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("###  Skor Per Kategori Warna")

    c1, c2, c3 = st.columns(3)
    for col, emoji, key, label_text in [
        (c1, "🔴", "merah",       "Merah"),
        (c2, "🟢", "hijau",       "Hijau"),
        (c3, "🔵", "biru_kuning", "Biru-Kuning"),
    ]:
        with col:
            st.markdown(f"""
            <div class="score-card">
                <h4>{emoji} {label_text}</h4>
                <h2>{scores[key]}</h2>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("###  Rekomendasi Karir")

    if rec:
        st.success("**Karir yang Sesuai:**")
        cols = st.columns(3)
        for i, k in enumerate(rec):
            with cols[i % 3]: st.markdown(f"• {k}")

    if avoid:
        st.warning("**Karir yang Perlu Dipertimbangkan:**")
        cols = st.columns(3)
        for i, k in enumerate(avoid):
            with cols[i % 3]: st.markdown(f"• {k}")

    st.divider()

    # ── LLM Feedback ─────────────────────────────────────────────
    st.markdown("###  Analisis AI Lengkap")
    st.caption("Penjelasan mendalam berbasis referensi ilmiah dan regulasi resmi")

    if "llm_feedback" not in st.session_state:
        st.session_state.llm_feedback = None

    if st.session_state.llm_feedback:
        def clean_markdown(text):
            text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
            return text
        st.markdown(clean_markdown(st.session_state.llm_feedback))
    else:
        if st.button("🔍 Generate Analisis AI", type="secondary", use_container_width=True):
            with st.spinner(" AI sedang menganalisis hasil tes kamu..."):
                try:
                    r = requests.post(
                        f"{API_URL}/feedback",
                        json={
                            "label":              result["label"],
                            "status":             result["status"],
                            "confidence":         result["confidence"],
                            "score_per_category": result["score_per_category"],
                        },
                        timeout=30
                    )
                    st.session_state.llm_feedback = r.json().get("feedback", "Feedback tidak tersedia.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Gagal generate feedback: {e}")

    st.divider()
    st.caption("⚠️ **Disclaimer:** Hasil ini hanya sebagai skrining awal dan tidak menggantikan diagnosis medis profesional.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button(" Tes Ulang", use_container_width=True):
            st.session_state.page    = "home"
            st.session_state.answers = {}
            st.session_state.result  = None
            st.rerun()
    with c2:
        result_text = f"""Hasil Tes ButaWarna.AI
Status     : {status}
Confidence : {conf}%
Deskripsi  : {desc}

Skor:
- Merah      : {scores['merah']}
- Hijau      : {scores['hijau']}
- Biru-Kuning: {scores['biru_kuning']}

Rekomendasi karir: {', '.join(rec)}
"""
        st.download_button(" Download Hasil", data=result_text,
                           file_name="hasil_butawarna_ai.txt",
                           mime="text/plain", use_container_width=True)