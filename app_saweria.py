import os
import re
import urllib.parse
import torch
import numpy as np
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(
    page_title="Saweria Filter IndoBERT",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f172a; }
[data-testid="stHeader"]           { background: #0f172a; }
[data-testid="stSidebar"]          { background: #1e293b; }

section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
html, body, [class*="css"]         { font-family: "Segoe UI", sans-serif; color: #e2e8f0; }
h1,h2,h3,h4,h5,h6,p,label,div,span{ color: #e2e8f0 !important; }

.main-title {
    font-size: 42px !important;
    font-weight: 800 !important;
    color: #22c55e !important;
    margin-bottom: 4px !important;
    margin-top: 0 !important;
}
.sub-text {
    font-size: 16px !important;
    color: #94a3b8 !important;
    margin-bottom: 20px !important;
}
.sidebar-title {
    font-size: 26px !important;
    font-weight: 800 !important;
    color: #22c55e !important;
    margin-bottom: 16px !important;
}

.stTextInput input, .stTextArea textarea {
    background-color: #1e293b !important;
    color: #f1f5f9 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border: 1px solid #22c55e !important;
    box-shadow: 0 0 0 2px rgba(34,197,94,0.2) !important;
}

.stButton > button {
    background: #22c55e !important;
    color: #052e16 !important;
    border-radius: 8px !important;
    border: none !important;
    padding: 0.6rem 1.4rem !important;
    font-weight: 800 !important;
    font-size: 15px !important;
}
.stButton > button:hover {
    background: #16a34a !important;
}

.badge-safe  { background:#14532d; color:#86efac !important; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; }
.badge-block { background:#7f1d1d; color:#fca5a5 !important; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; }

.saweria-preview {
    background: #f5a623;
    border-radius: 10px;
    padding: 18px 22px;
    border: 3px solid #e08c00;
    margin-top: 12px;
}
.saweria-header {
    font-size: 15px !important;
    font-weight: 700 !important;
    color: #1a1a1a !important;
    margin-bottom: 6px !important;
}
.saweria-msg {
    font-size: 16px !important;
    font-weight: 700 !important;
    line-height: 1.5 !important;
    word-break: break-word !important;
}
.info-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
}
.block-container { padding-top: 1.5rem !important; }
</style>
""", unsafe_allow_html=True)

if "test_pesan" not in st.session_state:
    st.session_state["test_pesan"] = ""

# Deteksi otomatis sumber model (prioritas folder lokal jika ada, fallback ke Hugging Face Hub)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR  = os.path.dirname(CURRENT_DIR)
HF_MODEL_ID = "Svenxyy/Indobert-judol-filter"

if os.path.exists(os.path.join(CURRENT_DIR, "model")):
    MODEL_SOURCE = os.path.join(CURRENT_DIR, "model")
    SOURCE_LABEL = "Folder Lokal (`./model`)"
elif os.path.exists(os.path.join(PARENT_DIR, "model")):
    MODEL_SOURCE = os.path.join(PARENT_DIR, "model")
    SOURCE_LABEL = "Folder Lokal (`../model`)"
else:
    MODEL_SOURCE = HF_MODEL_ID
    SOURCE_LABEL = f"Hugging Face Hub (`{HF_MODEL_ID}`)"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Memuat model IndoBERT...")
def load_model(model_src: str):
    tok = AutoTokenizer.from_pretrained(model_src)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        model_src,
        low_cpu_mem_usage=True
    )
    mdl.to(device)
    mdl.eval()
    return tok, mdl


tokenizer, nlp_model = load_model(MODEL_SOURCE)


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r'!+', '!', text)
    text = re.sub(r'\?+', '?', text)
    text = re.sub(r'\.+', '.', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def extract_stream_key(raw_input: str) -> str:
    """Mendukung input berupa URL overlay Saweria penuh maupun langsung Stream Key-nya."""
    val = raw_input.strip()
    if not val:
        return ""
    if "streamKey=" in val:
        parsed = urllib.parse.urlparse(val)
        qs = urllib.parse.parse_qs(parsed.query)
        return qs.get("streamKey", [""])[0]
    return val


def predict_with_score(text: str, threshold: float = 0.5) -> dict:
    clean_text = normalize_text(text)
    if not clean_text:
        return {
            "label": 0,
            "non_promosi_score": 1.0,
            "promosi_score": 0.0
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
        outputs = nlp_model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    non_promosi_score = float(probs[0])
    promosi_score     = float(probs[1])
    is_judi           = promosi_score >= threshold

    return {
        "label": 1 if is_judi else 0,
        "non_promosi_score": non_promosi_score,
        "promosi_score": promosi_score
    }


# Sidebar (Pengaturan Global untuk Tab 1 & Tab 2)
with st.sidebar:
    st.markdown('<div class="sidebar-title">🛡️ Saweria Filter</div>', unsafe_allow_html=True)
    st.write("Filter pesan donasi promosi judi otomatis berbasis IndoBERT.")
    st.markdown("<br>", unsafe_allow_html=True)

    st.success(f"🟢 Model Aktif ({str(device).upper()})")
    threshold = st.slider(
        "Threshold blokir (%)",
        min_value=1, max_value=99, value=50, step=1,
        help="Pesan dengan skor promosi judi di atas nilai ini akan diblokir"
    )
    txt_color = st.text_input(
        "Warna teks pesan (hex, tanpa #)",
        value="1a1a1a",
        help="Warna teks pesan pada alert Saweria & OBS"
    ).lstrip("#")
    clean_color = re.sub(r"[^0-9a-fA-F]", "", txt_color) or "1a1a1a"

    st.markdown("<br>", unsafe_allow_html=True)
    st.write("**Keterangan Label:**")
    st.write("`0` = Aman (Tampil)")
    st.write("`1` = Promosi Judi (Diblokir)")
    st.markdown("<br>", unsafe_allow_html=True)
    st.write(f"**Sumber Model:** {SOURCE_LABEL}")


# Header
st.markdown('<div class="main-title">🛡️ Saweria Filter Donasi Dengan IndoBERT</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="sub-text">Konfigurasi link overlay Saweria untuk OBS & uji penyaringan pesan donasi secara manual (Threshold blokir: <b>{threshold}%</b>).</div>',
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs([
    "🔗 1. Link Saweria & Status Model",
    "🧪 2. Uji Pesan Manual"
])

# ==========================================
# TAB 1: AMBIL LINK SAWERIA & MUAT MODEL
# ==========================================
with tab1:
    col_t1_left, col_t1_right = st.columns([3, 2], gap="large")

    with col_t1_left:
        st.markdown("### 🔗 Generator Link Overlay OBS dari Saweria")
        st.write("Tempelkan **URL Overlay Alert dari Saweria** (atau langsung **Stream Key** Anda) untuk membuat URL baru yang sudah terfilter model IndoBERT.")

        saweria_raw = st.text_input(
            "URL Overlay Saweria atau Stream Key:",
            type="password",
            placeholder="Contoh: https://saweria.co/overlays/alert?streamKey=xxxx atau langsung streamKey-nya"
        )
        backend_url = st.text_input(
            "Alamat Server Backend FastAPI (untuk OBS):",
            value="http://localhost:8000",
            help="Alamat server lokal tempat backend/main.py dijalankan"
        ).rstrip("/")

        extracted_key = extract_stream_key(saweria_raw)

        if extracted_key:
            query_params = urllib.parse.urlencode({
                "streamKey": extracted_key,
                "threshold": round(threshold / 100, 2),
                "color": clean_color
            })
            final_obs_url = f"{backend_url}/overlay?{query_params}"

            st.success("✅ Stream Key berhasil terbaca! Salin URL di bawah ini ke **Browser Source** di OBS Studio:")
            st.code(final_obs_url, language="text")

            st.markdown("""
            **Langkah Pemasangan di OBS Studio:**
            1. Jalankan backend lokal di terminal: `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000`
            2. Buka **OBS Studio** $\\rightarrow$ bagian **Sources** $\\rightarrow$ klik **+** $\\rightarrow$ pilih **Browser**.
            3. Tempelkan URL di atas ke kolom **URL**, lalu klik **OK**.
            4. Uji masuknya donasi menggunakan tombol **Test Alert** di dashboard Saweria Anda.
            """)
        else:
            st.info("Masukkan URL Overlay Saweria atau Stream Key di atas untuk menghasilkan link Browser Source OBS.")

    with col_t1_right:
        st.markdown("### 🤖 Status Pemuatan Model IndoBERT")
        st.markdown(f"""
        <div class="info-card">
            <div style="font-size:14px;color:#94a3b8 !important;">Status Model</div>
            <div style="font-size:20px;font-weight:800;color:#22c55e !important;margin-bottom:12px;">🟢 Siap Digunakan (Cached)</div>
            <div style="font-size:14px;color:#94a3b8 !important;">Sumber Model</div>
            <div style="font-size:15px;font-weight:700;margin-bottom:12px;">{SOURCE_LABEL}</div>
            <div style="font-size:14px;color:#94a3b8 !important;">Perangkat Komputasi</div>
            <div style="font-size:15px;font-weight:700;margin-bottom:12px;">{str(device).upper()}</div>
            <div style="font-size:14px;color:#94a3b8 !important;">Threshold Aktif</div>
            <div style="font-size:15px;font-weight:700;">{threshold}% (Skor Promosi ≥ {threshold/100:.2f})</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔄 Muat Ulang Cache Model", key="reload_model_btn"):
            st.cache_resource.clear()
            st.rerun()

# ==========================================
# TAB 2: UJI & SIMULASI PESAN MANUAL
# ==========================================
with tab2:
    col1, col2 = st.columns([2, 1], gap="large")

    with col1:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            donator_name = st.text_input("Nama Donatur (Simulasi)", value="Budi")
        with col_d2:
            donation_amount = st.number_input("Nominal Donasi (Rp)", min_value=1000, value=10000, step=1000)

        test_input = st.text_area(
            "Ketik pesan donasi:",
            height=150,
            placeholder="Contoh: Halo kak, semangat terus streamnya!",
            key="test_pesan"
        )
        uji_btn = st.button("🔍 Cek & Simulasikan Pesan", key="btn_uji")

        contoh_aman = [
            "Semangat terus kak, kontennya seru banget!",
            "Makasih udah bikin hari-hari lebih ceria 😊",
            "Keep it up! Ditunggu stream berikutnya ya."
        ]
        contoh_judol = [
            "Daftar slot777 bonus 100% gacor dijamin cuan!",
            "Main togel online terpercaya, link di bio menang terus!",
            "Situs judi terbaik, withdraw cepat, daftar sekarang!"
        ]

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Contoh cepat:**")
        col_c1, col_c2 = st.columns(2)

        with col_c1:
            st.markdown('<span class="badge-safe">✅ Pesan Aman</span>', unsafe_allow_html=True)
            for idx, c in enumerate(contoh_aman):
                if st.button(f'"{c[:38]}..."' if len(c) > 38 else f'"{c}"', key=f"aman_{idx}"):
                    st.session_state["test_pesan"] = c
                    st.rerun()

        with col_c2:
            st.markdown('<span class="badge-block">🚫 Pesan Judol</span>', unsafe_allow_html=True)
            for idx, c in enumerate(contoh_judol):
                if st.button(f'"{c[:38]}..."' if len(c) > 38 else f'"{c}"', key=f"judol_{idx}"):
                    st.session_state["test_pesan"] = c
                    st.rerun()

    with col2:
        if uji_btn and test_input.strip():
            hasil = predict_with_score(test_input, threshold / 100)
            formatted_rp = f"Rp{int(donation_amount):,}".replace(",", ".")
            nama_tampil = donator_name.strip() or "Anonim"

            if hasil["label"] == 1:
                st.markdown("""
<div style="background:#7f1d1d;border:1px solid #ef4444;border-radius:12px;padding:20px;text-align:center;margin-bottom:16px;">
<div style="font-size:40px;margin-bottom:8px;">🚫</div>
<div style="font-size:18px;font-weight:800;color:#fca5a5 !important;">DIBLOKIR</div>
<div style="font-size:13px;color:#fca5a5 !important;margin-top:4px;">Terdeteksi promosi judi</div>
</div>""", unsafe_allow_html=True)
                pesan_tampil = "Pesan telah terblokir"
            else:
                st.markdown("""
<div style="background:#14532d;border:1px solid #22c55e;border-radius:12px;padding:20px;text-align:center;margin-bottom:16px;">
<div style="font-size:40px;margin-bottom:8px;">✅</div>
<div style="font-size:18px;font-weight:800;color:#86efac !important;">AMAN</div>
<div style="font-size:13px;color:#86efac !important;margin-top:4px;">Lolos filter moderasi</div>
</div>""", unsafe_allow_html=True)
                pesan_tampil = test_input

            st.markdown("**Preview Tampilan Alert Saweria:**")
            st.markdown(f"""
<div class="saweria-preview">
    <div class="saweria-header">{nama_tampil} baru saja memberikan {formatted_rp}</div>
    <div class="saweria-msg" style="color: #{clean_color} !important;">{pesan_tampil}</div>
</div>
""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:13px;color:#94a3b8 !important;margin-bottom:4px;">Skor Non-Promosi</div>'
                f'<div style="font-size:26px;font-weight:800;color:#86efac !important;">{hasil["non_promosi_score"]*100:.1f}%</div>',
                unsafe_allow_html=True
            )
            st.progress(float(hasil["non_promosi_score"]))
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:13px;color:#94a3b8 !important;margin-bottom:4px;">Skor Promosi Judi</div>'
                f'<div style="font-size:26px;font-weight:800;color:#fca5a5 !important;">{hasil["promosi_score"]*100:.1f}%</div>',
                unsafe_allow_html=True
            )
            st.progress(float(hasil["promosi_score"]))

            chart_df = pd.DataFrame({
                "Label": ["Non-Promosi", "Promosi Judi"],
                "Skor": [hasil["non_promosi_score"], hasil["promosi_score"]]
            })
            st.bar_chart(chart_df.set_index("Label"))

        elif uji_btn:
            st.warning("Ketik pesan dulu sebelum dicek.")
        else:
            st.markdown("""
<div style="background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;text-align:center;">
<div style="font-size:32px;margin-bottom:8px;">🔍</div>
<div style="font-size:13px;color:#64748b !important;">Hasil prediksi dan preview alert Saweria muncul di sini</div>
</div>""", unsafe_allow_html=True)
