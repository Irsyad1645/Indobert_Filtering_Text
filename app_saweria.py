import streamlit as st
import pandas as pd
import httpx
from urllib.parse import urlencode

st.set_page_config(
    page_title="Saweria Filter OBS",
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
    margin-bottom: 28px !important;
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

.link-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
}
.link-label {
    font-size: 11px !important;
    color: #64748b !important;
    font-weight: 700 !important;
    letter-spacing: .08em !important;
    margin-bottom: 6px !important;
    text-transform: uppercase;
}
.link-value {
    font-size: 13px !important;
    color: #7dd3fc !important;
    font-family: monospace !important;
    word-break: break-all !important;
    line-height: 1.7 !important;
}
.badge-safe  { background:#14532d; color:#86efac !important; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; }
.badge-block { background:#7f1d1d; color:#fca5a5 !important; padding:3px 10px; border-radius:6px; font-size:12px; font-weight:700; }
.info-box {
    background: #1e293b;
    border-left: 3px solid #22c55e;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin-top: 10px;
    font-size: 13px;
    color: #94a3b8 !important;
    line-height: 1.7;
}
.step-row {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 12px;
}
.step-num {
    min-width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #22c55e;
    color: #052e16 !important;
    font-weight: 800;
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.block-container { padding-top: 1.5rem !important; }
</style>
""", unsafe_allow_html=True)

# Inisialisasi state input pesan
if "test_pesan" not in st.session_state:
    st.session_state["test_pesan"] = ""


def check_backend_health(base_url: str) -> dict | None:
    try:
        res = httpx.get(f"{base_url.rstrip('/')}/health", timeout=2.0)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return None


def predict_via_api(base_url: str, text: str, threshold: float = 0.5) -> dict:
    res = httpx.post(
        f"{base_url.rstrip('/')}/predict",
        json={"text": text, "threshold": threshold},
        timeout=10.0
    )
    res.raise_for_status()
    return res.json()


# Sidebar
with st.sidebar:
    st.markdown('<div class="sidebar-title">🛡️ Saweria Filter</div>', unsafe_allow_html=True)
    st.write("Filter donasi judol otomatis untuk OBS streaming.")
    st.markdown("<br>", unsafe_allow_html=True)

    backend_url = st.text_input(
        "URL Backend FastAPI",
        value="http://127.0.0.1:8000",
        help="Jalankan main.py terlebih dahulu, default http://127.0.0.1:8000"
    )

    health = check_backend_health(backend_url)
    if health:
        st.success(f"🟢 Backend Online ({health.get('device', 'cpu').upper()})")
    else:
        st.error("🔴 Backend Offline — jalankan uvicorn main:app")

    st.markdown("<br>", unsafe_allow_html=True)
    st.write("**Cara kerja:**")
    st.write("1. Saweria kirim donasi")
    st.write("2. Backend cek ke IndoBERT")
    st.write("3. Judol → diblokir diam-diam")
    st.write("4. Aman → tampil di OBS")
    st.markdown("<br>", unsafe_allow_html=True)
    st.write("**Model:** IndoBERT")
    st.write("**Backend:** FastAPI (`main.py`)")


# Header
st.markdown('<div class="main-title">🛡️ Saweria Filter Donasi Dengan IndoBERT</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Generate link overlay OBS yang sudah terfilter model deteksi promosi judi secara otomatis.</div>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔗 Generator Link OBS", "🧪 Uji Pesan"])

# --- TAB 1: GENERATOR LINK OBS ---
with tab1:
    st.markdown("### Konfigurasi")

    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        stream_key = st.text_input(
            "Stream Key Saweria",
            value="",
            type="password",
            help="Ambil dari dashboard Saweria kamu (Integration -> Overlay)"
        )
        txt_color = st.text_input(
            "Warna teks pesan (hex, tanpa #)",
            value="f1f5f9",
            help="Warna teks pesan donasi di overlay OBS"
        ).lstrip("#")

    with col_b:
        threshold = st.slider(
            "Threshold blokir (%)",
            min_value=1, max_value=99, value=50, step=1,
            help="Pesan dengan skor promosi judi di atas nilai ini akan diblokir"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    gen_btn = st.button("⚡ Generate Link", key="btn_gen")

    if gen_btn:
        if not stream_key.strip():
            st.error("⚠️ Stream Key Saweria wajib diisi terlebih dahulu!")
        else:
            thresh_dec = threshold / 100
            clean_base = backend_url.rstrip("/")
            query_overlay = urlencode({
                "streamKey": stream_key.strip(),
                "threshold": thresh_dec,
                "color": txt_color
            })
            overlay_url  = f"{clean_base}/overlay?{query_overlay}"
            predict_api  = f"{clean_base}/predict"

            st.markdown("---")
            st.success("Link berhasil di-generate! Salin Overlay URL dan tempel di OBS.")

            st.markdown(
                '<div class="link-card">'
                '<div class="link-label">🖥️ OVERLAY URL — TEMPEL DI OBS BROWSER SOURCE</div>'
                f'<div class="link-value">{overlay_url}</div>'
                '</div>',
                unsafe_allow_html=True
            )
            st.code(overlay_url, language="text")

            st.markdown(
                '<div class="link-card">'
                '<div class="link-label">🔌 ENDPOINT API PREDIKSI (POST)</div>'
                f'<div class="link-value">{predict_api}</div>'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown("---")
            st.markdown("#### Cara pasang di OBS")
            st.markdown("""
<div class="info-box">
<div class="step-row"><div class="step-num">1</div><div>Buka OBS → klik <b>+</b> di Sources → pilih <b>Browser</b></div></div>
<div class="step-row"><div class="step-num">2</div><div>Paste <b>Overlay URL</b> di kolom URL</div></div>
<div class="step-row"><div class="step-num">3</div><div>Set width <b>1920</b> dan height <b>1080</b> (atau sesuai resolusi stream kamu)</div></div>
<div class="step-row"><div class="step-num">4</div><div>Centang <b>Shutdown source when not visible</b></div></div>
<div class="step-row"><div class="step-num">5</div><div>Klik OK — overlay siap! Donasi judol akan diblokir otomatis.</div></div>
</div>
""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.warning("⚠️ Pastikan backend FastAPI sudah berjalan sebelum mulai streaming: `uvicorn main:app --host 0.0.0.0 --port 8000`")
    else:
        st.markdown("""
<div class="info-box">
Isi konfigurasi di atas lalu klik <b>Generate Link</b> untuk mendapatkan Overlay URL.<br><br>
<b>Overlay URL</b> → dipasang di OBS Browser Source untuk menerima donasi yang sudah difilter model IndoBERT.
</div>
""", unsafe_allow_html=True)


# --- TAB 2: UJI PESAN ---
with tab2:
    st.markdown("### Uji pesan donasi manual")
    st.markdown(f"Cek apakah pesan tertentu akan lolos filter atau diblokir dengan threshold saat ini (**{threshold}%**).")

    col1, col2 = st.columns([2, 1], gap="large")

    with col1:
        test_input = st.text_area(
            "Ketik pesan donasi:",
            height=160,
            placeholder="Contoh: Halo kak, semangat terus streamnya!",
            key="test_pesan"
        )
        uji_btn = st.button("🔍 Cek Pesan", key="btn_uji")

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
            try:
                hasil = predict_via_api(backend_url, test_input, threshold / 100)

                if hasil["label"] == 1:
                    st.markdown("""
<div style="background:#7f1d1d;border:1px solid #ef4444;border-radius:12px;padding:20px;text-align:center;margin-bottom:16px;">
<div style="font-size:40px;margin-bottom:8px;">🚫</div>
<div style="font-size:18px;font-weight:800;color:#fca5a5 !important;">DIBLOKIR</div>
<div style="font-size:13px;color:#fca5a5 !important;margin-top:4px;">Terdeteksi promosi judi</div>
</div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""
<div style="background:#14532d;border:1px solid #22c55e;border-radius:12px;padding:20px;text-align:center;margin-bottom:16px;">
<div style="font-size:40px;margin-bottom:8px;">✅</div>
<div style="font-size:18px;font-weight:800;color:#86efac !important;">AMAN</div>
<div style="font-size:13px;color:#86efac !important;margin-top:4px;">Akan tampil di OBS</div>
</div>""", unsafe_allow_html=True)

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

            except httpx.ConnectError:
                st.error("❌ Gagal terhubung ke Backend FastAPI. Pastikan `uvicorn main:app --port 8000` sedang berjalan.")
            except Exception as e:
                st.error(f"❌ Terjadi kesalahan: {e}")

        elif uji_btn:
            st.warning("Ketik pesan dulu sebelum dicek.")
        else:
            st.markdown("""
<div style="background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px;text-align:center;">
<div style="font-size:32px;margin-bottom:8px;">🔍</div>
<div style="font-size:13px;color:#64748b !important;">Hasil prediksi muncul di sini</div>
</div>""", unsafe_allow_html=True)