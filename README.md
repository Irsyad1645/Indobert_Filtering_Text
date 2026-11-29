# IndoBERT Filtering Text — Filter Donasi Saweria

Sistem moderasi pesan donasi otomatis berbasis IndoBERT-Large (indobenchmark/indobert-large-p1) untuk mendeteksi dan memblokir spam atau promosi judi online (judol) secara otomatis dengan antarmuka simulasi Streamlit maupun integrasi real-time OBS Browser Source.

# 📌 Fitur Utama

Deteksi Kontekstual Berbasis IndoBERT-Large: Mampu mengenali pola kalimat promosi judi online, termasuk trik penyamaran kata menggunakan karakter Unicode/matematika (contoh: 𝗕𝗔𝗥𝗗𝗜𝟰𝗗, ＰＵＬＡ𝙪777) dan emoji.

Terintegrasi Langsung dengan Hugging Face Hub: Bobot model dimuat otomatis dari repositori Svenxyy/Indobert-judol-filter, sehingga proyek dapat dijalankan tanpa perlu menyimpan file model berukuran besar ($\approx 1.3\text{ GB}$) di GitHub.

Simulasi & Preview Alert Saweria (Streamlit): Menguji pesan donasi secara interaktif dengan pengaturan nama donatur, nominal donasi, warna teks, serta threshold sensitivitas blokir beserta grafik skor probabilitas (Non-Promosi vs Promosi Judi).

Dukungan Overlay OBS Real-Time (Opsional via Backend FastAPI): Menyediakan endpoint /overlay yang terhubung langsung ke WebSocket Saweria untuk menyaring tampilan alert donasi secara live di OBS Studio.

# 📊 Sumber Dataset

Dataset yang digunakan dalam proses pelatihan (fine-tuning) model diperoleh dari repositori publik Kaggle:

Nama Dataset: Dataset Komentar Judi Online di YouTube

Penulis (Author): kyyyy8 (Muhammad Yusuf Tri Daryanto)

Tautan Kaggle: kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube

Struktur Label:

0 — Non-Promosi / Aman (komentar atau pesan normal)

1 — Promosi Judi Online (pesan mengandung ajakan, tautan, atau kata kunci promosi situs judi/slot)

# 📁 Struktur Direktori Proyek

Indobert_Filtering_Text/
│
├── app_saweria.py                   # Aplikasi utama Streamlit (Demo & Simulasi Saweria)
├── backend/
│   └── main.py                      # Server FastAPI & Overlay OBS WebSocket (Opsional untuk Live Stream)
├── Filtering_Text_INDOBERT.ipynb    # Notebook Training & Evaluasi Model (Framework CRISP-DM)
├── requirements.txt                 # Daftar dependensi Python
├── .gitignore                       # Mengabaikan file sementara & environment Python
└── README.md                        # Dokumentasi proyek


Catatan Model: Artefak bobot model hasil fine-tuning (config.json, model.safetensors, tokenizer.json, tokenizer_config.json, dan vocab.txt) di-hosting secara publik di Hugging Face Hub: Svenxyy/Indobert-judol-filter.

# ⚙️ Panduan Instalasi & Menjalankan Secara Lokal

1. Clone Repositori

git clone https://github.com/Irsyad1645/Indobert_Filtering_Text.git
cd Indobert_Filtering_Text


2. Buat & Aktifkan Virtual Environment

python -m venv venv


Windows:

.\venv\Scripts\activate


Linux / macOS:

source venv/bin/activate


3. Install Dependensi Python

pip install -r requirements.txt


Isi requirements.txt:

torch>=2.0.0
transformers>=4.40.0
accelerate>=0.26.0
numpy>=1.24.0
pandas>=2.0.0
streamlit>=1.32.0
fastapi>=0.110.0
uvicorn>=0.29.0


4. Jalankan Aplikasi

Opsi A — Aplikasi Simulasi Web (Streamlit)

streamlit run app_saweria.py


Aplikasi akan otomatis memuat model dari Hugging Face Hub dan dapat diakses di browser melalui http://localhost:8501.

Opsi B — Overlay Live Stream OBS (Backend FastAPI + WebSocket Saweria)

python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000


Tambahkan Browser Source baru di OBS Studio dan masukkan URL berikut (ganti STREAM_KEY_ANDA dengan Stream Key Saweria Anda):

http://localhost:8000/overlay?streamKey=STREAM_KEY_ANDA&threshold=0.5&color=1a1a1a


# ☁️ Tutorial Deployment di Streamlit Community Cloud
Untuk menjalankan antarmuka demo Streamlit (app_saweria.py) secara publik tanpa membebani perangkat lokal:

Siapkan Repositori GitHub: Pastikan repositori Anda memuat file app_saweria.py dan requirements.txt di direktori utama (root).

Masuk ke Streamlit Community Cloud: Buka share.streamlit.io dan login menggunakan akun GitHub Anda.

Buat Aplikasi Baru: Klik tombol New app di pojok kanan atas dasbor.

Konfigurasi Pengaturan Deployment:

Repository: Pilih Irsyad1645/Indobert_Filtering_Text

Branch: Pilih main

Main file path: Ketikkan app_saweria.py

(Opsional) App URL: Sesuaikan nama subdomain aplikasi Anda jika diinginkan.

Proses Build & Jalankan: Klik tombol Deploy! dan tunggu beberapa menit hingga proses instalasi dependensi dari requirements.txt serta pengunduhan bobot model dari Hugging Face (Svenxyy/Indobert-judol-filter) selesai.

# 🔄 Metodologi Pengembangan (CRISP-DM)

Proses pelatihan model pada Filtering_Text_INDOBERT.ipynb mengikuti standar CRISP-DM:

Business Understanding: Mendefinisikan klasifikasi biner pesan donasi (0: Non-Promosi / Aman, 1: Promosi Judi Online).

Data Understanding: Eksplorasi dataset dari Kaggle (kyyyy8/dataset-komentar-judi-online-di-youtube), identifikasi missing values, duplikasi, serta pola penyamaran teks Unicode.

Data Preparation: Pembersihan data, normalisasi tanda baca & huruf kecil (normalize_text), stratified split 80:20, dan tokenisasi dengan max_length=128.

Modeling: Fine-tuning arsitektur indobenchmark/indobert-large-p1 selama 3 epoch (learning_rate=2e-5, batch_size=8).

Evaluation: Pengujian performa menggunakan Classification Report (Precision, Recall, F1-Score), Confusion Matrix, serta pengecekan selisih akurasi train-test (overfitting gap $< 0.05$).

Deployment: Publikasi bobot model ke Hugging Face Hub (Svenxyy/Indobert-judol-filter) dan integrasi ke antarmuka Streamlit (app_saweria.py) serta endpoint overlay OBS (backend/main.py).

## 🎮 Cara Penggunaan di Streamlit hingga Memasang Link ke Browser OBS

Aplikasi `app_saweria.py` memiliki **2 Tab utama** untuk mengatur integrasi OBS maupun melakukan simulasi pesan secara manual:

### 🔗 Ambil Link Saweria & Pasang ke Browser Source OBS

- **Pastikan Backend Lokal Berjalan:
  Jalankan perintah berikut di terminal PC Anda sebelum memulai *live stream* (tunggu hingga muncul keterangan `Uvicorn running on http://0.0.0.0:8000`):
  ```bash
  python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
Salin URL Overlay / Stream Key dari Saweria:

- Login ke akun Saweria Anda → buka menu Overlay → pilih Alert.

- Salin URL Overlay (misal https://saweria.co/overlays/alert?streamKey=...) atau ambil kode streamKey-nya saja.

Generate URL Filter di Streamlit:

- Buka aplikasi Streamlit (http://localhost:8501), lalu masuk ke Tab 1 (🔗 Link Saweria & Status Model).

- Atur Threshold blokir (%) dan Warna teks pesan (hex) di panel sidebar sebelah kiri sesuai keinginan.

- Tempelkan URL Overlay Saweria atau Stream Key ke kolom input, dan pastikan alamat backend terisi http://localhost:8000.

- Salin URL Browser Source OBS yang otomatis muncul di layar (format: http://localhost:8000/overlay?streamKey=...&threshold=0.5&color=1a1a1a).

- Masukkan Link ke Browser Source di OBS Studio:

- Buka OBS Studio → lihat panel Sources di bagian bawah → klik ikon + → pilih Browser.

- Beri nama sumber baru dan klik OK.

- Pada kolom Properties, tempelkan URL hasil generate dari Streamlit ke kolom URL.

- Atur Width dan Height yang dinginkan

- (Opsional) Klik tombol Test Alert di dasbor Saweria untuk memastikan kotak notifikasi muncul di layar OBS dengan latar transparan dan pesan promosi judi otomatis terblokir menjadi "Pesan telah terblokir".
