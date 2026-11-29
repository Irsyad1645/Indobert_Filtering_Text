# IndoBERT Filtering Text — Filter Donasi Saweria

Sistem moderasi pesan donasi otomatis berbasis IndoBERT-Large (indobenchmark/indobert-large-p1) untuk mendeteksi dan memblokir spam atau promosi judi online secara otomatis dengan simulasi tampilan alert Saweria.

 # 📌 Fitur Utama

Deteksi Kontekstual Berbasis IndoBERT-Large: Mampu mengenali pola kalimat promosi judi online, termasuk trik penyamaran kata menggunakan karakter Unicode/matematika (contoh: 𝗕𝗔𝗥𝗗𝗜𝟰𝗗, ＰＵＬＡ𝙪777) dan emoji.

Terintegrasi Langsung dengan Hugging Face Hub: Bobot model dimuat otomatis dari repositori Svenxyy/Indobert-judol-filter, sehingga aplikasi dapat dijalankan secara lokal maupun di-deploy ke Streamlit Community Cloud tanpa perlu menyimpan file model berukuran besar ($\approx 1.3\text{ GB}$) di GitHub.

Simulasi & Preview Alert Saweria: Menguji pesan donasi dengan pengaturan nama donatur, nominal donasi, warna teks, serta threshold sensitivitas blokir beserta grafik skor probabilitas (Non-Promosi vs Promosi Judi).

Arsitektur Ringan (Standalone Streamlit): Seluruh pemrosesan berjalan langsung di dalam app_saweria.py menggunakan @st.cache_resource tanpa memerlukan backend server terpisah.

 # 📊 Sumber Dataset

Dataset yang digunakan dalam pelatihan (fine-tuning) model diperoleh dari repositori publik Kaggle:

Nama Dataset: Dataset Komentar Judi Online di YouTube

Penulis (Author): kyyyy8

Tautan Kaggle: kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube

Deskripsi & Struktur Label:

Berisi kumpulan teks komentar berbahasa Indonesia yang telah dilabeli secara biner untuk mendeteksi promosi judi online:

0 — Non-Promosi / Aman (komentar atau pesan normal)

1 — Promosi Judi Online (pesan mengandung ajakan, tautan, atau kata kunci promosi situs judi/slot)

# 📁 Struktur Direktori Proyek

Indobert_Filtering_Text/
│
├── app_saweria.py                   # Aplikasi utama Streamlit (Inferensi IndoBERT & Simulasi Saweria)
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
venv\Scripts\activate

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


4. Jalankan Aplikasi Streamlit

streamlit run app_saweria.py


Aplikasi akan otomatis mengunduh model dari Hugging Face pada saat pertama kali dijalankan dan dapat diakses melalui browser di http://localhost:8501.

# ☁️ Tutorial Deployment di Streamlit Community Cloud

Jika Anda ingin menjalankan aplikasi ini secara online tanpa membebani perangkat lokal, ikuti langkah-langkah deployment berikut:

Siapkan Repositori GitHub:

Pastikan Anda sudah melakukan fork atau mengunggah repositori proyek ini ke akun GitHub Anda, lengkap dengan file app_saweria.py dan requirements.txt di direktori utama (root).

Masuk ke Streamlit Community Cloud:

Buka share.streamlit.io dan login menggunakan akun GitHub Anda.

Buat Aplikasi Baru:

Klik tombol New app di pojok kanan atas dasbor.

Konfigurasi Pengaturan Deployment:

Repository: Pilih repositori proyek Anda (contoh: Irsyad1645/Indobert_Filtering_Text).

Branch: Pilih main.

Main file path: Ketikkan app_saweria.py.

(Opsional) App URL: Sesuaikan nama subdomain aplikasi Anda jika diinginkan.

Proses Build & Jalankan:

Klik tombol Deploy!.

Tunggu beberapa menit hingga Streamlit selesai menginstal dependensi dari requirements.txt dan mengunduh bobot model dari Hugging Face (Svenxyy/Indobert-judol-filter). Setelah selesai, aplikasi web siap digunakan secara publik.

# 🔄 Metodologi Pengembangan (CRISP-DM)

Proses pelatihan model pada Filtering_Text_INDOBERT.ipynb mengikuti standar CRISP-DM:

Business Understanding: Klasifikasi biner pesan donasi (0: Non-Promosi / Aman, 1: Promosi Judi Online).

Data Understanding: Eksplorasi dataset dari Kaggle (kyyyy8/dataset-komentar-judi-online-di-youtube), identifikasi missing values, duplikasi, serta pola penyamaran teks Unicode.

Data Preparation: Pembersihan data, normalisasi tanda baca & huruf kecil (normalize_text), stratified split 80:20, dan tokenisasi max_length=128.

Modeling: Fine-tuning indobenchmark/indobert-large-p1 selama 3 epoch (learning_rate=2e-5, batch_size=8).

Evaluation: Pengujian menggunakan Classification Report, Confusion Matrix, serta pengecekan selisih akurasi train-test (overfitting gap $< 0.05$).

Deployment: Unggah bobot model ke Hugging Face Hub (Svenxyy/Indobert-judol-filter) dan integrasi ke antarmuka Streamlit (app_saweria.py).
