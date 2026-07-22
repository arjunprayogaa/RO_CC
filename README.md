# 🚀 Pluang CS Triage & AI Copilot System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.35+-red.svg)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-green.svg)](https://ai.google.dev/)
[![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant_In--Memory-red.svg)](https://qdrant.tech/)

Sistem cerdas klasifikasi otomatis (Triage), pengamanan respon (Safety Guardrails), dan asisten balasan agen grounded RAG untuk **Pluang Maju Sekuritas**. Built with Gemini 2.5 Flash, Qdrant Hybrid Search (Dense 3072-dim + BM25 Sparse), and Streamlit.

---

## 📌 Fitur Utama

- 📋 **100% Label Coverage Triage:** Mengklasifikasikan 400 tiket transkrip asli Pluang ke dalam taksonomi rapi tanpa label kosong.
- 🛡️ **100% Recall Safety Guardrails:** Mendeteksi tiket sensitif (fraud, OTP, akun terkunci) dan memblokir auto-reply demi keamanan nasabah.
- 🟣 **Pluang Plus Priority Fast-Track:** Otomasi penanganan jalur cepat untuk nasabah premium.
- 💬 **Interactive Live-Chat Simulator:** Visualisasi percakapan chat real-time dengan tombol *Accept & Direct Send*, *Edit Draft*, dan *Manual RAG Re-Query*.
- 🔍 **Qdrant Hybrid Vector Store:** Pencarian semantik 34 artikel SOP KB (Parent-Child Chunking + RRF Fusion).
- 📊 **Monitoring Biaya & Latensi:** Dashboard analisis pengeluaran ($0.000134 USD/tiket) dan grafik tren *Smoothed Spline Line Chart*.

---

## 📂 Struktur Repositori

```
RO_CC/
├── README.md                  # Dokumentasi Utama GitHub Repository
├── .gitignore                 # Config Ignore (Secrets, Cache, Virtualenv)
├── requirements.txt           # Dependency Python
├── docs/                      # Direktori Berkas Dokumentasi
│   ├── USER_MANUAL.md         # Buku Manual Penggunaan User
│   ├── TECHNICAL_DOCS.md      # Dokumentasi Teknis Developer & Architecture
│   ├── PRESENTASI_5SLIDE.md   # Naskah 5 Slide Utama Presentasi Eksekutif
│   ├── presentasi.md          # Outline Presentasi Eksekutif 10 Slide
│   └── pluang-solution-brief.md # Solution Brief & Gap Analysis Original
├── data/                      # Dataset & Hasil Proses
│   ├── tickets.csv            # Dataset Transkrip 400 Tiket Pluang
│   ├── classified_tickets.json# Hasil Triage 400 Tiket
│   ├── mini_kb.json           # 34 Artikel SOP Extracted
│   └── kb_points.pkl          # Vector Cache Instant Loading
└── src/                       # Source Code Utama
    ├── app.py                 # Streamlit Web Application (4 Halaman)
    ├── config.py              # Konfigurasi & Pricing Constants
    ├── triage.py              # 3-Layer Triage Classification Engine
    ├── qdrant_store.py        # Hybrid Vector Search Engine (Qdrant)
    ├── copilot.py             # Grounded AI Reply Generator & Guardrail
    ├── transcript_parser.py   # Regex Transcript Parser
    └── build_kb_vectors.py    # Script Pre-compute Vector Points
```

---

## ⚡ Panduan Memulai (Quick Start)

### 1. Prasyarat:
- Python 3.10 atau versi yang lebih baru.
- Google Gemini API Key.

### 2. Instalasi & Setup Environment:
```bash
# Clone repository
git clone https://github.com/USERNAME/RO_CC.git
cd RO_CC

# Buat virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependensi
pip install -r requirements.txt

# Setup API Key di file .env
echo "GEMINI_API_KEY=your_actual_gemini_api_key_here" > .env
```

### 3. Menjalankan Dashboard Web App:
```bash
streamlit run src/app.py
```
Aplikasi web akan otomatis terbuka di browser pada URL `http://localhost:8501`.

---

## 📄 Dokumentasi Lengkap

- 📖 **User Guide:** Lihat [docs/USER_MANUAL.md](docs/USER_MANUAL.md) untuk panduan agen CS & supervisor.
- 🛠️ **Developer Guide:** Lihat [docs/TECHNICAL_DOCS.md](docs/TECHNICAL_DOCS.md) untuk arsitektur teknis & panduan deployment Docker Qdrant.
- 📊 **Presentation Slides:** Lihat [docs/PRESENTASI_5SLIDE.md](docs/PRESENTASI_5SLIDE.md) untuk naskah 5 slide utama presentasi eksekutif.

---

## 🛡️ Lisensi & Hak Cipta
Hak Cipta © 2026 Native AI Engineer & Pluang Maju Sekuritas. Seluruh hak cipta dilindungi undang-undang.
