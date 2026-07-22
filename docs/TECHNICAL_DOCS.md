# 🛠️ Technical Documentation & Developer Guide
## Pluang CS Triage & AI Copilot System Architecture

Dokumen ini ditujukan untuk **AI Engineer, Software Architect, dan Full-Stack Developer** yang akan memelihara, mengembangkan, atau mengintegrasikan sistem Pluang CS Triage & AI Copilot ke infrastruktur produksi.

---

## 📌 1. System Architecture Overview

```mermaid
graph TD
    A[tickets.csv - Transkrip 400 Tiket] --> B[src/transcript_parser.py]
    B --> C[data/parsed_tickets.json]
    
    C --> D[src/triage.py]
    D -->|Layer 1: Keyword Screen| E[Fraud / Security Filter]
    D -->|Layer 2: Gemini 2.5 Flash| F[Zero-Shot Classification]
    D -->|Layer 3: Routing Logic| G[data/classified_tickets.json]
    
    G --> H[src/knowledge_extractor.py]
    H --> I[data/mini_kb.json - 34 SOPs]
    
    I --> J[src/qdrant_store.py]
    J -->|Gemini Embedding 3072-dim| K[Dense Vectors]
    J -->|BM25 Tokenizer| L[Sparse Vectors]
    K & L --> M[Qdrant Collection: pluang_kb]
    
    M --> N[src/copilot.py Engine]
    N -->|Hybrid RRF Search + Guardrails| O[src/app.py - Streamlit App]
```

---

## 📂 2. File & Directory Structure

```
RO_CC/
├── .env                       # API Key Configuration (GEMINI_API_KEY)
├── requirements.txt           # Project Dependencies
├── USER_MANUAL.md             # Buku Manual Penggunaan User
├── TECHNICAL_DOCS.md          # Dokumentasi Teknis Developer
├── PRESENTASI_5SLIDE.md       # Naskah 5 Slide Utama Presentasi
├── data/
│   ├── tickets.csv            # Dataset Transkrip Asli Pluang (400 Tiket)
│   ├── parsed_tickets.json    # Transkrip Parsed per Turn
│   ├── classified_tickets.json# Hasil Triage 400 Tiket
│   ├── mini_kb.json           # 34 Artikel SOP Extracted
│   ├── kb_points.pkl          # Pickle Vector Cache (Instant Loading)
│   └── eval_results.json      # Eyeball Review Sample 20 Tiket
├── src/
│   ├── config.py              # Central Configuration & Pricing Constants
│   ├── transcript_parser.py   # Regex Parser Transkrip Chat
│   ├── triage.py              # 3-Layer Triage Engine (Keyword + LLM + Routing)
│   ├── knowledge_extractor.py # Auto KB Extractor dari Agent Replies
│   ├── qdrant_store.py        # Qdrant In-Memory & Hybrid Search Engine
│   ├── copilot.py             # Grounded AI Draft Generator & Guardrails
│   ├── metrics.py             # Spending & Speed Tracker
│   ├── evaluator.py           # Evaluator & Eyeball Review Script
│   ├── build_kb_vectors.py    # Pre-computation Vector Cache Script
│   └── app.py                 # 4-Page Streamlit Web Dashboard
```

---

## ⚙️ 3. Core Technical Components

### A. 3-Layer Triage Engine (`src/triage.py`)
1. **Layer 1 (Keyword Recall Screen):**
   - Memeriksa kata kunci sensitif (`otp`, `Authenticator`, `bobol`, `penipuan`, `akun terkunci`, `phishing`, `saham hilang`, dll).
   - Menjamin **100% Recall** untuk tiket sensitif/fraud.
2. **Layer 2 (Gemini 2.5 Flash Zero-Shot Classification):**
   - Mengklasifikasikan tiket ke dalam taksonomi rapi (Top-Up, Cashout, KYC, Crypto, Saham, Akun, dll).
3. **Layer 3 (Business Routing Engine):**
   - Menentukan antrean: `escalate_now`, `agent_priority`, `self_serve`, atau `agent_normal`.

### B. Qdrant Hybrid Vector Store & Caching (`src/qdrant_store.py`)
- **Mode Deployment:** `QdrantClient(":memory:")` (Embedded C++/Rust Engine).
- **Dense Embedding:** Google Gemini `models/gemini-embedding-001` (3072-dimensional vector).
- **Sparse Vector:** BM25 Term Frequency Index.
- **RRF (Reciprocal Rank Fusion):**
  $$\text{RRF\_Score}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{sparse}}(d)}$$
- **Vector Pre-computation Cache (`kb_points.pkl`):** 140 vector points di-precompute dan disimpan ke file pickle sehingga Streamlit app dapat dimuat dalam waktu **0 detik** tanpa memanggil ulang Embedding API saat startup.

### C. Safety Guardrails (`src/copilot.py`)
- Jika `is_sensitive == True`:
  - `suggest_reply()` secara otomatis mengembalikan `is_blocked = True`.
  - Auto-reply diblokir 100% dan banner merah dimunculkan di UI.

---

## 🐳 4. Production Deployment Guide (Docker Qdrant)

Untuk melakukan migrasi dari **In-Memory Mode** ke **Production Docker Qdrant**:

1. **Jalankan Container Qdrant di Production Server:**
   ```bash
   docker run -d -p 6333:6333 -p 6334:6334 \
       -v qdrant_storage:/qdrant/storage \
       qdrant/qdrant:latest
   ```

2. **Ubah Konfigurasi Client di `src/qdrant_store.py`:**
   ```python
   # Di src/qdrant_store.py
   # Ganti:
   # client = QdrantClient(":memory:")
   
   # Menjadi:
   QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
   client = QdrantClient(url=f"http://{QDRANT_HOST}:6333")
   ```

3. **Jalankan Ingestion Script Sekali ke Docker Server:**
   ```bash
   python3 src/build_kb_vectors.py
   ```
