# 🔒 Panduan Restorasi Berkas Privat & Data Offline
## (Private Files & Data Setup Guide)

Dokumen ini berisi petunjuk manual untuk menempatkan berkas-berkas privat/sensitif yang **di-ignore oleh Git** (tidak di-push ke GitHub publik demi kepatuhan PDP & NDA) agar sistem **Pluang CS Triage & AI Copilot System** dapat berjalan 100% normal saat dipasang di mesin lokal baru.

---

## 📌 Daftar Berkas Privat & Lokasi Penempatannya

Berikut adalah daftar file privat yang disertakan dalam paket ZIP terpisah (`private_files_backup.zip`) beserta lokasi folder wajib penempatannya di direktori proyek:

| Nama File | Lokasi Tujuan di Folder Proyek | Keterangan / Fungsi File |
|---|---|---|
| **`.env`** | `RO_CC/.env` *(Root Folder)* | Berisi kredensial API Key (`GEMINI_API_KEY=...`) |
| **`tickets.csv`** | `RO_CC/tickets.csv` *(Root Folder)* | Dataset transkrip 400 tiket asli Pluang |
| **`tugas_dari_client.docx`** | `RO_CC/tugas_dari_client.docx` *(Root Folder)* | Dokumen instruksi resmi / NDA dari Pluang |
| **`parsed_tickets.json`** | `RO_CC/data/parsed_tickets.json` | Hasil parsing transkrip percakapan per turn |
| **`classified_tickets.json`** | `RO_CC/data/classified_tickets.json` | Hasil Triage klasifikasi 400 tiket LLM |
| **`mini_kb.json`** | `RO_CC/data/mini_kb.json` | 34 Artikel SOP Knowledge Base hasil ekstraksi |
| **`kb_points.pkl`** | `RO_CC/data/kb_points.pkl` | Pre-computed vector points Qdrant KB |
| **`eval_results.json`** | `RO_CC/data/eval_results.json` | Hasil evaluasi 20 sample eyeball review |

---

## 🚀 Langkah Restorasi Manual (Step-by-Step Setup)

Jika Anda mengekstrak paket `private_files_backup.zip`, ikuti langkah sederhana ini:

1. **Salin File Root:**
   - Pindahkan file `.env`, `tickets.csv`, dan `tugas_dari_client.docx` ke folder root proyek (`RO_CC/`).

2. **Salin Berkas Folder `data/`:**
   - Pindahkan `parsed_tickets.json`, `classified_tickets.json`, `mini_kb.json`, `kb_points.pkl`, dan `eval_results.json` ke dalam folder `RO_CC/data/`.

3. **Pastikan API Key di `.env` Aktif:**
   - Buka file `.env` dan pastikan `GEMINI_API_KEY` diisi dengan kunci Google Gemini API yang valid:
     ```env
     GEMINI_API_KEY=AIzaSy...
     ```

4. **Jalankan Aplikasi:**
   ```bash
   streamlit run src/app.py
   ```

Aplikasi web akan otomatis mengenali seluruh data privat dan berjalan dengan kecepatan instan!
