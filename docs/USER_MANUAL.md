# 📖 Buku Manual Penggunaan (User Guide)
## Pluang CS Triage & AI Copilot System

Selamat datang di Buku Manual Penggunaan **Pluang CS Triage & AI Copilot System**. Sistem ini dirancang untuk membantu tim Customer Service Pluang Maju Sekuritas dalam mengelola, mengklasifikasi, dan membalas tiket percakapan nasabah secara cepat, aman, dan presisi.

---

## 📌 Daftar Isi
1. [Overview Aplikasi](#1-overview-aplikasi)
2. [Panduan Halaman 1: Triage Dashboard](#2-panduan-halaman-1-triage-dashboard)
3. [Panduan Halaman 2: AI Copilot Live Chat Simulator](#3-panduan-halaman-2-ai-copilot-live-chat-simulator)
4. [Panduan Halaman 3: Qdrant KB Explorer](#4-panduan-halaman-3-qdrant-kb-explorer)
5. [Panduan Halaman 4: Metrik & Biaya Operations](#5-panduan-halaman-4-metrik--biaya-operations)
6. [SOP Penanganan Tiket Sensitif (Safety Guardrails)](#6-sop-penanganan-tiket-sensitif-safety-guardrails)

---

## 1. Overview Aplikasi

Aplikasi ini dapat diakses via browser lokal setelah menjalankan perintah `streamlit run src/app.py`. Terdapat **Sidebar Navigasi Menu** di sebelah kiri untuk berpindah antarhalaman:
- 📋 **Triage Dashboard:** Ringkasan status 400 tiket & transkrip historis.
- 🤖 **AI Copilot:** Simulator Live Chat real-time dengan asisten AI.
- 🔍 **Qdrant KB Explorer:** Penjelajah artikel SOP & penguji pencarian vektor.
- 📊 **Metrik & Biaya:** Dashboard pemantauan biaya API & latensi respon.

---

## 2. Panduan Halaman 1: Triage Dashboard

Halaman ini digunakan oleh **Supervisor & CS Lead** untuk memantau beban antrean tiket.

### Fitur Utama:
1. **Ringkasan KPI Bar:**
   - **Total Tiket:** 400 tiket transkrip.
   - **Plus Tier %:** Persentase nasabah premium Pluang Plus.
   - **Sensitif (High Risk):** Jumlah tiket yang terdeteksi bahaya fraud / OTP.
   - **Eskalasi Segera:** Tiket yang wajib di-escalate ke Supervisor.
   - **Self-Serve %:** Tiket informatif yang dapat diotomasi bot.

2. **Filter Interaktif:**
   - Gunakan filter di bagian atas untuk menyaring tiket berdasarkan **Customer Tier**, **Status Sensitif**, **Keputusan Routing**, atau **Kategori LLM**.

3. **Detail Percakapan Live Chat (Historical Viewer):**
   - Pilih nomor tiket pada dropdown di bawah tabel untuk melihat riwayat percakapan asli nasabah dan agen dengan tampilan bubble chat yang berwarna.

---

## 3. Panduan Halaman 2: AI Copilot Live Chat Simulator

Halaman ini digunakan oleh **Agen CS** untuk menyimulasikan alur kerja penanganan pesan nasabah dan membuat draf balasan grounded secara otomatis.

### Alur Kerja Penanganan Chat (3 Langkah):

1. **Langkah 1: Input Pesan Customer (Panel Kiri Atas)**
   - Pilih **Preset Contoh Demo** (misal: *Fraud OTP*, *Pluang Plus Topup*, *FAQ Saham*) atau ketik bebas pesan nasabah di kotak teks.
   - Klik tombol hijau **`➔ Kirim Pesan Customer`**. Pesan akan terbit ke jendela percakapan di bawahnya.

2. **Langkah 2: Tinjau Saran AI Copilot (Panel Kanan)**
   - AI Copilot akan menganalisis pesan secara otomatis:
     - **Jika Sensitif (🔴 RED BANNER):** Draf diblokir 100%. Agen wajib melakukan eskalasi manual.
     - **Jika Non-Sensitif (🟢 GREEN BANNER):** Draf balasan grounded dari SOP KB akan ditampilkan beserta meteran *Confidence Score* dan rujukan artikel SOP.
   - **Pilihan Tombol Aksi:**
     - **`✅ Accept & Direct Send`:** Langsung menayangkan draf ke jendela percakapan.
     - **`📝 Ambil Draf ke Edit Box`:** Menyalin draf ke kotak balasan agen di bawah jendela chat untuk disunting.
     - **`🗑️ Delete`:** Membuang draf AI saat ini.
     - **`🔄 Re-Query / Cari Manual ke RAG KB`:** Mengisi prompt pencarian khusus untuk mencari ulang SOP KB di Qdrant.

3. **Langkah 3: Edit & Kirim Balasan Agen (Panel Kiri Bawah)**
   - Periksa dan sesuaikan teks di **Kotak Pesan Agen**.
   - Klik tombol hijau **`➔ Kirim Balasan Agen ke Chat`** untuk menayangkan balasan resmi ke jendela percakapan.

---

## 4. Panduan Halaman 3: Qdrant KB Explorer

Halaman ini digunakan oleh **Knowledge Base Manager & AI Engineer** untuk memverifikasi indeks SOP Knowledge Base.

### Fitur Utama:
1. **Tab 1: Daftar Dokumen KB (34 SOP)**
   - Melihat tabel 34 artikel SOP resmi yang digunakan oleh AI Copilot.
2. **Tab 2: Live Hybrid Search Tester**
   - Ketik kata kunci pencarian bebas (misal: *"cara penarikan dana"*) untuk menguji hasil pencarian skor kemiripan vektor Qdrant (Dense + BM25 Sparse) secara real-time.

---

## 5. Panduan Halaman 4: Metrik & Biaya Operations

Halaman ini digunakan oleh **Management & Finance Team** untuk memantau pengeluaran biaya API.

### Komponen Dashboard:
- **Avg Cost / Request:** `$0.000134 USD` (~Rp 2,1 per request).
- **Total Biaya LLM:** `$0.0533 USD` (~Rp 850 untuk 400 tiket).
- **Avg Speed / Request:** `2.15 seconds`.
- **Smoothed Spending & Speed Line Charts:** Grafik tren biaya dan kecepatan respon yang dihaluskan (Rolling Average) untuk analisis makro efisiensi.

---

## 6. SOP Penanganan Tiket Sensitif (Safety Guardrails)

> [!WARNING]
> **ATURAN MUTLAK KEAMANAN:**
> 1. Jika AI Copilot menampilkan **`🔴 SAFETY GUARDRAIL TRIGGERED`**, agen **DILARANG MENGGUNAKAN BALASAN OTOMATIS**.
> 2. Tiket ini masuk ke antrean `escalate_now`.
> 3. Agen wajib meminta verifikasi identitas fisik nasabah (KTP / Foto Selfie) sebelum menanggapi kendala akun terkunci atau indikasi OTP/Fraud.
