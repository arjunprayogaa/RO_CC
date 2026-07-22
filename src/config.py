"""
config.py — Konfigurasi global untuk Pluang CS Triage & Reply Copilot.
"""
import os

# ── Load .env if present ──
env_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
if os.path.exists(env_file):
    with open(env_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

# ── Gemini API ──
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")

# ── Model Selection ──
CHAT_MODEL = "gemini-2.5-flash"        # Untuk generation (draft reply, classification)
FAST_MODEL = "gemini-2.5-flash"        # Untuk preprocessing (query condensation)
EMBED_MODEL = "models/gemini-embedding-001"  # Untuk embedding

# ── Qdrant ──
COLLECTION_NAME = "pluang_kb"
DENSE_DIM = 3072  # Gemini embedding-001 dimension

# ── Thresholds ──
CONFIDENCE_THRESHOLD = 0.35       # Minimum confidence untuk suggest reply
SENSITIVITY_RECALL_THRESHOLD = 0  # Keyword layer: always flag if match (recall-first)

# ── Paths ──
TICKETS_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tickets.csv")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# ── Pricing (Gemini 2.5 Flash) ──
GEMINI_PRICING = {
    "gemini-2.5-flash": {
        "input_per_1m": 0.15,   # USD per 1M input tokens
        "output_per_1m": 0.60,  # USD per 1M output tokens
    }
}

# ── Sensitive Keywords (Recall-first) ──
SENSITIVE_KEYWORDS = [
    # Fraud/Keamanan
    'fraud', 'penipuan', 'hack', 'hacked', 'bobol', 'dibobol',
    'unauthorized', 'tidak sah', 'dicuri', 'pencurian', 'tipu', 'menipu',
    # Akun terkunci/takeover
    'lock', 'locked', 'kunci', 'terkunci', 'blokir', 'diblokir',
    'takeover', 'dibajak', 'suspend', 'suspended',
    # OTP/Auth
    'otp', 'kode verifikasi', 'authenticator', 'two factor', '2fa',
    # Akses
    'tidak bisa login', 'gabisa login', 'ga bisa masuk', 'akses ditolak',
    'tidak bisa akses', 'gabisa akses',
    # Kehilangan aset
    'hilang', 'raib', 'berkurang sendiri',
]

# ── Indonesian Stopwords (untuk BM25 sparse vector) ──
INDONESIAN_STOPWORDS = {
    "yang", "di", "ke", "dari", "dan", "atau", "ini", "itu", "untuk", "dengan",
    "saya", "anda", "bisa", "cara", "bagaimana", "mengapa", "apa", "adalah",
    "yaitu", "pada", "oleh", "juga", "sudah", "telah", "akan", "dapat",
    "kak", "ya", "dong", "nih", "sih", "deh", "lah", "kan", "kok",
    "mohon", "terima", "kasih", "selamat", "pagi", "siang", "sore", "malam",
}
