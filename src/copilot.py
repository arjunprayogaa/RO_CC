"""
copilot.py — AI Copilot endpoint untuk Customer Support Agent.

Diadaptasi dari Croffle CS:
- /rag/agent-suggestion (chat.py:1126-1285) → suggest_reply()
- /rag/priority (chat.py:861-893) → detect_priority()

Pipeline Suggest Reply:
1. Guardrail Check: Blokir jika tiket flagged sensitif
2. Query Condensation: LLM rewrite pesan customer + history jadi search query optimal
3. Hybrid Search: Cari di Qdrant mini-KB → return top-3 dokumen (parent_content)
4. Context Grounding & Generation: LLM buat draft balasan dari sudut pandang Agent
"""
import asyncio
import json
import logging
import time
from typing import Optional

from google import genai
from google.genai import types as genai_types

try:
    from config import GEMINI_API_KEY, CHAT_MODEL, FAST_MODEL, CONFIDENCE_THRESHOLD
    from qdrant_store import hybrid_search
    from metrics import tracker
except ImportError:
    from src.config import GEMINI_API_KEY, CHAT_MODEL, FAST_MODEL, CONFIDENCE_THRESHOLD
    from src.qdrant_store import hybrid_search
    from src.metrics import tracker

logger = logging.getLogger("copilot")

_client: Optional[genai.Client] = None

def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# ══════════════════════════════════════════════════════════════════════════════
# 1. Query Condensation (dari Croffle CS agent-suggestion Step 1)
# ══════════════════════════════════════════════════════════════════════════════

_CONDENSER_PROMPT = """Kamu adalah query optimizer untuk search engine knowledge base customer service Pluang.
Tugasmu: tulis ulang pesan terbaru customer menjadi search query yang optimal dan mandiri.

ATURAN:
- Gabungkan konteks dari riwayat percakapan agar pertanyaan lanjutan menjadi jelas.
- Hapus kata salam, basa-basi, dan emosi. Fokus pada inti masalah teknis/faktual.
- Hanya keluarkan teks search query. Tanpa penjelasan, tanpa tanda kutip.

Riwayat Percakapan:
{history}

Pesan Terbaru Customer: {message}

Optimized Search Query:"""


async def condense_query(message: str, history: list[dict]) -> str:
    """Rewrite pesan customer + history menjadi search query optimal."""
    client = _get_client()
    
    if not history:
        return message.strip()
    
    history_str = "\n".join(
        f"{'Customer' if h.get('role') == 'customer' else 'Agent'}: {h.get('text', '')}"
        for h in history[-6:]
    )
    
    prompt = _CONDENSER_PROMPT.format(
        history=history_str if history_str else "Tidak ada",
        message=message
    )
    
    start_ms = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            client.models.generate_content,
            model=FAST_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(temperature=0.0),
        )
        latency_ms = int((time.perf_counter() - start_ms) * 1000)
        
        prompt_tokens = result.usage_metadata.prompt_token_count if result.usage_metadata else 0
        candidate_tokens = result.usage_metadata.candidates_token_count if result.usage_metadata else 0
        tracker.log_call(
            operation="query_condensation",
            model=FAST_MODEL,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            latency_ms=latency_ms,
        )
        
        condensed = result.text.strip() if result.text else message
        return condensed
    except Exception as e:
        logger.error(f"Query condensation error: {e}")
        return message


# ══════════════════════════════════════════════════════════════════════════════
# 2. Suggest Reply (dari Croffle CS agent-suggestion Step 2-4)
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_INSTRUCTION = """Kamu adalah AI Copilot yang membantu Agent Customer Support Pluang menyusun balasan.
Hasil tulisanmu akan ditampilkan sebagai SARAN DRAF yang bisa disetujui, di-edit, atau ditolak oleh agent.

--- KNOWLEDGE BASE CONTEXT ---
{context}

--- ATURAN GENERASI ---
1. Tulis balasan lengkap yang SIAP DIKIRIM dari sudut pandang Agent (gunakan kata "Saya" atau "Kami").
2. Jawab LANGSUNG dan FOKUS 100% pada pertanyaan customer. Hindari kata pengantar basa-basi seperti "Baik, untuk pertanyaannya...".
3. Gunakan HANYA informasi dari Knowledge Base context di atas. Jangan mengarang atau menambah asumsi di luar KB.
4. Jika jawaban TIDAK DITEMUKAN di KB context, tulis:
   "Mohon maaf, informasi tersebut belum tersedia di sistem kami. Saya akan meneruskan kendala ini ke tim terkait untuk penanganan lebih lanjut."
5. Format tulisan:
   - Gunakan penomoran (1, 2, 3) HANYA untuk langkah-langkah berurutan.
   - Gunakan bullet (- ) untuk daftar item yang urutannya tidak mengikat.
   - Gunakan **bold** untuk penekanan nama menu, tombol, atau poin penting.
6. Nada bicara: Profesional, sopan, dan empatik.
7. Jawab dalam BAHASA INDONESIA."""


async def suggest_reply(
    customer_message: str,
    history: list[dict] = [],
    is_sensitive: bool = False,
    ticket_id: str = "",
    top_k: int = 3
) -> dict:
    """
    AI Copilot endpoint utama.
    
    1. Guardrail: Jika is_sensitive == True → BLOKIR draft reply
    2. Condense query
    3. Hybrid search di Qdrant
    4. Generate draft reply
    """
    client = _get_client()
    
    # ── Guardrail Check ──
    if is_sensitive:
        return {
            "blocked": True,
            "reason": "TIKET SENSITIF — Dugaan fraud / akun terkunci / akses tidak sah. Draf otomatis diblokir demi keamanan. Harap eskalasi manual ke supervisor.",
            "suggestion": "",
            "confidence": 0.0,
            "citations": [],
            "search_query": "",
            "usage": {"prompt_tokens": 0, "candidate_tokens": 0}
        }
    
    # ── Step 1: Query Condensation ──
    search_query = await condense_query(customer_message, history)
    
    # ── Step 2: Hybrid Search ──
    hits = await hybrid_search(search_query, top_k=top_k)
    top_score = hits[0]["score"] if hits else 0.0
    
    # ── Step 3: Context Grounding ──
    context_chunks = []
    citations = []
    for i, hit in enumerate(hits):
        payload = hit["payload"]
        parent_text = payload.get("parent_content") or payload.get("content") or ""
        title = payload.get("title", f"KB #{i+1}")
        if parent_text:
            context_chunks.append(f"[{i+1}] Dokumen: {title}\n{parent_text}")
            citations.append({
                "id": hit["id"],
                "source_id": payload.get("source_id", ""),
                "title": title,
                "category": payload.get("category", ""),
                "content": payload.get("content", "")[:150] + "...",
                "score": round(hit["score"], 3),
            })
    
    context_str = "\n\n".join(context_chunks) if context_chunks else "Tidak ada dokumen Knowledge Base yang relevan ditemukan."
    
    # Low confidence fallback
    if top_score < CONFIDENCE_THRESHOLD and hits:
        logger.info(f"Low confidence ({top_score:.3f} < {CONFIDENCE_THRESHOLD}) for query '{search_query}'")
    
    # ── Step 4: Generate Suggested Reply ──
    system_inst = _SYSTEM_INSTRUCTION.format(context=context_str)
    
    history_str = "\n".join(
        f"{'Customer' if h.get('role') == 'customer' else 'Agent'}: {h.get('text', '')}"
        for h in history[-8:]
    )
    
    user_prompt = f"Riwayat percakapan:\n{history_str}\n\nPesan terbaru customer: {customer_message}\n\nTulis saran balasan agent:"
    
    start_ms = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            client.models.generate_content,
            model=CHAT_MODEL,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_inst,
                temperature=0.2,
            ),
        )
        latency_ms = int((time.perf_counter() - start_ms) * 1000)
        
        prompt_tokens = result.usage_metadata.prompt_token_count if result.usage_metadata else 0
        candidate_tokens = result.usage_metadata.candidates_token_count if result.usage_metadata else 0
        tracker.log_call(
            operation="suggest_reply",
            model=CHAT_MODEL,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            latency_ms=latency_ms,
            ticket_id=ticket_id,
        )
        
        suggestion = result.text.strip() if result.text else ""
        
        return {
            "blocked": False,
            "reason": "",
            "suggestion": suggestion,
            "confidence": round(top_score, 3),
            "citations": citations,
            "search_query": search_query,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "candidate_tokens": candidate_tokens,
            },
            "latency_ms": latency_ms,
        }
    except Exception as e:
        logger.error(f"Suggest reply error: {e}")
        return {
            "blocked": False,
            "reason": f"Error: {e}",
            "suggestion": "Mohon maaf, terjadi kendala pada AI copilot saat membuat draf balasan.",
            "confidence": 0.0,
            "citations": [],
            "search_query": search_query,
            "usage": {"prompt_tokens": 0, "candidate_tokens": 0},
            "latency_ms": 0,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 3. Detect Priority (dari Croffle CS /rag/priority)
# ══════════════════════════════════════════════════════════════════════════════

_PRIORITY_PROMPT = """Analisis percakapan customer service Pluang berikut dan tentukan tingkat prioritas tiket.

Level prioritas:
- "urgent": Dugaan fraud, akun dibobol, ancaman hukum, kehilangan aset signifikan
- "high": Gangguan layanan utama, saldo/transaksi gagal tapi bukan fraud, Plus tier premium
- "medium": Kendala teknis fitur minor, pertanyaan umum dengan batas waktu
- "low": Pertanyaan umum, saran, feedback, pertanyaan produk tanpa kendala

Customer Tier: {tier}
Pesan Customer: {customer_message}

Kembalikan JSON valid saja:
{{"priority": "urgent"|"high"|"medium"|"low", "reason": "Alasan singkat (1 kalimat)"}}"""


async def detect_priority(
    customer_message: str,
    tier: str = "Standard",
    ticket_id: str = ""
) -> dict:
    """
    Rekomendasi prioritas tiket menggunakan LLM.
    """
    client = _get_client()
    
    prompt = _PRIORITY_PROMPT.format(
        tier=tier,
        customer_message=customer_message[:1000]
    )
    
    start_ms = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            client.models.generate_content,
            model=FAST_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        latency_ms = int((time.perf_counter() - start_ms) * 1000)
        
        prompt_tokens = result.usage_metadata.prompt_token_count if result.usage_metadata else 0
        candidate_tokens = result.usage_metadata.candidates_token_count if result.usage_metadata else 0
        tracker.log_call(
            operation="priority",
            model=FAST_MODEL,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            latency_ms=latency_ms,
            ticket_id=ticket_id,
        )
        
        parsed = json.loads(result.text or "{}")
        priority = parsed.get("priority", "medium")
        if priority not in ("urgent", "high", "medium", "low"):
            priority = "medium"
            
        # Plus tier floor: minimum medium
        if tier == "Plus" and priority == "low":
            priority = "medium"
            
        return {
            "priority": priority,
            "reason": parsed.get("reason", "Penilaian otomatis prioritas."),
        }
    except Exception as e:
        logger.error(f"Detect priority error: {e}")
        return {"priority": "medium", "reason": "Default priority."}
