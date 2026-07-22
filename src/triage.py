"""
triage.py — Klasifikasi tiket + Sensitivity Detection + Routing.

Menggunakan LLM (Gemini) zero-shot classification — BUKAN training model NLP.
Alasan: 400 tiket terlalu sedikit untuk train model, dan SOT menilai
"good use of LLMs" — LLM zero-shot lebih pragmatis untuk prototipe.

Pipeline:
1. Keyword Recall Layer (sensitivity pre-filter) → recall-first, false positive OK
2. LLM Zero-Shot Classification → kategori + sensitivity konfirmasi + priority
3. Routing Logic → tier + sensitivity → routing decision
"""
import asyncio
import json
import time
import logging
import re
from typing import Optional

from google import genai
from google.genai import types as genai_types

from config import (
    GEMINI_API_KEY, CHAT_MODEL, SENSITIVE_KEYWORDS
)
from transcript_parser import (
    parse_transcript, get_customer_context,
    get_first_customer_message, get_conversation_summary
)
from metrics import tracker

logger = logging.getLogger("triage")
logging.basicConfig(level=logging.INFO)


# ── Gemini Client ──
_client: Optional[genai.Client] = None

def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# ══════════════════════════════════════════════════════════════════════════════
# Layer 1: Keyword Recall (Sensitivity Pre-filter)
# ══════════════════════════════════════════════════════════════════════════════

def keyword_sensitivity_screen(customer_text: str) -> tuple[bool, list[str]]:
    """
    Recall-first: return True jika ADA keyword sensitif.
    False positive ditoleransi — akan disaring oleh LLM di layer 2.
    
    Returns: (is_candidate_sensitive, matched_keywords)
    """
    text_lower = customer_text.lower()
    matched = [kw for kw in SENSITIVE_KEYWORDS if kw in text_lower]
    return len(matched) > 0, matched


# ══════════════════════════════════════════════════════════════════════════════
# Layer 2: LLM Zero-Shot Classification
# ══════════════════════════════════════════════════════════════════════════════

_CLASSIFY_PROMPT = """Kamu adalah sistem triage customer support untuk Pluang, 
aplikasi investasi Indonesia (emas, saham, crypto, reksadana, US stocks).

TUGAS: Klasifikasikan tiket berikut ke dalam kategori yang tepat.

KONTEKS CUSTOMER:
- Tier: {tier}
- Keyword sensitif terdeteksi: {keyword_flag}
- Pesan customer:
{customer_text}

INSTRUKSI:
1. Tentukan CATEGORY — kategori utama yang deskriptif.
   Contoh kategori yang baik:
   - "Top-Up Gagal" (top-up tidak masuk, pending)
   - "Cashout Tertunda" (penarikan dana bermasalah)
   - "Kendala Login/OTP" (masalah akses akun)
   - "Transaksi Crypto Tidak Muncul" (aset crypto bermasalah)
   - "Pertanyaan Produk" (tanya fitur, tanya investasi)
   - "Saran/Feedback" (masukan pengguna)
   - "Kendala Aplikasi" (bug, error, crash)
   - "Onboarding/Registrasi" (masalah pendaftaran, KYC)
   - "Portfolio/Kalkulasi" (saldo tidak sesuai, kalkulasi salah)
   - "Akun Terkunci/Keamanan" (fraud, takeover, locked)
   Buat kategori baru jika tidak ada yang cocok.

2. Tentukan SUBCATEGORY — detail lebih spesifik (opsional).

3. Tentukan IS_SENSITIVE (true/false):
   - TRUE jika: dugaan fraud, akun dibobol, akses tidak sah, 
     akun terkunci permanen, kehilangan aset mencurigakan
   - FALSE jika: FAQ biasa, keluhan fitur, bug aplikasi, 
     pertanyaan produk, OTP biasa (bukan takeover)

4. Tentukan PRIORITY:
   - "escalate": Kasus sensitif yang butuh penanganan segera
   - "high": Masalah yang menyangkut uang/aset customer langsung
   - "medium": Masalah teknis biasa yang butuh agent
   - "low": Pertanyaan informatif, saran, feedback

5. Beri SUMMARY singkat (1 kalimat) tentang inti masalah customer.

Kembalikan HANYA JSON valid:
{{"category": "...", "subcategory": "...", "is_sensitive": bool, "sensitivity_reason": "...", "priority": "...", "summary": "..."}}"""


async def classify_ticket_llm(
    customer_text: str,
    tier: str,
    keyword_flag: bool,
    ticket_id: str = ""
) -> dict:
    """
    LLM zero-shot classification untuk satu tiket.
    """
    client = _get_client()
    
    prompt = _CLASSIFY_PROMPT.format(
        tier=tier,
        keyword_flag="Ya" if keyword_flag else "Tidak",
        customer_text=customer_text[:2000]  # Limit token
    )
    
    start_ms = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            client.models.generate_content,
            model=CHAT_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        latency_ms = int((time.perf_counter() - start_ms) * 1000)
        
        # Track metrics
        prompt_tokens = result.usage_metadata.prompt_token_count if result.usage_metadata else 0
        candidate_tokens = result.usage_metadata.candidates_token_count if result.usage_metadata else 0
        tracker.log_call(
            operation="triage",
            model=CHAT_MODEL,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            latency_ms=latency_ms,
            ticket_id=ticket_id,
        )
        
        parsed = json.loads(result.text or "{}")
        return {
            "category": parsed.get("category", "Tidak Terklasifikasi"),
            "subcategory": parsed.get("subcategory", ""),
            "is_sensitive": bool(parsed.get("is_sensitive", False)),
            "sensitivity_reason": parsed.get("sensitivity_reason", ""),
            "priority": parsed.get("priority", "medium"),
            "summary": parsed.get("summary", ""),
            "llm_latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "candidate_tokens": candidate_tokens,
        }
    except Exception as e:
        logger.error(f"LLM classification error for {ticket_id}: {e}")
        return {
            "category": "Error",
            "subcategory": "",
            "is_sensitive": keyword_flag,  # Fallback to keyword
            "sensitivity_reason": f"LLM error: {e}",
            "priority": "high" if keyword_flag else "medium",
            "summary": "",
            "llm_latency_ms": 0,
            "prompt_tokens": 0,
            "candidate_tokens": 0,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Layer 3: Routing Logic
# ══════════════════════════════════════════════════════════════════════════════

def determine_routing(tier: str, is_sensitive: bool, priority: str) -> str:
    """
    Logika routing final:
    
    Plus tier + sensitive  → escalate_now
    Plus tier + non-sens   → agent_priority
    Standard + sensitive   → escalate_now
    Standard + non-sens    → sesuai priority
    """
    if is_sensitive:
        return "escalate_now"
    
    if tier == "Plus":
        return "agent_priority"
    
    # Standard + non-sensitive
    if priority in ("escalate", "high"):
        return "agent_normal"
    elif priority == "low":
        return "self_serve"
    else:
        return "agent_normal"


# ══════════════════════════════════════════════════════════════════════════════
# Batch Processing
# ══════════════════════════════════════════════════════════════════════════════

async def triage_single_ticket(ticket: dict) -> dict:
    """Proses satu tiket lengkap: parse → keyword → LLM → routing."""
    turns = parse_transcript(ticket['transcript'])
    customer_text = get_customer_context(turns)
    first_msg = get_first_customer_message(turns)
    
    # Layer 1: Keyword screen
    is_keyword_sensitive, matched_keywords = keyword_sensitivity_screen(customer_text)
    
    # Layer 2: LLM classification
    llm_result = await classify_ticket_llm(
        customer_text=customer_text,
        tier=ticket['customer_tier'],
        keyword_flag=is_keyword_sensitive,
        ticket_id=ticket['ticket_id'],
    )
    
    # Layer 3: Routing
    routing = determine_routing(
        tier=ticket['customer_tier'],
        is_sensitive=llm_result['is_sensitive'],
        priority=llm_result['priority'],
    )
    
    # Plus tier override: minimum priority "medium"
    final_priority = llm_result['priority']
    if ticket['customer_tier'] == 'Plus' and final_priority == 'low':
        final_priority = 'medium'
    
    return {
        "ticket_id": ticket['ticket_id'],
        "created_at": ticket['created_at'],
        "customer_tier": ticket['customer_tier'],
        "noisy_category": ticket.get('noisy_category', ''),
        "first_customer_message": first_msg,
        "turn_count": len(turns),
        # Triage results
        "keyword_sensitive": is_keyword_sensitive,
        "matched_keywords": matched_keywords,
        "category": llm_result['category'],
        "subcategory": llm_result['subcategory'],
        "is_sensitive": llm_result['is_sensitive'],
        "sensitivity_reason": llm_result['sensitivity_reason'],
        "priority": final_priority,
        "routing": routing,
        "summary": llm_result['summary'],
        # Meta
        "llm_latency_ms": llm_result['llm_latency_ms'],
    }


async def batch_triage(tickets: list[dict], concurrency: int = 5) -> list[dict]:
    """
    Proses batch semua tiket dengan rate limiting.
    Concurrency default 5 untuk menghindari rate limit Gemini.
    """
    semaphore = asyncio.Semaphore(concurrency)
    results = []
    total = len(tickets)
    
    async def process_with_semaphore(ticket, idx):
        async with semaphore:
            result = await triage_single_ticket(ticket)
            if (idx + 1) % 20 == 0 or idx == total - 1:
                logger.info(f"Triage progress: {idx + 1}/{total}")
            return result
    
    tasks = [
        process_with_semaphore(ticket, idx)
        for idx, ticket in enumerate(tickets)
    ]
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle exceptions
    clean_results = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            logger.error(f"Triage failed for ticket {i}: {r}")
            clean_results.append({
                "ticket_id": tickets[i]['ticket_id'],
                "error": str(r),
            })
        else:
            clean_results.append(r)
    
    return clean_results


# ── CLI Entry Point ──
if __name__ == "__main__":
    import csv
    from config import TICKETS_CSV, DATA_DIR
    import os
    
    # Load tickets
    with open(TICKETS_CSV, 'r') as f:
        reader = csv.DictReader(f)
        tickets = list(reader)
    
    print(f"Loaded {len(tickets)} tickets")
    print(f"Starting batch triage...")
    
    # Run triage
    results = asyncio.run(batch_triage(tickets))
    
    # Export
    output_path = os.path.join(DATA_DIR, "classified_tickets.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nExported to {output_path}")
    
    # Summary stats
    categories = {}
    sensitive_count = 0
    routing_counts = {}
    priority_counts = {}
    
    for r in results:
        if 'error' in r:
            continue
        cat = r.get('category', 'Unknown')
        categories[cat] = categories.get(cat, 0) + 1
        if r.get('is_sensitive'):
            sensitive_count += 1
        rt = r.get('routing', 'unknown')
        routing_counts[rt] = routing_counts.get(rt, 0) + 1
        pr = r.get('priority', 'unknown')
        priority_counts[pr] = priority_counts.get(pr, 0) + 1
    
    print(f"\n=== TRIAGE SUMMARY ===")
    print(f"Sensitive: {sensitive_count}/{len(results)}")
    print(f"\nCategories ({len(categories)}):")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1])[:15]:
        print(f"  {cat}: {count}")
    print(f"\nRouting:")
    for rt, count in sorted(routing_counts.items(), key=lambda x: -x[1]):
        print(f"  {rt}: {count}")
    print(f"\nPriority:")
    for pr, count in sorted(priority_counts.items(), key=lambda x: -x[1]):
        print(f"  {pr}: {count}")
    
    # Spending
    spending = tracker.get_spending_summary()
    print(f"\n=== SPENDING ===")
    print(f"Total requests: {spending['total_requests']}")
    print(f"Total tokens: {spending['total_tokens']}")
    print(f"Total cost: ${spending['total_cost_usd']}")
    print(f"Cost per ticket: ${spending['cost_per_ticket']}")
