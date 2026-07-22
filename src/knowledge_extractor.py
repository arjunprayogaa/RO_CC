"""
knowledge_extractor.py — Extract pola jawaban agent dari transcript → mini KB.

Pipeline:
1. Group tiket per kategori (dari hasil triage)
2. Per kategori, kumpulkan semua agent responses
3. LLM clustering: identifikasi pola jawaban berulang
4. Output: mini_kb.json (~20-30 KB items)
"""
import asyncio
import json
import time
import logging
import os
from typing import Optional
from collections import defaultdict

from google import genai
from google.genai import types as genai_types

from config import GEMINI_API_KEY, CHAT_MODEL, DATA_DIR
from transcript_parser import parse_transcript, get_agent_responses
from metrics import tracker

logger = logging.getLogger("knowledge_extractor")
logging.basicConfig(level=logging.INFO)

_client: Optional[genai.Client] = None

def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


_EXTRACT_PROMPT = """Kamu adalah Knowledge Management Specialist untuk Pluang (aplikasi investasi Indonesia).

Berikut adalah {n} jawaban agent customer service Pluang untuk kategori "{category}":

=== JAWABAN AGENT ===
{agent_responses}
=== AKHIR ===

TUGAS:
1. Identifikasi POLA JAWABAN UTAMA yang berulang di antara jawaban-jawaban di atas.
2. Per pola, buat 1 dokumen Knowledge Base yang bersih:
   - "title": Judul singkat dan deskriptif (maks 15 kata)
   - "content": Isi berupa SOP/panduan lengkap (langkah-langkah penanganan).
     Tulis dalam bahasa Indonesia formal dan profesional.
   - "tags": Array string kata kunci pencarian terkait
3. Hapus semua PII (nama nasabah/agent, nomor HP, email, nomor tiket/case ID).
4. Maksimal {max_patterns} pola per kategori. Pilih yang paling sering muncul.
5. Jika jawaban terlalu beragam / tidak ada pola jelas, tulis 1 pola umum saja.

Kembalikan HANYA JSON array valid:
[{{"title": "...", "content": "...", "tags": ["...", "..."]}}]"""


async def extract_patterns_for_category(
    category: str,
    agent_responses: list[str],
    max_patterns: int = 3
) -> list[dict]:
    """
    Extract pola jawaban dari agent responses untuk satu kategori.
    """
    client = _get_client()
    
    # Gabungkan responses, limit token
    combined = ""
    for i, resp in enumerate(agent_responses[:30]):  # Max 30 responses
        truncated = resp[:500] if len(resp) > 500 else resp
        combined += f"\n[Jawaban {i+1}]\n{truncated}\n"
    
    prompt = _EXTRACT_PROMPT.format(
        n=len(agent_responses),
        category=category,
        agent_responses=combined,
        max_patterns=max_patterns,
    )
    
    start_ms = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            client.models.generate_content,
            model=CHAT_MODEL,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        latency_ms = int((time.perf_counter() - start_ms) * 1000)
        
        prompt_tokens = result.usage_metadata.prompt_token_count if result.usage_metadata else 0
        candidate_tokens = result.usage_metadata.candidates_token_count if result.usage_metadata else 0
        tracker.log_call(
            operation="kb_extraction",
            model=CHAT_MODEL,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            latency_ms=latency_ms,
        )
        
        patterns = json.loads(result.text or "[]")
        if not isinstance(patterns, list):
            patterns = [patterns]
        
        return patterns
    except Exception as e:
        logger.error(f"KB extraction error for {category}: {e}")
        return []


async def build_mini_kb(classified_tickets_path: str) -> list[dict]:
    """
    Build mini-KB dari classified tickets.
    
    1. Load classified tickets
    2. Group per kategori
    3. Per kategori (non-sensitif saja), extract patterns
    4. Assign unique IDs
    """
    import csv
    from config import TICKETS_CSV
    
    # Load classified tickets
    with open(classified_tickets_path, 'r') as f:
        classified = json.load(f)
    
    # Load raw transcripts untuk parsing agent responses
    with open(TICKETS_CSV, 'r') as f:
        reader = csv.DictReader(f)
        raw_tickets = {row['ticket_id']: row for row in reader}
    
    # Group per kategori (hanya non-sensitif)
    category_responses: dict[str, list[str]] = defaultdict(list)
    category_counts: dict[str, int] = defaultdict(int)
    
    for ticket in classified:
        if ticket.get('error') or ticket.get('is_sensitive'):
            continue
        
        cat = ticket.get('category', 'Unknown')
        category_counts[cat] += 1
        
        # Parse agent responses dari raw transcript
        raw = raw_tickets.get(ticket['ticket_id'])
        if raw:
            turns = parse_transcript(raw['transcript'])
            agent_resps = get_agent_responses(turns)
            category_responses[cat].extend(agent_resps)
    
    # Sort by count, process top categories
    sorted_cats = sorted(category_counts.items(), key=lambda x: -x[1])
    logger.info(f"Categories found: {len(sorted_cats)}")
    for cat, count in sorted_cats[:10]:
        logger.info(f"  {cat}: {count} tiket, {len(category_responses[cat])} responses")
    
    # Extract patterns untuk setiap kategori yang punya ≥3 tiket
    kb_items = []
    kb_id = 1
    
    for cat, count in sorted_cats:
        if count < 3:
            continue
        
        responses = category_responses[cat]
        if not responses:
            continue
        
        logger.info(f"Extracting patterns for '{cat}' ({count} tiket, {len(responses)} responses)...")
        
        max_patterns = 3 if count >= 10 else 2 if count >= 5 else 1
        patterns = await extract_patterns_for_category(cat, responses, max_patterns)
        
        for pattern in patterns:
            kb_items.append({
                "id": f"kb_{kb_id:03d}",
                "category": cat,
                "title": pattern.get("title", f"SOP {cat}"),
                "content": pattern.get("content", ""),
                "tags": pattern.get("tags", []),
                "source_ticket_count": count,
            })
            kb_id += 1
        
        # Small delay between categories to avoid rate limits
        await asyncio.sleep(1)
    
    return kb_items


# ── CLI Entry Point ──
if __name__ == "__main__":
    classified_path = os.path.join(DATA_DIR, "classified_tickets.json")
    
    if not os.path.exists(classified_path):
        print(f"ERROR: {classified_path} not found. Run triage.py first.")
        exit(1)
    
    print("Building mini-KB from classified tickets...")
    kb_items = asyncio.run(build_mini_kb(classified_path))
    
    # Export
    output_path = os.path.join(DATA_DIR, "mini_kb.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(kb_items, f, ensure_ascii=False, indent=2)
    
    print(f"\nExported {len(kb_items)} KB items to {output_path}")
    
    # Summary
    cats = defaultdict(int)
    for item in kb_items:
        cats[item['category']] += 1
    
    print(f"\nKB items per category:")
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count} items")
    
    spending = tracker.get_spending_summary()
    print(f"\nSpending: {spending['total_requests']} calls, ${spending['total_cost_usd']}")
