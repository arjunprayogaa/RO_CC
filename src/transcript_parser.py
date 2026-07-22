"""
transcript_parser.py — Parse raw transcript dari tickets.csv menjadi structured turns.

Format input: "[Customer] ...\n[Agent] ...\n[Bot] ..."
Format output: List[Turn] dengan role, text, dan flag internal marker.
"""
import re
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Turn:
    role: str        # 'customer' | 'agent' | 'bot'
    text: str
    is_internal: bool = False  # True jika internal marker (_Hs, *HN, dll)


# Internal markers yang dipakai agent (bukan pesan ke customer)
_INTERNAL_MARKERS = {'_hs', '*hn', '_hn', '*hs'}


def parse_transcript(raw: str) -> list[Turn]:
    """
    Parse raw transcript string menjadi list of Turn.
    
    Handling:
    - Split berdasarkan pattern [Customer], [Agent], [Bot]
    - Filter internal markers (_Hs, *HN)
    - Trim whitespace, buang turn kosong
    - Preserve multi-line messages (agent sering kirim beberapa baris)
    """
    if not raw or not raw.strip():
        return []
    
    # Pattern: [Role] diikuti teks sampai [Role] berikutnya atau akhir string
    pattern = r'\[(Customer|Agent|Bot)\]\s*(.*?)(?=\n\[(?:Customer|Agent|Bot)\]|\Z)'
    turns = []
    
    for match in re.finditer(pattern, raw, re.DOTALL):
        role = match.group(1).lower()
        text = match.group(2).strip()
        
        # Cek internal marker
        is_internal = text.lower().strip() in _INTERNAL_MARKERS
        
        # Skip turn kosong atau pure internal marker
        if not text or is_internal:
            continue
            
        # Bersihkan text: normalize whitespace tapi pertahankan newline penting
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = text.strip()
        
        if text:
            turns.append(Turn(role=role, text=text))
    
    return turns


def get_customer_context(turns: list[Turn]) -> str:
    """
    Gabungkan semua pesan customer menjadi satu string.
    Digunakan untuk input triage/classification.
    """
    customer_msgs = [t.text for t in turns if t.role == 'customer']
    return '\n'.join(customer_msgs)


def get_agent_responses(turns: list[Turn]) -> list[str]:
    """
    Ambil semua respon agent (bukan bot).
    Digunakan untuk knowledge extraction.
    """
    return [t.text for t in turns if t.role == 'agent']


def get_first_customer_message(turns: list[Turn]) -> str:
    """
    Pesan pertama customer.
    Digunakan untuk quick preview di dashboard.
    """
    for t in turns:
        if t.role == 'customer':
            return t.text
    return ""


def get_conversation_summary(turns: list[Turn], max_turns: int = 10) -> str:
    """
    Format percakapan untuk input ke LLM (ringkas).
    Max N turns terakhir, format: "Customer: ...\nAgent: ..."
    """
    recent = turns[-max_turns:] if len(turns) > max_turns else turns
    lines = []
    for t in recent:
        if t.role == 'bot':
            continue  # Skip bot messages untuk ringkasan
        label = 'Customer' if t.role == 'customer' else 'Agent'
        # Truncate panjang per turn untuk hemat token
        text = t.text[:300] + '...' if len(t.text) > 300 else t.text
        lines.append(f"{label}: {text}")
    return '\n'.join(lines)


def turns_to_history(turns: list[Turn]) -> list[dict]:
    """
    Convert turns ke format history untuk copilot.
    Format: [{ "role": "customer"|"agent", "text": "..." }]
    """
    return [
        {"role": t.role, "text": t.text}
        for t in turns
        if t.role in ('customer', 'agent')
    ]


def turns_to_dicts(turns: list[Turn]) -> list[dict]:
    """Convert list of Turn ke list of dict untuk JSON serialization."""
    return [asdict(t) for t in turns]


# ── Quick Test ──
if __name__ == "__main__":
    import csv
    import json
    from config import TICKETS_CSV
    
    with open(TICKETS_CSV, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"Total tiket: {len(rows)}")
    print()
    
    # Test dengan 3 tiket
    for i, row in enumerate(rows[:3]):
        turns = parse_transcript(row['transcript'])
        print(f"── Tiket {row['ticket_id']} ({row['customer_tier']}) ──")
        print(f"   Turns: {len(turns)}")
        print(f"   First customer msg: {get_first_customer_message(turns)[:100]}")
        print(f"   Agent responses: {len(get_agent_responses(turns))}")
        print()
    
    # Parse semua dan export
    parsed = []
    for row in rows:
        turns = parse_transcript(row['transcript'])
        parsed.append({
            "ticket_id": row['ticket_id'],
            "created_at": row['created_at'],
            "channel": row['channel'],
            "customer_tier": row['customer_tier'],
            "noisy_category": row['noisy_category'],
            "turns": turns_to_dicts(turns),
            "customer_context": get_customer_context(turns),
            "first_customer_message": get_first_customer_message(turns),
            "agent_responses": get_agent_responses(turns),
            "turn_count": len(turns),
        })
    
    output_path = TICKETS_CSV.replace('tickets.csv', 'data/parsed_tickets.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(parsed, f, ensure_ascii=False, indent=2)
    
    print(f"Exported {len(parsed)} parsed tickets to {output_path}")
    
    # Stats
    turn_counts = [p['turn_count'] for p in parsed]
    print(f"Avg turns: {sum(turn_counts)/len(turn_counts):.1f}")
    print(f"Min: {min(turn_counts)}, Max: {max(turn_counts)}")
