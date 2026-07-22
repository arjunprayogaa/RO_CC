"""
metrics.py — Spending & Performance tracking untuk setiap LLM call.

Diadaptasi dari Croffle CS spending dashboard dan performance dashboard.
"""
import time
from dataclasses import dataclass, field, asdict
from typing import Optional
try:
    from config import GEMINI_PRICING
except ImportError:
    from src.config import GEMINI_PRICING


@dataclass
class LLMCallLog:
    operation: str          # 'triage' | 'suggest_reply' | 'priority' | 'query_condensation' | 'kb_extraction'
    model: str
    prompt_tokens: int
    candidate_tokens: int
    latency_ms: int
    ticket_id: str = ""
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


class MetricsTracker:
    """
    In-memory tracker untuk semua LLM calls.
    Menyediakan summary spending dan performance.
    """

    def __init__(self):
        self.logs: list[LLMCallLog] = []

    def log_call(
        self,
        operation: str,
        model: str,
        prompt_tokens: int,
        candidate_tokens: int,
        latency_ms: int,
        ticket_id: str = "",
    ) -> LLMCallLog:
        """Log satu LLM call."""
        entry = LLMCallLog(
            operation=operation,
            model=model,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            latency_ms=latency_ms,
            ticket_id=ticket_id,
        )
        self.logs.append(entry)
        return entry

    def _calc_cost(self, model: str, prompt_tokens: int, candidate_tokens: int) -> float:
        """Hitung biaya USD berdasarkan pricing Gemini."""
        pricing = GEMINI_PRICING.get(model, GEMINI_PRICING.get("gemini-2.5-flash"))
        input_cost = (prompt_tokens / 1_000_000) * pricing["input_per_1m"]
        output_cost = (candidate_tokens / 1_000_000) * pricing["output_per_1m"]
        return input_cost + output_cost

    def get_spending_summary(self) -> dict:
        """
        Return spending summary mirip Croffle CS spending dashboard.
        """
        if not self.logs:
            return {
                "total_requests": 0,
                "total_prompt_tokens": 0,
                "total_candidate_tokens": 0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
                "cost_per_ticket": 0.0,
                "by_operation": [],
            }

        total_prompt = sum(l.prompt_tokens for l in self.logs)
        total_candidate = sum(l.candidate_tokens for l in self.logs)
        total_cost = sum(
            self._calc_cost(l.model, l.prompt_tokens, l.candidate_tokens)
            for l in self.logs
        )
        unique_tickets = len(set(l.ticket_id for l in self.logs if l.ticket_id))

        # Breakdown per operation
        ops: dict[str, dict] = {}
        for l in self.logs:
            if l.operation not in ops:
                ops[l.operation] = {"count": 0, "prompt_tokens": 0, "candidate_tokens": 0, "cost": 0.0}
            ops[l.operation]["count"] += 1
            ops[l.operation]["prompt_tokens"] += l.prompt_tokens
            ops[l.operation]["candidate_tokens"] += l.candidate_tokens
            ops[l.operation]["cost"] += self._calc_cost(l.model, l.prompt_tokens, l.candidate_tokens)

        by_operation = [
            {"operation": op, **data}
            for op, data in sorted(ops.items(), key=lambda x: x[1]["cost"], reverse=True)
        ]

        return {
            "total_requests": len(self.logs),
            "total_prompt_tokens": total_prompt,
            "total_candidate_tokens": total_candidate,
            "total_tokens": total_prompt + total_candidate,
            "total_cost_usd": round(total_cost, 6),
            "cost_per_ticket": round(total_cost / max(unique_tickets, 1), 6),
            "by_operation": by_operation,
        }

    def get_performance_summary(self) -> dict:
        """
        Return performance summary mirip Croffle CS performance dashboard.
        """
        if not self.logs:
            return {
                "total_requests": 0,
                "avg_latency_ms": 0,
                "p95_latency_ms": 0,
                "by_operation": [],
            }

        latencies = sorted([l.latency_ms for l in self.logs])
        p95_idx = int(len(latencies) * 0.95)

        # Breakdown per operation
        ops: dict[str, list[int]] = {}
        for l in self.logs:
            if l.operation not in ops:
                ops[l.operation] = []
            ops[l.operation].append(l.latency_ms)

        by_operation = [
            {
                "operation": op,
                "count": len(lats),
                "avg_latency_ms": round(sum(lats) / len(lats)),
                "min_latency_ms": min(lats),
                "max_latency_ms": max(lats),
            }
            for op, lats in sorted(ops.items())
        ]

        return {
            "total_requests": len(self.logs),
            "avg_latency_ms": round(sum(latencies) / len(latencies)),
            "p95_latency_ms": latencies[p95_idx] if p95_idx < len(latencies) else latencies[-1],
            "by_operation": by_operation,
        }

    def to_dicts(self) -> list[dict]:
        """Export all logs as list of dicts."""
        return [asdict(l) for l in self.logs]


# Singleton instance
tracker = MetricsTracker()
