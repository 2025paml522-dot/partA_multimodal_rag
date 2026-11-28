"""Memory design (Task A2 / E4).

Short-term: ConversationMemory keeps the last N turns per session and rewrites follow-up questions
            into stand-alone questions (LLM rewrite, heuristic fallback). It also remembers which
            document the last answer came from so "this report" / "same document" can be resolved
            into a metadata filter.
Long-term : SemanticCache stores answers keyed by the embedding of the stand-alone question. A new
            question with cosine >= threshold returns the cached answer (0 LLM tokens).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict, deque

FOLLOWUP = re.compile(r"\b(it|its|that|this|those|these|they|them|same|previous|above|also|what about|"
                      r"how about|and in|compared? (?:to|with) (?:that|this|it)|the report|the document|the chart|the table)\b", re.I)
SAME_DOC = re.compile(r"\b(this|that|the same|same) (report|document|presentation|deck|publication|chart|table)\b", re.I)


class ConversationMemory:
    def __init__(self, max_turns: int = 6):
        self.turns: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_turns))

    def add(self, session: str, question: str, standalone: str, answer: str, sources: list[dict]):
        self.turns[session].append({"q": question, "sq": standalone, "a": answer,
                                    "docs": [s["doc_id"] for s in sources]})

    def history(self, session: str) -> list[dict]:
        return list(self.turns[session])

    def is_followup(self, session: str, q: str) -> bool:
        return bool(self.turns[session]) and (bool(FOLLOWUP.search(q)) or len(q.split()) <= 5)

    def contextualize(self, session: str, q: str, client=None, model: str | None = None) -> tuple[str, dict, dict]:
        """Returns (standalone_question, extra_filters, token_usage)."""
        usage = {"input_tokens": 0, "output_tokens": 0}
        if not self.is_followup(session, q):
            return q, {}, usage
        hist = self.history(session)
        last = hist[-1]
        filters = {"doc_id": last["docs"][0]} if SAME_DOC.search(q) and last["docs"] else {}
        if client is not None:
            convo = "\n".join(f"Q: {t['sq']}\nA: {t['a'][:300]}" for t in hist[-3:])
            msg = [{"role": "system", "content": "Rewrite the user's follow-up into ONE stand-alone question that "
                    "can be understood without the conversation. Keep all entities, years and metrics. "
                    "Output only the question."},
                   {"role": "user", "content": f"Conversation:\n{convo}\n\nFollow-up: {q}\nStand-alone question:"}]
            try:
                r = client.chat(msg, max_tokens=80)
                sq = r.text.strip().split("\n")[0].strip('" ')
                usage = {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
                if len(sq) > 8 and "mock" not in r.model:
                    return sq, filters, usage
            except Exception:
                pass
        # heuristic fallback: carry the previous question's subject
        return f"{q} (context: {last['sq']})", filters, usage


class SemanticCache:
    def __init__(self, threshold: float = 0.97):
        self.threshold = threshold
        self.items: list[tuple[list[float], dict]] = []
        self.hits = 0

    @staticmethod
    def _cos(a, b):
        num = sum(x * y for x, y in zip(a, b))
        den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0
        return num / den

    def get(self, emb: list[float]) -> dict | None:
        best, best_s = None, 0.0
        for e, v in self.items:
            s = self._cos(emb, e)
            if s > best_s:
                best, best_s = v, s
        if best is not None and best_s >= self.threshold:
            self.hits += 1
            return best
        return None

    def put(self, emb: list[float], value: dict):
        self.items.append((emb, value))
