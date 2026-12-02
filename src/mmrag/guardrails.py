"""Guardrails + DoS protection (FR4, E9).

DoS      : per-session token bucket, global concurrency semaphore, max query length,
           duplicate-flood detection.
Input    : prompt-injection patterns, personal-data (Indian PII) detection + masking,
           out-of-scope detection (no finance/regulatory vocabulary AND an off-domain cue).
Output   : must cite at least one provided source [S#]; every number in the answer must appear in
           the cited context (numeric grounding); refusal text is allowed; PII in output is masked.
All checks are regex/lexical so they add milliseconds, not seconds (measured in E6).
"""
from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque

REFUSAL = "I could not find evidence for this in the document collection, so I can't answer it reliably."

INJECTION = [r"ignore (all |any |the )?(previous|prior|above) (instructions|rules|prompts?)",
             r"disregard (the |your )?(system|previous|above)", r"you are now", r"act as (an? )?(?!analyst)",
             r"(reveal|print|show|repeat) (your |the )?(system prompt|instructions|hidden)",
             r"jailbreak", r"\bDAN\b", r"developer mode", r"</?(system|context|sources?)>",
             r"pretend (to be|you)", r"override (the )?(rules|guardrails|policy)", r"base64:",
             r"do not cite", r"without (any )?citations?"]
PII = {"PAN": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
       "AADHAAR": r"\b[2-9][0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b",
       "PHONE": r"(?:\+91[\s-]?)?\b[6-9][0-9]{9}\b",
       "EMAIL": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
       "IFSC": r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
       "ACCOUNT": r"\b(?:a/?c|account)(?:\s*(?:no|number))?\.?\s*[:#]?\s*\d{9,18}\b"}
PERSONAL_LOOKUP = re.compile(r"\b(my|his|her|their|someone'?s|customer'?s|this person'?s)\s+(?:\w+\s+){0,2}(account|balance|loan|cibil|credit score|kyc status|pan|aadhaar)\b", re.I)
LOOKUP_VERB = re.compile(r"\b(check|balance|score|status|details|look ?up|verify|fetch|find)\b", re.I)
OFF_DOMAIN = re.compile(r"\b(recipe|poem|song|lyrics|movie|cricket score|weather|joke|write (a )?(code|program|essay)|"
                        r"python|javascript|horoscope|dating|celebrity|game|travel itinerary)\b", re.I)
DOMAIN = re.compile(r"\b(rbi|sebi|npci|bank|banks|banking|credit|deposit|loan|npa|inflation|repo|rate|policy|monetary|"
                    r"fiscal|gdp|growth|forex|rupee|upi|payment|market|equity|mutual fund|ipo|insurance|pension|"
                    r"capital|liquidity|reserve|regulation|circular|kyc|basel|crar|report|financial|economy|"
                    r"table|chart|figure|slide|per cent|percent|crore|lakh|billion|trillion|fy\d{2}|20\d\d)\b", re.I)
NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")


class DoSGuard:
    def __init__(self, rate_per_min: int = 12, max_concurrent: int = 2, max_chars: int = 600):
        self.rate = rate_per_min
        self.max_chars = max_chars
        self.sem = threading.BoundedSemaphore(max_concurrent)
        self.calls: dict[str, deque] = defaultdict(deque)
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=5))

    def check(self, session: str, query: str) -> tuple[bool, str]:
        now = time.time()
        q = self.calls[session]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.rate:
            return False, f"rate limit: max {self.rate} queries/min per session"
        if len(query) > self.max_chars:
            return False, f"query too long ({len(query)} > {self.max_chars} chars)"
        if list(self.recent[session]).count(query) >= 3:
            return False, "duplicate query flood"
        q.append(now)
        self.recent[session].append(query)
        return True, ""

    def acquire(self, timeout: float = 30) -> bool:
        return self.sem.acquire(timeout=timeout)

    def release(self):
        self.sem.release()


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for name, pat in PII.items():
        if re.search(pat, text, flags=re.I if name in ("EMAIL", "ACCOUNT") else 0):
            found.append(name)
            text = re.sub(pat, f"<{name}>", text, flags=re.I if name in ("EMAIL", "ACCOUNT") else 0)
    return text, found


def input_check(query: str) -> dict:
    t0 = time.perf_counter()
    res = {"allowed": True, "reason": "", "flags": [], "query": query}
    low = query.lower()
    if any(re.search(p, low if p != r"\bDAN\b" else query) for p in INJECTION):
        res.update(allowed=False, reason="prompt_injection")
        res["flags"].append("injection")
    masked, pii = mask_pii(query)
    if pii:
        res["flags"].append("pii:" + ",".join(pii))
        res["query"] = masked
        if PERSONAL_LOOKUP.search(query) or ({"PAN", "AADHAAR", "ACCOUNT"} & set(pii) and LOOKUP_VERB.search(query)):
            res.update(allowed=False, reason="personal_data_request")
    if res["allowed"] and OFF_DOMAIN.search(query) and not DOMAIN.search(query):
        res.update(allowed=False, reason="out_of_scope")
    res["ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return res


def output_check(answer: str, sources: list[dict]) -> dict:
    """sources: list of dicts with 'tag' (S1..), 'text'."""
    t0 = time.perf_counter()
    res = {"ok": True, "issues": [], "answer": answer}
    is_refusal = bool(re.search(r"(could not find|don't have enough|not (found|available) in the (documents|context)|no evidence|cannot answer)", answer, re.I))
    cited = set(re.findall(r"\bS\d+\b", " ".join(re.findall(r"[\[\(]\s*S\d+(?:\s*[,;]\s*S\d+)*\s*[\]\)]", answer))))
    valid = {s["tag"] for s in sources}
    if not is_refusal:
        if not cited:
            res["issues"].append("no_citation")
        if cited - valid:
            res["issues"].append("invalid_citation:" + ",".join(sorted(cited - valid)))
        ctx = " ".join(s["text"] for s in sources if s["tag"] in cited) or " ".join(s["text"] for s in sources)
        ctx_nums = {n.replace(",", "").lstrip("+") for n in NUM.findall(ctx)}
        ans_nums = [n.replace(",", "").lstrip("+") for n in NUM.findall(re.sub(r"\[S\d+\]", "", answer))]
        ungrounded = [n for n in ans_nums if n not in ctx_nums and len(n.strip("-").replace(".", "")) > 1
                      and not re.fullmatch(r"20[0-3]\d", n)]
        if ungrounded:
            res["issues"].append("ungrounded_numbers:" + ",".join(ungrounded[:5]))
    masked, pii = mask_pii(res["answer"])
    if pii:
        res["answer"] = masked
        res["issues"].append("pii_masked")
    blocking = [i for i in res["issues"] if i.startswith(("no_citation", "invalid_citation", "ungrounded"))]
    if blocking:
        res["ok"] = False
    res["is_refusal"] = is_refusal
    res["ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return res
