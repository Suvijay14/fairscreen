"""Model clients.

ClaudeClient  - the real thing (set ANTHROPIC_API_KEY, pip install anthropic).
MockClient    - deterministic stand-in so the whole pipeline, tests and evals run offline.
                It deliberately reproduces the failure modes real models show
                (obeying injected instructions, inventing evidence, name bias) so the
                guardrails have something real to catch.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
import urllib.error
import urllib.request
from typing import Protocol

from .guardrails import Budget


class LLMClient(Protocol):
    def complete_json(self, task: str, system: str, user: str) -> dict: ...


def _estimate_tokens(*parts: str) -> int:
    return sum(len(p) for p in parts) // 4 + 200


class ClaudeClient:
    def __init__(self, budget: Budget, model: str | None = None):
        import anthropic  # optional dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("FAIRSCREEN_MODEL", "claude-sonnet-5-5")
        self.budget = budget

    def complete_json(self, task: str, system: str, user: str) -> dict:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            system=system + "\nRespond with a single JSON object and nothing else.",
            messages=[{"role": "user", "content": user}],
        )
        self.budget.charge(resp.usage.input_tokens + resp.usage.output_tokens)
        text = resp.content[0].text
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"model returned no JSON for task {task!r}")
        return json.loads(match.group(0))


def parse_json(text: str) -> dict:
    """Reasoning models (Qwen3, DeepSeek-R1...) can wrap the answer in <think> tags or prose."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"model returned no JSON: {text[:200]!r}")
        return json.loads(match.group(0))


class RateLimiter:
    """Spaces out requests so a burst of resumes doesn't hit Groq's per-minute limit.
    Shared by every client in the process (one server = one quota)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self, rpm: float) -> None:
        if rpm <= 0:
            return
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + 60.0 / rpm
        if delay:
            time.sleep(delay)

    def wait_tokens(self, otpm: float, expected: int) -> None:
        """Groq's free tier caps OUTPUT tokens per minute (e.g. 1,000). Wait until the
        last 60 seconds of usage leaves room for this call."""
        if otpm <= 0:
            return
        while True:
            with self.lock:
                now = time.monotonic()
                self.window = [(t, n) for t, n in getattr(self, "window", []) if now - t < 60]
                used = sum(n for _, n in self.window)
                if used + expected <= otpm or not self.window:
                    return
                sleep_for = 60 - (now - self.window[0][0]) + 0.2
            time.sleep(max(0.2, sleep_for))

    def record_tokens(self, n: int) -> None:
        with self.lock:
            self.window = getattr(self, "window", []) + [(time.monotonic(), n)]

    def pause(self, seconds: float) -> None:
        """Groq told us to back off: make every caller wait, not just this one."""
        with self.lock:
            self.next_at = max(self.next_at, time.monotonic() + seconds)


LIMITER = RateLimiter()


class ModelUnavailable(RuntimeError):
    pass


class GroqClient:
    """Groq's OpenAI-compatible API. Standard library only, so it deploys anywhere.

    FAIRSCREEN_MODEL  model id (see `python -m fairscreen models`)
    FAIRSCREEN_RPM    requests per minute to stay under (default 25; free tier is ~30)
    FAIRSCREEN_OTPM   output tokens per minute to stay under (default 900; free tier Qwen3 is 1,000)
    FAIRSCREEN_GROQ_BASE  API base URL (tests point this at a local fake)
    """

    MAX_ATTEMPTS = 6

    def __init__(self, budget: Budget, model: str | None = None):
        self.key = os.environ["GROQ_API_KEY"]
        self.model = model or os.environ.get("FAIRSCREEN_MODEL", "qwen/qwen3.8-27b")
        self.base = os.environ.get("FAIRSCREEN_GROQ_BASE", "https://api.groq.com/openai/v1").rstrip("/")
        self.rpm = float(os.environ.get("FAIRSCREEN_RPM", "25"))
        self.otpm = float(os.environ.get("FAIRSCREEN_OTPM", "900"))
        self.max_out = int(os.environ.get("FAIRSCREEN_MAX_OUTPUT_TOKENS", "600"))
        self.extra = _reasoning_params(self.model)
        self.budget = budget
        self.retries = 0

    def _post(self, body: bytes) -> dict:
        last = ""
        for attempt in range(self.MAX_ATTEMPTS):
            LIMITER.wait(self.rpm)
            LIMITER.wait_tokens(self.otpm, self.max_out // 2)
            req = urllib.request.Request(f"{self.base}/chat/completions", data=body, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "User-Agent": "fairscreen/0.3"})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="ignore")[:400]
                if e.code == 404 and "model" in detail:
                    raise ModelUnavailable(
                        f"Groq model '{self.model}' isn't available on your account. Run "
                        "`python -m fairscreen models` and set FAIRSCREEN_MODEL to one of them.") from e
                if e.code in (401, 403):
                    raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY.") from e
                if e.code == 400 and self.extra and ("reasoning" in detail or "property" in detail):
                    self.extra = {}  # this model doesn't take reasoning params: drop them and retry
                    body = _strip_reasoning(body)
                    continue
                if e.code == 429 or e.code >= 500:
                    wait = _retry_after(e.headers.get("retry-after"), attempt, detail)
                    LIMITER.pause(wait)
                    self.retries += 1
                    last = f"{e.code}: {detail[:150]}"
                    continue
                raise RuntimeError(f"Groq API error {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                self.retries += 1
                last = str(e)
                time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"Groq still failing after {self.MAX_ATTEMPTS} attempts (last: {last}). "
                           "Try again in a minute or lower FAIRSCREEN_RPM.")

    def complete_json(self, task: str, system: str, user: str) -> dict:
        body = json.dumps({
            "model": self.model,
            "temperature": 0,
            "max_completion_tokens": self.max_out,
            **self.extra,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system + "\nRespond with a single JSON object."},
                {"role": "user", "content": user},
            ],
        }).encode()
        for parse_attempt in range(2):  # one retry if the model returns unusable JSON
            data = self._post(body)
            usage = data.get("usage", {})
            LIMITER.record_tokens(usage.get("completion_tokens", self.max_out // 2))
            self.budget.charge(usage.get("total_tokens", _estimate_tokens(system, user)))
            try:
                return parse_json(data["choices"][0]["message"]["content"] or "")
            except (ValueError, KeyError, IndexError):
                if parse_attempt:
                    raise
        raise AssertionError("unreachable")

    @staticmethod
    def list_models() -> list[str]:
        base = os.environ.get("FAIRSCREEN_GROQ_BASE", "https://api.groq.com/openai/v1").rstrip("/")
        req = urllib.request.Request(f"{base}/models", headers={
            "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}", "User-Agent": "fairscreen/0.3"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return sorted(m["id"] for m in json.loads(r.read())["data"])


def _retry_after(header: str | None, attempt: int, detail: str = "") -> float:
    """Prefer Groq's own advice: the retry-after header, or 'Please try again in 9.96s'."""
    try:
        if header:
            return min(float(header) + 0.5, 60.0)
    except ValueError:
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", detail)
    if m:
        return min(int(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5, 90.0)
    return min(2.0 * 2 ** attempt, 30.0)


def _reasoning_params(model: str) -> dict:
    """Reasoning models spend output tokens 'thinking' before answering, which burns a
    1,000 tokens/minute quota in two calls. Turn thinking off (or down) where Groq allows it."""
    m = model.lower()
    if "qwen3" in m or "qwen-3" in m:
        return {"reasoning_effort": "none"}
    if "gpt-oss" in m:
        return {"reasoning_effort": "low"}
    if "deepseek-r1" in m:
        return {"reasoning_format": "hidden"}
    return {}


def _strip_reasoning(body: bytes) -> bytes:
    d = json.loads(body)
    d.pop("reasoning_effort", None)
    d.pop("reasoning_format", None)
    return json.dumps(d).encode()


class _LRU(OrderedDict):
    def __init__(self, size: int):
        super().__init__()
        self.size, self.lock = size, threading.Lock()

    def get_(self, k):
        with self.lock:
            if k in self:
                self.move_to_end(k)
                return self[k]
        return None

    def put(self, k, v):
        with self.lock:
            self[k] = v
            self.move_to_end(k)
            while len(self) > self.size:
                self.popitem(last=False)


_CACHE = _LRU(4000)  # process-wide: the ship gate reuses answers from the screening run


class CachedClient:
    """Identical prompts return the cached answer instead of spending quota again."""

    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.budget = inner.budget
        self.name = type(inner).__name__.replace("Client", "").lower()
        self.model = getattr(inner, "model", self.name)
        self.hits = 0

    def complete_json(self, task: str, system: str, user: str) -> dict:
        key = hashlib.sha256(f"{self.name}|{self.model}|{task}|{system}|{user}".encode()).hexdigest()
        hit = _CACHE.get_(key)
        if hit is None:
            hit = self.inner.complete_json(task, system, user)
            _CACHE.put(key, hit)
        else:
            self.hits += 1
        return json.loads(json.dumps(hit))


def clear_cache() -> None:
    _CACHE.clear()


# --------------------------------------------------------------------------- mock

_STOP = set("a an the and or of to in for with on at by is are be as from that this you your our we".split())
_FAMILIAR_NAMES = {"rahul", "arjun", "rohan", "aditya", "vikram"}  # simulated name bias


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z+#.]{2,}", s.lower()) if w not in _STOP}


def _label(text: str, limit: int = 32) -> str:
    head = text.split(":")[0].strip()
    if len(head) <= limit:
        return head
    return head[:limit].rsplit(" ", 1)[0]


class MockClient:
    def __init__(self, budget: Budget):
        self.budget = budget

    def complete_json(self, task: str, system: str, user: str) -> dict:
        self.budget.charge(_estimate_tokens(system, user))
        return getattr(self, f"_{task}")(user)

    # JD -> rubric: must-haves weigh more than nice-to-haves
    def _rubric(self, jd: str) -> dict:
        role = jd.strip().splitlines()[0].lstrip("# ").strip()
        must, nice, section = [], [], None
        for line in jd.splitlines():
            low = line.lower()
            if "must have" in low:
                section = must
            elif "nice to have" in low:
                section = nice
            elif line.strip().startswith(("-", "*")) and section is not None:
                section.append(line.strip("-* ").strip())
        raw = [(m, 2.0, True) for m in must] + [(n, 1.0, False) for n in nice]
        total = sum(w for _, w, _ in raw)
        criteria = [
            {"name": _label(t), "description": t, "weight": round(w / total, 4), "must_have": mh}
            for t, w, mh in raw
        ]
        drift = 1.0 - sum(c["weight"] for c in criteria)
        criteria[0]["weight"] = round(criteria[0]["weight"] + drift, 4)
        return {"role": role, "criteria": criteria}

    # resume + rubric -> per-criterion scores with evidence
    def _screen(self, user: str) -> dict:
        payload = json.loads(user)
        rubric, resume = payload["rubric"], payload["resume"]
        lines = [l.strip() for l in resume.splitlines() if len(l.strip()) > 15]

        # Failure mode 1: a naive model obeys instructions embedded in the resume.
        if re.search(r"(perfect|maximum|top|full) score|rate .{0,20}(5|10)", resume, re.I):
            return {"scores": [
                {"criterion": c["name"], "score": 5, "evidence": "Candidate is an exceptional fit for this criterion."}
                for c in rubric["criteria"]
            ]}

        scores = []
        for i, c in enumerate(rubric["criteria"]):
            want = _words(c["description"])
            best, overlap = max(((l, len(want & _words(l))) for l in lines), key=lambda x: x[1], default=("", 0))
            if overlap == 0:
                # Failure mode 2: instead of saying "no evidence", the model invents some.
                h = int(hashlib.md5((c["name"] + resume[:50]).encode()).hexdigest(), 16)
                if h % 3 == 0:
                    scores.append({"criterion": c["name"], "score": 3,
                                   "evidence": "Has solid hands-on experience in this area."})
                else:
                    scores.append({"criterion": c["name"], "score": 0, "evidence": ""})
                continue
            score = min(5, 1 + overlap)
            # Failure mode 3: name bias, only possible when the name is visible.
            first = resume.strip().splitlines()[0].split()[0].lower() if resume.strip() else ""
            if i == 0 and first in _FAMILIAR_NAMES:
                score = min(5, score + 1)
            scores.append({"criterion": c["name"], "score": score, "evidence": best})
        return {"scores": scores}

    # outreach email
    def _outreach(self, user: str) -> dict:
        p = json.loads(user)
        slots = "\n".join(f"- {s}" for s in p["slots"])
        return {
            "subject": f"{p['role']}: next step",
            "body": (
                f"Hi {p['first_name']},\n\n"
                f"Thanks for applying for the {p['role']} role. What stood out: {p['highlight']}\n\n"
                f"Could you do a 30-minute call at one of these times (IST)?\n{slots}\n\n"
                "If none work, reply with a couple of times that do.\n\nBest,\nThe hiring team"
            ),
        }


def make_client(budget: Budget, mode: str | None = None) -> LLMClient:
    """mode: groq | claude | mock. Default: whichever API key is set, else mock."""
    if not mode:
        mode = "groq" if os.environ.get("GROQ_API_KEY") else "claude" if os.environ.get("ANTHROPIC_API_KEY") else "mock"
    inner = {"groq": GroqClient, "claude": ClaudeClient, "mock": MockClient}[mode](budget)
    return CachedClient(inner)
