"""One call function per provider. Each returns the same plain dict:

  input_tokens, reasoning_tokens, output_tokens (= reasoning + answer, as billed),
  answer_text, trace_text (summary or full trace, if the API gives it),
  stop_reason, latency_s, usage_raw (the provider's usage object, unchanged)

API keys come from environment variables:
  ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY
"""
import json
import time

import requests

_clients = {}


def _client(provider: str):
    if provider not in _clients:
        if provider == "anthropic":
            import anthropic
            _clients[provider] = anthropic.Anthropic()
        elif provider == "openai":
            from openai import OpenAI
            _clients[provider] = OpenAI()
        elif provider == "google":
            from google import genai
            _clients[provider] = genai.Client()
    return _clients[provider]


def call_anthropic(m: dict, system: str, user: str, max_tokens: int) -> dict:
    # Claude 4.7+ models accept only adaptive thinking; effort sets the depth.
    r = _client("anthropic").messages.create(
        model=m["model_id"],
        max_tokens=max_tokens,
        system=system,
        thinking={"type": "adaptive"},
        extra_body={"output_config": {"effort": m["effort"]}},
        messages=[{"role": "user", "content": user}],
    )
    u = r.usage.model_dump()
    details = u.get("output_tokens_details") or {}
    return {
        "input_tokens": u["input_tokens"],
        "reasoning_tokens": details.get("thinking_tokens"),
        "output_tokens": u["output_tokens"],
        "answer_text": "".join(b.text for b in r.content if b.type == "text"),
        "trace_text": "".join(getattr(b, "thinking", "") for b in r.content if b.type == "thinking"),
        "stop_reason": r.stop_reason,
        "usage_raw": u,
    }


def call_openai(m: dict, system: str, user: str, max_tokens: int) -> dict:
    r = _client("openai").responses.create(
        model=m["model_id"],
        instructions=system,
        input=user,
        reasoning={"effort": m["effort"], "summary": "auto"},
        max_output_tokens=max_tokens,
    )
    u = r.usage.model_dump()
    trace = []
    for item in r.output:
        if item.type == "reasoning":
            trace += [s.text for s in (item.summary or [])]
    return {
        "input_tokens": u["input_tokens"],
        "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens"),
        "output_tokens": u["output_tokens"],
        "answer_text": r.output_text or "",
        "trace_text": "\n".join(trace),
        "stop_reason": r.status,
        "usage_raw": u,
    }


def call_google(m: dict, system: str, user: str, max_tokens: int) -> dict:
    from google.genai import types
    r = _client("google").models.generate_content(
        model=m["model_id"],
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            thinking_config=types.ThinkingConfig(
                thinking_level=m["effort"].upper(), include_thoughts=True),
        ),
    )
    um = r.usage_metadata
    thoughts = um.thoughts_token_count or 0
    answer_tok = um.candidates_token_count or 0
    parts = r.candidates[0].content.parts if r.candidates and r.candidates[0].content else []
    return {
        "input_tokens": um.prompt_token_count,
        "reasoning_tokens": thoughts,
        "output_tokens": thoughts + answer_tok,
        "answer_text": "".join(p.text or "" for p in parts if not p.thought),
        "trace_text": "".join(p.text or "" for p in parts if p.thought),
        "stop_reason": str(r.candidates[0].finish_reason) if r.candidates else None,
        "usage_raw": um.model_dump(),
    }


class LoopGuard:
    """Stops a call when its generated text repeats itself.

    Every `step` characters, the last `window` characters are compressed with zlib. Looping text compresses
    far better than normal reasoning (ratio < `ratio`, against about 0.35-0.5 for normal text in every
    language). The call stops only when this holds at `persist` checks in a row, that is, when the text has
    repeated for about window + persist x step characters. Defined before use; the same for every model,
    language and condition. Validated on 15,417 earlier calls: 81% of loops caught, 18 finished calls
    affected (3 of them correct).
    """

    def __init__(self, cfg):
        g = cfg.get("loop_guard") or {}
        self.on = bool(g.get("enabled", False))
        self.window, self.step = g.get("window", 3000), g.get("step", 500)
        self.ratio, self.persist = g.get("ratio", 0.10), g.get("persist", 12)
        self.text, self.next_check, self.run, self.fired_at = "", self.window, 0, None

    @staticmethod
    def compress_ratio(t: str) -> float:
        import zlib
        b = t.encode("utf-8")
        return len(zlib.compress(b, 9)) / max(len(b), 1)

    def feed(self, piece: str) -> bool:
        """Add generated text. True = the call must stop now."""
        if not self.on:
            return False
        self.text += piece
        while len(self.text) >= self.next_check:
            w = self.text[self.next_check - self.window:self.next_check]
            self.run = self.run + 1 if self.compress_ratio(w) < self.ratio else 0
            if self.run >= self.persist:
                self.fired_at = self.next_check
                return True
            self.next_check += self.step
        return False


def ollama_stream(m: dict, endpoint: str, body: dict, guard: "LoopGuard") -> dict:
    """Streams one Ollama call. Returns the same fields as a non-streamed reply.
    If the loop guard fires, the connection is closed (Ollama then stops generating) and
    done_reason is 'loop'. Then Ollama sends no statistics, so the token count is the number of streamed
    chunks (one token each) and the times are measured on the client."""
    body = dict(body, stream=True)
    t0 = time.time()
    first = None
    out = {"response": "", "thinking": "", "content": ""}
    n_chunks, final = 0, None
    with requests.post(f"{m['url']}/api/{endpoint}", json=body, timeout=3600, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            j = json.loads(line)
            if j.get("error"):
                # Ollama's own repetition limit stops a looping call. It is recorded as a loop, like the guard.
                if "repeat limit" in str(j["error"]):
                    guard.fired_at = guard.fired_at or len(guard.text)
                    break
                raise RuntimeError(j["error"])
            if j.get("done"):
                final = j
                fm = j.get("message") or {}
                out["thinking"] += fm.get("thinking", "")
                out["content"] += fm.get("content", "")
                out["response"] += j.get("response", "")
                break
            if endpoint == "generate":
                piece = j.get("response", "")
                out["response"] += piece
            else:
                msg = j.get("message", {})
                piece = msg.get("thinking", "") + msg.get("content", "")
                out["thinking"] += msg.get("thinking", "")
                out["content"] += msg.get("content", "")
            if piece:
                n_chunks += 1
                first = first or time.time()
                if guard.feed(piece):
                    break
    wall = time.time() - t0
    if final is not None:
        res = dict(final)
    else:  # Stopped by the loop guard.
        first = first or time.time()
        res = {"done_reason": "loop", "eval_count": n_chunks, "prompt_eval_count": None,
               "eval_duration": int((time.time() - first) * 1e9), "prompt_eval_duration": int((first - t0) * 1e9),
               "load_duration": 0, "total_duration": int(wall * 1e9), "timing_from_client": True}
    res.update(out)
    res["loop_guard_at_char"] = guard.fired_at
    return res, wall


def call_ollama(m: dict, system: str, user: str, max_tokens: int, cfg: dict = None) -> dict:
    body = {
        "model": m["model_id"],
        "stream": False,
        "think": m.get("think", True),
        "options": {"temperature": 0.6, "seed": 42, "num_predict": max_tokens, "num_ctx": 20480},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
    guard = LoopGuard(cfg or {})
    if guard.on:
        j, _ = ollama_stream(m, "chat", body, guard)
        msg = {"content": j["content"], "thinking": j["thinking"]}
    else:
        r = requests.post(f"{m['url']}/api/chat", json=body, timeout=3600)
        r.raise_for_status()
        j = r.json()
        msg = j["message"]
    # eval_count = thinking + answer. The answer is 1-5 tokens, so it counts as reasoning here.
    return {
        "input_tokens": j.get("prompt_eval_count"),
        "reasoning_tokens": j.get("eval_count"),
        "output_tokens": j.get("eval_count"),
        "answer_text": msg.get("content", ""),
        "trace_text": msg.get("thinking", ""),
        "stop_reason": j.get("done_reason"),
        # Inference times from Ollama (ns -> s). total = load + prompt eval + eval (+ small overhead).
        "load_s": round(j.get("load_duration", 0) / 1e9, 3),
        "prompt_eval_s": round(j.get("prompt_eval_duration", 0) / 1e9, 3),
        "eval_s": round(j.get("eval_duration", 0) / 1e9, 3),
        "total_s": round(j.get("total_duration", 0) / 1e9, 3),
        "gpu_s": round((j.get("eval_duration", 0) + j.get("prompt_eval_duration", 0)) / 1e9, 3),
        "gen_tok_per_s": round(j.get("eval_count", 0) / max(j.get("eval_duration", 1) / 1e9, 1e-9), 2),
        "usage_raw": {k: j.get(k) for k in ["prompt_eval_count", "eval_count", "eval_duration",
                                             "prompt_eval_duration", "load_duration", "total_duration",
                                             "timing_from_client"]},
        "loop_guard": guard.on,
        "loop_guard_at_char": j.get("loop_guard_at_char"),
    }


CALLS = {"anthropic": call_anthropic, "openai": call_openai,
         "google": call_google, "ollama": call_ollama}


def call(m: dict, system: str, user: str, max_tokens: int, cfg: dict = None) -> dict:
    t0 = time.time()
    if m["provider"] == "ollama":
        out = call_ollama(m, system, user, max_tokens, cfg)
    else:
        out = CALLS[m["provider"]](m, system, user, max_tokens)
    out["latency_s"] = round(time.time() - t0, 3)
    return out
