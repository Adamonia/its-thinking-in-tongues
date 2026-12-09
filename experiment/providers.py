"""One call function per provider. Each returns the same plain dict:

  input_tokens, reasoning_tokens, output_tokens (= reasoning + answer, as billed),
  answer_text, trace_text (summary or full trace, if the API gives it),
  stop_reason, latency_s, usage_raw (the provider's usage object, unchanged)

API keys come from environment variables:
  ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY
"""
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


def call_ollama(m: dict, system: str, user: str, max_tokens: int) -> dict:
    body = {
        "model": m["model_id"],
        "stream": False,
        "think": m.get("think", True),
        "options": {"temperature": 0.6, "seed": 42, "num_predict": max_tokens, "num_ctx": 20480},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
    }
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
                                             "prompt_eval_duration", "load_duration", "total_duration"]},
    }


CALLS = {"anthropic": call_anthropic, "openai": call_openai,
         "google": call_google, "ollama": call_ollama}


def call(m: dict, system: str, user: str, max_tokens: int) -> dict:
    t0 = time.time()
    out = CALLS[m["provider"]](m, system, user, max_tokens)
    out["latency_s"] = round(time.time() - t0, 3)
    return out
