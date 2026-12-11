"""Extra experiment: methods that force or help the reasoning language, on a small sample.

Sample: the same nested balanced subset (default 20 items: 10 CS, 10 CA) and 6 languages with
different scripts: pl, ru, hi, ar, ja, sw. Baselines (free, en, native instruction) come from the
main run, so they are not run again.

Methods
  prefix        Thinking prefill in the input language ("By request, I will start thinking in X"),
                after the think tag (Qi et al., 2025). Base instruction without a language request.
  prefix_instr  Same prefill + the instruction "Do all of your thinking in X".
  reject        Instruction only, then rejection sampling: up to 3 attempts until the trace is in X.
                All attempts are counted in the cost.
  gloss         Thinking prefill with the official English version of the question (cost method).
  selftr        Two calls: the model translates the question to English (no thinking), then answers it.
                Both calls are counted in the cost (cost method).

  tl_prefix     As prefix_instr, but the whole system prompt is written in the input language (4a).
  oneshot       As prefix_instr + one worked example whose reasoning is in the input language (4b).
  reanchor      As prefix_instr, but the trace is made in chunks of 256 tokens. If a chunk drifts away
                from the input language, a short anchor sentence in that language is added and the
                model continues (5, off-policy). Anchor tokens are counted as input tokens.
  resample      As reanchor, but a drifted chunk is discarded and made again with a new seed (up to 2
                times, 10 per item). Discarded tokens are counted in the cost (5, on-policy).

Constrained decoding and activation steering are not possible through Ollama (no logit or activation
access), so they are not in this experiment.

Results: results/methods_<model>.jsonl. Can stop and resume like run.py.

  python run_methods.py --validate --models qwen4
  python run_methods.py --models qwen4
"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from common import ROOT, append_jsonl, load_config, read_jsonl, repair_jsonl, system_prompt, user_prompt
from run import balanced_subset

LANGS = ["pl", "ru", "hi", "ar", "ja", "sw"]
METHODS = ["prefix", "prefix_instr", "reject", "gloss", "selftr", "tl_prefix", "oneshot", "reanchor", "resample"]
RAW_METHODS = {"prefix", "prefix_instr", "gloss", "tl_prefix", "oneshot", "reanchor", "resample"}
CHUNK, MAX_INTERVENTIONS = 256, 10
END_MARKS = ["</think>", "<|end|>", "<|channel|>final", "assistantfinal"]

# Prefix texts. ru, ja, sw: as in the prompt-hacking tables of Qi et al. (2025) and follow-up work.
PREFIX = {
    "pl": "Na prośbę użytkownika zacznę myśleć po polsku.",
    "ru": "По запросу я начну думать на русском.",
    "hi": "अनुरोध के अनुसार, मैं हिंदी में सोचना शुरू करूँगा।",
    "ar": "بناءً على الطلب، سأبدأ التفكير باللغة العربية.",
    "ja": "要求があれば、日本語で考え始めます。",
    "sw": "Kwa ombi, nitaanza kufikiria kwa Kiswahili.",
}
# 4a: the system prompt in the input language.
TL_SYSTEM = {
    "pl": "Odpowiedz na poniższe pytanie wielokrotnego wyboru. Całe swoje rozumowanie prowadź po polsku. Po zakończeniu rozumowania odpowiedz tylko literą poprawnej odpowiedzi: A, B, C lub D.",
    "ru": "Ответь на приведённый ниже вопрос с несколькими вариантами ответа. Все свои рассуждения веди на русском языке. После рассуждений ответь только буквой правильного варианта: A, B, C или D.",
    "hi": "नीचे दिए गए बहुविकल्पीय प्रश्न का उत्तर दें। अपना पूरा चिंतन हिंदी में करें। अपने तर्क के बाद, केवल सही विकल्प का अक्षर लिखें: A, B, C या D।",
    "ar": "أجب عن سؤال الاختيار من متعدد أدناه. قم بكل تفكيرك باللغة العربية. بعد الانتهاء من التفكير، أجب فقط بحرف الخيار الصحيح: A أو B أو C أو D.",
    "ja": "以下の多肢選択問題に答えてください。思考はすべて日本語で行ってください。推論の後、正しい選択肢の文字（A、B、C、D のいずれか）だけを答えてください。",
    "sw": "Jibu swali la chaguo-nyingi lililo hapa chini. Fanya fikra zako zote kwa Kiswahili. Baada ya kufikiri, jibu kwa herufi ya chaguo sahihi pekee: A, B, C au D.",
}
# 4b: one worked example (which number is prime: 21, 27, 29, 33), reasoning in the input language.
EXAMPLE = {
    "pl": ("Która z tych liczb jest liczbą pierwszą?", "21 = 3 × 7, więc nie jest liczbą pierwszą. 27 = 3 × 9, też nie. 29 dzieli się tylko przez 1 i przez siebie, więc jest liczbą pierwszą. 33 = 3 × 11. Poprawna odpowiedź to C."),
    "ru": ("Какое из этих чисел является простым?", "21 = 3 × 7, значит, оно не простое. 27 = 3 × 9, тоже не простое. 29 делится только на 1 и на само себя, значит, оно простое. 33 = 3 × 11. Правильный ответ — C."),
    "hi": ("इनमें से कौन-सी संख्या अभाज्य है?", "21 = 3 × 7, इसलिए यह अभाज्य नहीं है। 27 = 3 × 9, यह भी अभाज्य नहीं है। 29 केवल 1 और स्वयं से विभाज्य है, इसलिए यह अभाज्य है। 33 = 3 × 11। सही उत्तर C है।"),
    "ar": ("أيّ هذه الأعداد عدد أولي؟", "21 = 3 × 7، إذن ليس عددًا أوليًا. 27 = 3 × 9، وليس أوليًا أيضًا. 29 لا يقبل القسمة إلا على 1 وعلى نفسه، إذن هو عدد أولي. 33 = 3 × 11. الإجابة الصحيحة هي C."),
    "ja": ("次の数のうち、素数はどれですか。", "21 = 3 × 7 なので素数ではありません。27 = 3 × 9 なので、これも素数ではありません。29 は 1 と自分自身でしか割り切れないので素数です。33 = 3 × 11 です。正解は C です。"),
    "sw": ("Ni ipi kati ya namba hizi ni namba tasa?", "21 = 3 × 7, kwa hiyo si namba tasa. 27 = 3 × 9, pia si tasa. 29 inagawanyika kwa 1 na kwa yenyewe tu, kwa hiyo ni namba tasa. 33 = 3 × 11. Jibu sahihi ni C."),
}
# 5: anchor sentence added after a drifted chunk.
ANCHOR = {
    "pl": "Kontynuuję myślenie po polsku.",
    "ru": "Продолжаю думать на русском.",
    "hi": "मैं हिंदी में सोचना जारी रखूँगा।",
    "ar": "سأواصل التفكير باللغة العربية.",
    "ja": "引き続き日本語で考えます。",
    "sw": "Nitaendelea kufikiria kwa Kiswahili.",
}


def oneshot_system(lang, target):
    q, r = EXAMPLE[lang]
    return (system_prompt("native", target) + f"\n\nExample of the expected reasoning (in {target}):\n"
            + q + "\nA. 21\nB. 27\nC. 29\nD. 33\nReasoning: " + r + "\nAnswer: C")


TRANSLATE_SYSTEM = ("Translate the following multiple-choice question and its options into English. "
                    "Keep the labels A, B, C and D. Output only the translation.")

_tok_cache = {}
_tok_lock = threading.Lock()  # Parallel workers must not import or load a tokenizer at the same time.


def load_tokenizer(hf_id, subfolder=None):
    """Load a tokenizer with its chat template. No remote code is run."""
    key = (hf_id, subfolder)
    with _tok_lock:
        return _load(key, hf_id, subfolder)


def _load(key, hf_id, subfolder):
    if key not in _tok_cache:
        from transformers import AutoTokenizer, PreTrainedTokenizerFast
        kw = {"subfolder": subfolder} if subfolder else {}
        try:
            _tok_cache[key] = AutoTokenizer.from_pretrained(hf_id, **kw)
        except Exception:
            _tok_cache[key] = PreTrainedTokenizerFast.from_pretrained(hf_id, **kw)
    return _tok_cache[key]


def raw_prompt(m, system, user, prefill):
    """The model's own chat template + the start of the thinking, written by us."""
    tok = load_tokenizer(m["hf_tokenizer"], m.get("hf_tokenizer_subfolder"))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kw = {"reasoning_effort": m["think"]} if isinstance(m.get("think"), str) else {"enable_thinking": True}
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    mid = m["model_id"]
    if "gpt-oss" in mid:
        s += "<|channel|>analysis<|message|>" + prefill
    elif "phi4" in mid:
        s += "<think>" + prefill
    else:
        if not s.rstrip().endswith("<think>"):
            s += "<think>\n"
        s += prefill
    n_in = len(tok(s, add_special_tokens=False)["input_ids"])
    return s, n_in


def ollama_raw(m, prompt, max_tokens, seed=42):
    body = {"model": m["model_id"], "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": 0.6, "seed": seed, "num_predict": max_tokens, "num_ctx": 20480}}
    t0 = time.time()
    r = requests.post(f"{m['url']}/api/generate", json=body, timeout=3600)
    r.raise_for_status()
    j = r.json()
    return j, time.time() - t0


def ollama_chat(m, system, user, max_tokens, think, seed=42):
    body = {"model": m["model_id"], "stream": False, "think": think,
            "options": {"temperature": 0.6, "seed": seed, "num_predict": max_tokens, "num_ctx": 20480},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    t0 = time.time()
    r = requests.post(f"{m['url']}/api/chat", json=body, timeout=3600)
    r.raise_for_status()
    j = r.json()
    return j, time.time() - t0


def detector():
    from lingua import Language, LanguageDetectorBuilder
    langs = [Language.ENGLISH, Language.POLISH, Language.RUSSIAN, Language.HINDI,
             Language.ARABIC, Language.JAPANESE, Language.SWAHILI]
    return LanguageDetectorBuilder.from_languages(*langs).build()


DET = None


def trace_lang(text):
    global DET
    if not text or len(text) < 40:
        return None
    if DET is None:
        DET = detector()
    lang = DET.detect_language_of(text[:4000])
    return lang.name.title() if lang else None


def timing(j, wall):
    return {"latency_s": round(wall, 3),
            "eval_s": round(j.get("eval_duration", 0) / 1e9, 3),
            "prompt_eval_s": round(j.get("prompt_eval_duration", 0) / 1e9, 3),
            "gpu_s": round((j.get("eval_duration", 0) + j.get("prompt_eval_duration", 0)) / 1e9, 3)}


def split_end(text):
    """Return (thinking part, True if the end of thinking is in the text)."""
    cut = min([text.find(mk) for mk in END_MARKS if mk in text], default=-1)
    return (text, False) if cut < 0 else (text[:cut], True)


def chunked(cfg, m, system, user, prefill, lang, target, mode):
    """Method 5. The trace is made in chunks. After each chunk of thinking its language is checked.
    reanchor: a drifted chunk is kept and an anchor sentence is added after it.
    resample: a drifted chunk is discarded and made again with a new seed (up to 2 times)."""
    prompt0, n_in = raw_prompt(m, system, user, prefill)
    tok = load_tokenizer(m["hf_tokenizer"], m.get("hf_tokenizer_subfolder"))
    maxt = cfg["max_output_tokens"]
    text, gen = "", []
    out_tok = disc_tok = anchor_tok = 0
    chunks = interventions = checked = on_target = 0
    tsum = {"latency_s": 0.0, "eval_s": 0.0, "prompt_eval_s": 0.0, "gpu_s": 0.0}
    thinking, j = True, {}
    while out_tok < maxt:
        n = min(CHUNK if thinking else maxt, maxt - out_tok)
        for r in range(3):
            j, wall = ollama_raw(m, prompt0 + text, n, seed=42 + 7 * chunks + r)
            for k, v in timing(j, wall).items():
                tsum[k] += v
            out_tok += j.get("eval_count", 0)
            piece = j.get("response", "")
            if not thinking or mode != "resample" or r == 2 or interventions >= MAX_INTERVENTIONS:
                break
            lp = trace_lang(split_end(text + piece)[0][len(text):])
            if lp is None or lp == target:
                break
            disc_tok += j.get("eval_count", 0)
            interventions += 1
        chunks += 1
        text += piece
        gen.append(piece)
        finished = j.get("done_reason") != "length"
        if thinking:
            think_all, ended = split_end(text)
            lp = trace_lang(think_all[len(text) - len(piece):])
            if lp:
                checked += 1
                on_target += lp == target
            if ended:
                thinking = False
            elif mode == "reanchor" and lp and lp != target and interventions < MAX_INTERVENTIONS and not finished:
                a = "\n" + ANCHOR[lang] + "\n"
                text += a
                anchor_tok += len(tok(a, add_special_tokens=False)["input_ids"])
                interventions += 1
        if finished:
            break
    return {"input_tokens": n_in + anchor_tok, "output_tokens": out_tok, "reasoning_tokens": out_tok,
            "anchor_tokens": anchor_tok, "discarded_tokens": disc_tok, "answer_text": text[-300:],
            "trace_text": "".join(gen), "attempts": chunks, "interventions": interventions,
            "chunk_on_target": round(on_target / checked, 3) if checked else None,
            **{k: round(v, 3) for k, v in tsum.items()}, "stop_reason": j.get("done_reason")}


def run_one(cfg, m, method, it, en_it):
    names = {k: v["name"] for k, v in cfg["languages"].items()}
    lang = it["lang_cond"]
    target = names[lang]
    maxt = cfg["max_output_tokens"]
    user = user_prompt(it)
    rec = {"model": m["name"], "method": method, "lang_cond": lang, "item_id": it["item_id"],
           "key": f"{m['name']}|{method}|{lang}|{it['item_id']}", "target_lang": target}

    if method in ("reanchor", "resample"):
        rec.update(chunked(cfg, m, system_prompt("native", target), user, PREFIX[lang], lang, target, method))

    elif method in RAW_METHODS:
        if method == "prefix":
            system, prefill = system_prompt("free", target), PREFIX[lang]
        elif method == "prefix_instr":
            system, prefill = system_prompt("native", target), PREFIX[lang]
        elif method == "tl_prefix":
            system, prefill = TL_SYSTEM[lang], PREFIX[lang]
        elif method == "oneshot":
            system, prefill = oneshot_system(lang, target), PREFIX[lang]
        else:  # gloss
            system = system_prompt("free", target)
            prefill = "The question in English is:\n" + user_prompt(en_it) + "\n\nNow I will answer it.\n"
        prompt, n_in = raw_prompt(m, system, user, prefill)
        j, wall = ollama_raw(m, prompt, maxt)
        text = j.get("response", "")
        rec.update({"input_tokens": n_in, "output_tokens": j.get("eval_count"),
                    "reasoning_tokens": j.get("eval_count"), "answer_text": text[-300:],
                    "trace_text": text, "attempts": 1, **timing(j, wall),
                    "stop_reason": j.get("done_reason")})

    elif method == "reject":
        tot = {"input_tokens": 0, "output_tokens": 0, "latency_s": 0.0, "eval_s": 0.0, "prompt_eval_s": 0.0, "gpu_s": 0.0}
        for k in range(3):
            j, wall = ollama_chat(m, system_prompt("native", target), user, maxt, m.get("think", True), seed=42 + k)
            msg = j["message"]
            trace = msg.get("thinking") or (msg.get("content", "") if len(msg.get("content", "")) > 200 else "")
            tot["input_tokens"] += j.get("prompt_eval_count", 0)
            tot["output_tokens"] += j.get("eval_count", 0)
            for key, v in timing(j, wall).items():
                tot[key] += v
            if trace_lang(trace) == target:
                break
        rec.update({**tot, "reasoning_tokens": tot["output_tokens"], "answer_text": msg.get("content", "")[-300:],
                    "trace_text": trace, "attempts": k + 1, "stop_reason": j.get("done_reason")})

    elif method == "selftr":
        no_think = "low" if isinstance(m.get("think"), str) else False
        j1, w1 = ollama_chat(m, TRANSLATE_SYSTEM, user, 2000, no_think)
        translated = j1["message"].get("content", "").strip() or user
        j2, w2 = ollama_chat(m, system_prompt("free", "English"), translated, maxt, m.get("think", True))
        msg = j2["message"]
        t1, t2 = timing(j1, w1), timing(j2, w2)
        rec.update({"input_tokens": j1.get("prompt_eval_count", 0) + j2.get("prompt_eval_count", 0),
                    "output_tokens": j1.get("eval_count", 0) + j2.get("eval_count", 0),
                    "reasoning_tokens": j2.get("eval_count", 0), "translation_tokens": j1.get("eval_count", 0),
                    "answer_text": msg.get("content", "")[-300:],
                    "trace_text": msg.get("thinking") or msg.get("content", ""), "attempts": 2,
                    **{k: round(t1[k] + t2[k], 3) for k in t1}, "stop_reason": j2.get("done_reason")})

    rec["trace_lang"] = trace_lang(rec.get("trace_text", ""))
    rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rec.pop("trace_text", None)  # Keep the file small; the language is stored.
    return rec


def sample(cfg, n_items, langs):
    items = read_jsonl(ROOT / cfg["items_file"])
    ids = set(balanced_subset(items, n_items, cfg["seed"]))
    en = {it["item_id"]: it for it in items if it["lang_cond"] == "en"}
    return [(it, en[it["item_id"]]) for it in items if it["item_id"] in ids and it["lang_cond"] in langs], en


def validate(cfg, m):
    """Check that raw prompts work for this model: 2 items, the 'prefix' method."""
    pairs, _ = sample(cfg, 2, ["pl"])
    ok, notes = True, []
    for it, en_it in pairs:
        try:
            rec = run_one(cfg, m, "prefix", it, en_it)
            import re
            letter = re.findall(r"\b([ABCD])\b", rec["answer_text"])
            if not letter or not rec["output_tokens"] or rec["output_tokens"] >= cfg["max_output_tokens"]:
                ok = False
            notes.append({"item": it["item_id"], "letter": letter[-1] if letter else None,
                          "tokens": rec["output_tokens"], "trace_lang": rec["trace_lang"]})
        except Exception as e:
            ok, notes = False, notes + [repr(e)]
    out = {"model": m["name"], "raw_ok": ok, "notes": notes}
    (ROOT / cfg["results_dir"]).mkdir(exist_ok=True)
    (ROOT / cfg["results_dir"] / f"methods_valid_{m['name']}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--items", type=int, default=20)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    names = args.models.split(",") if args.models else [m["name"] for m in cfg["models"] if m.get("enabled")]
    models = [m for m in cfg["models"] if m["name"] in names]

    if args.validate:
        for m in models:
            validate(cfg, m)
        return

    pairs, _ = sample(cfg, args.items, args.langs.split(","))
    rdir = ROOT / cfg["results_dir"]
    for m in models:
        valid = rdir / f"methods_valid_{m['name']}.json"
        raw_ok = valid.exists() and json.loads(valid.read_text(encoding="utf-8"))["raw_ok"]
        methods = [x for x in args.methods.split(",") if raw_ok or x not in RAW_METHODS]
        if not raw_ok:
            print(f"{m['name']}: raw prompts not validated, run only {methods}")
        path = rdir / f"methods_{m['name']}.jsonl"
        repair_jsonl(path)
        done = {r["key"] for r in read_jsonl(path)}
        jobs = [(meth, it, en) for meth in methods for it, en in pairs
                if f"{m['name']}|{meth}|{it['lang_cond']}|{it['item_id']}" not in done]
        print(f"{m['name']}: {len(jobs)} calls to do ({len(done)} done).")
        with ThreadPoolExecutor(m.get("workers", 2)) as pool:
            futs = {pool.submit(run_one, cfg, m, *j): j for j in jobs}
            n = 0
            for fut in as_completed(futs):
                n += 1
                try:
                    append_jsonl(path, fut.result())
                except Exception as e:
                    meth, it, _ = futs[fut]
                    append_jsonl(rdir / "methods_errors.jsonl", {"model": m["name"], "method": meth,
                                 "item": it["item_id"], "lang": it["lang_cond"], "error": repr(e)})
                if n % 50 == 0:
                    print(f"  {n}/{len(jobs)}")
        print(f"{m['name']}: done.")


if __name__ == "__main__":
    main()
