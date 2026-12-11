"""Step 3. Score all calls. Writes results/scored.csv (one row per call).

Adds: predicted letter, correct, cost in USD, detected trace language,
and whether the trace language follows the instruction.
"""
import re

import numpy as np
import pandas as pd

from common import ROOT, load_config, read_jsonl

LETTER = re.compile(r"\b([ABCD])\b")


def parse_letter(text: str):
    """Take the last standalone A-D in the answer text."""
    found = LETTER.findall(text or "")
    return found[-1] if found else None


def price(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan  # FILL_ME or missing.


def make_detector(names):
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError:
        print("lingua not installed: skip trace language.")
        return None
    langs = [getattr(Language, n.upper()) for n in names if hasattr(Language, n.upper())]
    return LanguageDetectorBuilder.from_languages(*langs).build()


def detect(detector, text):
    if detector is None or not text or len(text) < 40:
        return None
    lang = detector.detect_language_of(text[:4000])
    return lang.name.title() if lang else None


def main():
    cfg = load_config()
    rdir = ROOT / cfg["results_dir"]
    items = pd.DataFrame(read_jsonl(ROOT / cfg["items_file"]))
    items = items[["item_id", "lang_cond", "answer", "cultural_sensitivity_label",
                   "subject_category", "region", "country"]]
    rows = []
    for m in cfg["models"]:
        for r in read_jsonl(rdir / f"{m['name']}.jsonl"):
            r.pop("usage_raw", None)
            r["price_in"], r["price_out"] = price(m.get("ref_price_in")), price(m.get("ref_price_out"))
            rows.append(r)
    if not rows:
        raise SystemExit("No results yet.")
    df = pd.DataFrame(rows)
    # Keep only results made from the current item text (an item edited later is run again).
    cur = {}
    from common import system_prompt, user_prompt
    import hashlib
    names = {k: v["name"] for k, v in cfg["languages"].items()}
    from common import prompt_hash
    for it in read_jsonl(ROOT / cfg["items_file"]):
        for cond in cfg["reasoning_conditions"]:
            cur[(it["lang_cond"], cond, it["item_id"])] = prompt_hash(cfg, it, cond)
    df["current"] = [cur.get((a, b, c)) == h for a, b, c, h in
                     zip(df["lang_cond"], df["condition"], df["item_id"], df["prompt_hash"])]
    print(f"Results from old item text (ignored): {int((~df['current']).sum())}")
    df = df[df["current"]].drop(columns="current").drop_duplicates("key", keep="last")
    df = df.merge(items, on=["item_id", "lang_cond"], how="left")
    for col in ["gpu_s", "load_s", "prompt_eval_s", "eval_s", "total_s", "gen_tok_per_s", "workers"]:
        if col not in df:
            df[col] = np.nan

    # Exact input tokens from the model tokenizer, if count_input_tokens.py was run.
    tok_path = ROOT / "data" / "input_tokens.csv"
    df["input_tokens_api"] = df["input_tokens"]
    if tok_path.exists():
        tok = pd.read_csv(tok_path)
        df = df.drop(columns="input_tokens").merge(tok, on=["model", "lang_cond", "condition", "item_id"], how="left")
        df["input_tokens"] = df["input_tokens"].fillna(df["input_tokens_api"])
    else:
        print("data/input_tokens.csv not found: use API input counts.")

    df["pred"] = df["answer_text"].map(parse_letter)
    df["correct"] = (df["pred"] == df["answer"]).astype(int)
    df["answer_tokens"] = df["output_tokens"] - df["reasoning_tokens"]
    df["total_tokens"] = df["input_tokens"] + df["output_tokens"]
    df["cost_usd"] = (df["input_tokens"] * df["price_in"] + df["output_tokens"] * df["price_out"]) / 1e6
    df["truncated"] = df["stop_reason"].astype(str).str.contains("max_tokens|MAX_TOKENS|incomplete|length")
    df["loop_stopped"] = df["stop_reason"].astype(str).eq("loop")

    # Loop guard, one rule for all stages. Calls made without the guard (stages 10 and 50, methods) are
    # checked afterwards on the stored text, with the same rule: where it fires, the output tokens are cut
    # at the same share of the text. A stopped call counts as no answer. The values before this step are
    # kept in *_noguard columns for the sensitivity analysis.
    from providers import LoopGuard
    df["output_tokens_noguard"], df["correct_noguard"] = df["output_tokens"], df["correct"]
    df["loop_applied_after"] = False
    if (cfg.get("loop_guard") or {}).get("enabled"):
        gcfg = {"loop_guard": dict(cfg["loop_guard"], enabled=True)}
        guarded = df["loop_guard"].fillna(False).astype(bool) if "loop_guard" in df else pd.Series(False, index=df.index)
        for i in df.index[~guarded]:
            text = (df.at[i, "trace_text"] if isinstance(df.at[i, "trace_text"], str) else "") + \
                   (df.at[i, "answer_text"] if isinstance(df.at[i, "answer_text"], str) else "")
            g = LoopGuard(gcfg)
            if g.feed(text) and text:
                share = g.fired_at / len(text)
                df.at[i, "output_tokens"] = round(df.at[i, "output_tokens"] * share)
                df.at[i, "reasoning_tokens"] = df.at[i, "output_tokens"]
                df.at[i, "loop_applied_after"] = True
        df["loop_stopped"] = df["loop_stopped"] | df["loop_applied_after"]
        df.loc[df["loop_stopped"], "correct"] = 0
        df["answer_tokens"] = df["output_tokens"] - df["reasoning_tokens"]
        df["total_tokens"] = df["input_tokens"] + df["output_tokens"]
        df["cost_usd"] = (df["input_tokens"] * df["price_in"] + df["output_tokens"] * df["price_out"]) / 1e6
        print(f"Loop guard: {int(df['loop_stopped'].sum())} calls stopped "
              f"({int(df['loop_applied_after'].sum())} of them applied after the fact).")

    names = sorted({v["name"] for v in cfg["languages"].values()})
    det = make_detector(names)
    # Some models (e.g. phi4-reasoning in Ollama) write the reasoning into the answer text, not a separate field.
    trace = [t if isinstance(t, str) and t.strip() else (a if isinstance(a, str) and len(a) > 200 else "")
             for t, a in zip(df["trace_text"], df["answer_text"])]
    df["trace_in_answer"] = [not (isinstance(t, str) and t.strip()) and len(x) > 0 for t, x in zip(df["trace_text"], trace)]
    df["trace_lang"] = [detect(det, t) for t in trace]
    lang_name = df["lang_cond"].map({k: v["name"] for k, v in cfg["languages"].items()})
    target = np.where(df["condition"].isin(["en", "en_prefix"]), "English",
                      np.where(df["condition"].isin(["native", "native_prefix"]), lang_name, None))
    df["trace_follows"] = np.where(pd.isna(target) | df["trace_lang"].isna(), np.nan,
                                   (df["trace_lang"] == target).astype(float))

    # Sanity checks. Known API issues: missing thought counts, output_tokens inflated by re-summing.
    bad = df[(df["reasoning_tokens"].isna()) | (df["answer_tokens"] < 0) | (df["answer_tokens"] > 200)]
    print(f"{len(df)} calls scored. {len(bad)} calls with suspect token counts (see suspect.csv).")
    bad[["key", "input_tokens", "reasoning_tokens", "output_tokens"]].to_csv(rdir / "suspect.csv", index=False)
    print(f"No letter parsed: {df['pred'].isna().sum()}. Truncated: {int(df['truncated'].sum())}.")

    df.drop(columns=["trace_text"]).to_csv(rdir / "scored.csv", index=False, encoding="utf-8")
    print(f"Wrote {rdir / 'scored.csv'}")


if __name__ == "__main__":
    main()
