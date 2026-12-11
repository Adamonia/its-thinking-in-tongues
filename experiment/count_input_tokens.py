"""Step 1b. Exact input-token counts with each model's own tokenizer and chat template.

Why: Ollama reuses cached prompt tokens, so prompt_eval_count can be smaller than the real input.
Also counts extra tokenizers (e.g. Bielik) for the tokenizer-only comparison (table T0).

Output:
  data/input_tokens.csv     model, lang_cond, condition, item_id, input_tokens
  results/tables/T0_tokenizer_premium.csv   ratio vs English per tokenizer, with p-values
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from transformers import AutoTokenizer

from common import ROOT, load_config, read_jsonl, system_prompt, user_prompt, write_atomic

# Tokenizers counted only for T0 (no inference). Bielik is gated: accept its licence on HF first.
EXTRA = {"bielik_v3": "speakleash/Bielik-11B-v3.0-Instruct"}


def count(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    except Exception:  # No chat template: count the plain text.
        ids = tok(system + "\n\n" + user)["input_ids"]
    return len(ids)


def main():
    cfg = load_config()
    items = read_jsonl(ROOT / cfg["items_file"])
    names = {k: v["name"] for k, v in cfg["languages"].items()}
    tokenizers = {m["name"]: (m["hf_tokenizer"], m.get("hf_tokenizer_subfolder")) for m in cfg["models"] if m.get("hf_tokenizer")}
    tokenizers.update({k: (v, None) for k, v in EXTRA.items()})

    rows = []
    for name, (hf_id, sub) in tokenizers.items():
        print(f"Tokenizer {name} ({hf_id})...")
        kw = {"subfolder": sub} if sub else {}
        try:
            tok = AutoTokenizer.from_pretrained(hf_id, **kw)
        except Exception:
            try:  # Repos with custom code (e.g. Qwen4): load the plain fast tokenizer, run no remote code.
                from transformers import PreTrainedTokenizerFast
                tok = PreTrainedTokenizerFast.from_pretrained(hf_id, **kw)
            except Exception as e:
                print(f"  skip: {e}")
                continue
        for it in items:
            for cond in cfg["reasoning_conditions"]:
                if (it["lang_cond"] == "en" and cond == "native") or cond.endswith("_prefix"):
                    continue  # Forced conditions: run.py counts the raw prompt with the tokenizer.
                n = count(tok, system_prompt(cond, names[it["lang_cond"]]), user_prompt(it))
                rows.append({"model": name, "lang_cond": it["lang_cond"], "condition": cond,
                             "item_id": it["item_id"], "input_tokens": n})
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "input_tokens.csv"
    write_atomic(out, df.to_csv(index=False))
    print(f"Wrote {out}")

    # T0: tokenizer premium vs English, condition "free", paired per item.
    t = []
    free = df[df["condition"] == "free"]
    for name, g in free.groupby("model"):
        en = g[g["lang_cond"] == "en"].set_index("item_id")["input_tokens"]
        for lang, gl in g.groupby("lang_cond"):
            if lang == "en":
                continue
            x = gl.set_index("item_id")["input_tokens"].reindex(en.index)
            lr = np.log(x / en)
            t.append({"tokenizer": name, "lang_cond": lang, "ratio_vs_en_geomean": float(np.exp(lr.mean())),
                      "p": wilcoxon(lr).pvalue if lr.abs().sum() > 0 else np.nan})
    t = pd.DataFrame(t)
    t["p_holm"] = multipletests(t["p"].fillna(1), method="holm")[1]
    tdir = ROOT / cfg["results_dir"] / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    t.to_csv(tdir / "T0_tokenizer_premium.csv", index=False)
    print(t.pivot(index="lang_cond", columns="tokenizer", values="ratio_vs_en_geomean").round(2))


if __name__ == "__main__":
    main()
