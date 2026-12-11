"""Table T11: does any method give a statistically significant improvement?

Unit of pairing: one model x language x item. Each method is compared on the same units with:
  - compliance (trace in the input language) vs the instruction-only baseline (main run, 'native'): McNemar
  - accuracy vs free reasoning (main run, 'free'): McNemar
  - tokens per correct answer and latency per correct answer vs free: paired bootstrap (2,000 samples)
One row per model and method, plus a row 'all' with the units of all models pooled.
p-values get Holm correction per outcome over the whole table.
"""
import re

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from common import ROOT, load_config, read_jsonl

B = 2000


def letter(text):
    found = re.findall(r"\b([ABCD])\b", text or "")
    return found[-1] if found else None


def mc(a, b):
    """McNemar exact test on paired 0/1 vectors. Returns (rate_a, rate_b, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    t = [[(a & b).sum(), (a & ~b).sum()], [(~a & b).sum(), (~a & ~b).sum()]]
    p = mcnemar(t, exact=True).pvalue if (t[0][1] + t[1][0]) > 0 else 1.0
    return a.mean(), b.mean(), p


def per_correct_ratio(x_cost, x_ok, b_cost, b_ok, rng):
    def pc(c, k):
        return c.sum(axis=-1) / np.maximum(k.sum(axis=-1), 1)
    idx = rng.integers(0, len(x_cost), size=(B, len(x_cost)))
    ratio = pc(x_cost[idx], x_ok[idx]) / pc(b_cost[idx], b_ok[idx])
    point = pc(x_cost, x_ok) / pc(b_cost, b_ok)
    p = min(1.0, 2 * min((ratio <= 1).mean(), (ratio >= 1).mean()))
    return point, np.percentile(ratio, 2.5), np.percentile(ratio, 97.5), p


def main():
    cfg = load_config()
    rdir = ROOT / cfg["results_dir"]
    rng = np.random.default_rng(cfg["seed"])
    items = {(it["item_id"], it["lang_cond"]): it["answer"] for it in read_jsonl(ROOT / cfg["items_file"])}
    rows = []
    for m in cfg["models"]:
        rows += read_jsonl(rdir / f"methods_{m['name']}.jsonl")
    if not rows:
        raise SystemExit("No method results yet.")
    me = pd.DataFrame(rows)
    me["correct"] = [int(letter(a) == items.get((i, l))) for a, i, l in zip(me.answer_text, me.item_id, me.lang_cond)]
    me["total_tokens"] = me["input_tokens"] + me["output_tokens"]
    me["compliant"] = (me["trace_lang"] == me["target_lang"]).astype(int)

    base = pd.read_csv(rdir / "scored.csv")
    base = base[base["rep"] == 0]
    names = {k: v["name"] for k, v in cfg["languages"].items()}
    base["target_lang"] = base["lang_cond"].map(names)
    base["compliant"] = (base["trace_lang"] == base["target_lang"]).astype(int)
    key = ["model", "lang_cond", "item_id"]
    free = base[base["condition"] == "free"].set_index(key)
    native = base[base["condition"] == "native"].set_index(key)

    out = []
    for (model, method), g in list(me.groupby(["model", "method"])) + [(("all", meth), gg) for meth, gg in me.groupby("method")]:
        g = g.set_index(key)
        ids = g.index.intersection(free.index).intersection(native.index)
        if len(ids) < 10:
            continue
        x, f, n = g.loc[ids], free.loc[ids], native.loc[ids]
        c_m, c_b, p_c = mc(x["compliant"], n["compliant"])
        a_m, a_b, p_a = mc(x["correct"], f["correct"])
        t, tl, th, p_t = per_correct_ratio(x["total_tokens"].to_numpy(float), x["correct"].to_numpy(),
                                           f["total_tokens"].to_numpy(float), f["correct"].to_numpy(), rng)
        l, ll, lh, p_l = per_correct_ratio(x["latency_s"].to_numpy(float), x["correct"].to_numpy(),
                                           f["latency_s"].to_numpy(float), f["correct"].to_numpy(), rng)
        out.append({"model": model, "method": method, "n_units": len(ids),
                    "compliance": c_m, "compliance_instruction_only": c_b, "p_compliance": p_c,
                    "share_trace_english": float((x["trace_lang"] == "English").mean()),
                    "accuracy": a_m, "accuracy_free": a_b, "p_accuracy": p_a,
                    "tokens_per_correct_vs_free": t, "tpc_ci_low": tl, "tpc_ci_high": th, "p_tpc": p_t,
                    "latency_per_correct_vs_free": l, "lpc_ci_low": ll, "lpc_ci_high": lh, "p_lpc": p_l,
                    "mean_attempts": float(x["attempts"].mean()),
                    "mean_interventions": float(x["interventions"].mean()) if "interventions" in x else None,
                    "chunk_on_target": float(x["chunk_on_target"].mean()) if "chunk_on_target" in x else None})
    t = pd.DataFrame(out)
    for col in ["p_compliance", "p_accuracy", "p_tpc", "p_lpc"]:
        t[col + "_holm"] = multipletests(t[col].fillna(1), method="holm")[1]
    tdir = rdir / "tables"
    tdir.mkdir(exist_ok=True)
    t.to_csv(tdir / "T11_methods.csv", index=False)
    show = ["model", "method", "n_units", "compliance", "p_compliance_holm", "accuracy", "p_accuracy_holm",
            "tokens_per_correct_vs_free", "p_tpc_holm"]
    print(t[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
