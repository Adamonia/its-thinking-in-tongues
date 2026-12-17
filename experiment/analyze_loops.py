"""T14: loop-guard sensitivity. Reads results/scored.csv only.
Writes T14_loop_sensitivity.csv (per model: guard vs no guard), T14_loop_rate.csv (model x language),
T14_full_run_check.csv (stopped calls that were run again in full without the guard)."""
import ast, re
import numpy as np, pandas as pd
from common import ROOT, load_config

cfg = load_config(); out = ROOT / cfg["results_dir"] / "tables"
d = pd.read_csv(ROOT / cfg["results_dir"] / "scored.csv", low_memory=False)
d = d[d.rep == 0].drop_duplicates("key", keep="last")
d = d[d.condition.isin(["free", "native", "en_prefix", "native_prefix"])]
rng = np.random.default_rng(42)
L = re.compile(r"\b([ABCD])\b")

def tax(g, tok, cor):
    """Language tax: tokens per correct answer, non-English vs English, same items (free reasoning)."""
    g = g[g.condition == "free"]; x, e = g[g.lang_cond != "en"], g[g.lang_cond == "en"]
    x = x[x.item_id.isin(e.item_id)]
    return (x[tok].sum() / max(x[cor].sum(), 1)) / (e[tok].sum() / max(e[cor].sum(), 1))

rows = []
for m, g in d.groupby("model"):
    g = g.copy(); g["tot"] = g.input_tokens + g.output_tokens; g["tot_ng"] = g.input_tokens + g.output_tokens_noguard
    items = g.item_id.unique(); by = {i: g[g.item_id == i] for i in items}
    t1, t0 = tax(g, "tot", "correct"), tax(g, "tot_ng", "correct_noguard")
    bs = []
    for _ in range(300):
        s = pd.concat([by[i] for i in rng.choice(items, len(items))])
        bs.append(tax(s, "tot", "correct") / tax(s, "tot_ng", "correct_noguard"))
    bs = np.array(bs)
    rows.append(dict(model=m, calls=len(g), stopped=int(g.loop_stopped.sum()), stopped_share=g.loop_stopped.mean(),
        stopped_live=int((g.loop_stopped & ~g.loop_applied_after).sum()), stopped_after=int(g.loop_applied_after.sum()),
        output_tokens_saved=1 - g.output_tokens.sum() / g.output_tokens_noguard.sum(),
        acc_guard=g.correct.mean(), acc_noguard=g.correct_noguard.mean(),
        answers_lost=int((g.correct_noguard.astype(int) - g.correct.astype(int)).clip(lower=0).sum()),
        tax_guard=t1, tax_noguard=t0, tax_ratio=t1 / t0, tax_ratio_lo=np.percentile(bs, 2.5), tax_ratio_hi=np.percentile(bs, 97.5),
        tax_ratio_p=min(1, 2 * min((bs <= 1).mean(), (bs >= 1).mean()))))
s = pd.DataFrame(rows); s.round(4).to_csv(out / "T14_loop_sensitivity.csv", index=False)
pd.set_option("display.width", 250)
print("== Loop guard: with vs without (no-guard values: the full call, or the call as it would have run)")
print(s.round(3).to_string(index=False))

r = d.pivot_table(index="lang_cond", columns="model", values="loop_stopped", aggfunc="mean")
r.round(4).to_csv(out / "T14_loop_rate.csv")
print("\n== Share of calls stopped as loops, all four conditions"); print((r * 100).round(1).to_string())

f = d[d.full_run.notna()].copy(); fr = []
for _, x in f.iterrows():
    try: j = ast.literal_eval(x.full_run)
    except Exception: continue
    a = j.get("answer_text") or ""; p = L.findall(a[-300:])
    fr.append(dict(model=x.model, lang=x.lang_cond, full_stop=j.get("stop_reason"), full_tokens=j.get("output_tokens"),
                   guard_tokens=x.output_tokens, full_correct=int(bool(p) and p[-1] == x.answer and j.get("stop_reason") != "length")))
fr = pd.DataFrame(fr); fr.to_csv(out / "T14_full_run_check.csv", index=False)
print(f"\n== Full re-runs of stopped calls (random 10%): n={len(fr)}")
if len(fr):
    print(f"hit the 16k cap: {(fr.full_stop == 'length').mean():.1%}; ended normally: {(fr.full_stop == 'stop').mean():.1%}; "
          f"correct after full run: {fr.full_correct.mean():.1%} ({fr.full_correct.sum()} of {len(fr)}); "
          f"tokens full vs at stop: x{fr.full_tokens.sum() / fr.guard_tokens.sum():.2f}")
    print(fr.groupby("model").agg(n=("full_stop", "size"), cap=("full_stop", lambda v: (v == "length").mean()),
          correct=("full_correct", "mean")).round(3).to_string())
