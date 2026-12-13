"""Interim look at one model's 200-item results. Reads results only; writes nothing."""
import json, re, sys
import numpy as np, pandas as pd
from math import comb
from common import ROOT, load_config, read_jsonl
from providers import LoopGuard

M = sys.argv[1] if len(sys.argv) > 1 else "qwen4"
cfg = load_config()
items = {(i["item_id"], i["lang_cond"]): i["answer"] for i in read_jsonl(ROOT / cfg["items_file"])}
tok = pd.read_csv(ROOT / "data/input_tokens.csv")
tok = tok[tok.model == M].set_index(["lang_cond", "condition", "item_id"]).input_tokens
L = re.compile(r"\b([ABCD])\b")
rows = []
gcfg = {"loop_guard": dict(cfg["loop_guard"], enabled=True)}
for r in read_jsonl(ROOT / cfg["results_dir"] / f"{M}.jsonl"):
    if r.get("rep", 0) != 0:
        continue
    a = r.get("answer_text") or ""
    x = L.findall(a[-300:]); pred = x[-1] if x else None
    out = r.get("output_tokens") or 0
    loop = r.get("stop_reason") == "loop"
    if not r.get("loop_guard"):
        g = LoopGuard(gcfg); t = (r.get("trace_text") or "") + a
        if t and g.feed(t):
            out = round(out * g.fired_at / len(t)); loop = True
    inp = r.get("input_tokens")
    key = (r["lang_cond"], r["condition"], r["item_id"])
    if key in tok.index:
        inp = tok[key]
    rows.append(dict(lang=r["lang_cond"], cond=r["condition"], item=r["item_id"], tokens=(inp or 0) + out,
                     correct=int(pred == items.get((r["item_id"], r["lang_cond"])) and not loop), loop=loop))
d = pd.DataFrame(rows).drop_duplicates(["lang", "cond", "item"], keep="last")
rng = np.random.default_rng(42)

def boot(x, xc, b, bc):
    r0 = (x.sum() / max(xc.sum(), 1)) / (b.sum() / max(bc.sum(), 1))
    idx = rng.integers(0, len(x), (2000, len(x)))
    r = (x[idx].sum(1) / np.maximum(xc[idx].sum(1), 1)) / (b[idx].sum(1) / np.maximum(bc[idx].sum(1), 1))
    return r0, np.percentile(r, 2.5), np.percentile(r, 97.5), min(1, 2 * min((r <= 1).mean(), (r >= 1).mean()))

def mcn(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); n1, n2 = int((a & ~b).sum()), int((~a & b).sum()); n = n1 + n2
    return 1.0 if n == 0 else min(1, 2 * sum(comb(n, i) for i in range(min(n1, n2) + 1)) / 2 ** n)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); out = np.empty_like(p); m = len(p); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); out[i] = run
    return out

def pair(c1, l1, c2, l2):
    a = d[(d.cond == c1) & (d.lang == l1)].set_index("item"); b = d[(d.cond == c2) & (d.lang == l2)].set_index("item")
    ids = a.index.intersection(b.index); a, b = a.loc[ids], b.loc[ids]
    r, lo, hi, p = boot(a.tokens.values.astype(float), a.correct.values, b.tokens.values.astype(float), b.correct.values)
    return dict(n=len(ids), acc1=a.correct.mean(), acc2=b.correct.mean(), p_acc=mcn(a.correct, b.correct), ratio=r, lo=lo, hi=hi, p=p)

langs = [l for l in sorted(d.lang.unique()) if l != "en"]
print(f"== {M}: calls {len(d)}, items {d.item.nunique()}, loops {int(d.loop.sum())}")
print("\n1) Free reasoning: tokens per correct answer vs English (same items)")
t = pd.DataFrame([dict(lang=l, **pair("free", l, "free", "en")) for l in langs]); t["p_holm"] = holm(t.p)
print(t.round(3).sort_values("ratio", ascending=False).to_string(index=False))
print("\n2) Forced X vs forced English, same question language")
t2 = pd.DataFrame([dict(lang=l, **pair("native_prefix", l, "en_prefix", l)) for l in langs]); t2["p_holm"] = holm(t2.p); t2["p_acc_holm"] = holm(t2.p_acc)
print(t2.round(3).sort_values("ratio", ascending=False).to_string(index=False))
print("\n3) Forced English vs free, same language (is English reasoning cheaper than letting the model choose?)")
t3 = pd.DataFrame([dict(lang=l, **pair("en_prefix", l, "free", l)) for l in langs]); t3["p_holm"] = holm(t3.p); t3["p_acc_holm"] = holm(t3.p_acc)
print(t3.round(3).sort_values("ratio", ascending=False).to_string(index=False))
print("\n4) Accuracy by condition (non-English)")
print(d[d.lang != "en"].groupby("cond").correct.mean().round(3).to_string())
print("\n5) Pooled over languages (item x language pairs)")
for c1, c2 in [("native_prefix", "en_prefix"), ("en_prefix", "free"), ("native", "free"), ("native_prefix", "free")]:
    a = d[(d.cond == c1) & (d.lang != "en")].set_index(["item", "lang"]); b = d[(d.cond == c2) & (d.lang != "en")].set_index(["item", "lang"])
    ids = a.index.intersection(b.index); a, b = a.loc[ids], b.loc[ids]
    r, lo, hi, p = boot(a.tokens.values.astype(float), a.correct.values, b.tokens.values.astype(float), b.correct.values)
    print(f"{c1:14s} vs {c2:10s} n={len(ids)} tokens/correct x{r:.2f} [{lo:.2f},{hi:.2f}] p={p:.4f} | acc {a.correct.mean():.3f} vs {b.correct.mean():.3f} p={mcn(a.correct,b.correct):.4g}")
