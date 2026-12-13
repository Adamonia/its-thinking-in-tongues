"""Interim CS vs CA split for one model. Reads results only. Usage: python3 peek_cs.py qwen4"""
src = open("peek.py").read().split("langs = [l for l")[0]
exec(src)
lab = {i["item_id"]: i["cultural_sensitivity_label"] for i in read_jsonl(ROOT / cfg["items_file"]) if i["lang_cond"] == "en"}
d["cs"] = d.item.map(lab)
CS = np.array(sorted(d[d.cs == "CS"].item.unique())); CA = np.array(sorted(d[d.cs == "CA"].item.unique()))
print(f"== {M}: calls {len(d)}; items CS {len(CS)} CA {len(CA)}")
B = 2000
I1 = rng.integers(0, len(CS), (B, len(CS))); I0 = rng.integers(0, len(CA), (B, len(CA)))

def arr(sub, items):
    g = sub.groupby("item").agg(t=("tokens", "sum"), c=("correct", "sum"), n=("correct", "size")).reindex(items).fillna(0)
    return g.t.values.astype(float), g.c.values.astype(float), g.n.values.astype(float)
def stats(sub, i1=slice(None), i0=slice(None)):
    t1, c1, n1 = arr(sub, CS); t0, c0, n0 = arr(sub, CA)
    return t1, c1, n1, t0, c0, n0
def est(a, i1=None, i0=None):
    t1, c1, n1, t0, c0, n0 = a
    if i1 is not None:
        t1, c1, n1 = t1[i1], c1[i1], n1[i1]; t0, c0, n0 = t0[i0], c0[i0], n0[i0]
    r = (t1.sum(-1) / np.maximum(c1.sum(-1), 1)) / (t0.sum(-1) / np.maximum(c0.sum(-1), 1))
    acc = c1.sum(-1) / np.maximum(n1.sum(-1), 1) - c0.sum(-1) / np.maximum(n0.sum(-1), 1)
    return r, acc
def pv(x, null): return min(1, 2 * min((x <= null).mean(), (x >= null).mean()))
def show(name, sub, en=None):
    a = stats(sub); r0, a0 = est(a); rb, ab = est(a, I1, I0)
    t1, c1, n1, t0, c0, n0 = a
    s = (f"{name:20s} acc CS {c1.sum()/n1.sum():.3f} CA {c0.sum()/n0.sum():.3f} d={a0:+.3f} p={pv(ab,0):.3g} | "
         f"tok/correct CS/CA x{r0:.2f} [{np.percentile(rb,2.5):.2f},{np.percentile(rb,97.5):.2f}] p={pv(rb,1):.3g}")
    if en is not None:
        e = stats(en); re0, _ = est(e); reb, _ = est(e, I1, I0); ib = rb / reb
        s += f" | vs English x{r0/re0:.2f} [{np.percentile(ib,2.5):.2f},{np.percentile(ib,97.5):.2f}] p={pv(ib,1):.3g}"
    print(s)
for c in ["free", "native", "en_prefix", "native_prefix"]:
    en = d[(d.cond == c) & (d.lang == "en")] if c in ("free", "en_prefix") else None
    print(f"\n-- condition {c}")
    if en is not None: show("English", en)
    show("non-English pooled", d[(d.cond == c) & (d.lang != "en")], en)
print("\n-- per language, free reasoning")
for l in sorted(d.lang.unique()):
    if l != "en": show(l, d[(d.cond == "free") & (d.lang == l)])
