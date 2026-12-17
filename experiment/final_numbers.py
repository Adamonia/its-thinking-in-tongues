"""Numbers for the article (Results 4.1-4.10). Reads results/scored.csv and data/items.jsonl only.
Usage: python final_numbers.py   Writes results/tables/F_*.csv and prints a summary."""
import json
import numpy as np, pandas as pd
from math import comb
from common import ROOT, load_config, read_jsonl

cfg = load_config(); OUT = ROOT / cfg["results_dir"] / "tables"
B = 2000; rng = np.random.default_rng(42)
MODELS = ["qwen4", "nemotron", "gptoss", "phi4r"]
COND200 = ["free", "native", "en_prefix", "native_prefix"]
d = pd.read_csv(ROOT / cfg["results_dir"] / "scored.csv", low_memory=False)
d = d[(d.rep == 0) & d.condition.isin(COND200)].drop_duplicates("key", keep="last")
d["tok"] = d.total_tokens.astype(float); d["cor"] = d.correct.astype(float)
NON = sorted(l for l in d.lang_cond.unique() if l != "en")

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[i])); out[i] = run
    return out
def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); n1, n2 = int((a & ~b).sum()), int((~a & b).sum()); n = n1 + n2
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n1, n2) + 1)) / 2 ** n)
def pboot(bs, null=1.0):
    return min(1.0, 2 * min((bs <= null).mean(), (bs >= null).mean()))
def sums(g, items, col):
    return g.groupby("item_id")[col].sum().reindex(items).fillna(0).values

def paired(m, ca, la, cb, lb):
    """Tokens per correct answer, A vs B, on items present in both; la/lb: list of languages pooled per item."""
    A = d[(d.model == m) & (d.condition == ca) & d.lang_cond.isin(la)]; Bf = d[(d.model == m) & (d.condition == cb) & d.lang_cond.isin(lb)]
    ka = A.set_index(["item_id", "lang_cond"]); kb = Bf.set_index(["item_id", "lang_cond"])
    if la == lb:  # same languages: keep the item x language pairs present in both
        idx = ka.index.intersection(kb.index); A, Bf = ka.loc[idx].reset_index(), kb.loc[idx].reset_index()
    items = np.array(sorted(set(A.item_id) & set(Bf.item_id)))
    ta, ca_, tb, cb_ = sums(A, items, "tok"), sums(A, items, "cor"), sums(Bf, items, "tok"), sums(Bf, items, "cor")
    I = rng.integers(0, len(items), (B, len(items)))
    r0 = (ta.sum() / max(ca_.sum(), 1)) / (tb.sum() / max(cb_.sum(), 1))
    bs = (ta[I].sum(1) / np.maximum(ca_[I].sum(1), 1)) / (tb[I].sum(1) / np.maximum(cb_[I].sum(1), 1))
    pa = A.set_index(["item_id", "lang_cond"]).cor; pb = Bf.set_index(["item_id", "lang_cond"]).cor
    if la == lb:
        acc_p = mcnemar(pa.loc[idx].values, pb.loc[idx].values)
    else:  # different languages: pair by item (mean correctness per item)
        acc_p = mcnemar(A.groupby("item_id").cor.mean().reindex(items).values > .5, Bf.groupby("item_id").cor.mean().reindex(items).values > .5)
    return dict(ratio=r0, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=pboot(bs), acc_a=A.cor.mean(), acc_b=Bf.cor.mean(),
                p_acc=acc_p, n_items=len(items), n_units=len(A))

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
P = lambda s: print("\n" + "=" * 8, s)

# ---------- 4.1 runs
P("4.1 Runs (200-item stage, 4 conditions, rep 0)")
run = d.groupby("model").agg(calls=("key", "size"), truncated=("stop_reason", lambda s: (s == "length").mean()),
                             loops=("loop_stopped", "mean"), unparsed=("pred", lambda s: s.isna().mean()))
fe = d[d.condition == "free"].groupby("model").trace_lang.apply(lambda s: (s == "English").mean())
run["free_trace_english_all_inputs"] = fe
fx = d[(d.condition == "free") & (d.lang_cond != "en")].groupby("model").trace_lang.apply(lambda s: (s == "English").mean())
run["free_trace_english_nonEN_inputs"] = fx
print(run.round(4).to_string())

# ---------- 4.2/4.3 decomposition of the free-reasoning tax
P("4.3 Decomposition, free reasoning, non-English pooled vs English (per correct answer)")
rows = []
for m in MODELS:
    g = d[(d.model == m) & (d.condition == "free")]
    e, x = g[g.lang_cond == "en"], g[g.lang_cond != "en"]
    ie, oe = e.input_tokens.sum() / e.cor.sum(), e.output_tokens.sum() / e.cor.sum()
    ix, ox = x.input_tokens.sum() / x.cor.sum(), x.output_tokens.sum() / x.cor.sum()
    rows.append(dict(model=m, input_ratio=ix / ie, output_ratio=ox / oe, total_ratio=(ix + ox) / (ie + oe),
                     share_input_en=ie / (ie + oe), share_extra_from_input=(ix - ie) / ((ix - ie) + (ox - oe)),
                     acc_en=e.cor.mean(), acc_x=x.cor.mean()))
    for l in ["pl", "pl_pe"]:
        y = g[g.lang_cond == l]; iy, oy = y.input_tokens.sum() / y.cor.sum(), y.output_tokens.sum() / y.cor.sum()
        rows.append(dict(model=m + ":" + l, input_ratio=iy / ie, output_ratio=oy / oe, total_ratio=(iy + oy) / (ie + oe),
                         share_input_en=ie / (ie + oe), share_extra_from_input=(iy - ie) / ((iy - ie) + (oy - oe)), acc_en=e.cor.mean(), acc_x=y.cor.mean()))
dec = pd.DataFrame(rows); dec.round(4).to_csv(OUT / "F_decomposition.csv", index=False); print(dec.round(3).to_string(index=False))

# ---------- language tax table per model x language (free), Holm over the 60 rows
P("4.3 Language tax per language (free): tokens per correct answer vs English")
rows = []
for m in MODELS:
    for l in NON:
        r = paired(m, "free", [l], "free", ["en"]); rows.append(dict(model=m, lang=l, **r))
tax = pd.DataFrame(rows); tax["p_holm"] = holm(tax.p); tax["p_acc_holm"] = holm(tax.p_acc)
tax.round(4).to_csv(OUT / "F_tax_free.csv", index=False)
print(tax.pivot(index="lang", columns="model", values="ratio").round(2).to_string())
print("significant (Holm) per model:", tax.groupby("model").apply(lambda g: int((g.p_holm < .05).sum()), include_groups=False).to_dict())
pooled = []
for m in MODELS:
    r = paired(m, "free", NON, "free", ["en"]); pooled.append(dict(model=m, **r))
print(pd.DataFrame(pooled).round(4).to_string(index=False))

# ---------- 4.5 conditions: within-path comparisons and difference-in-differences
P("4.5 Conditions")
rows = []
for m in MODELS:
    rows.append(dict(model=m, test="naive vs free (chat path, non-English)", **paired(m, "native", NON, "free", NON)))
    rows.append(dict(model=m, test="forced X vs forced English (raw path, non-English)", **paired(m, "native_prefix", NON, "en_prefix", NON)))
    rows.append(dict(model=m, test="path effect: forced English vs free, English questions", **paired(m, "en_prefix", ["en"], "free", ["en"])))
cmp_ = pd.DataFrame(rows)
cmp_["p_holm"] = cmp_.groupby("test").p.transform(holm); cmp_["p_acc_holm"] = cmp_.groupby("test").p_acc.transform(holm)
cmp_.round(4).to_csv(OUT / "F_conditions.csv", index=False); print(cmp_.round(3).to_string(index=False))

P("4.5 Difference-in-differences: does forcing English shrink the language tax?")
rows = []
for m in MODELS:
    g = d[d.model == m]; items = np.array(sorted(g.item_id.unique()))
    S = {}
    for c in ["free", "en_prefix"]:
        for k, langs in (("x", NON), ("e", ["en"])):
            h = g[(g.condition == c) & g.lang_cond.isin(langs)]
            S[c, k, "t"], S[c, k, "c"] = sums(h, items, "tok"), sums(h, items, "cor")
    def tax_(c, I=None):
        f = (lambda a: a.sum()) if I is None else (lambda a: a[I].sum(1))
        return (f(S[c, "x", "t"]) / np.maximum(f(S[c, "x", "c"]), 1)) / (f(S[c, "e", "t"]) / np.maximum(f(S[c, "e", "c"]), 1))
    I = rng.integers(0, len(items), (B, len(items))); bs = tax_("en_prefix", I) / tax_("free", I)
    rows.append(dict(model=m, tax_free=tax_("free"), tax_forced_en=tax_("en_prefix"), did=tax_("en_prefix") / tax_("free"),
                     lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=pboot(bs)))
did = pd.DataFrame(rows); did["p_holm"] = holm(did.p); did.round(4).to_csv(OUT / "F_did.csv", index=False); print(did.round(3).to_string(index=False))

# per-language forced X vs forced English, Holm within model
P("4.5 Forced X vs forced English per language (count of Holm-significant languages)")
rows = []
for m in MODELS:
    for l in NON:
        rows.append(dict(model=m, lang=l, **paired(m, "native_prefix", [l], "en_prefix", [l])))
fx = pd.DataFrame(rows); fx["p_holm"] = fx.groupby("model").p.transform(holm); fx["p_acc_holm"] = fx.groupby("model").p_acc.transform(holm)
fx.round(4).to_csv(OUT / "F_forcedX_vs_forcedEN.csv", index=False)
print(fx.groupby("model").apply(lambda g: pd.Series(dict(more_tokens=int(((g.p_holm < .05) & (g.ratio > 1)).sum()),
      fewer_tokens=int(((g.p_holm < .05) & (g.ratio < 1)).sum()), lower_acc=int(((g.p_acc_holm < .05) & (g.acc_a < g.acc_b)).sum()))), include_groups=False).to_string())
print(fx[fx.lang.isin(["pl", "pl_pe"])].round(3).to_string(index=False))

# ---------- naive compliance
P("4.5 Share of traces in the input language (non-English inputs)")
tl = {"pl": "Polish", "pl_pe": "Polish", "ru": "Russian", "es": "Spanish", "hi": "Hindi", "zh": "Chinese", "ar": "Arabic", "sw": "Swahili",
      "yo": "Yoruba", "id": "Indonesian", "te": "Telugu", "tr": "Turkish", "ja": "Japanese", "ko": "Korean", "vi": "Vietnamese"}
x = d[d.lang_cond != "en"].copy(); x["in_lang"] = x.trace_lang == x.lang_cond.map(tl)
print(x.pivot_table(index="model", columns="condition", values="in_lang", aggfunc="mean").round(3).to_string())

# ---------- 4.7 Polish MT vs PE on the changed items
P("4.7 Polish MT vs post-edited, items whose text changed")
it = {(i["item_id"], i["lang_cond"]): i for i in read_jsonl(ROOT / cfg["items_file"])}
key = lambda i: " ".join(str(i[k]) for k in ("question", "option_a", "option_b", "option_c", "option_d"))
changed = sorted({iid for (iid, l) in it if l == "pl" and (iid, "pl_pe") in it and key(it[iid, "pl"]) != key(it[iid, "pl_pe"])})
in200 = set(d.item_id.unique()); ch200 = [i for i in changed if i in in200]
print(f"changed items: {len(changed)} of 400; in the 200-item set: {len(ch200)}")
rows = []
dd = d[d.item_id.isin(ch200)]
for m in MODELS:
    for c in COND200:
        g = dd[(dd.model == m) & (dd.condition == c)]
        a, b = g[g.lang_cond == "pl_pe"].set_index("item_id"), g[g.lang_cond == "pl"].set_index("item_id")
        ids = a.index.intersection(b.index); a, b = a.loc[ids], b.loc[ids]
        I = rng.integers(0, len(ids), (B, len(ids)))
        ta, ca, tb, cb = a.tok.values, a.cor.values, b.tok.values, b.cor.values
        r0 = (ta.sum() / max(ca.sum(), 1)) / (tb.sum() / max(cb.sum(), 1))
        bs = (ta[I].sum(1) / np.maximum(ca[I].sum(1), 1)) / (tb[I].sum(1) / np.maximum(cb[I].sum(1), 1))
        rows.append(dict(model=m, cond=c, n=len(ids), acc_mt=cb.mean(), acc_pe=ca.mean(), p_acc=mcnemar(ca, cb), ratio_pe_mt=r0,
                         lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=pboot(bs)))
pe = pd.DataFrame(rows); pe["p_holm"] = holm(pe.p); pe["p_acc_holm"] = holm(pe.p_acc); pe.round(4).to_csv(OUT / "F_polish_changed.csv", index=False)
print(pe.round(3).to_string(index=False))

# ---------- task type inside the data: STEM vs other subjects
P("Task type: language tax (free) and forced X vs forced English, STEM vs non-STEM items")
cat = d.drop_duplicates("item_id").set_index("item_id").subject_category
print(cat.value_counts().to_string())
rows = []
for m in MODELS:
    for name, (ca, la, cb, lb) in {"tax_free": ("free", NON, "free", ["en"]), "forcedX_vs_forcedEN": ("native_prefix", NON, "en_prefix", NON)}.items():
        res = {}
        for grp in ("STEM", "other"):
            ids = set(cat[cat == "STEM"].index) if grp == "STEM" else set(cat[cat != "STEM"].index)
            sub = d[d.item_id.isin(ids)]
            A = sub[(sub.model == m) & (sub.condition == ca) & sub.lang_cond.isin(la)]; Bf = sub[(sub.model == m) & (sub.condition == cb) & sub.lang_cond.isin(lb)]
            items = np.array(sorted(set(A.item_id) & set(Bf.item_id)))
            ta, cA, tb, cB = sums(A, items, "tok"), sums(A, items, "cor"), sums(Bf, items, "tok"), sums(Bf, items, "cor")
            I = rng.integers(0, len(items), (B, len(items)))
            res[grp] = ((ta.sum() / cA.sum()) / (tb.sum() / cB.sum()),
                        (ta[I].sum(1) / np.maximum(cA[I].sum(1), 1)) / (tb[I].sum(1) / np.maximum(cB[I].sum(1), 1)), len(items))
        rr = res["STEM"][1] / res["other"][1]
        rows.append(dict(model=m, test=name, stem=res["STEM"][0], other=res["other"][0], n_stem=res["STEM"][2], n_other=res["other"][2],
                         stem_vs_other=res["STEM"][0] / res["other"][0], lo=np.percentile(rr, 2.5), hi=np.percentile(rr, 97.5), p=pboot(rr)))
tt = pd.DataFrame(rows); tt["p_holm"] = tt.groupby("test").p.transform(holm); tt.round(4).to_csv(OUT / "F_task_type.csv", index=False)
print(tt.round(3).to_string(index=False))
