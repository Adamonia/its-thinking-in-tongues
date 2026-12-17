"""RQ6: which properties of the input representation predict the language tax.
Reads results only. Usage: python analyze_repr.py [model ...]  (default: all models in config)
Writes results/tables/T12_repr_lang.csv (one row per model x language) and T12_repr_fit.txt."""
import json, re, sys
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from common import ROOT, load_config, read_jsonl
from providers import LoopGuard

# Language properties. Resource class = Joshi et al. (2020) taxonomy, 0 (lowest) to 5 (highest),
# checked 14 Dec 2026 against https://microsoft.github.io/linguisticdiversity/assets/lang2tax.txt (zh = mandarin).
LANG = {  # lang: (latin_script, resource_class, family)
    "ar": (0, 5, "Afro-Asiatic"), "es": (1, 5, "Indo-European"), "hi": (0, 4, "Indo-European"),
    "id": (1, 3, "Austronesian"), "ja": (0, 5, "Japonic"), "ko": (0, 4, "Koreanic"),
    "pl": (1, 4, "Indo-European"), "pl_pe": (1, 4, "Indo-European"), "ru": (0, 4, "Indo-European"),
    "sw": (1, 2, "Niger-Congo"), "te": (0, 1, "Dravidian"), "tr": (1, 4, "Turkic"),
    "vi": (1, 4, "Austroasiatic"), "yo": (1, 2, "Niger-Congo"), "zh": (0, 5, "Sino-Tibetan"),
}
cfg = load_config()
MODELS = sys.argv[1:] or [m["name"] for m in cfg["models"] if m.get("enabled", True)]
items = {(i["item_id"], i["lang_cond"]): i["answer"] for i in read_jsonl(ROOT / cfg["items_file"])}
tok_all = pd.read_csv(ROOT / "data/input_tokens.csv")
L = re.compile(r"\b([ABCD])\b")
gcfg = {"loop_guard": dict(cfg["loop_guard"], enabled=True)}

def load(M, cond="free"):
    tok = tok_all[tok_all.model == M].set_index(["lang_cond", "condition", "item_id"]).input_tokens
    rows = []
    for r in read_jsonl(ROOT / cfg["results_dir"] / f"{M}.jsonl"):
        if r.get("rep", 0) != 0 or r["condition"] != cond:
            continue
        a = r.get("answer_text") or ""
        x = L.findall(a[-300:]); pred = x[-1] if x else None
        out = r.get("output_tokens") or 0; gpu = r.get("gpu_s") or 0.0
        loop = r.get("stop_reason") == "loop"
        if not r.get("loop_guard"):  # same after-the-fact guard as score.py; GPU time cut at the same share
            g = LoopGuard(gcfg); t = (r.get("trace_text") or "") + a
            if t and g.feed(t):
                f = g.fired_at / len(t); out = round(out * f); gpu *= f; loop = True
        key = (r["lang_cond"], r["condition"], r["item_id"])
        inp = tok[key] if key in tok.index else (r.get("input_tokens") or 0)
        rows.append(dict(model=M, lang=r["lang_cond"], item=r["item_id"], inp=inp, out=out, gpu=gpu,
                         correct=int(pred == items.get((r["item_id"], r["lang_cond"])) and not loop)))
    return pd.DataFrame(rows).drop_duplicates(["lang", "item"], keep="last")

lang_rows, item_rows = [], []
for M in MODELS:
    d = load(M)
    if d.empty:
        print(f"{M}: no data, skipped"); continue
    en = d[d.lang == "en"].set_index("item")
    for l, g in d[d.lang != "en"].groupby("lang"):
        g = g.set_index("item"); ids = g.index.intersection(en.index)
        if len(ids) < 150:  # model not finished for this language
            continue
        g, e = g.loc[ids], en.loc[ids]
        tpc = lambda x: (x.inp + x.out).sum() / max(x.correct.sum(), 1)
        lang_rows.append(dict(model=M, lang=l, n=len(ids),
            fertility=g.inp.sum() / e.inp.sum(),                    # input premium = tokenizer fertility vs English
            reasoning_ratio=g.out.sum() / e.out.sum(),
            cost_ratio=tpc(g) / tpc(e), acc=g.correct.mean(), acc_en=e.correct.mean(),
            fair_discount=1 - tpc(e) / tpc(g),  # per-token price cut that equalizes cost per correct answer with English
            gpu_ratio=(g.gpu.sum() / max(g.correct.sum(), 1)) / (e.gpu.sum() / max(e.correct.sum(), 1)),
            latin=LANG[l][0], resource=LANG[l][1], family=LANG[l][2]))
        for it, row in g.iterrows():
            item_rows.append(dict(model=M, lang=l, item=it, latin=LANG[l][0], resource=LANG[l][1],
                log_fert=np.log(row.inp / e.loc[it].inp), log_out=np.log1p(row.out) - np.log1p(e.loc[it].out),
                correct=row.correct, correct_en=e.loc[it].correct))
t = pd.DataFrame(lang_rows)
t["acc_loss"] = t.acc_en - t.acc
for c in ("fertility", "reasoning_ratio", "cost_ratio"):
    t["log_" + c] = np.log(t[c])
out = ROOT / cfg["results_dir"] / "tables"; out.mkdir(exist_ok=True)
t.round(4).to_csv(out / "T12_repr_lang.csv", index=False)
print(t.round(3).sort_values(["model", "cost_ratio"]).to_string(index=False))

rep = []
def fit(name, f, data, **kw):
    try:
        res = f(data, **kw); rep.append(f"\n=== {name}  (n={int(res.nobs)})\n{res.summary().tables[1]}")
    except Exception as ex:
        rep.append(f"\n=== {name}: not fitted ({ex})")
multi = t.model.nunique() > 1
fe = " + C(model)" if multi else ""
# Language level: one point per model x language; standard errors clustered by language.
cl = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(t.lang)[0]})
for y in ("log_cost_ratio", "log_reasoning_ratio", "acc_loss"):
    fit(f"language level: {y} ~ log fertility + latin + resource{fe}",
        lambda d, **k: smf.ols(f"{y} ~ log_fertility + latin + resource{fe}", d).fit(**k), t, **cl)
# Item level: reasoning length (log output tokens vs the same item in English), random intercept per item.
it = pd.DataFrame(item_rows)
fit(f"item level mixed: log_out ~ log_fert + latin + resource{fe} + (1|item)",
    lambda d: smf.mixedlm(f"log_out ~ log_fert + latin + resource{fe}", d, groups=d["item"]).fit(), it)
# Robustness: without Yoruba (extreme point), and leave one language out.
for y in ("log_cost_ratio", "log_reasoning_ratio"):
    tn = t[t.lang != "yo"]
    fit(f"robustness, no Yoruba: {y}", lambda d, **k: smf.ols(f"{y} ~ log_fertility + latin + resource{fe}", d).fit(**k),
        tn, cov_type="cluster", cov_kwds={"groups": pd.factorize(tn.lang)[0]})
    co = []
    for l in t.lang.unique():
        tl = t[t.lang != l]
        r_ = smf.ols(f"{y} ~ log_fertility + latin + resource{fe}", tl).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(tl.lang)[0]})
        co.append((l, r_.params["log_fertility"], r_.pvalues["log_fertility"]))
    c = pd.DataFrame(co, columns=["left_out", "coef", "p"])
    rep.append(f"\n=== leave one language out, {y}: log_fertility coef {c.coef.min():.2f} to {c.coef.max():.2f}, "
               f"largest p {c.p.max():.3g} (when {c.loc[c.p.idxmax(), 'left_out']} is left out)")
print("\n== Fair price and GPU-time tax per correct answer (free reasoning; loops and truncation included)")
print(t.pivot(index="lang", columns="model", values="fair_discount").round(2).to_string())
print(t.pivot(index="lang", columns="model", values="gpu_ratio").round(2).to_string())
rep.append("\nNote: 15 languages x up to 4 models; read effects with the cluster-robust p-values. "
           "Resource classes must be checked against Joshi et al. (2020).")
txt = "\n".join(rep); print(txt)
(out / "T12_repr_fit.txt").write_text(txt, encoding="utf-8")
