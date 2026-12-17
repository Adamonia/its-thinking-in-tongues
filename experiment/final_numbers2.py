"""More numbers for the article: input premium, reasoning model T2, accuracy gaps, the tax under each condition,
CS vs CA, and data for Figures 7 and 8. Reads results only. Writes results/tables/F2_*.csv."""
import re
import numpy as np, pandas as pd
from common import ROOT, load_config

cfg = load_config(); T = ROOT / cfg["results_dir"] / "tables"
B = 2000; rng = np.random.default_rng(7)
MODELS = ["qwen4", "nemotron", "gptoss", "phi4r"]
d = pd.read_csv(ROOT / cfg["results_dir"] / "scored.csv", low_memory=False)
d = d[(d.rep == 0) & d.condition.isin(["free", "native", "en_prefix", "native_prefix"])].drop_duplicates("key", keep="last")
d["tok"] = d.total_tokens.astype(float); d["cor"] = d.correct.astype(float)
NON = sorted(l for l in d.lang_cond.unique() if l != "en")
pd.set_option("display.width", 250)
P = lambda s: print("\n======== " + s)
def pb(bs, null): return min(1.0, 2 * min((bs <= null).mean(), (bs >= null).mean()))

P("Input premium T1 (ratio vs English, all 400 items)")
t1 = pd.read_csv(T / "T1_input_premium.csv")
print(t1.groupby("model").ratio_vs_en_geomean.agg(["min", "max"]).round(2).to_string())
print(t1[t1.lang_cond.isin(["pl", "pl_pe", "zh", "te", "yo"])].pivot(index="lang_cond", columns="model", values="ratio_vs_en_geomean").round(2).to_string())
print("max p_holm:", t1.p_holm.max())

P("T2 reasoning tokens vs English after log(input) control: language terms per model")
t2 = pd.read_csv(T / "T2_reasoning_mixedlm.csv")
lang = t2[t2.term.str.match(r"^C\(lang_cond, Treatment\('en'\)\)\[T\.[a-z_]+\]$")].copy()
lang["lang"] = lang.term.str.extract(r"\[T\.([a-z_]+)\]")
s = lang.groupby("model").agg(min=("ratio", "min"), max=("ratio", "max"), n_sig=("p_holm", lambda p: int((p < .05).sum())), n=("ratio", "size"))
li = t2[t2.term == "log_input"].set_index("model")[["ratio", "ci_low", "ci_high", "p_holm"]]
s = s.join(li.rename(columns={"ratio": "log_input_ratio"})); print(s.round(3).to_string())
print(lang.pivot(index="lang", columns="model", values="ratio").round(2).to_string())
inter = t2[t2.term.str.contains(":C\\(cultural")]
print("language x CS interaction terms significant after Holm:", int((inter.p_holm < .05).sum()), "of", len(inter))
cs = t2[t2.term == "C(cultural_sensitivity_label, Treatment('CA'))[T.CS]"].set_index("model")[["ratio", "ci_low", "ci_high", "p", "p_holm"]]
print("CS main effect on reasoning (English):"); print(cs.round(3).to_string())

P("Tax (tokens per correct, non-English pooled vs English) and accuracy gap, per condition, cluster bootstrap over items")
rows = []
for m in MODELS:
    for c in ["free", "en_prefix"]:
        g = d[(d.model == m) & (d.condition == c)]
        items = np.array(sorted(g.item_id.unique()))
        x, e = g[g.lang_cond != "en"], g[g.lang_cond == "en"]
        tx = x.groupby("item_id").tok.sum().reindex(items).fillna(0).values; cx = x.groupby("item_id").cor.sum().reindex(items).fillna(0).values
        nx = x.groupby("item_id").cor.size().reindex(items).fillna(0).values
        te = e.groupby("item_id").tok.sum().reindex(items).fillna(0).values; ce = e.groupby("item_id").cor.sum().reindex(items).fillna(0).values
        ne = e.groupby("item_id").cor.size().reindex(items).fillna(0).values
        I = rng.integers(0, len(items), (B, len(items)))
        tax = (tx.sum() / cx.sum()) / (te.sum() / ce.sum()); bt = (tx[I].sum(1) / cx[I].sum(1)) / (te[I].sum(1) / ce[I].sum(1))
        acc_x, acc_e = cx.sum() / nx.sum(), ce.sum() / ne.sum(); ba = cx[I].sum(1) / nx[I].sum(1) - ce[I].sum(1) / ne[I].sum(1)
        rows.append(dict(model=m, cond=c, tax=tax, lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5), p=pb(bt, 1),
                         acc_x=acc_x, acc_en=acc_e, acc_diff=acc_x - acc_e, acc_lo=np.percentile(ba, 2.5), acc_hi=np.percentile(ba, 97.5), p_acc=pb(ba, 0)))
tx_ = pd.DataFrame(rows); tx_.round(4).to_csv(T / "F2_tax_by_condition.csv", index=False); print(tx_.round(3).to_string(index=False))

P("CS vs CA (from peek_cs files)")
rx = re.compile(r"^(English|non-English pooled)\s+acc CS ([\d.]+) CA ([\d.]+) d=([+-][\d.]+) p=([\d.e-]+) \| tok/correct CS/CA x([\d.]+) \[([\d.]+),([\d.]+)\] p=([\d.e-]+)(?: \| vs English x([\d.]+) \[([\d.]+),([\d.]+)\] p=([\d.e-]+))?")
rows = []
for m in MODELS:
    cond = None
    for line in open(T / f"peek_cs_{m}.txt", encoding="utf-8"):
        if line.startswith("-- condition"): cond = line.split()[-1]
        if line.startswith("-- per language"): break
        k = rx.match(line.strip())
        if k and cond in ("free",):
            g = k.groups()
            rows.append(dict(model=m, cond=cond, group=g[0], acc_cs=float(g[1]), acc_ca=float(g[2]), acc_d=float(g[3]), p_acc=float(g[4]),
                             ratio=float(g[5]), lo=float(g[6]), hi=float(g[7]), p=float(g[8]),
                             inter=float(g[9]) if g[9] else None, inter_lo=float(g[10]) if g[10] else None, inter_hi=float(g[11]) if g[11] else None, p_inter=float(g[12]) if g[12] else None))
cs = pd.DataFrame(rows)
for col, out in (("p", "p_holm"), ("p_acc", "p_acc_holm")):
    cs[out] = cs.groupby("group")[col].transform(lambda p: pd.Series(np.minimum(1, np.maximum.accumulate(np.sort(p.values) * (len(p) - np.arange(len(p))))), index=p.sort_values().index).reindex(p.index))
inter_p = cs.dropna(subset=["p_inter"]).p_inter
cs.loc[inter_p.index, "p_inter_holm"] = pd.Series(np.minimum(1, np.maximum.accumulate(np.sort(inter_p.values) * (len(inter_p) - np.arange(len(inter_p))))), index=inter_p.sort_values().index).reindex(inter_p.index)
cs.round(4).to_csv(T / "F2_cs.csv", index=False); print(cs.round(3).to_string(index=False))

P("T5 noise"); print(pd.read_csv(T / "T5_repeat_variance.csv").round(3).to_string(index=False))
P("T8 Polish MT vs PE, all items, free"); t8 = pd.read_csv(T / "T8_polish_mt_vs_pe.csv"); print(t8[t8.condition.isin(["free", "native", "en_prefix", "native_prefix"])].round(3).to_string(index=False))

P("Figure data")
tax = pd.read_csv(T / "F_tax_free.csv")[["model", "lang", "ratio", "lo", "hi", "p_holm", "acc_a", "acc_b"]]
fert = pd.read_csv(T / "T12_repr_lang.csv")[["model", "lang", "fertility"]]
f = tax.merge(fert, on=["model", "lang"]); f.round(4).to_csv(T / "F2_fig_fertility.csv", index=False)
print(f.round(3).head().to_string(index=False)); print(len(f))
