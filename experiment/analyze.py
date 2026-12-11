"""Step 4. Statistics. Reads results/scored.csv, writes tables to results/tables/.

T1  Input-token premium vs English (H1). Paired Wilcoxon on log ratio per item.
T2  Mixed model for reasoning tokens (H2, H4). Random intercept for item.
T3  Logistic GEE for accuracy, clustered by item (H3, H4).
T4  Tokens (main), GPU seconds and USD (if prices set) per correct answer vs English,
    paired bootstrap over items (H3).
T5  Run-to-run variance from repeated items.
T7  Output-cap sensitivity: share of truncated calls; tokens per correct answer with truncated calls removed.
T8  Polish MT vs post-edited Polish, directly: paired accuracy (McNemar) and tokens per correct answer (bootstrap).
T9  Encoding-adjusted reasoning: reasoning tokens divided by the language's encoding factor when the trace is in
    the input language. Separates "more tokens per thought" from "more thinking".
T10 Reasoning-trace language: share of English traces and instruction compliance.
T6  Inference time per model and language: median and IQR of wall-clock latency, Ollama total,
    eval and prompt-eval seconds, generation speed; time per correct answer vs English (bootstrap, as T4).
All p-values within a table get Holm correction (column p_holm).
Main analysis uses rep 0 only.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from common import ROOT, load_config

warnings.filterwarnings("ignore")
B = 2000  # Bootstrap samples.


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def t1_input_premium(df):
    base = df[(df["condition"] == "free")]
    rows = []
    for model, g in base.groupby("model"):
        en = g[g["lang_cond"] == "en"].set_index("item_id")["input_tokens"]
        for lang, gl in g.groupby("lang_cond"):
            if lang == "en":
                continue
            x = gl.set_index("item_id")["input_tokens"]
            common = x.index.intersection(en.index)
            lr = np.log(x[common] / en[common])
            p = wilcoxon(lr).pvalue if len(lr) > 10 and lr.abs().sum() > 0 else np.nan
            rows.append({"model": model, "lang_cond": lang, "n_items": len(common),
                         "ratio_vs_en_geomean": float(np.exp(lr.mean())), "p": p})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t["p"])
    return t


def t2_reasoning_mixed(df):
    rows = []
    for model, g in df.groupby("model"):
        g = g.dropna(subset=["reasoning_tokens", "input_tokens"]).copy()
        g["log_reason"] = np.log1p(g["reasoning_tokens"])
        g["log_input"] = np.log(g["input_tokens"])
        f = ("log_reason ~ C(lang_cond, Treatment('en')) * C(cultural_sensitivity_label, Treatment('CA'))"
             " + C(condition, Treatment('free')) + log_input")
        res = None
        for method in ["bfgs", "powell", "nm"]:  # Try the next optimizer if one fails.
            try:
                res = smf.mixedlm(f, g, groups=g["item_id"]).fit(method=method)
                break
            except np.linalg.LinAlgError:
                continue
        if res is None:
            print(f"{model}: mixed model did not fit.")
            continue
        print(f"{model}: mixed model fit with {method}, converged={res.converged}")
        for name in res.params.index:
            if name in ("Intercept", "Group Var"):
                continue
            ci = res.conf_int().loc[name]
            rows.append({"model": model, "term": name, "coef": res.params[name],
                         "ratio": np.exp(res.params[name]),
                         "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]), "p": res.pvalues[name]})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t["p"])
    return t


def t3_accuracy_gee(df):
    rows = []
    for model, g in df.groupby("model"):
        f = ("correct ~ C(lang_cond, Treatment('en')) * C(cultural_sensitivity_label, Treatment('CA'))"
             " + C(condition, Treatment('free'))")
        res = smf.gee(f, "item_id", g, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = res.conf_int()
        for name in res.params.index:
            if name == "Intercept":
                continue
            rows.append({"model": model, "term": name, "odds_ratio": np.exp(res.params[name]),
                         "ci_low": np.exp(ci.loc[name, 0]), "ci_high": np.exp(ci.loc[name, 1]),
                         "p": res.pvalues[name]})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t["p"])
    return t


def cost_per_correct(cost, corr):
    return cost.sum(axis=-1) / np.maximum(corr.sum(axis=-1), 1)


def t4_cost_per_correct(df, seed, metric="total_tokens"):
    """metric: total_tokens (main), gpu_s, or cost_usd. Value per correct answer vs English."""
    df = df.dropna(subset=[metric])
    rng = np.random.default_rng(seed)
    rows = []
    for (model, cond), g in df.groupby(["model", "condition"]):
        en = g[g["lang_cond"] == "en"].set_index("item_id")
        if en.empty:  # Native conditions have no English rows: compare with the English condition.
            base = {"native": "en", "native_prefix": "en_prefix"}.get(cond, "en")
            en = df[(df["model"] == model) & (df["condition"] == base) & (df["lang_cond"] == "en")].set_index("item_id")
        for lang, gl in g.groupby("lang_cond"):
            if lang == "en" and cond not in ("native", "native_prefix"):
                continue
            x = gl.set_index("item_id")
            ids = x.index.intersection(en.index)
            cx, kx = x.loc[ids, metric].to_numpy(), x.loc[ids, "correct"].to_numpy()
            ce, ke = en.loc[ids, metric].to_numpy(), en.loc[ids, "correct"].to_numpy()
            idx = rng.integers(0, len(ids), size=(B, len(ids)))
            ratio = cost_per_correct(cx[idx], kx[idx]) / cost_per_correct(ce[idx], ke[idx])
            point = cost_per_correct(cx, kx) / cost_per_correct(ce, ke)
            p = min(1.0, 2 * min((ratio <= 1).mean(), (ratio >= 1).mean()))
            if len(ids) == 0:
                continue
            rows.append({"model": model, "condition": cond, "lang_cond": lang, "n_items": len(ids),
                         "metric": metric,
                         "per_correct": cost_per_correct(cx, kx), "per_correct_en": cost_per_correct(ce, ke),
                         "ratio_vs_en": point, "ci_low": np.percentile(ratio, 2.5),
                         "ci_high": np.percentile(ratio, 97.5), "p": p,
                         "acc": kx.mean(), "acc_en": ke.mean(),
                         "share_reasoning_tokens": x.loc[ids, "reasoning_tokens"].sum()
                                                   / max(x.loc[ids, "total_tokens"].sum(), 1)})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_holm"] = holm(t["p"])
    return t


def t5_repeat_variance(all_df):
    rep = all_df[all_df.groupby("key_base")["rep"].transform("nunique") > 1]
    g = rep.groupby(["model", "key_base"])["reasoning_tokens"]
    cv = (g.std() / g.mean()).groupby("model").median().rename("median_cv_reasoning_tokens")
    agree = rep.groupby(["model", "key_base"])["correct"].agg(lambda s: s.nunique() == 1)
    return pd.concat([cv, agree.groupby("model").mean().rename("answer_agreement")], axis=1).reset_index()


def t6_inference_time(df):
    cols = [c for c in ["latency_s", "total_s", "load_s", "prompt_eval_s", "eval_s", "gen_tok_per_s"] if c in df]
    g = df.groupby(["model", "lang_cond"])[cols]
    med = g.median().add_suffix("_median")
    q1, q3 = g.quantile(0.25).add_suffix("_q1"), g.quantile(0.75).add_suffix("_q3")
    out = pd.concat([med, q1, q3], axis=1)
    out["n_calls"] = g.size()
    return out.reset_index()

def t7_cap_sensitivity(df, seed):
    trunc = df.groupby(["model", "lang_cond"])["truncated"].mean().rename("share_truncated").reset_index()
    kept = t4_cost_per_correct(df[~df["truncated"].astype(bool)], seed, "total_tokens")
    kept = kept[["model", "condition", "lang_cond", "ratio_vs_en", "ci_low", "ci_high", "p", "p_holm"]]
    kept.columns = ["model", "condition", "lang_cond"] + [c + "_no_trunc" for c in kept.columns[3:]]
    return kept.merge(trunc, on=["model", "lang_cond"], how="left")


def t8_polish_mt_vs_pe(df, seed):
    from statsmodels.stats.contingency_tables import mcnemar
    rng = np.random.default_rng(seed)
    rows = []
    for (model, cond), g in df.groupby(["model", "condition"]):
        mt = g[g["lang_cond"] == "pl"].set_index("item_id")
        pe = g[g["lang_cond"] == "pl_pe"].set_index("item_id")
        ids = mt.index.intersection(pe.index)
        if len(ids) < 5:
            continue
        a, b = mt.loc[ids, "correct"].to_numpy(), pe.loc[ids, "correct"].to_numpy()
        table = [[((a == 1) & (b == 1)).sum(), ((a == 1) & (b == 0)).sum()],
                 [((a == 0) & (b == 1)).sum(), ((a == 0) & (b == 0)).sum()]]
        p_acc = mcnemar(table, exact=True).pvalue
        cm, cp = mt.loc[ids, "total_tokens"].to_numpy(), pe.loc[ids, "total_tokens"].to_numpy()
        idx = rng.integers(0, len(ids), size=(B, len(ids)))
        ratio = cost_per_correct(cp[idx], b[idx]) / cost_per_correct(cm[idx], a[idx])
        rows.append({"model": model, "condition": cond, "n_items": len(ids),
                     "acc_mt": a.mean(), "acc_pe": b.mean(), "p_acc_mcnemar": p_acc,
                     "tpc_ratio_pe_vs_mt": cost_per_correct(cp, b) / cost_per_correct(cm, a),
                     "ci_low": np.percentile(ratio, 2.5), "ci_high": np.percentile(ratio, 97.5),
                     "p_tpc": min(1.0, 2 * min((ratio <= 1).mean(), (ratio >= 1).mean()))})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_acc_holm"] = holm(t["p_acc_mcnemar"])
        t["p_tpc_holm"] = holm(t["p_tpc"])
    return t


def t9_encoding_adjusted(df, cfg):
    name2code = {v["name"]: k for k, v in cfg["languages"].items() if k != "pl_pe"}
    rows = []
    for model, g in df.groupby("model"):
        free = g[g["condition"] == "free"]
        en_in = free[free["lang_cond"] == "en"].set_index("item_id")["input_tokens"]
        enc = {}
        for lang, gl in free.groupby("lang_cond"):
            x = gl.set_index("item_id")["input_tokens"]
            ids = x.index.intersection(en_in.index)
            enc[lang] = float(np.median(x[ids] / en_in[ids])) if len(ids) else np.nan
        g = g.copy()
        def factor(row):
            tl = row["trace_lang"]
            if tl == "English":
                return 1.0
            code = name2code.get(tl)
            if code is None:
                return np.nan
            return enc.get("pl" if row["lang_cond"] == "pl_pe" and code == "pl" else code, np.nan)
        g["enc"] = g.apply(factor, axis=1)
        g["adj_reasoning"] = g["reasoning_tokens"] / g["enc"]
        for (cond, lang), gl in g.groupby(["condition", "lang_cond"]):
            if lang == "en":
                continue
            en = g[(g["condition"] == {"native": "en", "native_prefix": "en_prefix"}.get(cond, cond)) & (g["lang_cond"] == "en")].set_index("item_id")
            x = gl.set_index("item_id")
            ids = x.index.intersection(en.index)
            raw = np.log1p(x.loc[ids, "reasoning_tokens"]) - np.log1p(en.loc[ids, "reasoning_tokens"])
            adj = (np.log1p(x.loc[ids, "adj_reasoning"]) - np.log1p(en.loc[ids, "adj_reasoning"])).dropna()
            rows.append({"model": model, "condition": cond, "lang_cond": lang, "encoding_factor": enc.get(lang),
                         "share_trace_native": float((x["enc"] != 1.0).mean()),
                         "raw_ratio": float(np.exp(raw.mean())),
                         "p_raw": wilcoxon(raw).pvalue if len(raw) > 10 and raw.abs().sum() > 0 else np.nan,
                         "adjusted_ratio": float(np.exp(adj.mean())) if len(adj) else np.nan,
                         "p_adj": wilcoxon(adj).pvalue if len(adj) > 10 and adj.abs().sum() > 0 else np.nan})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_raw_holm"] = holm(t["p_raw"])
        t["p_adj_holm"] = holm(t["p_adj"])
    return t


def t10_trace_language(df):
    d = df[df["lang_cond"] != "en"].copy()
    d["trace_en"] = (d["trace_lang"] == "English").astype(float)
    d.loc[d["trace_lang"].isna(), "trace_en"] = np.nan
    out = d.groupby(["model", "condition", "lang_cond"]).agg(
        share_trace_english=("trace_en", "mean"), instruction_followed=("trace_follows", "mean"),
        n=("trace_en", "size")).reset_index()
    return out


def main():
    cfg = load_config()
    rdir = ROOT / cfg["results_dir"]
    tdir = rdir / "tables"
    tdir.mkdir(exist_ok=True)
    all_df = pd.read_csv(rdir / "scored.csv")
    all_df["key_base"] = all_df["key"].str.rsplit("|", n=1).str[0]
    df = all_df[all_df["rep"] == 0]

    jobs = {"T1_input_premium": lambda: t1_input_premium(df),
            "T2_reasoning_mixedlm": lambda: t2_reasoning_mixed(df),
            "T3_accuracy_gee": lambda: t3_accuracy_gee(df),
            "T4_tokens_per_correct": lambda: t4_cost_per_correct(df, cfg["seed"], "total_tokens"),
            "T4b_gpu_s_per_correct": lambda: t4_cost_per_correct(df, cfg["seed"], "gpu_s"),
            "T4c_usd_per_correct": lambda: t4_cost_per_correct(df, cfg["seed"], "cost_usd"),
            "T5_repeat_variance": lambda: t5_repeat_variance(all_df),
            "T6_inference_time": lambda: t6_inference_time(df),
            "T7_cap_sensitivity": lambda: t7_cap_sensitivity(df, cfg["seed"]),
            "T8_polish_mt_vs_pe": lambda: t8_polish_mt_vs_pe(df, cfg["seed"]),
            "T9_encoding_adjusted": lambda: t9_encoding_adjusted(df, cfg),
            "T10_trace_language": lambda: t10_trace_language(df),
            "T6b_latency_per_correct": lambda: t4_cost_per_correct(df, cfg["seed"], "latency_s")}
    tables = {}
    for name, fn in jobs.items():  # One failed table (e.g. too few items to fit) does not stop the others.
        try:
            tables[name] = fn()
        except Exception as e:
            print(f"{name}: failed ({e!r}), skipped.")
            tables[name] = pd.DataFrame()
    for name, t in tables.items():
        if t.empty:
            print(f"{name}: no data yet (e.g. too few items, or no prices set), skipped.")
            continue
        t.to_csv(tdir / f"{name}.csv", index=False)
        print(f"{name}: {len(t)} rows")
    print(f"Tables in {tdir}")


if __name__ == "__main__":
    main()
