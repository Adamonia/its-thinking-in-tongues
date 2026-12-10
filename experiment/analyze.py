"""Step 4. Statistics. Reads results/scored.csv, writes tables to results/tables/.

T1  Input-token premium vs English (H1). Paired Wilcoxon on log ratio per item.
T2  Mixed model for reasoning tokens (H2, H4). Random intercept for item.
T3  Logistic GEE for accuracy, clustered by item (H3, H4).
T4  Tokens (main), GPU seconds and USD (if prices set) per correct answer vs English,
    paired bootstrap over items (H3).
T5  Run-to-run variance from repeated items.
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
        if en.empty:  # "native" has no English rows: compare with English under "en".
            en = df[(df["model"] == model) & (df["condition"] == "en") & (df["lang_cond"] == "en")].set_index("item_id")
        for lang, gl in g.groupby("lang_cond"):
            if lang == "en" and cond != "native":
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
