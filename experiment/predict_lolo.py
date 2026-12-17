"""Leave-one-language-out test of the fertility cost predictor (Table 7).

The predictor is: log tax = model offset + b * log relative fertility.
It is fitted without one language and predicts the tax of that language in all models.
Both Polish versions (pl, pl_pe) leave together. Baselines: the mean log tax of the model,
and the input ratio alone (tax = relative fertility).
Reads results/tables/F2_fig_fertility.csv. Writes results/tables/F3_lolo.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

T = Path(__file__).parent / "results" / "tables"
d = pd.read_csv(T / "F2_fig_fertility.csv")
d["group"] = d.lang.replace({"pl_pe": "pl"})
d["lf"], d["ltax"] = np.log(d.fertility), np.log(d.ratio)


def fit(tr):
    dummies = pd.get_dummies(tr.model).astype(float)
    x = np.column_stack([dummies.values, tr.lf.values])
    b = np.linalg.lstsq(x, tr.ltax.values, rcond=None)[0]
    return dict(zip(dummies.columns, b[:-1])), b[-1]


def run(data, label, seed=42, n_boot=2000):
    rows = []
    for g in data.group.unique():
        tr, te = data[data.group != g], data[data.group == g]
        offset, slope = fit(tr)
        for _, r in te.iterrows():
            pred = offset[r.model] + slope * r.lf
            mean = tr[tr.model == r.model].ltax.mean()
            rows.append(dict(set=label, model=r.model, lang=r.lang, group=g, tax=r.ratio, pred=np.exp(pred),
                             e_pred=abs(np.exp(pred - r.ltax) - 1), e_mean=abs(np.exp(mean - r.ltax) - 1),
                             e_input=abs(np.exp(r.lf - r.ltax) - 1)))
    o = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    groups = o.group.unique()
    diffs = []
    for _ in range(n_boot):  # bootstrap over languages
        s = pd.concat([o[o.group == g] for g in rng.choice(groups, len(groups))])
        diffs.append(np.median(s.e_pred) - np.median(s.e_mean))
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()))
    print(f"{label}: groups {len(groups)}, points {len(o)} | median error predictor {np.median(o.e_pred):.1%}, "
          f"model mean {np.median(o.e_mean):.1%}, input ratio {np.median(o.e_input):.1%} | within 25%: "
          f"{(o.e_pred <= .25).mean():.0%} / {(o.e_mean <= .25).mean():.0%} | diff "
          f"{np.median(o.e_pred) - np.median(o.e_mean):+.3f} [{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}] p={p:.3f}")
    return o


out = pd.concat([run(d, "all"), run(d[d.group != "yo"], "without Yoruba")])
print(out[out.set == "without Yoruba"].groupby("model")[["e_pred", "e_mean"]].median().round(3))
out.round(4).to_csv(T / "F3_lolo.csv", index=False)
