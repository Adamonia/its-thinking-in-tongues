"""Numbers for Sections 4.8 and 4.9 that the earlier scripts do not give.

1. Polish MT vs post-edited Polish (T8): Holm correction over the 16 cells that the
   article shows (4 models x 4 conditions). analyze.py corrects over 20 cells, because
   it also has the instruction-only condition of the 50-question stage.
2. Region of the culturally sensitive (CS) questions of the 200-question stage.

Output: results/tables/F3_polish.csv, results/tables/F3_cs_regions.txt
"""
import ast
import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).parent
T = HERE / "results" / "tables"
CONDS = ["free", "native", "en_prefix", "native_prefix"]

# 1. Polish MT vs PE.
t8 = pd.read_csv(T / "T8_polish_mt_vs_pe.csv")
t8 = t8[t8.condition.isin(CONDS)].copy()
t8["p_tpc_holm16"] = multipletests(t8.p_tpc, method="holm")[1]
t8["p_acc_holm16"] = multipletests(t8.p_acc_mcnemar, method="holm")[1]
ch = pd.read_csv(T / "F_polish_changed.csv").rename(columns={
    "cond": "condition", "n": "n_changed", "acc_mt": "acc_mt_changed", "acc_pe": "acc_pe_changed",
    "p_acc": "p_acc_changed", "ratio_pe_mt": "ratio_changed", "lo": "lo_changed", "hi": "hi_changed",
    "p": "p_changed", "p_holm": "p_holm_changed", "p_acc_holm": "p_acc_holm_changed"})
out = t8.merge(ch, on=["model", "condition"])
out.round(4).to_csv(T / "F3_polish.csv", index=False)
print(out[["model", "condition", "tpc_ratio_pe_vs_mt", "ci_low", "ci_high", "p_tpc", "p_tpc_holm16",
           "acc_mt", "acc_pe", "p_acc_holm16", "ratio_changed", "p_holm_changed"]].round(3).to_string(index=False))

# 2. Regions of the CS questions in the 200-question stage.
items = [json.loads(l) for l in open(HERE / "data" / "items.jsonl", encoding="utf-8")]
en = {it["item_id"]: it for it in items if it["lang_cond"] == "en"}
ids = set()
with open(HERE / "results" / "scored.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["model"] == "qwen4" and r["lang_cond"] == "en" and r["condition"] == "free" and r["rep"] == "0":
            ids.add(r["item_id"])
cs = [i for i in ids if en[i]["cultural_sensitivity_label"] == "CS"]
# Countries where a tested non-English language is spoken (Arabic, Spanish, Hindi/Telugu, Indonesian,
# Japanese, Korean, Polish, Russian, Swahili, Turkish, Vietnamese, Yoruba, Chinese).
MATCH = {"India", "Viet Nam", "Egypt", "Spain", "Russian Federation", "Chile", "China", "Iraq", "Poland",
         "Algeria", "Mexico", "Indonesia", "Japan", "Korea (Republic of)", "Kenya", "Tanzania", "Turkey",
         "Nigeria", "Saudi Arabia", "Argentina", "Colombia", "Taiwan"}
def lst(s):
    return set(ast.literal_eval(s)) if s else set()
usa = sum("United States of America (USA)" in lst(en[i]["country"]) for i in cs)
NA_EU = {"United States of America (USA)", "Canada", "Mexico", "United Kingdom (UK)", "Ireland", "France",
         "Germany", "Italy", "Spain", "Portugal", "Netherlands", "Belgium", "Switzerland", "Austria", "Sweden",
         "Norway", "Denmark", "Finland", "Greece", "Poland"}
west = sum(bool(lst(en[i]["region"]) & {"North America", "Europe"}) or bool(lst(en[i]["country"]) & NA_EU)
           for i in cs)
match = sum(bool(lst(en[i]["country"]) & MATCH) for i in cs)
countries = Counter(c for i in cs for c in lst(en[i]["country"]))
lines = [f"CS questions in the 200-question stage: {len(cs)}",
         f"refer to the USA: {usa}", f"refer to North America or Europe (region or country): {west}",
         f"refer to a country of a tested non-English language: {match}",
         "countries: " + ", ".join(f"{k} {v}" for k, v in countries.most_common())]
(T / "F3_cs_regions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
