"""Share of output tokens in the visible answer vs the reasoning trace (character share), per call.
Usage: python split_answer.py model ...  Writes results/tables/F_answer_share_<model>.csv"""
import sys
import pandas as pd
from common import ROOT, read_jsonl
for m in sys.argv[1:]:
    rows = []
    for r in read_jsonl(ROOT / f"results/{m}.jsonl"):
        if r.get("rep", 0) != 0 or r["condition"] not in ("free", "native", "en_prefix", "native_prefix"):
            continue
        tr, an = r.get("trace_text") or "", r.get("answer_text") or ""
        if not tr and "</think>" in an:  # reasoning returned inside the answer (Phi-4-reasoning, chat API): split at the tag
            tr, an = an.split("</think>", 1)
        t, a = len(tr), len(an)
        rows.append(dict(key=r["key"], answer_share=a / max(t + a, 1), trace_chars=t, answer_chars=a))
    pd.DataFrame(rows).drop_duplicates("key", keep="last").to_csv(ROOT / f"results/tables/F_answer_share_{m}.csv", index=False)
    print(m, len(rows), flush=True)
