"""Sample 100 English-reasoning traces for a manual check of the translation measure (T13).
70 with a non-English question, 30 with an English question; 25 per model; conditions free and forced English.
Writes annotation/sample.jsonl with the text window that the keyword rule reads (the opening quarter, at least 400 characters)."""
import json, random, re
import pandas as pd
from common import ROOT, read_jsonl, PREFIX

random.seed(7)
d = pd.read_csv(ROOT / "results/scored.csv", low_memory=False, usecols=["key", "model", "lang_cond", "condition", "rep", "trace_lang", "stop_reason"])
d = d[(d.rep == 0) & d.condition.isin(["free", "en_prefix"]) & (d.trace_lang == "English") & ~d.stop_reason.isin(["loop", "length"])]
keys = []
for m in ["qwen4", "nemotron", "gptoss", "phi4r"]:
    g = d[d.model == m]
    keys += random.sample(list(g[g.lang_cond != "en"].key), 18 if m != "phi4r" else 16)
    keys += random.sample(list(g[g.lang_cond == "en"].key), 7 if m != "phi4r" else 9)
keys = set(keys)
TRANS = re.compile(r"translat|in english|which means|the question (?:asks|is asking|says|is)\b|the (?:text|prompt|statement) (?:says|means)", re.I)
out = []
for m in ["qwen4", "nemotron", "gptoss", "phi4r"]:
    for r in read_jsonl(ROOT / f"results/{m}.jsonl"):
        if r["key"] in keys:
            tr = r.get("trace_text") or r.get("answer_text") or ""
            for p in PREFIX.values():
                tr = tr.replace(p, "")
            w = tr[: max(len(tr) // 4, 400)]
            out.append(dict(key=r["key"], model=m, lang=r["lang_cond"], condition=r["condition"], window=w[:1500],
                            window_chars=len(w), keyword_flag=int(bool(TRANS.search(w)))))
            keys.discard(r["key"])
random.shuffle(out)
for i, o in enumerate(out):
    o["id"] = i + 1
with open("annotation/sample.jsonl", "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(len(out), "traces;", sum(o["lang"] != "en" for o in out), "non-English; windows over 1500 chars:", sum(o["window_chars"] > 1500 for o in out))
