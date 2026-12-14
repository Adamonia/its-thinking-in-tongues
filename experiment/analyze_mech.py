"""Mechanism of the language tax, plus fair price and latency tax. Reads results only.
Usage: python analyze_mech.py [model ...]   Writes results/tables/T13_mech_*.csv
Per trace: words, doubt markers ("wait", "let me re-read", ...), translation mentions in the opening quarter,
and the share of trace words copied from the non-English question. Non-English vs English on the same item."""
import re, sys
import numpy as np, pandas as pd
from lingua import Language, LanguageDetectorBuilder
from common import ROOT, load_config, read_jsonl, PREFIX

cfg = load_config()
MODELS = sys.argv[1:] or list(cfg["models"])
CONDS = ["free", "en_prefix"]
LG = {"en": "ENGLISH", "pl": "POLISH", "pl_pe": "POLISH", "ru": "RUSSIAN", "es": "SPANISH", "hi": "HINDI",
      "zh": "CHINESE", "ar": "ARABIC", "sw": "SWAHILI", "yo": "YORUBA", "id": "INDONESIAN", "te": "TELUGU",
      "tr": "TURKISH", "ja": "JAPANESE", "ko": "KOREAN", "vi": "VIETNAMESE"}
det = LanguageDetectorBuilder.from_languages(*{getattr(Language, v) for v in LG.values()}).build()
DOUBT = re.compile(r"\b(wait|hmm+|actually|hold on|on second thought|re-?read|re-?check|double[- ]check|"
                   r"let me (?:check|verify|reconsider|think again|look again)|i misread|not sure)\b", re.I)
TRANS = re.compile(r"translat|in english|which means|the question (?:asks|is asking|says|is)\b|"
                   r"the (?:text|prompt|statement) (?:says|means)", re.I)
W = re.compile(r"\w{4,}", re.U)
LETTER = re.compile(r"\b([ABCD])\b")

items = {(i["item_id"], i["lang_cond"]): i for i in read_jsonl(ROOT / cfg["items_file"])}
def qwords(it):
    t = " ".join(str(it[k]) for k in ("question", "option_a", "option_b", "option_c", "option_d"))
    return {w.lower() for w in W.findall(t)}

rows = []
for M in MODELS:
    for r in read_jsonl(ROOT / cfg["results_dir"] / f"{M}.jsonl"):
        if r.get("rep", 0) != 0 or r["condition"] not in CONDS or r.get("stop_reason") in ("loop", "length"):
            continue
        tr = r.get("trace_text") or ""
        for p in PREFIX.values():  # the prefill itself says "in English": remove it before matching
            tr = tr.replace(p, "")
        if len(tr) < 50:
            continue
        l, iid = r["lang_cond"], r["item_id"]
        it, en = items.get((iid, l)), items.get((iid, "en"))
        if not it or not en:
            continue
        ws = [w.lower() for w in W.findall(tr)]; n = max(len(tr.split()), 1)
        own = qwords(it) - qwords(en) if l != "en" else set()
        mid = tr[len(tr) // 2 - 750: len(tr) // 2 + 750] if len(tr) > 1500 else tr
        dl = det.detect_language_of(mid)
        a = r.get("answer_text") or ""; x = LETTER.findall(a[-300:])
        rows.append(dict(model=M, cond=r["condition"], lang=l, item=iid, words=n, out=r.get("output_tokens") or 0,
            doubt=len(DOUBT.findall(tr)), trans=int(bool(TRANS.search(tr[: max(len(tr) // 4, 400)]))),
            frag=(sum(w in own for w in ws) / max(len(ws), 1)) if own else 0.0,
            eng=int(dl is not None and dl.name == "ENGLISH"), gpu=r.get("gpu_s") or 0.0,
            correct=int(bool(x) and x[-1] == it["answer"])))
    print(M, "traces", sum(1 for q in rows if q["model"] == M), flush=True)
d = pd.DataFrame(rows).drop_duplicates(["model", "cond", "lang", "item"], keep="last")
out = ROOT / cfg["results_dir"] / "tables"; out.mkdir(exist_ok=True)
d.to_csv(out / "T13_mech_traces.csv", index=False)
rng = np.random.default_rng(42)

def paired(a, b, col, mode="ratio"):
    """a, b: aligned frames (non-English, English) on the same items. Ratio of sums or difference of means; item bootstrap."""
    x, y = a[col].values.astype(float), b[col].values.astype(float); n = len(x)
    f = (lambda i: x[i].sum() / max(y[i].sum(), 1e-9)) if mode == "ratio" else (lambda i: x[i].mean() - y[i].mean())
    est = f(np.arange(n)); bs = np.array([f(rng.integers(0, n, n)) for _ in range(2000)])
    null = 1 if mode == "ratio" else 0
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), min(1, 2 * min((bs <= null).mean(), (bs >= null).mean()))

res = []
for (M, c), g in d.groupby(["model", "cond"]):
    en = g[g.lang == "en"].set_index("item")
    for l in ["ALL"] + sorted(x for x in g.lang.unique() if x != "en"):
        x = g[g.lang != "en"] if l == "ALL" else g[g.lang == l]
        x = x[x.eng == 1]  # English-reasoning traces only: the comparison is about what the model does, not the language it writes
        x = x[x["item"].isin(en.index[en.eng == 1])]
        if len(x) < 30:
            continue
        b = en.loc[x["item"]]
        row = dict(model=M, cond=c, lang=l, n=len(x), eng_share=g[g.lang != "en"].eng.mean() if l == "ALL" else g[g.lang == l].eng.mean())
        for col, mode in (("words", "ratio"), ("doubt", "ratio"), ("trans", "diff"), ("frag", "diff")):
            e, lo, hi, p = paired(x, b, col, mode); row.update({col: e, col + "_lo": lo, col + "_hi": hi, col + "_p": p})
        # doubt markers per 1000 words: does the trace re-check more, or just get longer?
        xr = x.doubt.sum() / x.words.sum() * 1000; br = b.doubt.sum() / b.words.sum() * 1000
        row.update(doubt_rate_x=xr, doubt_rate_en=br)
        res.append(row)
t = pd.DataFrame(res); t.round(4).to_csv(out / "T13_mech_paired.csv", index=False)
pd.set_option("display.width", 250)
cols = ["model", "cond", "lang", "n", "eng_share", "words", "words_p", "doubt", "doubt_p", "doubt_rate_x", "doubt_rate_en", "trans", "trans_p", "frag", "frag_p"]
print("\n== Mechanism: non-English input vs English input, same item, English-reasoning traces only")
print("words/doubt = ratio of sums (x vs en); trans = difference in share of traces that mention translation in the opening quarter; frag = difference in share of trace words copied from the non-English question")
print(t[t.lang == "ALL"][cols].round(3).to_string(index=False))
print("\n-- per language, en_prefix")
print(t[(t.lang != "ALL") & (t.cond == "en_prefix")][cols].round(3).to_string(index=False))


# Fair price and latency tax (free reasoning).
f = d[d.cond == "free"]; fr = []
for M, g in f.groupby("model"):
    e = g[g.lang == "en"]; tpc_e = e.out.sum() / max(e.correct.sum(), 1); gpc_e = e.gpu.sum() / max(e.correct.sum(), 1)
    for l, x in g[g.lang != "en"].groupby("lang"):
        x = x[x["item"].isin(e["item"])]
        tr = (x.out.sum() / max(x.correct.sum(), 1)) / tpc_e
        fr.append(dict(model=M, lang=l, out_tokens_per_correct_ratio=tr, fair_discount=1 - 1 / tr,
                       gpu_s_per_correct_ratio=(x.gpu.sum() / max(x.correct.sum(), 1)) / gpc_e))
fp = pd.DataFrame(fr); fp.round(3).to_csv(out / "T13_fair_price_latency.csv", index=False)
print("\n== Fair price (discount per output token that equalizes cost per correct answer) and GPU-time tax, free reasoning")
print("(output tokens only; traces stopped by loop or length excluded, so the values are lower bounds)")
print(fp.pivot(index="lang", columns="model", values="fair_discount").round(2).to_string())
print(fp.pivot(index="lang", columns="model", values="gpu_s_per_correct_ratio").round(2).to_string())
