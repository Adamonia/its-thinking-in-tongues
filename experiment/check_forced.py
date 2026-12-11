"""Check of the forced conditions (prefix + instruction) during the 200-item stage.

Prints the progress of the whole plan and, per model and forced condition: calls, share of traces in the
target language, share with an answer letter, share truncated. Flags values below the method-experiment level.
  python check_forced.py
"""
import json
import re
from collections import defaultdict

from common import ROOT, load_config, prompt_hash, read_jsonl
from run import make_jobs, job_key

LETTER = re.compile(r"\b([ABCD])\b")


def main():
    cfg = load_config()
    items = read_jsonl(ROOT / cfg["items_file"])
    names = [m["name"] for m in cfg["models"] if m.get("enabled")]
    rdir = ROOT / cfg["results_dir"]
    res = {n: read_jsonl(rdir / f"{n}.jsonl") for n in names}
    done = {(r["key"], r.get("prompt_hash")) for n in names for r in res[n]}
    jobs = make_jobs(cfg, items, names, 200)
    n_done = sum((job_key(*j), prompt_hash(cfg, j[1], j[2])) in done for j in jobs)
    print(f"PROGRESS {n_done}/{len(jobs)} = {100 * n_done / len(jobs):.1f}% of the 200-item plan")
    for n in names:
        mj = [j for j in jobs if j[0]["name"] == n]
        print(f"  {n}: {sum((job_key(*j), prompt_hash(cfg, j[1], j[2])) in done for j in mj)}/{len(mj)}")

    from lingua import Language, LanguageDetectorBuilder
    lnames = sorted({v["name"] for v in cfg["languages"].values()})
    det = LanguageDetectorBuilder.from_languages(
        *[getattr(Language, x.upper()) for x in lnames if hasattr(Language, x.upper())]).build()
    lang_name = {k: v["name"] for k, v in cfg["languages"].items()}
    flags = []
    print("\nmodel     condition      calls  target_lang  letter  truncated")
    for n in names:
        agg = defaultdict(lambda: [0, 0, 0, 0, 0])
        for r in res[n]:
            c = r.get("condition")
            if c not in ("en_prefix", "native_prefix"):
                continue
            target = "English" if c == "en_prefix" else lang_name[r["lang_cond"]]
            t = r.get("trace_text") or ""
            lg = det.detect_language_of(t[:4000]) if len(t) >= 40 else None
            a = agg[c]
            a[0] += 1
            a[1] += lg is not None
            a[2] += lg is not None and lg.name.title() == target
            a[3] += bool(LETTER.findall((r.get("answer_text") or "")[-300:]))
            a[4] += r.get("stop_reason") == "length"
        for c, (k, det_n, ok, let, trunc) in sorted(agg.items()):
            comp, lr, tr = ok / max(det_n, 1), let / k, trunc / k
            print(f"{n:9s} {c:14s} {k:6d}  {comp:11.3f}  {lr:6.3f}  {tr:9.3f}")
            if k >= 30 and comp < 0.80:
                flags.append(f"{n} {c}: target language {comp:.2f} < 0.80")
            if k >= 30 and lr < 0.95:
                flags.append(f"{n} {c}: answer letter {lr:.2f} < 0.95")
            if k >= 30 and tr > 0.02:
                flags.append(f"{n} {c}: truncated {tr:.2f} > 0.02")
    errs = read_jsonl(rdir / "errors.jsonl")
    if errs:
        flags.append(f"{len(errs)} failed calls in errors.jsonl")
    print("\nFLAGS: " + ("; ".join(flags) if flags else "none"))


if __name__ == "__main__":
    main()
