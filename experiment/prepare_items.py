"""Step 1. Build data/items.jsonl: the 400 selected items in all language conditions.

Inputs:
  ../out/selected_ids.csv  - item list from bielik_postedit.py
  ../out/review.csv        - your decisions on Bielik edits (for pl_pe)

If review.csv has rows without a decision, pl_pe is skipped (other languages are written).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from common import ROOT, load_config, write_atomic

FIELDS = ["question", "option_a", "option_b", "option_c", "option_d"]
META = ["subject", "subject_category", "cultural_sensitivity_label",
        "required_knowledge", "region", "country", "culture", "answer"]


def load_lang(code: str, ids: list) -> pd.DataFrame:
    df = load_dataset("CohereForAI/Global-MMLU", code, split="test").to_pandas()
    df = df.set_index("sample_id")
    missing = set(ids) - set(df.index)
    if missing:
        raise SystemExit(f"{code}: {len(missing)} selected items are missing.")
    return df.loc[ids]


def post_edited_polish(pl: pd.DataFrame, review_path: Path):
    """Apply your review decisions to the Polish MT text. Return None if review is not complete."""
    if not review_path.exists():
        print("review.csv not found: skip pl_pe.")
        return None
    rev = pd.read_csv(review_path, dtype=str, keep_default_na=False)
    open_rows = rev[(rev["accept"].str.strip() == "") & (rev["final"].str.strip() == "")]
    if len(open_rows):
        print(f"review.csv: {len(open_rows)} rows have no decision: skip pl_pe.")
        return None
    pe = pl.copy()
    for _, r in rev.iterrows():
        if r["final"].strip():
            pe.loc[r["sample_id"], r["field"]] = r["final"].strip()
        elif r["accept"].strip() == "1":
            pe.loc[r["sample_id"], r["field"]] = r["pl_bielik"]
    changed = int((pe[FIELDS] != pl[FIELDS]).any(axis=1).sum())
    print(f"pl_pe: {changed} items differ from MT.")
    return pe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--postedit-dir", default=str(ROOT.parent / "out"))
    args = ap.parse_args()
    cfg = load_config()
    pdir = Path(args.postedit_dir)

    ids = pd.read_csv(pdir / "selected_ids.csv")["sample_id"].tolist()
    print(f"{len(ids)} selected items.")

    frames = {}
    for cond, lang in cfg["languages"].items():
        if cond == "pl_pe":
            continue
        print(f"Load {lang['code']}...")
        frames[cond] = load_lang(lang["code"], ids)
    pe = post_edited_polish(frames["pl"], pdir / "review.csv")
    if pe is not None:
        frames["pl_pe"] = pe

    en = frames["en"]
    out = ROOT / cfg["items_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for cond, df in frames.items():
        for sid in ids:
            rec = {"item_id": sid, "lang_cond": cond}
            rec.update({k: str(df.loc[sid, k]) for k in FIELDS})
            # Metadata and answer key always come from English (same for all languages).
            rec.update({k: str(en.loc[sid, k]) for k in META})
            lines.append(json.dumps(rec, ensure_ascii=False))
    write_atomic(out, "\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} rows to {out}")
    # Print region values once. Use them for the culture-match map in analyze.py.
    print("Region values (CS items):", sorted(en[en["cultural_sensitivity_label"] == "CS"]["region"].unique())[:40])


if __name__ == "__main__":
    main()
