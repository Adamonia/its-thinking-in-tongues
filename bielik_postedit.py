"""Select 400 Global-MMLU items (200 CS + 200 CA) and let Bielik propose
minimal post-edits of the Polish machine translation.

Output (in --out folder):
  selected_ids.csv   - sample_id list. Use the same list in the main experiment.
  bielik_raw.jsonl   - one line per item: EN, PL-MT, PL-Bielik, edit rates.
  review.csv         - only the changed fields. Fill column "accept" (1/0) or
                       write your own text in column "final".

Run Ollama first. The script continues from bielik_raw.jsonl if you stop it.
"""
import argparse
import difflib
import json
import re
from pathlib import Path

import pandas as pd
import requests
from datasets import load_dataset

FIELDS = ["question", "option_a", "option_b", "option_c", "option_d"]
N_PER_LABEL = 200
SEED = 42

SYSTEM_PROMPT = """Jesteś korektorem tłumaczeń z angielskiego na polski.
Dostajesz pytanie testowe w oryginale (EN) i jego tłumaczenie maszynowe (PL).
Zasady:
1. Popraw tylko błędy tłumaczenia: zły sens, błędy gramatyczne, zła terminologia, słowa nieprzetłumaczone.
2. Nie zmieniaj stylu. Nie parafrazuj. Jeśli fragment jest poprawny, zostaw go bez zmian.
3. Zachowaj liczby, wzory, symbole, nazwy własne i kolejność odpowiedzi.
4. Nie odpowiadaj na pytanie.
Zwróć tylko JSON z polami: question, option_a, option_b, option_c, option_d, notes.
W polu notes krótko opisz poprawki albo wpisz "brak"."""

SCHEMA = {
    "type": "object",
    "properties": {f: {"type": "string"} for f in FIELDS + ["notes"]},
    "required": FIELDS + ["notes"],
}


def load_lang(lang: str) -> pd.DataFrame:
    """Load the test split of one language."""
    df = load_dataset("CohereForAI/Global-MMLU", lang, split="test").to_pandas()
    return df.set_index("sample_id")


def stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Take n rows. Keep the subject_category proportions."""
    shares = df["subject_category"].value_counts(normalize=True)
    counts = (shares * n).round().astype(int)
    # Correct the rounding so that the sum is exactly n.
    diff = n - counts.sum()
    counts.iloc[0] += diff
    parts = [
        df[df["subject_category"] == cat].sample(k, random_state=SEED)
        for cat, k in counts.items() if k > 0
    ]
    return pd.concat(parts)


def select_items(pl: pd.DataFrame) -> pd.DataFrame:
    """Select 200 CS and 200 CA annotated items."""
    ann = pl[pl["is_annotated"].astype(str).str.lower() == "true"]
    parts = [
        stratified_sample(ann[ann["cultural_sensitivity_label"] == label], N_PER_LABEL)
        for label in ["CS", "CA"]
    ]
    return pd.concat(parts)


def edit_rate(a: str, b: str) -> float:
    """Word-level change rate. 0 = no change, 1 = all changed."""
    return round(1 - difflib.SequenceMatcher(None, a.split(), b.split()).ratio(), 4)


def numbers(text: str) -> list:
    return re.findall(r"\d+(?:[.,]\d+)?", text)


def ask_bielik(url: str, model: str, en: dict, pl: dict) -> dict:
    user_msg = "EN:\n" + json.dumps(en, ensure_ascii=False, indent=1) + \
               "\n\nPL:\n" + json.dumps(pl, ensure_ascii=False, indent=1)
    body = {
        "model": model,
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "seed": SEED},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    r = requests.post(f"{url}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SpeakLeash/bielik-11b-v3.0-instruct:Q6_K")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    print("Loading Global-MMLU (en, pl)...")
    en = load_lang("en")
    pl = load_lang("pl")

    sel = select_items(pl)
    sel[["cultural_sensitivity_label", "subject_category", "subject"]] \
        .to_csv(out / "selected_ids.csv")
    print(f"Selected {len(sel)} items:", sel["cultural_sensitivity_label"].value_counts().to_dict())

    raw_path = out / "bielik_raw.jsonl"
    done = set()
    if raw_path.exists():
        done = {json.loads(line)["sample_id"] for line in raw_path.open(encoding="utf-8")}

    with raw_path.open("a", encoding="utf-8") as f:
        for i, sid in enumerate(sel.index, 1):
            if sid in done:
                continue
            en_item = {k: str(en.loc[sid, k]) for k in FIELDS}
            pl_item = {k: str(pl.loc[sid, k]) for k in FIELDS}
            try:
                fix = ask_bielik(args.url, args.model, en_item, pl_item)
            except Exception as e:  # Record the error and continue.
                print(f"[{i}/{len(sel)}] {sid}: ERROR {e}")
                continue
            rec = {
                "sample_id": sid,
                "label": sel.loc[sid, "cultural_sensitivity_label"],
                "subject_category": sel.loc[sid, "subject_category"],
                "notes": fix.get("notes", ""),
            }
            for k in FIELDS:
                new = str(fix.get(k, pl_item[k])).strip() or pl_item[k]
                rec[f"en_{k}"] = en_item[k]
                rec[f"mt_{k}"] = pl_item[k]
                rec[f"bielik_{k}"] = new
                rec[f"rate_{k}"] = edit_rate(pl_item[k], new)
                # Flag if Bielik changed the numbers.
                rec[f"numflag_{k}"] = numbers(pl_item[k]) != numbers(new)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            changed = sum(rec[f"rate_{k}"] > 0 for k in FIELDS)
            print(f"[{i}/{len(sel)}] {sid}: {changed} field(s) changed")

    # Make the review file: one row per changed field.
    recs = [json.loads(line) for line in raw_path.open(encoding="utf-8")]
    rows = []
    for r in recs:
        for k in FIELDS:
            if r[f"rate_{k}"] > 0:
                rows.append({
                    "sample_id": r["sample_id"], "label": r["label"], "field": k,
                    "en": r[f"en_{k}"], "pl_mt": r[f"mt_{k}"], "pl_bielik": r[f"bielik_{k}"],
                    "edit_rate": r[f"rate_{k}"], "number_changed": r[f"numflag_{k}"],
                    "notes": r["notes"], "accept": "", "final": "",
                })
    pd.DataFrame(rows).to_csv(out / "review.csv", index=False, encoding="utf-8-sig")
    items_changed = len({row["sample_id"] for row in rows})
    print(f"Done. {len(recs)} items processed, {items_changed} items with changes.")
    print(f"Review file: {out / 'review.csv'}")


if __name__ == "__main__":
    main()
