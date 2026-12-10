"""Run the whole study. Safe to stop at any time and start again: every step checks what is done.

Order:
  1. Start Ollama if it does not run.
  2. Download the models (ollama pull continues a cut download).
  3. Finish the Bielik post-editing (or wait for it if it runs in another window).
  4. Build items and count input tokens (again when your Polish review is complete: adds pl_pe).
  5. Stages of 10, 50, 200 items. Each stage runs all models, one after another.
     After each model: score.py and analyze.py, so results on disk are always current.

The computer is kept awake while this script runs. Log: logs/orchestrate.log
"""
import ctypes
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from common import ROOT, load_config, read_jsonl

STAGES = [10, 50, "methods"]   # 200-item stage paused: decide after the method experiment (T11)
BASE = ROOT.parent                    # languagesavingtokens folder
POSTEDIT_DIR = BASE / "out"
PY = sys.executable

(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    handlers=[logging.FileHandler(ROOT / "logs" / "orchestrate.log", encoding="utf-8"),
                              logging.StreamHandler(sys.stdout)])
log = logging.info


def keep_awake():
    """Windows: do not sleep while this process runs."""
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        log("Sleep is blocked while the study runs.")
    except Exception:
        pass


def sh(args, cwd=ROOT) -> int:
    """Run a command. Copy its output to the log line by line."""
    log("RUN " + " ".join(str(a) for a in args))
    p = subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        line = line.rstrip()
        if line:
            log("  " + line)
    p.wait()
    if p.returncode:
        log(f"Exit code {p.returncode}")
    return p.returncode


def ollama_up(url) -> bool:
    try:
        return requests.get(f"{url}/api/tags", timeout=5).ok
    except requests.RequestException:
        return False


def ensure_ollama(url):
    if ollama_up(url):
        return
    log("Ollama does not answer: start it.")
    subprocess.Popen(["ollama", "serve"], creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    for _ in range(60):
        time.sleep(2)
        if ollama_up(url):
            log("Ollama is up.")
            return
    raise SystemExit("Ollama did not start. Start it by hand and run again.")


def pulled(url) -> set:
    tags = requests.get(f"{url}/api/tags", timeout=10).json().get("models", [])
    return {t["name"] for t in tags}


def pull_models(models, url):
    have = pulled(url)
    for m in models:
        if m["model_id"] in have:
            log(f"Model {m['model_id']} is present.")
            continue
        for attempt in range(5):  # A cut download continues where it stopped.
            log(f"Download {m['model_id']} (no progress lines in the log; this can take a long time).")
            try:
                r = requests.post(f"{url}/api/pull", json={"model": m["model_id"], "stream": False}, timeout=None)
                if r.ok and r.json().get("status") == "success":
                    log(f"Download {m['model_id']} complete.")
                    break
                log(f"Download answer: {r.text[:200]}")
            except requests.RequestException as e:
                log(f"Download error: {e}")
            time.sleep(30)
        else:
            raise SystemExit(f"Download of {m['model_id']} failed 5 times.")


def bielik_done() -> bool:
    raw = read_jsonl(POSTEDIT_DIR / "bielik_raw.jsonl")
    return (POSTEDIT_DIR / "review.csv").exists() and len({r["sample_id"] for r in raw}) >= 400


def finish_bielik():
    raw = POSTEDIT_DIR / "bielik_raw.jsonl"
    while not bielik_done():
        # If the file changed in the last 3 min, Bielik runs in another window: wait for it.
        if raw.exists() and time.time() - raw.stat().st_mtime < 180:
            log("Bielik post-editing runs in another window: wait 5 min.")
            time.sleep(300)
            continue
        log("Bielik post-editing is not complete: continue it here.")
        if sh([PY, "-u", "bielik_postedit.py", "--out", "out"], cwd=BASE) != 0:
            time.sleep(60)
    log("Bielik post-editing is complete.")


def review_complete() -> bool:
    path = POSTEDIT_DIR / "review.csv"
    if not path.exists():
        return False
    rev = pd.read_csv(path, dtype=str, keep_default_na=False)
    return not ((rev["accept"].str.strip() == "") & (rev["final"].str.strip() == "")).any()


def ensure_items(cfg):
    items_path = ROOT / cfg["items_file"]
    items = read_jsonl(items_path)
    has_pe = any(it["lang_cond"] == "pl_pe" for it in items)
    review = POSTEDIT_DIR / "review.csv"
    review_newer = review.exists() and items_path.exists() and review.stat().st_mtime > items_path.stat().st_mtime
    if has_pe and review_newer and review_complete():
        log("review.csv changed after the items were built: rebuild pl_pe (changed items run again).")
    elif items and (has_pe or not review_complete()):
        if not has_pe:
            log("Your Polish review is not complete: pl_pe waits. It is added when review.csv is complete.")
        return
    for attempt in range(3):
        if sh([PY, "-u", "prepare_items.py"]) == 0:
            break
        time.sleep(60)
    else:
        raise SystemExit("prepare_items.py failed 3 times. See the log.")
    sh([PY, "-u", "count_input_tokens.py"])  # Not critical: score.py uses API counts if this fails.


def results_snapshot():
    sh([PY, "-u", "score.py"])
    sh([PY, "-u", "analyze.py"])


def main():
    log("=" * 60)
    log("Start (or resume) of the study.")
    keep_awake()
    cfg = load_config()
    models = [m for m in cfg["models"] if m.get("enabled") and m["provider"] == "ollama"]
    url = models[0]["url"]

    ensure_ollama(url)
    pull_models(models, url)
    finish_bielik()
    ensure_items(cfg)
    tok_csv = ROOT / "data" / "input_tokens.csv"
    if not tok_csv.exists() or "qwen4" not in tok_csv.read_text(encoding="utf-8")[:2_000_000]:
        sh([PY, "-u", "count_input_tokens.py"])  # Again after the tokenizer fix (Qwen4).

    for n in STAGES:
        if n == "methods":
            for m in models:
                ensure_ollama(url)
                if not (ROOT / cfg["results_dir"] / f"methods_valid_{m['name']}.json").exists():
                    sh([PY, "-u", "run_methods.py", "--validate", "--models", m["name"]])
                log(f"Method experiment, model {m['name']}.")
                for attempt in range(3):
                    if sh([PY, "-u", "run_methods.py", "--models", m["name"]]) == 0:
                        break
                    time.sleep(60)
                sh([PY, "-u", "analyze_methods.py"])
            log("Method experiment is complete for all models.")
            continue
        for m in models:
            ensure_ollama(url)
            ensure_items(cfg)  # Adds pl_pe as soon as your review is complete.
            log(f"Stage {n} items, model {m['name']}.")
            for attempt in range(3):
                if sh([PY, "-u", "run.py", "--models", m["name"], "--items", str(n)]) == 0:
                    break
                time.sleep(60)
            # Calls that failed are in errors.jsonl. The next start tries them again.
            results_snapshot()
        log(f"Stage {n} items is complete for all models.")
    log("All planned stages are complete. The 200-item stage is paused until the method results are reviewed.")
    log("Tables: results/tables/ (method comparison: T11_methods.csv)")


if __name__ == "__main__":
    main()
