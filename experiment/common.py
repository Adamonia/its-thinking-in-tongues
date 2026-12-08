"""Shared helpers: configuration, JSONL files, prompts."""
import json
import os
import threading
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
_LOCK = threading.Lock()


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def repair_jsonl(path) -> None:
    """After a power loss the last line can be cut. Remove the cut part so new lines stay valid."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    keep = data[: data.rfind(b"\n") + 1]  # Empty if there is no full line.
    with path.open("wb") as f:
        f.write(keep)
        f.flush()
        os.fsync(f.fileno())
    print(f"Repaired {path.name}: removed {len(data) - len(keep)} bytes of a cut line.")


def read_jsonl(path) -> list:
    """Read all full lines. Skip a damaged line instead of failing."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def append_jsonl(path, record: dict) -> None:
    """Thread-safe append of one record. fsync: the line is on disk before the call returns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_atomic(path, text: str) -> None:
    """Write to a temp file, then rename. A power loss leaves the old file or the new file, never half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- prompts
# The instruction is always in English. Only the item text changes language.
_BASE = ("Answer the multiple-choice question below. "
         "{think}"
         "After your reasoning, reply with only the letter of the correct option: A, B, C or D.")

_THINK = {
    "free": "",
    "en": "Do all of your thinking in English. ",
    "native": "Do all of your thinking in {lang}. ",
}


def system_prompt(condition: str, lang_name: str) -> str:
    return _BASE.format(think=_THINK[condition].format(lang=lang_name))


def user_prompt(item: dict) -> str:
    lines = [item["question"].strip(), ""]
    for letter in "ABCD":
        lines.append(f"{letter}. {item['option_' + letter.lower()].strip()}")
    return "\n".join(lines)
