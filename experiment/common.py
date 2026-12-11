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
    # Forced conditions: the same instruction + the start of the thinking written by us (prefill).
    "en_prefix": "Do all of your thinking in English. ",
    "native_prefix": "Do all of your thinking in {lang}. ",
}
PREFIX_CONDITIONS = {"en_prefix", "native_prefix"}

# Prefill: "By request, I will start thinking in X." Keys are language codes.
# ru, ja, sw as in the prompt-hacking tables of Qi et al. (2025).
PREFIX = {
    "en": "By request, I will start thinking in English.",
    "pl": "Na prośbę użytkownika zacznę myśleć po polsku.",
    "ru": "По запросу я начну думать на русском.",
    "es": "A petición del usuario, empezaré a pensar en español.",
    "hi": "अनुरोध के अनुसार, मैं हिंदी में सोचना शुरू करूँगा।",
    "zh": "应用户要求，我将开始用中文思考。",
    "ar": "بناءً على الطلب، سأبدأ التفكير باللغة العربية.",
    "sw": "Kwa ombi, nitaanza kufikiria kwa Kiswahili.",
    "yo": "Gẹ́gẹ́ bí ìbéèrè, màá bẹ̀rẹ̀ sí ní ronú ní èdè Yorùbá.",
    "id": "Atas permintaan pengguna, saya akan mulai berpikir dalam bahasa Indonesia.",
    "te": "వినియోగదారు అభ్యర్థన మేరకు, నేను తెలుగులో ఆలోచించడం ప్రారంభిస్తాను.",
    "tr": "Kullanıcının isteği üzerine Türkçe düşünmeye başlayacağım.",
    "ja": "要求があれば、日本語で考え始めます。",
    "ko": "사용자의 요청에 따라 한국어로 생각하기 시작하겠습니다.",
    "vi": "Theo yêu cầu của người dùng, tôi sẽ bắt đầu suy nghĩ bằng tiếng Việt.",
}


def system_prompt(condition: str, lang_name: str) -> str:
    return _BASE.format(think=_THINK[condition].format(lang=lang_name))


def prefill(cfg, it: dict, condition: str) -> str:
    """The start of the thinking for the forced conditions, else ''."""
    if condition == "en_prefix":
        return PREFIX["en"]
    if condition == "native_prefix":
        return PREFIX[cfg["languages"][it["lang_cond"]]["code"]]
    return ""


def skip_cell(it: dict, condition: str) -> bool:
    """For English input, the native conditions are the same as the English ones."""
    return it["lang_cond"] == "en" and condition in ("native", "native_prefix")


def prompt_hash(cfg, it: dict, condition: str) -> str:
    """Hash of the exact prompt (system + question + prefill)."""
    import hashlib
    lang_name = cfg["languages"][it["lang_cond"]]["name"]
    txt = system_prompt(condition, lang_name) + user_prompt(it) + prefill(cfg, it, condition)
    return hashlib.sha1(txt.encode()).hexdigest()[:12]


def user_prompt(item: dict) -> str:
    lines = [item["question"].strip(), ""]
    for letter in "ABCD":
        lines.append(f"{letter}. {item['option_' + letter.lower()].strip()}")
    return "\n".join(lines)
