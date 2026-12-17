"""Step 2. Run all calls. Results go to results/<model>.jsonl (one line per call).

The script skips calls that are already in the results file, so you can stop and start it.

Examples:
  python run.py --items 10 --dry-run
  python run.py --models qwen3 --items 10
  python run.py --items 200
"""
import argparse
import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import (PREFIX_CONDITIONS, ROOT, append_jsonl, load_config, prefill, prompt_hash, read_jsonl,
                    repair_jsonl, skip_cell, system_prompt, user_prompt)
from providers import call


def repeat_items(item_ids: list, share: float, seed: int) -> set:
    """Items that get 2 extra runs. Same set for all models and languages."""
    rng = random.Random(seed)
    ids = sorted(item_ids)
    return set(rng.sample(ids, round(len(ids) * share)))


def balanced_subset(items, n, seed):
    """n items, half CS and half CA. The same subset for every model and run."""
    label = {it["item_id"]: it["cultural_sensitivity_label"] for it in items}
    rng = random.Random(seed)
    out = []
    for lab in ["CS", "CA"]:
        ids = sorted(i for i, l in label.items() if l == lab)
        rng.shuffle(ids)
        out += ids[: n // 2]  # Nested: the 10-item set is inside the 200-item set.
    return out


def make_jobs(cfg, items, model_names, n_items):
    item_ids = sorted({it["item_id"] for it in items})
    if n_items:
        item_ids = balanced_subset(items, n_items, cfg["seed"])
    keep = set(item_ids)
    reps = repeat_items(item_ids, cfg["repeat_share"], cfg["seed"])
    jobs = []
    for m in cfg["models"]:
        if m["name"] not in model_names:
            continue
        for it in items:
            if it["item_id"] not in keep:
                continue
            # A model can run fewer conditions than the main study (run_conditions in its own entry).
            for cond in m.get("run_conditions", cfg.get("run_conditions", cfg["reasoning_conditions"])):
                if skip_cell(it, cond):
                    continue
                for rep in ([0, 1, 2] if it["item_id"] in reps and m.get("repeats", True) else [0]):
                    jobs.append((m, it, cond, rep))
    return jobs


def job_key(m, it, cond, rep) -> str:
    return f"{m['name']}|{it['lang_cond']}|{cond}|{it['item_id']}|{rep}"


def job_hash(cfg, it, cond) -> str:
    """Hash of the exact prompt. If you change an item's text, its old results no longer count."""
    return prompt_hash(cfg, it, cond)


def call_prefix(cfg, m, system, user, pre):
    """Forced condition: the model's own chat template + the start of the thinking (raw prompt)."""
    from providers import LoopGuard, ollama_stream
    from run_methods import ollama_raw, raw_prompt, split_end
    prompt, n_in = raw_prompt(m, system, user, pre)
    t0 = time.time()
    guard = LoopGuard(cfg)
    guard.feed(pre) if guard.on else None  # The trace starts with the prefill, as in the validation.
    if guard.on:
        body = {"model": m["model_id"], "prompt": prompt, "raw": True,
                "options": {"temperature": 0.6, "seed": 42, "num_predict": cfg["max_output_tokens"], "num_ctx": 20480}}
        j, wall = ollama_stream(m, "generate", body, guard)
    else:
        j, wall = ollama_raw(m, prompt, cfg["max_output_tokens"])
    text = j.get("response", "")
    think, ended = split_end(text)
    ev, pe = j.get("eval_duration", 0) / 1e9, j.get("prompt_eval_duration", 0) / 1e9
    return {"input_tokens": n_in, "reasoning_tokens": j.get("eval_count"), "output_tokens": j.get("eval_count"),
            "answer_text": text[len(think):] if ended else text[-300:], "trace_text": pre + think,
            "stop_reason": j.get("done_reason"), "load_s": round(j.get("load_duration", 0) / 1e9, 3),
            "prompt_eval_s": round(pe, 3), "eval_s": round(ev, 3), "total_s": round(j.get("total_duration", 0) / 1e9, 3),
            "gpu_s": round(ev + pe, 3), "gen_tok_per_s": round(j.get("eval_count", 0) / max(ev, 1e-9), 2),
            "latency_s": round(time.time() - t0, 3), "raw_prompt": True,
            "loop_guard": guard.on, "loop_guard_at_char": j.get("loop_guard_at_char"),
            "timing_from_client": bool(j.get("timing_from_client"))}


def in_check_sample(key: str, share: float) -> bool:
    """Fixed random sample of the calls (by a hash of the key), the same on every run."""
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 < share * 1000


def run_one(cfg, m, it, cond, rep):
    lang_name = cfg["languages"][it["lang_cond"]]["name"]
    system = system_prompt(cond, lang_name)
    user = user_prompt(it)
    # About 20 min of retries: covers rate limits, an Ollama restart, or a short network loss.
    for attempt in range(12):
        try:
            if cond in PREFIX_CONDITIONS:
                res = call_prefix(cfg, m, system, user, prefill(cfg, it, cond))
            else:
                res = call(m, system, user, cfg["max_output_tokens"], cfg)
            # Check of the loop guard: a fixed 10% of the stopped calls is run again in full, without
            # the guard, to measure how often a stopped call would have recovered.
            key = job_key(m, it, cond, rep)
            if res.get("stop_reason") == "loop" and in_check_sample(key, cfg["loop_guard"].get("check_share", 0.1)):
                full_cfg = dict(cfg, loop_guard=dict(cfg["loop_guard"], enabled=False))
                full = (call_prefix(full_cfg, m, system, user, prefill(cfg, it, cond)) if cond in PREFIX_CONDITIONS
                        else call(m, system, user, cfg["max_output_tokens"], full_cfg))
                res["full_run"] = {k: full.get(k) for k in ["output_tokens", "stop_reason", "answer_text",
                                                             "latency_s", "gpu_s"]}
            break
        except Exception as e:
            if attempt == 11:
                return {"error": repr(e)}
            time.sleep(min(180, 2 ** attempt + random.random()))
    res.update({
        "key": job_key(m, it, cond, rep), "model": m["name"], "model_id": m["model_id"],
        "lang_cond": it["lang_cond"], "condition": cond, "item_id": it["item_id"], "rep": rep,
        "prompt_hash": prompt_hash(cfg, it, cond),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "workers": m.get("workers", 4),  # Parallel calls: per-call times depend on it.
    })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="Comma list. Default: all enabled models.")
    ap.add_argument("--items", type=int, default=0, help="Use N items (half CS, half CA). 0 = all.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    items = read_jsonl(ROOT / cfg["items_file"])
    names = args.models.split(",") if args.models else [m["name"] for m in cfg["models"] if m.get("enabled")]
    jobs = make_jobs(cfg, items, names, args.items)

    rdir = ROOT / cfg["results_dir"]
    for n in names:
        repair_jsonl(rdir / f"{n}.jsonl")
    repair_jsonl(rdir / "errors.jsonl")
    # A call is done only if its result was made from the same prompt text (prompt_hash).
    done = {(r["key"], r.get("prompt_hash")) for n in names for r in read_jsonl(rdir / f"{n}.jsonl")}
    todo = [j for j in jobs if (job_key(*j), job_hash(cfg, j[1], j[2])) not in done]
    # Item by item: if the run stops, the finished items are complete in all cells.
    order = {iid: k for k, iid in enumerate(dict.fromkeys(j[1]["item_id"] for j in jobs))}
    todo.sort(key=lambda j: (order[j[1]["item_id"]], j[3]))
    print(f"{len(jobs)} calls in plan, {len(jobs) - len(todo)} done, {len(todo)} to do.")
    for n in names:
        print(f"  {n}: {sum(1 for j in todo if j[0]['name'] == n)}")
    if args.dry_run or not todo:
        return

    # Load the tokenizers for the raw prompts once, before the parallel workers start.
    if any(j[2] in PREFIX_CONDITIONS for j in todo):
        from run_methods import load_tokenizer
        for m in {j[0]["name"]: j[0] for j in todo if j[2] in PREFIX_CONDITIONS}.values():
            load_tokenizer(m["hf_tokenizer"], m.get("hf_tokenizer_subfolder"))
    # One thread pool per model, so a slow provider does not block the others.
    pools = {m["name"]: ThreadPoolExecutor(m.get("workers", 4)) for m in cfg["models"] if m["name"] in names}
    futures = {pools[j[0]["name"]].submit(run_one, cfg, *j): j for j in todo}
    t0, n_ok, n_err = time.time(), 0, 0
    for fut in as_completed(futures):
        m, it, cond, rep = futures[fut]
        res = fut.result()
        if "error" in res:
            n_err += 1
            append_jsonl(rdir / "errors.jsonl", {"key": job_key(m, it, cond, rep), **res})
        else:
            n_ok += 1
            append_jsonl(rdir / f"{m['name']}.jsonl", res)
        if (n_ok + n_err) % 50 == 0:
            rate = (n_ok + n_err) / (time.time() - t0)
            left = (len(todo) - n_ok - n_err) / max(rate, 1e-9) / 60
            print(f"{n_ok} ok, {n_err} errors, about {left:.0f} min left")
    print(f"Finished: {n_ok} ok, {n_err} errors.")


if __name__ == "__main__":
    main()
