# The reasoning-token tax

Code for a study on how the input language changes the cost of a correct answer in open reasoning models.
The cost of each answer is split into three parts: input tokens, reasoning tokens and answer tokens.

## Design

| Factor | Levels |
|---|---|
| Items | Global-MMLU, half culturally sensitive (CS) and half culturally agnostic (CA). The same items are used in every language. Subsets of 10, 50 and 200 items are nested. |
| Input language | 16 conditions: en, pl (machine translation), pl_pe (post-edited Polish), ru, es, hi, zh, ar, sw, yo, id, te, tr, ja, ko, vi |
| Reasoning condition | free, naive (instruction only), forced English, forced input language (for English input: free and forced English only) |
| Models | Open models served locally by Ollama: Qwen4-35B-A3B, Nemotron 3 Nano 30B-A3B, Phi-4-reasoning 14B, gpt-oss 20B |
| Repeats | 10% of the items are run 3 times, to measure run-to-run variance |

The main metric is tokens per correct answer. GPU seconds and wall-clock latency per correct answer are also reported.
All differences are tested (paired Wilcoxon, mixed models, GEE, McNemar, paired bootstrap) with Holm correction.

A second experiment tests methods that force the reasoning into the input language
(thinking prefill, instruction in the input language, a worked example, rejection sampling,
re-anchoring and resampling during the reasoning) on a smaller sample.

## Files

| File | Step |
|---|---|
| `bielik_postedit.py` | 0. Polish post-editing proposals from Bielik 11B for a sample of items. A person reviews them in `out/review.csv`. |
| `experiment/config.yaml` | Models, languages and reference prices. |
| `experiment/prepare_items.py` | 1. Builds `data/items.jsonl` from Global-MMLU and the reviewed Polish edits. |
| `experiment/count_input_tokens.py` | 2. Exact input tokens with each model's tokenizer (table T0). |
| `experiment/run.py` | 3. Calls the models. Results go to `results/<model>.jsonl`. The run can stop and resume. |
| `experiment/score.py` | 4. Correctness, cost and reasoning-trace language. |
| `experiment/analyze.py` | 5. Tables T1–T10 with p-values and Holm correction. |
| `experiment/run_methods.py` | 6. The method experiment (`results/methods_<model>.jsonl`). |
| `experiment/analyze_methods.py` | 7. Table T11: compliance, accuracy and cost of each method. |
| `experiment/analyze_repr.py` | 8. Table T12: which properties of the input (tokenizer fertility, script, resource level) predict the cost; fair price and GPU-time tax per language. |
| `experiment/analyze_mech.py` | 9. Table T13: what the extra reasoning contains (translation of the question, words copied from it, doubt markers). |
| `experiment/analyze_loops.py` | 10. Table T14: how the loop guard changes accuracy, output tokens and the language tax. |
| `experiment/final_numbers.py`, `final_numbers2.py`, `final_numbers3.py`, `split_answer.py` | 11. All numbers, tables and figure data of the article (`results/tables/F_*.csv`, `F2_*.csv`, `F3_*.csv`). |
| `experiment/sample_traces.py`, `experiment/annotation/` | 12. A sample of 100 traces for the manual check of the translation measure, with the labels and the check of 30 of them. |
| `experiment/peek.py`, `peek_cs.py` | Interim views of one model's results while the run continues. |
| `experiment/orchestrate.py` | Runs all steps in order, and continues after a stop or a power cut. |

## How to run (Windows)

1. Install Python 3.11+ and Ollama.
2. Double-click `run_bielik.bat` for the Polish post-editing, then review `out/review.csv`.
3. Double-click `run_all.bat`. It installs the packages, downloads the models and runs the stages.
4. When all stages are complete, double-click `run_final.bat`. It fills failed calls and writes all tables (about 1 hour).
5. For the numbers of the article, run `python final_numbers.py`, `python final_numbers2.py` and `python final_numbers3.py` in `experiment` (about 10 minutes).

All writes are appended with `fsync`, and each call has a key and a prompt hash.
After a stop, the same command continues from the last finished call.
