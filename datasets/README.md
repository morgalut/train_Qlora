# Datasets

Everything in this directory except `README.md` and `sample.jsonl` is
**generated and git-ignored**. It is rebuilt by the orchestrator, so it is not
tracked: it would otherwise churn on every run.

## How it is produced

`scripts/orchestrator.py` runs each task through five stages (plan → design →
code → tests → analysis), executes the generated pytest module, and appends one
record per task:

- `datasets/raw/experience_raw.jsonl` — every run, verified or not.
- `datasets/verified/experience_verified.jsonl` — only runs whose generated
  tests actually executed and passed. This is the training set's source.

`verified` means the tests ran and passed, not that the code merely compiled.

## Record schema

One JSON object per line:

| Field | Type | Meaning |
|---|---|---|
| `run_id` | string | Run timestamp, matches a directory under `runs/` |
| `task` | string | The task prompt |
| `image` | string \| null | Optional input image path (vision tasks) |
| `ocr_text` | string | OCR text extracted from `image`, `""` if none |
| `plan` | string | Stage 1 output |
| `design` | string | Stage 2 output |
| `code` | string | Stage 3 output, the generated Python module |
| `tests` | string | Stage 4 output, the generated pytest module |
| `analysis` | string | Stage 5 output |
| `verified` | bool | True only if the generated tests ran and passed |
| `verify_msg` | string | Why verification passed or failed |

`sample.jsonl` holds two real records in this format.

## Derived files

Produced from the verified set, all ignored:

- `verified/train.jsonl`, `verified/val.jsonl` — the training split.
- `verified/experience_chat_*.jsonl` — chat-formatted variants for SFT.
- `verified/manifest.jsonl` — per-example provenance.
- `verified/replay_rows.jsonl` — replay examples covering past failures.

## Rebuilding

```bash
python3 scripts/orchestrator.py "your task here"     # append one record
python3 scripts/check_pipeline.py                    # batch, reports verified rate
```
