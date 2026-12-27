# local-llm-studio

A local, single-GPU pipeline that turns a coding task into **verified** training
data, then fine-tunes Qwen2.5-Coder on it with QLoRA.

The loop is: generate code with a local model → *actually run the generated
tests* → keep only what passes → train on it → gate the result against a
regression suite before promoting it.

Everything runs locally. No API keys, no model downloads at run time, no
telemetry.

## Why "verified" is the whole point

`verified` means the generated pytest module ran and passed — not that the code
compiled. A syntax-only check lets confidently wrong code into the training set,
which is the fastest way to make a fine-tune worse. A repair loop feeds failing
pytest output back to the coder, and that is where most of the quality comes
from: first-shot code is often subtly wrong in ways no syntax check can see.

## Layout

```
scripts/
  orchestrator.py          5-stage pipeline (plan→design→code→tests→analysis)
  check_pipeline.py        batch runner, reports the verified rate
  vision_ocr.py            Qwen2.5-VL OCR for image-bearing tasks
  solution.py              reference implementation (path containment)
  start_servers.sh         launch llama.cpp servers on :8089 / :8090
  prepare_deepseek.sh      fetch/convert the DeepSeek-R1 reasoner
  qlora-training-v2/
    train_qlora.py         single-GPU QLoRA trainer
    regression_gate.py     strict pre-promotion gate
    test_train_qlora.py    trainer unit tests
    requirements.txt       API-family bounds (install PyTorch first)
    README_HE.md           notes (Hebrew)

datasets/                  generated, ignored — see datasets/README.md
models/                    weights, ignored (~60 GB)
runs/                      per-run artifacts & checkpoints, ignored (~2 GB)
logs/, sandbox/            runtime logs and scratch, ignored
configs/, lora_adapters/   local working dirs, ignored
```

Only code and configuration are tracked. Weights, runs and generated datasets
are rebuilt locally; see **Setup** below.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
# Install a CUDA-compatible PyTorch wheel FIRST (Blackwell/RTX 50xx needs a
# recent cu12x/cu13x build), then:
pip install -r scripts/qlora-training-v2/requirements.txt
```

Model weights are not in the repo. Fetch the base model into
`models/base/qwen2.5-coder-14b-instruct` (e.g. with `huggingface-cli download
Qwen/Qwen2.5-Coder-14B-Instruct`), and place or symlink your GGUF quantisations
under `models/gguf/`.

### Paths

Every script derives the repo root from its own location, so a clone works
anywhere. Override it and the external tool paths if needed:

| Variable | Default | Used by |
|---|---|---|
| `LLM_STUDIO_BASE` | the repo root | all scripts |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | `orchestrator.py` |
| `LLAMA_DIR`, `CUDART_DIR` | `$HOME/local-llm/bin/llama-cpp/...` | `start_servers.sh`, `prepare_deepseek.sh` |
| `HERETIC_DIR` | `$HOME/Desktop/llm-surgery/heretic` | `prepare_deepseek.sh` |
| `ORCH_CODER_MODEL`, `ORCH_REASONER_MODEL`, `ORCH_VISION_MODEL` | see `orchestrator.py` | `orchestrator.py` |

## Usage

Generate verified training data:

```bash
python3 scripts/orchestrator.py "Write an LRU cache with per-entry TTL"
python3 scripts/orchestrator.py --max-repair 4 --tasks tasks_mixed.txt
```

Check the pipeline rather than a single task — a batch answers the question one
failing task cannot, namely whether the pipeline is sound or this task is simply
out of the model's reach:

```bash
python3 scripts/check_pipeline.py                      # built-in 10-task set
python3 scripts/check_pipeline.py --tasks tasks_mixed.txt
```

Train, then gate before promoting:

```bash
python3 scripts/qlora-training-v2/train_qlora.py
python3 scripts/qlora-training-v2/regression_gate.py --base-model <path>
```

Serve GGUF models locally:

```bash
bash scripts/start_servers.sh      # :8089 coder, :8090 reasoner
```

## VRAM residency

Calls go to Ollama's native `/api/chat`, not the OpenAI-compatible shim, because
`/v1/chat/completions` silently drops `keep_alive` and `options`. Residency is
declared per request: each model's last call carries `keep_alive=0`, so it
unloads the moment it finishes — no separate unload round trip, and no window
where two large models sit in VRAM at once. `num_ctx` is set explicitly, since
Ollama's 4096 default silently truncates the analysis stage's prompt.

## Security

`orchestrator.py` **executes model-generated code**. It runs in a temp directory
under CPU, memory and wall-clock limits, which stops runaway loops — not
deliberate harm. If the task source is not you, run the whole thing in a
container or a throwaway user account.
