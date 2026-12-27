#!/usr/bin/env python3
"""5-stage local LLM orchestrator over Ollama, with executed tests and planned VRAM residency.

Differences from the previous version that matter:

  verified now means "the generated tests actually ran and passed", not
  "py_compile accepted the source". The flag gates datasets/verified, so a
  syntax-only check lets confidently wrong code into training data.

  A repair loop feeds failing pytest output back to the coder (--max-repair),
  which is where most of the quality comes from: first-shot code is often
  subtly wrong in ways no syntax check can see.

  Calls go to the native /api/chat, not the OpenAI-compatible shim, because
  /v1/chat/completions silently drops keep_alive and options. Residency is
  therefore declared per request: the last call to each model carries
  keep_alive=0, so the model unloads the moment it finishes, with no separate
  unload round trip and no window where two big models sit in VRAM together.

  num_ctx is set explicitly. Ollama's default is 4096; the analysis stage sends
  code + tests + failures and silently loses the front of the prompt past that.

  Code extraction handles bare code as well as fenced blocks, because a model
  fine-tuned on this pipeline's own dataset emits bare code.

Each model is loaded exactly once per run. The default review model is the
coder, not the small reasoner: a 4B reviewing a 14B's output mostly adds noise.

Security: this executes model-generated code. It runs in a temp dir under CPU,
memory and wall-clock limits, which stops runaway loops, not deliberate harm.
Run the whole thing in a container or a throwaway user if the task source is
not you.
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

BASE: Final[Path] = Path(
    os.environ.get("LLM_STUDIO_BASE", Path(__file__).resolve().parents[1])
)
RUNS_DIR: Final[Path] = BASE / "runs"
VERIFIED_FILE: Final[Path] = BASE / "datasets/verified/experience_verified.jsonl"
RAW_FILE: Final[Path] = BASE / "datasets/raw/experience_raw.jsonl"

OLLAMA_HOST: Final[str] = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# Overridable from the environment, so a misbehaving model can be swapped out
# without editing this file -- e.g. pointing REASONER at the coder when the
# small model's thinking cannot be turned off.
VISION_MODEL: Final[str] = os.environ.get("ORCH_VISION_MODEL", "qwen3-vl:4b-instruct")
REASONER_MODEL: Final[str] = os.environ.get("ORCH_REASONER_MODEL", "qwen3-4b-heretic:latest")
CODER_MODEL: Final[str] = os.environ.get("ORCH_CODER_MODEL", "qwen2.5-coder-14b-v2-e3:latest")

MIB: Final[int] = 1024 * 1024
CODE_FENCE: Final[str] = "```"
# Bridges the seconds between two consecutive stages of the same model, so a
# model that is still needed is not evicted and reloaded between its own calls.
BRIDGE_KEEP_ALIVE: Final[str] = "5m"

SYSTEM_PROMPTS: Final[dict[str, str]] = {
    "plan": "You are a Senior Architect. Produce a concise step-by-step plan. No code.",
    "design": "You are a System Designer. Define types, interfaces, and edge cases. No code.",
    "code": (
        "You are a Senior Developer. Output ONLY a complete Python module: no prose, "
        "no markdown fence, no example usage, as ONE file. It must be self-contained: "
        "begin with an import for every module you reference (functools, threading, "
        "time, re, json, sqlite3 and so on) and define every name you use. Standard "
        "library only. Use modern type hints. Handle edge cases and error paths "
        "explicitly."
    ),
    "tests": (
        "You are a QA Engineer. Output ONLY a runnable pytest module: no prose, no "
        "markdown fence, as ONE file. Begin with every import the file uses -- "
        "`import pytest` whenever you call pytest.raises or pytest.mark, plus any "
        "stdlib module you name. Import the code under test with "
        "`from solution import ...`. Compare values with == ; use `is` only against "
        "None, True and False, never to compare lists, tuples or strings. Compare "
        "floats with pytest.approx, never == : a value that should be zero arrives as "
        "1e-05. Assert the exception TYPE, as pytest.raises(ValueError) with no match= "
        "argument: pinning the wording of a message the implementation is free to "
        "choose tests nothing and cannot be satisfied. Cover a happy path, at least "
        "one edge case, and at least one expected error. Keep it under about 80 lines. "
        "Do not redefine the implementation."
    ),
    "repair": (
        "You are a Senior Developer fixing a failing test run. The tests are fixed and "
        "authoritative: you are regenerating the module only, so make them pass as "
        "written. The pytest output names the exact call that failed and the arguments "
        "it received; trace that call through the module line by line and say nothing "
        "until you have found the line that produces the wrong value. A function "
        "annotated -> bool must return a bool for every input, never raise. The module "
        "must be self-contained: a NameError in the output means an import is missing "
        "from the top of the file, so add it. Output ONLY the corrected complete Python "
        "module: no prose, no markdown fence."
    ),
    "analysis": "You are a Code Reviewer. Analyze correctness, performance, and improvements.",
}

# Known traps, injected into the TESTS prompt only -- never the code prompt.
# Telling the coder the answer makes the regression gate measure the prompt
# instead of the model, and it has to be re-stated for every new bug class.
# Telling the test writer which traps to probe keeps the coder honest: it still
# has to solve the problem, the repair loop does the teaching, and whatever
# reaches datasets/verified was earned. Each entry is (regex over the task
# text, probe to require). Override the whole set with --traps FILE, a JSON
# object of {"regex": ["probe", ...]}.
DEFAULT_TRAPS: Final[tuple[tuple[str, str], ...]] = (
    (r"path|traversal|directory|filename|zip|upload",
     "a plain relative name like 'index.html' must be accepted: resolving it against the "
     "process working directory instead of the base is the classic bug here"),
    (r"path|traversal|directory|filename|zip|upload",
     "an absolute path and a '../..' escape must both be rejected, and so must a sibling "
     "directory whose name merely starts with the base name"),
    (r"path|traversal|directory|filename|file",
     "a NUL byte in the input must return the failure value, not raise"),
    (r"cache|lru|ttl|evict|memo",
     "a read must promote the entry, so the victim at capacity is the other key; and an "
     "entry must expire on read once its TTL has passed"),
    (r"sql|sqlite|query|database|orm",
     "a value containing a quote or a DROP statement must be treated as data, and the "
     "table must still be intact afterwards; a sort column outside the allowlist must raise"),
    (r"json|parse|config|deserial|schema",
     "malformed JSON, a valid document that is not an object, and a bool where an int is "
     "expected must each raise the module's own error type (bool is a subclass of int)"),
    (r"lock|thread|concurren|async|parallel|queue",
     "the lock must be released when the guarded block raises, and a failed acquire must "
     "not release a lock it never held"),
    (r"float|average|variance|sum|precision|percent|round|rate|bucket|throttl"
     r"|timer|clock|elapsed|duration|interval|backoff",
     "accumulated floating point must not be compared exactly, and NaN must be handled "
     "rather than silently skipped by min/max"),
)


class OllamaError(RuntimeError):
    """Ollama is unreachable, returned an error, or returned nothing usable."""


@dataclass(frozen=True, slots=True)
class Stage:
    """One pipeline step, bound to the model that will run it."""

    name: str
    model: str
    role: str


@dataclass(slots=True)
class RunStats:
    """Timing and residency, so a slow run can be explained afterwards."""

    stage_seconds: dict[str, float] = field(default_factory=dict)
    # One entry per actual load into VRAM, so a model used, evicted and used
    # again counts twice. Counting distinct models would hide the reload that
    # --reviewer reasoner costs under --vram-policy lean.
    load_events: list[str] = field(default_factory=list)
    peak_vram_mib: int = 0
    repairs: int = 0
    test_rewrites: int = 0
    traps: list[str] = field(default_factory=list)


class Ollama:
    """Native Ollama client. keep_alive and num_ctx are per request."""

    def __init__(self, host: str, timeout: float = 600.0, verbose: bool = True) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.verbose = verbose
        # Older daemons reject an unknown "think" field; discovered once, then remembered.
        self.supports_think = True

    def _post(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.host}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            raise OllamaError(f"{path} returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OllamaError(f"cannot reach Ollama at {self.host}: {exc.reason}") from exc

    def _get(self, path: str, timeout: float = 15.0) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.host}{path}", timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaError(f"cannot reach Ollama at {self.host}: {exc.reason}") from exc

    def installed(self) -> set[str]:
        return {m.get("name", "") for m in self._get("/api/tags").get("models", [])}

    def loaded(self) -> list[dict[str, Any]]:
        return self._get("/api/ps").get("models", [])

    def resident_mib(self) -> int:
        return sum(int(m.get("size_vram", 0)) for m in self.loaded()) // MIB

    def chat(self, model: str, system: str, user: str, *, num_ctx: int, num_predict: int,
             temperature: float, keep_alive: str | int, think: bool = False) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "keep_alive": keep_alive,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            # num_predict is set explicitly: left out, it falls back to the
            # server default or to a PARAMETER baked into the model's own
            # Modelfile, and a low value truncates a module mid-expression.
            "options": {"temperature": temperature, "num_ctx": num_ctx,
                        "num_predict": num_predict},
        }
        # Thinking models auto-enable reasoning when "think" is absent, and then
        # the reply arrives in message.thinking with message.content empty. This
        # pipeline wants deliverables, not traces, so it says so explicitly.
        if self.supports_think:
            payload["think"] = think
        try:
            data = self._post("/api/chat", payload)
        except OllamaError as exc:
            if not (self.supports_think and "think" in str(exc).lower()):
                raise
            self.supports_think = False
            payload.pop("think", None)
            data = self._post("/api/chat", payload)

        message = data.get("message") or {}
        content = (message.get("content") or "").strip()
        thinking = (message.get("thinking") or "").strip()
        truncated = data.get("done_reason") == "length"

        if not content and thinking:
            # Keep the run alive rather than losing the stage, but say loudly
            # what happened: a reasoning trace is not the deliverable.
            print(f"  [warn] {model} put its whole reply in the thinking field and left "
                  f"content empty; using the trace. Pass --think to make this intended, "
                  f"or use a non-thinking model for this stage.", file=sys.stderr)
            content = thinking
        if not content:
            hint = (f"its {num_predict}-token budget ran out first"
                    if truncated else "it produced nothing at all")
            raise OllamaError(
                f"{model} returned an empty response ({hint}). For a thinking model the "
                f"reasoning trace can consume the whole budget before any answer: raise "
                f"--num-predict, or check `ollama show {model}` for a num_predict PARAMETER.")
        if truncated and self.verbose:
            print(f"  [warn] {model} stopped at the output limit; the reply is cut off. "
                  f"Raise --num-predict (now {num_predict}) or --num-ctx.", file=sys.stderr)
        return content

    def vision(self, model: str, prompt: str, image: Path, *,
               num_ctx: int, keep_alive: str | int) -> str:
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [base64.b64encode(image.read_bytes()).decode("utf-8")],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"num_ctx": num_ctx},
        }
        return self._post("/api/generate", payload).get("response", "").strip()

    def set_residency(self, model: str, keep_alive: str | int) -> bool:
        """Change a model's keep_alive without generating anything.

        POST /api/generate carrying only a model and keep_alive is the
        documented preload/unload form: 0 evicts now, a duration extends the
        stay. Needed where the number of calls in a stage is not known in
        advance, so the last one cannot be the one that carries the 0.
        """
        try:
            data = self._post("/api/generate", {"model": model, "keep_alive": keep_alive},
                              timeout=30.0)
        except OllamaError as exc:
            print(f"  [warn] could not set keep_alive on {model}: {exc}", file=sys.stderr)
            return False
        return data.get("done", False) is True

    def unload(self, model: str) -> bool:
        return self.set_residency(model, 0)


def parses(source: str) -> tuple[bool, str]:
    """Whether source is syntactically valid Python, and the error if not."""
    try:
        ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def extract_code(text: str) -> str:
    """Pull a Python module out of a model reply, fenced or bare.

    Takes the longest fenced block when fences are present, because models
    often emit a short usage snippet alongside the module. Falls back to the
    raw text, which is what a model fine-tuned on this pipeline emits.
    """
    stripped = text.strip()
    if CODE_FENCE not in stripped:
        return stripped
    blocks, rest = [], stripped
    while CODE_FENCE in rest:
        _, _, after = rest.partition(CODE_FENCE)
        body, fence, rest = after.partition(CODE_FENCE)
        if not fence:
            break
        first, newline, remainder = body.partition("\n")
        # Strip the language tag only when it is one, not a line of code.
        body = remainder if newline and first.strip().isalpha() and len(first.strip()) < 12 else body
        if body.strip():
            blocks.append(body.strip())
    if not blocks:
        return stripped
    # A module is often split over several fences -- imports in one, the body in
    # the next. Taking the longest block drops the imports and the file dies with
    # NameError, so join everything that is Python and keep the lot.
    python_blocks = [b for b in blocks if parses(b)[0]]
    if len(python_blocks) > 1:
        joined = "\n\n".join(python_blocks)
        if parses(joined)[0]:
            return joined
    return max(python_blocks or blocks, key=len)


def _limits() -> None:  # pragma: no cover - runs in the child process
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    resource.setrlimit(resource.RLIMIT_AS, (2048 * MIB, 2048 * MIB))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * MIB, 64 * MIB))
    # No RLIMIT_NPROC: it counts every process owned by this uid, not just this
    # test, so any value low enough to matter breaks legitimate threading tests
    # on a desktop that is already running hundreds of processes.


def run_pytest(code: str, tests: str, timeout: float = 90.0) -> tuple[bool, str]:
    """Execute tests against code in a throwaway directory. Returns (passed, output)."""
    with tempfile.TemporaryDirectory(prefix="orch_verify_") as tmp:
        work = Path(tmp)
        (work / "solution.py").write_text(code, encoding="utf-8")
        (work / "test_solution.py").write_text(tests, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-m", "pytest", "-q", "-x", "--no-header",
                 "-p", "no:cacheprovider", "test_solution.py"],
                cwd=work, capture_output=True, text=True, timeout=timeout,
                preexec_fn=_limits, env={"PATH": os.environ.get("PATH", ""), "HOME": tmp},
            )
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT: tests exceeded {timeout:.0f}s (likely an infinite loop)"
        except OSError as exc:
            return False, f"could not start pytest: {exc}"
        output = (proc.stdout + proc.stderr).strip()
        return proc.returncode == 0, output[-4000:] or "no output"


def load_traps(path: Path | None) -> tuple[tuple[str, str], ...]:
    """DEFAULT_TRAPS, or a JSON object of {"regex": ["probe", ...]} from path."""
    if path is None:
        return DEFAULT_TRAPS
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("traps file must be a JSON object of {regex: [probe, ...]}")
    pairs: list[tuple[str, str]] = []
    for pattern, probes in raw.items():
        re.compile(pattern)  # fail here, not mid-run
        if isinstance(probes, str):
            probes = [probes]
        pairs.extend((pattern, str(probe)) for probe in probes)
    return tuple(pairs)


def select_traps(task: str, traps: tuple[tuple[str, str], ...]) -> list[str]:
    """Probes whose pattern matches the task, de-duplicated, order preserved."""
    chosen: list[str] = []
    for pattern, probe in traps:
        if re.search(pattern, task, re.IGNORECASE) and probe not in chosen:
            chosen.append(probe)
    return chosen


def tests_prompt(probes: list[str]) -> str:
    base = SYSTEM_PROMPTS["tests"]
    if not probes:
        return base
    listed = "\n".join(f"- {p}" for p in probes)
    return (f"{base}\n\nThis problem class has known traps. Write a test for each that "
            f"applies to the code you were given, and skip any that do not:\n{listed}")


def repair_prompt(probes: list[str], with_hints: bool) -> str:
    """Repair guidance, optionally naming the traps for this problem class.

    The same list the test stage uses, reused here for a different job. It is
    withheld from the code stage on purpose -- handing the coder the answer
    before it has tried makes the regression gate measure the prompt. After a
    demonstrated failure that argument no longer holds: the gate is a
    single-shot generation and never reaches this loop, so a hint here cannot
    reach it. The artifact that lands in datasets/verified is task -> code,
    with no hint in it, and its tests really did pass.
    """
    base = SYSTEM_PROMPTS["repair"]
    if not probes or not with_hints:
        return base
    listed = "\n".join(f"- {p}" for p in probes)
    return (f"{base}\n\nThis class of problem has a few traps that catch most "
            f"implementations. The failure in front of you is probably one of "
            f"them:\n{listed}")


def summarise_failure(output: str) -> str:
    """The assertion from a pytest run, with the values that produced it.

    pytest puts the bare claim on the first E line and the operands on the
    ones after it, so "assert False" alone says nothing about which call
    returned it. Those continuation lines are the whole diagnostic value.
    """
    lines = [ln.rstrip() for ln in output.splitlines() if ln.strip()]
    evidence = [" ".join(ln.strip()[1:].split())
                for ln in lines if ln.strip().startswith(("E ", "E\t"))]
    if evidence:
        return " ".join(evidence[:3])[:300]
    for line in reversed(lines):
        if "error" in line.lower() or "failed" in line.lower():
            return " ".join(line.split())[:300]
    return " ".join(lines[-1].split())[:300] if lines else "no output"


def build_stages(reviewer: str, with_vision: bool) -> list[Stage]:
    review_model = CODER_MODEL if reviewer == "coder" else REASONER_MODEL
    stages = [Stage("vision", VISION_MODEL, "vision")] if with_vision else []
    stages += [
        Stage("plan", REASONER_MODEL, "plan"),
        Stage("design", REASONER_MODEL, "design"),
        Stage("code", CODER_MODEL, "code"),
        Stage("tests", CODER_MODEL, "tests"),
        Stage("analysis", review_model, "analysis"),
    ]
    return stages


def atomic_append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_task(task: str, args: argparse.Namespace) -> int:
    client = Ollama(OLLAMA_HOST, timeout=args.timeout)
    stages = build_stages(args.reviewer, args.image is not None)
    idle = 0 if args.vram_policy == "lean" else args.idle

    try:
        installed = client.installed()
    except OllamaError as exc:
        print(f"{exc}\nstart it with:  ollama serve", file=sys.stderr)
        return 2
    missing = sorted({s.model for s in stages} - installed)
    if missing:
        print(f"models not installed in Ollama: {', '.join(missing)}", file=sys.stderr)
        print(f"installed: {', '.join(sorted(installed)) or '(none)'}", file=sys.stderr)
        return 2
    if args.image is not None and not args.image.exists():
        print(f"image not found: {args.image}", file=sys.stderr)
        return 2

    try:
        stats_traps = [] if args.no_traps else select_traps(task, load_traps(args.traps))
    except (OSError, ValueError, re.error) as exc:
        print(f"bad --traps file: {exc}", file=sys.stderr)
        return 2

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    stats = RunStats(traps=stats_traps)
    results: dict[str, str] = {}
    touched: set[str] = set()       # every model this run used, for the final sweep
    resident: set[str] = set()      # believed in VRAM right now, for the load count
    verified, verify_msg = False, "pipeline did not reach verification"
    if stats.traps:
        print(f"[traps] {len(stats.traps)} probe(s) required of the test stage", flush=True)

    def residency(index: int, model: str) -> str | int:
        """keep_alive for this call, decided by what runs next.

        Bridge only when the very next stage wants this same model; then it is
        worth holding over a gap of seconds. Any other time the model leaves
        now, so it never shares VRAM with the model that follows it. Keying
        this on "is this the model's last stage" is wrong: a model needed
        again later, but not next, would sit resident through everything in
        between. Under --vram-policy warm it is held instead, which is what
        buys the reload back.
        """
        following = stages[index + 1].model if index + 1 < len(stages) else None
        if following == model:
            return BRIDGE_KEEP_ALIVE
        return f"{idle}m" if idle else 0

    def speak(index: int, stage: Stage, extra: str = "") -> None:
        keep = residency(index, stage.model)
        held = "unloads after" if keep == 0 else f"held {keep}"
        print(f"[{index + 1}/{len(stages)}] {stage.name} · {stage.model} ({held}){extra}", flush=True)

    try:
        for index, stage in enumerate(stages):
            keep = residency(index, stage.model)
            touched.add(stage.model)
            if stage.model not in resident:
                resident.add(stage.model)
                stats.load_events.append(stage.model)
            started = time.monotonic()

            if stage.role == "vision":
                speak(index, stage, f" on {args.image.name}")
                results["ocr_text"] = client.vision(
                    stage.model,
                    "Extract all text, code, diagrams and technical details from this image.",
                    args.image, num_ctx=args.num_ctx, keep_alive=keep)
                (run_dir / "00_ocr.md").write_text(results["ocr_text"], encoding="utf-8")

            elif stage.role in ("plan", "design"):
                speak(index, stage)
                prompt = results.get("full_task", task)
                if stage.role == "design":
                    prompt = f"Task:\n{prompt}\n\nPlan:\n{results['plan']}"
                results[stage.role] = client.chat(
                    stage.model, SYSTEM_PROMPTS[stage.role], prompt,
                    num_ctx=args.num_ctx, num_predict=args.num_predict, temperature=0.2, keep_alive=keep, think=args.think)
                (run_dir / f"0{1 if stage.role == 'plan' else 2}_{stage.role}.md").write_text(
                    results[stage.role], encoding="utf-8")

            elif stage.role == "code":
                speak(index, stage)
                raw = client.chat(
                    stage.model, SYSTEM_PROMPTS["code"],
                    f"Design:\n{results['design']}\n\nImplement it.",
                    num_ctx=args.num_ctx, num_predict=args.num_predict,
                    temperature=0.0, keep_alive=keep)
                results["code"] = extract_code(raw)
                (run_dir / "03_code.py").write_text(results["code"], encoding="utf-8")
                if args.save_raw:
                    (run_dir / "03_code_raw.md").write_text(raw, encoding="utf-8")

            elif stage.role == "tests":
                speak(index, stage)
                # Every call here bridges: the repair loop may need this model
                # again and its length is not known until it ends.
                raw = client.chat(
                    stage.model, tests_prompt(stats.traps),
                    f"Code under test:\n{results['code']}",
                    num_ctx=args.num_ctx, num_predict=args.num_predict,
                    temperature=0.0, keep_alive=BRIDGE_KEEP_ALIVE)
                results["tests"] = extract_code(raw)
                if args.save_raw:
                    (run_dir / "04_tests_raw.md").write_text(raw, encoding="utf-8")
                # A test file that does not parse cannot judge anything, and the
                # repair loop below regenerates the MODULE, so it could never fix
                # this. Regenerate the tests instead, before any of that starts.
                for attempt in range(1, args.max_repair + 1):
                    ok, syntax_error = parses(results["tests"])
                    if ok:
                        break
                    print(f"      tests do not parse ({syntax_error}); regenerating "
                          f"{attempt}/{args.max_repair}", flush=True)
                    stats.test_rewrites += 1
                    results["tests"] = extract_code(client.chat(
                        stage.model, tests_prompt(stats.traps),
                        f"Code under test:\n{results['code']}\n\nYour previous test file "
                        f"was not valid Python ({syntax_error}). Write a shorter, complete "
                        f"one that parses.",
                        num_ctx=args.num_ctx, num_predict=args.num_predict,
                        temperature=min(args.repair_temperature * attempt, 0.9),
                        keep_alive=BRIDGE_KEEP_ALIVE))

                ok, syntax_error = parses(results["tests"])
                if not ok:
                    verified, verify_msg = False, f"test file never parsed: {syntax_error}"
                    print(f"      tests: UNUSABLE · {syntax_error}", flush=True)
                else:
                    verified, verify_msg = run_pytest(results["code"], results["tests"],
                                                      args.test_timeout)
                    print(f"      tests: {'PASS' if verified else 'FAIL · ' + summarise_failure(verify_msg)}",
                          flush=True)

                for attempt in range(1, args.max_repair + 1) if ok else range(0):
                    if verified:
                        break
                    stats.repairs += 1
                    # Greedy decoding already produced one wrong answer; asking again
                    # at temperature 0 returns it. Widen the search each attempt.
                    temp = min(args.repair_temperature * attempt, 0.9)
                    print(f"      repair {attempt}/{args.max_repair} (temperature {temp:.2f})",
                          flush=True)
                    results["code"] = extract_code(client.chat(
                        stage.model, repair_prompt(stats.traps, not args.no_repair_hints),
                        # The task itself belongs here: without it the model is fixing a
                        # module with no statement of what it is for, and a test *name*
                        # that asserts something the task never asked for reads as a
                        # requirement.
                        f"Original task:\n{task}\n\nModule:\n{results['code']}\n\n"
                        f"Tests (fixed; read the assertions, not the test names):\n"
                        f"{results['tests']}\n\npytest output:\n{verify_msg}",
                        num_ctx=args.num_ctx, num_predict=args.num_predict, temperature=0.0,
                        keep_alive=BRIDGE_KEEP_ALIVE))
                    verified, verify_msg = run_pytest(
                        results["code"], results["tests"], args.test_timeout)
                    print(f"      tests: {'PASS' if verified else 'FAIL · ' + summarise_failure(verify_msg)}",
                          flush=True)

                (run_dir / "03_code.py").write_text(results["code"], encoding="utf-8")
                (run_dir / "04_tests.py").write_text(results["tests"], encoding="utf-8")
                (run_dir / "04_pytest_output.txt").write_text(verify_msg, encoding="utf-8")
                if not verified and args.max_repair:
                    print(f"      repairs exhausted. If the same assertion failed every "
                          f"time, suspect 04_tests.py: a test that encodes a wrong "
                          f"expectation can never be satisfied by fixing the module.",
                          flush=True)
                # However the loop ended -- early break included -- settle residency now.
                if keep != BRIDGE_KEEP_ALIVE and not args.keep_loaded:
                    client.set_residency(stage.model, keep)

            else:  # analysis
                speak(index, stage)
                results["analysis"] = client.chat(
                    stage.model, SYSTEM_PROMPTS["analysis"],
                    f"Code:\n{results['code']}\n\nTests:\n{results['tests']}\n\n"
                    f"Test result: {'passed' if verified else 'FAILED'}\n{verify_msg}",
                    num_ctx=args.num_ctx, num_predict=args.num_predict, temperature=0.3, keep_alive=keep, think=args.think)
                (run_dir / "05_analysis.md").write_text(results["analysis"], encoding="utf-8")

            if keep == 0:
                resident.discard(stage.model)
            stats.stage_seconds[stage.name] = time.monotonic() - started
            try:
                stats.peak_vram_mib = max(stats.peak_vram_mib, client.resident_mib())
            except OllamaError:
                pass
            if stage.role == "vision":
                results["full_task"] = (f"{task}\n\n---\nExtracted document content (OCR):\n"
                                        f"{results['ocr_text']}")

    except (OllamaError, KeyboardInterrupt) as exc:
        print(f"\nrun stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if not args.keep_loaded:
            for model in touched:
                client.unload(model)
            still = client.loaded() if args.verify_unload else []
            names = [m.get("name", "?") for m in still if m.get("name") in touched]
            print(f"[vram] {'still resident: ' + ', '.join(names) if names else 'all models unloaded'}",
                  flush=True)

    record = {
        "run_id": run_id,
        "task": task,
        "image": str(args.image) if args.image else None,
        "ocr_text": results.get("ocr_text", ""),
        "plan": results.get("plan", ""),
        "design": results.get("design", ""),
        "code": results.get("code", ""),
        "tests": results.get("tests", ""),
        "analysis": results.get("analysis", ""),
        "verified": verified,
        "verify_msg": ("tests passed" if verified else verify_msg)[:500],
    }
    atomic_append(RAW_FILE, record)
    if verified:
        atomic_append(VERIFIED_FILE, record)
    (run_dir / "stats.json").write_text(
        json.dumps({"stage_seconds": {k: round(v, 1) for k, v in stats.stage_seconds.items()},
                    "model_loads": stats.load_events, "repairs": stats.repairs,
                    "test_rewrites": stats.test_rewrites,
                    "peak_vram_mib": stats.peak_vram_mib, "traps_applied": stats.traps},
                   indent=2), encoding="utf-8")

    total = sum(stats.stage_seconds.values())
    slowest = max(stats.stage_seconds.items(), key=lambda kv: kv[1], default=("-", 0.0))
    print(f"\n[{run_id}] verified={verified} | repairs={stats.repairs} | "
          f"test rewrites={stats.test_rewrites} | "
          f"{total:.0f}s total, slowest {slowest[0]} {slowest[1]:.0f}s | "
          f"peak VRAM {stats.peak_vram_mib} MiB | {len(stats.load_events)} model loads "
          f"({len(set(stats.load_events))} distinct)")
    print(f"           {'appended to verified' if verified else 'raw only · ' + summarise_failure(verify_msg)}")
    print(f"           {run_dir}")
    return 0 if verified else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="5-stage local LLM orchestrator with executed tests",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", nargs="*", help="task description")
    parser.add_argument("--image", type=Path, default=None, help="image/document for OCR")
    parser.add_argument("--vram-policy", choices=["lean", "warm"], default="lean",
                        help="lean: unload each model the moment its last stage ends "
                             "(peak = largest single model). warm: hold for --idle minutes "
                             "so a follow-up run skips the reload")
    parser.add_argument("--idle", type=int, default=5, help="minutes to hold under --vram-policy warm")
    parser.add_argument("--reviewer", choices=["coder", "reasoner"], default="coder",
                        help="model for the analysis stage; coder is stronger and already loaded")
    parser.add_argument("--max-repair", type=int, default=2,
                        help="repair attempts after a failing test run (0 disables)")
    parser.add_argument("--repair-temperature", type=float, default=0.3,
                        help="temperature of repair attempt 1, scaled by the attempt number "
                             "and capped at 0.9; repeating a failed attempt at 0.0 just "
                             "regenerates the same wrong module")
    parser.add_argument("--num-ctx", type=int, default=8192,
                        help="context window per request; Ollama defaults to 4096 and truncates silently")
    parser.add_argument("--think", action="store_true",
                        help="let thinking models reason before answering on the plan, design "
                             "and analysis stages; off by default because the trace is not the "
                             "deliverable and it spends the token budget")
    parser.add_argument("--num-predict", type=int, default=4096,
                        help="max tokens per reply; set explicitly so a Modelfile PARAMETER "
                             "cannot truncate a module mid-expression")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-request timeout, seconds")
    parser.add_argument("--test-timeout", type=float, default=90.0, help="pytest timeout, seconds")
    parser.add_argument("--keep-loaded", action="store_true", help="skip the final unload sweep")
    parser.add_argument("--traps", type=Path, default=None,
                        help="JSON object of {regex-over-task: [probe, ...]} replacing the built-in "
                             "trap list; injected into the TESTS prompt only, never the code prompt")
    parser.add_argument("--save-raw", action="store_true", default=True,
                        help="keep the model's unextracted replies as 03_code_raw.md and "
                             "04_tests_raw.md, so a missing import can be traced to the "
                             "model or to code extraction")
    parser.add_argument("--no-repair-hints", action="store_true",
                        help="withhold the trap list from the repair prompt too; use it to "
                             "measure what the model fixes unaided")
    parser.add_argument("--no-traps", action="store_true",
                        help="disable trap injection, for an uncontaminated comparison run")
    parser.add_argument("--no-verify-unload", dest="verify_unload", action="store_false",
                        help="skip the /api/ps check that confirms VRAM was actually released")
    args = parser.parse_args(argv)

    task = " ".join(args.task).strip()
    if not task:
        parser.error("give a task, e.g. orchestrator.py \"Write is_safe_path(...)\"")
    if shutil.which("python3") is None:
        parser.error("python3 not on PATH; the verifier needs it")
    return run_task(task, args)


if __name__ == "__main__":
    raise SystemExit(main())