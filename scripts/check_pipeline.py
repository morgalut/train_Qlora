#!/usr/bin/env python3
"""Run the orchestrator over a batch of tasks and report the verified rate.

Answers the question a single failing task cannot: is the pipeline sound and
this one task simply out of the model's reach, or is something systematically
wrong? Tuning prompts on one task is how you end up overfitting the pipeline
to it.

    python3 check_pipeline.py                       # built-in 10-task set
    python3 check_pipeline.py --tasks my_tasks.txt  # one task per line
    python3 check_pipeline.py --max-repair 4        # unknown flags go to orchestrator.py
    python3 check_pipeline.py -- --no-repair-hints  # the explicit form also works

The tasks that fail are the output that matters: they are the topics your next
replay examples should cover.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Final

ORCHESTRATOR: Final[Path] = Path(__file__).resolve().parent / "orchestrator.py"

# Spread across the trap classes, so a systematic failure shows as a cluster.
DEFAULT_TASKS: Final[tuple[str, ...]] = (
    "Write a Python function is_safe_path(base_dir: str, user_path: str) -> bool using pathlib.",
    "Write a TTLCache class with capacity, per-entry TTL and LRU eviction, standard library only.",
    "Write a function that queries an sqlite3 table with bound parameters and a validated ORDER BY column.",
    "Write load_config(payload) that parses a JSON config and raises one clear error type on bad input.",
    "Write a thread-safe counter and a context manager that releases its lock even when the body raises.",
    "Write a function that computes a running mean and variance over a stream of floats without precision loss.",
    "Write a token bucket rate limiter with a monotonic clock, standard library only.",
    "Write a function that parses an HTTP Range header and returns the resolved byte interval.",
    "Write a retry decorator with exponential backoff, jitter and a maximum elapsed time.",
    "Write a function that merges overlapping intervals and returns them sorted.",
)

SUMMARY = re.compile(r"verified=(True|False) \| repairs=(\d+) \|.*?(\d+)s total.*?"
                     r"peak VRAM (\d+) MiB \| (\d+) model loads")
RUNDIR = re.compile(r"^\s+(/\S*/runs/\d{8}_\d{6})\s*$", re.MULTILINE)


def run_one(task: str, extra: list[str], timeout: float) -> dict[str, object]:
    started = time.monotonic()
    try:
        proc = subprocess.run([sys.executable, str(ORCHESTRATOR), *extra, task],
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": timeout}
    out = proc.stdout + proc.stderr
    status = {0: "verified", 3: "unverified", 2: "preflight", 1: "aborted"}.get(
        proc.returncode, f"exit {proc.returncode}")
    row: dict[str, object] = {"status": status, "seconds": round(time.monotonic() - started, 1)}

    if (m := SUMMARY.search(out)):
        row |= {"repairs": int(m.group(2)), "peak_mib": int(m.group(4)),
                "loads": int(m.group(5))}
    if (d := RUNDIR.search(out)):
        row["run_dir"] = d.group(1)
        stats = Path(d.group(1)) / "stats.json"
        if stats.is_file():
            try:
                row["traps"] = len(json.loads(stats.read_text()).get("traps_applied", []))
            except (OSError, ValueError):
                pass
    # Keep the first line that explains a non-verified outcome.
    for line in out.splitlines():
        if "raw only ·" in line:
            row["reason"] = line.split("raw only ·", 1)[1].strip()[:110]
            break
        if line.startswith("run stopped:") or "returned an empty response" in line:
            row["reason"] = line.strip()[:110]
            break
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, help="file with one task per line")
    parser.add_argument("-n", type=int, help="run only the first N tasks")
    parser.add_argument("--repeat", type=int, default=1,
                        help="run each task this many times. Generation is stochastic, so a "
                             "single pass over a handful of tasks cannot separate a real "
                             "change from run-to-run variance")
    parser.add_argument("--timeout", type=float, default=900.0, help="per-task timeout, seconds")
    parser.add_argument("--out", type=Path, help="write the table as JSON here")
    # No positional: with one declared, "--max-repair 4" splits, the bare 4 lands
    # in the positional and the flag in `unknown`, and they come back reordered.
    # parse_known_args alone keeps a pass-through flag next to its value.
    args, passthrough = parser.parse_known_args(argv)
    args.rest = passthrough

    if not ORCHESTRATOR.is_file():
        print(f"orchestrator.py not found next to this script ({ORCHESTRATOR})", file=sys.stderr)
        return 2
    tasks = list(DEFAULT_TASKS)
    if args.tasks:
        tasks = [ln.strip() for ln in args.tasks.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
    if args.n:
        tasks = tasks[:args.n]
    extra = [a for a in args.rest if a != "--"]

    total_runs = len(tasks) * args.repeat
    print(f"{len(tasks)} tasks × {args.repeat} = {total_runs} runs · "
          f"orchestrator args: {' '.join(extra) or '(defaults)'}\n")
    rows = []
    for index, task in enumerate(tasks, 1):
        label = task[:58] + ("…" if len(task) > 58 else "")
        print(f"[{index}/{len(tasks)}] {label}", flush=True)
        passes = 0
        for attempt in range(1, args.repeat + 1):
            row = run_one(task, extra, args.timeout) | {"task": task, "attempt": attempt}
            rows.append(row)
            passes += row["status"] == "verified"
            prefix = f"   run {attempt}: " if args.repeat > 1 else "         "
            detail = f"repairs={row.get('repairs', '-')}  {row['seconds']}s"
            print(f"{prefix}{str(row['status']).upper():<11}{detail}"
                  f"{'  ' + str(row['reason']) if row.get('reason') else ''}", flush=True)
        if args.repeat > 1:
            print(f"         -> {passes}/{args.repeat} verified", flush=True)
        print(flush=True)

    verified = [r for r in rows if r["status"] == "verified"]
    rate = len(verified) / len(rows) if rows else 0.0
    repairs = [r["repairs"] for r in rows if isinstance(r.get("repairs"), int)]
    peaks = [r["peak_mib"] for r in rows if isinstance(r.get("peak_mib"), int)]

    print("=" * 72)
    if args.repeat > 1:
        print("per task:")
        for task in tasks:
            got = [r for r in rows if r["task"] == task]
            k = sum(1 for r in got if r["status"] == "verified")
            flag = "  stable" if k in (0, len(got)) else "  FLAKY"
            print(f"  {k}/{len(got)}{flag:<9} {task[:56]}")
        print()
    print(f"verified {len(verified)}/{len(rows)}  ({rate:.0%})"
          f"{'   first-try ' + str(sum(1 for r in verified if r.get('repairs') == 0)) if verified else ''}"
          f"{'   repaired ' + str(sum(1 for r in verified if r.get('repairs', 0) > 0)) if verified else ''}")
    if repairs:
        print(f"repair attempts: {sum(repairs)} across {len(repairs)} runs")
    if peaks:
        print(f"peak VRAM: max {max(peaks)} MiB")
    failed = [r for r in rows if r["status"] != "verified"]
    if failed:
        print(f"\nnot verified ({len(failed)}) -- these are your next replay topics:")
        for r in failed:
            print(f"  · {str(r['task'])[:66]}")
            print(f"      {r['status']}: {r.get('reason', 'no reason captured')}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.out}")

    # A sound pipeline is the claim being tested; 0 verified means look at the
    # pipeline, not at the tasks.
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())