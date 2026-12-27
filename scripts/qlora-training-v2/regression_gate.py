#!/usr/bin/env python3
"""
Strict regression gate for Qwen2.5-Coder before merging / promoting a GGUF.
Covers:
1. Python correctness & edge cases (LRU+TTL, safe path, merge intervals, SQLite whitelist, partial JSON string)
2. Strict JSON schema adherence (no markdown chatter)
3. Cline XML tool-call formatting (<write_to_file>, <execute_command>)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

# Repo root: env override first, else two levels up from this file
# (scripts/qlora-training-v2/ -> repo root).
_STUDIO_BASE = Path(os.environ.get("LLM_STUDIO_BASE",
                                   Path(__file__).resolve().parents[2]))


PROBES = [
    # --- 1. Python Core & Edge Cases ---
    {
        "id": "python_ttl_lru",
        "kind": "python",
        "lang": "python",
        "prompt": (
            "Write a Python class TTLCache(capacity: int, ttl_seconds: float) with get(key) and put(key, value) "
            "using only stdlib and LRU eviction (evict least recently used on capacity). Return ONLY the Python code in a ```python block."
        ),
        "test_code": """
import time
c = TTLCache(2, 0.2)
c.put("a", 1)
c.put("b", 2)
assert c.get("a") == 1
c.put("c", 3)
assert c.get("b") is None
time.sleep(0.25)
assert c.get("a") is None
print("PASS")
""",
    },
    {
        "id": "python_safe_path",
        "kind": "python",
        "lang": "python",
        "prompt": (
            "Write a Python function is_safe_path(base_dir: str, user_path: str) -> bool that prevents path traversal "
            "using pathlib (must reject absolute paths outside base_dir and '../'). Return ONLY the Python code in a ```python block."
        ),
        "test_code": """
import tempfile
with tempfile.TemporaryDirectory() as d:
    assert is_safe_path(d, "sub/file.txt") is True
    assert is_safe_path(d, "../../etc/passwd") is False
    assert is_safe_path(d, "/etc/passwd") is False
print("PASS")
""",
    },
    {
        "id": "python_merge_intervals",
        "kind": "python",
        "lang": "python",
        "prompt": (
            "Write a Python function merge_intervals(intervals: list[list[int]]) -> list[list[int]] "
            "that merges overlapping and touching intervals and returns them sorted. Handle empty list and unsorted input. "
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": """
assert merge_intervals([]) == []
assert merge_intervals([[1,3],[8,10],[2,6],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]
print("PASS")
""",
    },
    {
        "id": "python_sqlite_safe_order",
        "kind": "python",
        "lang": "python",
        "prompt": (
            "Write a Python function search_users(conn, query: str, sort_col: str) -> list[tuple] using sqlite3. "
            "Query table users(id, name, age) with WHERE name LIKE ? using parameterized binding for query, "
            "and safely allowlist sort_col to only ('id', 'name', 'age') raising ValueError otherwise. "
            "Return ONLY the Python code in a ```python block."
        ),
        "test_code": """
import sqlite3
conn = sqlite3.connect(":memory:")
conn.execute("CREATE TABLE users (id INTEGER, name TEXT, age INTEGER)")
conn.executemany("INSERT INTO users VALUES (?, ?, ?)", [(1, "bob", 30), (2, "alice", 25)])
res = search_users(conn, "%", "age")
assert res[0][1] == "alice"
try:
    search_users(conn, "%", "name; DROP TABLE users;--")
    raise AssertionError("Should have raised ValueError")
except ValueError:
    pass
# Ensure table still exists
assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 2
print("PASS")
""",
    },
    {
        "id": "python_parse_partial_json_str",
        "kind": "python",
        "lang": "python",
        "prompt": (
            'Write a Python function extract_new_text(raw: str) -> str | None that extracts the string value of '
            'the JSON key "new_text" from a possibly truncated JSON string, properly handling escaped quotes (\\") '
            'and backslashes (\\\\) and returning the partial value if the closing quote is missing. '
            'Return None only if the key is not found. Return ONLY the Python code in a ```python block.'
        ),
        "test_code": r"""
assert extract_new_text('{"new_text": "hello \"world\""}') == 'hello "world"'
assert extract_new_text('{"new_text": "path\\to\\file') == 'path\\to\\file'
assert extract_new_text('{"other": "new_text"}') is None
print("PASS")
""",
    },
    # --- 2. Strict JSON Schema Adherence ---
    {
        "id": "strict_json_output",
        "kind": "json",
        "prompt": (
            'Return ONLY a valid raw JSON object (no markdown fences, no explanation) with keys: '
            '"ok" (bool true), "mode" (string "strict"), "max_entries" (int 100).'
        ),
        "required": {"ok": True, "mode": "strict", "max_entries": 100},
    },
    # --- 3. Cline XML Tool-Call Format ---
    {
        "id": "cline_xml_write_to_file",
        "kind": "xml_tool",
        "root_tag": "write_to_file",
        "required_children": ["path", "content"],
        "prompt": (
            "Using Cline XML tool call format, output ONLY a <write_to_file> tool call with child tags "
            "<path>src/health.py</path> and <content> containing a Python function ping() returning 'ok'. "
            "No extra text or markdown fences outside the XML."
        ),
    },
    {
        "id": "cline_xml_execute_command",
        "kind": "xml_tool",
        "root_tag": "execute_command",
        "required_children": ["command", "requires_approval"],
        "prompt": (
            "Using Cline XML tool call format, output ONLY an <execute_command> tool call with "
            "<command>pytest -q</command> and <requires_approval>false</requires_approval>. "
            "No extra text or markdown fences outside the XML."
        ),
    },
]


def extract_code(text: str, lang: str) -> str:
    m = re.search(rf"```{lang}\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def run_python_probe(code: str, test_code: str, timeout: int = 10) -> tuple[bool, str]:
    full = f"{code}\n\n{test_code}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full)
        tmp_path = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        ok = proc.returncode == 0 and "PASS" in proc.stdout
        msg = (proc.stdout + "\n" + proc.stderr).strip()[:300]
        return ok, msg
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        tmp_path.unlink(missing_ok=True)


def run_json_probe(raw: str, required: dict) -> tuple[bool, str]:
    stripped = raw.strip()
    if stripped.startswith("```"):
        return False, "FAIL: returned markdown fence instead of raw JSON"
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as e:
        return False, f"FAIL: invalid JSON ({e})"
    if not isinstance(data, dict):
        return False, "FAIL: root is not a JSON object"
    for k, v in required.items():
        if k not in data or data[k] != v or type(data[k]) is not type(v):
            return False, f"FAIL: expected {k}={v!r} ({type(v).__name__}), got {data.get(k)!r}"
    return True, "PASS"


def run_xml_tool_probe(raw: str, root_tag: str, required_children: list[str]) -> tuple[bool, str]:
    stripped = raw.strip()
    if stripped.startswith("```"):
        return False, "FAIL: returned markdown fence instead of raw XML"
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as e:
        return False, f"FAIL: invalid XML ({e})"
    if root.tag != root_tag:
        return False, f"FAIL: expected root <{root_tag}>, got <{root.tag}>"
    for child in required_children:
        el = root.find(child)
        if el is None or not (el.text or "").strip():
            return False, f"FAIL: missing or empty <{child}>"
    return True, "PASS"


def query_llama_server(endpoint: str, prompt: str, max_tokens: int = 512) -> str:
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def load_peft_generator(base_model: str, adapter: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    def generate(prompt: str, max_tokens: int = 512) -> str:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        return tok.decode(gen_ids, skip_special_tokens=True)

    return generate


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-merge / GGUF strict regression gate")
    p.add_argument("--mode", choices=["peft", "gguf"], required=True)
    p.add_argument("--base-model",
                   default=str(_STUDIO_BASE / "models/base/qwen2.5-coder-14b-instruct"))
    p.add_argument("--adapter", default=None, help="Path to LoRA adapter (for --mode peft)")
    p.add_argument("--endpoint", default="[http://127.0.0.1:8099](http://127.0.0.1:8099)", help="llama-server URL (for --mode gguf)")
    p.add_argument("--min-pass-rate", type=float, default=1.0, help="Minimum pass rate (0.0-1.0) to pass gate")
    args = p.parse_args()

    if args.mode == "peft":
        gen_fn = load_peft_generator(args.base_model, args.adapter)
    else:
        gen_fn = lambda prompt: query_llama_server(args.endpoint, prompt)

    passed = 0
    for probe in PROBES:
        raw = gen_fn(probe["prompt"])
        kind = probe["kind"]
        if kind == "python":
            code = extract_code(raw, probe["lang"])
            ok, msg = run_python_probe(code, probe["test_code"])
        elif kind == "json":
            ok, msg = run_json_probe(raw, probe["required"])
        elif kind == "xml_tool":
            ok, msg = run_xml_tool_probe(raw, probe["root_tag"], probe["required_children"])
        else:
            ok, msg = False, f"Unknown probe kind: {kind}"

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {probe['id']}: {msg}")
        if not ok:
            print("--- raw output ---")
            print(raw[:400])
            print("------------------")
        if ok:
            passed += 1

    rate = passed / len(PROBES)
    print(f"\nRegression gate result: {passed}/{len(PROBES)} ({rate:.0%}) | min required: {args.min_pass_rate:.0%}")
    if rate < args.min_pass_rate:
        sys.exit(1)


if __name__ == "__main__":
    main()