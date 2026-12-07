"""
HumanEval Python Code Generation Task (Loading & Sandboxed pass@1 Scoring).
"""

import ast
import concurrent.futures
import json
import os
import re
import subprocess
import sys


_RUNNER_SCRIPT = """
import contextlib, io, json, sys
payload = json.loads(sys.stdin.read())
buf = io.StringIO()
try:
    ns = {}
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(payload["code"], ns)
        exec(payload["test_code"], ns)
        ns["check"](ns[payload["entry_point"]])
    status = "pass"
except SyntaxError:
    status = "syntax_error"
except AssertionError:
    status = "assertion_error"
except Exception:
    status = "runtime_error"
sys.stdout.write(status)
"""


def load_samples(limit: int | None = None, seed: int = 42) -> list[dict]:
    """Loads HumanEval test problems."""
    from datasets import load_dataset

    del seed  # HumanEval uses fixed sequential ordering
    try:
        ds = load_dataset("openai/openai_humaneval", split="test")
    except Exception:
        ds = load_dataset("openai_humaneval", split="test")

    max_n = min(limit, len(ds)) if limit else len(ds)
    return [
        {
            "id": ds[idx]["task_id"],
            "prompt": (
                "Complete the following Python function. "
                "Output only valid Python code without extra explanation.\n\n"
                f"{ds[idx]['prompt']}"
            ),
            "raw_prompt": ds[idx]["prompt"],
            "ground_truth": ds[idx]["test"],
            "entry_point": ds[idx]["entry_point"],
        }
        for idx in range(max_n)
    ]


def _extract_python_code(prediction: str, raw_prompt: str) -> str:
    """Extracts Python code block and ensures the function signature is present."""
    code_match = re.search(r"```(?:python)?\n(.*?)```", prediction, re.DOTALL)
    code = code_match.group(1) if code_match else prediction
    if raw_prompt and raw_prompt.strip().splitlines()[-1] not in code:
        code = f"{raw_prompt}\n{code}"
    return code


def _evaluate_sample(
    code: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 5.0,
    skip_syntax_check: bool = False,
) -> str:
    """Runs syntax check and unit tests in an isolated subprocess with a hard timeout."""
    if not skip_syntax_check:
        try:
            ast.parse(code)
        except SyntaxError:
            return "syntax_error"

    payload = json.dumps({"code": code, "test_code": test_code, "entry_point": entry_point})
    try:
        res = subprocess.run(
            [sys.executable, "-c", _RUNNER_SCRIPT],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return "timeout"

    status = res.stdout.strip()
    if status in {"pass", "syntax_error", "assertion_error", "runtime_error"}:
        return status
    return "runtime_error"


def analyze_records(records: list[dict]) -> dict:
    """Categorizes HumanEval predictions into pass and execution failure modes in parallel."""
    counts = {
        "pass": 0,
        "assertion_error": 0,
        "runtime_error": 0,
        "syntax_error": 0,
        "timeout": 0,
    }
    pending: list[tuple[str, str, str]] = []
    for r in records:
        code = _extract_python_code(r.get("prediction") or "", r.get("raw_prompt") or "")
        try:
            ast.parse(code)
            pending.append((code, r["ground_truth"], r["entry_point"]))
        except SyntaxError:
            counts["syntax_error"] += 1

    if pending:
        max_workers = min(4, os.cpu_count() or 2, len(pending))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_evaluate_sample, code, gt, ep, 5.0, True) for code, gt, ep in pending]
            for fut in concurrent.futures.as_completed(futures):
                status = fut.result()
                counts[status] = counts.get(status, 0) + 1

    total = max(len(records), 1)
    rates = {k: round(v / total, 4) for k, v in counts.items()}
    return {"total": len(records), "counts": counts, "rates": rates}


def score_records(records: list[dict]) -> dict:
    """Computes pass@1 and failure mode breakdown over HumanEval records."""
    analysis = analyze_records(records)
    rates = analysis["rates"]
    return {
        "primary_metric": "pass_at_1",
        "primary_value": rates["pass"],
        "secondary_metrics": {
            "assertion_error_rate": rates["assertion_error"],
            "runtime_error_rate": rates["runtime_error"],
            "syntax_error_rate": rates["syntax_error"],
            "timeout_rate": rates["timeout"],
        },
    }

