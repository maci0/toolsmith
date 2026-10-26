"""HumanEval pass@1, comparing models (base 0.8B vs tuned vs higher-param Qwen3.5).

Purpose: two questions.
  1. Did tool-calling SFT damage base coding? (tuned vs base, direct mode)
  2. Where does the tiny tuned model land vs bigger Qwen3.5 bases? (ceiling ref)

Generated code is executed in a subprocess with a timeout (standard HumanEval
harness approach). Untrusted-code caveat applies; run on a throwaway box/container.

  python -m toolsmith.eval_humaneval --models Qwen/Qwen3.5-0.8B outputs/sft Qwen/Qwen3.5-4B --limit 40
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

from . import config

_CODE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def extract_code(text: str, prompt: str) -> str:
    """Pull a code body from the model output; fall back to raw text."""
    m = _CODE_RE.search(text)
    code = m.group(1) if m else text
    return code


def run_one(full_code: str, test: str, entry_point: str, timeout: int = 8) -> bool:
    prog = f"{full_code}\n\n{test}\n\ncheck({entry_point})\n"
    src = config.SANDBOX_SPOOL / "he_check.py"
    src.write_text(prog)
    try:
        r = subprocess.run([sys.executable, str(src)], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def evaluate(model_dir: str, limit: int | None) -> dict:
    from datasets import load_dataset

    from .eval import _gen, _load

    ds = load_dataset("openai_humaneval", split="test")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    model, tok = _load(model_dir)
    passed = 0
    for row in ds:
        msgs = [{"role": "user", "content":
                 "Complete this Python function. Return ONLY the full function in a "
                 f"```python code block.\n\n{row['prompt']}"}]
        out = _gen(model, tok, msgs, tools=None, max_new=400)
        code = extract_code(out, row["prompt"])
        # ensure the entry point / signature is present; if model returned only a
        # body, prepend the given prompt (signature + docstring)
        full = code if f"def {row['entry_point']}" in code else row["prompt"] + "\n" + code
        if run_one(full, row["test"], row["entry_point"]):
            passed += 1
    n = len(ds)
    return {"model": model_dir, "pass@1": round(passed / n, 4), "passed": passed, "n": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[config.STUDENT_MODEL, str(config.OUTPUTS / "sft")])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    results = [evaluate(m, args.limit) for m in args.models]
    print("\n=== HumanEval pass@1 ===")
    for r in results:
        print(f"  {r['pass@1']:.3f}  ({r['passed']}/{r['n']})  {r['model']}")


if __name__ == "__main__":
    main()
