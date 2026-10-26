"""Context extension for the student: 1M (config-only) and 2M (needs training).

Why this is cheap here: Qwen3.5-0.8B is a Gated DeltaNet hybrid (3:1 linear:softmax
attention). Linear-attention layers keep a fixed-size recurrent state -> O(1)
memory per token. Only the 1-in-4 softmax layers carry a growing KV cache, so
length costs ~4x less than a dense softmax model. That is why the base is
1M-extensible and why 2M is reachable at 0.8B.

Two regimes:
  * <= native 1M ceiling: YaRN RoPE scaling on the softmax layers. Config only,
    no training. Apply with `patch(model_dir, 1_000_000)`.
  * 2M (beyond the ceiling): YaRN alone degrades. Do a SHORT continued-pretrain /
    long-context SFT on 1M-2M concatenated documents (books, repos, multi-doc),
    then validate with the needle/RULER eval (eval.py --needle). See README
    "Context extension" for the recipe. Cheap at 0.8B, but not zero.

  python -m toolsmith.longctx --model outputs/sft --target 1000000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NATIVE_MAX = 262_144  # Qwen3.5-0.8B native window


def yarn_config(target_len: int) -> dict:
    """RoPE-scaling block for a target context length."""
    factor = max(1.0, round(target_len / NATIVE_MAX, 2))
    return {
        "rope_scaling": {
            "type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": NATIVE_MAX,
        },
        "max_position_embeddings": target_len,
    }


def patch(model_dir: str, target_len: int) -> None:
    """Patch a saved model's config.json for extended context (serving-side)."""
    cfg_path = Path(model_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.update(yarn_config(target_len))
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"patched {cfg_path} for {target_len:,} tokens (yarn factor "
          f"{cfg['rope_scaling']['factor']})")
    if target_len > 1_000_000:
        print("WARNING: >1M exceeds the native ceiling. YaRN alone will degrade; "
              "run long-context continued-pretrain and verify with eval.py --needle.")


def demo() -> None:
    c = yarn_config(1_000_000)
    assert c["max_position_embeddings"] == 1_000_000
    assert c["rope_scaling"]["factor"] >= 3.8
    print("longctx demo ok:", c["rope_scaling"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=False)
    ap.add_argument("--target", type=int, default=1_000_000)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.model:
        patch(a.model, a.target)
    else:
        print(json.dumps(yarn_config(a.target), indent=2))
