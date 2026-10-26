"""Materialize the base model to disk, patch its RoPE for a target context via
YaRN, and re-run the needle ladder past the native 262K window. One script so the
quoting survives ssh -> docker; run inside toolsmith-gb10.

  python scripts/longctx_extend.py --target 1048576 --lengths 262144 524288 1048576
"""
import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from toolsmith import longctx
from toolsmith.eval_longctx import run as ladder

BASE = "Qwen/Qwen3.5-0.8B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--dir", default="outputs/base_local")
    ap.add_argument("--target", type=int, default=1_048_576)
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[262144, 524288, 1048576])
    a = ap.parse_args()

    AutoModelForCausalLM.from_pretrained(a.base).save_pretrained(a.dir)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.dir)
    longctx.patch(a.dir, a.target)          # writes yarn rope_scaling into config.json
    ladder(a.dir, a.lengths, depths=[0.1, 0.5, 0.9], multihop=False, seed=0)


if __name__ == "__main__":
    main()
