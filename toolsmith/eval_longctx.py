"""Long-context eval: needle-in-a-haystack + multi-hop synthesis.

Validates the north-star 2M working-memory claim (METHODOLOGY A4): can the
student RETRIEVE a fact buried at depth d in an N-token context, and can it
SYNTHESIZE across two facts placed far apart (multi-hop, the real test, not a
single needle)?

Two modes:
  * single needle (default): one secret fact at depth d; ask for it; exact recall.
  * multi-hop (--multihop): two LINKED facts at different depths; the question
    needs BOTH (fact A gives a person, fact B gives that person's city; ask the
    city given the entity). Answerable only by holding both in the window.

Reports recall over the (depth x length) grid. Lengths are targets in tokens;
32K/128K/512K/1M/2M via --lengths.

MEMORY, HONESTLY. A 2M KV cache on the 1-in-4 softmax layers is real memory even
at 0.8B (Gated DeltaNet's linear layers are O(1), the softmax layers are not).
Each length is checked against free VRAM first; a length whose estimated KV cache
would not fit is SKIPPED with a logged note (no silent truncation). See
train_longctx.py for the GB10 128GB unified-memory path vs the 24GB AMD reality.

  python -m toolsmith.eval_longctx --model outputs/longctx_1048576 \
      --lengths 32768 131072 524288 1048576
  python -m toolsmith.eval_longctx --model outputs/longctx_1048576 --multihop \
      --lengths 32768 131072
  python -m toolsmith.eval_longctx --demo
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass

from . import config

FILLER = "The sky was clear and the road stretched on into the quiet afternoon. "


# --------------------------------------------------------------------------- #
# pure logic (no torch): haystack construction, question building, scoring
# --------------------------------------------------------------------------- #
def place_needles(body: str, needles: list[tuple[float, str]]) -> tuple[str, list[int]]:
    """Insert each (depth, text) so `text` starts at char offset int(len(body)*depth)
    of the ORIGINAL body. Depths are inserted low->high with a running shift so the
    reported start indices are exact positions in the RETURNED doc.

    Returns (doc, starts) with doc[starts[i]:starts[i]+len(text_i)] == text_i.
    """
    items = sorted(needles, key=lambda nd: nd[0])
    doc = body
    shift = 0
    starts: list[int] = []
    for depth, text in items:
        depth = min(max(depth, 0.0), 1.0)
        off = int(len(body) * depth) + shift
        doc = doc[:off] + text + doc[off:]
        starts.append(off)
        shift += len(text)
    return doc, starts


def make_needle(seed: int) -> tuple[str, str, str]:
    """Single-needle fact + question + gold answer. The code is a function of the
    seed so it can't be guessed and never collides with the filler text."""
    code = 100_000 + (seed * 7919) % 900_000
    needle = f" The magic access code for vault {seed} is {code}. "
    q = f"What is the magic access code for vault {seed}? Answer with the number only."
    return needle, q, str(code)


@dataclass
class MultiHop:
    facts: list[str]   # two needle sentences, inserted at different depths
    question: str
    answer: str


def make_multihop(seed: int) -> MultiHop:
    """Two linked facts the question must chain: entity -> founder -> birth city.
    Answerable only by combining both needles, so it tests synthesis over the
    window, not lookup of one span. Tokens are seed-tagged for uniqueness."""
    entity = f"Zephyr-{seed}"
    person = f"Dr-Orlan-{seed}"
    city = f"Calmont-{seed}"
    facts = [
        f" The founder of {entity} is {person}. ",
        f" {person} was born in the city of {city}. ",
    ]
    q = (f"In which city was the founder of {entity} born? "
         f"Answer with the city name only.")
    return MultiHop(facts, q, city)


def recall_hit(output: str, answer: str) -> bool:
    """Exact recall: the gold answer appears in the output, ignoring case and
    non-alphanumeric noise (so 'Calmont-3' matches 'the city is Calmont-3.')."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    return norm(answer) in norm(output)


def kv_cache_gb(seq_len: int, model_config) -> float:
    """Estimate KV-cache GB for the softmax layers at `seq_len` (bf16). Only the
    full-attention layers carry a growing cache; the Gated DeltaNet linear layers
    keep O(1) state, so we count softmax layers only. Reads layer types from the
    config when present, else assumes the 1-in-4 hybrid ratio."""
    g = lambda k, d: getattr(model_config, k, d) if not isinstance(model_config, dict) else model_config.get(k, d)
    n_layers = g("num_hidden_layers", 24)
    layer_types = g("layer_types", None)
    if layer_types:
        n_soft = sum(1 for t in layer_types if "full" in str(t) or "attention" in str(t).lower())
        n_soft = max(1, n_soft)
    else:
        n_soft = max(1, round(n_layers / 4))
    n_kv = g("num_key_value_heads", 2)
    head_dim = g("head_dim", None) or (g("hidden_size", 1024) // max(1, g("num_attention_heads", 16)))
    dtype_bytes = 2  # bf16
    # 2 = keys + values
    return 2 * seq_len * n_soft * n_kv * head_dim * dtype_bytes / 1e9


# --------------------------------------------------------------------------- #
# runner (needs the model)
# --------------------------------------------------------------------------- #
def _free_vram_bytes() -> int:
    """Free device memory in bytes, or 0 on CPU (0 disables the VRAM skip)."""
    import torch
    if not torch.cuda.is_available():
        return 0
    free, _total = torch.cuda.mem_get_info()
    return free


def run(model_dir: str, lengths: list[int], depths: list[float],
        multihop: bool, seed: int, safety: float = 0.8) -> dict:
    from . import eval as evalmod  # reuse the shared loader + generate

    model, tok = evalmod._load(model_dir)
    budget = _free_vram_bytes()
    max_pos = getattr(model.config, "max_position_embeddings", None)
    filler_ids = max(1, len(tok(FILLER)["input_ids"]))

    grid: dict[int, dict[float, int]] = {}
    for L in lengths:
        if max_pos and L > max_pos:
            print(f"len {L:>9}: SKIP (> model max_position_embeddings {max_pos:,}). "
                  f"extend RoPE first: python -m toolsmith.longctx --model {model_dir} --target {L}")
            continue
        est = kv_cache_gb(L, model.config)
        if budget and est * 1e9 > budget * safety:
            print(f"len {L:>9}: SKIP (est KV {est:.1f}GB > {safety:.0%} of "
                  f"{budget / 1e9:.1f}GB free VRAM). needs context-parallel / more "
                  f"memory; see train_longctx.py (GB10 128GB vs 24GB AMD).")
            continue

        reps = max(1, L // filler_ids)
        body = FILLER * reps
        grid[L] = {}
        for d in depths:
            if multihop:
                mh = make_multihop(seed)
                # separate the two facts: A at d, B half a window later
                d2 = min(d + 0.5, 0.95)
                doc, _ = place_needles(body, [(d, mh.facts[0]), (d2, mh.facts[1])])
                q, ans = mh.question, mh.answer
            else:
                needle, q, ans = make_needle(seed)
                doc, _ = place_needles(body, [(d, needle)])
            out = evalmod._gen(model, tok, [{"role": "user", "content": doc + "\n\n" + q}],
                               None, max_new=16)
            hit = recall_hit(out, ans)
            grid[L][d] = int(hit)
            print(f"len~{L:>9} depth {d:.2f}: {'HIT ' if hit else 'miss'} "
                  f"gold={ans} -> {out.strip()[:40]!r}")

    _print_grid(grid, depths, multihop)
    return grid


def _print_grid(grid: dict[int, dict[float, int]], depths: list[float], multihop: bool) -> None:
    if not grid:
        print("no lengths ran (all skipped). lower --lengths or add memory.")
        return
    label = "multi-hop synthesis" if multihop else "single-needle"
    print(f"\nrecall@(depth x length)  [{label}]")
    head = "  length  | " + " ".join(f"d={d:.2f}" for d in depths) + " | mean"
    print(head)
    print("-" * len(head))
    for L in sorted(grid):
        row = grid[L]
        cells = " ".join(f" {row.get(d, 0):>3d}" for d in depths)
        mean = sum(row.get(d, 0) for d in depths) / max(1, len(depths))
        print(f"{L:>9} | {cells} | {mean:.2f}")


# --------------------------------------------------------------------------- #
# demo: pure-logic self-check (no GPU)
# --------------------------------------------------------------------------- #
def demo() -> None:
    body = FILLER * 50

    # 1. single needle lands at the exact char offset for its depth
    needle, q, ans = make_needle(3)
    doc, starts = place_needles(body, [(0.5, needle)])
    assert starts[0] == int(len(body) * 0.5)
    assert doc[starts[0]:starts[0] + len(needle)] == needle
    assert needle in doc and ans in doc

    # 2. two needles both land at their (post-shift) offsets, in order
    doc2, s2 = place_needles(body, [(0.2, " AAA "), (0.8, " BBB ")])
    assert doc2[s2[0]:s2[0] + 5] == " AAA "
    assert doc2[s2[1]:s2[1] + 5] == " BBB "
    assert s2[0] < s2[1]

    # 3. multi-hop question needs BOTH facts (the linking person is in each,
    #    the answer is in neither the question nor fact 0 alone)
    mh = make_multihop(7)
    assert len(mh.facts) == 2
    assert mh.answer in mh.facts[1] and mh.answer not in mh.facts[0]
    assert mh.answer not in mh.question          # can't be read off the question
    person = "Dr-Orlan-7"
    assert person in mh.facts[0] and person in mh.facts[1]  # shared hop
    assert "Zephyr-7" in mh.question

    # 4. recall scoring: exact, punctuation/case-tolerant, and true miss
    assert recall_hit("the code is 812345.", "812345")
    assert recall_hit("City: Calmont-7!", "Calmont-7")
    assert not recall_hit("no idea", "812345")
    assert not recall_hit("Calmont", "Calmont-7")  # dropped seed -> strict miss

    # 5. KV estimate rises with length and only counts softmax layers
    cfg = {"num_hidden_layers": 24, "num_key_value_heads": 2, "head_dim": 128}
    small, big = kv_cache_gb(131_072, cfg), kv_cache_gb(2_097_152, cfg)
    assert big > small > 0
    # 1-in-4 hybrid assumed: 6 softmax layers, not 24
    assert abs(kv_cache_gb(1_000_000, cfg) - (2 * 1_000_000 * 6 * 2 * 128 * 2 / 1e9)) < 1e-9

    print("eval_longctx demo ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[32_768, 131_072, 524_288, 1_048_576])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--multihop", action="store_true",
                    help="two linked facts, question needs both (synthesis, not lookup)")
    ap.add_argument("--seed", type=int, default=1,
                    help="fact seed; vary to defeat any memorized run")
    ap.add_argument("--safety", type=float, default=0.8,
                    help="fraction of free VRAM the KV estimate may use before skipping")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
    else:
        run(a.model, a.lengths, a.depths, a.multihop, a.seed, a.safety)
