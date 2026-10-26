"""Student agent loop: the deployed product.

Runs the fine-tuned Qwen3.5-0.8B in a tool-use loop, executing every tool call in
the Docker sandboxes (code) / net pool (web) / host RAG. Reused by agentic_qa.py
for benchmarking and usable as an interactive CLI.

For serving to EXTERNAL frameworks (BFCL, mini-swe-agent), don't use this: run
`vllm serve outputs/sft --enable-auto-tool-choice --tool-call-parser hermes`
which exposes an OpenAI-compatible endpoint. This module is the self-contained
loop for our own benchmarks + interactive use.

  python -m toolsmith.serve --model outputs/sft
  python -m toolsmith.serve --model outputs/sft --ask "Who won the 2024 Booker Prize?"
"""
from __future__ import annotations

import argparse
import json

from . import config
from .compress import compress_observation
from .eval import build_toolcall_prefix_allowed_tokens, parse_tool_calls, tool_format_for
from .sandbox import NetPool
from .tools import TOOLS, dispatch, normalize_tool_args
from .working_memory import Observation, curate, vote

# stub left in place of an observation the curator dropped this turn; keeps the
# tool_call_id pairing the chat template needs while freeing the context budget.
_PRUNED = "[pruned by working-memory curation: superseded or low-relevance]"

SYSTEM = (
    "You are a tool-using assistant. Assume your own knowledge is incomplete and "
    "outdated; retrieve before you answer. Call current_time whenever recency, "
    "durations, or 'now/today/latest' matter. Use rag_search for private knowledge, "
    "web_search + web_fetch for public facts, code_exec for computation, shell_exec "
    "for CLI/files. DISCOVER, don't recall: when unsure how a tool/API works, run "
    "`<tool> --help` or read the docs first, then act. Never guess flags or syntax. "
    "Note when each fact was retrieved (tool timestamps), prefer the freshest, cite sources."
)
MAX_STEPS = 8


def _load_model(model_dir: str, dtype):
    """Load a base model or a LoRA-adapter dir. For an adapter dir we load the
    named base and attach the adapter EXPLICITLY, then assert it took. The old
    path (AutoModelForCausalLM.from_pretrained on the adapter dir) relied on the
    transformers-peft auto-hook, which silently drops the adapter when the arch
    is not a plain CausalLM (e.g. Gemma4ForConditionalGeneration flagged the LoRA
    tensors UNEXPECTED and evaluated the BASE while looking tuned). Fail loud
    instead: a silent base-eval reported as fine-tuned is a correctness trap."""
    import json
    import os

    from transformers import AutoModelForCausalLM

    cfg = os.path.join(model_dir, "adapter_config.json")
    if not os.path.exists(cfg):
        return AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=dtype, device_map="auto")

    from peft import PeftModel

    base_id = json.load(open(cfg))["base_model_name_or_path"]
    base = AutoModelForCausalLM.from_pretrained(
        base_id, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base, model_dir)
    n_lora = sum("lora_" in name for name, _ in model.named_parameters())
    if n_lora == 0:
        raise RuntimeError(
            f"adapter at {model_dir} attached 0 LoRA modules to {base_id} "
            f"(arch/target-module mismatch); refusing to eval the bare base as tuned")
    return model


class AgentRunner:
    def __init__(self, model_dir: str, constrain_tools: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = _load_model(model_dir, torch.bfloat16)
        self.model.eval()
        # Tool-call format the served model speaks: 'gemma' (tool_code fences) vs
        # 'qwen3_coder' (the <function=..> XML Qwen3.5 emits). The SAME loop below
        # drives both; only the parser and the turn shapes differ. Tools are still
        # rendered through the model's own chat template (tok.apply_chat_template
        # tools=...), which for a Gemma instruct model injects its tool_code
        # convention, so no separate tool-prompt is needed.
        self.fmt = tool_format_for(model_dir)
        # OPTIONAL grammar-constrained decoding: force each turn to open with a
        # valid `<function=NAME` header (transformers backend). Default off, since
        # forcing a call on every turn stops the loop from ever emitting a final
        # text answer; enable only for tool-only deployments. The robust route for
        # served models is vLLM guided decoding (see scripts/serve_vllm.sh).
        self.constrain_tools = constrain_tools

    def _gen(self, messages, temperature: float = 0.0) -> str:
        prompt = self.tok.apply_chat_template(
            normalize_tool_args(messages), tools=TOOLS, add_generation_prompt=True, tokenize=False)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        kw = dict(max_new_tokens=512, do_sample=temperature > 0)
        if temperature > 0:
            kw["temperature"] = temperature
        if self.constrain_tools and self.fmt == "qwen3_coder":  # header grammar is qwen-only
            names = [t["function"]["name"] for t in TOOLS]
            kw["prefix_allowed_tokens_fn"] = build_toolcall_prefix_allowed_tokens(self.tok, names)
        out = self.model.generate(**inputs, **kw)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def closed_book(self, question: str) -> str:
        """Answer from parametric memory only, no tools. Baseline for the
        retrieval-lift metric: a knowledge-light model SHOULD be weak here and
        strong with tools. The gap is the whole point of the project."""
        messages = [
            {"role": "system", "content": "Answer directly from your own knowledge. No tools."},
            {"role": "user", "content": question},
        ]
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def run(self, question: str, net: NetPool, temperature: float = 0.0,
            curate_memory: bool = True, memory_k: int = 6) -> dict:
        """Tool loop. Observations are compressed per-call, then (curate_memory,
        default on) curated across the whole loop each turn: deduped, ranked by
        query relevance + recency, tagged with source tool, and bounded to the
        top `memory_k`. Dropped observations are stubbed (not deleted) so their
        tool_call_id pairing survives and they can return if they regain rank.
        Set curate_memory=False to recover the raw-append behavior."""
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question}]
        log: list[tuple[dict, Observation]] = []  # (tool message, its observation)
        for _ in range(MAX_STEPS):
            text = self._gen(messages, temperature)
            # schema-aware parse for gemma (typed args); qwen path passes no tools
            # to stay byte-identical to the prior single-format behavior.
            calls = parse_tool_calls(text, TOOLS if self.fmt == "gemma" else None, self.fmt)
            if not calls:
                return {"answer": text.strip(), "messages": messages}
            tool_calls = [{"id": f"call_{i}", "type": "function",
                           "function": {"name": c["name"],
                                        "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                          for i, c in enumerate(calls)]
            messages.append(self._assistant_turn(text, tool_calls))
            for tc, c in zip(tool_calls, calls):
                res = dispatch(c["name"], c["arguments"], net=net)
                # compress the observation to query-relevant spans so the small
                # model reasons over signal, not a raw page dump
                obs = compress_observation(res.as_content(), question, max_chars=2000)
                msg = self._result_turn(tc, obs)
                messages.append(msg)
                log.append((msg, Observation(tool=c["name"], content=obs, step=len(log))))
            if curate_memory:
                self._apply_curation(log, question, memory_k)
        return {"answer": "(max steps reached)", "messages": messages}

    def _assistant_turn(self, text: str, tool_calls: list[dict]) -> dict:
        """The assistant's tool-calling turn, in the model's own convention.
        qwen3_coder: an OpenAI-style tool_calls message (the Qwen template renders
        it back to <function=..> XML). gemma: its template has no tool_calls slot,
        so we replay the raw model text (which already holds the ```tool_code
        block) as the assistant content."""
        if self.fmt == "gemma":
            return {"role": "assistant", "content": text}
        return {"role": "assistant", "tool_calls": tool_calls}

    def _result_turn(self, tc: dict, obs: str) -> dict:
        """The tool-result turn the model expects next. qwen3_coder: a `tool` role
        message paired by tool_call_id. gemma: no tool role in its template, so the
        result comes back as a user turn wrapped in a ```tool_output``` fence, the
        documented Gemma convention."""
        if self.fmt == "gemma":
            return {"role": "user", "content": f"```tool_output\n{obs}\n```"}
        return {"role": "tool", "tool_call_id": tc["id"], "content": obs}

    @staticmethod
    def _apply_curation(log: list[tuple[dict, Observation]], question: str, k: int) -> None:
        """Rewrite each tool message to its curated form: kept observations show
        their tagged evidence, dropped ones show a compact stub. The Observation
        keeps the full content, so a pruned item can be restored on a later turn."""
        kept = {id(o) for o in curate([o for _, o in log], question, k=k)}
        for msg, o in log:
            msg["content"] = o.tagged() if id(o) in kept else _PRUNED

    def run_self_consistent(self, question: str, net: NetPool, n: int = 5,
                            base_temperature: float = 0.7,
                            curate_memory: bool = True) -> dict:
        """Self-consistency: sample N independent tool-loop rollouts at varied
        temperatures (seeding diversity), then majority-vote the final answers.
        Answers are normalized before voting; ties break toward the answer with
        the most tool-grounding (number of tool calls made). Returns the voted
        answer, its agreement, and every per-sample answer for inspection.
        curate_memory is threaded through to each rollout so --no-curate is
        honored under --self-consistent."""
        samples = []
        for i in range(max(n, 1)):
            temp = base_temperature * (1.0 + 0.1 * i)  # spread temps for diversity
            out = self.run(question, net, temperature=temp, curate_memory=curate_memory)
            grounding = sum(1 for m in out["messages"] if m.get("role") == "tool")
            samples.append({"answer": out["answer"], "grounding": grounding})
        voted = vote(samples)
        return {"answer": voted["answer"], "agreement": voted["agreement"],
                "support": voted["support"], "samples": [s["answer"] for s in samples]}


def demo() -> None:
    """Pure-logic self-check for grammar-constrained tool-call decoding. No
    gpu/model/api: a char-level fake tokenizer stands in for the real one and we
    verify the prefix_allowed_tokens_fn forces a valid `<function=NAME` header."""
    class _FakeTok:
        vocab_size = 256

        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

    tok = _FakeTok()
    fn = build_toolcall_prefix_allowed_tokens(tok, ["web_search", "code_exec"])
    assert callable(fn)
    prompt = tok.encode("PROMPT")  # stand-in prompt tokens
    assert fn(0, prompt) == [ord("<")], fn(0, prompt)  # step 0: force opener start
    # after the forced "<function=" only valid tool-name starts are allowed
    after = set(fn(0, prompt + tok.encode("<function=")))
    assert after == {ord("w"), ord("c")}, after
    assert ord("x") not in after  # cannot begin a hallucinated tool name
    # follow the web_search branch: next forced char is 'e'
    assert set(fn(0, prompt + tok.encode("<function=w"))) == {ord("e")}
    # a complete valid header releases the constraint (all tokens allowed)
    assert len(fn(0, prompt + tok.encode("<function=web_search"))) == tok.vocab_size

    # working-memory curation: dedupe + rank + budget on mock observations
    obs = [Observation("web_search", "the treaty was signed in 1815 at Vienna", 0),
           Observation("web_fetch", "The treaty was signed in 1815 at Vienna.", 1),  # near-dup
           Observation("rag_search", "unrelated memo about office supplies", 2),
           Observation("web_fetch", "it ended the Napoleonic wars in Europe", 3)]
    q = "when and where was the treaty signed"
    assert len(curate(obs, q, k=6)) == 3                   # near-dup collapsed
    top = curate(obs, q, k=1)                              # top-k budget respected
    assert len(top) == 1 and "1815" in top[0].content      # most relevant survives

    # self-consistency voting: majority answer wins, grounding breaks ties
    _id = lambda s: s.lower().split()
    v = vote([{"answer": "1815", "grounding": 1}, {"answer": "1815", "grounding": 0},
              {"answer": "1820", "grounding": 3}], norm=_id)
    assert v["answer"] == "1815" and v["support"] == 2, v
    tie = vote([{"answer": "yes", "grounding": 0}, {"answer": "no", "grounding": 4}], norm=_id)
    assert tie["answer"] == "no", tie                      # grounding breaks the tie

    # multi-format loop: the detector picks the format and the turn builders match
    # it, so the ONE loop drives both models. No model is loaded (__new__ skips it).
    assert tool_format_for("google/gemma-4-E2B-it") == "gemma"
    assert tool_format_for(config.OUTPUTS / "sft") == "qwen3_coder"
    tc = {"id": "call_0", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    g = AgentRunner.__new__(AgentRunner); g.fmt = "gemma"
    q = AgentRunner.__new__(AgentRunner); q.fmt = "qwen3_coder"
    # gemma: result is a user turn in a ```tool_output``` fence; assistant replays text
    gr = g._result_turn(tc, "42")
    assert gr["role"] == "user" and gr["content"] == "```tool_output\n42\n```", gr
    assert g._assistant_turn("```tool_code\nweb_search()\n```", [tc]) == {
        "role": "assistant", "content": "```tool_code\nweb_search()\n```"}
    # qwen: result is a tool role paired by id; assistant carries tool_calls (unchanged)
    qr = q._result_turn(tc, "42")
    assert qr == {"role": "tool", "tool_call_id": "call_0", "content": "42"}, qr
    assert q._assistant_turn("ignored", [tc]) == {"role": "assistant", "tool_calls": [tc]}
    print("serve demo ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "sft"))
    ap.add_argument("--ask", default=None)
    ap.add_argument("--constrain-tools", action="store_true",
                    help="force each turn to open with a valid <function= header (tool-only use)")
    ap.add_argument("--no-curate", action="store_true",
                    help="disable working-memory curation (raw-append behavior)")
    ap.add_argument("--self-consistent", type=int, default=0, metavar="N",
                    help="sample N rollouts and majority-vote the answer")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo()
        return
    runner = AgentRunner(a.model, constrain_tools=a.constrain_tools)
    curate_memory = not a.no_curate

    def answer(q: str, net: NetPool) -> str:
        if a.self_consistent > 0:
            return runner.run_self_consistent(
                q, net, n=a.self_consistent, curate_memory=curate_memory)["answer"]
        return runner.run(q, net, curate_memory=curate_memory)["answer"]

    with NetPool() as net:
        if a.ask:
            print(answer(a.ask, net))
            return
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                print(answer(q, net))


if __name__ == "__main__":
    main()
