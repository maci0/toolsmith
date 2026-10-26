# Deploy: running the shipped model

The shipped asset is the **base `Qwen/Qwen3.5-0.8B` plus this tool/retrieval
harness**, not a fine-tune. Training at feasible scale (SFT, logit-KD, RL) did not
beat the base on the north-star retrieval-lift metric, so the base is what ships.
The value is the harness around it: 8 Docker-sandboxed tools, the retrieval stack,
working-memory curation, and a 262K context. See `RESULTS.md` for the numbers,
`docs/BENCHMARKS.md` for the full base-vs-tuned tables, and `MODEL_CARD.md` for the
model card.

Everything below serves the base model. Swap `Qwen/Qwen3.5-0.8B` for `outputs/sft`
(or any adapter dir) anywhere if you want to run a tuned checkpoint instead: both
paths take a model dir / HF id.

## One-command demo

```bash
scripts/demo.sh            # base model, 2 questions, closed-book vs tool-augmented
scripts/demo.sh --help
```

Brings up chroma, then answers 1-2 long-tail questions the 0.8B cannot answer from
memory both closed-book and through the agentic tool loop, and prints them side by
side so the retrieval-lift is visible. This is the LOCAL path below, packaged.

---

## Path A: LOCAL / dev (transformers, in-process)

Runs the model in-process via `AgentRunner` (`toolsmith/serve.py`). Every tool call
executes in Docker (code) / the net pool (web) / host RAG. Best for interactive use
and our own benchmarks; slow per-call, so not for throughput.

### Setup

```bash
cp .env.example .env               # keyless DuckDuckGo search by default
scripts/build_images.sh            # sandbox + netbox tool-exec images
docker compose up -d chroma        # RAG vector store as a service
uv venv && uv pip install -e ".[data,eval]"   # torch+transformers, docker+chromadb
```

`uv` only, never `pip`. `torch`+`transformers` run the model; `docker`+`chromadb`
run the tool sandboxes and the RAG client.

### Interactive agent

```bash
python -m toolsmith.serve --model Qwen/Qwen3.5-0.8B
python -m toolsmith.serve --model Qwen/Qwen3.5-0.8B --ask "Who won the 2024 Booker Prize?"
python -m toolsmith.serve --model Qwen/Qwen3.5-0.8B --self-consistent 5   # sample + majority vote
```

`AgentRunner.run()` is the full loop (tool selection, Docker exec, observation
compression, working-memory curation). `AgentRunner.closed_book()` answers with no
tools: that is the baseline side of retrieval-lift.

### Benchmark the loop (retrieval-lift)

```bash
# closed-book vs tool-augmented on the headline set (both sides of the lift)
python -m toolsmith.agentic_qa --model Qwen/Qwen3.5-0.8B --source simpleqa --limit 30 --curate
python -m toolsmith.agentic_qa --model Qwen/Qwen3.5-0.8B --source simpleqa --limit 30 --curate --closed-book
# base-vs-adapter delta table in one command
python -m toolsmith.bench_ab --base Qwen/Qwen3.5-0.8B --source simpleqa --qa-limit 30
```

`--source` also accepts `nq`, `popqa`, `triviaqa` (single-hop, mean lift +0.453)
and `hotpot`/`musique` (multi-hop: lift persists at +0.230 / +0.190, n=100, but
shrinks with hop depth and the absolute score stays low). `--qa-file
configs/qa_retrieval.jsonl` scores the local compute+fact set.

### Fully containerized dev

The canonical setup runs the whole data plane in containers (nothing on the host):

```bash
docker compose run --rm app     toolsmith.agentic_qa --model Qwen/Qwen3.5-0.8B --source simpleqa --limit 30 --curate
docker compose run --rm trainer toolsmith.bench_ab   --base Qwen/Qwen3.5-0.8B --source simpleqa --qa-limit 30
```

The `app` container spawns MCP servers inside itself and sandbox/netbox containers
as siblings via the mounted Docker socket. See `docker-compose.yml`.

---

## Path B: PRODUCTION (vLLM OpenAI endpoint)

Serve once, then any OpenAI client hits it. vLLM does server-side grammar/guided
decoding, so every emitted tool call is structurally valid and the whole test set
scores in seconds instead of minutes.

```bash
scripts/serve_vllm_docker.sh Qwen/Qwen3.5-0.8B 8000    # base weights on :8000
scripts/serve_vllm_docker.sh outputs/sft 8000          # a full-model checkpoint
scripts/serve_vllm_docker.sh outputs/lora 8000 Qwen/Qwen3.5-0.8B   # a LoRA adapter
```

The server exposes the model as the name `toolsmith`, with
`--enable-auto-tool-choice --tool-call-parser qwen3_coder
--guided-decoding-backend xgrammar` and `--max-model-len 262144`. It runs inside the
baked `toolsmith-gb10:latest` image (installs vLLM into the venv on first run,
restoring cu130 torch afterward); on aarch64/GB10, set `TS_VLLM_IMAGE` to an
`nvcr.io/nvidia` vLLM image. `scripts/serve_vllm.sh` is the host-side equivalent.

Then score against it, or point any OpenAI client at it:

```bash
python -m toolsmith.eval_endpoint --base-url http://localhost:8000/v1 --model toolsmith
```

```python
from openai import OpenAI
from toolsmith.tools import TOOLS
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(model="toolsmith", tools=TOOLS,
                                      messages=[{"role": "user", "content": "..."}])
```

The server emits **`qwen3_coder`** XML tool calls (the format Qwen3.5 speaks; a
`gemma` parser is also wired for that base). External frameworks (BFCL,
mini-swe-agent) can drive this endpoint directly. Tool CALLS are decoded on the
server, but tool EXECUTION still runs in the Docker sandboxes on the client side (or
wherever you run the agent loop): the endpoint only produces the calls; it does not
execute untrusted code.

---

## The 8 tools

All defined in `toolsmith/tools.py` (OpenAI schema + validation + dispatch),
executed with the isolation tiers in `toolsmith/sandbox.py`:

| Tool | Purpose | Isolation |
|---|---|---|
| `current_time` | UTC timestamp for recency-sensitive answers | host |
| `rag_search` | local chroma vector store (multi-query, hybrid BM25+dense RRF, rerank) | host |
| `research` | higher-level info-gathering over web + RAG | net pool |
| `web_search` | keyword web search (DuckDuckGo default; tavily/brave via env) | pooled netbox container |
| `web_fetch` | fetch + extract a URL | pooled netbox container |
| `code_exec` | run model-written Python | fresh disposable container, `--network none`, caps dropped, read-only rootfs |
| `shell_exec` | run a shell command for CLI/file tasks | sandbox container |
| `delegate` | hand a subtask to a specialist LLM (LLM-as-a-tool) | API call |

`code_exec` is UNTRUSTED (the model writes it), so it gets a fresh throwaway
container per call with no network. `web_*` are trusted short strings sent by argv
(no shell injection) to long-lived pooled egress containers for speed. `rag_search`
is our code over a local store, so it runs host-side.

---

## Hardware notes

- **Context: 262K native, perfect needle recall out of the box** (measured on the
  GB10; 1.00 at 32K/128K/262K). 1M is config-only YaRN (`toolsmith.longctx`) but
  degrades without a continued-pretrain pass; true 2M needs `train_longctx.py`. See
  `RESULTS.md` and `MODEL_CARD.md` for the recall-vs-length table.
- **Inference fits a 24GB card.** The 0.8B in bf16 is tiny; the KV cache is the
  budget, and the Gated DeltaNet hybrid (3:1 linear:softmax) keeps only a quarter of
  layers growing a cache with length, so long context is cheap here. Drop
  `--max-model-len` if you serve on a small card and do not need the full 262K.
- **Training** (not needed to run the shipped asset) happens on an NVIDIA **GB10**
  (Grace-Blackwell, aarch64, sm_121, ~128GB unified) via `toolsmith-gb10:latest`.
  See the README "GB10 training path".

---

## See also

- `RESULTS.md` - the measured retrieval-lift and the honest "base wins" conclusion.
- `docs/BENCHMARKS.md` - full base-vs-tuned numbers and eval-suite map.
- `MODEL_CARD.md` - model card: architecture, context, intended use, limits.
- `README.md` - the full pipeline, curriculum, and doc map.
