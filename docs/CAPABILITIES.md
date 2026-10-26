# Capabilities to train

TL;DR: two layers to train, meta-skills (how it reasons about tools, weight these
heaviest) and the tool surface (the concrete tools/MCP servers it can drive). Adding
a tool is a config entry, not code. One-page map:
[`ARCHITECTURE.md`](ARCHITECTURE.md).

Design rule: the model holds little knowledge; it must be excellent at *reaching*
knowledge and *acting*. Two layers matter.

- **Meta-skills** (the real product): how it reasons about tools. Interchangeable
  tools, transferable reasoning. Train these hardest.
- **Tool surface** (the reach): the concrete tools/MCP servers it can drive. Each
  is just a schema in `mcp_servers.json`; the meta-skills make them generalize.

---

## A. Meta-skills - weight these heaviest in the data mix

| Skill | What it is | Why it matters for a knowledge-light model |
|---|---|---|
| Query formulation | vague ask -> good search/RAG queries; multi-query, HyDE, keyword vs semantic | bad queries = bad retrieval = wrong answer |
| Source routing | pick RAG vs web vs code vs KB vs SQL for the need | wrong tool wastes turns |
| Iterative / multi-hop retrieval | search -> read -> refine -> search again | most real answers need >1 hop |
| Grounding + citation | answer only from retrieved evidence, cite source | kills hallucination; the whole point |
| Evidence verification | cross-check sources, detect conflicts, prefer primary | retrieval can be wrong too |
| Freshness awareness | know own knowledge is stale -> always retrieve time-sensitive facts | 0.8B has no current facts |
| Abstain / direct-answer | trivial -> answer; unsure -> say so; don't over-call | avoids needless tool spam |
| Failure recovery | tool errored/empty -> reformulate, switch tool | brittle loops die without this |
| Result compression | distill long tool output to the 1% that matters | context economy; feeds the 1M window efficiently |
| Tool discovery | list available tools/servers, pick dynamically | generalize to unseen MCP servers |

These are trained by trace design (include multi-hop, failure→recovery,
no-tool negatives, conflicting-source cases) and by the GRPO reward
(`rewards.py`: retrieval reflex + grounding). The abstain/direct-answer axis has
dedicated data and eval: `build_dataset --squad-neg N` (SQuAD-v2 unanswerable ->
abstention rows) and `--dolly N` (plain no-tool answers) counteract over-calling
today, the `nvidia/When2Call` train + preference splits are the planned mix, and
the When2Call MCQ eval is the planned external scoreboard for it
([`RESEARCH_BENCHMARKS.md`](RESEARCH_BENCHMARKS.md)).

Seeds are teacher-synthesized (`generate_traces.CAP_PROMPTS`, 13 capability
domains: coding, code_search, shell_ops, data_analysis, docs_lookup,
web_research, current_events, knowledge_base, multi_tool, verify,
error_recovery, delegate, no_tool). GLM and Grok invent unlimited diverse,
specific queries per domain, so there is no template ceiling. `seedgen.py`
templates remain as a controlled-coverage supplement.

---

## B. Tool surface - categories + concrete servers

### 0. Built-in tools (implemented in `toolsmith/tools.py`)
The eight tools every trace and the student see by default:

| Tool | Does | Sandbox |
|---|---|---|
| `current_time` | UTC + local ISO 8601 clock; call before any time-sensitive reasoning | host |
| `rag_search` | search the local vector KB (ingested docs) | host (`rag.py`) |
| `web_search` | public web search, pluggable backend (`TS_SEARCH_BACKEND`) | net pool |
| `web_fetch` | fetch a URL, return cleaned main text | net pool |
| `research` | composite: web_search → fetch top-k → compress → timestamped evidence + sources | net pool |
| `code_exec` | run a Python 3 snippet, no network | compute container |
| `shell_exec` | run a shell command; CLIs baked in: `rg fd jq yq ast-grep(sg) git sqlite3 pandoc tree` (local) and `curl gh httpie wget` (with `network=true`) | shell container |
| `delegate` | hand a subtask to a specialist LLM (`specialist='coder'` for code, `'reasoner'` for deep reasoning); small model orchestrates, expert does the heavy lifting | host (`config.specialists()`) |

`shell_exec` and the seeds push discover-don't-recall: run `<tool> --help` before
guessing flags. MCP tools (below) are appended when traces run with `--mcp`.

### 1. Knowledge retrieval (core)
- Web search + fetch (built-in)
- Local RAG / vector store (built-in)
- **Personal KB (read + write):** Obsidian, HackMD, Notion, Logseq, Wiki.js/llmwiki, Confluence
- **Library/docs:** context7, DevDocs
- **Academic:** arXiv, Semantic Scholar, PubMed
- **Structured knowledge:** Wikipedia/Wikidata, Google Knowledge Graph
- **Wolfram Alpha:** computed facts

### 2. Code intelligence
- **Cross-repo code search:** grep.app
- **Structural search/rewrite:** ast-grep
- **Repo semantics:** LSP (defs/refs/hover), tree-sitter
- **Package registries:** npm, PyPI, crates
- **VCS:** GitHub/GitLab issues, PRs, blame, commits
- **Execution:** code_exec (built-in), run tests, linters

### 3. Data + computation
- code_exec for math/parsing/transforms (built-in)
- SQL / database query
- CSV / spreadsheet / pandas
- Data viz / chart generation
- Units / currency / timezone conversion

### 4. Files + documents
- Filesystem read/write (sandboxed MCP)
- PDF / docx / pptx extraction
- OCR (image -> text)
- Table / form parsing

### 5. Communication + productivity
- Email, Calendar, Contacts
- Slack / Discord / Teams
- Task/project: Linear, Jira, GitHub Issues
- Docs: HackMD, Obsidian, Notion, Google Docs

### 6. Real-time / live data
- Weather, stocks/finance, crypto
- News feeds
- Maps / geocoding / transit / flights
- Sports / events

### 7. Web interaction (dynamic)
- Headless browser (Playwright MCP): navigate, click, fill, screenshot
- Authenticated flows, dynamic scraping

### 8. Memory / state (the external brain)
- Long-term memory store: write findings, recall later (MuninnDB-style)
- Scratchpad / working memory
- **Self-curated KB:** model writes what it learns to Obsidian/HackMD -> grows an
  external brain over time. This is how a knowledge-light model compounds.

### 9. Orchestration / meta-tools
- Task decomposition / planning
- Sub-agent delegation
- Dynamic tool discovery (list MCP servers/tools)
- Retrieval self-critique / verification

### 10. Vertical (optional)
- Cloud (AWS/GCP/k8s), logs/monitoring
- CI/CD, deploy
- Translation, media generation

---

## C. Concrete backends / vendors (map to categories above)

| Capability | Vendors / servers | Coverage here |
|---|---|---|
| Code REPL w/ libs | built-in `code_exec` (sandboxed) | ✅ built-in (add libs to sandbox image) |
| Web search | DuckDuckGo, Tavily, Brave | ✅ pluggable backend (`TS_SEARCH_BACKEND=duckduckgo\|tavily\|brave`) |
| Page fetch / scrape | Firecrawl, Jina Reader, built-in `web_fetch` | ✅ built-in; swap in Firecrawl/Jina via MCP for JS-heavy pages |
| Computer use / browser | Anthropic CUA, Playwright MCP, OpenAI CUA | ➕ add Playwright MCP server |
| SaaS/API mega-hub | **Composio (850+ apps)**, MCP | ➕ add Composio MCP -> Gmail/GitHub/Slack/CRM in one server |
| RAG / files / PDFs / CSV | built-in `rag_search` + ingest | ✅ built-in (extend ingest for PDF/CSV) |
| Database / SQL | Postgres/SQLite MCP | ➕ add MCP server |
| Shell / FS | filesystem MCP (containerized) | ➕ in `mcp_servers.json` |
| Multimodal (vision) | **native - Qwen3.5-0.8B is a VLM** | ✅ image input is native; no tool needed. Image *gen* -> tool/MCP |
| Productivity | Gmail/Calendar/Git/maps/weather MCP | ➕ MCP servers |
| Knowledge notes | context7, Obsidian, HackMD, Notion, Wiki.js | ➕ in `mcp_servers.json` |

Composio is the highest-leverage single add: one MCP server exposes hundreds of
SaaS tools, so the student sees a huge, realistic tool distribution in training.

**Configured now** (`configs/mcp_servers.json`): context7 (docs), grep (grep.app
cross-repo search), astgrep (structural search), obsidian + hackmd (notes),
filesystem, fetch, exa + tavily (web search), firecrawl (JS-heavy scrape), mem0 +
qdrant (external memory/vector). Fill env/keys and remove any you don't run.

Everything marked ➕ is a config entry, not code. `generate_traces --mcp` pulls
their schemas into the training data automatically.

## Priorities for v1 (don't train everything at once)

1. **Retrieval trio + meta-skills** - web, RAG, personal KB (Obsidian/HackMD) +
   query formulation, multi-hop, grounding, abstain. This alone delivers the thesis.
2. **Code intelligence** - grep.app, ast-grep, context7, LSP. High-value, well-scoped.
3. **Memory / self-curated KB** - the compounding external brain.
4. Everything else as `mcp_servers.json` entries once 1-3 benchmark well.

Add a category by dropping a server into `configs/mcp_servers.json` and
regenerating traces with `--mcp`. No code changes.
