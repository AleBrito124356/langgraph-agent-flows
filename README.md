# langgraph-agent-flows

8 LangGraph agent topologies — supervisor teams, reflection loops, human-in-the-loop interrupts, persistent memory, parallel fan-out — configured for free NVIDIA NIM models.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-free%20tier-76B900.svg)
![LangGraph](https://img.shields.io/badge/langgraph-%E2%89%A50.2-orange.svg)

## Why

LangGraph's docs explain the API; they don't tell you which *shape* of graph fits your problem. Most real questions are topology questions: when do I need a supervisor instead of a plain tool loop? How do I stop a reflection cycle from spinning forever? Where does the interrupt go so a human approves the refund *before* it executes?

This repo answers those by example: 8 progressively harder flows, each a single self-contained file with the topology drawn in the docstring, the design decisions annotated where they happen, and a runnable demo. All flows run on NVIDIA NIM's free tier, so the total cost of working through the whole thing is $0.

## LangGraph in 40 lines

The five concepts every flow here builds on:

**State.** A `TypedDict` shared by all nodes. Nodes never mutate it — they return partial updates.

**Reducers.** Each state key has a merge rule. Unannotated keys get *overwrite*. `Annotated[list, add_messages]` gets *append* (and replace-by-id, which powers the edit path in flow 05). `Annotated[list, operator.add]` gets *concatenate*, which is what makes parallel fan-out safe in flow 07. Most LangGraph confusion is reducer confusion.

**Nodes.** Plain functions (sync or async): take state, return an update. An LLM call, a tool executor, a pure-Python step — the graph does not care.

**Edges.** Static edges always fire. Conditional edges run a function on the state and return the next node's name — that's your `if`. A conditional edge that returns `Send` objects becomes a dynamic fan-out — that's your `map`.

**Checkpointers.** Pass one to `compile()` and the graph snapshots full state after every superstep, keyed by `thread_id`. This one mechanism buys persistence (flow 06), interrupts (flow 05), and time travel — a pause is just a checkpoint you haven't resumed.

**Interrupts.** `interrupt_before=["node"]` stops the graph before that node runs. Inspect the pending action with `get_state`, then approve (`invoke(None, config)`), edit (`update_state` with a same-id message), or reject (inject a `ToolMessage` with `as_node=...`).

## Quickstart

```bash
git clone https://github.com/AleBrito124356/langgraph-agent-flows
cd langgraph-agent-flows
pip install -r requirements.txt
cp .env.example .env   # then paste your key into .env
```

**Get a free NVIDIA API key (~2 minutes):** sign up at [build.nvidia.com](https://build.nvidia.com) (no credit card, free credits included), open any model page, click **Get API Key**, and copy the key starting with `nvapi-` into `NVIDIA_API_KEY` in `.env`. The default model is `meta/llama-3.3-70b-instruct`; override with `NIM_MODEL`.

```bash
python main.py       # list all 8 flows
python main.py 01    # run one
```

## The 8 flows

| # | Flow | Topology | Key API | Reach for it when |
|---|------|----------|---------|-------------------|
| 01 | Basic graph | linear + branch | `StateGraph`, `add_messages` | intent routing, triage |
| 02 | Tool agent | ReAct loop | `bind_tools`, `ToolNode` | one agent needing capabilities |
| 03 | Supervisor team | hub and spokes | structured routing | multi-skill deliverables |
| 04 | Reflection loop | cycle + gate | conditional edge + counter | output with a quality bar |
| 05 | Human-in-the-loop | interrupted loop | `interrupt_before`, `update_state` | sensitive side effects |
| 06 | Persistent memory | linear + DB | `SqliteSaver`, `thread_id` | multi-session assistants |
| 07 | Parallel fan-out | map-reduce | `Send`, `operator.add` reducer | N independent subtasks |
| 08 | Streaming | linear, observed | `astream_events` v2 | anything user-facing |

### 01 — Basic graph: state, reducers, conditional edge

The hello world that actually explains reducers — why `kind` overwrites while `messages` appends, and why nodes return updates instead of mutating.

```mermaid
graph LR
    S((START)) --> C[classify]
    C -->|question| A[answer] --> E((END))
    C -->|smalltalk| E
```

```bash
python main.py 01
#   [classify] kind='question'
#   [answer] reply="Indexes let the engine binary-search a B-tree instead of..."
```

### 02 — Tool agent: the ReAct loop built by hand

What `create_react_agent` generates, assembled manually: agent node with bound tools, a conditional edge on `tool_calls`, a `ToolNode`, and the loop back. Three real tools (`@tool`): a safe AST calculator, UTC clock, text stats.

```mermaid
graph LR
    S((START)) --> A[agent]
    A -->|tool_calls| T[tools] --> A
    A -->|no tool_calls| E((END))
```

```bash
python main.py 02
# [agent] -> tool call: calculator({'expression': '(1234 * 5678) % 97'})
# [tools] 26
# [agent] (1234 * 5678) % 97 = 26. The sentence has 7 words.
```

### 03 — Supervisor team: researcher / writer / critic

A routing LLM emits a structured `RouteDecision` (a `Literal`, so bad routes fail at parse time, not at runtime) and a `visits` budget in state force-finishes runaway loops.

```mermaid
graph TD
    S((START)) --> SUP[supervisor]
    SUP -->|route| R[researcher] --> SUP
    SUP -->|route| W[writer] --> SUP
    SUP -->|route| C[critic] --> SUP
    SUP -->|FINISH| E((END))
```

```bash
python main.py 03
# [supervisor] -> researcher (Need facts before drafting)
# [supervisor] -> writer (Notes are sufficient for a first draft)
# [supervisor] -> critic (Draft ready for review)
# [supervisor] -> FINISH (Critic reports no blocking issues)
```

### 04 — Reflection loop: generate, critique, revise

Generator and reflector alternate until a structured `Verdict(approved, feedback)` passes the quality gate — or the `revision` counter hits `MAX_REVISIONS`. An unbounded reflection loop is a bug, not a feature.

```mermaid
graph LR
    S((START)) --> G[generate] --> R[reflect]
    R -->|not approved, budget left| G
    R -->|approved or budget spent| E((END))
```

```bash
python main.py 04
# [generate] draft v1: ...
# [reflect] NEEDS WORK: Hook is generic; 71 words vs 60 requested.
# [generate] draft v2: ...
# [reflect] APPROVED: Tight, concrete, on length.
```

### 05 — Human-in-the-loop: interrupt before the refund fires

Safe tools run freely; `issue_refund` is behind `interrupt_before=["sensitive_tools"]`. The CLI shows all three resume paths: **approve** (`invoke(None)`), **edit** (replace the tool call via `update_state` with a same-id message), **reject** (inject a refusal `ToolMessage` as the tool node).

```mermaid
graph LR
    S((START)) --> A[agent]
    A --> ST[safe_tools] --> A
    A -.->|INTERRUPT| SE[sensitive_tools] --> A
    A --> E((END))
```

```bash
python main.py 05
# === INTERRUPT: sensitive tool call pending ===
#     tool: issue_refund
#     args: {'order_id': 'A-1001', 'amount': 129.99}
# [a]pprove / [e]dit amount / [r]eject >
```

### 06 — Persistent memory: conversations that survive restarts

Swap `MemorySaver` for `SqliteSaver` and every turn is checkpointed to `checkpoints.sqlite` per `thread_id`. Kill the process, run again, and the thread resumes with full recall.

```mermaid
graph LR
    S((START)) --> C[chat] --> E((END))
    C <-->|checkpoints| DB[(checkpoints.sqlite)]
```

```bash
python main.py 06 --thread alice
# thread 'alice' resumed: 4 prior messages
# you > what's my favorite language?
# assistant > You told me it's Rust.
```

### 07 — Parallel fan-out: map-reduce with the Send API

A planner emits 3-5 subtopics; a conditional edge returns one `Send` per subtopic, so the research node runs N times in parallel with branch-local state. Results merge through an `operator.add` reducer; the synthesizer runs only after the implicit fan-in barrier.

```mermaid
graph TD
    S((START)) --> P[plan]
    P -->|"Send x N"| R1[research] & R2[research] & R3[research]
    R1 & R2 & R3 --> SY[synthesize] --> E((END))
```

```bash
python main.py 07 "self-hosting open-weight LLMs"
# [plan] 4 subtopics: ...
# [research] done: hardware requirements
# [research] done: quantization tradeoffs
# ...
# --- report (4 branches merged) ---
```

### 08 — Streaming: tokens and node progress, live

`astream_events(version="v2")` yields typed events for everything inside the graph: node banners from `on_chain_start`/`on_chain_end`, a typewriter feed from `on_chat_model_stream`. The same stream is what you'd forward over SSE in a real backend.

```mermaid
graph LR
    S((START)) --> O[outline] --> W[write] --> E((END))
```

```bash
python main.py 08
# --- node: outline ---------------------
# 1. Novelty is a liability in production...
# --- node: write -----------------------
# Boring technology wins because... (tokens render live)
```

## Project structure

```
langgraph-agent-flows/
├── main.py                        # CLI runner: python main.py 03
├── src/
│   ├── llm.py                     # ChatOpenAI factory -> NVIDIA NIM
│   ├── flow_01_basic_graph.py
│   ├── flow_02_tool_agent.py
│   ├── flow_03_supervisor_team.py
│   ├── flow_04_reflection_loop.py
│   ├── flow_05_human_in_the_loop.py
│   ├── flow_06_persistent_memory.py
│   ├── flow_07_parallel_fanout.py
│   └── flow_08_streaming.py
├── .env.example
├── requirements.txt
└── LICENSE
```

## A note on versions

Requirements pin `langgraph>=0.2.60`. The APIs used here — `StateGraph`, `add_messages`, `ToolNode`, `Send`, `interrupt_before`, checkpointers — are the stable core and carry through the 0.3/0.6/1.x lines unchanged. Two things worth knowing: `SqliteSaver` lives in the separate `langgraph-checkpoint-sqlite` package (a common import-error trap), and newer releases add a dynamic `interrupt()` + `Command(resume=...)` API that complements, not replaces, the static `interrupt_before` shown in flow 05. If an upgrade ever breaks an example, pin to the versions in `requirements.txt` and file an issue.

## Related projects

- [nim-agent-lab](https://github.com/AleBrito124356/nim-agent-lab) — the same agent patterns (ReAct, reflection, routing, guardrails) in pure Python, no framework — useful for understanding what LangGraph abstracts away.
- [rag-blueprints](https://github.com/AleBrito124356/rag-blueprints) — 8 RAG architectures from naive to agentic, runnable on free NIM embeddings + LLMs; pairs naturally with the fan-out flow.
- [deep-research-agent](https://github.com/AleBrito124356/deep-research-agent) — these topologies applied for real: an autonomous research CLI that plans, searches, cross-checks, and writes cited reports.
- [nim-free-api-quickstarts](https://github.com/AleBrito124356/nim-free-api-quickstarts) — minimal copy-paste examples for every free NIM capability, if you just need the endpoint mechanics.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Alejandro Brito.
