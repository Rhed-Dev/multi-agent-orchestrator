# Multi-Agent Orchestrator

**A framework for agent-to-agent AI workflows: typed message bus, coordination patterns, full execution traces.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![asyncio](https://img.shields.io/badge/concurrency-asyncio-blue)
![CI](https://img.shields.io/badge/CI-ruff%20%7C%20mypy%20%7C%20pytest-success)
![License](https://img.shields.io/badge/License-MIT-yellow)

Most "multi-agent" demos are a loop that pastes one model's output into another model's prompt. That works until it doesn't: a malformed handoff silently corrupts the run, a wedged agent stalls everything, and when the result is wrong there is no record of *which* agent spent *which* tokens deciding *what*. This project is a from-scratch orchestration framework that treats agent coordination as a distributed-systems problem: agents exchange **schema-validated messages** over an **async message bus**, coordination patterns (pipeline, debate, supervisor) are **composable classes** with explicit timeout/retry semantics, and every step of every run is recorded as a **span tree** with per-agent token and dollar accounting.

**Why not LangChain?** Deliberately. Wrapping a framework teaches you its API; building the substrate teaches you the actual problems — backpressure on agent mailboxes, fencing stale results from timed-out workers, testing stochastic systems deterministically, attributing cost per agent. The whole core is ~3,000 lines of typed Python with five direct dependencies, so every behaviour in this repo is explainable down to the line.

---

## Features

- **Agent core** — An `Agent` is a role + system prompt + tool allowlist + scratchpad memory. Its `respond()` runs the full completion/tool loop against any provider, records nested trace spans, and charges every call to a cost ledger.
- **Typed agent-to-agent messages** — Agents communicate via pydantic models (`TaskAssignment`, `FindingsReport`, `Argument`, `Verdict`, `WorkResult`, `FinalAnswer`) wrapped in addressed `Envelope`s on a discriminated union, so malformed handoffs fail validation at the boundary instead of poisoning downstream prompts.
- **Message bus with backpressure** — Mailbox-style bus behind a `Bus` protocol: the in-process backend uses bounded `asyncio.Queue`s (producers block when a consumer falls behind); a Redis backend with identical semantics runs agents across processes.
- **Three coordination patterns** — `Pipeline` (planner → researcher → writer with bus handoffs), `Debate` (pro/con argue N rounds, a judge returns a parsed verdict), and `Supervisor` (decompose → dispatch → collect with per-attempt timeouts, bounded retries, worker failover, and stale-result fencing). Each is a composable class, not a script.
- **Schema-validated tools** — A tool registry derives JSON schemas from pydantic argument models and validates every call before execution: an AST-allowlisted calculator (no `eval`), a `file_read` sandboxed to a workdir (traversal rejected), and `web_search` behind a backend protocol (deterministic `FakeSearch` by default, Brave API with a key).
- **Provider adapters behind one protocol** — `OpenAIProvider` and `AnthropicProvider` are thin httpx adapters with pure, offline-testable payload builders; `FakeLLM` is a scriptable, deterministic provider used by all tests *and* the offline demo. Token usage and USD cost are tracked per agent per run with `Decimal` math from an in-code pricing table.
- **Full observability** — Every run produces a span tree (`run → agent → step → llm/tool`) with timings, tokens, and cost, persisted as JSONL. `GET /runs/{id}/trace` returns the tree; a `replay` CLI pretty-prints any stored trace.
- **HTTP API with live events** — FastAPI service: create runs, poll status, stream span events live over SSE, fetch the trace tree.

## Architecture

```mermaid
flowchart LR
    subgraph API["FastAPI service"]
        EP["POST /runs<br/>GET /runs/:id<br/>GET /runs/:id/events (SSE)<br/>GET /runs/:id/trace"]
        RM["RunManager"]
    end

    subgraph Core["Orchestration core"]
        PAT["Patterns<br/>Pipeline / Debate / Supervisor"]
        AG["Agents<br/>role · prompt · tools · scratchpad"]
        BUS["Bus protocol<br/>InMemoryBus / RedisBus"]
        MSG["Typed messages<br/>Envelope + discriminated union"]
    end

    subgraph Providers["LLMProvider protocol"]
        OAI["OpenAIProvider"]
        ANT["AnthropicProvider"]
        FAKE["FakeLLM (deterministic)"]
    end

    subgraph Tools["ToolRegistry"]
        CALC["calculator (AST allowlist)"]
        FR["file_read (sandboxed)"]
        WS["web_search<br/>FakeSearch / BraveSearch"]
    end

    subgraph Obs["Observability"]
        TR["TraceRecorder<br/>span tree + JSONL"]
        CL["CostLedger<br/>tokens + USD per agent"]
    end

    EP --> RM --> PAT
    PAT --> AG
    PAT <--> BUS
    BUS --- MSG
    AG --> Providers
    AG --> Tools
    AG --> TR
    AG --> CL
    TR -. span events .-> RM
```

A run flows top to bottom: the API (or CLI) builds a pattern; the pattern wires agents to the bus; agents call providers and tools; every step lands in the trace recorder and cost ledger, and span events stream back out over SSE as they happen.

## Tech stack

| Technology | Role | Why |
|---|---|---|
| Python 3.12 + asyncio | Concurrency substrate | Agent mailboxes, worker loops, and timeouts map directly onto tasks, queues, and `wait_for` |
| pydantic v2 | Message/tool/API schemas | One validation layer for bus messages, tool arguments, and HTTP bodies; `extra="forbid"` everywhere |
| FastAPI | HTTP service | Async-native, pydantic-integrated; SSE via a plain streaming response |
| httpx | Provider + search HTTP | One async client for OpenAI, Anthropic, and Brave adapters — no vendor SDK lock-in |
| redis (redis-py) | Optional bus backend | Same mailbox semantics across processes via `LPUSH`/`BRPOP` |
| uv | Env + dependency management | Fast, reproducible `venv` + installs locally and in CI |
| pytest + pytest-asyncio | Tests | 61 async-heavy tests, all offline and deterministic |
| ruff + mypy (strict) | Quality gates | Lint and strict typing run identically locally and in CI |

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Rhed-Dev/multi-agent-orchestrator.git
cd multi-agent-orchestrator

make install   # uv venv + editable install with dev extras
make check     # ruff + mypy + pytest — all offline
make demo      # research pipeline end-to-end, no API keys needed
```

`make demo` runs the planner → researcher → writer pipeline on the deterministic `FakeLLM` (set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` to use real models instead) and prints the final answer, the trace tree, and the cost table. Real output:

```text
run:pipeline  [ok]  2.0ms
├── step:stage-0:planner  [ok]  0.3ms
│   └── agent:planner  [ok]  0.2ms
│       └── llm:fake-turbo  [ok]  0.1ms  tok=28/60  $0.000148
├── step:stage-1:researcher  [ok]  1.3ms
│   └── agent:researcher  [ok]  1.3ms
│       ├── llm:fake-turbo  [ok]  0.0ms  tok=114/9  $0.000132
│       ├── tool:web_search  [ok]  0.0ms
│       └── llm:fake-turbo  [ok]  0.0ms  tok=281/50  $0.000381
└── step:stage-2:writer  [ok]  0.1ms
    └── agent:writer  [ok]  0.0ms
        └── llm:fake-turbo  [ok]  0.0ms  tok=99/83  $0.000265

cost
------------------------------------------------------------
agent          calls   in_tok  out_tok          usd
planner            1       28       60     0.000148
researcher         2      395       59     0.000513
writer             1       99       83     0.000265
TOTAL              4      522      202     0.000926
```

The exact trace that produced this output is committed at [`examples/traces/pipeline_demo.jsonl`](examples/traces/pipeline_demo.jsonl) — replay it with:

```bash
make replay TRACE=examples/traces/pipeline_demo.jsonl
```

Other entry points:

```bash
make run                                          # start the HTTP API on :8000
.venv/bin/python -m multi_agent_orchestrator.cli demo --pattern debate --rounds 3
.venv/bin/python -m multi_agent_orchestrator.cli demo --pattern supervisor
docker compose up -d redis                        # optional: Redis bus backend
```

## Configuration

Everything is optional — with no environment at all, the framework runs fully offline. See [`.env.example`](.env.example).

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` / `OPENAI_MODEL` | Use OpenAI models for runs (default model `gpt-4o-mini`) |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | Use Anthropic models when no OpenAI key is set (default `claude-sonnet-4-6`) |
| `BRAVE_SEARCH_API_KEY` | Real `web_search` backend (deterministic `FakeSearch` otherwise) |
| `REDIS_URL` | Switch the bus to Redis (in-process queues otherwise) |
| `TRACE_DIR` | Where trace JSONL files are written (default `artifacts/traces`) |

## API and CLI reference

| Surface | Call | Description |
|---|---|---|
| HTTP | `POST /runs` | Start a run: `{"pattern": "pipeline" \| "debate" \| "supervisor", "task": "...", "rounds": 2, "max_attempts": 3, "timeout_s": 30}` → `202` with run id |
| HTTP | `GET /runs` | List runs with statuses |
| HTTP | `GET /runs/{id}` | Status plus the `PatternResult` (final answer, tokens, cost) when done |
| HTTP | `GET /runs/{id}/events` | Server-Sent Events: span start/end live, then `run_finished` |
| HTTP | `GET /runs/{id}/trace` | Full span tree with timings, tokens, cost |
| HTTP | `GET /health` | Liveness + version |
| CLI | `mao demo [--pattern P] [--task T] [--rounds N]` | Run a pattern end-to-end and print answer/trace/costs |
| CLI | `mao replay <trace.jsonl>` | Pretty-print a stored trace as a tree |
| CLI | `mao serve [--host H] [--port P]` | Start the FastAPI service |

## Implementation highlights

### A typed message protocol instead of free-text agent chatter

When agents pass prose to each other, every handoff is an implicit contract that nothing enforces — a researcher that returns an apology instead of findings still gets pasted into the writer's prompt. Here, everything on the bus is an `Envelope` whose payload is a discriminated union of pydantic models:

```python
AgentMessage = Annotated[
    TaskAssignment | FindingsReport | Argument | Critique | Verdict | WorkResult | FinalAnswer,
    Field(discriminator="type"),
]

class Envelope(StrictModel):
    id: str = Field(default_factory=new_id)
    sender: str
    recipient: str
    created_at: datetime = Field(default_factory=utcnow)
    message: AgentMessage
```

Recipients pattern-match on the concrete type (`isinstance(msg, WorkResult)`) and get guaranteed fields; `extra="forbid"` means a message with unexpected keys is rejected at validation rather than silently truncated. The same property makes the Redis backend trivial: envelopes round-trip through JSON and the discriminator reconstructs the right class — a fact pinned by a test, since the supervisor's retry bookkeeping (`subtask_id`, `attempt`) rides inside these payloads.

### Supervisor semantics: timeout, retry with failover, and attempt fencing

The supervisor is where this stops being a toy. Each subtask attempt is dispatched over the bus with a `(subtask_id, attempt)` identity and a deadline; retries rotate to the next worker so one wedged worker can't starve a subtask. The subtle bug this design closes: a worker that *times out* isn't *dead* — it may answer late, after its attempt has already been reassigned. Those stale results must not be mistaken for the current attempt's outcome:

```python
async def _await_result(self, subtask_id: str, attempt: int) -> WorkResult | None:
    """Wait for the matching WorkResult, fencing out stale attempts."""
    deadline = time.monotonic() + self._policy.timeout_s
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            envelope = await self._bus.receive(self._supervisor.name, timeout=remaining)
        except BusTimeoutError:
            return None
        message = envelope.message
        if (
            isinstance(message, WorkResult)
            and message.subtask_id == subtask_id
            and message.attempt == attempt
        ):
            return message
        # Stale result from a superseded attempt (or another subtask): drop it.
    return None
```

The test suite drives exactly this scenario: a worker scripted to take 1s against a 0.15s timeout, with a fast second worker — and asserts the result came from attempt 2 on the failover worker while the late answer was dropped.

### Deterministic testing of a stochastic system

You cannot assert "the supervisor retries exactly once" against GPT-4o. So every test and the demo run on `FakeLLM`, a real implementation of the provider protocol whose responses are scripted per agent — including tool calls, latency, and failures:

```python
class ScriptStep(BaseModel):
    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    delay_s: float = 0.0
    error: str = ""   # non-empty -> raise ProviderError instead of answering

provider = FakeLLM(script={
    "w1": [ScriptStep(error="transient backend failure"),
           ScriptStep(text="recovered on retry")],
})
```

Because the fake sits behind the same protocol as the real adapters, the tests exercise the *actual* orchestration code — bus delivery, span recording, cost ledger, retry loops — with only the nondeterminism removed. The vendor adapters themselves are factored so their pure parts (`build_payload` / `parse_response`) are unit-tested offline too; only the single `httpx.post` line is untested without a key.

### Cost accounting that survives an audit

Token costs are exact decimal fractions of a dollar; accumulating them as floats drifts. The ledger does all arithmetic in `Decimal` against an in-code pricing table, keyed per agent:

```python
def cost_of(model: str, usage: TokenUsage) -> Decimal:
    pricing = PRICING.get(model)
    if pricing is None:
        return ZERO
    return (
        Decimal(usage.input_tokens) * pricing.input_per_mtok
        + Decimal(usage.output_tokens) * pricing.output_per_mtok
    ) / _MTOK
```

The deliberate detail: the demo model `fake-turbo` is priced *non-zero* ($1/$2 per MTok), so cost-path arithmetic is exercised by every offline test, and `cost_of("fake-turbo", TokenUsage(1000, 500)) == Decimal("0.002")` is asserted exactly — not within an epsilon. Each completion is charged to the calling agent, which is what makes the demo's per-agent cost table (and the same data on every trace span) possible.

### Tracing with contextvars: zero plumbing in pattern code

Every span needs a parent, but threading a `parent_id` through every function ruins composability. The recorder keeps the current span in a `ContextVar`, so nesting follows the call structure automatically — across `await` points, and into `asyncio.create_task` children, which inherit a snapshot of the context:

```python
@contextmanager
def span(self, kind: SpanKind, name: str, **attrs: Any) -> Iterator[Span]:
    parent_id = _CURRENT_SPAN.get()
    ...
    token = _CURRENT_SPAN.set(span.id)
    try:
        yield span
        span.status = "ok"
    except BaseException as exc:
        span.status = "error"
        span.attrs.setdefault("error", repr(exc))
        raise
    finally:
        _CURRENT_SPAN.reset(token)
        span.ended_at = time.time()
        self._persist(span)
        self._notify("end", span)
```

Pattern code just writes `with recorder.span("step", "decompose"):` and the tree assembles itself — there is a test that spawns a child task and asserts its span parented correctly. Spans persist as one JSON line each on completion, so a crash mid-run still leaves a replayable partial trace, and the API's SSE stream is just this listener fanned out to subscriber queues.

### In-process vs Redis bus: one protocol, two delivery models

The bus is a small protocol, so patterns are transport-agnostic. The in-process backend uses *bounded* `asyncio.Queue`s — a deliberate backpressure choice (a producer outrunning a slow consumer blocks instead of growing memory), pinned by a test that watches a `send` block until the mailbox drains. The Redis backend uses lists (`LPUSH`/`BRPOP`) rather than pub/sub, because pub/sub is fire-and-forget: a message published while a worker is restarting is simply gone, which is unacceptable for `TaskAssignment`s. The tradeoff travels the other way too — Redis lists are unbounded, so backpressure becomes advisory and bounded-ness is instead enforced by the supervisor's retry policy capping outstanding work. Same interface, two consciously different consistency stories.

## Project structure

```
multi-agent-orchestrator/
├── src/multi_agent_orchestrator/
│   ├── agent.py            # Agent: completion/tool loop, allowlists, scratchpad
│   ├── messages.py         # typed message protocol + Envelope
│   ├── bus.py              # Bus protocol + InMemoryBus (backpressure)
│   ├── redis_bus.py        # RedisBus + bus_from_env
│   ├── demo.py             # offline scripts, pattern factory, run_demo
│   ├── cli.py              # demo / replay / serve
│   ├── patterns/           # base, pipeline, debate, supervisor
│   ├── providers/          # protocol, openai, anthropic, fake, pricing
│   ├── tools/              # registry, calculator, file_read, search
│   ├── tracing/            # spans, recorder, render
│   └── api/                # FastAPI app + RunManager (SSE fan-out)
├── tests/                  # 61 offline tests (bus, tools, providers, patterns, tracing, api, agent)
├── examples/traces/        # real committed demo trace (replayable)
├── .github/workflows/      # ci.yml: uv + ruff + mypy + pytest
├── Makefile                # install / lint / type / test / check / demo / run / replay
└── docker-compose.yml      # optional Redis for the RedisBus backend
```

## Testing

```bash
make test   # 61 tests, ~0.5s, zero network
```

The testing philosophy is the architecture: every external dependency (LLM APIs, web search, Redis) sits behind a protocol with a deterministic fake, and tests exercise real orchestration code through those fakes. No API keys, no network, no services, no mocks of internal code. Covered:

- **Patterns** — pipeline stage ordering and bus handoffs; debate round counts and verdict parsing (including the unparseable-verdict fallback); supervisor happy path, retry-on-error, timeout failover to a second worker, and run failure after retry exhaustion.
- **Bus** — FIFO delivery, mailbox isolation, receive timeouts, backpressure (a full mailbox blocks the producer), and envelope JSON round-trips preserving message types.
- **Tools** — schema validation rejects missing/extra/out-of-range arguments; the calculator refuses code execution and huge exponents; `file_read` rejects traversal and absolute escapes.
- **Providers & cost** — FakeLLM script routing and determinism; exact `Decimal` cost math; per-agent ledger accumulation; OpenAI/Anthropic payload building and response parsing for full tool loops.
- **Tracing** — contextvar nesting (including across task boundaries), error spans, JSONL round-trips, and full-tree integrity after a real pipeline run.
- **API** — run lifecycle, trace endpoint, SSE replay + live streaming + termination, 404s, and strict 422s on unknown fields.

## Roadmap

Honest gaps, roughly in the order I'd tackle them:

- **Streaming agent output** — SSE currently streams span events; streaming partial model tokens through the bus needs a chunked message type.
- **Run persistence** — runs live in memory; a SQLite-backed `RunManager` would let the API survive restarts (traces already persist as JSONL).
- **Redis bus integration tests** — the backend is implemented and serialization round-trips are tested, but CI doesn't spin up Redis; a compose-gated test job would close that.
- **Parallel pipeline stages** — fan-out/fan-in inside a pipeline stage (the supervisor already runs workers concurrently).
- **Budget enforcement** — the ledger *measures* spend; a policy that aborts a run at a cost ceiling is a natural next step.
- **OpenTelemetry export** — spans map 1:1 onto OTLP; an exporter would plug traces into Jaeger/Tempo.

## License

[MIT](LICENSE) — Copyright (c) 2026 John Rhed Atienza
