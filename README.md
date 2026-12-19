# Agent Router

[![CI](https://github.com/VyshnaviMoparthi/agent-router/actions/workflows/ci.yml/badge.svg)](https://github.com/VyshnaviMoparthi/agent-router/actions/workflows/ci.yml)
[![CodeQL](https://github.com/VyshnaviMoparthi/agent-router/actions/workflows/codeql.yml/badge.svg)](https://github.com/VyshnaviMoparthi/agent-router/actions/workflows/codeql.yml)

A production-style **multi-agent service** for supply chain questions. A routing agent reads each
message and sends it to the right specialist agent. Each specialist plans tool calls, runs them
safely, and writes the answer.

```
"Where is PO-5002?"            -> orders agent    -> get_order
"Which items are low on stock?" -> inventory agent -> low_stock
"Forecast eggs next 3 weeks"    -> forecast agent  -> forecast_demand
"What is safety stock?"         -> knowledge agent -> search_faq
```

It runs **fully offline** with no API key (rule-based mode), and switches to an LLM with one
setting. Any OpenAI-compatible API works (OpenAI, Azure proxy, vLLM, Ollama).

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /v1/chat| API[FastAPI<br/>auth · rate limit · request id]
    API --> O[Orchestrator<br/>sessions · tracing · metrics]
    O --> R{Router agent}
    R -->|LLM, if confident| A
    R -->|keywords + entities| A
    R -->|follow-up| A
    subgraph A[Specialist agents]
      I[inventory]
      OR[orders]
      F[forecast]
      K[knowledge]
    end
    A --> T[Tool registry<br/>validation · timeouts · error capture]
    T --> D[(Data store)]
```

### How a request flows

1. **API layer** checks the API key, applies the rate limit, and tags the request with an id.
2. **Router** picks an agent:
   - LLM classification, used only if it names a real agent above the confidence threshold
   - otherwise keyword + entity scoring (SKU ids, PO ids, domain words)
   - follow-up with no clear signal goes back to the last agent in the session ("sticky")
   - otherwise the default agent
3. **Agent** plans tool calls with the LLM. The plan is validated: an agent can only call
   **its own** tools, max 3 calls. If the plan is bad, it uses rule-based planning instead.
4. **Tools** validate arguments with Pydantic, run with a timeout, and never crash the request.
5. **Agent** writes the answer from tool results only (LLM, or a template if the LLM is off).
6. **Orchestrator** saves the turn to the session and records trace spans and metrics.

### What's built in

| Area | What's included |
| --- | --- |
| Reliability | LLM retries with exponential backoff + jitter, tool timeouts, graceful fallback at every LLM step |
| Safety | Agents restricted to their own tools, strict tool arg validation, input size limit, session id validation |
| Security | API key auth (constant-time compare), per-key/IP token-bucket rate limiting, non-root Docker user |
| Observability | JSON logs with request id, per-request trace spans in the response, Prometheus `/metrics` |
| Ops | `/health` and `/ready` probes, Docker healthcheck, multi-stage image, env-based config |
| Quality | Tests for tools, routing, agents, API, LLM client; ruff, mypy (strict), CI on 3.11 and 3.12, container smoke test |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# ask one question from the terminal
python -m agent_router ask "Which items are low on stock?"

# run the API
python -m agent_router serve
# open http://localhost:8000/docs
```

With Docker:

```bash
cp .env.example .env
docker compose up --build
```

### Example

```bash
curl -s localhost:8000/v1/chat \
  -H 'content-type: application/json' \
  -d '{"message": "Forecast demand for SKU-1002 next 3 weeks"}'
```

```json
{
  "agent": "forecast",
  "answer": "SKU-1002 forecast for the next 3 week(s): 266, 279, 292 units (trend up, +12.67 per week; 4-week moving average + linear trend). Current stock covers about 0.36 week(s).",
  "route": {"agent": "forecast", "confidence": 1.0, "method": "keyword", "reason": "..."},
  "planned_by": "rules",
  "answered_by": "template",
  "tool_calls": [{"tool": "forecast_demand", "ok": true, "duration_ms": 0.1, "...": "..."}],
  "trace": [{"name": "route", "duration_ms": 0.2}, {"name": "agent.forecast", "duration_ms": 0.4}],
  "session_id": "4f1c...",
  "request_id": "9a2e...",
  "latency_ms": 1.1
}
```

Send the same `session_id` back to keep the conversation going.

### Use a real LLM

```bash
export AGENT_ROUTER_LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
# optional: any OpenAI-compatible server
export AGENT_ROUTER_OPENAI_BASE_URL=http://localhost:11434/v1
export AGENT_ROUTER_OPENAI_MODEL=llama3.1
```

## API

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/v1/chat` | `{"message": "...", "session_id": "optional", "agent": "optional override"}` |
| GET | `/v1/agents` | Lists agents and their tools |
| DELETE | `/v1/sessions/{id}` | Ends a session |
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness: LLM provider, agents, active sessions |
| GET | `/metrics` | Prometheus metrics |

Set `AGENT_ROUTER_API_KEYS=key1,key2` to require an `X-API-Key` header. All settings are in
[`.env.example`](.env.example).

## Project layout

```
src/agent_router/
  api/app.py          FastAPI app: auth, rate limit, request id, endpoints
  orchestrator.py     session -> route -> agent -> save, tracing + metrics
  router.py           routing agent (LLM + keyword + sticky + default)
  agents/             base agent (plan -> tools -> answer) and specialists
  tools/              tool registry, safe execution, built-in tools
  llm/                LLM interface, OpenAI-compatible client, offline clients
  data_store.py       data access (swap for your WMS / ERP / database)
  sessions.py         session store with TTL (swap for Redis when scaling out)
  observability.py    trace spans and Prometheus metrics
  ratelimit.py        token-bucket rate limiter
data/sample_data.json sample inventory, orders, sales history, FAQ
tests/                pytest suite
```

## Adding a new agent

1. Add tools in `tools/builtin.py` (a Pydantic args model + a function).
2. Subclass `BaseAgent` in `agents/specialists.py`: set `name`, `description`, `keywords`,
   `tool_names`, and write `fallback_plan` and `format_answer`.
3. Register it in `agents/__init__.py`. The router picks it up automatically.

## Development

```bash
make lint        # ruff
make typecheck   # mypy --strict
make test        # pytest with coverage
```

## Limitations

This is a portfolio project. It hasn't run in production or with real users.

- Sessions and rate limits are in memory, so they're per replica. For more than one replica,
  they'd need to move to Redis (same interface).
- The data is a small sample JSON file, not a real warehouse or ERP system.
- In offline mode the router uses keywords and entity patterns, so it only handles the kinds of
  questions it was written for. The LLM mode is more flexible but hasn't been evaluated on real traffic.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch, pull request and release workflow.

## License

MIT
