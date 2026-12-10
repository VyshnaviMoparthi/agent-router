"""Lightweight tracing and Prometheus-style metrics (no extra dependencies)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel


class Span(BaseModel):
    name: str
    duration_ms: float
    status: str = "ok"
    detail: str | None = None


class Tracer:
    def __init__(self) -> None:
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str) -> Iterator[Span]:
        start = time.perf_counter()
        span = Span(name=name, duration_ms=0.0)
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.detail = type(exc).__name__
            raise
        finally:
            span.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.spans.append(span)


class Metrics:
    """Thread-safe counters and latency sums, rendered in Prometheus text format."""

    BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str], int] = defaultdict(int)  # (agent, method)
        self.tool_calls: dict[tuple[str, str], int] = defaultdict(int)  # (tool, ok)
        self.errors = 0
        self.latency_buckets = [0] * len(self.BUCKETS)
        self.latency_sum = 0.0
        self.latency_count = 0

    def observe_request(self, agent: str, method: str, latency_s: float) -> None:
        with self._lock:
            self.requests[(agent, method)] += 1
            self.latency_sum += latency_s
            self.latency_count += 1
            for i, bound in enumerate(self.BUCKETS):
                if latency_s <= bound:
                    self.latency_buckets[i] += 1

    def observe_tool(self, tool: str, ok: bool) -> None:
        with self._lock:
            self.tool_calls[(tool, str(ok).lower())] += 1

    def observe_error(self) -> None:
        with self._lock:
            self.errors += 1

    def render(self) -> str:
        with self._lock:
            out = ["# TYPE agent_router_requests_total counter"]
            for (agent, method), n in sorted(self.requests.items()):
                out.append(
                    f'agent_router_requests_total{{agent="{agent}",route_method="{method}"}} {n}'
                )
            out.append("# TYPE agent_router_tool_calls_total counter")
            for (tool, ok), n in sorted(self.tool_calls.items()):
                out.append(f'agent_router_tool_calls_total{{tool="{tool}",ok="{ok}"}} {n}')
            out.append("# TYPE agent_router_errors_total counter")
            out.append(f"agent_router_errors_total {self.errors}")
            out.append("# TYPE agent_router_request_seconds histogram")
            for bound, n in zip(self.BUCKETS, self.latency_buckets, strict=True):
                out.append(f'agent_router_request_seconds_bucket{{le="{bound}"}} {n}')
            out.append(f'agent_router_request_seconds_bucket{{le="+Inf"}} {self.latency_count}')
            out.append(f"agent_router_request_seconds_sum {round(self.latency_sum, 6)}")
            out.append(f"agent_router_request_seconds_count {self.latency_count}")
            return "\n".join(out) + "\n"
