"""Client-side latency and throughput metrics for streamed LLM inference.

All measurements happen at the token-stream boundary on the client. Server-side
metrics (queue time, scheduler stats) are informative but not comparable across
backends, so they never feed the headline numbers.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field


@dataclass
class RequestTrace:
    """Timing trace for a single streamed completion."""

    prompt_tokens: int
    t_submit: float = 0.0
    t_first_token: float | None = None
    token_times: list[float] = field(default_factory=list)

    def start(self) -> None:
        self.t_submit = time.perf_counter()

    def on_token(self) -> None:
        now = time.perf_counter()
        if self.t_first_token is None:
            self.t_first_token = now
        self.token_times.append(now)

    @property
    def ttft_ms(self) -> float | None:
        if self.t_first_token is None:
            return None
        return (self.t_first_token - self.t_submit) * 1000.0

    @property
    def completion_tokens(self) -> int:
        return len(self.token_times)

    @property
    def decode_tps(self) -> float | None:
        """Steady-state decode throughput, excluding prefill.

        Measured from first token to last token, so a single-token response
        has no defined decode rate.
        """
        if len(self.token_times) < 2:
            return None
        span = self.token_times[-1] - self.token_times[0]
        if span <= 0:
            return None
        return (len(self.token_times) - 1) / span


@dataclass
class BenchSummary:
    ttft_p50_ms: float
    ttft_p99_ms: float
    decode_tps_p50: float
    aggregate_tps: float
    total_tokens: int
    wall_s: float
    failures: int


def summarize(traces: list[RequestTrace], wall_s: float, failures: int = 0) -> BenchSummary:
    """Collapse per-request traces into the headline numbers.

    Aggregate tok/s is total completion tokens over wall time — the only
    throughput number that survives contact with concurrency.
    """
    ttfts = sorted(t.ttft_ms for t in traces if t.ttft_ms is not None)
    decode = sorted(t.decode_tps for t in traces if t.decode_tps is not None)
    if not ttfts:
        raise ValueError("no successful requests to summarize")

    total_tokens = sum(t.completion_tokens for t in traces)
    return BenchSummary(
        ttft_p50_ms=_pct(ttfts, 0.50),
        ttft_p99_ms=_pct(ttfts, 0.99),
        decode_tps_p50=_pct(decode, 0.50) if decode else 0.0,
        aggregate_tps=total_tokens / wall_s if wall_s > 0 else 0.0,
        total_tokens=total_tokens,
        wall_s=wall_s,
        failures=failures,
    )


def _pct(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile on a pre-sorted list."""
    if not sorted_vals:
        raise ValueError("empty sample")
    idx = min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def stddev_or_zero(vals: list[float]) -> float:
    return statistics.stdev(vals) if len(vals) > 1 else 0.0
