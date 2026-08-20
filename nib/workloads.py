"""Workload generators — the shape of the traffic matters more than the model.

Each generator yields (prompt_token_count, max_new_tokens) pairs drawn from
distributions that mimic a real traffic class. Prompts are synthesized to hit
the target token count exactly against the model's own tokenizer, so prefill
cost is controlled rather than approximated.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    prompt_mu: float      # lognormal mean of ln(prompt_tokens)
    prompt_sigma: float
    gen_lo: int           # uniform generation-length band
    gen_hi: int
    prompt_cap: int = 8192


PRESETS: dict[str, WorkloadSpec] = {
    # Interactive chat: mostly short prompts, occasional long pastes.
    "chat": WorkloadSpec("chat", prompt_mu=6.2, prompt_sigma=0.8, gen_lo=64, gen_hi=512),
    # RAG: fat prefill, thin decode. This is where naive batching dies.
    "rag": WorkloadSpec("rag", prompt_mu=8.1, prompt_sigma=0.5, gen_lo=32, gen_hi=192),
    # Code generation: KV cache grows the whole request lifetime.
    "codegen": WorkloadSpec("codegen", prompt_mu=6.8, prompt_sigma=0.6, gen_lo=256, gen_hi=1536),
}


def generate(spec: WorkloadSpec, n: int, seed: int = 1337) -> Iterator[tuple[int, int]]:
    """Yield n (prompt_tokens, max_new_tokens) pairs, deterministically."""
    rng = random.Random(seed)
    for _ in range(n):
        p = int(math.exp(rng.gauss(spec.prompt_mu, spec.prompt_sigma)))
        p = max(8, min(p, spec.prompt_cap))
        g = rng.randint(spec.gen_lo, spec.gen_hi)
        yield p, g


def from_jsonl(path: str) -> Iterator[tuple[str, int]]:
    """Custom workload: JSONL of {"prompt": str, "max_tokens": int}.

    Unlike presets, these carry literal prompt text — used when you want to
    replay production traffic instead of a synthetic shape.
    """
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            try:
                yield row["prompt"], int(row["max_tokens"])
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: bad workload row: {e}") from e


def synthesize_prompt(token_count: int, tokenizer) -> str:
    """Build a prompt that tokenizes to exactly `token_count` tokens.

    Binary-searches a repeated filler phrase, then pads with single-token
    pieces. Exactness matters: a 5% prompt-length error is a 5% prefill-cost
    error, which is larger than the differences we're trying to measure.
    """
    filler = "The quick brown fox jumps over the lazy dog. "
    lo, hi = 1, max(2, token_count)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer.encode(filler * mid)) <= token_count:
            lo = mid
        else:
            hi = mid - 1
    prompt = filler * lo
    while len(tokenizer.encode(prompt)) < token_count:
        prompt += " ok"
    return prompt
