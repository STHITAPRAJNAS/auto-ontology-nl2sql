"""Paired comparison of two systems' per-question results (jsonl with question_id + exact_ex).

    python benchmarks/compare_runs.py A.jsonl B.jsonl [--name-a ours --name-b baseline]

Reports accuracy with Wilson 95% CIs on the questions both runs scored, and an exact McNemar
test on the discordant pairs (A right/B wrong vs A wrong/B right). Rows whose error mentions a
rate limit or quota are dropped from both sides, since they say nothing about the system.
"""

from __future__ import annotations

import argparse
import json
import math


def load(path: str) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        err = str(r.get("error") or "")
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "rate_limit" in err:
            continue
        out[str(r.get("question_id", r.get("i")))] = r
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: dict, b: dict) -> dict:
    keys = sorted(a.keys() & b.keys())
    n = len(keys)
    ka = sum(int(a[k]["exact_ex"]) for k in keys)
    kb = sum(int(b[k]["exact_ex"]) for k in keys)
    only_a = sum(1 for k in keys if a[k]["exact_ex"] and not b[k]["exact_ex"])
    only_b = sum(1 for k in keys if b[k]["exact_ex"] and not a[k]["exact_ex"])
    return {"n_paired": n, "acc_a": ka / max(1, n), "ci_a": wilson(ka, n),
            "acc_b": kb / max(1, n), "ci_b": wilson(kb, n), "a_only_right": only_a,
            "b_only_right": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a"), ap.add_argument("b")
    ap.add_argument("--name-a", default="A"), ap.add_argument("--name-b", default="B")
    args = ap.parse_args()
    r = compare(load(args.a), load(args.b))
    fmt = lambda acc, ci: f"{100*acc:.1f}% (95% CI {100*ci[0]:.1f}-{100*ci[1]:.1f})"  # noqa: E731
    print(f"paired questions: {r['n_paired']}")
    print(f"{args.name_a}: {fmt(r['acc_a'], r['ci_a'])}")
    print(f"{args.name_b}: {fmt(r['acc_b'], r['ci_b'])}")
    print(f"only {args.name_a} right: {r['a_only_right']}, only {args.name_b} right: {r['b_only_right']}, "
          f"McNemar exact p = {r['mcnemar_p']:.4f}")
    print(json.dumps(r))


if __name__ == "__main__":
    main()
