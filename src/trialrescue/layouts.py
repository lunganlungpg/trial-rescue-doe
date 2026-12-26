"""Example trials and typical damage."""

from __future__ import annotations

import numpy as np

from .trial import Trial


def complete_blocks(v: int, r: int, rng: np.random.Generator, wide: int | None = None) -> Trial:
    """Randomised complete blocks; every block is a rectangle of `wide` columns."""
    wide = wide or v
    t = np.concatenate([rng.permutation(v) for _ in range(r)])
    b = np.repeat(np.arange(r), v)
    inside = np.tile(np.arange(v), r)
    deep = -(-v // wide)
    return Trial(t, b, row=b * deep + inside // wide, column=inside % wide)


def resolvable(v: int, r: int, k: int, rng: np.random.Generator, tries: int = 4000) -> Trial:
    """Replicates that are split into incomplete blocks of k plots (v must be a multiple of k).

    Pairs of treatments that already share a block are avoided by exchanges.
    """
    if v % k:
        raise ValueError("v must be a multiple of k")
    s = v // k
    L = np.array([rng.permutation(v) for _ in range(r)]).reshape(r, s, k)
    M = np.zeros((v, v))

    def count(g, x):
        M[np.ix_(g, g)] += x

    for rep in L:
        for g in rep:
            count(g, 1)
    np.fill_diagonal(M, 0)
    for _ in range(tries if s > 1 else 0):
        q = rng.integers(r)
        a, b = rng.choice(s, 2, replace=False)
        i, j = rng.integers(k, size=2)
        x, y = L[q, a, i], L[q, b, j]
        A, B = np.delete(L[q, a], i), np.delete(L[q, b], j)
        # change of the sum of squared concurrences
        gain = (2 * M[y, A] + 1 - (2 * M[x, A] - 1)).sum() + (
            2 * M[x, B] + 1 - (2 * M[y, B] - 1)
        ).sum()
        if gain < 0 or (gain == 0 and rng.random() < 0.2):
            for g, u, w in ((A, x, y), (B, y, x)):
                M[u, g] -= 1
                M[g, u] -= 1
                M[w, g] += 1
                M[g, w] += 1
            L[q, a, i], L[q, b, j] = y, x
    t = L.reshape(-1)
    block = np.repeat(np.arange(r * s), k)
    return Trial(t, block, row=np.repeat(np.arange(r), v), column=np.tile(np.arange(v), r))


def damage(t: Trial, share: float, kind: str, rng: np.random.Generator) -> Trial:
    """Lose a share of the plots: 'scattered', 'patch' (flood), 'strip' or 'treatment'.

    'treatment': weak varieties die more often, so the losses are informative.
    """
    n = len(t.block)
    count = int(round(share * n))
    if kind == "scattered":
        score = rng.random(n)
    elif kind == "patch":  # the plots closest to a random point, distances scaled to the field
        r, c = t.row / max(t.row.max(), 1), t.column / max(t.column.max(), 1)
        i = rng.integers(n)
        score = np.hypot(r - r[i], c - c[i]) + 1e-6 * rng.random(n)
    elif kind == "strip":  # a path of the sprayer along the columns
        c0 = rng.integers(t.column.max() + 1)
        score = np.abs(t.column - c0) + rng.random(n) * 0.5
    elif kind == "treatment":
        weak = rng.normal(size=t.v)
        score = weak[t.treatment] + 0.7 * rng.normal(size=n)
    else:
        raise ValueError("kind is scattered, patch, strip or treatment")
    return t.lose(np.argsort(score)[:count])
