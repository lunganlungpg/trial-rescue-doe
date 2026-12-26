"""Ways to repair a damaged trial: resow, measure more, or add a small bridging trial."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .trial import Diagnosis, Trial, components, diagnose, information, pair_variances

RIDGE = 1e-5  # makes the variance of a lost comparison very large instead of infinite


def _average(C: np.ndarray, v: int) -> float:
    """Average variance of a difference, with a tiny ridge."""
    G = np.linalg.inv(C + RIDGE * np.eye(v))
    return float(2 * (v * np.trace(G) - G.sum()) / (v * (v - 1)))


def _block(n: np.ndarray, ratio: float) -> np.ndarray:
    size = n.sum() + (1 / ratio if np.isfinite(ratio) else 0.0)
    return np.diag(n) - np.outer(n, n) / size if size > 0 else np.zeros((len(n),) * 2)


@dataclass(frozen=True)
class Repair:
    trial: Trial
    before: Diagnosis
    after: Diagnosis
    actions: tuple[str, ...]


def resow(t: Trial, plots: int, positions=None) -> Repair:
    """Which lost plots to sow again, and with what. The whole choice is improved by exchange.

    positions: the lost plots that can still be reached (default: all of them).
    """
    free = [int(i) for i in (np.where(t.alive == 0)[0] if positions is None else positions)]
    if any(t.alive[i] > 0 for i in free):
        raise ValueError("only lost plots can be sown again")
    plots, v = min(plots, len(free)), t.v
    N = np.zeros((int(t.block.max()) + 1, v))
    np.add.at(N, (t.block, t.treatment), t.alive)
    parts = [_block(n, t.ratio) for n in N]
    total = sum(parts)
    chosen: dict[int, int] = {}

    def best(open_plots):
        top = (np.inf, None, None)
        for b in {int(t.block[i]) for i in open_plots}:
            for a in range(v):
                n = N[b].copy()
                n[a] += 1
                x = _average(total - parts[b] + _block(n, t.ratio), v)
                if x < top[0] * (1 - 1e-12) or top[1] is None:
                    top = (x, b, a)
        return top

    def move(b, a, sign):
        nonlocal total
        N[b, a] += sign
        total = total - parts[b]
        parts[b] = _block(N[b], t.ratio)
        total = total + parts[b]

    def add():
        x, b, a = best([i for i in free if i not in chosen])
        i = next(i for i in free if i not in chosen and t.block[i] == b)
        chosen[i] = a
        move(b, a, 1)
        return x

    value = np.inf
    for _ in range(plots):
        value = add()
    improved = True
    while improved and chosen:
        improved = False
        for i, a in list(chosen.items()):
            del chosen[i]
            move(int(t.block[i]), a, -1)
            x = add()
            if x < value * (1 - 1e-9):
                value, improved = x, True
    treatment, alive = t.treatment.copy(), t.alive.copy()
    for i, a in chosen.items():
        treatment[i], alive[i] = a, 1
    new = replace(t, treatment=treatment, alive=alive)
    after = diagnose(new)
    before = diagnose(t)
    after = replace(after, planned=before.planned, planned_error_df=before.planned_error_df)
    text = tuple(
        f"sow {t.names[a]} on plot {i} in block {int(t.block[i])}"
        for i, a in sorted(chosen.items())
    )
    return Repair(new, before, after, text)


def bridge(t: Trial, blocks: int, size: int, rng: np.random.Generator, starts: int = 4):
    """The best small extra trial: `blocks` new blocks of `size` plots.

    Returns (diagnosis of both trials together, list of blocks with treatment names).
    """
    v = t.v
    old = information(t.treatment, t.block, t.alive, v, t.ratio)
    best = (np.inf, None)
    for s in range(starts):
        N = np.zeros((blocks, v))
        if s:  # the first start is greedy, the others are random
            for b in range(blocks):
                N[b, rng.choice(v, size, replace=size > v)] = 1
        C = old + sum(_block(n, t.ratio) for n in N)
        value = _average(C, v)
        filled = int(N.sum())
        while True:
            top = (value if filled == blocks * size else np.inf, None)
            for b in range(blocks):
                base = C - _block(N[b], t.ratio)
                full = N[b].sum() >= size
                if full and filled < blocks * size:
                    continue  # first fill all plots, then exchange
                for out in np.where(N[b] > 0)[0] if full else [None]:
                    n = N[b].copy()
                    if out is not None:
                        n[out] -= 1
                    for a in range(v):
                        if a == out:
                            continue
                        n[a] += 1
                        x = _average(base + _block(n, t.ratio), v)
                        n[a] -= 1
                        if x < top[0] * (1 - 1e-9):
                            top = (x, (b, out, a))
            if top[1] is None:
                break
            b, out, a = top[1]
            C -= _block(N[b], t.ratio)
            if out is not None:
                N[b, out] -= 1
            N[b, a] += 1
            C += _block(N[b], t.ratio)
            value, filled = top[0], int(N.sum())
        if value < best[0]:
            best = (value, N.copy())
    N = best[1]
    d = diagnose(t, extra=sum(_block(n, t.ratio) for n in N))
    names = [[t.names[a] for a in range(v) for _ in range(int(n[a]))] for n in N]
    return d, names


def smallest_bridge(
    t: Trial, size: int, rng: np.random.Generator, goal: float = 0.0, most: int = 12
):
    """The fewest new blocks that connect all treatments and reach `goal` of the planned precision."""
    for blocks in range(1, most + 1):
        d, names = bridge(t, blocks, size, rng)
        if d.connected and d.efficiency >= goal:
            return blocks, d, names
    return None


def fewest_plots_to_connect(t: Trial, size: int) -> tuple[int, int]:
    """(blocks, plots) that any extra trial needs at least to reconnect g groups.

    A block joins the groups it contains, so it lowers their number by at most size - 1.
    """
    g = int(components(information(t.treatment, t.block, t.alive, t.v, t.ratio)).max()) + 1
    if g == 1:
        return 0, 0
    blocks = int(np.ceil((g - 1) / (size - 1)))
    return blocks, g - 1 + blocks


def resample(
    t: Trial, samples: int, noise: float, most: int | None = None
) -> tuple[np.ndarray, float, float]:
    """Spread a number of samples (for example leaves) over the surviving plots.

    noise: variance between samples in a plot divided by the variance between plots.
    A plot with m samples has the weight (1 + noise) / (1 + noise / m), relative to one
    sample. Returns samples per plot, and the average variance with these samples and with
    equal numbers, relative to the plot variance.
    """
    on = np.where(t.alive > 0)[0]
    if samples < len(on):
        raise ValueError("every surviving plot needs at least one sample")
    m = np.zeros(len(t.block), int)
    m[on] = 1
    limit = np.full(len(m), most or samples)

    def weight(k):
        with np.errstate(divide="ignore"):
            return np.where(k > 0, 1 / (1 + noise / np.maximum(k, 1e-300)), 0.0)

    def value(k):
        C = information(t.treatment, t.block, weight(k), t.v, t.ratio)
        V = pair_variances(C)[np.triu_indices(t.v, 1)]
        return float(V[np.isfinite(V)].mean())

    def slope(k):
        """Decrease of the average variance for one more sample in each plot."""
        w = weight(k)
        C = information(t.treatment, t.block, w, t.v, t.ratio)
        G = np.linalg.inv(C + RIDGE * np.eye(t.v))
        N = np.zeros((int(t.block.max()) + 1, t.v))
        np.add.at(N, (t.block, t.treatment), w)
        size = N.sum(1) + (1 / t.ratio if np.isfinite(t.ratio) else 0)
        mean = N / np.where(size > 0, size, 1)[:, None]
        D = np.eye(t.v)[t.treatment] - mean[t.block]
        H = D @ G
        return (t.v * (H**2).sum(1) - H.sum(1) ** 2) * (weight(k + 1) - w)

    for _ in range(samples - len(on)):
        s = np.where((m > 0) & (m < limit), slope(m), -1)
        if s.max() <= 0:
            break
        m[int(s.argmax())] += 1
    improved = True
    while improved:  # move single samples while that helps
        improved = False
        up = np.where((m > 0) & (m < limit), slope(m), -1)
        down = np.where(m > 1, slope(np.maximum(m - 1, 1)), np.inf)
        i, j = int(up.argmax()), int(down.argmin())
        if i != j and up[i] > down[j] * (1 + 1e-9):
            k = m.copy()
            k[i] += 1
            k[j] -= 1
            if value(k) < value(m) - 1e-12:
                m, improved = k, True
    equal = np.zeros(len(m))
    equal[on] = samples / len(on)
    return m, value(m), value(equal)
