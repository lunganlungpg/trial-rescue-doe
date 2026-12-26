"""A block trial in which some plots are lost, and what can still be compared."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Trial:
    """treatment, block: one entry for each plot, labels can be text or numbers. alive: 1 for an intact plot, 0 for a lost one.

    A value between 0 and 1 is a damaged plot of which this share can still be measured.
    row, column: position in the field (optional, only used for losses in patches).
    ratio: variance between blocks divided by the variance within blocks. Infinity (the
    default) means that only comparisons within blocks are used.
    """

    treatment: np.ndarray
    block: np.ndarray
    alive: np.ndarray | None = None
    row: np.ndarray | None = None
    column: np.ndarray | None = None
    ratio: float = float("inf")
    names: tuple[str, ...] = field(default=())

    def __post_init__(self):
        t = np.asarray(self.treatment)
        if self.names:  # already coded: positions in `names`
            names = self.names
            if t.dtype.kind not in "iu" or t.min() < 0 or t.max() >= len(names):
                raise ValueError("with names, treatments are numbers from 0 to len(names) - 1")
        else:  # numbers are labels, too: entries 101 to 120 are 20 treatments
            names, t = np.unique(t if t.dtype.kind in "iu" else t.astype(str), return_inverse=True)
        b = np.unique(self.block, return_inverse=True)[1]
        put = lambda k, v: object.__setattr__(self, k, v)  # noqa: E731
        put("treatment", t.astype(int))
        put("block", b.astype(int))
        put("names", tuple(str(x) for x in names))
        a = np.ones(len(t)) if self.alive is None else np.asarray(self.alive, float)
        if a.shape != t.shape or np.any((a < 0) | (a > 1)):
            raise ValueError("alive needs one value between 0 and 1 for each plot")
        put("alive", a)
        if self.row is not None:
            put("row", np.asarray(self.row))
            put("column", np.asarray(self.column))

    @property
    def v(self) -> int:
        return len(self.names)

    def lose(self, plots) -> Trial:
        """The same trial after these plots (indices or a mask) are gone."""
        a = self.alive.copy()
        a[plots] = 0
        return replace(self, alive=a)

    def intact(self) -> Trial:
        return replace(self, alive=None)


def _share(text: str, line: int) -> float:
    """Which part of a plot is still there."""
    word = {"yes": 1.0, "y": 1.0, "true": 1.0, "no": 0.0, "n": 0.0, "false": 0.0}
    t = text.lower()
    try:
        return word[t] if t in word else float(t[:-1]) / 100 if t.endswith("%") else float(t)
    except ValueError:
        raise ValueError(
            f"line {line}: 'alive' needs 0, 1, yes, no or a share, not {text!r}"
        ) from None


def read_csv(path: str | Path, ratio: float = float("inf")) -> Trial:
    """Columns treatment and block; optional: alive (1, 0, yes, no or a share), row, column.

    Capital letters in the header do not matter. A share can be written as 0.4 or 40%.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items() if k is not None}
                for r in csv.DictReader(f)]  # fmt: skip
    for k in ("treatment", "block"):
        if not rows or k not in rows[0]:
            raise ValueError(f"{path} needs a line for each plot and a column '{k}'")
        if gap := [i for i, r in enumerate(rows, 2) if not r[k]]:
            raise ValueError(f"{path}, line {gap[0]}: '{k}' is empty")
    col = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    has = lambda k: k in rows[0]  # noqa: E731
    return Trial(
        col("treatment"),
        col("block"),
        np.array([_share(r["alive"], i) for i, r in enumerate(rows, 2)]) if has("alive") else None,
        col("row").astype(int) if has("row") else None,
        col("column").astype(int) if has("column") else None,
        ratio,
    )


def information(treatment, block, weight, v: int, ratio: float = float("inf")) -> np.ndarray:
    """C matrix of the treatments. weight: precision of each plot, relative to a whole one.

    A block with weights w contributes diag(w) - w w' / (sum(w) + 1 / ratio).
    """
    N = np.zeros((int(block.max()) + 1, v))
    np.add.at(N, (block, treatment), weight)
    size = N.sum(1) + (1 / ratio if np.isfinite(ratio) else 0.0)
    ok = size > 0
    return np.diag(N.sum(0)) - (N[ok].T / size[ok]) @ N[ok]


def components(C: np.ndarray) -> np.ndarray:
    """Number of the connected group of each treatment. Unobserved treatments stand alone.

    With random blocks (finite ratio) the rows of C have positive sums. Then the block means
    themselves link the treatments, and all observed ones form one group.
    """
    v, label = len(C), -np.ones(len(C), int)
    link = np.abs(C) > 1e-10
    free = C.sum(1) > 1e-10
    link |= free[:, None] & free[None, :]
    for s in range(v):
        if label[s] < 0:
            label[s], stack = label.max() + 1, [s]
            while stack:
                for j in np.where(link[stack.pop()] & (label < 0))[0]:
                    label[j] = label[s]
                    stack.append(j)
    return label


def pair_variances(C: np.ndarray) -> np.ndarray:
    """Variance of each treatment difference; inf if it cannot be estimated."""
    v, g = len(C), components(C)
    G = np.zeros((v, v))
    for k in range(g.max() + 1):
        at = np.where(g == k)[0]
        G[np.ix_(at, at)] = np.linalg.pinv(C[np.ix_(at, at)], hermitian=True, rcond=1e-10)
    d = np.diag(G)
    V = d[:, None] + d[None, :] - 2 * G
    V[g[:, None] != g[None, :]] = np.inf
    np.fill_diagonal(V, 0)
    return V


@dataclass(frozen=True)
class Diagnosis:
    lost: float  # share of the plots
    groups: tuple[tuple[str, ...], ...]  # treatments that can be compared with each other
    rank_loss: int
    gone: tuple[str, ...]  # treatments without any plot
    lost_pairs: int
    pairs: int
    variance: float  # average over the pairs that remain, in units of the plot variance
    planned: float  # the same for the intact trial
    weakest: tuple[str, str, float]
    error_df: int
    planned_error_df: int

    @property
    def connected(self) -> bool:
        return len(self.groups) == 1

    @property
    def efficiency(self) -> float:
        """Precision of an average comparison, relative to the plan. 0 if pairs are lost."""
        return self.planned / self.variance if self.connected else 0.0

    def __str__(self) -> str:
        out = [
            f"{self.lost:.0%} of the plots are lost, {self.error_df} error degrees of freedom remain (planned: {self.planned_error_df})."
        ]
        if self.gone:
            out.append(f"Without any plot: {', '.join(self.gone)}.")
        if self.connected:
            out.append(
                f"All {self.pairs} comparisons can still be made, with {self.efficiency:.0%} of the planned precision."
            )
        else:
            out.append(f"{self.lost_pairs} of {self.pairs} comparisons can no longer be made within blocks. Groups: "
                       + " | ".join(", ".join(g) for g in self.groups) + ".")  # fmt: skip
        a, b, x = self.weakest
        if np.isfinite(x):
            out.append(
                f"Weakest remaining comparison: {a} with {b}, {x / self.planned:.1f} times the planned variance."
            )
        return "\n".join(out)


def _error_df(t: Trial, alive: np.ndarray, C: np.ndarray) -> int:
    on = alive > 0
    fixed = len(np.unique(t.block[on])) + int(np.linalg.matrix_rank(C, tol=1e-9))
    return int(on.sum()) - fixed


def diagnose(t: Trial, extra: np.ndarray | None = None) -> Diagnosis:
    """What the losses did. `extra`: information from other trials to be added to C."""
    C0 = information(t.treatment, t.block, np.ones(len(t.block)), t.v, t.ratio)
    C = information(t.treatment, t.block, t.alive, t.v, t.ratio) + (0 if extra is None else extra)
    V0, V = pair_variances(C0), pair_variances(C)
    up = np.triu_indices(t.v, 1)
    g = components(C)
    fin = np.isfinite(V[up])
    shown = np.where(np.isfinite(V), V, -1)
    i, j = np.unravel_index(int(shown.argmax()), V.shape)
    seen = np.bincount(t.treatment, t.alive, minlength=t.v) > 0
    W0 = information(t.treatment, t.block, np.ones(len(t.block)), t.v)
    W = information(t.treatment, t.block, t.alive, t.v)
    return Diagnosis(
        lost=float(1 - t.alive.mean()),
        groups=tuple(tuple(t.names[i] for i in np.where(g == k)[0]) for k in range(g.max() + 1)),
        rank_loss=int(g.max()),
        gone=tuple(t.names[i] for i in np.where(~seen)[0]),
        lost_pairs=int((~fin).sum()),
        pairs=len(fin),
        variance=float(V[up][fin].mean()) if fin.any() else float("inf"),
        planned=float(V0[up].mean()),
        weakest=(t.names[i], t.names[j], float(V[i, j]) if fin.any() else float("inf")),
        error_df=_error_df(t, t.alive, W),
        planned_error_df=_error_df(t, np.ones(len(t.block)), W0),
    )


def loss_test(t: Trial, rng: np.random.Generator, draws: int = 4999) -> float:
    """p value: are plots lost independently of their treatment?

    The treatments are permuted within blocks, as in the original randomisation. The
    statistic is the variance of the losses per treatment. A small value warns that the
    survivors may be a biased sample.
    """
    dead = 1 - t.alive
    n = np.maximum(np.bincount(t.treatment, minlength=t.v), 1).astype(float)
    order = np.argsort(t.block, kind="stable")  # plots block by block
    slots, home = t.treatment[order], t.block[order]
    dead = dead[order]
    X = np.eye(t.v)

    def stat(a):  # a: one permutation in each row
        return (np.einsum("p,dpk->dk", dead, X[a]) ** 2 / n).sum(1)

    seen = stat(slots[None])[0]
    keys = home + rng.random((draws, len(home)))  # sorting permutes within blocks only
    drawn = stat(slots[np.argsort(keys, axis=1)])
    return float((1 + (drawn >= seen - 1e-12).sum()) / (draws + 1))
