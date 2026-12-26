"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import trialrescue as R

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

KINDS = ("scattered", "patch", "strip", "treatment")
DESIGNS = {
    "8 varieties, 4 complete blocks": lambda rng: R.complete_blocks(8, 4, rng),
    "24 varieties, 3 replicates in blocks of 4": lambda rng: R.resolvable(24, 3, 4, rng, 1500),
}


def naive_resow(t, plots, rng):
    """Put the original varieties back on plots chosen at random."""
    back = rng.choice(np.where(t.alive == 0)[0], plots, replace=False)
    a = t.alive.copy()
    a[back] = 1
    return R.diagnose(R.Trial(t.treatment, t.block, a))


def study(repeats):
    rows = []
    for name, make in DESIGNS.items():
        for kind in KINDS:
            for share in (0.25,) if QUICK else (0.15, 0.2, 0.25, 0.3):
                rng, out = np.random.default_rng(1), []
                for _ in range(repeats):
                    plan = make(rng)
                    t = R.damage(plan, share, kind, rng)
                    before = R.diagnose(t)
                    best = R.resow(t, 4)
                    naive = naive_resow(t, 4, rng)
                    extra, _ = R.bridge(t, 1, 4, rng, 2)
                    out.append(
                        [before.connected, before.efficiency, naive.connected, naive.efficiency,
                         best.after.connected, best.after.efficiency, extra.connected, extra.efficiency,
                         R.loss_test(t, rng, 199) <= 0.05]
                    )  # fmt: skip
                m = np.array(out, float)
                rows.append(
                    dict(design=name, damage=kind, lost=100 * share, connected=100 * m[:, 0].mean(), precision=100 * np.median(m[:, 1]),
                         naive_connected=100 * m[:, 2].mean(), naive_precision=100 * np.median(m[:, 3]),
                         resow_connected=100 * m[:, 4].mean(), resow_precision=100 * np.median(m[:, 5]),
                         bridge_connected=100 * m[:, 6].mean(), bridge_precision=100 * np.median(m[:, 7]),
                         loss_test_alarms=100 * m[:, 8].mean())
                )  # fmt: skip
    return rows


def samples(repeats):
    """How much does a clever distribution of the samples give?"""
    rows, rng = [], np.random.default_rng(2)
    for noise in (0.5, 2.0, 8.0):
        gain, double = [], []
        for _ in range(repeats):
            t = R.damage(
                DESIGNS["24 varieties, 3 replicates in blocks of 4"](rng), 0.25, "scattered", rng
            )
            _, best, equal = R.resample(t, 72, noise, most=6)  # the samples that were planned
            _, one, _ = R.resample(t, int(t.alive.sum()), noise)  # one sample in each survivor
            gain.append(equal / best)
            double.append(one / equal)
        rows.append(dict(noise_ratio=noise, all_samples_on_survivors=100 * (np.mean(double) - 1), best_distribution=100 * (np.mean(gain) - 1)))  # fmt: skip
    return rows


def example(rng):
    """The trial of the figure."""
    for _ in range(500):
        t = R.damage(R.resolvable(15, 3, 3, rng, 800), 0.3, "strip", rng)
        d = R.diagnose(t)
        if len(d.groups) >= 3 and not d.gone:
            return t, d
    raise RuntimeError("no example found")


def main():
    rows = study(4 if QUICK else 200)
    fs.table("study", rows, 3)
    fs.table("samples", samples(2 if QUICK else 40), 3)
    rng = np.random.default_rng(8)
    t, d = example(rng)
    fix = R.resow(t, 4)
    _, both, names = R.smallest_bridge(t, 4, rng)
    print(d, *fix.actions, fix.after, names, both, sep="\n")
    fs.table("example", [
        dict(step="after the damage", comparisons_lost=d.lost_pairs, precision=100 * d.efficiency),
        dict(step="4 plots sown again", comparisons_lost=fix.after.lost_pairs, precision=100 * fix.after.efficiency),
        dict(step="4 plots in a new block", comparisons_lost=both.lost_pairs, precision=100 * both.efficiency),
    ], 3)  # fmt: skip
    if not QUICK:
        with open(fs.ROOT / "examples" / "damaged.csv", "w") as f:
            f.write("treatment,block,row,column,alive\n")
            f.writelines(
                f"V{a + 1:02d},{b + 1},{r + 1},{c + 1},{int(x)}\n"
                for a, b, r, c, x in zip(t.treatment, t.block, t.row, t.column, t.alive)
            )
    figure(t, d, fix, rows)


def figure(t, d, fix, rows):
    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.7), width_ratios=[1.35, 1])
    group = {n: k for k, g in enumerate(d.groups) for n in g}
    colors = [fs.BLUE, fs.ORANGE, fs.GREEN, "#b07cc6", "#c9a227", "#8a8a8a", "#d65f8f", "#5b5b5b"]
    for i in range(len(t.block)):
        r, c = t.row[i] * 1.5, t.column[i] + 0.35 * (t.column[i] // 3)
        dead, new = t.alive[i] == 0, fix.trial.alive[i] > t.alive[i]
        name = fix.trial.names[fix.trial.treatment[i]] if new else t.names[t.treatment[i]]
        k = group[t.names[t.treatment[i]]] % len(colors)
        ax[0].add_patch(fs.plt.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, facecolor="#fff" if dead else colors[k], alpha=1 if dead else 0.45,
                                         edgecolor="#111" if new else "#cfcfcf", lw=2 if new else 1, ls="-" if new or not dead else ":"))  # fmt: skip
        ax[0].text(c + 0.5, r + 0.52, int(name) + 1, ha="center", va="center", fontsize=9, color="#111" if new or not dead else "#bbb", weight="bold" if new else "normal")  # fmt: skip
    ax[0].set(xlim=(0, 16.6), ylim=(4.2, -0.3), aspect="equal")
    ax[0].set_title(
        "Colours: groups that can be compared. Framed: the four plots to sow again", fontsize=10
    )
    ax[0].axis("off")
    big = [r for r in rows if r["design"].startswith("24") and r["damage"] == "scattered"]
    x = [r["lost"] for r in big]
    for key, color, label, style in (
        ("resow_precision", fs.BLUE, "4 plots sown again, best choice", "o-"),
        ("bridge_precision", fs.GREEN, "one new block of 4", "s-"),
        ("naive_precision", fs.ORANGE, "4 plots sown again, as planned", "^-"),
        ("precision", fs.GREY, "nothing done", "x-"),
    ):
        ax[1].plot(x, [r[key] for r in big], style, color=color, label=label, ms=5)
    ax[1].set(
        xlabel="plots lost at random (%)",
        ylabel="precision of the plan that is left (%)",
        ylim=(0, 100),
    )
    ax[1].legend(fontsize=9)
    fs.save(fig, "rescue")


if __name__ == "__main__":
    main()
