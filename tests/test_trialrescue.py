import itertools

import numpy as np
import pytest

import trialrescue as R


def small(seed=0):
    return R.resolvable(8, 3, 4, np.random.default_rng(seed))


def dense(t, w=None):
    """C from the definition: T'(W - W B (B'WB)^- B'W) T."""
    w = t.alive if w is None else w
    X, B = np.eye(t.v)[t.treatment], np.eye(t.block.max() + 1)[t.block]
    W = np.diag(w)
    return X.T @ (W - W @ B @ np.linalg.pinv(B.T @ W @ B) @ B.T @ W) @ X


def test_information_against_the_definition():
    rng = np.random.default_rng(1)
    t = small()
    w = rng.random(24) * (rng.random(24) < 0.7)
    np.testing.assert_allclose(R.information(t.treatment, t.block, w, t.v), dense(t, w), atol=1e-10)
    # random blocks: generalised least squares with V = I + ratio * BB'
    B = np.eye(t.block.max() + 1)[t.block]
    P = np.linalg.inv(np.eye(24) + 0.7 * B @ B.T)
    X = np.eye(t.v)[t.treatment]
    np.testing.assert_allclose(
        R.information(t.treatment, t.block, np.ones(24), t.v, 0.7), X.T @ P @ X, atol=1e-10
    )


def test_complete_blocks_have_the_textbook_variance():
    t = R.complete_blocks(6, 4, np.random.default_rng(0))
    d = R.diagnose(t)
    assert d.variance == pytest.approx(2 / 4) and d.efficiency == pytest.approx(1)
    assert d.error_df == 3 * 5
    # one lost plot: Yates' formula for the missing value
    e = R.pair_variances(R.information(t.treatment, t.block, t.lose([0]).alive, 6))
    a = t.treatment[0]
    other = (a + 1) % 6
    assert e[a, other] == pytest.approx(2 / 4 + 6 / (4 * 3 * 5))


def test_groups_and_lost_pairs():
    t = R.Trial(np.array([0, 1, 2, 0, 1, 2, 3, 4, 3, 4]), np.repeat([0, 1, 2, 3], [3, 3, 2, 2]))
    d = R.diagnose(t)
    assert d.groups == (("0", "1", "2"), ("3", "4"))
    assert (d.lost_pairs, d.pairs, d.rank_loss, d.efficiency) == (6, 10, 1, 0.0)
    assert R.fewest_plots_to_connect(t, 4) == (1, 2)
    d = R.diagnose(t.lose([0, 3]))
    assert d.gone == ("0",) and len(d.groups) == 3
    assert "Without any plot: 0" in str(d)


def test_variance_formula_against_simulated_trials():
    rng = np.random.default_rng(2)
    t = R.damage(small(), 0.2, "scattered", rng)
    on = t.alive > 0
    X = np.hstack([np.eye(8)[t.treatment[on]], np.eye(6)[t.block[on]]])
    y = rng.normal(size=(40000, on.sum()))
    b = y @ np.linalg.pinv(X).T
    V = R.pair_variances(R.information(t.treatment, t.block, t.alive, 8))
    i, j = np.argwhere(np.isfinite(V) & (V > 0))[0]
    assert np.var(b[:, i] - b[:, j]) == pytest.approx(V[i, j], rel=0.03)


def value(t):
    d = R.diagnose(t)
    return d.variance if d.connected else np.inf


def test_resow_is_close_to_the_best_of_all_choices():
    rng, ratio = np.random.default_rng(3), []
    for _ in range(8):
        t = R.damage(small(int(rng.integers(100))), 0.25, "scattered", rng)
        lost = np.where(t.alive == 0)[0]
        best = np.inf
        for where in itertools.combinations(lost, 2):
            for what in itertools.product(range(8), repeat=2):
                a, tr = t.alive.copy(), t.treatment.copy()
                a[list(where)], tr[list(where)] = 1, what
                best = min(best, value(R.Trial(tr, t.block, a)))
        ratio.append(value(R.resow(t, 2).trial) / best)
    assert np.mean(ratio) < 1.005 and max(ratio) < 1.03


def test_bridge_is_the_best_single_block():
    rng = np.random.default_rng(4)
    for _ in range(10):
        t = R.damage(small(int(rng.integers(100))), 0.3, "patch", rng)
        d, blocks = R.bridge(t, 1, 3, rng)
        old = R.information(t.treatment, t.block, t.alive, 8)
        best = np.inf
        for pick in itertools.combinations_with_replacement(range(8), 3):
            n = np.bincount(pick, minlength=8).astype(float)
            V = R.pair_variances(old + np.diag(n) - np.outer(n, n) / 3)
            best = min(best, V[np.triu_indices(8, 1)].mean())
        got = d.variance if d.connected else np.inf
        assert got == pytest.approx(best, rel=1e-6) or (np.isinf(got) and np.isinf(best))


def test_smallest_bridge_meets_the_lower_bound():
    t = R.Trial(np.array([0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5]), np.repeat(range(6), 2))
    assert R.fewest_plots_to_connect(t, 2) == (2, 4)
    blocks, d, names = R.smallest_bridge(t, 2, np.random.default_rng(0))
    assert blocks == 2 and d.connected
    assert R.smallest_bridge(t, 3, np.random.default_rng(0))[0] == 1


def test_resampling_helps_and_keeps_the_total():
    rng = np.random.default_rng(5)
    t = R.damage(R.resolvable(12, 3, 4, rng), 0.25, "scattered", rng)
    on = int(t.alive.sum())
    m, best, equal = R.resample(t, 3 * on, noise=2.0)
    assert m.sum() == 3 * on and np.all(m[t.alive == 0] == 0) and m[t.alive > 0].min() >= 1
    assert best <= equal + 1e-12
    capped, _, _ = R.resample(t, 3 * on, noise=2.0, most=4)
    assert capped.max() <= 4
    # without noise between samples nothing can be gained
    _, a, b = R.resample(t, 3 * on, noise=0.0)
    assert a == pytest.approx(b)
    with pytest.raises(ValueError, match="at least one sample"):
        R.resample(t, on - 1, 1.0)


def test_loss_test_has_the_right_level_and_some_power():
    rng = np.random.default_rng(6)
    t = R.complete_blocks(8, 5, rng)
    p = [R.loss_test(R.damage(t, 0.25, "scattered", rng), rng, 199) for _ in range(200)]
    q = [R.loss_test(R.damage(t, 0.25, "treatment", rng), rng, 199) for _ in range(60)]
    assert np.mean(np.array(p) <= 0.05) < 0.09
    assert np.mean(np.array(q) <= 0.05) > 0.7


def test_random_blocks_keep_all_comparisons():
    t = R.Trial(np.array([0, 1, 0, 1, 2, 3, 2, 3]), np.repeat(range(4), 2), ratio=2.0)
    d = R.diagnose(t)
    assert d.connected and d.weakest[2] > 1.2 * d.variance
    # generalised least squares with a common mean gives the same variances
    X, B = np.eye(4)[t.treatment], np.eye(4)[t.block]
    G = np.linalg.inv(X.T @ np.linalg.inv(np.eye(8) + 2 * B @ B.T) @ X)
    V = R.pair_variances(R.information(t.treatment, t.block, t.alive, 4, 2.0))
    assert V[0, 2] == pytest.approx(G[0, 0] + G[2, 2] - 2 * G[0, 2])


def test_csv_and_bad_input(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("treatment,block,alive\nA,1,1\nB,1,0\nB,2,1\nC,2,0.5\n")
    t = R.read_csv(f)
    assert t.names == ("A", "B", "C") and t.alive[3] == 0.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        R.Trial(np.array([0, 1]), np.array([0, 0]), np.array([1, 2]))
    with pytest.raises(ValueError, match="only lost plots"):
        R.resow(t, 1, [0])


@pytest.mark.parametrize("labels", [[1, 2, 3], [101, 102, 103], ["1", "2", "3"], [7, 20, 3]])
def test_numbers_are_labels(labels):
    """Entries 1 to 3 used to bring in a treatment 0 that had "lost" all its plots."""
    t = R.Trial(labels * 3, np.repeat([10, 20, 30], 3))
    d = R.diagnose(t)
    assert t.v == 3 and d.pairs == 3 and d.connected and not d.gone
    assert t.names == tuple(str(x) for x in sorted(labels))
    after = R.diagnose(t.lose([0, 3, 6]))  # the first label is lost everywhere
    assert after.gone == (str(labels[0]),) and after.pairs == 3
    with pytest.raises(ValueError, match="with names"):
        R.Trial([1, 2, 3], [0, 0, 0], names=("a", "b", "c"))


def test_tables_as_people_write_them(tmp_path):
    f = tmp_path / "trial.csv"
    f.write_text("Treatment,Block,Alive\nA,1,yes\nB,1,NO\nA,2,40%\nB,2,1\n", encoding="utf-8-sig")
    t = R.read_csv(f)
    assert t.alive.tolist() == [1, 0, 0.4, 1] and t.names == ("A", "B")
    f.write_text("treatment,block,alive\nA,1,1\nB,1,maybe\n")
    with pytest.raises(ValueError, match="line 3: 'alive'"):
        R.read_csv(f)
    f.write_text("treatment,block\nA,1\n,1\n")
    with pytest.raises(ValueError, match="line 3: 'treatment' is empty"):
        R.read_csv(f)
    f.write_text("variety,block\nA,1\n")
    with pytest.raises(ValueError, match="column 'treatment'"):
        R.read_csv(f)
