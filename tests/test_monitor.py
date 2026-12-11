"""Monitor of statistics: values against numpy, merge over threads, histogram, quantiles."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_stats_match_numpy(dtype):
    rng = np.random.default_rng(0)
    v = (rng.standard_normal((5, 300)) * 2 + 1).astype(dtype)
    x = r4.array(v, n_frames=5)
    mon = r4.stats(x, ref=0.5, bins=40, range=(-8, 8))
    for _ in range(3):  # the values accumulate over the executions
        x.task.exec()
        mon.task.exec()
    e = np.tile(v.astype(np.float64).ravel() - 0.5, 4)
    s = mon.summary()
    assert s.count == e.size
    np.testing.assert_allclose([s.mean, s.var, s.mse, s.min, s.max],
                               [e.mean(), e.var(), np.mean(e**2), e.min(), e.max()], rtol=1e-9)  # fmt: skip
    h, edges = np.histogram(e, bins=40, range=(-8, 8))
    assert np.array_equal(s.hist[1:-1], h) and s.hist[0] == np.sum(e < -8) and s.hist[-1] == np.sum(e >= 8)
    np.testing.assert_allclose(s.edges, edges)
    np.testing.assert_allclose(s.quantile([0.05, 0.5, 0.95]), np.quantile(e, [0.05, 0.5, 0.95]), atol=0.4)
    mon.reset()
    assert mon.summary().count == 0


def test_stats_of_a_large_offset_keep_their_precision():
    x = r4.array(np.full(1000, 1e8 + 0.5) + np.tile([-1.0, 1.0], 500))
    s = r4.stats(x, ref=1e8).summary()
    assert np.isclose(s.mean, 0.5) and np.isclose(s.var, 1.0)


def test_stats_merge_is_exact():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(100) + 3, rng.standard_normal(37) * 5
    sa = r4.stats(r4.array(a), bins=10, range=(-10, 10)).summary()
    sb = r4.stats(r4.array(b), bins=10, range=(-10, 10)).summary()
    s, e = sa.merge(sb), np.r_[a, b]
    np.testing.assert_allclose([s.count, s.mean, s.var, s.min, s.max], [e.size, e.mean(), e.var(), e.min(), e.max()])
    assert np.array_equal(s.hist[1:-1], np.histogram(e, 10, (-10, 10))[0])


@pytest.mark.parametrize("n_threads", [1, 3])
def test_stats_over_the_threads_of_a_sequence(no_auto_exec, n_threads):
    v = np.arange(64, dtype=np.float32).reshape(1, 64)
    x = r4.array(v)
    y = r4.normalize(x, power=1.0)  # replicable
    mon = r4.stats(y, bins=16, range=(0, 2))
    seq = spu.Sequence(x.task, mon.task, n_threads)
    seq.exec_n_times(12)
    mon.attach(seq)
    assert len(mon.modules()) == n_threads
    s = mon.summary()
    per_frame = v.ravel() * np.sqrt(64 / np.sum(v.astype(np.float64) ** 2))
    n = s.count // 64
    assert s.count == 64 * n and n >= 12
    e = np.tile(per_frame, n)
    np.testing.assert_allclose([s.mean, s.var, s.max], [e.mean(), e.var(), e.max()], rtol=1e-6)
    assert s.hist.sum() == s.count
    if n_threads > 1:
        assert sum(m.count > 0 for m in mon.modules()) > 1  # the work was shared
    mon.reset()
    assert mon.summary().count == 0


def test_stats_in_a_pipeline(no_auto_exec, tmp_path):
    np.ones(32 * 10, dtype=np.float32).tofile(tmp_path / "x.f32")
    x = r4.source_file(tmp_path / "x.f32", 32, fmt="f32", repeat=1000)
    y = r4.normalize(x, power=4.0)
    mon = r4.stats(y, ref=2.0)
    pipe = spu.Pipeline(
        [x.task], [mon.task],
        [([x.task], [x.task], []), ([y.task], [mon.task], [])],
        [1, 2], [4], [False], [False, False],
    )  # fmt: skip
    calls = []
    pipe.exec(lambda: calls.append(1) or len(calls) >= 50)
    mon.attach(pipe)
    s = mon.summary()
    assert s.count >= 32 * 40 and s.mse < 1e-10 and len(mon.modules()) == 2


def test_stats_with_a_reference_socket():
    a, b = np.array([1.0, 2.0, 4.0]), np.array([1.0, 1.0, 1.0])
    s = r4.stats(r4.array(a), ref=r4.array(b)).summary()
    assert np.isclose(s.mean, 4 / 3) and np.isclose(s.mse, (0 + 1 + 9) / 3)


def test_stats_errors():
    with pytest.raises(ValueError, match="IQ"):
        r4.stats(r4.array(np.ones(4, np.complex64)))
    with pytest.raises(ValueError, match="range"):
        r4.stats(r4.array(np.ones(4)), bins=4)
    with pytest.raises(ValueError, match="empty"):
        r4.stats(r4.array(np.ones(4)), bins=4, range=(1, 1))
    with pytest.raises(ValueError, match="histogram"):
        r4.stats(r4.array(np.ones(4))).summary().quantile(0.5)
    with pytest.raises(ValueError, match="2 known"):
        r4.monitor.crb_frequency(1, 0.0)


@pytest.mark.parametrize("method", ["lr", "mm", "rb"])
def test_frequency_estimators_reach_the_crb_measured_by_a_monitor(no_auto_exec, method):
    """The whole measurement in R4DIO: pilots -> channel -> pilot_sync -> stats on nu."""
    rng = np.random.default_rng(3)
    L, snr, nu = 32, 10.0, 0.004
    p = np.exp(1j * np.pi / 2 * rng.integers(0, 4, L))
    x = r4.array(p.astype(np.complex128))
    y = r4.channel(x, snr=snr, nu=nu, seed=11)
    z = r4.pilot_sync(y, p, [0], method=method)
    mon = r4.stats(z.task["nu"], ref=nu)
    seq = spu.Sequence(x.task, mon.task, 1)
    seq.exec_n_times(2000)
    s = mon.summary()
    assert s.count == 2000
    ratio = s.mse / r4.monitor.crb_frequency(L, snr)
    assert 0.8 < ratio < 1.3, ratio
