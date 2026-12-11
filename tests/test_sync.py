"""Lot 2: detection of a known sequence."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

CPLX = {"float32": np.complex64, "float64": np.complex128}


def _qpsk(n, rng):
    return (rng.choice([-1, 1], n) + 1j * rng.choice([-1, 1], n)) / np.sqrt(2)


def _stream(n, L, n_frames, start, sps, rng, snr_db=None, phase=0.0):
    """Frames of n samples, the preamble (L symbols, sps samples per symbol) at `start` of each frame."""
    p = _qpsk(L, rng)
    frames = []
    for _ in range(n_frames):
        f = _qpsk(n, rng) * 0.7
        f[start: start + L * sps: sps] = p
        frames.append(f)
    s = np.concatenate(frames) * np.exp(1j * phase)
    if snr_db is not None:
        s += (rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size)) * 10 ** (-snr_db / 20) / np.sqrt(2)
    return s, p


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("sps", [1, 2, 4])
@pytest.mark.parametrize("start", [0, 5, 99])
def test_detect_aligns_the_frames(start, sps, dtype):
    rng = np.random.default_rng(start + sps)
    n, L, F = 200, 16, 6
    s, p = _stream(n, L, F, start, sps, rng, snr_db=20, phase=0.7)
    x = r4.array(s.astype(CPLX[dtype]).reshape(F, n), n_frames=F)
    y = r4.detect(x, p, sps=sps)
    t = y.task
    assert np.all(t["offset"].numpy[1:].ravel() == start)
    assert np.all(t["peak"].numpy[1:] > 0.6)
    np.testing.assert_allclose(t["phase"].numpy[1:], 0.7, atol=0.1)
    out = y.numpy.view(CPLX[dtype])
    np.testing.assert_allclose(out[1:], s[start: start + (F - 1) * n].reshape(F - 1, n), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(t["score"].numpy[1, start], t["peak"].numpy[1, 0])


def test_detect_matches_a_numpy_reference():
    rng = np.random.default_rng(3)
    n, F = 64, 3
    x = rng.standard_normal(n * F) + 1j * rng.standard_normal(n * F)
    p = _qpsk(5, rng)
    y = r4.detect(r4.array(x.reshape(F, n), n_frames=F), p, sps=3)
    buf = np.concatenate([np.zeros(n), x])
    for f in range(F):
        w = buf[f * n: f * n + 2 * n]
        ref = np.empty(n)
        for d in range(n):
            v = w[d: d + 3 * len(p): 3]
            e = np.sum(np.abs(v) ** 2)
            ref[d] = abs(np.vdot(p, v)) ** 2 / (e * np.sum(np.abs(p) ** 2)) if e > 0 else 0
        np.testing.assert_allclose(y.task["score"].numpy[f], ref, rtol=1e-10, atol=1e-12)


def test_detect_real_signal_and_continuity():
    n = 32
    p = [1.0, -1.0, 1.0, 1.0]
    base = np.zeros(n)
    base[20:24] = p
    x = r4.array(np.tile(base, 2).reshape(2, n), n_frames=2)
    y = r4.detect(x, p)
    assert not r4.is_iq(y) and y.task["offset"].numpy[1, 0] == 20
    y.task.exec()  # the memory holds the last frame: frame 0 of this execution is aligned too
    assert np.all(y.task["offset"].numpy.ravel() == 20)
    y.task.module.reset()
    y.task.exec()
    assert y.task["offset"].numpy[0, 0] != 20


def test_detect_skips_frames_below_the_threshold(no_auto_exec, tmp_path):
    rng = np.random.default_rng(0)
    n, F = 100, 5
    s, p = _stream(n, 16, F, 10, 1, rng)
    s[2 * n: 3 * n] = 0.01 * _qpsk(n, rng)  # frame 2 lost: frame 3 finds no preamble in it
    path = tmp_path / "iq.cf32"
    s.astype(np.complex64).tofile(path)
    x = r4.source_file(path, n)
    y = r4.detect(x, p, threshold=0.5)
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    seq = spu.Sequence(x.task, fin.finalize, 1)
    seq.exec()  # until the end of the file
    assert y.task.module.n_skipped == 2  # frame 0 (empty memory) and frame 3


def test_detect_threshold_needs_one_frame_per_execution():
    x = r4.array(np.ones((2, 8), dtype=np.complex64), n_frames=2)
    with pytest.raises(ValueError, match="one frame per execution"):
        r4.detect(x, [1, -1], threshold=0.5)


def test_detect_dncc_matches_a_numpy_reference():
    rng = np.random.default_rng(8)
    n, F, K, sps = 64, 3, 3, 2
    x = rng.standard_normal(n * F) + 1j * rng.standard_normal(n * F)
    p = _qpsk(7, rng)
    y = r4.detect(r4.array(x.reshape(F, n), n_frames=F), p, sps=sps, method="dncc", n_lags=K)
    assert y.task.module.n_lags == K
    buf = np.concatenate([np.zeros(n), x])
    for f in range(F):
        w = buf[f * n: f * n + 2 * n]
        ref = np.zeros(n)
        for d in range(n):
            v = w[d: d + sps * len(p): sps]
            for m in range(1, K + 1):
                dx, dp = v[m:] * np.conj(v[:-m]), p[m:] * np.conj(p[:-m])
                e = np.sum(np.abs(dx) ** 2)
                ref[d] += abs(np.vdot(dp, dx)) ** 2 / (e * np.sum(np.abs(dp) ** 2)) / K if e > 0 else 0
        np.testing.assert_allclose(y.task["score"].numpy[f], ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("sps", [1, 4])
def test_detect_dncc_is_insensitive_to_the_frequency(sps):
    rng = np.random.default_rng(9)
    n, L, F, start = 400, 32, 4, 37
    s, p = _stream(n, L, F, start, sps, rng, snr_db=10, phase=1.0)
    nu = 0.4 / (L * sps)  # 2.5 turns over the preamble at sps = 1
    s = s * np.exp(2j * np.pi * nu * np.arange(s.size))
    x = r4.array(s.reshape(F, n), n_frames=F)
    t = r4.detect(x, p, sps=sps, method="dncc").task
    assert np.all(t["offset"].numpy[1:].ravel() == start) and np.all(t["peak"].numpy[1:] > 0.5)
    plain = r4.detect(x, p, sps=sps).task
    assert np.all(plain["peak"].numpy[1:] < t["peak"].numpy[1:])


def test_detect_errors_and_not_replicable(no_auto_exec):
    x = r4.array(np.ones(8, dtype=np.complex64))
    with pytest.raises(ValueError, match="non-null"):
        r4.detect(x, [0, 0])
    with pytest.raises(ValueError, match="more than a frame"):
        r4.detect(x, [1, 1, 1], sps=4)
    with pytest.raises(ValueError, match="method"):
        r4.detect(x, [1, -1], method="xx")
    with pytest.raises(ValueError, match="n_lags"):
        r4.detect(x, [1, -1], method="dncc", n_lags=2)
    y = r4.detect(x, [1, -1])
    assert not y.task.replicable



# ---------------------------------------------------------------------------------- gardner
def _shaped(n_sym, sps, tau, eps, rng, snr_db=None):
    """QPSK through an RRC, sampled at sps / (1 + eps) samples per symbol from the instant tau (samples)."""
    K = 32
    a = _qpsk(n_sym, rng)
    up = np.zeros(n_sym * sps * K, complex)
    up[:: sps * K] = a
    fine = np.convolve(up, r4.design.rrc(0.35, sps * K, 8)) * np.sqrt(sps * K)
    pos = tau * K + np.arange(int(n_sym * sps / (1 + eps)) - 300) * K * (1 + eps)
    s = np.interp(pos, np.arange(fine.size), fine.real) + 1j * np.interp(pos, np.arange(fine.size), fine.imag)
    if snr_db is not None:
        s += (rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size)) * 10 ** (-snr_db / 20) / np.sqrt(2)
    return a, s


def _gardner_chain(s, n, sps, tmp_path, **kw):
    """File -> matched filter -> normalize -> Gardner -> file, in a Sequence until the end of the file."""
    src, dst = tmp_path / "in.cf32", tmp_path / "out.cf32"
    s[: s.size // n * n].astype(np.complex64).tofile(src)  # whole frames only
    previous = spu.Task.call_auto_exec
    spu.Task.call_auto_exec = False
    try:
        x = r4.source_file(src, n)
        y = r4.gardner(r4.normalize(r4.fir(x, r4.design.rrc(0.35, sps, 8))), sps, **kw)
        sink = r4.sink_file(y, dst)
        spu.Sequence(x.task, sink, 1).exec()
    finally:
        spu.Task.call_auto_exec = previous
    return np.fromfile(dst, dtype=np.complex64), y.task.module


def _evm(a, out, n_last=3000):
    """EVM of the last symbols, aligned on the transmitted ones (delay and gain found by correlation)."""
    tail = out[-n_last:]
    lag = int(np.argmax([abs(np.vdot(a[k: k + 400], tail[:400])) for k in range(a.size - n_last)]))
    ref = a[lag: lag + n_last]
    g = np.vdot(ref, tail) / np.vdot(ref, ref)
    return np.sqrt(np.mean(np.abs(tail / g - ref) ** 2))


@pytest.mark.parametrize("sps", [2, 4])
@pytest.mark.parametrize("tau", [0.0, 0.5, 1.3])
@pytest.mark.parametrize("eps", [0.0, 2e-3, -2e-3])
def test_gardner_locks_and_follows_the_drift(eps, tau, sps, tmp_path):
    rng = np.random.default_rng(int(1000 * tau) + sps)
    n = 100 * sps
    a, s = _shaped(12000, sps, tau * sps / 4, eps, rng, snr_db=30)
    out, mdl = _gardner_chain(s, n, sps, tmp_path, bandwidth=0.01)
    assert _evm(a, out) < 0.08
    assert abs(mdl.period - sps / (1 + eps)) < 0.02 * sps
    n_frames = s.size // n
    assert out.size == (n_frames - mdl.n_skipped) * (n // sps)
    if eps >= 0:
        assert mdl.n_skipped == 0
    assert mdl.queue_size < 4 + 1.5 * abs(eps) * 12000 + n // sps


def test_gardner_without_drift_has_a_constant_latency(tmp_path):
    rng = np.random.default_rng(5)
    a, s = _shaped(4000, 4, 0.7, 0.0, rng)
    out, mdl = _gardner_chain(s, 400, 4, tmp_path)
    assert mdl.n_skipped == 0 and 2 <= mdl.queue_size <= 6
    assert np.all(out[:4] == 0)  # the n_lead null symbols come first


def test_gardner_errors():
    x = r4.array(np.ones(16, dtype=np.complex64))
    with pytest.raises(ValueError, match="at least 2"):
        r4.gardner(x, 1)
    with pytest.raises(ValueError, match="divide"):
        r4.gardner(x, 3)
    with pytest.raises(ValueError, match="IQ"):
        r4.gardner(r4.array(np.ones(16)), 2)
    with pytest.raises(ValueError, match="one frame per execution"):
        r4.gardner(r4.array(np.ones((2, 8), dtype=np.complex64), n_frames=2), 2)
    with pytest.raises(ValueError, match="bandwidth"):
        r4.gardner(x, 2, bandwidth=0)
