"""Lot 1: filter design, resampling, Farrow, NCO, frequency shift, normalization, AGC."""

import numpy as np
import pytest
import scipy.signal as ss
import streampu as spu

import r4dio as r4

F = 3
CPLX = {"float32": np.complex64, "float64": np.complex128}


def _signal(n, iq, dtype, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n) + (1j * rng.standard_normal(n) if iq else 0)
    return s.astype(CPLX[dtype] if iq else np.dtype(dtype))


def _out(y, iq, dtype):
    v = y.numpy.view(CPLX[dtype]) if iq else y.numpy
    return v.ravel().copy()


def _run_twice(factory, s, n_frames=F):
    """`factory` applied to the signal s cut in 2 executions of n_frames frames: output of both."""
    half = len(s) // 2
    x = r4.array(s[:half].reshape(n_frames, -1).copy(), n_frames=n_frames)
    y = factory(x)
    out = [y.numpy.copy()]
    x.numpy[:] = (s[half:].reshape(n_frames, -1).view(x.numpy.dtype) if np.iscomplexobj(s)
                  else s[half:].reshape(n_frames, -1))
    y.task.exec()
    out.append(y.numpy.copy())
    o = np.concatenate([v.ravel() for v in out])
    return o.view(CPLX[x.dtype.name]) if r4.is_iq(y) else o


def _tol(dtype):
    return dict(rtol=1e-4, atol=1e-4) if dtype == "float32" else dict(rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------------- design
@pytest.mark.parametrize("window", ["hamming", "hann", "blackman", "rectangular", "kaiser"])
@pytest.mark.parametrize("n_taps,cutoff", [(1, 0.2), (31, 0.1), (64, 0.3)])
def test_lowpass_matches_firwin(window, n_taps, cutoff):
    ref = ss.firwin(n_taps, 2 * cutoff, window={"rectangular": "boxcar", "kaiser": ("kaiser", 5.0)}.get(window, window))
    np.testing.assert_allclose(r4.design.lowpass(n_taps, cutoff, window), ref, atol=1e-14)


@pytest.mark.parametrize("beta", [0.0, 0.2, 0.25, 0.35, 0.5, 1.0])
@pytest.mark.parametrize("sps,span", [(2, 10), (4, 8), (8, 6)])
def test_rrc_and_rc(beta, sps, span):
    h = r4.design.rrc(beta, sps, span)
    assert len(h) == sps * span + 1 and np.allclose(h, h[::-1]) and np.isclose(np.sum(h**2), 1)
    assert np.all(np.isfinite(h))
    c = r4.design.rc(beta, sps, span)
    assert c[sps * span // 2] == 1 and np.all(np.isfinite(c))
    zeros = np.delete(c[::sps], span // 2)
    np.testing.assert_allclose(zeros, 0, atol=1e-12)  # Nyquist
    if beta > 0:  # continuity at the singular points t = 1 / (4 beta) and 1 / (2 beta)
        for f, t0 in ((r4.design.rrc, 1 / (4 * beta)), (r4.design.rc, 1 / (2 * beta))):
            if t0 < span / 2:
                hs = f(beta, 1000, 2 * int(np.ceil(t0)) + 2)
                k = len(hs) // 2 + round(t0 * 1000)
                assert abs(hs[k] - (hs[k - 1] + hs[k + 1]) / 2) < 1e-3 * np.max(np.abs(hs))


def test_rrc_matches_legacy_qpsk():
    """Formula of qpsk's Filter_RRC (delay = span / 2 symbols per side), in numpy."""
    beta, sps, d = 0.35, 4, 5
    ref = np.zeros(2 * d * sps + 1)
    ref[d * sps] = 1 - beta + 4 * beta / np.pi
    for i in range(1, d * sps + 1):
        t = i / sps
        v = (np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta))) / (
            np.pi * t * (1 - 16 * beta**2 * t**2))
        ref[d * sps + i] = ref[d * sps - i] = v
    np.testing.assert_allclose(r4.design.rrc(beta, sps, 2 * d), ref / np.sqrt(np.sum(ref**2)), rtol=1e-12)


def test_design_errors():
    with pytest.raises(ValueError, match="cutoff"):
        r4.design.lowpass(11, 0.5)
    with pytest.raises(ValueError, match="window"):
        r4.design.lowpass(11, 0.1, window="flat")
    with pytest.raises(ValueError, match="even product"):
        r4.design.rrc(0.3, 3, 3)
    with pytest.raises(ValueError, match="roll-off"):
        r4.design.rc(1.5, 4, 4)


# ---------------------------------------------------------------------------------- resample
@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("up,down", [(1, 1), (1, 4), (3, 1), (2, 3), (5, 4), (4, 6)])
@pytest.mark.parametrize("L", [1, 3, 40])
def test_resample_matches_upfirdn(up, down, L, iq, dtype):
    n = 12  # samples per frame, multiple of every down
    h = np.random.default_rng(1).standard_normal(L)
    s = _signal(2 * F * n, iq, dtype)
    y = _run_twice(lambda x: r4.resample(x, up, down, h), s)
    padded = np.concatenate([s, np.zeros(L + down, s.dtype)]).astype(np.complex128 if iq else np.float64)
    ref = ss.upfirdn(h, padded, up, down)[: len(s) * up // down]  # zeros: scipy stops at the last input
    np.testing.assert_allclose(y, ref, **_tol(dtype))


def test_decimate_interpolate_and_default_filter():
    s = _signal(2 * F * 24, True, "float64")
    np.testing.assert_allclose(_run_twice(lambda x: r4.decimate(x, 4), s),
                               ss.upfirdn(r4.multirate.default_filter(1, 4), s, 1, 4)[: len(s) // 4], atol=1e-12)
    np.testing.assert_allclose(_run_twice(lambda x: r4.interpolate(x, 3), s),
                               ss.upfirdn(r4.multirate.default_filter(3, 1), s, 3, 1)[: 3 * len(s)], atol=1e-12)
    for up, down in [(2, 3), (3, 1), (4, 6)]:  # filter of scipy.signal.resample_poly
        m = max(up, down) // np.gcd(up, down)
        ref = ss.firwin(20 * m + 1, 1 / m, window=("kaiser", 5.0)) * (up // np.gcd(up, down))
        np.testing.assert_allclose(r4.multirate.default_filter(up, down), ref, atol=1e-14)


def test_resample_tone_keeps_its_frequency():
    fs, f0, n = 48000.0, 1000.0, 480
    x = r4.array(np.exp(2j * np.pi * f0 * np.arange(4 * n) / fs).astype(np.complex64).reshape(4, n), n_frames=4)
    y = r4.resample(x, 2, 3).numpy.view(np.complex64).ravel()[200:]  # after the delay of the filter
    est = np.angle(np.mean(y[1:] * np.conj(y[:-1]))) / (2 * np.pi) * fs * 2 / 3
    assert abs(est - f0) < 0.1 and np.allclose(np.abs(y), 1, atol=2e-3)


def test_resample_errors():
    x = r4.array(np.ones(10))
    with pytest.raises(ValueError, match="multiple"):
        r4.resample(x, 1, 3)
    with pytest.raises(ValueError, match="at least 1"):
        r4.resample(x, 0, 1)
    with pytest.raises(ValueError, match="coefficient"):
        r4.resample(x, 2, 1, h=[])


# ---------------------------------------------------------------------------------- farrow
def _legacy_farrow(x, mu):
    e = np.concatenate([np.zeros(3, x.dtype), x])
    a, b, c, d = e[:-3], e[1:-2], e[2:-1], e[3:]
    s1, s2 = (a - b - c + d) / 2, (-a + 3 * b - c - d) / 2
    return (s1 * mu + s2) * mu + c


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("mu", [0.0, 0.3, 0.5, 1.0])
def test_farrow(mu, iq, dtype):
    s = _signal(2 * F * 8, iq, dtype)
    y = _run_twice(lambda x: r4.farrow(x, mu), s)
    np.testing.assert_allclose(y, _legacy_farrow(s.astype(np.complex128 if iq else np.float64), mu), **_tol(dtype))
    if mu in (0.0, 1.0):
        np.testing.assert_allclose(y[3:], s[2 - int(mu): len(s) - 1 - int(mu)], **_tol(dtype))


def test_farrow_on_an_oversampled_tone_and_live_mu():
    n, nu = 64, 0.02
    x = r4.array(np.zeros(n, dtype=np.complex128))
    x.numpy[:] = np.exp(2j * np.pi * nu * np.arange(n)).view(np.float64)
    y = r4.farrow(x, 0.3)
    ref = np.exp(2j * np.pi * nu * (np.arange(n) - 1.3))
    assert np.max(np.abs(y.numpy.view(np.complex128)[0, 4:] - ref[4:])) < 2e-3  # parabolic: error ~ nu^2
    y.task.module.mu = 0.7
    assert y.task.module.mu == 0.7
    with pytest.raises(Exception, match="mu"):
        y.task.module.mu = 1.5
    with pytest.raises(ValueError, match="mu"):
        r4.farrow(x, -0.1)


# ---------------------------------------------------------------------------------- mixing
@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("f", [0.0, 0.1234, -0.37, 1.25])
def test_shift_is_continuous(f, iq, dtype):
    s = _signal(2 * F * 100, iq, dtype)
    y = _run_twice(lambda x: r4.shift(x, f * 1e6, fs=1e6), s)
    t = np.arange(len(s))
    np.testing.assert_allclose(y, s * np.exp(2j * np.pi * f * t), **_tol(dtype))


def test_nco_long_run_and_live_frequency():
    n, nu = 4096, 0.0123456789
    y = r4.nco(n, nu, dtype="float64", n_frames=2, amplitude=2.0)
    out = [y.numpy.view(np.complex128).ravel().copy()]
    for _ in range(49):
        y.task.exec()
    out.append(y.numpy.view(np.complex128).ravel().copy())
    t = np.arange(50 * 2 * n)
    np.testing.assert_allclose(out[0], 2 * np.exp(2j * np.pi * nu * t[: 2 * n]), atol=1e-12)
    np.testing.assert_allclose(out[1], 2 * np.exp(2j * np.pi * nu * t[-2 * n:]), atol=1e-9)  # 409600 samples later
    mdl = y.task.module
    ph = mdl.phase
    mdl.nu = -0.25  # applies from the next frame, from the current phase
    y.task.exec()
    z = y.numpy.view(np.complex128).ravel()
    np.testing.assert_allclose(z[:4], 2 * np.exp(2j * np.pi * (ph - 0.25 * np.arange(4))), atol=1e-12)
    mdl.reset()
    y.task.exec()
    np.testing.assert_allclose(y.numpy.view(np.complex128).ravel()[0], 2.0)


def test_mixing_errors():
    with pytest.raises(ValueError, match="positive"):
        r4.nco(0, 0.1)
    with pytest.raises(TypeError, match="float32 or float64"):
        r4.nco(4, 0.1, dtype="int16")
    with pytest.raises(ValueError, match="fs"):
        r4.shift(r4.array(np.ones(4)), 1.0, fs=0)


# ---------------------------------------------------------------------------------- gain
@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
def test_normalize(iq, dtype):
    s = 7 * _signal(F * 50, iq, dtype).reshape(F, 50)
    s[1] = 0
    y = r4.normalize(r4.array(s, n_frames=F), power=2.0)
    v = y.numpy.view(CPLX[dtype]) if iq else y.numpy
    np.testing.assert_allclose(np.mean(np.abs(v[[0, 2]]) ** 2, axis=1), 2.0, rtol=1e-5)
    np.testing.assert_allclose(v[0] / s[0], v[0, 0] / s[0, 0], rtol=1e-5)  # one gain per frame
    assert np.all(v[1] == 0)


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
def test_agc_matches_reference_and_tracks(iq, dtype):
    s = _signal(2 * F * 200, iq, dtype) * np.repeat([0.1, 10.0], F * 200)
    alpha = 0.02
    y = _run_twice(lambda x: r4.agc(x, power=0.5, alpha=alpha, max_gain=100.0), s)
    p, ref = 0.5, np.empty(len(s), complex)
    for i, v in enumerate(s.astype(complex)):
        p += alpha * (abs(v) ** 2 - p)
        ref[i] = v * min(np.sqrt(0.5 / p), 100.0)
    np.testing.assert_allclose(y, ref if iq else ref.real, **_tol(dtype))
    for part in (y[400:600], y[-200:]):  # after the settling, power near 0.5 at both levels
        assert 0.3 < np.mean(np.abs(part) ** 2) < 0.8


def test_agc_max_gain_reset_and_errors():
    y = r4.agc(r4.array(np.zeros(100)), alpha=0.5, max_gain=10.0)
    assert np.all(y.numpy == 0) and np.isclose(y.task.module.gain, 10.0)
    y.task.module.reset()
    assert y.task.module.gain == 1.0
    with pytest.raises(ValueError, match="alpha"):
        r4.agc(r4.array(np.zeros(4)), alpha=0)
    with pytest.raises(ValueError, match="power"):
        r4.normalize(r4.array(np.zeros(4)), power=0)


# ---------------------------------------------------------------------------------- threads
MEMORY = {
    "resample": lambda x: r4.resample(x, 2, 1, [1.0, 1.0]),
    "farrow": lambda x: r4.farrow(x, 0.5),
    "shift": lambda x: r4.shift(x, 0.1),
    "agc": lambda x: r4.agc(x),
}


@pytest.mark.parametrize("name", MEMORY)
def test_modules_with_memory_are_not_replicable(no_auto_exec, name):
    x = r4.array(np.ones(16, dtype=np.float32))
    y = MEMORY[name](x)
    assert not y.task.replicable
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    with pytest.raises(Exception, match="replica"):
        spu.Sequence(x.task, fin.finalize, 3)


def test_nco_is_not_replicable_and_normalize_is(no_auto_exec):
    assert not r4.nco(8, 0.1).task.replicable
    x = r4.array(np.ones(16, dtype=np.float32))
    y = r4.normalize(x)
    assert y.task.replicable
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    spu.Sequence(x.task, fin.finalize, 3).exec_n_times(4)
