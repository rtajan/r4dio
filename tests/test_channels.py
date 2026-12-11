"""Test channel and SNR estimation (M2M4)."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

CPLX = {"float32": np.complex64, "float64": np.complex128}


def _out(y, iq, dtype):
    return (y.numpy.view(CPLX[dtype]) if iq else y.numpy).ravel().copy()


# ---------------------------------------------------------------------------------- channel
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_channel_without_noise_matches_the_formula(dtype):
    n, nu, phase, gain = 500, 0.013, 0.7, 2.5
    s = (np.random.default_rng(0).standard_normal(2 * n).view(np.complex128)).astype(CPLX[dtype])
    x = r4.array(s.reshape(2, -1), n_frames=2)
    y = r4.channel(x, gain=gain, nu=nu, phase=phase)
    ref = gain * np.exp(1j * (phase + 2 * np.pi * nu * np.arange(n))) * s
    np.testing.assert_allclose(_out(y, True, dtype), ref, atol=1e-4 if dtype == "float32" else 1e-10)


def test_channel_is_continuous_across_executions_and_frames():
    n = 64
    x = r4.array(np.ones((2, n), np.complex128), n_frames=2)
    y = r4.channel(x, nu=0.01)
    first = _out(y, True, "float64")
    y.task.exec()
    t = np.arange(4 * n)
    np.testing.assert_allclose(np.r_[first, _out(y, True, "float64")], np.exp(2j * np.pi * 0.01 * t), atol=1e-10)


@pytest.mark.parametrize("iq", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_channel_noise_power_and_seed(iq, dtype):
    n = 200_000
    s = np.zeros(n, CPLX[dtype] if iq else dtype)
    y = _out(r4.channel(r4.array(s), noise=0.3, seed=4), iq, dtype)
    assert abs(np.var(y) - 0.3) < 0.01
    if iq:  # circular: the power is split between I and Q
        assert abs(np.var(y.real) - 0.15) < 0.01 and abs(np.var(y.imag) - 0.15) < 0.01
    same = _out(r4.channel(r4.array(s), noise=0.3, seed=4), iq, dtype)
    other = _out(r4.channel(r4.array(s), noise=0.3, seed=5), iq, dtype)
    assert np.array_equal(y, same) and not np.array_equal(y, other)


def test_channel_snr_parameter():
    y = _out(r4.channel(r4.array(np.zeros(100_000, np.complex128)), snr=6.0, gain=2.0, seed=1), True, "float64")
    assert abs(np.var(y) / 4 - 10 ** -0.6) < 0.005  # relative to the power of the signal after the gain


def test_channel_phase_noise_is_a_random_walk():
    n, sigma = 100_000, 0.01
    y = _out(r4.channel(r4.array(np.ones(n, np.complex128)), phase_noise=sigma, seed=3), True, "float64")
    np.testing.assert_allclose(np.abs(y), 1, atol=1e-12)
    d = np.diff(np.unwrap(np.angle(y)))
    assert abs(np.std(d) - sigma) < 2e-4 and abs(np.mean(d)) < 2e-4


def test_channel_live_parameters_and_reset():
    x = r4.array(np.ones(8, np.complex128))
    y = r4.channel(x)
    mdl = y.task.module
    mdl.gain, mdl.nu = 3.0, 0.25
    y.task.exec()
    np.testing.assert_allclose(_out(y, True, "float64"), 3 * np.exp(0.5j * np.pi * np.arange(8)), atol=1e-12)
    mdl.noise = 1.0
    assert mdl.noise == 1.0
    with pytest.raises(Exception, match="noise"):
        mdl.noise = -1.0
    mdl.noise, mdl.nu = 0.0, 0.1
    y.task.exec()
    mdl.reset()
    y.task.exec()
    np.testing.assert_allclose(_out(y, True, "float64"), 3 * np.exp(0.2j * np.pi * np.arange(8)), atol=1e-12)


def test_channel_errors():
    with pytest.raises(ValueError, match="IQ"):
        r4.channel(r4.array(np.ones(4)), nu=0.1)
    with pytest.raises(ValueError, match="not both"):
        r4.channel(r4.array(np.ones(4)), noise=0.1, snr=3)
    with pytest.raises(ValueError, match="positive"):
        r4.channel(r4.array(np.ones(4)), noise=-1)


# -------------------------------------------------------------------------------------- SNR
def _m2m4(z):
    m2, m4 = np.mean(np.abs(z) ** 2), np.mean(np.abs(z) ** 4)
    s = np.sqrt(max(0.0, 2 * m2 * m2 - m4))
    return 10 * np.log10(s / (m2 - s)), s, m2 - s


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_snr_matches_the_formula_and_passes_the_signal(dtype):
    rng = np.random.default_rng(2)
    z = (np.exp(1j * np.pi / 4 * rng.integers(0, 8, 3000)) * 0.7 + 0.2 * rng.standard_normal(3000)).astype(CPLX[dtype])
    x = r4.array(z.reshape(3, -1), n_frames=3)
    e = r4.snr_m2m4(x)
    assert np.array_equal(_out(e, True, dtype), z)
    for f in range(3):
        ref = _m2m4(z.reshape(3, -1)[f].astype(np.complex128))
        got = [e.task[k].numpy[f, 0] for k in ("snr", "signal", "noise")]
        np.testing.assert_allclose(got, ref, rtol=1e-4)


@pytest.mark.parametrize("snr", [3.0, 10.0, 20.0])
def test_snr_of_qpsk_through_the_channel(snr):
    s = np.exp(1j * np.pi / 2 * np.random.default_rng(0).integers(0, 4, 50_000) + 0.3j)
    e = r4.snr_m2m4(r4.channel(r4.array(s), snr=snr, gain=0.2, nu=0.01, seed=1))
    assert abs(e.task["snr"].numpy[0, 0] - snr) < 0.2  # blind: insensitive to gain, frequency and phase


def test_snr_smoothing_noiseless_and_reset():
    rng = np.random.default_rng(1)
    z = np.exp(1j * np.pi / 2 * rng.integers(0, 4, 400)).reshape(4, -1)
    noisy = z + 0.3 * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape))
    e = r4.snr_m2m4(r4.array(noisy, n_frames=4), alpha=0.5)
    m = np.zeros(2)
    for f in range(4):  # first frame alone, then smoothed
        a = 1.0 if f == 0 else 0.5
        m += a * (np.array([np.mean(np.abs(noisy[f]) ** 2), np.mean(np.abs(noisy[f]) ** 4)]) - m)
    s = np.sqrt(2 * m[0] ** 2 - m[1])
    assert np.isclose(e.task["snr"].numpy[3, 0], 10 * np.log10(s / (m[0] - s)), rtol=1e-6)
    clean = r4.snr_m2m4(r4.array(z[0]))
    assert clean.task["snr"].numpy[0, 0] == 300 and clean.task.module.noise == 0
    clean.task.module.reset()
    assert clean.task.module.snr == 0


def test_snr_errors():
    with pytest.raises(ValueError, match="IQ"):
        r4.snr_m2m4(r4.array(np.ones(4)))
    with pytest.raises(ValueError, match="alpha"):
        r4.snr_m2m4(r4.array(np.ones(4, np.complex64)), alpha=0)


@pytest.mark.parametrize("factory", [lambda x: r4.channel(x, noise=0.1), lambda x: r4.snr_m2m4(x)])
def test_channel_modules_are_not_replicable(no_auto_exec, factory):
    x = r4.array(np.ones(16, np.complex64))
    y = factory(x)
    assert not y.task.replicable
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    with pytest.raises(Exception, match="replica"):
        spu.Sequence(x.task, fin.finalize, 3)
