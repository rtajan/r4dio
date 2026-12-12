"""channel(fading=...): flat Rayleigh and Rice fading with a Doppler spread."""

import numpy as np
import pytest
from scipy.special import j0

import r4dio as r4


def _h(n, **kw):
    y = r4.channel(r4.array(np.ones(n, np.complex128)), **kw)
    return y.numpy.view(np.complex128)[0], y.task.module


def test_rayleigh_statistics():
    h, m = _h(2_000_000, fading="rayleigh", doppler=2e-3, seed=4)
    assert m.faded and m.doppler == 2e-3 and m.k_factor == 0 and m.n_sinusoids == 16
    p = np.abs(h) ** 2
    assert abs(p.mean() - 1) < 0.03
    for level in (0.01, 0.1, 1.0):  # P(|h|^2 < a) = 1 - exp(-a)
        assert abs(np.mean(p < level) - (1 - np.exp(-level))) < 0.1 * (1 - np.exp(-level)) + 0.003
    assert abs(np.mean(h)) < 0.05  # zero mean
    assert abs(np.mean(h.real**2) - np.mean(h.imag**2)) < 0.05  # circular


def test_autocorrelation_is_clarke():
    fd = 5e-3
    acc = 0
    for seed in range(8):
        h, _ = _h(400_000, fading="rayleigh", doppler=fd, seed=seed, n_sinusoids=32)
        taus = np.array([0, 20, 50, 80, 120, 200])
        acc = acc + np.array([np.mean(h[t:] * np.conj(h[: h.size - t])).real for t in taus])
    np.testing.assert_allclose(acc / 8, j0(2 * np.pi * fd * taus), atol=0.08)


def test_rice_mean_and_power():
    K = 4.0
    h, m = _h(2_000_000, fading="rice", doppler=2e-3, k_factor=K, seed=5)
    assert abs(m.k_factor - K) < 1e-12
    assert abs(np.mean(h) - np.sqrt(K / (K + 1))) < 0.03
    assert abs(np.mean(np.abs(h) ** 2) - 1) < 0.03
    assert abs(np.var(h) - 1 / (K + 1)) < 0.02


def test_frames_are_continuous_and_reset_restarts():
    one, _ = _h(30_000, fading="rayleigh", doppler=1e-3, seed=6)
    x = r4.array(np.ones((3, 10_000), np.complex128), n_frames=3)
    y = r4.channel(x, fading="rayleigh", doppler=1e-3, seed=6)
    np.testing.assert_allclose(y.numpy.view(np.complex128).ravel(), one, atol=1e-9)
    y.task.module.reset()
    y.task.exec()
    np.testing.assert_allclose(y.numpy.view(np.complex128).ravel(), one, atol=1e-9)


def test_doppler_zero_is_a_constant_gain_and_seeds_differ():
    h, _ = _h(1000, fading="rayleigh", doppler=0.0, seed=1)
    assert np.allclose(h, h[0])
    h2, _ = _h(1000, fading="rayleigh", doppler=0.0, seed=2)
    assert h2[0] != h[0]


def test_fading_then_noise():
    """The noise is added after the fading, and it is the same noise as without fading."""
    x = r4.array(np.ones(5000, np.complex128))
    h, _ = _h(5000, fading="rayleigh", doppler=1e-3, seed=3)
    y = r4.channel(x, fading="rayleigh", doppler=1e-3, noise=0.1, seed=3).numpy.view(np.complex128)[0]
    w = r4.channel(r4.array(np.zeros(5000, np.complex128)), noise=0.1, seed=3).numpy.view(np.complex128)[0]
    np.testing.assert_allclose(y, h + w, atol=1e-12)


def test_errors():
    x = r4.array(np.ones(8, np.complex64))
    with pytest.raises(ValueError, match="'fading'"):
        r4.channel(x, fading="nakagami")
    with pytest.raises(ValueError, match="k_factor"):
        r4.channel(x, fading="rayleigh", k_factor=2)
    with pytest.raises(ValueError, match="doppler"):
        r4.channel(x, fading="rayleigh", doppler=0.6)
    with pytest.raises(ValueError, match="need a fading"):
        r4.channel(x, doppler=0.01)
    with pytest.raises(ValueError, match="IQ signal"):
        r4.channel(r4.array(np.ones(8)), fading="rayleigh", iq=False)
