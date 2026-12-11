"""Lot 2: carrier recovery (coarse frequency, pilots, phase loop)."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

CPLX = {"float32": np.complex64, "float64": np.complex128}


def _psk(n, M, rng, offset=0.0):
    return np.exp(1j * (offset + 2 * np.pi / M * rng.integers(0, M, n)))


def _noise(n, snr_db, rng):
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 10 ** (-snr_db / 20) / np.sqrt(2)


# ---------------------------------------------------------------------------------- coarse
@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("M", [1, 2, 4, 8])
@pytest.mark.parametrize("frac", [-0.9, -0.3, 0.0, 0.45, 0.8])
def test_coarse_freq_estimates_and_corrects(frac, M, dtype):
    rng = np.random.default_rng(M)
    n, F = 1024, 3
    nu = frac / (2 * M)  # inside the range |nu| < 1 / (2 M)
    t = np.arange(n * F)
    s = _psk(n * F, M, rng) * np.exp(2j * np.pi * nu * t + 0.3j) + _noise(n * F, 20, rng)
    y = r4.coarse_freq(r4.array(s.astype(CPLX[dtype]).reshape(F, n), n_frames=F), M)
    est = y.task["nu"].numpy.ravel()
    np.testing.assert_allclose(est, nu, atol=2e-5)
    z = y.numpy.view(CPLX[dtype]).ravel()
    rot = (z / s.astype(CPLX[dtype])).astype(np.complex128)  # applied: e^{-2j pi sum nu}, continuous
    per_sample = np.repeat(est.astype(np.float64), n)
    expected = -2 * np.pi * np.cumsum(np.r_[0, per_sample[:-1]])
    err = np.angle(rot * np.exp(-1j * expected) * np.conj(rot[0]))
    assert np.max(np.abs(err)) < (2e-3 if dtype == "float32" else 1e-6)


def test_coarse_freq_smoothing_and_reset():
    rng = np.random.default_rng(0)
    n = 256
    x = r4.array(np.zeros(n, dtype=np.complex64))
    y = r4.coarse_freq(x, 4, alpha=0.5)
    mdl = y.task.module
    for nu in (0.01, 0.02):
        x.numpy[:] = (_psk(n, 4, rng) * np.exp(2j * np.pi * nu * np.arange(n))).astype(np.complex64).view(np.float32)
        y.task.exec()
    # the frame of zeros run at construction sets 0, then halfway to 0.01, then halfway to 0.02
    assert abs(mdl.nu - (0.005 + 0.02) / 2) < 1e-4
    mdl.reset()
    assert mdl.nu == 0


def test_coarse_freq_errors():
    x = r4.array(np.ones(16, dtype=np.complex64))
    with pytest.raises(ValueError, match="n_fft"):
        r4.coarse_freq(x, 4, n_fft=8)
    with pytest.raises(ValueError, match="IQ"):
        r4.coarse_freq(r4.array(np.ones(16)), 2)


# ---------------------------------------------------------------------------------- pilots
def _lr_reference(frame, p, q, K):
    z = [frame[b: b + p.size] * np.conj(p) for b in q]
    acc = sum(sum(zb[k] * np.conj(zb[k - m]) for zb in z for k in range(m, p.size)) / (p.size - m) for m in range(1, K + 1))
    nu = np.angle(acc) / (np.pi * (K + 1))
    s = sum(zb[k] * np.exp(-2j * np.pi * nu * (b + k)) for zb, b in zip(z, q) for k in range(p.size))
    return nu, np.angle(s)


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("K", [None, 3, 15])
def test_pilot_sync_matches_the_formulas(K, dtype):
    rng = np.random.default_rng(2)
    n, F, L = 400, 3, 36
    q = [0, 150, 300]
    p = _psk(L, 4, rng, np.pi / 4)
    nu, phi = 0.004, -1.1
    frames = _psk(n * F, 4, rng, np.pi / 4).reshape(F, n)
    for b in q:
        frames[:, b: b + L] = p
    t = np.arange(n * F).reshape(F, n)
    s = frames * np.exp(2j * np.pi * nu * t + 1j * phi) + _noise(n * F, 15, rng).reshape(F, n)
    s = s.astype(CPLX[dtype])
    y = r4.pilot_sync(r4.array(s, n_frames=F), p, q, n_lags=K)
    k = L // 2 if K is None else K
    for f in range(F):
        ref_nu, ref_phi = _lr_reference(s[f].astype(np.complex128), p, q, k)
        tol = 1e-5 if dtype == "float32" else 1e-10
        assert abs(y.task["nu"].numpy[f, 0] - ref_nu) < tol
        assert abs(np.angle(np.exp(1j * (y.task["phase"].numpy[f, 0] - ref_phi)))) < 10 * tol
        out = y.numpy.view(CPLX[dtype])[f]
        np.testing.assert_allclose(out, s[f] * np.exp(-1j * (2 * np.pi * ref_nu * np.arange(n) + ref_phi)), atol=1e-4)
        assert abs(ref_nu - nu) < (1e-3 if k < 10 else 3e-4)  # fewer lags, less accurate
    out = y.numpy.view(CPLX[dtype])
    assert np.mean(np.abs(out[:, q[1]: q[1] + L] - p)) < 0.3  # the pilots come out as sent


def test_pilot_sync_matches_legacy_dvbs2_estimator():
    """Luise-Reggiannini of dvbs2: pilots (1 + j) / sqrt 2, blocks of 36 symbols, K = 18."""
    rng = np.random.default_rng(4)
    n, L, nu = 3000, 36, 0.003
    q = [0, 1476]
    p = np.full(L, (1 + 1j) / np.sqrt(2))
    s = _psk(n, 4, rng, np.pi / 4)
    for b in q:
        s[b: b + L] = p
    s = s * np.exp(2j * np.pi * nu * np.arange(n))
    # dvbs2: z = x (1 - j) (not normalized), mean over k of z[k] conj(z[k - m]) / (2 (Lp - m)), Lp = 18 ... in
    # complex samples: the legacy Lp counts reals of the frame as complex symbols, same estimator up to a gain
    z = [s[b: b + L] * (1 - 1j) for b in q]
    acc = sum(sum(zb[k] * np.conj(zb[k - m]) for zb in z for k in range(m, L)) / (2 * (L - m)) for m in range(1, 19))
    legacy = np.angle(acc) / (19 * np.pi)
    y = r4.pilot_sync(r4.array(s.astype(np.complex64)), p, q, n_lags=18)
    assert abs(y.task["nu"].numpy[0, 0] - legacy) < 1e-6 and abs(legacy - nu) < 1e-6


def test_pilot_sync_errors():
    x = r4.array(np.ones(16, dtype=np.complex64))
    with pytest.raises(ValueError, match="does not fit"):
        r4.pilot_sync(x, [1, 1, 1, 1], [14])
    with pytest.raises(ValueError, match="n_lags"):
        r4.pilot_sync(x, [1, 1, 1, 1], [0], n_lags=4)


# ---------------------------------------------------------------------------------- costas
@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("M,offset", [(2, 0.0), (4, np.pi / 4), (8, 0.0)])
@pytest.mark.parametrize("nu", [0.0, 5e-4, -1e-3])
def test_costas_locks(nu, M, offset, dtype):
    rng = np.random.default_rng(M)
    n, F = 2000, 4
    sym = _psk(n * F, M, rng, offset)
    s = sym * np.exp(2j * np.pi * nu * np.arange(n * F) + 0.2j) + _noise(n * F, 25, rng)
    x = r4.array(s.astype(CPLX[dtype]).reshape(F, n), n_frames=F)
    y = r4.costas(x, M, offset=offset, bandwidth=0.02)
    out = y.numpy.view(CPLX[dtype]).ravel()[-2000:]
    err = np.angle(out * np.conj(sym[-2000:]))
    err = np.angle(np.exp(1j * M * err)) / M  # modulo 2 pi / M
    assert np.std(err) < 0.1 and abs(np.mean(err)) < 0.02
    assert abs(y.task.module.nu - nu) < 1e-4


def test_costas_reset_and_errors():
    x = r4.array(np.exp(0.5j * np.ones(100)).astype(np.complex64))
    y = r4.costas(x, 2, bandwidth=0.1)
    assert abs(y.task.module.phase - 0.5) < 0.05
    y.task.module.reset()
    assert y.task.module.phase == 0
    with pytest.raises(ValueError, match="bandwidth"):
        r4.costas(x, 2, bandwidth=1.5)


# ---------------------------------------------------------------------------------- threads
@pytest.mark.parametrize("name", ["coarse_freq", "pilot_sync", "costas"])
def test_carrier_modules_are_not_replicable(no_auto_exec, name):
    x = r4.array(np.ones(16, dtype=np.complex64))
    y = {"coarse_freq": lambda: r4.coarse_freq(x, 4), "pilot_sync": lambda: r4.pilot_sync(x, [1, 1, 1], [0]),
         "costas": lambda: r4.costas(x, 4)}[name]()
    assert not y.task.replicable
