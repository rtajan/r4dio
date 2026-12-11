"""OFDM modulation, synchronization, channel estimation, equalization; select; psd."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(42)


def qpsk(n):
    return (rng.choice([-1, 1], n) + 1j * rng.choice([-1, 1], n)) / np.sqrt(2)


def cplx(s, dtype=np.complex64):
    return s.numpy.view(dtype)


def ref_mod(x, n_fft, n_cp, ks):
    """numpy reference of ofdm_mod: rows of K values -> rows of n_fft + n_cp samples."""
    X = np.zeros((x.shape[0], n_fft), complex)
    X[:, ks] = x
    s = np.fft.ifft(X, axis=1) * n_fft / np.sqrt(len(ks))
    return np.c_[s[:, n_fft - n_cp :], s]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(("n_fft", "n_cp", "ks"), [(64, 16, None), (64, 16, [*range(-26, 0), *range(1, 27)]),
                                                   (48, 0, [5, 3, 1]), (60, 60, [-1, 0, 1])])  # fmt: skip
def test_mod_matches_numpy_and_demod_inverts(dtype, n_fft, n_cp, ks):
    K = n_fft if ks is None else len(ks)
    data = qpsk(3 * K)
    x = r4.array(data.astype(dtype))
    y = r4.ofdm_mod(x, n_fft, n_cp, ks)
    assert len(y) == 2 * 3 * (n_fft + n_cp) and r4.is_iq(y)
    ref = ref_mod(data.reshape(3, K), n_fft, n_cp, list(range(n_fft)) if ks is None else ks)
    tol = 1e-5 if dtype == np.complex64 else 1e-12
    np.testing.assert_allclose(cplx(y, dtype).reshape(3, -1), ref, atol=tol)
    for backoff in sorted({0, n_cp // 2, n_cp}):
        z = r4.ofdm_demod(y, n_fft, n_cp, ks, backoff=backoff)
        np.testing.assert_allclose(cplx(z, dtype)[0], data, atol=10 * tol)


def test_mod_keeps_the_power():
    ks = [*range(-100, 0), *range(1, 101)]
    y = r4.ofdm_mod(r4.array(qpsk(200 * 50).astype(np.complex64)), 256, 32, ks)
    assert np.mean(np.abs(cplx(y)) ** 2) == pytest.approx(1, rel=0.02)


def test_mod_several_frames():
    data = qpsk(2 * 8).reshape(2, 8)
    y = r4.ofdm_mod(r4.array(data.astype(np.complex64), n_frames=2), 16, 4, [1, 2, 3, 4])
    assert y.numpy.shape == (2, 2 * 2 * 20)
    z = r4.ofdm_demod(y, 16, 4, [1, 2, 3, 4])
    np.testing.assert_allclose(cplx(z), data, atol=1e-5)
    assert y.task.module.n_symbols == 2 and y.task.module.carriers == [1, 2, 3, 4]


def test_backoff_corrects_the_rotation_in_a_channel():
    """With a channel shorter than the margin left by the back-off, demod gives H X exactly."""
    n_fft, n_cp, ks = 64, 16, list(range(64))
    data = qpsk(64 * 4)
    tx = cplx(r4.ofdm_mod(r4.array(data.astype(np.complex64)), n_fft, n_cp))[0]
    taps = np.array([1, 0.5j, 0.25])
    rx = np.convolve(tx, taps)[: tx.size]
    H = np.fft.fft(taps, n_fft)
    z = cplx(r4.ofdm_demod(r4.array(rx.astype(np.complex64)), n_fft, n_cp, backoff=8))[0].reshape(4, 64)
    np.testing.assert_allclose(z[1:], (data.reshape(4, 64) * H)[1:], atol=1e-4)  # symbol 0: no previous one


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"carriers": [1, 1]}, "twice"),
        ({"carriers": [1, -63]}, "twice"),
        ({"carriers": [64]}, "out of"),
        ({"carriers": []}, "at least one"),
        ({"n_cp": 65}, "n_cp"),
    ],
)
def test_mod_bad_arguments(kw, match):
    x = r4.array(np.zeros(64, np.complex64))
    with pytest.raises(ValueError, match=match):
        r4.ofdm_mod(x, 64, **kw)


def test_mod_and_demod_need_whole_symbols_and_iq():
    with pytest.raises(ValueError, match="whole number"):
        r4.ofdm_mod(r4.array(np.zeros(10, np.complex64)), 8, 2, [1, 2, 3])
    with pytest.raises(ValueError, match="whole number"):
        r4.ofdm_demod(r4.array(np.zeros(11, np.complex64)), 8, 2)
    with pytest.raises(ValueError, match="backoff"):
        r4.ofdm_demod(r4.array(np.zeros(10, np.complex64)), 8, 2, backoff=3)
    with pytest.raises(ValueError, match="IQ"):
        r4.ofdm_mod(r4.array(np.zeros(8, np.float32)), 8)


# --- synchronization


def make_frames(n_fft, n_cp, n, n_frames, delay, nu, snr_db=None):
    pre = r4.ofdm.preamble(n_fft, n_cp).astype(complex)
    frames = np.c_[np.tile(pre, (n_frames, 1)), qpsk(n_frames * (n - pre.size)).reshape(n_frames, -1)].ravel()
    rx = np.r_[np.zeros(delay), frames][: frames.size] * np.exp(2j * np.pi * nu * np.arange(frames.size))
    if snr_db is not None:
        rx += 10 ** (-snr_db / 20) * (rng.normal(size=rx.size) + 1j * rng.normal(size=rx.size)) / np.sqrt(2)
    return frames, rx


@pytest.mark.parametrize("delay", [0, 1, 57, 399])
@pytest.mark.parametrize("nu", [0.0, 0.004, -0.007])
def test_sync_finds_start_and_frequency(delay, nu):
    n_fft, n_cp, n = 64, 16, 400
    frames, rx = make_frames(n_fft, n_cp, n, 4, delay, nu)
    x = r4.array(rx.astype(np.complex64).reshape(4, n), n_frames=4)
    y = r4.ofdm_sync(x, n_fft, n_cp)
    t = y.task
    buf = np.r_[np.zeros(n), rx]  # what the module sees: the previous frame, then the current one
    for f in range(1, 4):
        off = int(t["offset"].numpy[f, 0])
        assert abs(off - delay) <= 4  # a few samples off at most, inside the prefix
        assert t["nu"].numpy[f, 0] == pytest.approx(nu, abs=1e-5)
        assert t["metric"].numpy[f, 0] == pytest.approx(1, abs=1e-3)
        # the n samples from the start, frequency corrected (phase 0 at the start)
        seg = buf[f * n + off : f * n + off + n] * np.exp(-2j * np.pi * t["nu"].numpy[f, 0] * np.arange(n))
        np.testing.assert_allclose(cplx(y)[f], seg, atol=2e-3)


def test_sync_without_correction_keeps_the_offset():
    frames, rx = make_frames(64, 16, 400, 2, 10, 0.003)
    y = r4.ofdm_sync(r4.array(rx.astype(np.complex64).reshape(2, 400), n_frames=2), 64, 16, correct=False)
    off = int(y.task["offset"].numpy[1, 0])
    np.testing.assert_allclose(cplx(y)[1], rx[off : off + 400], atol=1e-6)


def test_sync_in_noise_and_multipath_is_precise():
    n_fft, n_cp, n = 64, 16, 880
    frames, _ = make_frames(n_fft, n_cp, n, 30, 0, 0.0)
    rx = np.convolve(frames, [1, 0.4j, 0.2])[: frames.size]
    rx = np.r_[np.zeros(123), rx][: frames.size] * np.exp(2j * np.pi * 0.3 / 64 * np.arange(rx.size))
    rx += 10 ** (-20 / 20) * (rng.normal(size=rx.size) + 1j * rng.normal(size=rx.size)) / np.sqrt(2)
    x = r4.array(rx.astype(np.complex64).reshape(30, n), n_frames=30)
    t = r4.ofdm_sync(x, n_fft, n_cp).task
    off = t["offset"].numpy[1:, 0]
    assert np.all((off >= 123 - 5) & (off <= 123 + 1))  # a few samples early at most: within the prefix
    assert np.all(np.abs(t["nu"].numpy[1:, 0] * 64 - 0.3) < 0.03)


def test_sync_threshold_skips_frames_without_preamble(tmp_path):
    n_fft, n_cp, n = 32, 8, 200
    frames, rx = make_frames(n_fft, n_cp, n, 6, 5, 0.0)
    rx[3 * n : 4 * n] = 0.05 * qpsk(n)  # frame 3: noise only, its preamble is lost
    path = tmp_path / "rx.cf32"
    rx.astype(np.complex64).tofile(path)
    spu.Task.call_auto_exec = False
    try:
        x = r4.source_file(path, n)
        y = r4.ofdm_sync(x, n_fft, n_cp, threshold=0.8)
        sink = r4.sink_file(y, tmp_path / "y.cf32")
        spu.Sequence(x.task, sink, 1).exec()
    finally:
        spu.Task.call_auto_exec = True
    out = np.fromfile(tmp_path / "y.cf32", np.complex64).reshape(-1, n)
    m = y.task.module
    # executions 0 (empty memory) and 3 (the preamble of frame 3 is lost): skipped
    assert m.n_skipped == 2 and out.shape[0] == 4
    assert m.threshold == pytest.approx(0.8) and m.n_fft == 32 and m.n_cp == 8


def test_sync_smoothing():
    frames, rx = make_frames(64, 16, 400, 3, 0, 0.004)
    y = r4.ofdm_sync(r4.array(rx.astype(np.complex64).reshape(3, 400), n_frames=3), 64, 16, alpha=0.5)
    nu = y.task["nu"].numpy[:, 0]
    # frame 0: the memory is empty (metric 0 everywhere: start 0, nu from noise-free zeros = 0)
    assert nu[2] == pytest.approx(nu[1] + 0.5 * (0.004 - nu[1]), abs=1e-5)


@pytest.mark.parametrize(
    ("kw", "match"),
    [({"n_fft": 63}, "even"), ({"n_cp": 65}, "n_cp"), ({"alpha": 0.0}, "alpha"), ({"n_fft": 512}, "cannot hold")],
)
def test_sync_bad_arguments(kw, match):
    x = r4.array(np.zeros(400, np.complex64))
    args = {"n_fft": 64, **kw}
    with pytest.raises(ValueError, match=match):
        r4.ofdm_sync(x, **args)


def test_sync_threshold_needs_one_frame():
    x = r4.array(np.zeros((2, 400), np.complex64), n_frames=2)
    with pytest.raises(ValueError, match="one frame per execution"):
        r4.ofdm_sync(x, 64, 16, threshold=0.5)


def test_preamble():
    for n_fft, n_cp in [(64, 16), (128, 0), (8, 8)]:
        p = r4.ofdm.preamble(n_fft, n_cp, seed=3, dtype=np.complex128)
        assert p.size == n_fft + n_cp and p.dtype == np.complex128
        body = p[n_cp:]
        np.testing.assert_allclose(body[: n_fft // 2], body[n_fft // 2 :], atol=1e-12)
        np.testing.assert_allclose(p[:n_cp], body[n_fft - n_cp :])
        assert np.mean(np.abs(body) ** 2) == pytest.approx(1)
    with pytest.raises(ValueError):
        r4.ofdm.preamble(63)
    with pytest.raises(ValueError):
        r4.ofdm.preamble(6)
    with pytest.raises(ValueError):
        r4.ofdm.preamble(64, 65)


# --- channel estimation and equalization


def test_channel_estimate_is_exact_for_a_linear_channel():
    """A channel linear in frequency (and in time) is found exactly between the pilots."""
    ks = list(range(-8, 9))
    M, K = 5, len(ks)
    f = np.array(ks, float)
    H = (1 + 0.1 * f)[None, :] * (1 + 0.2j * np.arange(M))[:, None]
    mask = np.zeros((M, K), bool)
    mask[0, ::4] = mask[4, ::4] = True  # pilots in symbols 0 and 4, subcarriers -8, -4, 0, 4, 8
    X = qpsk(M * K).reshape(M, K)
    X[mask] = 1 - 1j
    y = r4.array((H * X).ravel().astype(np.complex64))
    h = r4.ofdm.channel_estimate(y, 32, ks, mask, X)
    np.testing.assert_allclose(cplx(h)[0].reshape(M, K), H, atol=1e-5)


def test_channel_estimate_follows_a_delay():
    """A pure delay (phase slope) between widely spaced pilots is interpolated in phase."""
    n_fft, ks = 64, list(range(-26, 27))
    f = np.array(ks, float)
    H = np.exp(-2j * np.pi * 3.0 * f / n_fft)  # 3 samples late: 1.77 rad between pilots
    mask = np.zeros((1, len(ks)), bool)
    mask[0, ::6] = mask[0, -1] = True
    h = r4.ofdm.channel_estimate(r4.array(H.astype(np.complex64)), n_fft, ks, mask, np.ones((1, len(ks))))
    np.testing.assert_allclose(cplx(h)[0], H, atol=1e-5)


def test_channel_estimate_values_as_list_and_edges():
    ks = [1, 2, 3, 4]
    mask = np.array([[False, True, True, False]])
    y = r4.array(np.array([9, 2, 4, 9], dtype=np.complex64))
    h = r4.ofdm.channel_estimate(y, 16, ks, mask, [2, 2])  # 1-D: the pilots in order
    np.testing.assert_allclose(cplx(h)[0], [1, 1, 2, 2])  # constant beyond the pilots


def test_channel_estimate_bad_arguments():
    y = r4.array(np.ones(8, np.complex64))
    mask = np.zeros((2, 4), bool)
    with pytest.raises(ValueError, match="at least one pilot"):
        r4.ofdm.channel_estimate(y, 8, [0, 1, 2, 3], mask, np.ones((2, 4)))
    mask[0, 0] = True
    with pytest.raises(ValueError, match="null"):
        r4.ofdm.channel_estimate(y, 8, [0, 1, 2, 3], mask, np.zeros((2, 4)))
    with pytest.raises(ValueError, match="shape"):
        r4.ofdm.channel_estimate(y, 8, [0, 1, 2, 3], mask[:1], np.ones((1, 4)))
    with pytest.raises(ValueError, match="pilots"):
        r4.ofdm.channel_estimate(y, 8, [0, 1, 2, 3], mask, [1, 2])
    with pytest.raises(ValueError, match="grid"):
        r4.ofdm.channel_estimate(y, 8, [0, 1, 2], mask, [1])


def test_sync_threshold_can_change_while_running(tmp_path):
    """`threshold` changed between frames applies from the next frame, in a running sequence."""
    n_fft, n_cp, n = 32, 8, 200
    frames, rx = make_frames(n_fft, n_cp, n, 6, 5, 0.0)
    rx[3 * n : 4 * n] = 0.05 * qpsk(n)  # frame 3: noise only
    path = tmp_path / "rx.cf32"
    rx.astype(np.complex64).tofile(path)
    spu.Task.call_auto_exec = False
    try:
        x = r4.source_file(path, n)
        y = r4.ofdm_sync(x, n_fft, n_cp, threshold=0.8)
        seq = spu.Sequence(x.task, y.task, 1)
        m = y.task.module
        seq.exec_n_times(3)  # executions 0 (empty memory: skipped), 1, 2
        m.threshold = 0.0  # never skip from now on
        seq.exec_n_times(2)  # execution 3 (no preamble) is not skipped
    finally:
        spu.Task.call_auto_exec = True
    assert m.n_skipped == 1 and m.threshold == 0.0


def test_equalize_noise_can_change():
    yv = qpsk(16)
    hv = rng.normal(size=16) + 1j * rng.normal(size=16)
    y = r4.array((yv * hv).astype(np.complex128))
    h = r4.array(hv.astype(np.complex128))
    e = r4.ofdm.equalize(y, h)
    e.task.module.noise = 0.1
    e.task.exec()
    np.testing.assert_allclose(cplx(e, np.complex128)[0], yv * hv * np.conj(hv) / (np.abs(hv) ** 2 + 0.1), atol=1e-12)
    with pytest.raises(Exception, match="positive or null"):
        e.task.module.noise = -1.0
    assert e.task.module.noise == pytest.approx(0.1)


def test_equalize():
    yv = qpsk(16)
    hv = rng.normal(size=16) + 1j * rng.normal(size=16)
    y = r4.array((yv * hv).astype(np.complex128))
    h = r4.array(hv.astype(np.complex128))
    np.testing.assert_allclose(cplx(r4.ofdm.equalize(y, h), np.complex128)[0], yv, atol=1e-12)
    mmse = cplx(r4.ofdm.equalize(y, h, noise=0.1), np.complex128)[0]
    np.testing.assert_allclose(mmse, yv * hv * np.conj(hv) / (np.abs(hv) ** 2 + 0.1), atol=1e-12)
    zero = r4.array(np.zeros(16, np.complex128))
    assert np.all(cplx(r4.ofdm.equalize(y, zero), np.complex128) == 0)  # a null channel gives 0
    with pytest.raises(ValueError):
        r4.ofdm.equalize(y, h, noise=-1.0)
    with pytest.raises(TypeError):
        r4.ofdm.equalize(y, r4.array(np.zeros(16, np.complex64)))
    with pytest.raises(ValueError):
        r4.ofdm.equalize(y, r4.array(np.zeros(8, np.complex128)))


# --- select


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_select(dtype):
    v = (np.arange(10) + (1j * np.arange(10) if np.iscomplexobj(np.zeros(1, dtype)) else 0)).astype(dtype)
    x = r4.array(np.stack([v, 2 * v]), n_frames=2)
    y = r4.select(x, [9, 0, 0, -2])
    got = y.numpy.view(dtype)
    np.testing.assert_array_equal(got, np.stack([v[[9, 0, 0, 8]], 2 * v[[9, 0, 0, 8]]]))
    assert r4.is_iq(y) == np.iscomplexobj(got)
    mask = np.arange(10) % 3 == 0
    np.testing.assert_array_equal(r4.select(x, mask).numpy.view(dtype)[0], v[mask])


def test_select_bad_indices():
    x = r4.array(np.zeros(4, np.float32))
    for bad in ([], [4], [-5], [True, False]):
        with pytest.raises(ValueError):
            r4.select(x, bad)


# --- psd


@pytest.mark.parametrize("iq", [True, False])
@pytest.mark.parametrize("window", ["hann", "hamming", "blackman", "rect"])
def test_psd_matches_scipy(iq, window):
    signal = pytest.importorskip("scipy.signal")
    z = (rng.normal(size=4096) + 1j * rng.normal(size=4096)) if iq else rng.normal(size=4096)
    x = r4.array(z.astype(np.complex128 if iq else np.float64))
    p = r4.psd(x, 128, window).numpy[0]
    _, ref = signal.welch(z, fs=1, window=window if window != "rect" else "boxcar", nperseg=128, noverlap=0,
                          detrend=False, return_onesided=not iq, scaling="density")  # fmt: skip
    np.testing.assert_allclose(p, np.fft.fftshift(ref) if iq else ref, rtol=1e-9)


def test_psd_odd_size_and_custom_window():
    z = rng.normal(size=63) + 1j * rng.normal(size=63)
    w = np.linspace(0.5, 1, 21)
    p = r4.psd(r4.array(z.astype(np.complex128)), 21, w).numpy[0]
    ref = np.mean(np.abs(np.fft.fft(z.reshape(3, 21) * w, axis=1)) ** 2, axis=0) / np.sum(w**2)
    np.testing.assert_allclose(p, np.fft.fftshift(ref), rtol=1e-9)


def test_psd_average():
    a = np.exp(2j * np.pi * 0.25 * np.arange(256))
    x = r4.array(np.stack([a, 3 * a]).astype(np.complex64), n_frames=2)
    p = r4.psd(x, 64, alpha=0.5).numpy
    assert p[1].max() == pytest.approx((1 + 0.5 * (9 - 1)) * p[0].max(), rel=1e-5)
    m = r4.psd(x, 64, alpha=0.5).task.module
    m.reset()
    assert m.alpha == 0.5 and m.n_fft == 64


def test_psd_bad_arguments():
    x = r4.array(np.zeros(100, np.complex64))
    with pytest.raises(ValueError, match="segments"):
        r4.psd(x, 64)
    with pytest.raises(ValueError, match="window"):
        r4.psd(x, 50, "kaiser")
    with pytest.raises(ValueError, match="values"):
        r4.psd(x, 50, np.ones(10))
    with pytest.raises(ValueError, match="null"):
        r4.psd(x, 50, np.zeros(50))
    with pytest.raises(ValueError, match="alpha"):
        r4.psd(x, 50, alpha=1.5)
