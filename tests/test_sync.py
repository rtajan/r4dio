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


@pytest.mark.parametrize("hold", [2, 4, 8, 16])
@pytest.mark.parametrize("eps", [0.0, 2e-3, -2e-3])
def test_gardner_hold_locks_close_to_the_exact_loop(eps, hold, tmp_path):
    """Symbols placed by blocks: same drift followed, EVM close to the exact loop."""
    rng = np.random.default_rng(int(1e4 * abs(eps)) + hold)
    a, s = _shaped(12000, 4, 0.5, eps, rng, snr_db=30)
    exact, m1 = _gardner_chain(s, 400, 4, tmp_path)
    out, mh = _gardner_chain(s, 400, 4, tmp_path, hold=hold)
    assert mh.hold == hold
    assert abs(mh.period - 4 / (1 + eps)) < 0.02 * 4
    assert _evm(a, out) < 0.08
    assert _evm(a, out) < _evm(a, exact) * 1.03  # 0.25 dB


def test_gardner_hold_1_is_the_exact_loop(tmp_path):
    rng = np.random.default_rng(7)
    a, s = _shaped(4000, 2, 0.3, 1e-3, rng, snr_db=25)
    out1, _ = _gardner_chain(s, 200, 2, tmp_path)
    out2, _ = _gardner_chain(s, 200, 2, tmp_path, hold=1)
    np.testing.assert_array_equal(out1, out2)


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
    with pytest.raises(ValueError, match="'hold'"):
        r4.gardner(x, 2, hold=0)
    with pytest.raises(ValueError, match="IQ"):
        r4.gardner(r4.array(np.ones(16)), 2)
    with pytest.raises(ValueError, match="one frame per execution"):
        r4.gardner(r4.array(np.ones((2, 8), dtype=np.complex64), n_frames=2), 2)
    with pytest.raises(ValueError, match="bandwidth"):
        r4.gardner(x, 2, bandwidth=0)


# ------------------------------------------------- detect: known fields, Chiani and JDA (lot B)


def _fields_frame(rng, n, fields, nu=0.0, start=0, noise=0.0):
    """A frame of random QPSK whose known fields (position, symbols) start at `start`."""
    f = np.exp(1j * np.pi / 2 * rng.integers(0, 4, n) + 1j * np.pi / 4)
    for pos, sym in fields:
        f[start + pos : start + pos + len(sym)] = sym
    f = f * np.exp(2j * np.pi * nu * np.arange(n) + 0.7j)
    return f + noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def _scores(frame, fields, **kw):
    """Scores of detect over [previous frame = `frame`, current frame = zeros]."""
    x = r4.array(np.stack([frame, np.zeros_like(frame)]).astype(np.complex128), n_frames=2)
    return r4.detect(x, fields, **kw).task


def _known(rng, n):
    return np.exp(1j * np.pi / 2 * rng.integers(0, 4, n) + 1j * np.pi / 4)


def _flat(fields):
    pos = np.concatenate([np.arange(p, p + len(s)) for p, s in fields])
    return pos, np.concatenate([np.asarray(s) for _, s in fields])


@pytest.mark.parametrize("method", ["ncc", "chiani", "jda"])
def test_fields_scores_match_numpy(method):
    rng = np.random.default_rng(10)
    fields = [(0, _known(rng, 12)), (30, _known(rng, 4)), (70, _known(rng, 10))]
    frame = _fields_frame(rng, 200, fields, nu=0.004, start=17, noise=0.3)
    t = _scores(frame, fields, method=method, nu_max=0.02, n_nu=16, correct=False)
    pos, p = _flat(fields)
    x = np.r_[frame, np.zeros(200)]
    nus = -0.02 + 0.04 * np.arange(16) / 16
    for d in (0, 17, 50, 120):
        v = x[d + pos]
        e = np.sum(np.abs(v) ** 2) * np.sum(np.abs(p) ** 2)
        if method == "ncc":
            ref = abs(np.vdot(p, v)) ** 2 / e
        elif method == "chiani":
            ref = sum(abs(np.vdot(s, x[d + q : d + q + len(s)])) for q, s in fields) ** 2 / e
        else:
            ref = max(abs(np.vdot(p * np.exp(2j * np.pi * nu * pos), v)) ** 2 for nu in nus) / e
        np.testing.assert_allclose(t["score"].numpy[1, d], ref, rtol=1e-9)
    assert t["offset"].numpy[1, 0] == 17


def test_one_field_at_zero_is_the_preamble():
    rng = np.random.default_rng(11)
    p = _known(rng, 20)
    frame = _fields_frame(rng, 120, [(0, p)], start=33, noise=0.2)
    a = _scores(frame, p)
    b = _scores(frame, [(0, p)])
    np.testing.assert_array_equal(a["score"].numpy, b["score"].numpy)
    for m in ("dncc",):
        np.testing.assert_array_equal(_scores(frame, p, method=m)["score"].numpy,
                                      _scores(frame, [(0, p)], method=m)["score"].numpy)


def test_fields_dncc_lags_stay_inside_each_field():
    rng = np.random.default_rng(12)
    fields = [(0, _known(rng, 8)), (40, _known(rng, 8))]
    frame = _fields_frame(rng, 160, fields, nu=0.05, start=9)
    t = _scores(frame, fields, method="dncc", n_lags=2)
    x = np.r_[frame, np.zeros(160)]
    d = 9
    ref = 0
    for m in (1, 2):
        c, ex, ep = 0, 0, 0
        for q, s in fields:
            s = np.asarray(s)
            v = x[d + q : d + q + len(s)]
            dv, ds = v[m:] * np.conj(v[:-m]), s[m:] * np.conj(s[:-m])
            c, ex, ep = c + np.vdot(ds, dv), ex + np.sum(np.abs(dv) ** 2), ep + np.sum(np.abs(ds) ** 2)
        ref += abs(c) ** 2 / (ex * ep) / 2
    np.testing.assert_allclose(t["score"].numpy[1, d], ref, rtol=1e-9)
    assert t["offset"].numpy[1, 0] == 9


def test_jda_finds_and_corrects_the_frequency():
    rng = np.random.default_rng(13)
    fields = [(0, _known(rng, 16)), (60, _known(rng, 8)), (180, _known(rng, 16))]
    frame = _fields_frame(rng, 400, fields, nu=0.0081, start=25, noise=0.1)
    nu_max, n_nu = 0.02, 400  # a step of 1e-4
    t = _scores(frame, fields, method="jda", nu_max=nu_max, n_nu=n_nu)
    assert t["offset"].numpy[1, 0] == 25
    assert abs(t["nu"].numpy[1, 0] - 0.0081) <= 1e-4
    y = t["out"].numpy[1].view(np.complex128)
    nu = t["nu"].numpy[1, 0]
    np.testing.assert_allclose(y, np.r_[frame, np.zeros(400)][25:425] * np.exp(-2j * np.pi * nu * np.arange(400)))
    raw = _scores(frame, fields, method="jda", nu_max=nu_max, n_nu=n_nu, correct=False)
    np.testing.assert_allclose(raw["out"].numpy[1].view(np.complex128), np.r_[frame, np.zeros(400)][25:425])


def test_chiani_and_jda_keep_their_peak_with_a_frequency_offset():
    """Two fields 150 symbols apart turned by nu: the plain score drops, not these two."""
    rng = np.random.default_rng(14)
    fields = [(0, _known(rng, 16)), (150, _known(rng, 16))]
    frame = _fields_frame(rng, 300, fields, nu=1 / 300, start=40, noise=0.1)  # half a turn
    peaks = {m: _scores(frame, fields, method=m)["peak"].numpy[1, 0] for m in ("ncc", "chiani", "jda")}
    assert peaks["ncc"] < 0.3 and peaks["chiani"] > 0.8 and peaks["jda"] > 0.9


def test_fields_errors():
    x = r4.array(np.zeros((1, 50), dtype=np.complex64))
    with pytest.raises(ValueError, match="overlap"):
        r4.detect(x, [(0, [1, 1, 1]), (2, [1, 1])])
    with pytest.raises(ValueError, match="more than a frame"):
        r4.detect(x, [(0, [1, 1]), (49, [1, 1])])
    with pytest.raises(ValueError, match="IQ signal"):
        r4.detect(spu.array(np.zeros((1, 50), dtype=np.float32)), [1, -1], method="jda", iq=False)
    with pytest.raises(ValueError, match="nu_max"):
        r4.detect(x, [1, -1], method="jda", nu_max=0.7)
    with pytest.raises(ValueError, match="'method'"):
        r4.detect(x, [1, -1], method="glrt")


# ---------------------------------------------- the modules replaced (dvbrcs2, ported in Python)


def _dvbrcs2_jda(burst, n_sym, pre, pilots, start_of_pilots, post, start_of_post, nf=128, f_max=0.05):
    """Synchronizer_Frame_JDA of dvbrcs2 (positions in symbols): its score over (frequency, d)."""
    cmn = len(burst) - n_sym + 1
    fr = -f_max + 2 * np.arange(nf) * f_max / nf
    norm2 = np.sum(np.abs(pre) ** 2) + np.sum(np.abs(pilots) ** 2) * len(start_of_pilots) + np.sum(np.abs(post) ** 2)
    score = np.zeros((nf, cmn))
    for f, nu in enumerate(fr):
        b = burst * np.exp(-2j * np.pi * nu * np.arange(len(burst)))
        for d in range(cmn):
            num, den = 0, 0
            for start, sym in [(0, pre)] + [(s, pilots) for s in start_of_pilots] + [(start_of_post, post)]:
                v = b[d + start : d + start + len(sym)]
                num += np.sum(v * np.conj(sym))
                den += np.sum(np.abs(v) ** 2)
            score[f, d] = abs(num) ** 2 / (den * norm2)
    return score


def test_same_score_as_dvbrcs2_jda():
    rng = np.random.default_rng(15)
    pre, pilots, post = _known(rng, 12), _known(rng, 4), _known(rng, 12)
    starts, start_post, n_sym = [30, 60], 90, 102
    fields = [(0, pre), (30, pilots), (60, pilots), (90, post)]
    burst = _fields_frame(rng, 130, fields, nu=0.011, start=14, noise=0.2)
    ref = _dvbrcs2_jda(burst, n_sym, pre, pilots, starts, post, start_post)
    t = _scores(burst, fields, method="jda")  # nu_max=0.05, n_nu=128: the grid of dvbrcs2
    np.testing.assert_allclose(t["score"].numpy[1, : ref.shape[1]], ref.max(axis=0), rtol=1e-9)
    f, d = np.unravel_index(np.argmax(ref), ref.shape)
    assert t["offset"].numpy[1, 0] == d == 14
    np.testing.assert_allclose(t["nu"].numpy[1, 0], -0.05 + 0.1 * f / 128)


def _dvbrcs2_chiani(burst, n_sym, pre, post, start_of_post):
    """Synchronizer_Frame_Chiani of dvbrcs2: |correlation of the preamble| + |of the postamble|."""
    cmn = len(burst) - n_sym
    score = [abs(np.vdot(pre, burst[d : d + len(pre)])) + abs(np.vdot(post, burst[d + start_of_post : d + start_of_post + len(post)]))
             for d in range(cmn)]
    return int(np.argmax(score))


def test_same_offset_as_dvbrcs2_chiani():
    """Chiani of dvbrcs2 does not normalize its score (constant-modulus signals): over bursts
    with noise and a frequency offset, both find the same offset."""
    rng = np.random.default_rng(16)
    for trial in range(20):
        pre, post = _known(rng, 16), _known(rng, 16)
        fields = [(0, pre), (100, post)]
        start = int(rng.integers(0, 30))
        burst = _fields_frame(rng, 150, fields, nu=float(rng.uniform(-0.01, 0.01)), start=start, noise=0.3)
        d_ref = _dvbrcs2_chiani(burst, 116, pre, post, 100)
        t = _scores(burst, fields, method="chiani")
        assert t["offset"].numpy[1, 0] == d_ref == start


# --------------------------------------------- pilot_sync: known fields, phase only, fine (lot B)


def _dvbrcs2_fine(y, nsym, pre, pilots, starts, post, start_post):
    """Synchronizer_Frequency_Fine of dvbrcs2: frequency from the preamble and the postamble,
    then the phase from all the known symbols (positions in symbols)."""
    zpre = np.vdot(pre, y[: len(pre)]) / len(pre)
    zpost = np.vdot(post, y[start_post : start_post + len(post)]) / len(post)
    # Nsym counts reals there (2 per symbol), the lengths of the fields symbols
    f = np.angle(zpost * np.conj(zpre)) / ((2 * nsym - len(pre) - len(post)) * np.pi)
    y2 = y * np.exp(-2j * np.pi * f * np.arange(len(y)))
    z = np.vdot(pre, y2[: len(pre)]) + sum(np.vdot(pilots, y2[s : s + len(pilots)]) for s in starts)
    z += np.vdot(post, y2[start_post : start_post + len(post)])
    return f, np.angle(z), y2 * np.exp(-1j * np.angle(z))


def test_pilot_sync_fine_is_dvbrcs2_fine():
    """dvbrcs2 divides the phase turned from the preamble to the postamble by 2 pi D, with
    D = Nsym - (Lpre + Lpost) / 2: the distance between their centres when the postamble ends
    the burst, as here. Same frequency, phase and output."""
    rng = np.random.default_rng(20)
    pre, pil, post = _known(rng, 16), _known(rng, 4), _known(rng, 16)
    nsym, starts, sp = 200, [60, 120], 184
    fields = [(0, pre), (60, pil), (120, pil), (sp, post)]
    burst = _fields_frame(rng, nsym, fields, nu=0.0016, noise=0.05)
    y = r4.pilot_sync(r4.array(burst.astype(np.complex128)), fields, method="fine")
    nu = y.task["nu"].numpy[0, 0]
    f, phi, ref = _dvbrcs2_fine(burst, nsym, pre, pil, starts, post, sp)
    np.testing.assert_allclose(nu, f, rtol=1e-12)
    assert abs(nu - 0.0016) < 2e-4
    np.testing.assert_allclose(y.task["phase"].numpy[0, 0], phi, atol=1e-12)
    np.testing.assert_allclose(y.numpy[0].view(np.complex128), ref, atol=1e-12)


def test_pilot_sync_phase_is_dvbrcs2_phase():
    rng = np.random.default_rng(21)
    pre, pil, post = _known(rng, 16), _known(rng, 4), _known(rng, 16)
    fields = [(0, pre), (60, pil), (120, pil), (184, post)]
    burst = _fields_frame(rng, 200, fields, noise=0.1)
    y = r4.pilot_sync(r4.array(burst.astype(np.complex128)), fields, method="phase")
    z = sum(np.vdot(s, burst[q : q + len(s)]) for q, s in fields)  # Synchronizer_Frequency_Phase
    assert y.task["nu"].numpy[0, 0] == 0
    np.testing.assert_allclose(y.task["phase"].numpy[0, 0], np.angle(z), atol=1e-12)
    np.testing.assert_allclose(y.numpy[0].view(np.complex128), burst * np.exp(-1j * np.angle(z)), atol=1e-12)


def test_pilot_sync_fine_corrects_frequency_and_phase():
    rng = np.random.default_rng(22)
    fields = [(0, _known(rng, 16)), (50, _known(rng, 8)), (300, _known(rng, 16))]
    for nu in (-0.0015, 0.0004, 0.0015):  # |nu| < 1 / (2 D), D = 300
        burst = _fields_frame(rng, 320, fields, nu=nu, noise=0.05)
        y = r4.pilot_sync(r4.array(burst.astype(np.complex128)), fields, method="fine")
        assert abs(y.task["nu"].numpy[0, 0] - nu) < 2e-5
        out = y.numpy[0].view(np.complex128)
        for q, s in fields:
            assert np.max(np.abs(out[q : q + len(s)] - s)) < 0.25


@pytest.mark.parametrize("method", ["lr", "mm", "rb"])
def test_pilot_sync_fields_same_as_repeated_pilots(method):
    """The same pilots given as fields or as (pilots, positions): the same estimate."""
    rng = np.random.default_rng(23)
    p = _known(rng, 8)
    frame = _fields_frame(rng, 120, [(10, p), (70, p)], nu=0.01, noise=0.1)
    x = r4.array(frame.astype(np.complex128))
    a = r4.pilot_sync(x, p, [10, 70], method=method).task["nu"].numpy
    b = r4.pilot_sync(x, [(10, p), (70, p)], method=method).task["nu"].numpy
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_pilot_sync_fields_of_different_lengths_lr():
    rng = np.random.default_rng(24)
    fields = [(0, _known(rng, 16)), (40, _known(rng, 4))]
    frame = _fields_frame(rng, 100, fields, nu=0.02)
    y = r4.pilot_sync(r4.array(frame.astype(np.complex128)), fields, n_lags=6)
    np.testing.assert_allclose(y.task["nu"].numpy[0, 0], 0.02, atol=1e-9)


def test_pilot_sync_fields_errors():
    x = r4.array(np.zeros((1, 50), dtype=np.complex64))
    with pytest.raises(ValueError, match="two blocks"):
        r4.pilot_sync(x, [(0, [1, 1, 1])], method="fine")
    with pytest.raises(ValueError, match="fields"):
        r4.pilot_sync(x, [1, -1, 1])
    with pytest.raises(ValueError, match="does not fit"):
        r4.pilot_sync(x, [(0, [1, 1]), (49, [1, 1])], method="phase")
    with pytest.raises(ValueError, match="'method'"):
        r4.pilot_sync(x, [1, -1], [0], method="ml")
