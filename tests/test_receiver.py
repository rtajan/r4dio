"""Test the receiver bricks: demodulators, front-end corrections, squelch, CIC, sound and SigMF."""

import json

import numpy as np
import pytest
import scipy.signal as ss
import streampu as spu

import r4dio as r4

CPLX = {"float32": np.complex64, "float64": np.complex128}
TOL = {"float32": 1e-4, "float64": 1e-10}


def _out(y, iq, dtype):
    return (y.numpy.view(CPLX[dtype]) if iq else y.numpy).ravel().copy()


def _frames(z, k, dtype):
    """Socket of `z` cut into k frames (one execution)."""
    return r4.array(np.asarray(z, CPLX[dtype]).reshape(k, -1), n_frames=k)


# ------------------------------------------------------------------------------------- FM
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_fm_demod_matches_the_phase_difference(dtype):
    rng = np.random.default_rng(0)
    phase = np.cumsum(rng.uniform(-2, 2, 2000))
    z = 0.7 * np.exp(1j * phase)
    y = r4.fm_demod(_frames(z, 4, dtype), deviation=3e3, fs=48e3)
    d = np.angle(z * np.conj(np.r_[1.0, z[:-1]]))  # the first sample is compared with 1
    np.testing.assert_allclose(_out(y, False, dtype), d / (2 * np.pi) * 48e3 / 3e3, atol=1e-3 if dtype == "float32" else 1e-9)


def test_fm_demod_deemphasis_is_a_one_pole_filter():
    rng = np.random.default_rng(1)
    z = np.exp(1j * np.cumsum(rng.uniform(-1, 1, 3000)))
    fs, tau = 240e3, 50e-6
    y = r4.fm_demod(_frames(z, 3, "float64"), fs=fs, tau=tau)
    a = np.exp(-1 / (fs * tau))
    d = np.angle(z * np.conj(np.r_[1.0, z[:-1]])) * fs / (2 * np.pi)
    np.testing.assert_allclose(_out(y, False, "float64"), ss.lfilter([1 - a], [1, -a], d), rtol=1e-9, atol=1e-6)


def test_fm_demod_is_continuous_across_executions_and_reset():
    z = np.exp(2j * np.pi * 0.1 * np.arange(200))
    x = r4.array(z.reshape(1, -1))
    y = r4.fm_demod(x)
    first = y.numpy[0, 0]
    y.task.exec()
    assert y.numpy[0, 0] == pytest.approx(0.1)  # the last sample of the previous execution is kept
    y.task.module.reset()
    y.task.exec()
    assert y.numpy[0, 0] == pytest.approx(first)


def test_fm_errors():
    x = r4.array(np.ones(8, np.complex64))
    with pytest.raises(ValueError, match="IQ"):
        r4.fm_demod(r4.array(np.ones(8)))
    with pytest.raises(ValueError, match="fs"):
        r4.fm_demod(x, tau=50e-6)
    with pytest.raises(ValueError, match="positive"):
        r4.fm_demod(x, deviation=0)


# ------------------------------------------------------------------------------------- AM
def test_am_demod_recovers_the_modulation_with_any_carrier():
    t = np.arange(96_000)
    s = np.sin(2 * np.pi * 2e-3 * t)
    for amp, nu, phase in ((0.01, 0.0, 0.0), (3.0, 0.02, 1.0)):
        z = amp * (1 + 0.3 * s) * np.exp(1j * (2 * np.pi * nu * t + phase))
        y = r4.am_demod(_frames(z, 4, "float64"), alpha=1e-5)
        np.testing.assert_allclose(_out(y, False, "float64")[-20_000:], 0.3 * s[-20_000:], atol=0.01)


def test_am_demod_raw_envelope_is_replicable():
    z = (np.arange(1, 9) * np.exp(1j * np.arange(8))).astype(np.complex64)
    y = r4.am_demod(r4.array(z), alpha=0)
    np.testing.assert_allclose(y.numpy[0], np.arange(1, 9), rtol=1e-6)
    assert y.task.replicable


# ------------------------------------------------------------------------------------ FSK
@pytest.mark.parametrize("m", [2, 4])
def test_fsk_demod_gives_the_levels(m):
    rng = np.random.default_rng(2)
    sym = rng.integers(0, m, 400)
    levels = 2 * sym - (m - 1)  # -3, -1, 1, 3 for 4-FSK
    dev, sps = 0.02, 16
    f = np.repeat(levels * dev, sps)
    z = np.exp(2j * np.pi * np.cumsum(f))
    noisy = z + 0.05 * (rng.standard_normal(z.size) + 1j * rng.standard_normal(z.size))
    y = r4.fsk_demod(_frames(noisy, 4, "float32"), sps, dev)
    soft = _out(y, False, "float32")
    assert soft.size == 400
    hard = np.clip(2 * np.round((soft + m - 1) / 2) - (m - 1), -(m - 1), m - 1)
    assert np.mean(hard[1:] == levels[1:]) == 1.0


def test_fsk_errors():
    x = r4.array(np.ones(30, np.complex64))
    with pytest.raises(ValueError, match="divide"):
        r4.fsk_demod(x, 7, 0.1)
    with pytest.raises(ValueError, match="positive"):
        r4.fsk_demod(x, 3, 0)


# ------------------------------------------------------------------------------------- DC
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True])
def test_dc_block_matches_its_recursion(dtype, iq):
    rng = np.random.default_rng(3)
    n, a = 3000, 1e-2
    z = rng.standard_normal(n) + 0.5
    if iq:
        z = z + 1j * (rng.standard_normal(n) - 0.2)
    x = _frames(z, 3, dtype) if iq else r4.array(z.astype(dtype).reshape(3, -1), n_frames=3)
    y = r4.dc_block(x, a)
    m = np.mean(z[:1000])  # the mean of the first frame
    ref = np.empty_like(z)
    for i, v in enumerate(z):
        m += a * (v - m)
        ref[i] = v - m
    np.testing.assert_allclose(_out(y, iq, dtype), ref, atol=1e-3 if dtype == "float32" else 1e-9)
    assert abs(y.task.module.dc - (0.5 - 0.2j if iq else 0.5)) < 0.3


# ------------------------------------------------------------------------------------- IQ
def test_iq_balance_removes_the_image():
    n = 1 << 16
    t = np.arange(n)
    z = np.exp(2j * np.pi * 0.1 * t)  # a tone: its image at -0.1 shows the imbalance
    g, phi = 1.1, 0.15
    bad = z.real + 1j * g * (np.cos(phi) * z.imag + np.sin(phi) * z.real)
    y = r4.iq_balance(_frames(bad, 8, "float64"), alpha=1e-3)
    w = _out(y, True, "float64")[-8192:]

    def irr(v):  # image rejection ratio, dB
        S = np.abs(np.fft.fft(v)) ** 2
        k = int(0.1 * v.size)
        return 10 * np.log10(S[k] / S[-k])

    assert irr(bad[-8192:]) < 30
    assert irr(w) > 60
    m = y.task.module
    assert m.gain_error == pytest.approx(g, rel=1e-2)
    assert m.phase_error == pytest.approx(phi, abs=1e-2)


def test_iq_balance_leaves_a_proper_signal_alone():
    rng = np.random.default_rng(4)
    z = (rng.standard_normal(20_000) + 1j * rng.standard_normal(20_000)) / np.sqrt(2)
    y = r4.iq_balance(_frames(z, 2, "float64"))
    np.testing.assert_allclose(_out(y, True, "float64"), z, atol=0.05)


# -------------------------------------------------------------------------------- squelch
def test_squelch_hysteresis_and_outputs():
    lvl = np.r_[np.full(1000, 1e-3), np.full(1000, 1.0), np.full(1000, 0.3), np.full(1000, 1e-3)]  # -30, 0, -5.2, -30 dB
    y = r4.squelch(r4.array(np.sqrt(lvl).astype(np.complex64).reshape(4, -1), n_frames=4), level=-3.0, hysteresis=6.0, alpha=0.05)
    out = _out(y, True, "float32")
    assert np.all(out[:1000] == 0)
    assert np.all(out[1100:3000] != 0)  # -5.2 dB stays above -3 - 6 dB: still open
    assert np.all(out[3200:] == 0)
    np.testing.assert_array_equal(y.task["open"].numpy.ravel(), [0, 1, 1, 0])
    np.testing.assert_allclose(y.task["power"].numpy.ravel(), 10 * np.log10(lvl[999::1000]), atol=0.1)


def test_squelch_real_and_errors():
    y = r4.squelch(r4.array(np.ones(100)), level=-10.0)
    assert y.task["open"].numpy[0, 0] == 1
    with pytest.raises(ValueError, match="hysteresis"):
        r4.squelch(r4.array(np.ones(8)), 0.0, hysteresis=-1)


# ------------------------------------------------------------------------------------ CIC
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True])
@pytest.mark.parametrize(("R", "N", "M"), [(4, 1, 1), (8, 3, 1), (5, 4, 2)])
def test_cic_decimate_matches_the_fir(dtype, iq, R, N, M):
    rng = np.random.default_rng(5)
    n = 40 * R
    z = rng.standard_normal(3 * n) + (1j * rng.standard_normal(3 * n) if iq else 0)
    x = _frames(z, 3, dtype) if iq else r4.array(z.astype(dtype).reshape(3, -1), n_frames=3)
    y = r4.cic_decimate(x, R, N, M)
    h = np.ones(1)
    for _ in range(N):
        h = np.convolve(h, np.ones(R * M) / (R * M))
    ref = np.convolve(z, h)[: z.size][::R]
    np.testing.assert_allclose(_out(y, iq, dtype), ref, atol=1e-5 if dtype == "float32" else 1e-11)


@pytest.mark.parametrize(("R", "N"), [(3, 1), (4, 3)])
def test_cic_interpolate_matches_the_fir(R, N):
    rng = np.random.default_rng(6)
    z = rng.standard_normal(300)
    y = r4.cic_interpolate(r4.array(z.reshape(3, -1), n_frames=3), R, N)
    up = np.zeros(z.size * R)
    up[::R] = z
    h = np.ones(1)
    for _ in range(N):
        h = np.convolve(h, np.ones(R))
    ref = np.convolve(up, h * R / R**N)[: up.size]
    np.testing.assert_allclose(_out(y, False, "float64"), ref, atol=1e-11)


def test_cic_does_not_drift():
    """A long DC input: the output stays exactly at the DC (no build-up of rounding errors)."""
    x = r4.array(np.full(1 << 14, 0.1234567, np.float32))
    y = r4.cic_decimate(x, 16, 5)
    for _ in range(200):
        y.task.exec()
    np.testing.assert_allclose(y.numpy[0], 0.1234567, rtol=1e-6)


def test_cic_response_matches_freqz():
    f = np.linspace(0, 0.5, 101)[1:]
    h = np.ones(1)
    for _ in range(3):
        h = np.convolve(h, np.ones(10) / 10)
    _, H = ss.freqz(h, worN=2 * np.pi * f)
    np.testing.assert_allclose(r4.multirate.cic_response(f, 5, 3, 2), np.abs(H), atol=1e-12)


def test_cic_errors():
    x = r4.array(np.ones(30))
    with pytest.raises(ValueError, match="divide"):
        r4.cic_decimate(x, 7)
    with pytest.raises(ValueError, match="stages"):
        r4.cic_interpolate(x, 2, stages=0)


# ---------------------------------------------------------------------------------- audio
def test_audio_out_null_and_player_queue():
    t = np.arange(4800) / 48_000
    x = r4.array(np.sin(2 * np.pi * 440 * t).reshape(2, -1), n_frames=2)
    play = r4.audio_out(x, 48_000, device="null")
    m = play.module
    assert m.samples == 4800 and m.name == "Audio_out"
    # the queue between the frames and the sound card, without a card
    p = r4.audio._Player(48_000, 1, latency=0.01, max_latency=0.02, volume=2.0)
    blk = np.full((240, 1), 0.3, np.float32)  # 5 ms
    for _ in range(6):
        p.push(blk, False)
    assert p.dropped == 2 and p.queued == 960  # 20 ms kept
    out = np.empty((500, 1), np.float32)
    p.callback(out, 500, None, None)
    np.testing.assert_allclose(out, 0.6)
    p.callback(out, 500, None, None)  # 460 left: not enough
    assert p.underruns == 1 and np.all(out == 0)


def test_audio_out_stereo_and_errors():
    play = r4.audio_out(r4.array(np.ones(10, np.complex64)), 48_000, device="null")
    assert play.module.player.channels == 2
    with pytest.raises(ValueError, match="max_latency"):
        r4.audio_out(r4.array(np.ones(10)), 48_000, latency=0.2, max_latency=0.1, device="null")


def test_audio_out_in_a_sequence(tmp_path, no_auto_exec):
    np.zeros(480, np.float32).tofile(tmp_path / "a.f32")
    a = r4.source_file(str(tmp_path / "a.f32"), 480, "f32", repeat=10)
    play = r4.audio_out(a, 48_000, device="null")
    spu.Sequence(a.task, play, 1).exec()
    assert play.module.samples == 4800
    assert not play.replicable


# ---------------------------------------------------------------------------------- SigMF
@pytest.mark.parametrize("datatype", ["cf32_le", "ci16_le", "cu8", "rf64_le", "ri8"])
def test_sigmf_round_trip(tmp_path, datatype):
    rng = np.random.default_rng(7)
    iq = datatype.startswith("c")
    z = 0.5 * rng.uniform(-1, 1, 64) + (0.5j * rng.uniform(-1, 1, 64) if iq else 0)
    x = r4.array(z.astype(np.complex128 if iq else np.float64))
    r4.sigmf.sink_sigmf(x, tmp_path / "rec", fs=2e6, freq=100e6, datatype=datatype, description="test",
                        meta={"core:author": "R4DIO tests"})
    meta = json.loads((tmp_path / "rec.sigmf-meta").read_text())
    assert meta["global"]["core:datatype"] == datatype
    assert meta["global"]["core:author"] == "R4DIO tests"
    assert meta["captures"][0]["core:frequency"] == 100e6
    y = r4.sigmf.source_sigmf(tmp_path / "rec.sigmf-meta", 64, dtype="float64")
    tol = {"cf32_le": 1e-7, "rf64_le": 0, "ci16_le": 1 / 32767, "cu8": 1 / 127, "ri8": 1 / 127}[datatype]
    np.testing.assert_allclose(_out(y, iq, "float64"), z, atol=tol + 1e-12)


def test_sigmf_errors(tmp_path):
    (tmp_path / "be.sigmf-meta").write_text(json.dumps({"global": {"core:datatype": "cf32_be"}}))
    with pytest.raises(ValueError, match="big-endian"):
        r4.sigmf.source_sigmf(tmp_path / "be", 8)
    (tmp_path / "bad.sigmf-meta").write_text("{}")
    with pytest.raises(ValueError, match="core:datatype"):
        r4.sigmf.read_meta(tmp_path / "bad")
    with pytest.raises(ValueError, match="does not match"):
        r4.sigmf.sink_sigmf(r4.array(np.ones(4)), tmp_path / "r", fs=1, datatype="cf32_le")


# ------------------------------------------------------------------------------------ PPM
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ppm_round_trip_and_soft_values(dtype):
    rng = np.random.default_rng(8)
    bits = rng.integers(0, 2, (4, 112)).astype(dtype)
    p = r4.ppm_mod(r4.array(bits, n_frames=4), 4)
    s = p.numpy.reshape(4, 112, 4)
    np.testing.assert_array_equal(s[..., :2], np.repeat(bits[..., None], 2, -1))
    np.testing.assert_array_equal(s[..., 2:], 1 - np.repeat(bits[..., None], 2, -1))
    soft = r4.ppm_demod(p, 4)
    np.testing.assert_array_equal(soft.numpy, 2 * (2 * bits - 1))  # energies 2 and 0
    assert p.task.replicable and soft.task.replicable


def test_ppm_demod_iq_whatever_the_phase():
    rng = np.random.default_rng(9)
    bits = rng.integers(0, 2, 500)
    pulses = np.repeat(np.c_[bits, 1 - bits], 5, axis=1).ravel()
    z = pulses * np.exp(1j * (0.3 + 2 * np.pi * 0.002 * np.arange(pulses.size)))
    z += 0.3 * (rng.standard_normal(z.size) + 1j * rng.standard_normal(z.size))
    y = r4.ppm_demod(r4.array(z.reshape(5, -1), n_frames=5), 10)
    assert np.mean((y.numpy.ravel() > 0) == bits) > 0.999


def test_ppm_errors():
    with pytest.raises(ValueError, match="even"):
        r4.ppm_mod(r4.array(np.ones(4)), 3)
    with pytest.raises(ValueError, match="divide"):
        r4.ppm_demod(r4.array(np.ones(10)), 4)
    with pytest.raises(ValueError, match="IQ"):
        r4.ppm_mod(r4.array(np.ones(4, np.complex64)), 2)


# -------------------------------------------------------------------------------- sources
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True])
def test_noise_power_seed_reset_and_live_power(dtype, iq):
    y = r4.noise(50_000, power=2.0, iq=iq, seed=4, dtype=dtype, n_frames=2)
    v = _out(y, iq, dtype)
    assert v.size == 100_000 and r4.is_iq(y) == iq
    assert np.mean(np.abs(v) ** 2) == pytest.approx(2.0, rel=0.02)
    if iq:
        assert np.mean(v.real**2) == pytest.approx(1.0, rel=0.03)
    y.task.module.reset()
    y.task.exec()
    np.testing.assert_array_equal(_out(y, iq, dtype), v)
    y.task.module.power = 0.0
    y.task.exec()
    assert np.all(y.numpy == 0)
    assert not y.task.replicable


def test_chirp_frequency_and_continuity():
    T = 400
    y = r4.chirp(300, f0=-0.1, f1=0.2, period=T, fs=1.0, dtype="float64")
    y.task.module.reset()  # the source ran once when it was built
    parts = []
    for _ in range(4):  # 1200 samples, 3 sweeps, across frame boundaries
        y.task.exec()
        parts.append(_out(y, True, "float64"))
    z = np.concatenate(parts)
    f = np.diff(np.unwrap(np.angle(z))) / (2 * np.pi)
    t = np.arange(f.size) % T
    np.testing.assert_allclose(f, -0.1 + 0.3 * t / T, atol=1e-9)
    np.testing.assert_allclose(np.abs(z), 1.0)


def test_sources_errors():
    with pytest.raises(ValueError, match="power"):
        r4.noise(8, power=-1)
    with pytest.raises(ValueError, match="period"):
        r4.chirp(8, 0, 0.1, period=0)
    with pytest.raises(TypeError):
        r4.noise(8, dtype="int32")


# ---------------------------------------------------------------- FSK modulator


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fsk_mod_tones_and_continuous_phase(dtype):
    """Each symbol holds its tone a dev, and the phase goes on from frame to frame."""
    sps, dev = 6, 0.04
    a = np.random.default_rng(7).choice([-3.0, -1.0, 1.0, 3.0], 3 * 50).astype(dtype)
    y = r4.fsk_mod(r4.array(a.reshape(3, 50)), sps, dev)
    assert y.numpy.dtype == dtype and y.numpy.shape == (3, 2 * 50 * sps)
    z = y.numpy.ravel().astype(np.float64).view(np.complex128)
    ref = np.exp(2j * np.pi * np.cumsum(np.repeat(a.astype(np.float64), sps) * dev))
    np.testing.assert_allclose(z, ref, atol=1e-5 if dtype == np.float32 else 1e-10)


def test_fsk_mod_hz_and_round_trip():
    s = 2.0 * np.random.default_rng(8).integers(0, 2, 400) - 1
    y = r4.fsk_mod(r4.array(s), 8, 50e3, fs=1e6)
    d = r4.fsk_demod(y, 8, 50e3, fs=1e6).numpy[0]
    np.testing.assert_allclose(d, s, atol=1e-6)


@pytest.mark.parametrize("bt", [0.3, 0.5])
def test_gfsk(bt):
    """Gaussian filter: delayed by span sps / 2 samples, the same mean frequency per bit, a narrower spectrum."""
    sps, span = 8, 4
    s = 2.0 * np.random.default_rng(9).integers(0, 2, 4000) - 1
    g = r4.fsk_mod(r4.array(s), sps, 1 / (4 * sps), bt=bt, span=span).numpy[0].view(np.complex128)
    d = r4.fsk_demod(r4.array(g), sps, 1 / (4 * sps)).numpy[0][span // 2 :]  # delayed by span / 2 symbols
    assert np.all(np.sign(d) == s[: len(d)])  # no error without noise, the interference of the filter aside
    np.testing.assert_allclose(np.sum(d), np.sum(s[: len(d)]), atol=2)  # the same phase in all
    c = r4.fsk_mod(r4.array(s), sps, 1 / (4 * sps)).numpy[0].view(np.complex128)
    out_of_band = [np.sum(np.abs(np.fft.fft(v))[len(v) // 8 : -len(v) // 8] ** 2) / np.sum(np.abs(v) ** 2) for v in (g, c)]
    assert out_of_band[0] < out_of_band[1] / 10


def test_fsk_mod_reset():
    x = r4.array(np.array([1.0, -1.0, 1.0]))
    y = r4.fsk_mod(x, 4, 0.1, bt=0.5, span=2)
    first = y.numpy.copy()
    y.task.exec()
    assert not np.allclose(y.numpy, first)
    y.task.module.reset()
    y.task.exec()
    np.testing.assert_allclose(y.numpy, first)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"sps": 0}, "'sps'"), ({"sps": 2.5}, "'sps'"), ({"deviation": 0}, "'deviation'"), ({"bt": -1}, "'bt'"),
     ({"span": 0}, "'span'"), ({"fs": 0}, "'fs'")],
)
def test_fsk_mod_invalid(kwargs, match):
    args = {"sps": 4, "deviation": 0.1} | kwargs
    with pytest.raises(ValueError, match=match):
        r4.fsk_mod(r4.array(np.ones(8)), **args)


def test_fsk_mod_of_iq_symbols():
    with pytest.raises(ValueError):
        r4.fsk_mod(r4.array(np.ones(8, dtype=np.complex64)), 4, 0.1)
