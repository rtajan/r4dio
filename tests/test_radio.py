"""Radio modules, with the simulated driver (no hardware needed)."""

import threading
import time

import numpy as np
import pytest
import streampu as spu

import r4dio as r4


def freq_of(y, dtype=np.complex64):
    z = y.numpy.view(dtype).reshape(-1)
    return np.angle(np.mean(z[1:] * np.conj(z[:-1]))) / (2 * np.pi)


@pytest.fixture
def no_auto_exec():
    spu.Task.call_auto_exec = False
    yield
    spu.Task.call_auto_exec = True


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rx_tone_follows_settings(dtype):
    y = r4.radio_rx("driver=sim,tone=1.1e6", 2000, freq=1e6, rate=1e6, gain=0, dtype=dtype)
    cdt = np.complex64 if dtype == "float32" else np.complex128
    assert y.dtype.name == dtype and r4.is_iq(y) and len(y) == 4000
    y.task.exec()
    assert freq_of(y, cdt) == pytest.approx(0.1, abs=1e-6)
    assert np.abs(y.numpy.view(cdt)).mean() == pytest.approx(0.1, rel=1e-5)
    rx = y.task.module
    rx.freq, rx.gain, rx.rate = 1.15e6, 20.0, 2e6
    assert (rx.freq, rx.gain, rx.rate) == (1.15e6, 20.0, 2e6)  # posted, read back at once
    y.task.exec()
    assert freq_of(y, cdt) == pytest.approx(-0.025, abs=1e-6)
    assert np.abs(y.numpy.view(cdt)).mean() == pytest.approx(1.0, rel=1e-5)


def test_rx_settings_and_properties():
    y = r4.radio_rx("driver = sim , tone = 0", 16, freq=433.92e6, rate=250e3, gain=12.5, bandwidth=200e3,
                    antenna="LNA", agc=True, timeout=0.5)  # fmt: skip
    rx = y.task.module
    assert (rx.freq, rx.rate, rx.gain, rx.bandwidth, rx.antenna, rx.agc) == (433.92e6, 250e3, 12.5, 200e3, "LNA", True)
    assert (rx.n, rx.driver, rx.timeout, rx.max_frames, rx.n_frames_done) == (16, "sim", 0.5, 0, 0)
    assert type(rx).iq_out is True
    rx.antenna, rx.agc, rx.bandwidth = "RX2", False, 1e5
    assert (rx.antenna, rx.agc, rx.bandwidth) == ("RX2", False, 1e5)


def test_rx_time_and_counters():
    y = r4.radio_rx("driver=sim", 100, rate=1e3)
    t = y.task
    for k in range(3):
        t.exec()
        assert t["time"].numpy[0, 0] == pytest.approx(0.1 * k)  # 100 samples at 1 kHz
        assert t["ovf"].numpy[0, 0] == 0
    assert (t.module.n_received, t.module.n_frames_done, t.module.n_overflows) == (300, 3, 0)


def test_rx_overflows():
    y = r4.radio_rx("driver=sim,overflow=3", 100, rate=1e3)
    ovf, times = [], []
    for _ in range(6):
        y.task.exec()
        ovf.append(int(y.task["ovf"].numpy[0, 0]))
        times.append(float(y.task["time"].numpy[0, 0]))
    assert ovf == [0, 0, 1, 0, 0, 1]
    assert times[2] - times[1] == pytest.approx(0.2)  # one frame lost before the third
    assert y.task.module.n_overflows == 2


def test_rx_several_frames():
    y = r4.radio_rx("driver=sim,tone=1e5", 500, freq=0, rate=1e6, n_frames=3)
    y.task.exec()
    assert y.numpy.shape == (3, 1000)
    assert y.task["time"].numpy.ravel() == pytest.approx([0, 5e-4, 1e-3])
    z = y.numpy.view(np.complex64).ravel()
    assert np.angle(z[1:] * np.conj(z[:-1])) / (2 * np.pi) == pytest.approx(np.full(1499, 0.1), abs=1e-4)


def test_rx_noise_power():
    y = r4.radio_rx("driver=sim,tone=0,noise=0.04,seed=3", 100_000, freq=0, rate=1e6, gain=-200)
    y.task.exec()
    z = y.numpy.view(np.complex64)
    assert np.mean(np.abs(z) ** 2) == pytest.approx(0.04, rel=0.02)


def test_rx_seed_is_reproducible():
    a = r4.radio_rx("driver=sim,noise=1,seed=7", 64)
    b = r4.radio_rx("driver=sim,noise=1,seed=7", 64)
    a.task.exec()
    b.task.exec()
    np.testing.assert_array_equal(a.numpy, b.numpy)


def test_rx_max_frames_stops_a_sequence(no_auto_exec):
    y = r4.radio_rx("driver=sim,tone=1e5", 1000, freq=0, rate=1e6, max_frames=7)
    p = r4.abs2(y)
    fin = spu.finalizer(len(p), dtype=spu.float32)
    fin.finalize(p)
    spu.Sequence(y.task, fin.finalize, 1).exec()
    rx = y.task.module
    assert rx.is_done() and rx.n_frames_done == 7 and rx.n_received == 7000
    rx.reset()
    assert not rx.is_done() and rx.n_frames_done == 0


def test_rx_live_retune_and_stop_from_a_thread(tmp_path, no_auto_exec):
    y = r4.radio_rx("driver=sim,tone=1e5,realtime=1", 10_000, freq=0, rate=1e6)
    a = r4.angle(r4.mul_conj(y, r4.delay(y, 1)))
    sink = r4.sink_file(a, tmp_path / "a.f32")
    rx = y.task.module

    def control():
        time.sleep(0.1)
        rx.freq = 75e3
        time.sleep(0.1)
        rx.stop()

    th = threading.Thread(target=control)
    th.start()
    t0 = time.time()
    spu.Sequence(y.task, sink, 1).exec()
    th.join()
    assert time.time() - t0 < 1.0
    nu = np.median(np.fromfile(tmp_path / "a.f32", np.float32).reshape(-1, 10_000)[:, 1:], axis=1) / (2 * np.pi)
    assert rx.is_done() and 10 <= len(nu) <= 40
    assert nu[0] == pytest.approx(0.1, abs=1e-3) and nu[-2] == pytest.approx(0.025, abs=1e-3)
    assert np.all(np.diff(nu[:-1]) <= 1e-3)  # one change only, from 0.1 to 0.025


def test_rx_stop_completes_the_frame_with_zeros(no_auto_exec):
    y = r4.radio_rx("driver=sim,tone=1e5,realtime=1", 1000, rate=10e3)  # 0.1 s per frame
    rx = y.task.module
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    threading.Timer(0.02, rx.stop).start()
    t0 = time.time()
    spu.Sequence(y.task, fin.finalize, 1).exec()  # releases the GIL, unlike task.exec()
    assert time.time() - t0 < 0.08
    assert rx.n_received == 0 and np.all(y.numpy == 0)  # the simulator gives whole blocks
    assert rx.is_done() and rx.n_frames_done == 1


def test_rx_pipeline(tmp_path, no_auto_exec):
    y = r4.radio_rx("driver=sim,tone=2e4,realtime=1", 10_000, freq=0, rate=1e6, max_frames=30)
    z = r4.shift(y, -0.02)
    sink = r4.sink_file(r4.real(z), tmp_path / "z.f32")
    pipe = spu.Pipeline(
        [y.task], [sink],
        [([y.task], [y.task], []), ([z.task], [sink], [])],
        [1, 1], [4], [False], [False, False],
    )  # fmt: skip
    pipe.exec()
    z = np.fromfile(tmp_path / "z.f32", np.float32).reshape(30, -1)
    assert y.task.module.n_frames_done == 30
    np.testing.assert_allclose(z, z[0, 0], atol=1e-4)  # the tone brought to 0 Hz: a constant


def test_rx_timeout():
    y = r4.radio_rx("driver=sim,realtime=1", 1000, rate=10.0, timeout=0.15)  # 100 s per frame
    t0 = time.time()
    with pytest.raises(spu.exceptions.RuntimeError, match="no sample received for 0.15 s"):
        y.task.exec()
    assert time.time() - t0 < 10.0  # far from the 100 s of a frame; a loaded CI runner took 1.1 s


def test_tx_sends_frames(no_auto_exec):
    x = r4.nco(1000, 0.01, amplitude=0.5)
    tx = r4.radio_tx(x, "driver=sim", freq=2.4e9, rate=1e6, gain=3, max_frames=4)
    m = tx.module
    assert m.n_sent == 0  # nothing is sent while building
    assert (m.freq, m.rate, m.gain) == (2.4e9, 1e6, 3.0)
    assert type(m).iq_in is True
    spu.Sequence(x.task, tx, 1).exec()
    assert (m.n_sent, m.n_frames_done) == (4000, 4) and m.is_done()


def test_tx_live_settings():
    x = r4.array(np.zeros(8, np.complex128))
    tx = r4.radio_tx(x, "driver=sim")
    tx.module.freq = 915e6
    tx.exec()
    assert tx.module.freq == 915e6 and tx.module.n_sent == 8
    assert x.dtype.name == "float64" and type(tx.module).__name__ == "Radio_tx_float64"


def test_tx_rejects_real_signal():
    with pytest.raises(ValueError, match="sends IQ samples"):
        r4.radio_tx(r4.array(np.zeros(8, np.float32)), "driver=sim")


@pytest.mark.parametrize(
    ("device", "match"),
    [
        ("driver=nope", "unknown radio driver 'nope'"),
        ("", "unknown radio driver ''"),
        ("driver=sim,tone", "is not of the form key=value"),
    ],
)
def test_bad_devices(device, match):
    with pytest.raises(ValueError, match=match):
        r4.radio_rx(device, 10)
    with pytest.raises(ValueError, match=match):
        r4.radio_tx(r4.array(np.zeros(4, np.complex64)), device)


def test_drivers():
    assert "sim" in r4.radio.drivers()


@pytest.mark.parametrize(
    "kw", [{"n": 0}, {"timeout": 0.0}, {"timeout": -1.0}, {"max_frames": -1}, {"n_frames": 0}]
)
def test_bad_arguments(kw):
    args = {"n": 10, **kw}
    with pytest.raises(ValueError):
        r4.radio_rx("driver=sim", **args)


def test_bad_dtype():
    with pytest.raises(TypeError):
        r4.radio_rx("driver=sim", 10, dtype="int16")


def test_radio_is_not_replicable():
    y = r4.radio_rx("driver=sim", 10)
    with pytest.raises(Exception, match="cannot be cloned"):
        y.task.module.clone()


@pytest.mark.skipif("null" not in r4.radio.drivers(), reason="R4DIO built without SoapySDR")
def test_soapy_errors_are_reported():
    with pytest.raises(spu.exceptions.InvalidArgument, match="no channel 0"):
        r4.radio_rx("driver=null", 10)  # the empty device of SoapySDR has no channel
    if "rtlsdr" in r4.radio.drivers():
        try:
            r4.radio_rx("driver=rtlsdr,serial=no-such-serial", 10)
        except spu.exceptions.RuntimeError as e:
            assert "SoapySDR cannot open the device" in str(e)


@pytest.mark.skipif("uhd" not in r4.radio.drivers(), reason="no UHD driver")
def test_uhd_missing_device_is_reported():
    with pytest.raises(spu.exceptions.RuntimeError, match="cannot open the device"):
        r4.radio_rx("driver=uhd,serial=no-such-serial", 10)
