"""FIR, delay and padding, real and IQ, checked against numpy on signals cut into frames."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

DTYPES = [np.float32, np.float64]
N, F = 16, 3  # samples per frame, frames per execution


def _signal(n_samples, iq, dtype, seed=0):
    """A random signal: complex numpy array in IQ mode, real otherwise."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n_samples)
    if iq:
        s = s + 1j * rng.standard_normal(n_samples)
    return s.astype(np.complex64 if dtype == np.float32 else np.complex128) if iq else s.astype(dtype)


def _reals(s, iq):
    """Interleaved I/Q reals of a complex signal (or the real signal itself)."""
    return s.view(s.real.dtype) if iq else s


def _frames(s, iq):
    return _reals(s, iq).reshape(F, -1).copy()  # copy: spu.array shares the memory of numpy arrays


def _run_twice(factory, s, iq):
    """Applies `factory` to the signal `s` (2 F frames) in two executions of F frames each."""
    half = len(s) // 2
    x = spu.array(_frames(s[:half], iq), n_frames=F)
    y = factory(x)
    out = [y.numpy.copy()]
    x.numpy[:] = _frames(s[half:], iq)
    y.task.exec()
    out.append(y.numpy.copy())
    return np.concatenate([o.ravel() for o in out])


def _tol(dtype):
    return dict(rtol=1e-5, atol=1e-5) if dtype == np.float32 else dict(rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True], ids=["real", "iq"])
@pytest.mark.parametrize("L", [1, 5, 40], ids=["L1", "L5", "L40-longer-than-a-frame"])
def test_fir(dtype, iq, L):
    s = _signal(2 * F * N, iq, dtype)
    h = np.random.default_rng(1).standard_normal(L)
    out = _run_twice(lambda x: r4.fir(x, h, iq=iq), s, iq)
    ref = np.convolve(s.astype(np.complex128 if iq else np.float64), h)[: len(s)]
    np.testing.assert_allclose(out, _reals(ref, iq), **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True], ids=["real", "iq"])
@pytest.mark.parametrize("n", [1, 7, 29, 100, 257], ids=lambda n: f"n{n}")
def test_fir_frame_sizes(dtype, iq, n):
    """The kernel works by blocks of registers: frames shorter than a block, or with a remainder."""
    s = _signal(2 * F * n, iq, dtype)
    h = np.random.default_rng(1).standard_normal(23)
    out = _run_twice(lambda x: r4.fir(x, h, iq=iq), s, iq)
    ref = np.convolve(s.astype(np.complex128 if iq else np.float64), h)[: len(s)]
    np.testing.assert_allclose(out, _reals(ref, iq), **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True], ids=["real", "iq"])
@pytest.mark.parametrize("L", [2, 3, 7, 22, 40, 64], ids=lambda L: f"L{L}")
def test_fir_equal_taps(dtype, iq, L):
    """Equal coefficients (a moving sum or average) take another kernel: the same output."""
    s = _signal(2 * F * N, iq, dtype)
    h = [0.37] * L
    out = _run_twice(lambda x: r4.fir(x, h, iq=iq), s, iq)
    ref = np.convolve(s.astype(np.complex128 if iq else np.float64), h)[: len(s)]
    np.testing.assert_allclose(out, _reals(ref, iq), **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True], ids=["real", "iq"])
@pytest.mark.parametrize("d", [0, 3, 37], ids=["d0", "d3", "d37-longer-than-a-frame"])
def test_delay(dtype, iq, d):
    s = _signal(2 * F * N, iq, dtype)
    out = _run_twice(lambda x: r4.delay(x, d, iq=iq), s, iq)
    ref = np.concatenate([np.zeros(d, dtype=s.dtype), s])[: len(s)]
    np.testing.assert_array_equal(out, _reals(ref, iq))


@pytest.mark.parametrize("iq", [False, True], ids=["real", "iq"])
def test_pad(iq):
    s = _signal(F * N, iq, np.float32)
    y = r4.pad(spu.array(_frames(s, iq), n_frames=F), N + 4, value=-1.0, iq=iq)
    k = 2 if iq else 1
    assert y.numpy.shape == (F, k * (N + 4))
    np.testing.assert_array_equal(y.numpy[:, : k * N], _frames(s, iq))
    assert np.all(y.numpy[:, k * N :] == -1.0)


def test_pad_shorter_raises():
    with pytest.raises(ValueError, match="n_out"):
        r4.pad(spu.array(np.zeros(8, dtype=np.float32)), 4, iq=False)


def test_empty_fir_raises():
    with pytest.raises(ValueError, match="coefficient"):
        r4.fir(spu.array(np.zeros(8, dtype=np.float32)), [], iq=False)


def test_mode_is_kept_through_filters():
    """The IQ mode follows the signal from module to module without repeating iq=."""
    s = _signal(N, True, np.float32)
    y = r4.pad(r4.delay(r4.fir(spu.array(_reals(s, True).copy()), [1.0], iq=True), 2), N + 2)
    p = r4.abs2(y)  # IQ inferred from pad, real output
    ref = np.abs(np.concatenate([[0, 0], s[:-2], [0, 0]])) ** 2
    np.testing.assert_allclose(p.numpy[0], ref, rtol=1e-5)


@pytest.mark.parametrize("factory", ["fir", "delay"])
def test_reset(factory):
    """After reset(), the filter answers as a new one."""
    make = {"fir": lambda x: r4.fir(x, [1.0, 2.0, 3.0], iq=False), "delay": lambda x: r4.delay(x, 2, iq=False)}
    x = spu.array(np.arange(1, 9, dtype=np.float64))
    y = make[factory](x)
    first = y.numpy.copy()
    y.task.exec()
    assert not np.array_equal(y.numpy, first)  # the memory changed the output
    y.task.module.reset()
    y.task.exec()
    np.testing.assert_array_equal(y.numpy, first)


def test_pad_sequence_three_threads(no_auto_exec):
    """Padding has no memory: each thread of a Sequence holds its own clone."""
    x = spu.array(np.ones(16))
    y = r4.pad(x, 12, iq=True)
    fin = spu.finalizer(len(y), dtype=spu.float64)
    fin.finalize(y)
    seq = spu.Sequence(x.task, fin.finalize, 3)
    seq.exec_n_times(4)
    mods = [m for th in seq.get_modules_per_threads() for m in th if type(m).__name__ == "Padding_float64_iq"]
    assert len(mods) == 3 and len({id(m) for m in mods}) == 3


@pytest.mark.parametrize("factory", ["fir", "delay"])
def test_filters_with_memory_are_not_replicable(no_auto_exec, factory):
    """D9: a filter with memory cannot be spread over several threads, which would cut its memory."""
    make = {"fir": lambda x: r4.fir(x, [0.5, 0.5], iq=True), "delay": lambda x: r4.delay(x, 3, iq=True)}
    x = spu.array(np.ones(16))
    y = make[factory](x)
    assert not y.task.replicable
    fin = spu.finalizer(len(y), dtype=spu.float64)
    fin.finalize(y)
    with pytest.raises(Exception, match="replica"):
        spu.Sequence(x.task, fin.finalize, 3)
    spu.Sequence(x.task, fin.finalize, 1).exec_n_times(2)  # one thread is fine


def test_pipeline_keeps_the_filter_memory(tmp_path):
    """Source (bits of a file) -> FIR in its own stage -> finalizer: the last frame is the one
    of the convolution of the whole stream, so the memory crosses the frames of the pipeline.

    A filter with memory is not replicable (D9): it goes in a stage of one thread.
    """
    n, n_frames = 32, 40  # 32 IQ samples = 64 bits = 8 bytes per frame
    raw = np.random.default_rng(4).integers(0, 256, 8 * n_frames, dtype=np.uint8)
    f_in = tmp_path / "x.bin"
    raw.tofile(f_in)
    h = [0.5, -1.0, 0.25, 2.0]

    src = spu.source_user_binary(2 * n, str(f_in), auto_reset=False, dtype=spu.float64)
    fin = spu.finalizer(2 * n, dtype=spu.float64)
    with spu.pipeline(buffer_size=4) as pip:
        with spu.stage():
            data, _ = src.generate()
        with spu.stage():
            y = r4.fir(data, h, iq=True)
        with spu.stage():
            fin.finalize(y)
    pip.exec()

    last = pip.pipeline.stages[-1].get_modules_per_threads()[0]
    final = np.array(next(m for m in last if m.name == "Finalizer").final_data)[0]
    bits = np.unpackbits(raw, bitorder="little").astype(np.float64)
    z = bits[0::2] + 1j * bits[1::2]
    ref = np.convolve(z, h)[: len(z)][-n:]
    np.testing.assert_allclose(final, ref.view(np.float64), atol=1e-12)


# ------------------------------------------------------------------ variants: cubic Farrow, variable delay
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("iq", [False, True])
def test_farrow_cubic_is_lagrange(dtype, iq):
    rng = np.random.default_rng(10)
    z = rng.standard_normal(400) + (1j * rng.standard_normal(400) if iq else 0)
    mu = 0.37
    data = z.astype(np.complex64 if dtype == np.float32 else np.complex128) if iq else z.astype(dtype)
    y = r4.farrow(r4.array(data.reshape(4, -1), n_frames=4), mu, order=3)
    d = 1 + mu
    h = [-(d - 1) * (d - 2) * (d - 3) / 6, d * (d - 2) * (d - 3) / 2, -d * (d - 1) * (d - 3) / 2, d * (d - 1) * (d - 2) / 6]
    ref = sum(c * np.r_[np.zeros(k), z[: z.size - k]] for k, c in enumerate(h))
    out = y.numpy.view(np.complex64 if dtype == np.float32 else np.complex128).ravel() if iq else y.numpy.ravel()
    np.testing.assert_allclose(out, ref, atol=1e-4 if dtype == np.float32 else 1e-10)


def test_farrow_cubic_beats_parabolic_on_a_fast_tone():
    t = np.arange(4000)
    nu, mu = 0.2, 0.5
    x = r4.array(np.exp(2j * np.pi * nu * t))
    ideal = np.exp(2j * np.pi * nu * (t - 1 - mu))[10:]
    err = {o: np.abs(r4.farrow(x, mu, order=o).numpy[0].view(np.complex128)[10:] - ideal).max() for o in (2, 3)}
    assert err[3] < 0.7 * err[2]  # 0.051 against 0.089


def test_variable_delay_changes_while_running():
    x = r4.array(np.arange(1.0, 9.0).reshape(1, -1))  # 1..8 per frame
    y = r4.delay(x, 2, max_delay=10)
    np.testing.assert_array_equal(y.numpy[0], [0, 0, 1, 2, 3, 4, 5, 6])
    y.task.module.n_delay = 5
    y.task.exec()
    np.testing.assert_array_equal(y.numpy[0], [4, 5, 6, 7, 8, 1, 2, 3])
    with pytest.raises(Exception):
        y.task.module.n_delay = 11
    with pytest.raises(ValueError, match="max_delay"):
        r4.delay(x, 4, max_delay=3)
    with pytest.raises(ValueError, match="order"):
        r4.farrow(x, 0.5, order=4)
