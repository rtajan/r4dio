"""Source_File and Sink_File: formats, end of file, repeat, offset, reset, sequences and pipelines."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

RNG = np.random.default_rng(7)

# format -> (numpy type in the file, decoding to [-1, 1])
DECODE = {
    "f32": (np.float32, lambda v: v.astype(np.float64)),
    "f64": (np.float64, lambda v: v.astype(np.float64)),
    "i16": (np.int16, lambda v: v / 32768.0),
    "i8": (np.int8, lambda v: v / 128.0),
    "u8": (np.uint8, lambda v: (v - 127.5) / 127.5),
}
ALL_FORMATS = [p + f for f in DECODE for p in ("c", "")]


def _raw(fmt, n_reals):
    t = DECODE[fmt.lstrip("c")][0]
    if np.issubdtype(t, np.integer):
        info = np.iinfo(t)
        return RNG.integers(info.min, info.max, n_reals, endpoint=True).astype(t)
    return RNG.standard_normal(n_reals).astype(t)


def _read_all(x, n_frames_max=100):
    """Executes the source until it is done; returns the valid reals and the counts."""
    k = 2 if r4.is_iq(x) else 1
    vals, counts = [], []
    while True:
        c = x.task["count"].numpy.ravel()
        for row, ci in zip(x.numpy, c):
            vals.append(row[: k * ci].copy())
            counts.append(int(ci))
        if x.task.module.is_done() or len(counts) > n_frames_max:
            break
        x.task.exec()
    return np.concatenate(vals), counts


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_source_formats(tmp_path, fmt, dtype):
    raw = _raw(fmt, 2 * 13)
    raw.tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 4, fmt, dtype=dtype)
    assert r4.is_iq(x) is fmt.startswith("c") and x.dtype.name == dtype
    vals, counts = _read_all(x)
    ref = DECODE[fmt.lstrip("c")][1](raw)
    tol = 1e-6 if dtype == "float32" else 0
    np.testing.assert_allclose(vals, ref, rtol=tol, atol=tol)
    n = 13 if fmt.startswith("c") else 26
    assert counts == [4] * (n // 4) + ([n % 4] if n % 4 else [])


@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_sink_formats(tmp_path, fmt):
    iq = fmt.startswith("c")
    t, decode = DECODE[fmt.lstrip("c")]
    v = np.concatenate([RNG.uniform(-1, 1, 14), [1.0, -1.0, 2.0, -2.0]])  # with saturation
    x = r4.array(v.astype(np.float64).view(np.complex128) if iq else v)
    r4.sink_file(x, tmp_path / "o", fmt)
    got = np.fromfile(tmp_path / "o", dtype=t)
    if np.issubdtype(t, np.integer):
        info = np.iinfo(t)
        scale, off = {np.int16: (32768, 0), np.int8: (128, 0), np.uint8: (127.5, 127.5)}[t]
        ref = np.clip(np.round(v * scale + off), info.min, info.max).astype(t)
        np.testing.assert_array_equal(got, ref)
    else:
        np.testing.assert_allclose(got, v, rtol=1e-6)


def test_exact_multiple_is_done_on_last_frame(tmp_path):
    np.arange(8, dtype=np.float32).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 4, "f32")
    assert not x.task.module.is_done()
    x.task.exec()
    assert x.task.module.is_done() and x.task["count"].numpy[0, 0] == 4


def test_repeat_and_offset(tmp_path):
    np.arange(5, dtype=np.float32).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 3, "f32", repeat=2, offset=1)
    vals, counts = _read_all(x)
    np.testing.assert_array_equal(vals, [1, 2, 3, 4, 1, 2, 3, 4])  # the readings are joined
    assert counts == [3, 3, 2]


def test_endless(tmp_path):
    np.arange(3, dtype=np.float32).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 2, "f32", repeat=0)
    out = [x.numpy.copy()]
    for _ in range(5):
        x.task.exec()
        out.append(x.numpy.copy())
    assert not x.task.module.is_done()
    np.testing.assert_array_equal(np.concatenate(out).ravel(), [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])


def test_reset(tmp_path):
    np.arange(6, dtype=np.float32).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 4, "f32")
    first = x.numpy.copy()
    x.task.exec()
    assert x.task.module.is_done()
    x.task.module.reset()
    assert not x.task.module.is_done()
    x.task.exec()
    np.testing.assert_array_equal(x.numpy, first)


def test_sink_reset_in_a_sequence_stays_buffered(tmp_path, no_auto_exec):
    import time

    np.tile(np.arange(112, dtype=np.float32), 2000).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 112, "f32")
    r4.sink_file(x, tmp_path / "o", "f32")
    seq = spu.Sequence([x.task], 1)  # works on copies of the modules
    for m in seq.get_modules(spu.Interface_reset):
        m.reset()  # the copy of the sink empties the file and opens it again
    t0 = time.perf_counter()
    seq.exec()
    dt = (time.perf_counter() - t0) / 2000
    del seq
    np.testing.assert_array_equal(np.fromfile(tmp_path / "o", np.float32), np.fromfile(tmp_path / "s", np.float32))
    assert dt < 100e-6  # a few us; a stream reopened by close() and open() wrote byte by byte (about 600 us)


def test_n_frames(tmp_path):
    np.arange(10, dtype=np.float64).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 2, "cf64", n_frames=3)
    assert x.numpy.shape == (3, 4)
    np.testing.assert_array_equal(x.numpy.ravel(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0])
    np.testing.assert_array_equal(x.task["count"].numpy.ravel(), [2, 2, 1])


@pytest.mark.parametrize("fmt", ["cf32", "ci16", "cu8"])
def test_sequence_round_trip_with_count(tmp_path, fmt):
    """Source -> sink (valid samples only) in a Sequence run until the end of the file."""
    raw = _raw(fmt, 2 * 101)
    raw.tofile(tmp_path / "in")
    spu.Task.call_auto_exec = False
    try:
        x = r4.source_file(tmp_path / "in", 16, fmt)
        snk = r4.sink_file(x, tmp_path / "out", fmt, count=x.task["count"])
        seq = spu.Sequence(x.task, snk, 1)
        seq.exec()
    finally:
        spu.Task.call_auto_exec = True
    np.testing.assert_array_equal(np.fromfile(tmp_path / "out", dtype=raw.dtype), raw)


def test_pipeline_file_to_file(tmp_path):
    """Source | FIR | sink in a 3-stage pipeline, run until the end of the file."""
    z = (RNG.standard_normal(1000) + 1j * RNG.standard_normal(1000)).astype(np.complex64)
    z.tofile(tmp_path / "in.cf32")
    h = [0.25, 0.5, 0.25]
    with spu.pipeline(buffer_size=4) as pip:
        with spu.stage():
            x = r4.source_file(tmp_path / "in.cf32", 64)
        with spu.stage():
            y = r4.fir(x, h)
        with spu.stage():
            r4.sink_file(y, tmp_path / "out.cf32", count=x.task["count"])
    pip.exec()
    out = np.fromfile(tmp_path / "out.cf32", dtype=np.complex64)
    np.testing.assert_allclose(out, np.convolve(z, h)[: len(z)], atol=1e-5)


def test_not_replicable(tmp_path):
    np.zeros(4, dtype=np.float32).tofile(tmp_path / "s")
    x = r4.source_file(tmp_path / "s", 2, "f32")
    assert not x.task.replicable
    assert not r4.sink_file(x, tmp_path / "o").replicable


def test_errors(tmp_path):
    np.zeros(4, dtype=np.float32).tofile(tmp_path / "s")
    with pytest.raises(ValueError, match="unknown file format"):
        r4.source_file(tmp_path / "s", 2, "cf16")
    with pytest.raises(Exception, match="no sample after the offset"):
        r4.source_file(tmp_path / "s", 2, "f32", offset=4)
    with pytest.raises(Exception, match="cannot open"):
        r4.source_file(tmp_path / "missing", 2, "f32")
    with pytest.raises(TypeError, match="float32 or float64"):
        r4.source_file(tmp_path / "s", 2, "f32", dtype=np.int16)
    x = r4.source_file(tmp_path / "s", 2, "f32")
    with pytest.raises(ValueError, match="does not match a real signal"):
        r4.sink_file(x, tmp_path / "o", "cf32")


def test_sink_immediate_mode_does_not_write_a_chain_that_has_not_run(tmp_path):
    """A radio does not run when it is created: in immediate mode, the sink does not write the
    zeros of its chain as a first frame; a chain that has run is written, as before."""
    assert spu.Task.call_auto_exec
    y = r4.radio_rx("driver=sim,tone=1e5", 4, rate=1e6, max_frames=3)
    sink = r4.sink_file(r4.abs2(y), tmp_path / "r.f32")
    spu.Sequence(y.task, sink, 1).exec()
    got = np.fromfile(tmp_path / "r.f32", np.float32)
    assert got.size == 12 and np.all(got > 0)

    np.arange(8, dtype=np.float32).tofile(tmp_path / "s.f32")
    x = r4.source_file(tmp_path / "s.f32", 4, "f32")
    r4.sink_file(r4.mul(x, x), tmp_path / "o.f32")
    assert np.fromfile(tmp_path / "o.f32", np.float32).size == 4
