"""abs2: squared magnitude of real and IQ signals, checked against numpy."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

DTYPES = [np.float32, np.float64]


def _ref(d, iq):
    d = d.astype(np.float64)
    return d[0::2] ** 2 + d[1::2] ** 2 if iq else d**2


@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("iq", [False, True], ids=["real", "iq"])
def test_abs2_numpy(dtype, iq):
    d = np.random.default_rng(1).standard_normal(64).astype(dtype)
    y = r4.abs2(spu.array(d), iq=iq)
    assert y.dtype.name == np.dtype(dtype).name
    assert len(y) == (32 if iq else 64)
    rtol = 1e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(y.numpy[0], _ref(d, iq), rtol=rtol)


def test_iq_is_inferred_from_an_r4dio_producer():
    x = spu.array(np.array([1, 2, 3, 4], dtype=np.float32))  # 1+2j, 3+4j
    y = r4.abs2(x, iq=True)  # real output: 5, 25
    z = r4.abs2(y)  # iq inferred: real
    np.testing.assert_allclose(z.numpy[0], [25, 625])


def test_iq_unknown_raises():
    with pytest.raises(ValueError, match="iq=True"):
        r4.abs2(spu.array(np.zeros(4, dtype=np.float32)))


def test_iq_contradicting_the_producer_raises():
    y = r4.abs2(spu.array(np.zeros(4, dtype=np.float32)), iq=True)
    with pytest.raises(ValueError, match="real signal"):
        r4.abs2(y, iq=True)


def test_odd_iq_size_raises():
    with pytest.raises(ValueError, match="even"):
        r4.abs2(spu.array(np.zeros(5, dtype=np.float32)), iq=True)


def test_integer_dtype_raises():
    with pytest.raises(TypeError, match="float32 or float64"):
        r4.abs2(spu.array([1, 2, 3, 4], dtype=spu.int32), iq=False)


@pytest.mark.parametrize("n_threads", [1, 3])
def test_sequence_threads(no_auto_exec, n_threads):
    """Every thread of a Sequence holds its own clone of the module and gives the same result."""
    d = np.random.default_rng(2).standard_normal(16)
    x = spu.array(d)
    fin = spu.finalizer(8, dtype=spu.float64)
    fin.finalize(r4.abs2(x, iq=True))
    seq = spu.Sequence(x.task, fin.finalize, n_threads)
    seq.exec_n_times(5)
    threads = seq.get_modules_per_threads()
    assert len(threads) == n_threads
    for modules in threads:
        assert sum(type(m).__name__ == "Abs2_float64_iq" for m in modules) == 1
        f = next(m for m in modules if m.name == "Finalizer")
        np.testing.assert_allclose(np.array(f.final_data)[0], _ref(d, True))


def test_pipeline(tmp_path):
    """Source (file) -> abs2 in a stage of 2 threads -> finalizer: the last frame matches numpy.

    StreamPU has no source of float samples read from a file (to come in r4dio.io): the
    source used here unpacks the bits of the file into 0.0 / 1.0 values, which is enough to
    check that the stage of 2 threads computes and keeps the order of the frames.
    """
    n, n_frames = 32, 50  # 32 IQ samples = 64 reals = 64 bits = 8 bytes per frame
    raw = np.random.default_rng(3).integers(0, 256, 8 * n_frames, dtype=np.uint8)
    f_in = tmp_path / "x.bin"
    raw.tofile(f_in)

    src = spu.source_user_binary(2 * n, str(f_in), auto_reset=False, dtype=spu.float32)
    fin = spu.finalizer(n, dtype=spu.float32)
    with spu.pipeline(buffer_size=4) as pip:
        with spu.stage():
            data, _ = src.generate()
        with spu.stage(n_threads=2):
            y = r4.abs2(data, iq=True)
        with spu.stage():
            fin.finalize(y)
    pip.exec()

    last = pip.pipeline.stages[-1].get_modules_per_threads()[0]
    final = np.array(next(m for m in last if m.name == "Finalizer").final_data)[0]
    bits = np.unpackbits(raw[-8:], bitorder="little").astype(np.float64)
    np.testing.assert_allclose(final, _ref(bits, True))
