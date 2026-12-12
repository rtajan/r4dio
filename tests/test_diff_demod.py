"""diff_demod: differential phase detector."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4


def _ref(x, sps, delay, offset, hist=None):
    D = delay * sps
    full = np.r_[np.ones(D, complex) if hist is None else hist, x]
    t = np.arange(x.size // sps) * sps + offset
    return np.angle(full[t + D] * np.conj(full[t]))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("sps,delay,offset", [(1, 1, 0), (4, 1, 3), (4, 2, 0), (8, 3, 5), (2, 7, 1)])
def test_matches_numpy_across_frames(sps, delay, offset, dtype):
    """Frames shorter or longer than the delay: the same phases as in one piece."""
    rng = np.random.default_rng(sps + delay)
    n = 4 * sps  # 4 symbols per frame, shorter than delay * sps for delay = 7
    x = (rng.standard_normal(6 * n) + 1j * rng.standard_normal(6 * n)).astype(dtype)
    src = r4.array(x[:n].copy())  # a copy: the source shares the memory of its array
    with spu.sequence() as seq:
        y = r4.diff_demod(src, sps, delay, offset)
    out = []
    for f in range(6):
        src.numpy[:] = x[f * n : (f + 1) * n].view(src.numpy.dtype).reshape(1, -1)
        seq.exec_n_times(1)
        out.append(y.numpy[0].copy())
    np.testing.assert_allclose(np.concatenate(out), _ref(x.astype(np.complex128), sps, delay, offset), atol=2e-6)
    y.task.module.reset()
    src.numpy[:] = x[:n].view(src.numpy.dtype).reshape(1, -1)
    seq.exec_n_times(1)
    np.testing.assert_allclose(y.numpy[0], _ref(x[:n].astype(np.complex128), sps, delay, offset), atol=2e-6)


def test_dqpsk_with_a_carrier_offset():
    rng = np.random.default_rng(1)
    sym = rng.integers(0, 4, 1000)
    phase = np.cumsum(np.pi / 4 + np.pi / 2 * sym)  # pi/4-DQPSK
    nu = 1e-3
    x = np.repeat(np.exp(1j * phase), 4) * np.exp(2j * np.pi * nu * np.arange(4000) + 0.3j)
    y = r4.diff_demod(r4.array(x), 4).numpy[0]
    turned = np.mod(y - 2 * np.pi * nu * 4 - np.pi / 4, 2 * np.pi)  # the offset only adds 2 pi nu L
    np.testing.assert_array_equal(np.round(turned[1:] / (np.pi / 2)).astype(int) % 4, sym[1:])


def test_properties_and_errors():
    x = r4.array(np.ones(16, np.complex64))
    m = r4.diff_demod(x, 4, delay=2).task.module
    assert (m.sps, m.delay, m.offset) == (4, 2, 3)
    with pytest.raises(ValueError, match="divide"):
        r4.diff_demod(x, 3)
    with pytest.raises(ValueError, match="'delay'"):
        r4.diff_demod(x, 4, delay=0)
    with pytest.raises(ValueError, match="'offset'"):
        r4.diff_demod(x, 4, offset=4)
    with pytest.raises(ValueError, match="IQ"):
        r4.diff_demod(r4.array(np.ones(16)), 4, iq=False)
