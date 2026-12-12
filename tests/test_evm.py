"""evm: EVM and MER against a constellation."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

QPSK = np.exp(1j * np.pi / 2 * np.arange(4) + 1j * np.pi / 4)
QAM16 = np.array([a + 1j * b for a in (-3, -1, 1, 3) for b in (-3, -1, 1, 3)]) / np.sqrt(10)


def _numpy(x, c):
    d = c[np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)]
    e2 = np.abs(x - d) ** 2
    p = np.mean(np.abs(c) ** 2)
    return np.sqrt(e2.mean() / p), 10 * np.log10(np.mean(np.abs(d) ** 2) / e2.mean()), np.sqrt(e2.max() / p)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("c", [QPSK, QAM16, 2.5 * QAM16], ids=["qpsk", "qam16", "qam16x2.5"])
def test_matches_numpy(c, dtype):
    rng = np.random.default_rng(1)
    x = c[rng.integers(0, c.size, (3, 2000))] + 0.1 * (rng.standard_normal((3, 2000)) + 1j * rng.standard_normal((3, 2000)))
    m = r4.evm(r4.array(x.astype(dtype), n_frames=3), c)
    t = m.task
    for f in range(3):
        ref = _numpy(x[f].astype(dtype).astype(np.complex128), c)
        np.testing.assert_allclose([t["evm"].numpy[f, 0], t["mer"].numpy[f, 0], t["peak"].numpy[f, 0]], ref, rtol=2e-5)
    np.testing.assert_array_equal(m.numpy, r4.array(x.astype(dtype), n_frames=3).numpy)  # unchanged


def test_mer_is_the_snr_in_gaussian_noise():
    rng = np.random.default_rng(2)
    for c in (QPSK, QAM16):
        s = c[rng.integers(0, c.size, 100_000)]
        m = r4.evm(r4.channel(r4.array(s), snr=25.0, seed=3), c).task.module
        assert abs(m.mer - 25) < 0.1
        assert abs(m.evm - 10 ** (-25 / 20)) < 0.002


def test_smoothing_across_frames():
    rng = np.random.default_rng(3)
    x = QPSK[rng.integers(0, 4, 4000)] + 0.05 * (rng.standard_normal(4000) + 1j * rng.standard_normal(4000))
    frames = x.reshape(4, 1000)
    e2 = None
    src = r4.array(frames[:1].copy())  # a copy: the source shares the memory of its array
    with spu.sequence() as seq:
        y = r4.evm(src, QPSK, alpha=0.25)
    for f in frames:
        src.numpy[:] = f.astype(np.complex128).view(np.float64).reshape(1, -1)
        seq.exec_n_times(1)
        d = QPSK[np.argmin(np.abs(f[:, None] - QPSK[None, :]), axis=1)]
        cur = np.mean(np.abs(f - d) ** 2)
        e2 = cur if e2 is None else e2 + 0.25 * (cur - e2)
    np.testing.assert_allclose(y.task.module.evm, np.sqrt(e2), rtol=1e-9)
    y.task.module.reset()
    assert y.task.module.evm == 0


def test_no_error_saturates():
    m = r4.evm(r4.array(np.tile(QPSK, 10)), QPSK).task.module
    assert m.evm == 0 and m.mer == 300


def test_errors():
    with pytest.raises(ValueError, match="IQ"):
        r4.evm(r4.array(np.ones(8)), QPSK, iq=False)
    with pytest.raises(ValueError, match="non-null"):
        r4.evm(r4.array(np.ones(8, np.complex64)), [0, 0])
    with pytest.raises(ValueError, match="alpha"):
        r4.evm(r4.array(np.ones(8, np.complex64)), QPSK, alpha=0)
