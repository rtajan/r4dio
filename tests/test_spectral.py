"""FFT, IFFT, RFFT, IRFFT and convolution against numpy."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

F = 3
CPLX = {"float32": np.complex64, "float64": np.complex128}


def _signal(n, iq, dtype, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((F, n)) + (1j * rng.standard_normal((F, n)) if iq else 0)
    return s.astype(CPLX[dtype] if iq else np.dtype(dtype))


def _c(y, dtype):
    return y.numpy.view(CPLX[dtype])


def _tol(dtype, n=1):
    return dict(rtol=1e-4, atol=1e-4 * np.sqrt(n)) if dtype == "float32" else dict(rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("n", [1, 7, 16, 100, 1024])
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
def test_fft_ifft(n, iq, dtype, norm):
    s = _signal(n, iq, dtype)
    x = r4.array(s, n_frames=F)
    X = r4.fft(x, norm=norm)
    np.testing.assert_allclose(_c(X, dtype), np.fft.fft(s, axis=1, norm=norm), **_tol(dtype, n))
    np.testing.assert_allclose(_c(r4.ifft(x, norm=norm), dtype), np.fft.ifft(s, axis=1, norm=norm), **_tol(dtype, n))
    np.testing.assert_allclose(_c(r4.ifft(X, norm=norm), dtype), s, **_tol(dtype, n))


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("n", [1, 2, 7, 16, 101])
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
def test_rfft_irfft(n, dtype, norm):
    s = _signal(n, False, dtype)
    X = r4.rfft(r4.array(s, n_frames=F), norm=norm)
    assert X.numpy.shape == (F, 2 * (n // 2 + 1)) and r4.is_iq(X)
    np.testing.assert_allclose(_c(X, dtype), np.fft.rfft(s, axis=1, norm=norm), **_tol(dtype, n))
    y = r4.irfft(X, n=n, norm=norm)
    assert not r4.is_iq(y)
    np.testing.assert_allclose(y.numpy, s, **_tol(dtype, n))


def test_irfft_default_size_and_errors():
    X = r4.array(np.ones((1, 5), dtype=np.complex64))
    assert r4.irfft(X).numpy.shape == (1, 8)
    with pytest.raises(ValueError, match="bins per frame"):
        r4.irfft(X, n=10)
    with pytest.raises(ValueError, match="normalization"):
        r4.fft(X, norm="unitary")
    with pytest.raises(ValueError, match="IQ"):
        r4.rfft(X)


@pytest.mark.parametrize("dtype", CPLX)
@pytest.mark.parametrize("iq_a,iq_b", [(True, True), (True, False), (False, True), (False, False)],
                         ids=["iq*iq", "iq*real", "real*iq", "real*real"])
@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("na,nb", [(20, 5), (5, 20), (8, 8), (1, 6)])
def test_convolve_sockets(na, nb, mode, iq_a, iq_b, dtype):
    a, b = _signal(na, iq_a, dtype, 1), _signal(nb, iq_b, dtype, 2)
    y = r4.convolve(r4.array(a, n_frames=F), r4.array(b, n_frames=F), mode=mode)
    iq_out = iq_a or iq_b
    assert r4.is_iq(y) is iq_out
    ref = np.array([np.convolve(ra, rb, mode) for ra, rb in zip(a, b)])
    np.testing.assert_allclose(_c(y, dtype) if iq_out else y.numpy, ref, **_tol(dtype, nb))


@pytest.mark.parametrize("h", [[0.5, -1.0, 2.0], [1j, 0.5]], ids=["real", "complex"])
def test_convolve_coefficients(h):
    a = _signal(10, False, "float64", 3)
    y = r4.convolve(r4.array(a, n_frames=F), h)
    ref = np.array([np.convolve(r, h) for r in a])
    np.testing.assert_allclose(_c(y, "float64") if np.iscomplexobj(h) else y.numpy, ref, rtol=1e-12, atol=1e-12)


def test_convolve_errors():
    a = r4.array(np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError, match="unknown mode"):
        r4.convolve(a, [1.0], mode="circular")
    with pytest.raises(ValueError, match="coefficient"):
        r4.convolve(a, [])
    with pytest.raises(TypeError, match="same dtype"):
        r4.convolve(a, r4.array(np.ones(2)))


@pytest.mark.parametrize("name", ["fft", "rfft", "convolve"])
def test_replicable_on_three_threads(no_auto_exec, name):
    x = r4.array(np.ones(16, dtype=np.float32))
    y = {"fft": lambda: r4.fft(x), "rfft": lambda: r4.rfft(x), "convolve": lambda: r4.convolve(x, x)}[name]()
    assert y.task.replicable
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    seq = spu.Sequence(x.task, fin.finalize, 3)
    seq.exec_n_times(4)
