"""Element-wise operations against numpy: float32/float64, real/IQ, several frames, threads."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

F, N = 3, 17  # frames, samples per frame
DTYPES = {"float32": np.complex64, "float64": np.complex128}


def _signal(iq, dtype, seed):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((F, N)) + (1j * rng.standard_normal((F, N)) if iq else 0)
    s[0, :3] = [0, -1, 1]  # special values (angle of 0 and of -1)
    return s.astype(DTYPES[dtype] if iq else np.dtype(dtype))


def _socket(s):
    return r4.array(s, n_frames=F)


def _values(y, iq_out, dtype):
    return y.numpy.view(DTYPES[dtype]) if iq_out else y.numpy


def _tol(dtype):
    return dict(rtol=2e-6, atol=2e-6) if dtype == "float32" else dict(rtol=1e-13, atol=1e-13)


UNARY = {
    "abs2": (lambda z: np.abs(z) ** 2, False),
    "abs": (np.abs, False),
    "angle": (np.angle, False),
    "real": (np.real, False),
    "imag": (np.imag, False),
    "conj": (np.conj, None),  # same mode as the input
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("name", UNARY)
def test_unary(name, iq, dtype):
    ref_f, iq_out = UNARY[name]
    iq_out = iq if iq_out is None else iq_out
    s = _signal(iq, dtype, 1)
    y = getattr(r4, name)(_socket(s))
    assert r4.is_iq(y) is iq_out and y.dtype.name == dtype
    np.testing.assert_allclose(_values(y, iq_out, dtype), ref_f(s), **_tol(dtype))


BINARY = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b, "mul_conj": lambda a, b: a * np.conj(b)}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("iq_a,iq_b", [(True, True), (True, False), (False, True), (False, False)],
                         ids=["iq*iq", "iq*real", "real*iq", "real*real"])
@pytest.mark.parametrize("name", BINARY)
def test_binary(name, iq_a, iq_b, dtype):
    a, b = _signal(iq_a, dtype, 2), _signal(iq_b, dtype, 3)
    b[b == 0] = 0.5  # no division by zero
    y = getattr(r4, name)(_socket(a), _socket(b))
    iq_out = iq_a or iq_b
    assert r4.is_iq(y) is iq_out
    ref = BINARY[name](a.astype(complex), b.astype(complex))
    np.testing.assert_allclose(_values(y, iq_out, dtype), ref if iq_out else ref.real, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("iq", [True, False], ids=["iq", "real"])
@pytest.mark.parametrize("c", [2.5, -1j, 0.5 + 2j])
def test_constants(c, iq, dtype):
    s = _signal(iq, dtype, 4)
    iq_out = iq or complex(c).imag != 0
    for y, ref in [
        (r4.mul(_socket(s), c), s * c),
        (r4.mul(c, _socket(s)), c * s),
        (r4.div(_socket(s), c), s / c),
        (r4.mul_conj(_socket(s), c), s * np.conj(c)),
        (r4.add(_socket(s), c), s + c),
        (r4.add(c, _socket(s)), c + s),
        (r4.sub(_socket(s), c), s - c),
        (r4.sub(c, _socket(s)), c - s),
    ]:
        assert r4.is_iq(y) is iq_out
        np.testing.assert_allclose(_values(y, iq_out, dtype), ref if iq_out else ref.real, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_to_iq(dtype):
    re, im = _signal(False, dtype, 5), _signal(False, dtype, 6)
    y = r4.to_iq(_socket(re), _socket(im))
    np.testing.assert_array_equal(_values(y, True, dtype), re + 1j * im)
    y0 = r4.to_iq(_socket(re))
    assert r4.is_iq(y0)
    np.testing.assert_array_equal(_values(y0, True, dtype), re + 0j)


def test_chain_without_iq_arguments():
    """|a conj(b)| / |b|^2 = |a| / |b|, with the modes known all along."""
    a, b = _signal(True, "float64", 7), _signal(True, "float64", 8)
    b[b == 0] = 1j
    x, z = _socket(a), _socket(b)
    y = r4.div(r4.abs(r4.mul_conj(x, z)), r4.abs2(z))
    np.testing.assert_allclose(y.numpy, np.abs(a) / np.abs(b), rtol=1e-12)


def test_errors():
    a = _socket(_signal(True, "float32", 1))
    with pytest.raises(TypeError, match="same dtype"):
        r4.mul(a, _socket(_signal(True, "float64", 1)))
    with pytest.raises(ValueError, match="same number of samples"):
        r4.mul(a, r4.array(np.ones(5, dtype=np.complex64)))
    with pytest.raises(TypeError, match="at least one operand"):
        r4.mul(1, 2)
    with pytest.raises(ZeroDivisionError):
        r4.div(a, 0)
    with pytest.raises(TypeError, match="dividend"):
        r4.div(1, a)
    with pytest.raises(ValueError, match="IQ"):
        r4.to_iq(a)


@pytest.mark.parametrize("name", ["abs", "conj", "mul", "mul_const"])
def test_replicable_on_three_threads(no_auto_exec, name):
    x = r4.array(np.ones(8, dtype=np.complex64))
    y = {"abs": lambda: r4.abs(x), "conj": lambda: r4.conj(x), "mul": lambda: r4.mul(x, x),
         "mul_const": lambda: r4.mul(x, 2j)}[name]()
    assert y.task.replicable
    fin = spu.finalizer(len(y), dtype=spu.float32)
    fin.finalize(y)
    seq = spu.Sequence(x.task, fin.finalize, 3)
    seq.exec_n_times(4)
    assert len(seq.get_modules_per_threads()) == 3
