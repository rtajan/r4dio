"""Real/IQ marks of sockets (as_iq, as_real, is_iq) and creation from numpy (array)."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4


def test_mark_replaces_iq_argument():
    x = r4.as_iq(spu.array(np.array([3.0, 4.0, 1.0, 0.0], dtype=np.float32)))
    np.testing.assert_array_equal(r4.abs2(x).numpy, [[25.0, 1.0]])
    np.testing.assert_array_equal(r4.fir(x, [2.0]).numpy, [[6.0, 8.0, 2.0, 0.0]])


def test_mark_real():
    x = r4.as_real(spu.array(np.array([3.0, 4.0], dtype=np.float32)))
    np.testing.assert_array_equal(r4.abs2(x).numpy, [[9.0, 16.0]])


def test_is_iq():
    x = spu.array(np.zeros(4, dtype=np.float32))
    assert r4.is_iq(x) is None
    assert r4.as_iq(x) is x and r4.is_iq(x) is True
    y = r4.fir(x, [1.0])
    assert r4.is_iq(y) is True  # produced by an R4DIO IQ module
    assert r4.is_iq(r4.abs2(y)) is False


def test_mark_survives_lost_python_reference():
    """The mark stays on the socket while its module lives, even if the Python object is dropped."""
    import gc

    x = r4.as_iq(spu.array(np.zeros(4, dtype=np.float32)))
    mdl, name = x.task.module, x.name
    del x
    gc.collect()
    x2 = next(s for s in mdl.tasks[0].sockets if s.name == name)
    assert r4.is_iq(x2) is True


def test_explicit_argument_contradicting_mark_raises():
    x = r4.as_iq(spu.array(np.zeros(4, dtype=np.float32)))
    with pytest.raises(ValueError, match="holds an IQ signal"):
        r4.abs2(x, iq=False)


def test_mark_contradicting_producer_raises():
    p = r4.abs2(r4.as_iq(spu.array(np.zeros(4, dtype=np.float32))))  # real output
    with pytest.raises(ValueError, match="produced by an R4DIO module"):
        r4.as_iq(p)
    assert r4.as_real(p) is p  # consistent: accepted


def test_mark_checks():
    with pytest.raises(ValueError, match="even"):
        r4.as_iq(spu.array(np.zeros(3, dtype=np.float32)))
    with pytest.raises(TypeError, match="float32 or float64"):
        r4.as_iq(spu.array(np.zeros(4, dtype=np.int32)))


def test_unknown_mode_message_suggests_as_iq():
    with pytest.raises(ValueError, match=r"r4.as_iq"):
        r4.abs2(spu.array(np.zeros(4, dtype=np.float32)))


@pytest.mark.parametrize("cdtype,rdtype", [(np.complex64, "float32"), (np.complex128, "float64")])
def test_array_complex(cdtype, rdtype):
    z = (np.arange(6) + 1j * np.arange(6, 12)).astype(cdtype).reshape(2, 3)
    x = r4.array(z, n_frames=2)
    assert r4.is_iq(x) is True and x.dtype.name == rdtype
    np.testing.assert_array_equal(x.numpy.view(cdtype), z)
    np.testing.assert_array_equal(r4.delay(x, 1).numpy.view(cdtype).ravel(), np.concatenate([[0], z.ravel()[:-1]]))


def test_array_real_and_errors():
    x = r4.array(np.array([1.0, -2.0]))
    assert r4.is_iq(x) is False and x.dtype.name == "float64"
    np.testing.assert_array_equal(r4.abs2(x).numpy, [[1.0, 4.0]])
    with pytest.raises(TypeError, match="complex or float32/float64"):
        r4.array(np.array([1, 2], dtype=np.int16))
