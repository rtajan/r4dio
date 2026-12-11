"""Element-wise operations on real or IQ signals: magnitude, phase, parts, conjugate,
products and quotients.

Each sample is processed alone (no memory): the modules are replicable. Operations that
take a real signal see it as complex numbers of null imaginary part, as numpy does.
"""

from __future__ import annotations

import numbers
from typing import Optional, Sequence, Union

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import build, n_frames, n_samples, register, resolve_iq

Operand = Union[spu.Socket, complex, float]


def _mode(iq: bool) -> str:
    return "iq" if iq else "real"


def _is_constant(v) -> bool:
    return isinstance(v, numbers.Number)


def _unary(base: str, task: str, x: spu.Socket, iq: Optional[bool]) -> spu.Socket:
    iq = resolve_iq(x, iq)
    mdl = build(base, x, iq, n_samples(x, iq))
    t = getattr(mdl, task)
    register(t)
    return t(x)


def _mul_const(x: spu.Socket, c: complex, iq: Optional[bool], force_iq: bool = False) -> spu.Socket:
    return _const("Mul_const", "mul", x, c, iq, force_iq)


def _add_const(x: spu.Socket, c: complex, iq: Optional[bool]) -> spu.Socket:
    return _const("Add_const", "add", x, c, iq)


def _const(base: str, task: str, x: spu.Socket, c: complex, iq: Optional[bool], force_iq: bool = False) -> spu.Socket:
    iq = resolve_iq(x, iq)
    c = complex(c)
    iq_out = iq or force_iq or c.imag != 0
    dtype = x.dtype.name
    if dtype not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, the socket '{x.name}' is {dtype}.")
    mdl = getattr(_cpp, f"{base}_{dtype}_{_mode(iq)}_{_mode(iq_out)}")(n_samples(x, iq), c)
    mdl.n_frames = n_frames(x)
    t = getattr(mdl, task)
    register(t)
    return t(x)


def _binary(base: str, task: str, a: spu.Socket, b: spu.Socket, iq_a, iq_b) -> spu.Socket:
    iq_a, iq_b = resolve_iq(a, iq_a), resolve_iq(b, iq_b)
    if a.dtype.name != b.dtype.name:
        raise TypeError(f"both operands have to be of the same dtype, got {a.dtype.name} and {b.dtype.name}.")
    n_a, n_b = n_samples(a, iq_a), n_samples(b, iq_b)
    if n_a != n_b or n_frames(a) != n_frames(b):
        raise ValueError(
            f"both operands have to have the same number of samples and frames: {n_a} samples x "
            f"{n_frames(a)} frames for '{a.name}', {n_b} x {n_frames(b)} for '{b.name}'."
        )
    if a.dtype.name not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {a.dtype.name}.")
    mdl = getattr(_cpp, f"{base}_{a.dtype.name}_{_mode(iq_a)}_{_mode(iq_b)}")(n_a)
    mdl.n_frames = n_frames(a)
    t = getattr(mdl, task)
    register(t)
    return t(a, b)


def abs2(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Squared magnitude of a real or IQ signal; the output is real.

    $$y[n] = |x[n]|^2 = I[n]^2 + Q[n]^2$$

    For a real signal, $y[n] = x[n]^2$.

    Args:
        x: input socket, `float32` or `float64`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket, same dtype, one value per sample of `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Abs2_<dtype>_<iq|real>`, task `abs2`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.abs2(x).numpy)
        [[ 5. 25.]]
    """
    return _unary("Abs2", "abs2", x, iq)


def abs(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:  # noqa: A001 (as numpy.abs)
    """Magnitude of a real or IQ signal; the output is real.

    $$y[n] = |x[n]| = \\sqrt{I[n]^2 + Q[n]^2}$$

    Args:
        x: input socket, `float32` or `float64`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket, same dtype, one value per sample of `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Abs_<dtype>_<iq|real>`, task `abs`, sockets `in` and `out`. Replicable.
        Computed without overflow nor underflow (`std::abs`, as `numpy.abs`).

    Examples:
        >>> x = r4.array(np.array([3 + 4j, -1 + 0j], dtype=np.complex64))
        >>> print(r4.abs(x).numpy)
        [[5. 1.]]
    """
    return _unary("Abs", "abs", x, iq)


def angle(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Argument (phase) of a real or IQ signal, in radians; the output is real.

    $$y[n] = \\arg x[n] = \\operatorname{atan2}(Q[n], I[n]) \\in [-\\pi, \\pi]$$

    Args:
        x: input socket, `float32` or `float64`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket, same dtype, one value per sample of `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Angle_<dtype>_<iq|real>`, task `angle`, sockets `in` and `out`. Replicable.
        As `numpy.angle`: $0$ for $0$, $\\pi$ for a negative real.

    Examples:
        >>> x = r4.array(np.array([1j, -1 + 0j]))  # complex128: float64 socket
        >>> print(r4.angle(x).numpy)
        [[1.57079633 3.14159265]]
    """
    return _unary("Angle", "angle", x, iq)


def real(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Real part (I) of an IQ signal; the output is real.

    Args:
        x: input socket, `float32` or `float64`; a real signal is copied.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket, same dtype, one value per sample of `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Real_<dtype>_<iq|real>`, task `real`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.real(x).numpy)
        [[1. 3.]]
    """
    return _unary("Real", "real", x, iq)


def imag(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Imaginary part (Q) of an IQ signal; the output is real.

    Args:
        x: input socket, `float32` or `float64`; a real signal gives zeros.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket, same dtype, one value per sample of `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Imag_<dtype>_<iq|real>`, task `imag`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.imag(x).numpy)
        [[2. 4.]]
    """
    return _unary("Imag", "imag", x, iq)


def conj(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Complex conjugate of an IQ signal: $I + jQ \\mapsto I - jQ$.

    Args:
        x: input socket, `float32` or `float64`; a real signal is copied.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A socket of the same size, dtype and real/IQ mode as `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Conj_<dtype>_<iq|real>`, task `conj`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 - 4j], dtype=np.complex64))
        >>> print(r4.conj(x).numpy.view(np.complex64))
        [[1.-2.j 3.+4.j]]
    """
    return _unary("Conj", "conj", x, iq)


def to_iq(re: spu.Socket, im: Optional[spu.Socket] = None) -> spu.Socket:
    """Builds an IQ signal from its real part and, optionally, its imaginary part.

    $$y[n] = re[n] + j\\, im[n]$$

    Args:
        re: real socket of the I values, `float32` or `float64`.
        im: real socket of the Q values, same dtype and size as `re`; zeros if `None`.

    Returns:
        An IQ socket, same dtype, one sample per value of `re`.

    Raises:
        ValueError: if `re` or `im` is known to be IQ, or if their sizes differ.
        TypeError: if their dtypes differ.

    Notes:
        Module `To_iq_<dtype>_real_real` (task `to_iq`, sockets `in0`, `in1` and `out`), or
        `Mul_const_<dtype>_real_iq` without `im`. Replicable.

    Examples:
        >>> re = r4.array(np.array([1.0, 3.0], dtype=np.float32))
        >>> im = r4.array(np.array([2.0, 4.0], dtype=np.float32))
        >>> print(r4.to_iq(re, im).numpy.view(np.complex64))
        [[1.+2.j 3.+4.j]]
        >>> print(r4.to_iq(re).numpy.view(np.complex64))
        [[1.+0.j 3.+0.j]]
    """
    if im is None:
        return _mul_const(re, 1, False, force_iq=True)
    return _binary("To_iq", "to_iq", re, im, False, False)


def add(a: Operand, b: Operand, iq_a: Optional[bool] = None, iq_b: Optional[bool] = None) -> spu.Socket:
    """Sum of two signals, sample by sample, or of a signal and a constant.

    $$y[n] = a[n] + b[n]$$

    Each operand is a real or IQ signal (a real signal added to an IQ one adds to I), or a
    Python number, real or complex.

    Args:
        a: socket, or constant if `b` is a socket.
        b: socket of the same dtype and number of samples as `a`, or constant.
        iq_a: real/IQ mode of `a`, optional when known (see `r4.as_iq`).
        iq_b: real/IQ mode of `b`, optional when known.

    Returns:
        A socket of the same dtype and number of samples, IQ if one operand is IQ (or a
        complex constant), real otherwise.

    Raises:
        ValueError: unknown real/IQ mode, or operands of different sizes.
        TypeError: operands of different dtypes, or two constants.

    Notes:
        Modules `Add_<dtype>_<iq|real>_<iq|real>` (task `add`, sockets `in0`, `in1` and
        `out`) or `Add_const_<dtype>_<in>_<out>` (task `add`, sockets `in` and `out`).
        Replicable. Unlike `+` of pyStreamPU sockets, a real signal is added to I only.

    Examples:
        >>> a = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> g = r4.array(np.array([10.0, 20.0], dtype=np.float32))
        >>> print(r4.add(a, g).numpy.view(np.complex64))
        [[11.+2.j 23.+4.j]]
        >>> print(r4.add(a, 1j).numpy.view(np.complex64))
        [[1.+3.j 3.+5.j]]
    """
    if _is_constant(a) and _is_constant(b):
        raise TypeError("at least one operand has to be a socket.")
    if _is_constant(b):
        return _add_const(a, b, iq_a)
    if _is_constant(a):
        return _add_const(b, a, iq_b)
    return _binary("Add", "add", a, b, iq_a, iq_b)


def sub(a: Operand, b: Operand, iq_a: Optional[bool] = None, iq_b: Optional[bool] = None) -> spu.Socket:
    """Difference of two signals, sample by sample, or between a signal and a constant.

    $$y[n] = a[n] - b[n]$$

    Args:
        a: socket, or constant if `b` is a socket.
        b: socket of the same dtype and number of samples as `a`, or constant.
        iq_a: real/IQ mode of `a`, optional when known (see `r4.as_iq`).
        iq_b: real/IQ mode of `b`, optional when known.

    Returns:
        A socket of the same dtype and number of samples, IQ if one operand is IQ (or a
        complex constant), real otherwise.

    Raises:
        ValueError: unknown real/IQ mode, or operands of different sizes.
        TypeError: operands of different dtypes, or two constants.

    Notes:
        Modules `Sub_<dtype>_<iq|real>_<iq|real>` (task `sub`, sockets `in0`, `in1` and
        `out`) or `Add_const` by `-b`; a constant minus a signal uses `Mul_const` by -1 then
        `Add_const`. Replicable.

    Examples:
        >>> a = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.sub(a, a).numpy.view(np.complex64))
        [[0.+0.j 0.+0.j]]
        >>> print(r4.sub(1, a).numpy.view(np.complex64))
        [[ 0.-2.j -2.-4.j]]
    """
    if _is_constant(a) and _is_constant(b):
        raise TypeError("at least one operand has to be a socket.")
    if _is_constant(b):
        return _add_const(a, -complex(b), iq_a)
    if _is_constant(a):
        return _add_const(_mul_const(b, -1, iq_b), a, None)
    return _binary("Sub", "sub", a, b, iq_a, iq_b)


def mul(a: Operand, b: Operand, iq_a: Optional[bool] = None, iq_b: Optional[bool] = None) -> spu.Socket:
    """Product of two signals, sample by sample, or of a signal by a constant.

    $$y[n] = a[n]\\, b[n]$$

    Each operand is a real or IQ signal (a real signal times an IQ one scales I and Q), or a
    Python number, real or complex.

    Args:
        a: socket, or constant if `b` is a socket.
        b: socket of the same dtype and number of samples as `a`, or constant.
        iq_a: real/IQ mode of `a`, optional when known (see `r4.as_iq`).
        iq_b: real/IQ mode of `b`, optional when known.

    Returns:
        A socket of the same dtype and number of samples, IQ if one operand is IQ (or a
        complex constant), real otherwise.

    Raises:
        ValueError: unknown real/IQ mode, or operands of different sizes.
        TypeError: operands of different dtypes, or two constants.

    Notes:
        Modules `Mul_<dtype>_<iq|real>_<iq|real>` (task `mul`, sockets `in0`, `in1` and
        `out`) or `Mul_const_<dtype>_<in>_<out>` (task `mul`, sockets `in` and `out`).
        Replicable. The operator `*` of pyStreamPU sockets multiplies real by real: on IQ
        signals, use this function.

    Examples:
        >>> a = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> b = r4.array(np.array([1j, 2 + 0j], dtype=np.complex64))
        >>> print(r4.mul(a, b).numpy.view(np.complex64))
        [[-2.+1.j  6.+8.j]]
        >>> g = r4.array(np.array([2.0, 0.5], dtype=np.float32))  # a real gain per sample
        >>> print(r4.mul(a, g).numpy.view(np.complex64))
        [[2. +4.j 1.5+2.j]]
        >>> print(r4.mul(a, 1j).numpy.view(np.complex64))
        [[-2.+1.j -4.+3.j]]
    """
    if _is_constant(a) and _is_constant(b):
        raise TypeError("at least one operand has to be a socket.")
    if _is_constant(b):
        return _mul_const(a, b, iq_a)
    if _is_constant(a):
        return _mul_const(b, a, iq_b)
    return _binary("Mul", "mul", a, b, iq_a, iq_b)


def div(a: spu.Socket, b: Operand, iq_a: Optional[bool] = None, iq_b: Optional[bool] = None) -> spu.Socket:
    """Quotient of two signals, sample by sample, or of a signal by a constant.

    $$y[n] = a[n] / b[n]$$

    Args:
        a: socket.
        b: socket of the same dtype and number of samples as `a`, or non-zero constant.
        iq_a: real/IQ mode of `a`, optional when known (see `r4.as_iq`).
        iq_b: real/IQ mode of `b`, optional when known.

    Returns:
        A socket of the same dtype and number of samples, IQ if one operand is IQ (or a
        complex constant), real otherwise.

    Raises:
        ValueError: unknown real/IQ mode, or operands of different sizes.
        TypeError: operands of different dtypes, or `a` is a constant (not supported).
        ZeroDivisionError: if `b` is the constant 0.

    Notes:
        Modules `Div_<dtype>_<iq|real>_<iq|real>` (task `div`, sockets `in0`, `in1` and
        `out`) or `Mul_const_<dtype>_<in>_<out>` by `1/b`. Replicable. A null divisor gives
        `inf` or `nan`, as with numpy.

    Examples:
        >>> a = r4.array(np.array([-2 + 1j, 6 + 8j], dtype=np.complex64))
        >>> b = r4.array(np.array([1j, 2 + 0j], dtype=np.complex64))
        >>> print(r4.div(a, b).numpy.view(np.complex64))
        [[1.+2.j 3.+4.j]]
        >>> print(r4.div(a, 2).numpy.view(np.complex64))
        [[-1.+0.5j  3.+4.j ]]
    """
    if _is_constant(a):
        raise TypeError("the dividend has to be a socket.")
    if _is_constant(b):
        if b == 0:
            raise ZeroDivisionError("division of a signal by the constant 0.")
        return _mul_const(a, 1 / complex(b), iq_a)
    return _binary("Div", "div", a, b, iq_a, iq_b)


def mul_conj(a: spu.Socket, b: Operand, iq_a: Optional[bool] = None, iq_b: Optional[bool] = None) -> spu.Socket:
    """Product of a signal by the conjugate of another, sample by sample.

    $$y[n] = a[n]\\, \\overline{b[n]}$$

    The core of correlators and of phase and frequency estimators, in one pass.

    Args:
        a: socket.
        b: socket of the same dtype and number of samples as `a`, or constant.
        iq_a: real/IQ mode of `a`, optional when known (see `r4.as_iq`).
        iq_b: real/IQ mode of `b`, optional when known.

    Returns:
        A socket of the same dtype and number of samples, IQ if one operand is IQ (or a
        complex constant), real otherwise.

    Raises:
        ValueError: unknown real/IQ mode, or operands of different sizes.
        TypeError: operands of different dtypes, or `a` is a constant.

    Notes:
        Module `Mul_conj_<dtype>_<iq|real>_<iq|real>`, task `mul_conj`, sockets `in0`,
        `in1` and `out`; with a constant, `Mul_const` by `conj(b)`. Replicable.

    Examples:
        >>> a = r4.array(np.array([1 + 1j, 2 + 0j], dtype=np.complex64))
        >>> print(r4.mul_conj(a, a).numpy.view(np.complex64))  # |a|^2
        [[2.+0.j 4.+0.j]]
    """
    if _is_constant(a):
        raise TypeError("the first operand has to be a socket.")
    if _is_constant(b):
        return _mul_const(a, complex(b).conjugate(), iq_a)
    return _binary("Mul_conj", "mul_conj", a, b, iq_a, iq_b)


def select(x: spu.Socket, indices: Sequence[int], iq: Optional[bool] = None) -> spu.Socket:
    """Chooses samples of each frame by their indices.

    $$y[i] = x[c_i]$$

    for the indices $c_i$ in `indices`, in this order (repeated or not); e.g. the data of an
    OFDM grid without its pilots, or a part of a frame.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        indices: indices of samples in the frame, negative ones counting from the end;
            or a boolean array of the frame length, `True` at the samples to keep.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A socket of the same mode and dtype, of `len(indices)` samples (or the number of
        `True`) per frame.

    Raises:
        ValueError: no index, or an index out of the frame.

    Notes:
        Module `Select_<dtype>_<iq|real>`, task `select`. Replicable.

    Examples:
        >>> x = r4.array(np.array([10, 11, 12, 13], dtype=np.float32))
        >>> print(r4.select(x, [3, 0, -1]).numpy)
        [[13. 10. 13.]]
        >>> print(r4.select(x, [False, True, True, False]).numpy)
        [[11. 12.]]
    """
    iq = resolve_iq(x, iq)
    n = n_samples(x, iq)
    idx = np.asarray(indices)
    if idx.dtype == bool:
        if idx.shape != (n,):
            raise ValueError(f"a boolean selection has to be of the frame length ({n}).")
        idx = np.flatnonzero(idx)
    idx = idx.astype(np.int64).ravel()
    if idx.size == 0:
        raise ValueError("at least one index is needed.")
    if np.any(idx >= n) or np.any(idx < -n):
        raise ValueError(f"index out of the frame of {n} samples.")
    mdl = build("Select", x, iq, n, [int(i) for i in idx % n])
    register(mdl.select)
    return mdl.select(x)
