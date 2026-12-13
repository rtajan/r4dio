"""Filters of real or IQ signals: FIR, integer and fractional delay, padding, convolution.

FIR, delay and fractional delay keep their memory from one frame to the next: a signal cut into frames is
filtered as if it were one long signal, and `y.task.module.reset()` clears the memory.
Because of this memory, their tasks are not replicable: they go in a sequence, or a
pipeline stage, of one thread.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import build, n_frames, n_samples, register, resolve_iq


def fir(x: spu.Socket, h: Sequence[float], iq: Optional[bool] = None) -> spu.Socket:
    r"""Filters a real or IQ signal with real coefficients (FIR filter).

    $$y[n] = \sum_{k=0}^{L-1} h[k]\, x[n-k]$$

    In IQ mode each coefficient multiplies I and Q. The filter remembers the last $L-1$
    samples of the previous frame, even when $L$ is longer than a frame: the frames are
    filtered as one continuous signal, starting from zeros.

    Args:
        x: input socket, `float32` or `float64`.
        h: the $L \ge 1$ real coefficients; `h[0]` applies to the current sample.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        The filtered signal: same size, dtype and real/IQ mode as `x`.

    Raises:
        ValueError: if `h` is empty, or if the real/IQ mode of `x` is unknown.

    Notes:
        Module `FIR_<dtype>_<iq|real>`, task `filter`, sockets `in` and `out`. Not
        replicable (memory); `y.task.module.reset()` clears the memory. When all the
        coefficients are equal (a moving sum or average), it sums the window by doubling:
        about $\log_2 L$ passes on the data instead of $L$.

    Examples:
        Mean of two consecutive IQ samples:

        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> y = r4.fir(x, [0.5, 0.5])
        >>> print(y.numpy.view(np.complex64))
        [[0.5+1.j 2. +3.j]]
    """
    iq = resolve_iq(x, iq)
    h = np.asarray(h, dtype=np.float64).ravel()
    if h.size == 0:
        raise ValueError("'h' has to contain at least one coefficient.")
    mdl = build("FIR", x, iq, n_samples(x, iq), h.tolist())
    register(mdl.filter)
    return mdl.filter(x)


def delay(x: spu.Socket, d: int, iq: Optional[bool] = None, max_delay: Optional[int] = None) -> spu.Socket:
    """Delays a real or IQ signal by an integer number of samples.

    $$y[n] = x[n-d]$$

    The first `d` output samples are zeros. The delay may be longer than a frame: the
    module remembers the last `d` samples across frames.

    Args:
        x: input socket, `float32` or `float64`.
        d: delay in samples, `d >= 0`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).
        max_delay: with it, the delay can change while running, between 0 and `max_delay`
            (`y.task.module.n_delay = k`, applied from the next frame); without it, the delay
            is fixed.

    Returns:
        The delayed signal: same size, dtype and real/IQ mode as `x`.

    Raises:
        ValueError: if `d` is negative or above `max_delay`, or if the real/IQ mode of `x` is
            unknown.

    Notes:
        Module `Delay_<dtype>_<iq|real>`, task `delay`, sockets `in` and `out`; the delay
        is the property `n_delay` of the module. Not replicable (memory). With `max_delay`:
        module `Variable_delay_<dtype>_<iq|real>`, property `n_delay` (settable); it remembers
        `max_delay` samples, so a change of delay takes the samples already received.

    Examples:
        >>> x = r4.array(np.array([1.0, 2.0, 3.0, 4.0]))
        >>> print(r4.delay(x, 2).numpy)
        [[0. 0. 1. 2.]]
        >>> y = r4.delay(x, 0, max_delay=4)  # a delay that can change
        >>> y.task.module.n_delay = 3
        >>> y.task.exec()  # the second frame, 1 2 3 4 again
        >>> print(y.numpy)
        [[2. 3. 4. 1.]]
    """
    iq = resolve_iq(x, iq)
    if d < 0:
        raise ValueError(f"the delay has to be positive or null, got {d}.")
    if max_delay is not None:
        if not d <= max_delay:
            raise ValueError(f"the delay {d} has to be <= 'max_delay' ({max_delay}).")
        mdl = build("Variable_delay", x, iq, n_samples(x, iq), int(d), int(max_delay))
    else:
        mdl = build("Delay", x, iq, n_samples(x, iq), int(d))
    register(mdl.delay)
    return mdl.delay(x)


def pad(x: spu.Socket, n_out: int, value: float = 0.0, iq: Optional[bool] = None) -> spu.Socket:
    """Lengthens each frame of a real or IQ signal to `n_out` samples.

    The samples of the frame are copied, then completed with `value`; in IQ mode `value`
    fills both I and Q. Each frame is processed alone (no memory).

    Args:
        x: input socket, `float32` or `float64`, of `n` samples per frame.
        n_out: number of output samples per frame, `n_out >= n`.
        value: value of the added reals.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A socket of `n_out` samples per frame, same dtype and real/IQ mode as `x`.

    Raises:
        ValueError: if `n_out` is smaller than the frame size of `x`, or if the real/IQ
            mode of `x` is unknown.

    Notes:
        Module `Padding_<dtype>_<iq|real>`, task `pad`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.pad(x, 3, value=-1.0).numpy.view(np.complex64))
        [[ 1.+2.j  3.+4.j -1.-1.j]]
    """
    iq = resolve_iq(x, iq)
    n = n_samples(x, iq)
    if n_out < n:
        raise ValueError(f"'n_out' ({n_out}) has to be greater than or equal to the frame size ({n}).")
    mdl = build("Padding", x, iq, n, int(n_out), float(value))
    register(mdl.pad)
    return mdl.pad(x)


def convolve(
    a: spu.Socket,
    b,
    mode: str = "full",
    iq_a: Optional[bool] = None,
    iq_b: Optional[bool] = None,
) -> spu.Socket:
    """Convolution of each frame of a signal by another signal, or by fixed coefficients.

    $$y[i] = \\sum_k a[i - k]\\, b[k]$$

    Each frame is convolved alone, from zeros (no memory between frames), as
    `numpy.convolve`; [`fir`][r4dio.filter.fir] filters a continuous signal instead. The
    operands are real or IQ, and `b` may be a socket or a numpy array (complex or real) of
    coefficients.

    Args:
        a: socket of $N$ samples per frame, `float32` or `float64`.
        b: socket of $M$ samples per frame, same dtype and number of frames, or an array of
            $M$ coefficients.
        mode: part of the full convolution, as `numpy.convolve`: `"full"` ($N + M - 1$
            samples), `"same"` ($\\max(N, M)$, centered) or `"valid"` ($\\max(N, M) - \\min(N, M) + 1$).
        iq_a: real/IQ mode of `a`, optional when known (see `r4.as_iq`).
        iq_b: real/IQ mode of the socket `b`, optional when known.

    Returns:
        A socket of the same dtype, IQ if one operand is IQ, real otherwise.

    Raises:
        ValueError: unknown mode or real/IQ mode, or empty `b`.
        TypeError: operands of different dtypes.

    Notes:
        Module `Convolve_<dtype>_<iq|real>_<iq|real>`, task `convolve`, sockets `in0`, `in1`
        and `out`; an array `b` is given by `r4.array`. Replicable. Direct computation, in
        $O(NM)$.

    Examples:
        >>> a = r4.array(np.array([1.0, 2.0, 3.0]))
        >>> print(r4.convolve(a, [1.0, 1.0]).numpy)
        [[1. 3. 5. 3.]]
        >>> print(r4.convolve(a, [1.0, 1.0], mode="valid").numpy)
        [[3. 5.]]
    """
    from .signal import array  # noqa: PLC0415 (circular import)

    iq_a = resolve_iq(a, iq_a)
    dtype = a.dtype.name
    if not isinstance(b, spu.Socket):
        h = np.asarray(b)
        if h.size == 0:
            raise ValueError("'b' has to contain at least one coefficient.")
        cplx = np.iscomplexobj(h)
        np_dtype = {("float32", True): np.complex64, ("float64", True): np.complex128}.get((dtype, cplx), dtype)
        rows = np.tile(h.ravel().astype(np_dtype), (n_frames(a), 1))
        b = array(rows, n_frames=n_frames(a))
        iq_b = cplx
    iq_b = resolve_iq(b, iq_b)
    if b.dtype.name != dtype:
        raise TypeError(f"both operands have to be of the same dtype, got {dtype} and {b.dtype.name}.")
    if n_frames(a) != n_frames(b):
        raise ValueError(f"both operands have to have the same number of frames: {n_frames(a)} and {n_frames(b)}.")
    n0, n1 = n_samples(a, iq_a), n_samples(b, iq_b)
    full = n0 + n1 - 1
    if mode == "full":
        start, n_out = 0, full
    elif mode == "same":
        start, n_out = (min(n0, n1) - 1) // 2, max(n0, n1)
    elif mode == "valid":
        start, n_out = min(n0, n1) - 1, max(n0, n1) - min(n0, n1) + 1
    else:
        raise ValueError(f"unknown mode '{mode}', expected 'full', 'same' or 'valid'.")
    if dtype not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {dtype}.")
    cls = getattr(_cpp, f"Convolve_{dtype}_{'iq' if iq_a else 'real'}_{'iq' if iq_b else 'real'}")
    mdl = cls(n0, n1, start, n_out)
    mdl.n_frames = n_frames(a)
    register(mdl.convolve)
    return mdl.convolve(a, b)


def farrow(x: spu.Socket, mu: float, iq: Optional[bool] = None, order: int = 2) -> spu.Socket:
    """Delays a signal by $1 + \\mu$ samples, $\\mu$ fractional, by a Farrow interpolator.

    $$y[n] = \\big((s_1[n]\\, \\mu + s_2[n])\\, \\mu + x[n-1]\\big) \\approx x(n - 1 - \\mu)$$

    with $s_1 = (x[n-3] - x[n-2] - x[n-1] + x[n]) / 2$ and
    $s_2 = (-x[n-3] + 3x[n-2] - x[n-1] - x[n]) / 2$: the piecewise parabolic interpolator
    (Farrow structure, $\\alpha = 1/2$). $\\mu = 0$ gives $x[n-1]$ and
    $\\mu = 1$ gives $x[n-2]$ exactly.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        mu: fractional delay, in $[0, 1]$.
        iq: real/IQ mode of `x`, optional when known.
        order: 2 for the piecewise parabolic interpolator above, 3 for the cubic Lagrange
            interpolator on the same 4 samples (exact on polynomials of degree 3, closer to
            the ideal delay for signals less oversampled, at the cost of 4 products per
            sample instead of 3).

    Returns:
        The delayed signal, same dtype, size and real/IQ mode.

    Raises:
        ValueError: `mu` outside $[0, 1]$, `order` other than 2 or 3, or unknown real/IQ
            mode.

    Notes:
        Module `Farrow_<dtype>_<iq|real>`, task `filter`, sockets `in` and `out`. Not
        replicable (memory of 3 samples). `y.task.module.mu` can be changed between two
        frames. Accurate for signals well below the Nyquist frequency (oversampled).

    Examples:
        >>> x = r4.array(np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
        >>> print(r4.farrow(x, 0.5).numpy)  # a ramp: 1.5, 2.5 once the 3 first samples are past
        [[ 0.    -0.125  0.375  1.5    2.5  ]]
        >>> x = r4.array(np.arange(6.0) ** 3)  # a cubic: exact with order=3
        >>> print(r4.farrow(x, 0.5, order=3).numpy[0, 3:])  # 1.5^3, 2.5^3, 3.5^3
        [ 3.375 15.625 42.875]
    """
    iq = resolve_iq(x, iq)
    if not 0 <= mu <= 1:
        raise ValueError(f"'mu' has to be in [0, 1], got {mu}.")
    if order not in (2, 3):
        raise ValueError(f"'order' has to be 2 or 3, got {order}.")
    mdl = build("Farrow" if order == 2 else "Farrow_cubic", x, iq, n_samples(x, iq), float(mu))
    register(mdl.filter)
    return mdl.filter(x)
