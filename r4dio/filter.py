"""Filters of real or IQ signals: FIR, integer delay, padding.

FIR and delay keep their memory from one frame to the next: a signal cut into frames is
filtered as if it were one long signal, and `y.task.module.reset()` clears the memory.
Because of this memory, their tasks are not replicable: they go in a sequence, or a
pipeline stage, of one thread.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import streampu as spu

from ._factory import build, n_samples, register, resolve_iq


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
        replicable (memory); `y.task.module.reset()` clears the memory.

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


def delay(x: spu.Socket, d: int, iq: Optional[bool] = None) -> spu.Socket:
    """Delays a real or IQ signal by an integer number of samples.

    $$y[n] = x[n-d]$$

    The first `d` output samples are zeros. The delay may be longer than a frame: the
    module remembers the last `d` samples across frames.

    Args:
        x: input socket, `float32` or `float64`.
        d: delay in samples, `d >= 0`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        The delayed signal: same size, dtype and real/IQ mode as `x`.

    Raises:
        ValueError: if `d` is negative, or if the real/IQ mode of `x` is unknown.

    Notes:
        Module `Delay_<dtype>_<iq|real>`, task `delay`, sockets `in` and `out`; the delay
        is the property `n_delay` of the module. Not replicable (memory).

    Examples:
        >>> x = r4.array(np.array([1.0, 2.0, 3.0, 4.0]))
        >>> print(r4.delay(x, 2).numpy)
        [[0. 0. 1. 2.]]
    """
    iq = resolve_iq(x, iq)
    if d < 0:
        raise ValueError(f"the delay has to be positive or null, got {d}.")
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
