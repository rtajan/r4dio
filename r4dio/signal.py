"""Real and IQ signals: creating them from numpy, and marking sockets as real or IQ."""

from __future__ import annotations

from typing import Optional

import numpy as np
import streampu as spu

from ._factory import _MARK, known_iq, n_frames, producer_iq

_REAL_OF = {np.dtype(np.complex64): np.float32, np.dtype(np.complex128): np.float64}


def _mark(x: spu.Socket, iq: bool) -> spu.Socket:
    produced = producer_iq(x)
    if produced is not None and produced != iq:
        kind = "an IQ" if produced else "a real"
        msg = f"the socket '{x.name}' is produced by an R4DIO module as {kind} signal."
        raise ValueError(msg)
    if x.dtype.name not in ("float32", "float64"):
        msg = f"R4DIO processes float32 or float64 samples, the socket '{x.name}' is {x.dtype.name}."
        raise TypeError(msg)
    if iq and (x.n_elmts // n_frames(x)) % 2:
        msg = f"an IQ socket holds an even number of reals per frame, '{x.name}' does not."
        raise ValueError(msg)
    setattr(x, _MARK, iq)
    return x


def as_iq(x: spu.Socket) -> spu.Socket:
    """Marks a socket as holding an IQ signal, so that `iq=True` is no longer needed.

    Useful for a socket that does not come from an R4DIO module (`spu.array`, a StreamPU
    source or operator...). The mark belongs to the socket: every R4DIO function that
    receives it knows its mode. Outputs of R4DIO modules need no mark.

    Args:
        x: socket of `float32` or `float64`, with an even number of reals per frame.

    Returns:
        `x` itself, marked.

    Raises:
        ValueError: if `x` is produced by an R4DIO module as a real signal, or holds an odd
            number of reals per frame.
        TypeError: if `x` is not `float32` or `float64`.

    Notes:
        The mark is a Python attribute of the socket: it lasts as long as the module that
        owns the socket.

    Examples:
        >>> x = r4.as_iq(spu.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)))
        >>> print(r4.abs2(x).numpy)
        [[ 5. 25.]]
    """
    return _mark(x, True)


def as_real(x: spu.Socket) -> spu.Socket:
    """Marks a socket as holding a real signal, so that `iq=False` is no longer needed.

    Args:
        x: socket of `float32` or `float64`.

    Returns:
        `x` itself, marked.

    Raises:
        ValueError: if `x` is produced by an R4DIO module as an IQ signal.
        TypeError: if `x` is not `float32` or `float64`.

    Notes:
        See [`as_iq`][r4dio.signal.as_iq].

    Examples:
        >>> x = r4.as_real(spu.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)))
        >>> print(r4.abs2(x).numpy)
        [[ 1.  4.  9. 16.]]
    """
    return _mark(x, False)


def is_iq(x: spu.Socket) -> Optional[bool]:
    """Tells whether a socket holds an IQ signal, as R4DIO functions see it.

    Args:
        x: any socket.

    Returns:
        `True` (IQ) or `False` (real) when the module that produces `x` tells, or when `x`
        was marked with [`as_iq`][r4dio.signal.as_iq] or [`as_real`][r4dio.signal.as_real];
        `None` when the mode is unknown.

    Raises:
        Nothing.

    Notes:
        The module of an R4DIO output prevails; a mark cannot contradict it.

    Examples:
        >>> x = spu.array(np.zeros(4, dtype=np.float32))
        >>> print(r4.is_iq(x), r4.is_iq(r4.as_iq(x)), r4.is_iq(r4.abs2(x)))
        None True False
    """
    return known_iq(x)


def array(data, n_frames: int = 1) -> spu.Socket:
    """Creates a socket from a numpy array, marked IQ if the array is complex.

    A complex array (`complex64` or `complex128`) gives an IQ socket of `float32` or
    `float64`; a real array (`float32` or `float64`) gives a real socket. As `spu.array`,
    the socket shares the memory of the array when it can.

    Args:
        data: samples, 1D (one frame) or 2D (one row per frame).
        n_frames: number of frames; the rows of a 2D array.

    Returns:
        A socket marked IQ or real, from `spu.array`.

    Raises:
        TypeError: if `data` is neither complex nor `float32`/`float64`.

    Notes:
        Read an IQ socket back as complex numbers with `y.numpy.view(np.complex64)`
        (or `np.complex128` for `float64`).

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.abs2(x).numpy)
        [[ 5. 25.]]
        >>> print(r4.fir(x, [0.5, 0.5]).numpy.view(np.complex64))
        [[0.5+1.j 2. +3.j]]
    """
    data = np.asarray(data)
    if np.iscomplexobj(data):
        if data.dtype not in _REAL_OF:
            data = data.astype(np.complex128)
        reals = np.ascontiguousarray(data).view(_REAL_OF[data.dtype])
        return as_iq(spu.array(reals, n_frames=n_frames))
    if data.dtype not in (np.float32, np.float64):
        msg = f"R4DIO processes complex or float32/float64 samples, got {data.dtype}."
        raise TypeError(msg)
    return as_real(spu.array(data, n_frames=n_frames))
