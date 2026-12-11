"""Filters of real or IQ signals: FIR, integer delay, padding.

The filters keep their memory from one frame to the next: a signal cut into frames is
filtered as if it were one long signal. `y.task.module.reset()` clears the memory.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import streampu as spu

from ._factory import build, n_samples, register, resolve_iq


def fir(x: spu.Socket, h: Sequence[float], iq: Optional[bool] = None) -> spu.Socket:
    """Filters `x` with the real coefficients `h`: y[n] = sum_k h[k] x[n-k].

    Args:
        x: input socket, float32 or float64.
        h: coefficients (at least one); in IQ mode, each one multiplies I and Q.
        iq: True for interleaved I/Q samples, False for a real signal; optional when `x`
            comes from an R4DIO module.

    Returns:
        The filtered signal, same size, dtype and real/IQ mode as `x`.
    """
    iq = resolve_iq(x, iq)
    h = np.asarray(h, dtype=np.float64).ravel()
    if h.size == 0:
        raise ValueError("'h' has to contain at least one coefficient.")
    mdl = build("FIR", x, iq, n_samples(x, iq), h.tolist())
    register(mdl.filter)
    return mdl.filter(x)


def delay(x: spu.Socket, d: int, iq: Optional[bool] = None) -> spu.Socket:
    """Delays `x` by `d` samples (zeros first); `d` may be longer than a frame.

    Returns:
        The delayed signal, same size, dtype and real/IQ mode as `x`.
    """
    iq = resolve_iq(x, iq)
    if d < 0:
        raise ValueError(f"the delay has to be positive or null, got {d}.")
    mdl = build("Delay", x, iq, n_samples(x, iq), int(d))
    register(mdl.delay)
    return mdl.delay(x)


def pad(x: spu.Socket, n_out: int, value: float = 0.0, iq: Optional[bool] = None) -> spu.Socket:
    """Lengthens each frame of `x` to `n_out` samples, filled with `value`.

    Returns:
        A socket of `n_out` samples per frame, same dtype and real/IQ mode as `x`.
    """
    iq = resolve_iq(x, iq)
    n = n_samples(x, iq)
    if n_out < n:
        raise ValueError(f"'n_out' ({n_out}) has to be greater than or equal to the frame size ({n}).")
    mdl = build("Padding", x, iq, n, int(n_out), float(value))
    register(mdl.pad)
    return mdl.pad(x)
