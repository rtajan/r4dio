"""Gain control: normalization of each frame (no memory) and automatic gain control (AGC)."""

from __future__ import annotations

from typing import Optional

import streampu as spu

from ._factory import build, n_samples, register, resolve_iq


def normalize(x: spu.Socket, power: float = 1.0, iq: Optional[bool] = None) -> spu.Socket:
    """Scales each frame to a given mean power.

    $$y[t] = x[t] \\sqrt{\\frac{P}{\\frac{1}{N}\\sum_{t'} |x[t']|^2}}$$

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        power: target mean power $P > 0$ of each frame.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The scaled signal, same dtype, size and real/IQ mode. A null frame stays null.

    Raises:
        ValueError: `power` not positive, or unknown real/IQ mode.

    Notes:
        Module `Normalize_<dtype>_<iq|real>`, task `normalize`, sockets `in` and `out`.
        Replicable (no memory). The AGC of dvbs2 divided by the standard deviation (the mean
        removed); this one uses the mean power.

    Examples:
        >>> x = r4.array(np.array([3.0, -3.0, 3.0, -3.0]))
        >>> print(r4.normalize(x).numpy)
        [[ 1. -1.  1. -1.]]
    """
    iq = resolve_iq(x, iq)
    if not power > 0:
        raise ValueError("'power' has to be positive.")
    mdl = build("Normalize", x, iq, n_samples(x, iq), float(power))
    register(mdl.normalize)
    return mdl.normalize(x)


def agc(
    x: spu.Socket, power: float = 1.0, alpha: float = 1e-3, max_gain: float = 1e5, iq: Optional[bool] = None
) -> spu.Socket:
    """Automatic gain control: tracks the power of the signal and brings it to `power`.

    $$p \\leftarrow (1 - \\alpha)\\, p + \\alpha |x[t]|^2, \\qquad y[t] = x[t] \\min\\left(\\sqrt{P/p}, g_{max}\\right)$$

    sample by sample, continuously across frames; $p$ starts at $P$ (gain 1). The estimate
    follows a change of level in about $1/\\alpha$ samples.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        power: target power $P > 0$.
        alpha: forgetting factor, in $(0, 1]$.
        max_gain: largest gain $g_{max}$, so that noise or silence is not amplified
            without bound.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The signal with its gain controlled, same dtype, size and real/IQ mode.

    Raises:
        ValueError: `power` or `max_gain` not positive, `alpha` outside $(0, 1]$, or
            unknown real/IQ mode.

    Notes:
        Module `AGC_<dtype>_<iq|real>`, task `control`, sockets `in` and `out`. Not
        replicable (memory). `y.task.module.gain` is the gain of the last sample, `reset()`
        brings the gain back to 1.

    Examples:
        >>> x = r4.array(np.full(2000, 10.0))
        >>> y = r4.agc(x, alpha=0.01)
        >>> print(round(float(y.numpy[0, -1]), 3))
        1.0
    """
    iq = resolve_iq(x, iq)
    if not power > 0 or not max_gain > 0:
        raise ValueError("'power' and 'max_gain' have to be positive.")
    if not 0 < alpha <= 1:
        raise ValueError("'alpha' has to be in (0, 1].")
    mdl = build("AGC", x, iq, n_samples(x, iq), float(power), float(alpha), float(max_gain))
    register(mdl.control)
    return mdl.control(x)
