"""Corrections of the front end of a receiver: DC offset, IQ imbalance, and a squelch.

A direct-conversion receiver (most SDRs) leaves a DC offset (leak of its local oscillator)
and an imbalance of gain and phase between its I and Q branches (an image of the band,
mirrored around 0 Hz). The modules track them sample by sample: they keep their memory
from one frame to the next, are not replicable, and `y.task.module.reset()` starts again.
"""

from __future__ import annotations

from typing import Optional

import streampu as spu

from . import _cpp
from ._factory import build, n_frames, n_samples, register, resolve_iq
from .spectral import _float_dtype


def dc_block(x: spu.Socket, alpha: float = 1e-3, iq: Optional[bool] = None) -> spu.Socket:
    """Removes the DC offset (the mean) of a real or IQ signal.

    $$m \\leftarrow m + \\alpha\\,(x[t] - m), \\qquad y[t] = x[t] - m$$

    a one-pole high-pass whose cutoff is about $\\alpha / (2\\pi)$ cycles per sample; $m$ starts
    at the mean of the first frame, so there is no transient.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        alpha: forgetting factor, in $(0, 1]$: the offset is followed over about $1/\\alpha$
            samples.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The signal without its offset, same dtype, size and real/IQ mode.

    Raises:
        ValueError: `alpha` out of $(0, 1]$, or unknown real/IQ mode.

    Notes:
        Module `DC_block_<dtype>_<iq|real>`, task `remove`; `y.task.module.dc` is the current
        estimate (a complex number). Not replicable; `reset()` forgets the offset.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> z = rng.standard_normal(4000) + 1j * rng.standard_normal(4000) + (0.3 - 0.2j)
        >>> y = r4.dc_block(r4.array(z))
        >>> print(np.round(y.task.module.dc, 1))
        (0.3-0.2j)
    """
    iq = resolve_iq(x, iq)
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    mdl = build("DC_block", x, iq, n_samples(x, iq), float(alpha))
    register(mdl.remove)
    return mdl.remove(x)


def iq_balance(x: spu.Socket, alpha: float = 1e-4, iq: Optional[bool] = None) -> spu.Socket:
    """Blind correction of the IQ imbalance (gain and phase between the I and Q branches).

    From the moments $P_I = E[I^2]$, $P_Q = E[Q^2]$ and $C = E[IQ]$, tracked with the
    forgetting factor $\\alpha$, Q is made orthogonal to I and of the same power:

    $$I' = I, \\qquad Q' = g\\,\\left(Q - \\frac{C}{P_I}\\, I\\right), \\qquad g = \\sqrt{\\frac{P_I}{P_Q - C^2 / P_I}}$$

    It holds for any signal whose I and Q are uncorrelated and of the same power (a
    *proper* signal: the modulations of radio, the noise...), which removes the image of
    the band mirrored around 0 Hz.

    Args:
        x: IQ socket, `float32` or `float64`, without DC offset (see
            [`dc_block`][r4dio.frontend.dc_block]).
        alpha: forgetting factor of the moments, in $(0, 1]$.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The corrected IQ signal, same dtype and size.

    Raises:
        ValueError: real input, or `alpha` out of $(0, 1]$.

    Notes:
        Module `IQ_balance_<dtype>_iq`, task `correct`; `y.task.module.gain_error` (ratio of
        the amplitudes of Q and I) and `phase_error` (radians) are the estimated imbalance.
        The coefficients change once per frame; the first frame is corrected with its own
        moments. Not replicable; `reset()` forgets the moments.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> z = np.exp(2j * np.pi * rng.random(20_000))  # a proper signal
        >>> i, q = z.real, 1.2 * (np.cos(0.1) * z.imag + np.sin(0.1) * z.real)  # 1.2, 0.1 rad
        >>> y = r4.iq_balance(r4.array(i + 1j * q))
        >>> m = y.task.module
        >>> print(round(m.gain_error, 1), round(m.phase_error, 1))
        1.2 0.1
        >>> w = y.numpy[0].view(np.complex128)
        >>> print(round(abs(np.mean(w * w)), 3))  # E[y^2]: 0 for a proper signal
        0.0
    """
    if not resolve_iq(x, iq):
        raise ValueError(f"the IQ balance processes IQ samples, the socket '{x.name}' holds a real signal.")
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    mdl = getattr(_cpp, f"IQ_balance_{_float_dtype(x)}_iq")(n_samples(x, True), float(alpha))
    mdl.n_frames = n_frames(x)
    register(mdl.correct)
    return mdl.correct(x)


def squelch(
    x: spu.Socket,
    level: float,
    hysteresis: float = 3.0,
    alpha: float = 1e-2,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """Squelch: lets the signal through only while its power is above a level.

    $$p \\leftarrow p + \\alpha\\,(|x[t]|^2 - p)$$

    The gate opens when $p$ goes above `level` and closes when it goes below
    `level - hysteresis` (in dB), so that it does not flicker on a power close to the level.
    While closed, the output is 0. The power $p$ is also an energy detector.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        level: power that opens the gate, in dB ($10 \\log_{10} p$).
        hysteresis: the gate closes `hysteresis` dB below `level` ($\\geq 0$).
        alpha: forgetting factor of the power, in $(0, 1]$: about $1/\\alpha$ samples.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The gated signal, same dtype, size and real/IQ mode. Its task also has the output
        sockets `open` (1 if the gate is open at the end of the frame, else 0) and `power`
        ($p$ at the end of the frame, in dB), one value per frame.

    Raises:
        ValueError: negative `hysteresis`, `alpha` out of $(0, 1]$, or unknown real/IQ mode.

    Notes:
        Module `Squelch_<dtype>_<iq|real>`, task `gate`. The gate starts closed, with
        $p = 0$. Not replicable; `reset()` closes it.

    Examples:
        >>> z = np.concatenate([np.full(500, 0.01), np.full(500, 1.0)])  # -40 dB, then 0 dB
        >>> y = r4.squelch(r4.array(z), level=-20.0)
        >>> print(y.numpy[0, 499], y.numpy[0, -1], y.task["open"].numpy[0, 0])
        0.0 1.0 1.0
        >>> print(round(float(y.task["power"].numpy[0, 0])))  # dB
        0
    """
    iq = resolve_iq(x, iq)
    if not hysteresis >= 0:
        raise ValueError(f"'hysteresis' has to be >= 0 dB, got {hysteresis}.")
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    open_level = 10.0 ** (level / 10.0)
    close_level = 10.0 ** ((level - hysteresis) / 10.0)
    mdl = build("Squelch", x, iq, n_samples(x, iq), open_level, close_level, float(alpha))
    register(mdl.gate)
    out = mdl.gate(x)
    return out[0] if isinstance(out, tuple) else out
