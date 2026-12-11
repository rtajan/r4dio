"""Pulse-position modulation (PPM) of bits: a pulse in the first or the second half of each bit.

The bits are real samples, 0 or 1 (a value above 0.5 is a 1), so that they come from any
`float32` or `float64` socket; the demodulator gives soft values, positive for a 1.
"""

from __future__ import annotations

from typing import Optional

import streampu as spu

from ._factory import build, n_samples, register, resolve_iq


def _check_sps(sps: int) -> None:
    if int(sps) != sps or sps < 2 or sps % 2:
        raise ValueError(f"'sps' has to be an even integer >= 2, got {sps}.")


def ppm_mod(bits: spu.Socket, sps: int) -> spu.Socket:
    """Binary pulse-position modulation: each bit becomes `sps` samples, a pulse in one half.

    | Bit | First `sps/2` samples | Last `sps/2` samples |
    |-----|-----------------------|----------------------|
    | 1   | 1                     | 0                    |
    | 0   | 0                     | 1                    |

    Every bit holds the same energy, and its value is where the energy is, so the
    demodulator needs neither the amplitude nor the phase of the carrier.

    Args:
        bits: real socket of bits, 0 or 1 (above 0.5: 1), `float32` or `float64`.
        sps: samples per bit, even and $\\geq 2$.

    Returns:
        The real socket of the pulses, `n * sps` samples per frame, same dtype.

    Raises:
        ValueError: `sps` odd or below 2, or an IQ socket of bits.

    Notes:
        Module `PPM_mod_<dtype>_real`, task `modulate`. No memory: replicable. For a radio,
        [`to_iq`][r4dio.operation.to_iq] makes it IQ, and a filter shapes the pulses.

    Examples:
        >>> b = r4.array(np.array([1.0, 0.0, 1.0]))
        >>> print(r4.ppm_mod(b, 2).numpy)
        [[1. 0. 0. 1. 1. 0.]]
    """
    _check_sps(sps)
    resolve_iq(bits, False)  # the bits are real: raises for an IQ socket
    mdl = build("PPM_mod", bits, False, n_samples(bits, False), int(sps))
    register(mdl.modulate)
    return mdl.modulate(bits)


def ppm_demod(x: spu.Socket, sps: int, iq: Optional[bool] = None) -> spu.Socket:
    """Binary PPM demodulator: energy of the first half of each bit minus that of the second.

    $$y[m] = \\sum_{t=0}^{L/2-1} |x[mL + t]|^2 - \\sum_{t=L/2}^{L-1} |x[mL + t]|^2$$

    Positive for a 1, negative for a 0 (the soft value; `y > 0` decides). Non-coherent: it
    works on the IQ samples of a radio whatever the phase of the carrier, or on their power.

    Args:
        x: real or IQ socket, `float32` or `float64`, whose frames start on a bit.
        sps: samples per bit $L$, even, dividing the frame.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The real socket of one soft value per bit, `n / sps` values per frame.

    Raises:
        ValueError: `sps` odd, below 2 or not dividing the frame, or unknown real/IQ mode.

    Notes:
        Module `PPM_demod_<dtype>_<iq|real>`, task `demodulate`. No memory: replicable. The
        timing has to be known: [`detect`][r4dio.sync.detect] finds a preamble first.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> bits = rng.integers(0, 2, 200).astype(float)
        >>> p = np.repeat(np.c_[bits, 1 - bits], 4, axis=1).ravel()  # 8 samples per bit
        >>> z = p * np.exp(1j * 2.0) + 0.2 * (rng.standard_normal(p.size) + 1j * rng.standard_normal(p.size))
        >>> y = r4.ppm_demod(r4.array(z), 8)
        >>> print(int(np.sum((y.numpy[0] > 0) != bits)))  # errors
        0
    """
    _check_sps(sps)
    iq = resolve_iq(x, iq)
    n = n_samples(x, iq)
    if n % sps:
        raise ValueError(f"'sps' ({sps}) has to divide the {n} samples of a frame.")
    mdl = build("PPM_demod", x, iq, n, int(sps))
    register(mdl.demodulate)
    return mdl.demodulate(x)
