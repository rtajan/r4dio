"""Modulators without a constellation: pulse-position modulation (PPM) of bits, a pulse in the
first or the second half of each bit, and continuous-phase frequency-shift keying (CPFSK, GFSK).

The bits of PPM are real samples, 0 or 1 (a value above 0.5 is a 1), so that they come from any
`float32` or `float64` socket; the demodulator gives soft values, positive for a 1. The symbols
of FSK are reals too, $\\pm 1$ (or $\\pm 1, \\pm 3, \\dots$), demodulated by
[`fsk_demod`][r4dio.demod.fsk_demod] or [`diff_demod`][r4dio.demod.diff_demod].
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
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


def fsk_mod(
    x: spu.Socket,
    sps: int,
    deviation: float,
    fs: Optional[float] = None,
    bt: Optional[float] = None,
    span: int = 4,
) -> spu.Socket:
    """Continuous-phase FSK modulator (CPFSK), Gaussian (GFSK) with `bt`.

    Each symbol $a[m]$ holds the frequency $a[m]\\, \\Delta f$ during $L$ = `sps` samples;
    with `bt`, this rectangular frequency goes through a Gaussian filter $g$ first. The phase
    accumulates the frequency, so that it never jumps:

    $$\\varphi[t] = \\varphi[t-1] + 2\\pi\\, \\Delta f\\, (g * f)[t], \\qquad y[t] = e^{j \\varphi[t]}$$

    The symbols $\\pm 1$ give a 2-FSK of tones $\\pm \\Delta f$ and modulation index
    $h = 2 \\Delta f L / f_s$ (MSK for $h = 1/2$); $\\pm 1, \\pm 3, \\dots$ a M-FSK. The Gaussian
    filter of bandwidth-time product $BT$, over `span` symbols, narrows the spectrum
    (GFSK of Bluetooth $BT = 0.5$, GMSK of GSM $BT = 0.3$).

    Args:
        x: real socket of the symbols ($\\pm 1$ for bits: `2 * b - 1`), `float32` or `float64`.
        sps: samples per symbol $L$.
        deviation: frequency deviation $\\Delta f$ (Hz with `fs`, else cycles per sample).
        fs: sampling rate in Hz; by default the frequencies are in cycles per sample.
        bt: bandwidth-time product of the Gaussian filter; `None` for none (CPFSK).
        span: length of the Gaussian filter, in symbols.

    Returns:
        The IQ socket of the modulated signal, `n * sps` samples per frame, same dtype.

    Raises:
        ValueError: `sps` or `span` not a positive integer, `deviation`, `fs` or `bt` not
            positive, or an IQ socket of symbols.

    Notes:
        Module `FSK_mod_<dtype>_real`, task `modulate`. Continuous across frames (the phase
        and the memory of the filter), not replicable; `reset()` starts again from phase 0.
        The Gaussian filter delays the signal by `span * sps / 2` samples.

    Examples:
        >>> bits = np.array([0, 1, 1, 0, 1])
        >>> y = r4.fsk_mod(r4.array((2.0 * bits - 1)), sps=20, deviation=0.05)  # 2-FSK
        >>> print(np.round(r4.fsk_demod(y, sps=20, deviation=0.05).numpy[0], 2))
        [-1.  1.  1. -1.  1.]
    """
    for name, v in (("sps", sps), ("span", span)):
        if int(v) != v or v < 1:
            raise ValueError(f"'{name}' has to be a positive integer, got {v}.")
    for name, v in (("deviation", deviation), ("fs", fs), ("bt", bt)):
        if v is not None and not v > 0:
            raise ValueError(f"'{name}' has to be positive, got {v}.")
    resolve_iq(x, False)  # the symbols are real: raises for an IQ socket
    sps, span = int(sps), int(span)
    if bt is None:
        g = [1.0]
    else:
        t = (np.arange(span * sps + 1) - span * sps / 2) / sps  # in symbols
        g = np.exp(-2 * math.pi**2 * bt**2 * t**2 / math.log(2))
        g = list(g / g.sum())
    mdl = build("FSK_mod", x, False, n_samples(x, False), sps, float(deviation / (fs or 1.0)), g)
    register(mdl.modulate)
    return mdl.modulate(x)
