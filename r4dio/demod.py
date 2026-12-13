"""Demodulators of an IQ signal: FM (with de-emphasis), AM (envelope), FSK and differential phase.

They keep their memory from one frame to the next (the last sample, the filter, the mean
envelope): they are not replicable, and `y.task.module.reset()` clears their memory.
"""

from __future__ import annotations

import math
from typing import Optional

import streampu as spu

from . import _cpp
from ._factory import n_frames, n_samples, register, resolve_iq
from .spectral import _float_dtype


def _iq_module(name: str, x: spu.Socket, iq: Optional[bool], *args):
    if not resolve_iq(x, iq):
        raise ValueError(f"the {name} demodulator processes IQ samples, the socket '{x.name}' holds a real signal.")
    mdl = getattr(_cpp, f"{name}_demod_{_float_dtype(x)}_iq")(n_samples(x, True), *args)
    mdl.n_frames = n_frames(x)
    register(mdl.demodulate)
    return mdl.demodulate(x)


def fm_demod(
    x: spu.Socket,
    deviation: Optional[float] = None,
    fs: Optional[float] = None,
    tau: Optional[float] = None,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """Frequency demodulator (discriminator), with an optional de-emphasis.

    The instantaneous frequency, from the phase difference of two successive samples:

    $$f[t] = \\frac{f_s}{2 \\pi} \\arg\\left(x[t]\\, x^*[t-1]\\right), \\qquad y[t] = f[t] / \\Delta f$$

    then, with `tau`, the one-pole low-pass of time constant $\\tau$ of the broadcast FM
    receivers (de-emphasis), $y[t] \\leftarrow (1 - a)\\, y[t] + a\\, y[t-1]$,
    $a = e^{-1/(f_s \\tau)}$.

    Args:
        x: IQ socket, `float32` or `float64`.
        deviation: frequency deviation $\\Delta f$ (Hz with `fs`, else cycles per sample)
            that gives $\\pm 1$ at the output; by default the output is the frequency itself.
        fs: sampling rate in Hz; by default the frequencies are in cycles per sample.
        tau: time constant of the de-emphasis in seconds (50e-6 in Europe, 75e-6 in
            America), which needs `fs`; by default none.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The real socket of the demodulated signal, same dtype and number of samples.

    Raises:
        ValueError: real input, `deviation`, `fs` or `tau` not positive, or `tau` without `fs`.

    Notes:
        Module `FM_demod_<dtype>_iq`, task `demodulate`. Continuous across frames (the last
        sample and the filter are kept), not replicable; `reset()` clears the memory. The
        output wraps beyond $\\pm f_s / 2$: the deviation has to stay inside the band.

    Examples:
        >>> z = np.exp(2j * np.pi * 0.05 * np.arange(1000))  # tone at 0.05 cycles per sample
        >>> y = r4.fm_demod(r4.array(z))
        >>> print(round(float(y.numpy[0, -1]), 4))
        0.05
        >>> y = r4.fm_demod(r4.array(z), deviation=12e3, fs=240e3)  # 0.05 x 240 kHz = 12 kHz
        >>> print(round(float(y.numpy[0, -1]), 4))
        1.0
    """
    for name, v in (("deviation", deviation), ("fs", fs), ("tau", tau)):
        if v is not None and not v > 0:
            raise ValueError(f"'{name}' has to be positive, got {v}.")
    if tau is not None and fs is None:
        raise ValueError("the de-emphasis 'tau' (seconds) needs the sampling rate 'fs'.")
    gain = (fs or 1.0) / (deviation or 1.0)
    a = math.exp(-1.0 / (fs * tau)) if tau is not None else 0.0
    return _iq_module("FM", x, iq, float(gain), float(a))


def am_demod(x: spu.Socket, alpha: float = 1e-3, iq: Optional[bool] = None) -> spu.Socket:
    """Amplitude demodulator (envelope detector), with the carrier removed.

    $$e[t] = |x[t]|, \\qquad A \\leftarrow A + \\alpha\\,(e[t] - A), \\qquad y[t] = e[t] / A - 1$$

    $A$ follows the amplitude of the carrier over about $1/\\alpha$ samples, so that an AM
    signal $x(t) = A_c (1 + m\\, s(t))\\, e^{j\\phi(t)}$ gives $y \\approx m\\, s(t)$, whatever the
    level of the carrier, its frequency offset or its phase. With `alpha=0`, $y[t] = e[t]$.

    Args:
        x: IQ socket, `float32` or `float64`.
        alpha: forgetting factor of the carrier, in $[0, 1]$; 0: the raw envelope. $1/\\alpha$
            has to be long before the period of the lowest modulating frequency.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The real socket of the demodulated signal, same dtype and number of samples.

    Raises:
        ValueError: real input, or `alpha` out of $[0, 1]$.

    Notes:
        Module `AM_demod_<dtype>_iq`, task `demodulate`; `y.task.module.carrier` is $A$. $A$
        starts at the mean envelope of the first frame. Not replicable when `alpha > 0`;
        `reset()` forgets the carrier.

    Examples:
        >>> t = np.arange(48_000)
        >>> s = np.sin(2 * np.pi * 1e-3 * t)  # modulating tone
        >>> z = 0.2 * (1 + 0.5 * s) * np.exp(2j * np.pi * 0.01 * t)  # 50 % AM, offset carrier
        >>> y = r4.am_demod(r4.array(z), alpha=1e-4)
        >>> print(round(float(np.max(y.numpy[0, -2000:])), 2))  # the modulation index
        0.5
    """
    if not 0 <= alpha <= 1:
        raise ValueError(f"'alpha' has to be in [0, 1], got {alpha}.")
    return _iq_module("AM", x, iq, float(alpha))


def fsk_demod(
    x: spu.Socket, sps: int, deviation: float, fs: Optional[float] = None, iq: Optional[bool] = None
) -> spu.Socket:
    """FSK demodulator: the mean frequency of each symbol, divided by the deviation.

    $$y[m] = \\frac{1}{\\Delta f\\, L} \\sum_{t = mL}^{mL + L - 1} \\frac{f_s}{2 \\pi} \\arg\\left(x[t]\\, x^*[t-1]\\right)$$

    The tones $\\pm \\Delta f$ of a 2-FSK give $\\pm 1$ (the soft bits); those of a M-FSK of
    spacing $2 \\Delta f$ give $\\pm 1, \\pm 3, \\dots$ Non-coherent: it needs neither the
    phase nor the frequency of the carrier, only an offset small before $\\Delta f$.

    Args:
        x: IQ socket, `float32` or `float64`, whose frames start on a symbol.
        sps: number of samples per symbol $L$, dividing the frame.
        deviation: frequency deviation $\\Delta f$ (Hz with `fs`, else cycles per sample).
        fs: sampling rate in Hz; by default the frequencies are in cycles per sample.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The real socket of one value per symbol, `n / sps` values per frame.

    Raises:
        ValueError: real input, `sps` that does not divide the frame, or `deviation` or `fs`
            not positive.

    Notes:
        Module `FSK_demod_<dtype>_iq`, task `demodulate`. The first difference of a symbol
        straddles the previous one. The timing has to be known (a frame aligned on the
        symbols, e.g. after [`detect`][r4dio.sync.detect]). Not replicable (the last sample
        is kept); `reset()` clears it.

    Examples:
        >>> bits = np.array([0, 1, 1, 0, 1])
        >>> f = np.repeat(np.where(bits, 0.05, -0.05), 20)  # 2-FSK, 20 samples per bit
        >>> z = np.exp(2j * np.pi * np.cumsum(f))
        >>> y = r4.fsk_demod(r4.array(z), sps=20, deviation=0.05)
        >>> print(np.round(y.numpy[0], 2))
        [-1.  1.  1. -1.  1.]
    """
    if not sps > 0 or n_samples(x, True) % sps:
        raise ValueError(f"'sps' has to divide the {n_samples(x, True)} samples of a frame, got {sps}.")
    for name, v in (("deviation", deviation), ("fs", fs)):
        if v is not None and not v > 0:
            raise ValueError(f"'{name}' has to be positive, got {v}.")
    return _iq_module("FSK", x, iq, int(sps), float(deviation / (fs or 1.0)))


def diff_demod(
    x: spu.Socket, sps: int, delay: int = 1, offset: Optional[int] = None, iq: Optional[bool] = None
) -> spu.Socket:
    """Differential phase detector: the phase turned over `delay` symbols, once per symbol.

    $$y[k] = \\arg\\left(x[t_k]\\, x^*[t_k - D L]\\right), \\qquad t_k = k L + o$$

    with $L$ = `sps`, $D$ = `delay` and $o$ = `offset`, in radians in $(-\\pi, \\pi]$.
    Non-coherent, like [`fsk_demod`][r4dio.demod.fsk_demod]: it needs neither the phase of
    the carrier nor, if small, its frequency (an offset $\\nu$ adds $2\\pi\\nu D L$). It
    demodulates the signals whose information is in the phase changes:

    - differential PSK (DBPSK, DQPSK): the phase change over one symbol, `delay=1`;
    - CPM such as GMSK or MSK (modulation index $h = 1/2$): each bit turns the phase by
      about $\\pm\\pi/2$. With `delay=1`, the sign of $y$ gives the bit; with `delay=2`,
      $y$ is about $\\pm\\pi$ when two successive bits are equal and 0 otherwise, so
      $|y| < \\pi/2$ gives their exclusive or (it undoes a NRZI coding of the bits) and
      suffers less from the intersymbol interference of a narrow Gaussian filter.

    A low-pass filter of about the symbol rate before it limits the noise (the products of
    two noisy samples suffer from all the noise of the band).

    Args:
        x: IQ socket, `float32` or `float64`, whose frames start on a symbol.
        sps: number of samples per symbol $L$, dividing the frame.
        delay: number of symbols $D \\geq 1$ between the two samples.
        offset: sample $o$ of each symbol at which the phase is read, in $[0, L)$; by
            default $L - 1$, the end of the symbol: right for a phase that turns during
            the symbol (CPM), and where the pulse ends for a PSK whose frames start at
            the beginning of the symbol pulse.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The real socket of one phase per symbol, `n / sps` values per frame.

    Raises:
        ValueError: real input, `sps` that does not divide the frame, `delay` < 1 or
            `offset` out of $[0, L)$.

    Notes:
        Module `Diff_demod_<dtype>_iq`, task `demodulate`. The first $D L$ samples are
        compared with the last ones of the previous frame (1 at the start). The timing has
        to be known (a frame aligned on the symbols, e.g. after
        [`detect`][r4dio.sync.detect]). Not replicable; `reset()` clears the memory.

    Examples:
        >>> bits = np.array([1, 0, 0, 1, 1, 0])
        >>> phase = np.pi * np.cumsum(bits)  # DBPSK: a turn of pi for a 1
        >>> x = np.repeat(np.exp(1j * phase), 4)  # 4 samples per symbol
        >>> y = r4.diff_demod(r4.array(x), sps=4)
        >>> print((np.abs(y.numpy[0]) > np.pi / 2).astype(int))  # the first one against 1
        [1 0 0 1 1 0]
    """
    if not sps > 0 or n_samples(x, True) % sps:
        raise ValueError(f"'sps' has to divide the {n_samples(x, True)} samples of a frame, got {sps}.")
    offset = sps - 1 if offset is None else offset
    if delay < 1 or not 0 <= offset < sps:
        raise ValueError(f"'delay' >= 1 and 'offset' in [0, {sps}) are required, got {delay} and {offset}.")
    return _iq_module("Diff", x, iq, int(sps), int(delay), int(offset))
