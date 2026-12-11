"""Change of sampling rate: decimation, interpolation and rational resampling (polyphase FIR).

The resampler keeps its memory from one frame to the next, as `r4.fir`: it is not
replicable, and `y.task.module.reset()` clears its memory.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import streampu as spu

from . import design
from ._factory import build, n_samples, register, resolve_iq


def default_filter(up: int, down: int) -> np.ndarray:
    """Anti-aliasing filter used by [`resample`][r4dio.multirate.resample] when `h` is not given.

    The one of `scipy.signal.resample_poly`: $20 \\max(u, d) + 1$ coefficients, cutoff
    $0.5 / \\max(u, d)$ cycles per sample (at the rate $u f_s$), Kaiser window of
    $\\beta = 5$, gain `up` (to keep the amplitude after the zeros inserted by the
    interpolation).

    Args:
        up: interpolation factor $u \\geq 1$.
        down: decimation factor $d \\geq 1$.

    Returns:
        The coefficients, `float64`.

    Raises:
        ValueError: `up` or `down` lower than 1.

    Notes:
        The delay of this filter is $10 \\max(u, d)$ samples at the rate $u f_s$, that is
        $10 \\max(u, d) / d$ output samples.

    Examples:
        >>> print(len(r4.multirate.default_filter(2, 3)))
        61
    """
    if up < 1 or down < 1:
        raise ValueError("'up' and 'down' have to be at least 1.")
    g = math.gcd(up, down)
    up, down = up // g, down // g
    m = max(up, down)
    if m == 1:
        return np.ones(1)
    return design.lowpass(20 * m + 1, 0.5 / m, window="kaiser", beta=5.0) * up


def resample(
    x: spu.Socket, up: int, down: int, h: Optional[Sequence[float]] = None, iq: Optional[bool] = None
) -> spu.Socket:
    """Changes the sampling rate by the ratio `up / down`: interpolation, filter, decimation.

    $$y[m] = \\sum_k h[k]\\, u[m d - k], \\qquad u[n] = \\begin{cases} x[n/u] & n \\equiv 0 \\pmod u \\\\ 0 & \\text{else} \\end{cases}$$

    as `scipy.signal.upfirdn(h, x, up, down)`, continuously across frames (a frame of $N$
    samples gives $N u / d$ samples). Only the products that matter are computed
    (polyphase structure): about $L/d$ products per output sample.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        up: interpolation factor $u \\geq 1$.
        down: decimation factor $d \\geq 1$; $N u$ has to be a multiple of $d$.
        h: real coefficients at the rate $u f_s$; by default
            [`default_filter`][r4dio.multirate.default_filter]`(up, down)`.
        iq: real/IQ mode of `x`, optional when known (see `r4.as_iq`).

    Returns:
        The resampled signal, same dtype and real/IQ mode, $N u / d$ samples per frame.

    Raises:
        ValueError: `up` or `down` lower than 1, $N u$ not a multiple of $d$, empty `h`, or
            unknown real/IQ mode.

    Notes:
        Module `Resampler_<dtype>_<iq|real>`, task `resample`, sockets `in` and `out`. Not
        replicable (memory); `y.task.module.reset()` clears the memory. Unlike
        `scipy.signal.resample_poly`, the output is not shifted to remove the delay of the
        filter: a stream cannot see the future.

    Examples:
        >>> x = r4.array(np.array([1.0, 2.0, 3.0]))
        >>> print(r4.resample(x, 2, 1, h=[0.5, 1.0, 0.5]).numpy)  # linear interpolation
        [[0.5 1.  1.5 2.  2.5 3. ]]
    """
    iq = resolve_iq(x, iq)
    if up < 1 or down < 1:
        raise ValueError("'up' and 'down' have to be at least 1.")
    n = n_samples(x, iq)
    if (n * up) % down:
        raise ValueError(f"{n} samples per frame times up = {up} is not a multiple of down = {down}.")
    h = default_filter(up, down) if h is None else np.asarray(h, dtype=np.float64).ravel()
    if h.size == 0:
        raise ValueError("'h' has to contain at least one coefficient.")
    mdl = build("Resampler", x, iq, n, int(up), int(down), h.tolist())
    register(mdl.resample)
    return mdl.resample(x)


def decimate(x: spu.Socket, factor: int, h: Optional[Sequence[float]] = None, iq: Optional[bool] = None) -> spu.Socket:
    """Divides the sampling rate by `factor`, after a low-pass filter (anti-aliasing).

    Same as [`resample`][r4dio.multirate.resample]`(x, 1, factor, h)`: $y[m] = \\sum_k h[k]\\, x[m M - k]$.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        factor: decimation factor $M \\geq 1$, dividing the number of samples per frame.
        h: real coefficients; by default a Kaiser low-pass of cutoff $0.5/M$ cycles per sample.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The decimated signal, $N / M$ samples per frame.

    Raises:
        ValueError: as [`resample`][r4dio.multirate.resample].

    Notes:
        Module `Resampler_<dtype>_<iq|real>` with `up = 1`. Not replicable.

    Examples:
        >>> x = r4.array(np.arange(8.0))
        >>> print(r4.decimate(x, 4, h=[0.25] * 4).numpy)  # mean of the last 4 samples
        [[0.  2.5]]
    """
    return resample(x, 1, factor, h, iq)


def interpolate(x: spu.Socket, factor: int, h: Optional[Sequence[float]] = None, iq: Optional[bool] = None) -> spu.Socket:
    """Multiplies the sampling rate by `factor`: zeros inserted, then a low-pass filter.

    Same as [`resample`][r4dio.multirate.resample]`(x, factor, 1, h)`.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        factor: interpolation factor $L \\geq 1$.
        h: real coefficients at the output rate; by default a Kaiser low-pass of cutoff
            $0.5/L$ cycles per sample and gain $L$. An RRC (`r4.design.rrc`) makes a
            transmit pulse shaping.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The interpolated signal, $N L$ samples per frame.

    Raises:
        ValueError: as [`resample`][r4dio.multirate.resample].

    Notes:
        Module `Resampler_<dtype>_<iq|real>` with `down = 1`. Not replicable.

    Examples:
        >>> x = r4.array(np.array([1.0, -1.0]))
        >>> print(r4.interpolate(x, 3, h=[1.0, 1.0, 1.0]).numpy)  # each sample held 3 times
        [[ 1.  1.  1. -1. -1. -1.]]
    """
    return resample(x, factor, 1, h, iq)


def _cic(x: spu.Socket, factor: int, stages: int, delay: int, interpolate: bool, iq: Optional[bool]) -> spu.Socket:
    iq = resolve_iq(x, iq)
    for name, v in (("factor", factor), ("stages", stages), ("delay", delay)):
        if int(v) != v or v < 1:
            raise ValueError(f"'{name}' has to be an integer >= 1, got {v}.")
    n = n_samples(x, iq)
    if not interpolate and n % factor:
        raise ValueError(f"the decimation factor {factor} has to divide the {n} samples of a frame.")
    mdl = build("CIC", x, iq, n, int(factor), int(stages), int(delay), bool(interpolate))
    register(mdl.filter)
    return mdl.filter(x)


def cic_decimate(x: spu.Socket, factor: int, stages: int = 3, delay: int = 1, iq: Optional[bool] = None) -> spu.Socket:
    """Divides the sampling rate by `factor` with a cascaded integrator-comb (CIC) filter.

    $$H(z) = \\left(\\frac{1}{RM}\\, \\frac{1 - z^{-RM}}{1 - z^{-1}}\\right)^N$$

    the cascade of $N$ moving averages of $RM$ samples, then one sample out of $R$
    ($y[m] = (h * x)[mR]$). Without multiplications in the filter, it suits large factors
    (a first stage after the radio); its passband droops (see
    [`cic_response`][r4dio.multirate.cic_response]), which a short FIR after it can
    compensate.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        factor: decimation factor $R \\geq 1$, dividing the number of samples per frame.
        stages: number of stages $N \\geq 1$: the attenuation of the aliases grows with $N$.
        delay: differential delay $M \\geq 1$ (1 or 2): the zeros of $H$ are at the multiples
            of $1/(RM)$ cycles per sample.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The decimated signal, $N / R$ samples per frame, gain 1 at DC.

    Raises:
        ValueError: a parameter that is not an integer $\\geq 1$, a factor that does not
            divide the frame, or unknown real/IQ mode.

    Notes:
        Module `CIC_<dtype>_<iq|real>`, task `filter`. The integrators and combs of a hardware
        CIC (E. B. Hogenauer, 1981) wrap around in integer arithmetic; with floating-point
        numbers they would drift, so each stage is a moving sum in double precision,
        computed again exactly every $RM$ samples. Continuous across frames, not replicable;
        `reset()` clears the memory.

    Examples:
        >>> x = r4.array(np.ones(64))
        >>> print(r4.cic_decimate(x, 8, stages=2).numpy)  # rises over N R M samples, then 1
        [[0.015625 0.671875 1.       1.       1.       1.       1.       1.      ]]
    """
    return _cic(x, factor, stages, delay, False, iq)


def cic_interpolate(x: spu.Socket, factor: int, stages: int = 3, delay: int = 1, iq: Optional[bool] = None) -> spu.Socket:
    """Multiplies the sampling rate by `factor` with a cascaded integrator-comb (CIC) filter.

    $R - 1$ zeros after each sample, then the filter $H(z)$ of
    [`cic_decimate`][r4dio.multirate.cic_decimate] times $R$ (gain 1 at DC).

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        factor: interpolation factor $R \\geq 1$.
        stages: number of stages $N \\geq 1$.
        delay: differential delay $M \\geq 1$.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The interpolated signal, $N R$ samples per frame.

    Raises:
        ValueError: a parameter that is not an integer $\\geq 1$, or unknown real/IQ mode.

    Notes:
        Module `CIC_<dtype>_<iq|real>`, task `filter`, as `cic_decimate`. With one stage it
        holds each sample $R$ times (zero-order hold); with $N$ stages, a spline of degree
        $N - 1$.

    Examples:
        >>> x = r4.array(np.array([1.0, -1.0]))
        >>> print(r4.cic_interpolate(x, 3, stages=1).numpy)  # each sample held 3 times
        [[ 1.  1.  1. -1. -1. -1.]]
    """
    return _cic(x, factor, stages, delay, True, iq)


def cic_response(f, factor: int, stages: int = 3, delay: int = 1) -> np.ndarray:
    """Magnitude of the frequency response of a CIC filter, normalized to 1 at DC.

    $$|H(f)| = \\left|\\frac{\\sin(\\pi R M f)}{R M \\sin(\\pi f)}\\right|^N$$

    with $f$ in cycles per sample at the high rate (the input of
    [`cic_decimate`][r4dio.multirate.cic_decimate], the output of
    [`cic_interpolate`][r4dio.multirate.cic_interpolate]).

    Args:
        f: frequencies in cycles per sample, a number or an array.
        factor: rate change $R \\geq 1$.
        stages: number of stages $N \\geq 1$.
        delay: differential delay $M \\geq 1$.

    Returns:
        $|H(f)|$, an array of the shape of `f`.

    Raises:
        ValueError: a parameter that is not an integer $\\geq 1$.

    Notes:
        The droop in the passband, $|H(f)|$ for $f < 1/(2R)$, is what a compensation filter
        inverts; the first aliases fall around the zeros at $k/(RM)$.

    Examples:
        >>> print(np.round(r4.multirate.cic_response([0.0, 1 / 16, 1 / 8], 8), 3))
        [1.    0.263 0.   ]
    """
    for name, v in (("factor", factor), ("stages", stages), ("delay", delay)):
        if int(v) != v or v < 1:
            raise ValueError(f"'{name}' has to be an integer >= 1, got {v}.")
    f = np.asarray(f, dtype=float)
    D = factor * delay
    num, den = np.sin(np.pi * D * f), D * np.sin(np.pi * f)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.abs(den) < 1e-15, 1.0, num / np.where(den == 0, 1, den))
    return np.abs(r) ** stages
