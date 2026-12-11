"""Fourier transforms of each frame (pocketfft): FFT, inverse FFT, real FFT and its inverse.

Each frame is transformed alone (no memory): the modules are replicable. The normalization
follows numpy (`norm` = "backward", "ortho" or "forward").
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import n_frames, n_samples, register, resolve_iq

_NORMS = (None, "backward", "ortho", "forward")


def _scale(n: int, norm: Optional[str], inverse: bool) -> float:
    if norm not in _NORMS:
        raise ValueError(f"unknown normalization '{norm}', expected 'backward', 'ortho' or 'forward'.")
    if norm == "ortho":
        return 1 / math.sqrt(n)
    if (norm in (None, "backward")) == inverse:
        return 1 / n
    return 1.0


def _float_dtype(x: spu.Socket) -> str:
    dtype = x.dtype.name
    if dtype not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, the socket '{x.name}' is {dtype}.")
    return dtype


def _transform(x: spu.Socket, inverse: bool, norm: Optional[str], iq: Optional[bool]) -> spu.Socket:
    iq = resolve_iq(x, iq)
    n = n_samples(x, iq)
    mdl = getattr(_cpp, f"FFT_{_float_dtype(x)}_{'iq' if iq else 'real'}")(n, inverse, _scale(n, norm, inverse))
    mdl.n_frames = n_frames(x)
    t = mdl.ifft if inverse else mdl.fft
    register(t)
    return t(x)


def fft(x: spu.Socket, norm: Optional[str] = None, iq: Optional[bool] = None) -> spu.Socket:
    """Discrete Fourier transform of each frame, of size the number of samples per frame.

    $$X[k] = s \\sum_{t=0}^{n-1} x[t]\\, e^{-2j\\pi k t / n}$$

    with $s = 1$ by default (`norm="backward"`), $1/\\sqrt{n}$ for `"ortho"` and $1/n$ for
    `"forward"`, as `numpy.fft.fft`. Bin $k$ is the frequency $k f_s / n$; the bins
    $k \\geq n/2$ are the negative frequencies $(k - n) f_s / n$. Any size is supported, the
    fastest being products of 2, 3, 5 and 7.

    Args:
        x: input socket, `float32` or `float64`; a real signal is seen as complex numbers of
            null imaginary part.
        norm: `None` or `"backward"`, `"ortho"`, `"forward"`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        An IQ socket of the same dtype and number of samples.

    Raises:
        ValueError: unknown normalization or real/IQ mode.

    Notes:
        Module `FFT_<dtype>_<iq|real>`, task `fft`, sockets `in` and `out`. Replicable.
        Computed by pocketfft (BSD-3), the FFT library of numpy and scipy.

    Examples:
        >>> x = r4.array(np.array([1, 1j, -1, -1j], dtype=np.complex64))  # e^{j pi t / 2}
        >>> print(r4.fft(x).numpy.view(np.complex64))  # all in bin 1
        [[0.+0.j 4.+0.j 0.+0.j 0.+0.j]]
    """
    return _transform(x, False, norm, iq)


def ifft(x: spu.Socket, norm: Optional[str] = None, iq: Optional[bool] = None) -> spu.Socket:
    """Inverse discrete Fourier transform of each frame.

    $$x[t] = s \\sum_{k=0}^{n-1} X[k]\\, e^{2j\\pi k t / n}$$

    with $s = 1/n$ by default (`norm="backward"`), $1/\\sqrt{n}$ for `"ortho"` and $1$ for
    `"forward"`, as `numpy.fft.ifft`: `ifft(fft(x))` gives `x` back.

    Args:
        x: input socket, `float32` or `float64`, IQ (or real).
        norm: `None` or `"backward"`, `"ortho"`, `"forward"`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        An IQ socket of the same dtype and number of samples.

    Raises:
        ValueError: unknown normalization or real/IQ mode.

    Notes:
        Module `FFT_<dtype>_<iq|real>` with `inverse=True`, task `ifft`, sockets `in` and
        `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64))
        >>> print(r4.ifft(r4.fft(x)).numpy.view(np.complex64))
        [[1.+2.j 3.+4.j 5.+6.j]]
    """
    return _transform(x, True, norm, iq)


def rfft(x: spu.Socket, norm: Optional[str] = None) -> spu.Socket:
    """Fourier transform of each frame of a real signal: the bins of the positive frequencies.

    For $n$ real samples, the spectrum is Hermitian ($X[n-k] = \\overline{X[k]}$): only the
    $n/2 + 1$ first bins (integer division) are computed, about twice as fast as `fft`, as
    `numpy.fft.rfft`.

    Args:
        x: real socket, `float32` or `float64`.
        norm: `None` or `"backward"`, `"ortho"`, `"forward"`, as for [`fft`][r4dio.spectral.fft].

    Returns:
        An IQ socket of $n/2 + 1$ samples per frame, same dtype.

    Raises:
        ValueError: unknown normalization, or `x` known to be IQ.

    Notes:
        Module `RFFT_<dtype>`, task `rfft`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32))  # cos(pi t / 2)
        >>> print(r4.rfft(x).numpy.view(np.complex64))
        [[0.+0.j 2.+0.j 0.+0.j]]
    """
    resolve_iq(x, False)
    n = n_samples(x, False)
    mdl = getattr(_cpp, f"RFFT_{_float_dtype(x)}")(n, _scale(n, norm, False))
    mdl.n_frames = n_frames(x)
    register(mdl.rfft)
    return mdl.rfft(x)


def irfft(x: spu.Socket, n: Optional[int] = None, norm: Optional[str] = None) -> spu.Socket:
    """Inverse of [`rfft`][r4dio.spectral.rfft]: a real signal from the bins of the positive frequencies.

    Args:
        x: IQ socket of $m$ bins per frame, `float32` or `float64`.
        n: number of output samples, $m = n/2 + 1$; by default $2(m - 1)$ (even $n$), as
            `numpy.fft.irfft`.
        norm: `None` or `"backward"`, `"ortho"`, `"forward"`, as for [`ifft`][r4dio.spectral.ifft].

    Returns:
        A real socket of `n` samples per frame, same dtype.

    Raises:
        ValueError: unknown normalization, `x` known to be real, or `n` that does not match
            the number of bins.

    Notes:
        Module `IRFFT_<dtype>`, task `irfft`, sockets `in` and `out`. Replicable. The
        imaginary parts of the bin 0, and of the bin $n/2$ for an even $n$, are ignored.

    Examples:
        >>> x = r4.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        >>> print(r4.irfft(r4.rfft(x)).numpy)
        [[1. 2. 3. 4.]]
    """
    resolve_iq(x, True)
    m = n_samples(x, True)
    if n is None:
        n = 2 * (m - 1)
    if n < 1 or n // 2 + 1 != m:
        raise ValueError(f"{m} bins per frame give n = {2 * (m - 1)} or {2 * m - 1} samples, not {n}.")
    mdl = getattr(_cpp, f"IRFFT_{_float_dtype(x)}")(int(n), _scale(n, norm, True))
    mdl.n_frames = n_frames(x)
    register(mdl.irfft)
    return mdl.irfft(x)


def _window(name, n: int) -> list:
    if isinstance(name, str):
        t = np.arange(n)
        if name in ("hann", "hanning"):
            return list(0.5 - 0.5 * np.cos(2 * np.pi * t / n))  # periodic, as scipy.signal.get_window
        if name in ("rect", "boxcar", "rectangular"):
            return [1.0] * n
        if name == "hamming":
            return list(0.54 - 0.46 * np.cos(2 * np.pi * t / n))
        if name == "blackman":
            return list(0.42 - 0.5 * np.cos(2 * np.pi * t / n) + 0.08 * np.cos(4 * np.pi * t / n))
        raise ValueError(f"unknown window '{name}', expected 'hann', 'hamming', 'blackman', 'rect' or an array.")
    w = np.asarray(name, dtype=float).ravel()
    if w.size != n:
        raise ValueError(f"the window has {w.size} values, 'n_fft' = {n}.")
    return list(w)


def psd(
    x: spu.Socket,
    n_fft: int,
    window="hann",
    alpha: float = 1.0,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """Power spectral density of each frame (Welch's method), averaged from frame to frame.

    A frame of $n$ samples is cut in $S = n / N$ segments of $N$ = `n_fft` samples, each
    multiplied by the window $w$:

    $$P[k] = \\frac{1}{S \\sum_t w[t]^2} \\sum_{s=0}^{S-1} |X_s[k]|^2$$

    the density per unit of normalized frequency ($f_s = 1$), as `scipy.signal.welch`
    without overlap: a white noise of power $\\sigma^2$ gives $P[k] = \\sigma^2$ (IQ). The
    average over the frames is exponential: $\\bar{P} \\leftarrow \\bar{P} + \\alpha (P -
    \\bar{P})$, the first frame setting it.

    Args:
        x: input socket, real or IQ, `float32` or `float64`; $n$ a multiple of $N$.
        n_fft: number $N$ of bins (size of the FFT).
        window: `"hann"` (periodic), `"hamming"`, `"blackman"`, `"rect"`, or an array of
            $N$ values.
        alpha: weight of the new frame in the average, in (0, 1]; 1: each frame alone.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket: for an IQ input, the $N$ bins from $-f_s/2$ to $f_s/2$ (the negative
        frequencies first, as `numpy.fft.fftshift`); for a real input, the $N/2 + 1$ bins
        of the positive frequencies, doubled except at $0$ and $f_s/2$ (one-sided).

    Raises:
        ValueError: frame not a multiple of `n_fft`, unknown window or wrong length, null
            window, `alpha` out of (0, 1].

    Notes:
        Module `PSD_<dtype>_<iq|real>`, task `psd`; `y.task.module.reset()` forgets the
        average. Replicable only if `alpha` = 1. Bin $b$ of an IQ input is the frequency $(b - \\lfloor N/2 \\rfloor) f_s / N$.

    Examples:
        >>> t = np.arange(4096)
        >>> x = r4.array(np.exp(2j * np.pi * 0.125 * t).astype(np.complex64))
        >>> p = r4.psd(x, 64).numpy[0]
        >>> print(len(p), int(np.argmax(p)) - 32, round(float(p.sum() / 64), 3))  # bin 8 = 0.125, power 1
        64 8 1.0
    """
    iq = resolve_iq(x, iq)
    n = n_samples(x, iq)
    if n_fft < 1 or n % n_fft:
        raise ValueError(f"a frame of {n} samples is not a whole number of segments of {n_fft} samples.")
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    w = _window(window, int(n_fft))
    if not any(w):
        raise ValueError("the window is null.")
    mdl = getattr(_cpp, f"PSD_{_float_dtype(x)}_{'iq' if iq else 'real'}")(n, int(n_fft), w, float(alpha))
    mdl.n_frames = n_frames(x)
    register(mdl.psd)
    return mdl.psd(x)
