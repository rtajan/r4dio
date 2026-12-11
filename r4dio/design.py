"""Design of filter coefficients (numpy arrays), for `r4.fir`, `r4.resample` or `r4.convolve`.

The functions compute the coefficients in Python, once, before the sequence is built:
they need only numpy.
"""

from __future__ import annotations

import numpy as np

_WINDOWS = ("hamming", "hann", "blackman", "rectangular", "kaiser")


def _window(name: str, n: int, beta: float) -> np.ndarray:
    if name == "hamming":
        return np.hamming(n)
    if name == "hann":
        return np.hanning(n)
    if name == "blackman":
        return np.blackman(n)
    if name == "rectangular":
        return np.ones(n)
    if name == "kaiser":
        return np.kaiser(n, beta)
    raise ValueError(f"unknown window '{name}', expected one of {', '.join(_WINDOWS)}.")


def lowpass(n_taps: int, cutoff: float, window: str = "hamming", beta: float = 5.0) -> np.ndarray:
    """Coefficients of a linear-phase low-pass FIR filter, by the window method.

    $$h[k] = w[k]\\, 2 f_c\\, \\mathrm{sinc}\\big(2 f_c (k - (L-1)/2)\\big)$$

    scaled so that the gain at the frequency 0 is 1, as `scipy.signal.firwin(n_taps,
    2 * cutoff, window=...)`.

    Args:
        n_taps: number of coefficients $L \\geq 1$; odd for a delay of a whole number of
            samples, $(L-1)/2$.
        cutoff: cutoff frequency $f_c$ in cycles per sample (the frequency divided by the
            sampling rate), $0 < f_c < 0.5$; the gain there is about 1/2 (-6 dB).
        window: `"hamming"`, `"hann"`, `"blackman"`, `"rectangular"` or `"kaiser"`.
        beta: shape of the Kaiser window (more attenuation, wider transition when larger).

    Returns:
        The $L$ coefficients, `float64`.

    Raises:
        ValueError: `n_taps < 1`, cutoff outside $(0, 0.5)$ or unknown window.

    Notes:
        The transition band is about $3.3/L$ cycles per sample wide for Hamming (stopband
        attenuation 53 dB) and $5.5/L$ for Blackman (74 dB); the Kaiser window trades one
        for the other with `beta` (5 gives about 55 dB).

    Examples:
        >>> h = r4.design.lowpass(5, 0.25, window="rectangular")
        >>> print(np.round(h, 4))
        [0.     0.28   0.4399 0.28   0.    ]
    """
    if n_taps < 1:
        raise ValueError("'n_taps' has to be at least 1.")
    if not 0 < cutoff < 0.5:
        raise ValueError(f"'cutoff' is in cycles per sample, in (0, 0.5), got {cutoff}.")
    k = np.arange(n_taps) - (n_taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * k) * _window(window, n_taps, beta)
    return h / h.sum()


def _check_shape(beta: float, sps: int, span: int) -> np.ndarray:
    if not 0 <= beta <= 1:
        raise ValueError(f"the roll-off 'beta' is in [0, 1], got {beta}.")
    if sps < 1 or span < 1 or (sps * span) % 2:
        raise ValueError("'sps' and 'span' have to be positive, with an even product 'sps * span'.")
    return (np.arange(span * sps + 1) - span * sps / 2) / sps  # time in symbols


def rrc(beta: float, sps: int, span: int) -> np.ndarray:
    """Coefficients of a root raised cosine filter (matched filter of linear modulations).

    $$h(t) = \\frac{\\sin(\\pi t (1-\\beta)) + 4 \\beta t \\cos(\\pi t (1+\\beta))}
    {\\pi t \\,(1 - (4 \\beta t)^2)}$$

    with $t$ in symbols, sampled at `sps` samples per symbol over `span` symbols, then
    scaled to unit energy ($\\sum h^2 = 1$), as `rcosdesign(beta, span, sps)` and the RRC
    filters of dvbs2 and qpsk. Two RRC in series make a raised cosine: no interference
    between symbols.

    Args:
        beta: roll-off, in $[0, 1]$: the signal occupies $(1 + \\beta)$ times the symbol
            rate.
        sps: samples per symbol.
        span: length in symbols, `sps * span` even.

    Returns:
        The `span * sps + 1` coefficients, `float64`, symmetric.

    Raises:
        ValueError: `beta` outside $[0, 1]$, or `sps`, `span` not positive or of odd product.

    Notes:
        The delay is `span * sps / 2` samples. The points $t = \\pm 1/(4\\beta)$ use the
        limit of the formula.

    Examples:
        >>> h = r4.design.rrc(0.35, 4, 8)
        >>> print(len(h), round(float(np.sum(h**2)), 6))
        33 1.0
    """
    t = _check_shape(beta, sps, span)
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if ti == 0:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(4 * beta * ti) - 1) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (
                np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h**2))


def rc(beta: float, sps: int, span: int) -> np.ndarray:
    """Coefficients of a raised cosine filter (Nyquist: null every `sps` samples but the center).

    $$h(t) = \\mathrm{sinc}(t) \\frac{\\cos(\\pi \\beta t)}{1 - (2 \\beta t)^2}$$

    with $t$ in symbols, sampled at `sps` samples per symbol over `span` symbols; the center
    coefficient is 1.

    Args:
        beta: roll-off, in $[0, 1]$.
        sps: samples per symbol.
        span: length in symbols, `sps * span` even.

    Returns:
        The `span * sps + 1` coefficients, `float64`, symmetric.

    Raises:
        ValueError: `beta` outside $[0, 1]$, or `sps`, `span` not positive or of odd product.

    Notes:
        The points $t = \\pm 1/(2\\beta)$ use the limit $\\frac{\\pi}{4} \\mathrm{sinc}(1/(2\\beta))$.

    Examples:
        >>> h = r4.design.rc(0.5, 2, 4)
        >>> print(np.round(h, 2))
        [-0.   -0.12  0.    0.6   1.    0.6   0.   -0.12 -0.  ]
    """
    t = _check_shape(beta, sps, span)
    den = 1 - (2 * beta * t) ** 2
    near = np.abs(den) < 1e-9
    h = np.sinc(t) * np.cos(np.pi * beta * t) / np.where(near, 1, den)
    return np.where(near, np.pi / 4 * np.sinc(1 / (2 * beta)) if beta > 0 else 0, h)
