"""OFDM: modulation and demodulation of the subcarriers, with a cyclic prefix."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import n_frames, n_samples, register, resolve_iq
from .spectral import _float_dtype


def _carriers(n_fft: int, carriers: Optional[Sequence[int]]) -> list:
    """Subcarrier indices in [0, n_fft): negative indices count from the end (as numpy.fft)."""
    if n_fft < 1:
        raise ValueError("'n_fft' has to be positive.")
    if carriers is None:
        return list(range(n_fft))
    ks = [int(k) for k in np.asarray(carriers).ravel()]
    if not ks:
        raise ValueError("at least one subcarrier is needed.")
    out = []
    for k in ks:
        if not -n_fft <= k < n_fft:
            raise ValueError(f"subcarrier {k} out of [-{n_fft}, {n_fft}).")
        out.append(k % n_fft)
    if len(set(out)) != len(out):
        raise ValueError("a subcarrier is given twice.")
    return out


def _check_iq(x: spu.Socket, iq: Optional[bool]) -> None:
    if not resolve_iq(x, iq):
        raise ValueError(f"OFDM processes IQ samples, the socket '{x.name}' holds a real signal.")


def ofdm_mod(
    x: spu.Socket,
    n_fft: int,
    n_cp: int = 0,
    carriers: Optional[Sequence[int]] = None,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """OFDM modulation: places the values of each frame on subcarriers, then inverse FFT and cyclic prefix.

    A frame of $M K$ IQ values (QAM symbols, pilots...) gives $M$ OFDM symbols of
    $N + L$ samples, $K$ being the number of subcarriers, $N$ = `n_fft` and $L$ = `n_cp`.
    Value $k$ of OFDM symbol $m$ goes to the subcarrier `carriers[k]`, the others are null:

    $$s_m[t] = \\frac{1}{\\sqrt{K}} \\sum_{k=0}^{K-1} x[mK + k]\\, e^{2j\\pi c_k t / N}$$

    and the $L$ last samples of $s_m$ are copied in front of it (cyclic prefix). The factor
    $1/\\sqrt{K}$ keeps the power: values of power 1 give samples of power 1. Subcarrier $c$
    is the frequency $c f_s / N$; negative indices are the negative frequencies (as
    `numpy.fft`), e.g. `carriers=range(-100, 101)` around the center.

    Args:
        x: IQ input socket, `float32` or `float64`, $M K$ values per frame.
        n_fft: size $N$ of the FFT.
        n_cp: length $L$ of the cyclic prefix, at most $N$.
        carriers: the subcarriers used, in the order of the values; all by default.
        iq: `True` (the only possible mode); optional when `x` comes from an R4DIO module
            or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        An IQ socket of the same dtype, $M (N + L)$ samples per frame.

    Raises:
        ValueError: real input, subcarrier out of range or given twice, `n_cp` > `n_fft`,
            or a frame that is not a whole number of OFDM symbols.

    Notes:
        Module `OFDM_mod_<dtype>`, task `modulate`, sockets `in` and `out`. No memory:
        replicable. Inverse: [`ofdm_demod`][r4dio.ofdm.ofdm_demod].

    Examples:
        >>> x = r4.array(np.array([1, 1j, -1, -1j], dtype=np.complex64))  # 2 symbols of 2 values
        >>> y = r4.ofdm_mod(x, 4, n_cp=1, carriers=[1, -1])
        >>> print(len(y) // 2, np.round(y.numpy.view(np.complex64).reshape(2, 5) * np.sqrt(2), 3))
        10 [[-1.-1.j  1.+1.j  1.+1.j -1.-1.j -1.-1.j]
         [ 1.+1.j -1.-1.j -1.-1.j  1.+1.j  1.+1.j]]
    """
    _check_iq(x, iq)
    ks = _carriers(n_fft, carriers)
    n = n_samples(x, True)
    if n % len(ks):
        raise ValueError(f"a frame of {n} values is not a whole number of OFDM symbols of {len(ks)} subcarriers.")
    if not 0 <= n_cp <= n_fft:
        raise ValueError(f"'n_cp' has to be in [0, n_fft], got {n_cp}.")
    mdl = getattr(_cpp, f"OFDM_mod_{_float_dtype(x)}")(int(n_fft), int(n_cp), ks, n // len(ks))
    mdl.n_frames = n_frames(x)
    register(mdl.modulate)
    return mdl.modulate(x)


def ofdm_demod(
    x: spu.Socket,
    n_fft: int,
    n_cp: int = 0,
    carriers: Optional[Sequence[int]] = None,
    backoff: int = 0,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """OFDM demodulation: removes the cyclic prefix, FFT, and outputs the values of the subcarriers.

    Inverse of [`ofdm_mod`][r4dio.ofdm.ofdm_mod] with the same `n_fft`, `n_cp` and `carriers`:
    a frame of $M (N + L)$ samples, aligned on the start of an OFDM symbol, gives $M K$
    values. The FFT window of each symbol starts `backoff` samples before the end of the
    cyclic prefix: a margin against a late timing, whose rotation of the subcarriers is
    corrected (the window still lies in the symbol if the channel is shorter than
    $L$ - `backoff`).

    Args:
        x: IQ input socket, `float32` or `float64`, $M (N + L)$ samples per frame.
        n_fft: size $N$ of the FFT.
        n_cp: length $L$ of the cyclic prefix, at most $N$.
        carriers: the subcarriers to output, in this order; all by default.
        backoff: start of the FFT window, in samples before the end of the cyclic prefix,
            at most $L$.
        iq: `True` (the only possible mode); optional as for `ofdm_mod`.

    Returns:
        An IQ socket of the same dtype, $M K$ values per frame.

    Raises:
        ValueError: real input, subcarrier out of range or given twice, `n_cp` > `n_fft`,
            `backoff` > `n_cp`, or a frame that is not a whole number of OFDM symbols.

    Notes:
        Module `OFDM_demod_<dtype>`, task `demodulate`, sockets `in` and `out`. No memory:
        replicable. The frames have to start with an OFDM symbol: see the synchronization.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> qpsk = (rng.choice([-1, 1], 96) + 1j * rng.choice([-1, 1], 96)) / np.sqrt(2)
        >>> x = r4.array(qpsk.astype(np.complex64))  # 2 symbols of 48 subcarriers
        >>> ks = [*range(-24, 0), *range(1, 25)]  # around the center, without DC
        >>> y = r4.ofdm_demod(r4.ofdm_mod(x, 64, 16, ks), 64, 16, ks, backoff=4)
        >>> print(np.allclose(y.numpy.view(np.complex64), x.numpy.view(np.complex64), atol=1e-6))
        True
    """
    _check_iq(x, iq)
    ks = _carriers(n_fft, carriers)
    if not 0 <= n_cp <= n_fft:
        raise ValueError(f"'n_cp' has to be in [0, n_fft], got {n_cp}.")
    if not 0 <= backoff <= n_cp:
        raise ValueError(f"'backoff' has to be in [0, n_cp], got {backoff}.")
    n = n_samples(x, True)
    if n % (n_fft + n_cp):
        raise ValueError(f"a frame of {n} samples is not a whole number of OFDM symbols of {n_fft + n_cp} samples.")
    mdl = getattr(_cpp, f"OFDM_demod_{_float_dtype(x)}")(int(n_fft), int(n_cp), ks, n // (n_fft + n_cp), int(backoff))
    mdl.n_frames = n_frames(x)
    register(mdl.demodulate)
    return mdl.demodulate(x)


def preamble(n_fft: int, n_cp: int = 0, seed: int = 0, dtype=np.complex64) -> np.ndarray:
    """Preamble for [`ofdm_sync`][r4dio.ofdm.ofdm_sync]: an OFDM symbol whose two halves are identical.

    Random QPSK values on the even subcarriers only (the odd ones are null), which makes
    the two halves of the symbol identical; all the band but DC and $N/2$. The power of the
    symbol (without its prefix) is 1, as the symbols of [`ofdm_mod`][r4dio.ofdm.ofdm_mod].

    Args:
        n_fft: size $N$ of the FFT, even.
        n_cp: length of the cyclic prefix put in front.
        seed: seed of the random values.
        dtype: `numpy.complex64` or `numpy.complex128`.

    Returns:
        A numpy array of $N + L$ samples, to place at the start of each frame.

    Raises:
        ValueError: if `n_fft` is not even and at least 8, or `n_cp` > `n_fft`.

    Notes:
        The values of the even subcarriers are also a known reference for a first estimate
        of the channel. As Schmidl and Cox (1997), whose second training symbol (integer
        frequency offset) is not used here.

    Examples:
        >>> p = r4.ofdm.preamble(64, 16)
        >>> print(p.size, np.allclose(p[16:48], p[48:]), round(float(np.mean(np.abs(p[16:]) ** 2)), 3))
        80 True 1.0
    """
    if n_fft < 8 or n_fft % 2:
        raise ValueError("'n_fft' has to be even and at least 8.")
    if not 0 <= n_cp <= n_fft:
        raise ValueError(f"'n_cp' has to be in [0, n_fft], got {n_cp}.")
    rng = np.random.default_rng(seed)
    ks = [k for k in range(-n_fft // 2 + 1, n_fft // 2) if k != 0 and k % 2 == 0]
    X = np.zeros(n_fft, complex)
    X[ks] = (rng.choice([-1, 1], len(ks)) + 1j * rng.choice([-1, 1], len(ks))) / np.sqrt(2)
    s = np.fft.ifft(X) * n_fft / np.sqrt(len(ks))
    return np.r_[s[n_fft - n_cp:], s].astype(dtype)


def ofdm_sync(
    x: spu.Socket,
    n_fft: int,
    n_cp: int = 0,
    threshold: float = 0.0,
    alpha: float = 1.0,
    correct: bool = True,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """Finds the preamble of each frame (Schmidl-Cox): start of the frame and frequency offset.

    Each frame of $n$ samples holds one preamble, an OFDM symbol whose two halves of
    $h = N/2$ samples are identical (see [`preamble`][r4dio.ofdm.preamble]), after its cyclic
    prefix of $L$ samples. The metric

    $$M(d) = \\frac{|P(d)|^2}{E(d)^2}, \\quad P(d) = \\sum_{i<h} r^*[d+i]\\, r[d+i+h], \\quad
    E(d) = \\frac{1}{2} \\sum_{i<2h} |r[d+i]|^2$$

    is at most 1, and near 1 on a plateau of $L + 1$ positions. The $d$ that maximizes the mean of $M$
    over $L + 1$ positions finds the preamble (and is compared to `threshold`); the start is
    then the centre of the plateau ($M$ at least 90 % of its peak) minus $L/2$, which the
    noise moves less. The start may be a few samples off, usually early (inside the cyclic
    prefix), which a `backoff` of [`ofdm_demod`][r4dio.ofdm.ofdm_demod] (e.g. $L/4$) and the
    channel estimation absorb. The frequency offset
    $\\nu = \\arg P / (2 \\pi h)$ (cycles per sample) is measured inside the plateau; it is
    unambiguous for $|\\nu| < 1/N$ (one subcarrier spacing). The output frame holds the $n$
    samples from the start of the preamble, frequency-corrected.

    Args:
        x: IQ input socket, `float32` or `float64`, $n \\geq N + L$ samples per frame.
        n_fft: size $N$ of the FFT, even.
        n_cp: length $L$ of the cyclic prefix.
        threshold: below this mean metric (0 to 1), the frame is skipped: it has no
            preamble. 0: never skipped. Can be changed while the sequence runs, from the
            next frame: `task.module.threshold = 0.6`.
        alpha: smoothing of $\\nu$ from frame to frame, in (0, 1]; 1: no smoothing.
        correct: multiply the output by $e^{-2j\\pi \\nu t}$, $t$ from the start.
        iq: `True` (the only possible mode); optional as for `ofdm_mod`.

    Returns:
        An IQ socket of $n$ samples per frame, one frame late. Its task also has the output
        sockets `nu` (cycles per sample), `metric` (mean metric of the start) and `offset`
        (start in the previous frame, in samples), one real each.

    Raises:
        ValueError: real input, `n_fft` odd, `n_cp` > `n_fft`, frames shorter than the
            preamble, `alpha` out of (0, 1], or a threshold with several frames per
            execution.

    Notes:
        Module `OFDM_sync_<dtype>`, task `synchronize`. The search covers the previous frame
        followed by the current one (memory of one frame); a skipped frame
        (StreamPU's `processing_aborted`) needs one frame per execution, as
        [`detect`][r4dio.sync.detect]. `n_skipped` counts the skipped frames. Not
        replicable.

    Examples:
        >>> rng = np.random.default_rng(1)
        >>> p = r4.ofdm.preamble(64, 16)
        >>> frame = np.r_[p, (rng.normal(size=320) + 1j * rng.normal(size=320)) / np.sqrt(2)]
        >>> t = np.arange(2 * frame.size)
        >>> rx = np.r_[np.zeros(37), np.tile(frame, 2)][: t.size] * np.exp(2j * np.pi * 0.004 * t)
        >>> x = r4.array(rx.astype(np.complex64).reshape(2, -1), n_frames=2)
        >>> y = r4.ofdm_sync(x, 64, 16)
        >>> tsk = y.task
        >>> print(tsk["offset"].numpy[1, 0], round(float(tsk["nu"].numpy[1, 0]), 4))  # start 37: 2 early
        35.0 0.004
    """
    _check_iq(x, iq)
    if n_fft < 2 or n_fft % 2:
        raise ValueError("'n_fft' has to be even and positive.")
    if not 0 <= n_cp <= n_fft:
        raise ValueError(f"'n_cp' has to be in [0, n_fft], got {n_cp}.")
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    n = n_samples(x, True)
    if n < n_fft + n_cp:
        raise ValueError(f"a frame of {n} samples cannot hold the preamble ({n_fft + n_cp} samples).")
    if threshold > 0 and n_frames(x) > 1:
        raise ValueError(
            "a threshold needs one frame per execution: a skipped frame would skip the other frames of the execution."
        )
    cls = getattr(_cpp, f"OFDM_sync_{_float_dtype(x)}")
    mdl = cls(n, int(n_fft), int(n_cp), float(threshold), float(alpha), bool(correct))
    mdl.n_frames = n_frames(x)
    register(mdl.synchronize)
    out = mdl.synchronize(x)
    return out[0] if isinstance(out, tuple) else out


def channel_estimate(
    y: spu.Socket,
    n_fft: int,
    carriers: Sequence[int],
    positions,
    values,
    iq: Optional[bool] = None,
) -> spu.Socket:
    """Estimates the channel of each subcarrier of each OFDM symbol, from pilots.

    A frame of `y` is a grid of $M$ OFDM symbols of $K$ subcarriers, as output by
    [`ofdm_demod`][r4dio.ofdm.ofdm_demod]: value $mK + k$ is subcarrier `carriers[k]` of
    symbol $m$. The pilots are known values at given places of the grid (whole symbols,
    some subcarriers of each symbol, or a scattered pattern). The estimate:

    1. at each pilot, least squares: $H = y / p$;
    2. in each symbol that has pilots, linear interpolation over the frequency of the
       subcarriers (constant beyond the first and the last pilot), after removing the mean
       phase slope of the pilots (a delay, e.g. a small timing error), put back after;
    3. for each subcarrier, linear interpolation over the symbols that have pilots
       (constant before the first and after the last).

    Args:
        y: IQ input socket, $M K$ values per frame.
        n_fft: size of the FFT (the frequency of subcarrier $c$ is $c$, negative indices as
            in [`ofdm_mod`][r4dio.ofdm.ofdm_mod]).
        carriers: the $K$ subcarriers of the grid, in the order of the values.
        positions: boolean array of shape $(M, K)$, `True` at the pilots.
        values: the pilots: an array of shape $(M, K)$ read at `positions`, or a 1-D array
            of the pilots in the order of the grid.
        iq: `True` (the only possible mode); optional as for `ofdm_mod`.

    Returns:
        An IQ socket of $M K$ values per frame: the channel $H$ of each place of the grid.

    Raises:
        ValueError: real input, sizes that do not match, no pilot, or a null pilot.

    Notes:
        Module `Channel_est_<dtype>`, task `estimate`. No memory: replicable. Then
        [`equalize`][r4dio.ofdm.equalize] and [`select`][r4dio.operation.select] (the data
        without the pilots).

    Examples:
        >>> ks = [-2, -1, 1, 2]
        >>> mask = np.array([[True, False, False, True], [False, False, False, False]])
        >>> y = r4.array(np.array([2, 0, 0, 4, 0, 0, 0, 0], dtype=np.complex64))  # pilots of 1
        >>> h = r4.ofdm.channel_estimate(y, 8, ks, mask, np.ones((2, 4)))
        >>> print(h.numpy.view(np.complex64).reshape(2, 4).real)  # symbol 1: as symbol 0
        [[2.  2.5 3.5 4. ]
         [2.  2.5 3.5 4. ]]
    """
    _check_iq(y, iq)
    ks = _carriers(n_fft, carriers)
    K = len(ks)
    n = n_samples(y, True)
    if n % K:
        raise ValueError(f"a frame of {n} values is not a grid of {K} subcarriers.")
    M = n // K
    mask = np.asarray(positions, dtype=bool)
    if mask.shape != (M, K):
        raise ValueError(f"'positions' has to be of shape ({M}, {K}), got {mask.shape}.")
    v = np.asarray(values)
    if v.shape == (M, K):
        v = v[mask]
    elif v.ndim != 1 or v.size != mask.sum():
        raise ValueError(f"'values' has to be of shape ({M}, {K}) or hold the {int(mask.sum())} pilots.")
    if not mask.any() or np.any(v == 0):
        raise ValueError("at least one pilot is needed, and no pilot can be null.")
    freqs = [float(k if k < n_fft / 2 else k - n_fft) for k in ks]
    cls = getattr(_cpp, f"Channel_est_{_float_dtype(y)}")
    mdl = cls(K, M, [int(i) for i in np.flatnonzero(mask)], [complex(c) for c in v], freqs)
    mdl.n_frames = n_frames(y)
    register(mdl.estimate)
    return mdl.estimate(y)


def equalize(y: spu.Socket, h: spu.Socket, noise: float = 0.0) -> spu.Socket:
    """Equalizes each value by the channel: zero forcing, or MMSE given the noise power.

    $$\\hat{x} = \\frac{y\\, \\overline{h}}{|h|^2 + \\sigma^2}$$

    with $\\sigma^2$ = `noise`, the power of the noise relative to values of power 1
    (MMSE); $\\sigma^2 = 0$ is the zero forcing $y / h$ (a null $h$ gives 0).

    $\\sigma^2$ adds to $|h|^2$, so it is measured on the scale of the received signal: on a
    radio link where $|h|^2 \\approx 10^{-3}$, `noise=1e-3` already shrinks the values by
    half. Take the noise power of the received samples (before equalization), or 0 when the
    SNR is high.

    Args:
        y: IQ socket of the received values.
        h: IQ socket of the channel, of the same size (e.g. from
            [`channel_estimate`][r4dio.ofdm.channel_estimate]).
        noise: power $\\sigma^2$ of the noise, positive or null. Can be changed while the
            sequence runs, from the next frame: `task.module.noise = 1e-4`.

    Returns:
        An IQ socket of the same size: the equalized values.

    Raises:
        ValueError: `noise` negative, real sockets, or sizes that differ.
        TypeError: sockets of different dtypes.

    Notes:
        Module `Equalizer_<dtype>`, task `equalize`, sockets `in`, `h` and `out`.
        Replicable.

    Examples:
        >>> y = r4.array(np.array([2j, 1 + 1j], dtype=np.complex64))
        >>> h = r4.array(np.array([1j, 1], dtype=np.complex64))
        >>> print(r4.ofdm.equalize(y, h).numpy.view(np.complex64))
        [[2.+0.j 1.+1.j]]
        >>> print(r4.ofdm.equalize(y, h, noise=1.0).numpy.view(np.complex64))
        [[1. +0.j  0.5+0.5j]]
    """
    _check_iq(y, None)
    _check_iq(h, None)
    if not noise >= 0:
        raise ValueError(f"'noise' has to be positive or null, got {noise}.")
    if y.dtype.name != h.dtype.name:
        raise TypeError(f"both sockets have to be of the same dtype, got {y.dtype.name} and {h.dtype.name}.")
    n = n_samples(y, True)
    if n != n_samples(h, True) or n_frames(y) != n_frames(h):
        raise ValueError("'y' and 'h' have to have the same number of values and frames.")
    mdl = getattr(_cpp, f"Equalizer_{_float_dtype(y)}")(n, float(noise))
    mdl.n_frames = n_frames(y)
    register(mdl.equalize)
    return mdl.equalize(y, h)
