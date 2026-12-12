"""Synchronization: detection of a known sequence, alignment of the frames, symbol timing.

The modules keep a memory from one frame to the next: they are not replicable.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import build, known_iq, n_frames, n_samples, register, resolve_iq


def detect(
    x: spu.Socket,
    preamble: Sequence[complex],
    sps: int = 1,
    threshold: float = 0.0,
    iq: Optional[bool] = None,
    method: str = "ncc",
    n_lags: Optional[int] = None,
) -> spu.Socket:
    r"""Finds a known sequence (preamble) in each frame and outputs the frames aligned on it.

    $$s[d] = \\frac{\\left|\\sum_i \\overline{p[i]}\\, x[d + i\\, s_{ps}]\\right|^2}
    {\\sum_i |x[d + i\\, s_{ps}]|^2 \\sum_i |p[i]|^2} \\in [0, 1]$$

    is computed for every offset $d$ of a frame, over the previous frame followed by the
    current one; the output is the $N$ samples from the best offset, so that each output
    frame starts with the preamble. The score does not depend on the phase or the gain of
    the signal: the detection works before the phase is corrected. The signal has to
    carry one preamble every $N$ samples (frames of a known length).

    A frequency offset $\nu$ turns the preamble by $2\pi\nu L s_{ps}$ over its length and
    lowers this score. `method="dncc"` uses the differential score instead, insensitive to
    the frequency: with $x_d[i] = x[d + i\, s_{ps}]$, the products
    $\Delta x_m[i] = x_d[i]\, \overline{x_d[i - m]}$ and $\Delta p_m[i] = p[i]\, \overline{p[i - m]}$
    only keep the constant phase $2\pi\nu m s_{ps}$, which the modulus removes:

    $$s[d] = \frac{1}{K} \sum_{m=1}^{K} \frac{\left|\sum_i \overline{\Delta p_m[i]}\, \Delta x_m[i]\right|^2}
    {\sum_i |\Delta x_m[i]|^2 \sum_i |\Delta p_m[i]|^2} \in [0, 1]$$

    It costs $K$ times the plain score, and the products of two noisy samples lose about
    3 dB at low SNR: use it when the offset is too large for the plain score
    ($|\nu| L s_{ps} \gtrsim 0.3$).

    Args:
        x: input socket of $N$ samples per frame, real or IQ, `float32` or `float64`.
        preamble: the $L$ known symbols (complex or real).
        sps: samples per symbol of the preamble: it is looked for at $d$, $d + s_{ps}$...
        threshold: smallest best score of a detection; below it, the frame is skipped
            (StreamPU's `processing_aborted`: the next tasks are not executed for this
            frame). 0 by default: never skipped. A threshold needs one frame per
            execution (`n_frames = 1`): StreamPU skips the whole execution, the other
            frames included.
        iq: real/IQ mode of `x`, optional when known.
        method: `"ncc"` (normalized cross-correlation) or `"dncc"` (differential, for a
            frequency offset).
        n_lags: number $K$ of lags of the differential score, $1 \leq K < L$; $L/4$ by
            default (at least 1).

    Returns:
        The aligned frames (socket `out`), one frame late, same dtype, size and mode.

    Raises:
        ValueError: empty or null preamble, preamble longer than a frame, `sps < 1`,
            a threshold with several frames per execution, unknown `method`, `n_lags` out
            of range, or unknown real/IQ mode.

    Notes:
        Module `Detector_<dtype>_<iq|real>`, task `detect`. The other output sockets are
        reached through the task: `score` ($s[d]$ for each $d$), `offset` (best $d$,
        int32), `peak` (best score) and `phase` (phase of the correlation at $d$, in
        radians: the phase of the signal relative to the preamble). Not replicable
        (memory of one frame); `n_skipped` counts the skipped frames.

    Examples:
        >>> p = [1, 1, -1, 1]
        >>> frame = np.array([0, 0, 1, 1, -1, 1, 0.5, 0.5]) * np.exp(1j)  # preamble at 2
        >>> x = r4.array(np.tile(frame, 2).reshape(2, 8).astype(np.complex64), n_frames=2)
        >>> y = r4.detect(x, p)
        >>> t = y.task
        >>> # frame 0 compares with an empty memory; frame 1 finds the preamble of frame 0 at 2
        >>> print(t["offset"].numpy[1], t["peak"].numpy[1], np.round(t["phase"].numpy[1], 3))
        [2] [1.] [1.]
        >>> print(np.round(y.numpy.view(np.complex64)[1] * np.exp(-1j), 3).real)  # aligned
        [ 1.   1.  -1.   1.   0.5  0.5  0.   0. ]

        With a frequency offset of 0.05 cycle per sample, a preamble of 32 symbols turns 1.6
        times over its length: the plain score collapses and misses it (start 40), not the
        differential one:

        >>> rng = np.random.default_rng(0)
        >>> p = np.exp(1j * np.pi / 2 * rng.integers(0, 4, 32))
        >>> f = np.r_[rng.standard_normal(40), p, rng.standard_normal(56)] * np.exp(0.1j * np.pi * np.arange(128))
        >>> x = r4.array(np.tile(f, 2).reshape(2, -1).astype(np.complex64), n_frames=2)
        >>> for m in ("ncc", "dncc"):
        ...     t = r4.detect(x, p, method=m).task
        ...     print(m, t["offset"].numpy[1, 0], round(float(t["peak"].numpy[1, 0]), 2))
        ncc 34 0.14
        dncc 40 1.0
    """
    iq = resolve_iq(x, iq)
    p = np.asarray(preamble, dtype=np.complex128).ravel()
    if p.size == 0 or not np.any(p):
        raise ValueError("the preamble has to contain at least one non-null value.")
    if sps < 1:
        raise ValueError("'sps' has to be at least 1.")
    n = n_samples(x, iq)
    if threshold > 0 and n_frames(x) > 1:
        raise ValueError(
            "a threshold needs one frame per execution: a skipped frame would skip the other frames of the execution."
        )
    if (p.size - 1) * sps + 1 > n:
        raise ValueError(f"the preamble spans {(p.size - 1) * sps + 1} samples, more than a frame ({n}).")
    if method not in ("ncc", "dncc"):
        raise ValueError(f"'method' has to be 'ncc' or 'dncc', got {method!r}.")
    if method == "ncc":
        n_lags = 0
    else:
        n_lags = max(1, p.size // 4) if n_lags is None else int(n_lags)
        if not 1 <= n_lags < p.size:
            raise ValueError(f"'n_lags' has to be in [1, {p.size - 1}], got {n_lags}.")
    mdl = build("Detector", x, iq, n, p.tolist(), int(sps), float(threshold), n_lags)
    register(mdl.detect)
    return mdl.detect(x)[0]


def gardner(
    x: spu.Socket,
    sps: int,
    bandwidth: float = 0.01,
    damping: float = 0.7071,
    detector_gain: float = 2.0,
    n_lead: int = 4,
) -> spu.Socket:
    """Symbol timing recovery: a Gardner loop picks one sample per symbol at the right instant.

    The instants $t_k$ are fractional positions in the input; $y_k = x(t_k)$ and the middle
    sample $x(t_k - T/2)$ are interpolated (piecewise parabolic Farrow interpolator), and
    the Gardner error

    $$e_k = \\mathrm{Re}\\left\\{\\overline{x(t_k - T/2)}\\,(y_{k-1} - y_k)\\right\\}$$

    drives a proportional-integral loop: $t_{k+1} = t_k + s_{ps}(1 + v_k)$,
    $v_k = K_p e_k + K_i \\sum_{j \\le k} e_j$. The loop follows a symbol rate that differs
    from `sps` (clock drift between the transmitter and the receiver).

    The number of symbols per frame varies with the drift, the output size does not: the
    symbols go through a queue, primed with `n_lead` null symbols. When the queue holds
    fewer than $N / s_{ps}$ symbols, the frame is skipped (StreamPU's
    `processing_aborted`) and the symbols wait for the next frame; when the receiver clock
    is faster, the queue grows slowly (`queue_size`).

    Args:
        x: IQ socket of $N$ samples per frame, `float32` or `float64`, after the matched
            filter, with a mean power about 1 (`r4.normalize`, `r4.agc`).
        sps: samples per symbol, at least 2, dividing $N$.
        bandwidth: normalized loop bandwidth $B_n T$: larger follows faster, with more jitter.
        damping: damping factor $\\zeta$ of the loop.
        detector_gain: gain $K_d$ of the Gardner detector, for the computation of
            $K_p$ and $K_i$.
        n_lead: null symbols put in the queue at the start (latency, margin against a
            slower transmitter clock).

    Returns:
        The symbols: IQ socket of $N / s_{ps}$ samples per frame, same dtype.

    Raises:
        ValueError: `x` real, several frames per execution, `sps < 2` or not dividing $N$,
            or loop parameters out of range.

    Notes:
        Module `Gardner_<dtype>`, task `synchronize`, sockets `in` and `out`. One frame per
        execution: a skipped frame skips the whole execution. Not replicable (loop state).
        `period` (estimate of the symbol period in samples, from the integrator), `n_skipped` and `queue_size` tell
        the state of the loop. Gains from $\\theta = B_n T / (\\zeta + 1/(4\\zeta))$,
        $K_p = 4\\zeta\\theta / ((1 + 2\\zeta\\theta + \\theta^2) K_d)$,
        $K_i = 4\\theta^2 / ((1 + 2\\zeta\\theta + \\theta^2) K_d)$.

    Examples:
        >>> sps = 4
        >>> sym = np.tile([1 + 1j, -1 - 1j], 50) / np.sqrt(2)  # 100 symbols
        >>> h = r4.design.rrc(0.35, sps, 8)
        >>> x = r4.interpolate(r4.array(sym.astype(np.complex64)), sps, h)
        >>> y = r4.gardner(r4.normalize(r4.fir(x, h)), sps)
        >>> print(y.numpy.shape)  # 100 symbols per frame
        (1, 200)
    """
    if not resolve_iq(x, None if known_iq(x) is not None else True):
        raise ValueError("the Gardner loop takes an IQ signal.")
    if n_frames(x) > 1:
        raise ValueError(
            "the Gardner loop needs one frame per execution: a skipped frame would skip the other frames."
        )
    dtype = x.dtype.name
    if dtype not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {dtype}.")
    n = n_samples(x, True)
    if sps < 2 or n % sps:
        raise ValueError(f"'sps' has to be at least 2 and divide the {n} samples of a frame.")
    if not 0 < bandwidth < 1 or not damping > 0 or not detector_gain > 0 or n_lead < 0:
        raise ValueError("'bandwidth' is in (0, 1), 'damping' and 'detector_gain' positive, 'n_lead' >= 0.")
    mdl = getattr(_cpp, f"Gardner_{dtype}")(n, int(sps), float(bandwidth), float(damping), float(detector_gain), int(n_lead))
    register(mdl.synchronize)
    return mdl.synchronize(x)


def _iq_float(x: spu.Socket, what: str) -> str:
    if not resolve_iq(x, None if known_iq(x) is not None else True):
        raise ValueError(f"{what} takes an IQ signal.")
    dtype = x.dtype.name
    if dtype not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {dtype}.")
    return dtype


def _carrier(name: str, task: str, x: spu.Socket, *args) -> spu.Socket:
    mdl = getattr(_cpp, f"{name}_{x.dtype.name}")(*args)
    mdl.n_frames = n_frames(x)
    register(getattr(mdl, task))
    return getattr(mdl, task)(x)[0]


def coarse_freq(x: spu.Socket, M: int, n_fft: Optional[int] = None, alpha: float = 1.0) -> spu.Socket:
    """Estimates and removes the frequency offset of an M-PSK signal (the M-th power method).

    $x^M$ removes the modulation of an M-PSK signal ($M = 2$ for BPSK, 4 for QPSK) and
    leaves a tone at $M \\nu$: the peak of its FFT (zero-padded to `n_fft` points, with a
    parabolic interpolation) gives $\\nu$. The estimate is smoothed across frames,
    $\\hat\\nu \\leftarrow (1 - \\alpha)\\hat\\nu + \\alpha \\nu_{frame}$ (the first frame sets
    it), and the signal is shifted by $-\\hat\\nu$ with a continuous phase.

    Args:
        x: IQ socket of $N$ samples per frame, one sample per symbol (after the timing
            recovery), `float32` or `float64`.
        M: order of the PSK, $M \\geq 1$.
        n_fft: size of the FFT, at least $N$; by default the power of 2 at least $4N$.
        alpha: smoothing factor, in $(0, 1]$; 1 uses the estimate of each frame alone.

    Returns:
        The corrected signal (socket `out`), same dtype and size. A phase offset remains,
        known modulo $2\\pi / M$ ([`costas`][r4dio.sync.costas] or
        [`pilot_sync`][r4dio.sync.pilot_sync] remove it).

    Raises:
        ValueError: `x` real, `M < 1`, `n_fft` smaller than a frame or `alpha` out of range.

    Notes:
        Module `Freq_power_<dtype>`, task `correct`; socket `nu`: estimate (cycles per
        sample) after each frame. The range is $|\\nu| < 1/(2M)$ cycles per symbol. Not
        replicable (smoothing and phase); `reset()` forgets the estimate.

    Examples:
        >>> sym = np.exp(1j * np.pi / 2 * np.random.default_rng(0).integers(0, 4, 256))
        >>> x = r4.array((sym * np.exp(2j * np.pi * 0.01 * np.arange(256))).astype(np.complex64))
        >>> y = r4.coarse_freq(x, 4)
        >>> print(np.round(y.task["nu"].numpy, 6))
        [[0.01]]
    """
    _iq_float(x, "coarse_freq")
    n = n_samples(x, True)
    if n_fft is None:
        n_fft = 1 << int(np.ceil(np.log2(4 * n)))
    if M < 1 or n_fft < n or not 0 < alpha <= 1:
        raise ValueError("'M' >= 1, 'n_fft' at least the size of a frame and 'alpha' in (0, 1] are required.")
    return _carrier("Freq_power", "correct", x, n, int(M), int(n_fft), float(alpha))


def pilot_sync(
    x: spu.Socket,
    pilots: Sequence[complex],
    positions: Sequence[int],
    n_lags: Optional[int] = None,
    alpha: float = 1.0,
    method: str = "lr",
    n_fft: Optional[int] = None,
) -> spu.Socket:
    r"""Estimates and removes the frequency and the phase from known pilots.

    Each frame, aligned (for example by [`detect`][r4dio.sync.detect]), holds the $L$ pilots
    $p$ at each of the `positions` $q_b$. $z_b[k] = x[q_b + k]\,\overline{p[k]}$ removes
    the modulation, and leaves a tone at the frequency $\nu$ to estimate. With the
    autocorrelations

    $$R(m) = \frac{1}{L - m} \sum_b \sum_{k=m}^{L-1} z_b[k]\, \overline{z_b[k-m]}, \quad R(0) = 1,$$

    `method` chooses the estimator of $\nu$ (data-aided, with $K$ = `n_lags`):

    | `method` | Estimator | Range of $\nu$ |
    |----------|-----------|-----------------|
    | `"lr"` | Luise and Reggiannini: $\hat\nu = \frac{\arg \sum_{m=1}^{K} R(m)}{\pi (K + 1)}$ | $\lvert\nu\rvert < 1/(K + 1)$ |
    | `"mm"` | Mengali and Morelli: $\hat\nu = \frac{1}{2\pi} \sum_{m=1}^{K} w(m) \arg\left(R(m)\overline{R(m-1)}\right)$ | $\lvert\nu\rvert < 1/2$ |
    | `"rb"` | Rife and Boorstyn: peak of the periodogram of the pilots in place | $\lvert\nu\rvert < 1/2$ |

    with $w(m) = 3\frac{(L-m)(L-m+1) - K(L-K)}{K(4K^2 - 6KL + 3L^2 - 1)}$. LR and MM
    reach the Cramér-Rao bound with $K = L/2$; MM keeps it over the whole range, LR only for
    small offsets. RB is the maximum likelihood estimator, for the cost of an FFT; with
    blocks far apart, its periodogram has fringes $1/\Delta q$ apart, and at low SNR the
    peak may land on the wrong one: prefer one contiguous block. The estimate is smoothed across frames by
    `alpha`; then the phase at the start of the frame
    $\hat\varphi = \arg \sum_b \sum_k z_b[k]\, e^{-2j\pi\hat\nu (q_b + k)}$, and the
    output is $x[n]\, e^{-j(2\pi\hat\nu n + \hat\varphi)}$: the pilots come out as sent.

    Args:
        x: IQ socket of $N$ samples per frame, one sample per symbol, `float32` or `float64`.
        pilots: the $L \geq 2$ known symbols of a pilot block.
        positions: start of each pilot block in the frame.
        n_lags: number $K$ of autocorrelation lags (LR and MM), $1 \leq K < L$; $L/2$ by
            default (the best accuracy).
        alpha: smoothing factor of the frequency, in $(0, 1]$.
        method: `"lr"`, `"mm"` or `"rb"`.
        n_fft: size of the FFT of RB, at least the span of the pilots (from the start of
            the first block to the end of the last); 4 times the span, rounded up to a power
            of 2, by default.

    Returns:
        The corrected signal (socket `out`), same dtype and size.

    Raises:
        ValueError: `x` real, empty pilots or positions, a block past the end of a frame,
            `n_lags`, `alpha`, `method` or `n_fft` out of range.

    Notes:
        Module `Pilots_<dtype>`, task `correct`; sockets `nu` (cycles per sample) and
        `phase` (radians) after each frame. Not replicable (smoothing).

    Examples:
        >>> p = np.exp(1j * np.pi / 2 * np.arange(8))  # pilots
        >>> f = np.r_[p, np.ones(24)] * np.exp(2j * np.pi * 0.02 * np.arange(32) + 0.5j)
        >>> y = r4.pilot_sync(r4.array(f.astype(np.complex64)), p, [0])
        >>> t = y.task
        >>> print(np.round(t["nu"].numpy, 4), np.round(t["phase"].numpy, 4))
        [[0.02]] [[0.5]]
        >>> print(np.round(y.numpy.view(np.complex64)[0, 8:11], 4) + 0)  # + 0: no -0.0 printed
        [1.+0.j 1.+0.j 1.+0.j]

        An offset of 0.3 cycle per sample is out of the range of LR with $K = 4$, not of MM:

        >>> f = np.r_[p, np.ones(24)] * np.exp(2j * np.pi * 0.3 * np.arange(32))
        >>> for m in ("lr", "mm", "rb"):
        ...     y = r4.pilot_sync(r4.array(f.astype(np.complex64)), p, [0], method=m)
        ...     print(m, np.round(y.task["nu"].numpy[0, 0], 3))
        lr 0.1
        mm 0.3
        rb 0.3
    """
    _iq_float(x, "pilot_sync")
    n = n_samples(x, True)
    p = np.asarray(pilots, dtype=np.complex128).ravel()
    q = [int(v) for v in np.asarray(positions).ravel()]
    if n_lags is None:
        n_lags = max(1, p.size // 2)
    if p.size < 2 or not q or not 1 <= n_lags < p.size or not 0 < alpha <= 1:
        raise ValueError("at least 2 pilots and one position, 1 <= 'n_lags' < number of pilots, 'alpha' in (0, 1].")
    if min(q) < 0 or max(q) + p.size > n:
        raise ValueError(f"a pilot block of {p.size} symbols does not fit in the frame of {n} samples.")
    methods = {"lr": 0, "mm": 1, "rb": 2}
    if method not in methods:
        raise ValueError(f"'method' has to be 'lr', 'mm' or 'rb', got {method!r}.")
    span = max(q) + p.size - min(q)
    if n_fft is None:
        n_fft = 1 << int(np.ceil(np.log2(4 * span))) if method == "rb" else 0
    elif n_fft < span:
        raise ValueError(f"'n_fft' has to cover the {span} samples of the pilots, got {n_fft}.")
    return _carrier("Pilots", "correct", x, n, p.tolist(), q, int(n_lags), float(alpha), methods[method], int(n_fft))


def costas(
    x: spu.Socket, M: int, offset: float = 0.0, bandwidth: float = 0.01, damping: float = 0.7071
) -> spu.Socket:
    """Phase loop of an M-PSK signal: removes the phase and a small residual frequency.

    The constellation has the points $e^{j(\\varphi_0 + 2\\pi k / M)}$. Sample by sample,
    $y = x\\, e^{-j\\theta}$, the error $e = \\arg(y^M e^{-jM\\varphi_0}) / M$ (the phase of
    $y$ to the nearest point of the constellation) drives a second order loop:
    $\\omega \\leftarrow \\omega + K_i e$, $\\theta \\leftarrow \\theta + K_p e + \\omega$.
    $M = 2$ is the Costas loop of BPSK.

    Args:
        x: IQ socket, one sample per symbol, `float32` or `float64`.
        M: order of the PSK, $M \\geq 1$.
        offset: phase $\\varphi_0$ of the constellation, in radians: 0 for BPSK $\\pm 1$,
            $\\pi/4$ for the QPSK $(\\pm 1 \\pm j)/\\sqrt 2$.
        bandwidth: normalized loop bandwidth $B_n T$, in $(0, 1)$.
        damping: damping factor $\\zeta$.

    Returns:
        The corrected symbols, same dtype and size. The phase is known modulo $2\\pi/M$:
        a known sequence ([`detect`][r4dio.sync.detect], [`pilot_sync`][r4dio.sync.pilot_sync])
        or a differential coding removes the ambiguity.

    Raises:
        ValueError: `x` real, `M < 1`, `bandwidth` or `damping` out of range.

    Notes:
        Module `Costas_<dtype>`, task `track`, sockets `in` and `out`. Not replicable (loop
        state); `phase` and `nu` (residual frequency, cycles per sample) are readable
        while it runs. Gains as [`gardner`][r4dio.sync.gardner], with $K_d = 1$.

    Examples:
        >>> sym = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.random.default_rng(0).integers(0, 4, 2000)))
        >>> y = r4.costas(r4.array((sym * np.exp(0.3j)).astype(np.complex64)), 4, offset=np.pi / 4)
        >>> print(round(y.task.module.phase, 3))
        0.3
    """
    _iq_float(x, "costas")
    if M < 1 or not 0 < bandwidth < 1 or not damping > 0:
        raise ValueError("'M' >= 1, 'bandwidth' in (0, 1) and 'damping' > 0 are required.")
    mdl = getattr(_cpp, f"Costas_{x.dtype.name}")(
        n_samples(x, True), int(M), float(bandwidth), float(damping), float(offset)
    )
    mdl.n_frames = n_frames(x)
    register(mdl.track)
    return mdl.track(x)
