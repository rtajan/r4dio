"""Synchronization: detection of a known sequence, alignment of the frames, symbol timing.

The modules keep a memory from one frame to the next: they are not replicable.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import build, known_iq, n_frames, n_samples, register, resolve_iq


def _known_fields(preamble) -> tuple[np.ndarray, list[int], list[int]]:
    """Known symbols, their positions (in symbols) and their fields: from one preamble, or from
    a list of (position, symbols) pairs."""
    items = list(preamble) if not isinstance(preamble, np.ndarray) else None
    is_fields = (
        items is not None
        and len(items) > 0
        and all(isinstance(f, (tuple, list)) and len(f) == 2 and np.ndim(f[1]) == 1 for f in items)
        and all(isinstance(f[0], (int, np.integer)) for f in items)
    )
    if not is_fields:
        p = np.asarray(preamble, dtype=np.complex128).ravel()
        return p, list(range(p.size)), [0] * p.size
    syms, pos, fields = [], [], []
    for f, (start, values) in enumerate(items):
        v = np.asarray(values, dtype=np.complex128).ravel()
        if start < 0 or v.size == 0:
            raise ValueError("a known field is (position >= 0, non-empty symbols).")
        syms.append(v)
        pos += list(range(int(start), int(start) + v.size))
        fields += [f] * v.size
    if len(set(pos)) != len(pos):
        raise ValueError("the known fields overlap.")
    return np.concatenate(syms), pos, fields


def detect(
    x: spu.Socket,
    preamble: Sequence,
    sps: int = 1,
    threshold: float = 0.0,
    iq: Optional[bool] = None,
    method: str = "ncc",
    n_lags: Optional[int] = None,
    nu_max: float = 0.05,
    n_nu: int = 128,
    correct: bool = True,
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

    The known symbols can also be spread over the frame, in several fields (a preamble,
    blocks of pilots, a postamble): `preamble=[(0, pre), (40, pilots), (200, post)]`, each
    field given by its position in symbols and its symbols. The plain score then sums over
    all of them (and the differential one over the lags inside each field). Two more methods
    use fields far apart, which a frequency offset makes turn one from the other:

    - `method="chiani"` combines the fields without their phase, with $c_f$ the correlation
      of field $f$ (the sum above restricted to it): $s[d] = \left(\sum_f |c_f|\right)^2 /
      \left(\sum_i |x_d[i]|^2 \sum_i |p[i]|^2\right)$. Each field must stay short enough
      for the plain score, $|\nu| L_f s_{ps} \lesssim 0.3$.
    - `method="jda"` searches the offset and the frequency together: the plain score of the
      symbols turned by $e^{2j\pi\nu\, \mathrm{pos}_i}$, maximized over a grid of `n_nu`
      frequencies of $[-\nu_{max}, \nu_{max})$. It costs `n_nu` times the plain score, keeps
      its gain over all the fields, and gives the frequency (socket `nu`); with `correct`,
      the output frames are corrected by it.

    Args:
        x: input socket of $N$ samples per frame, real or IQ, `float32` or `float64`.
        preamble: the $L$ known symbols (complex or real), or a list of known fields
            `(position, symbols)`, the position in symbols from the start of the frame.
        sps: samples per symbol of the preamble: it is looked for at $d$, $d + s_{ps}$...
        threshold: smallest best score of a detection; below it, the frame is skipped
            (StreamPU's `processing_aborted`: the next tasks are not executed for this
            frame). 0 by default: never skipped. A threshold needs one frame per
            execution (`n_frames = 1`): StreamPU skips the whole execution, the other
            frames included.
        iq: real/IQ mode of `x`, optional when known.
        method: `"ncc"` (normalized cross-correlation), `"dncc"` (differential, for a
            frequency offset), `"chiani"` (fields combined without their phase) or `"jda"`
            (joint search of the offset and of the frequency, IQ only).
        n_lags: number $K$ of lags of the differential score, $1 \leq K < L$ (the length of
            the longest field); $L/4$ by default (at least 1).
        nu_max: `"jda"`: largest frequency searched, in cycles per sample, in (0, 0.5].
        n_nu: `"jda"`: number of frequencies of the grid; its step $2\nu_{max}/n_\nu$ has to
            be small before $1/\mathrm{span}$ (span of the known symbols, in samples).
        correct: `"jda"`: correct the output frames by the frequency found.

    Returns:
        The aligned frames (socket `out`), one frame late, same dtype, size and mode.

    Raises:
        ValueError: empty or null preamble, preamble longer than a frame, overlapping
            fields, `sps < 1`, a threshold with several frames per execution, unknown
            `method`, `n_lags` out of range, `"jda"` on a real signal or with `nu_max`,
            `n_nu` out of range, or unknown real/IQ mode.

    Notes:
        Module `Detector_<dtype>_<iq|real>`, task `detect`. The other output sockets are
        reached through the task: `score` ($s[d]$ for each $d$), `offset` (best $d$,
        int32), `peak` (best score), `phase` (phase of the correlation at $d$, in
        radians: the phase of the signal relative to the preamble; of the first field
        for `"chiani"`) and `nu` (frequency found by `"jda"`, in cycles per sample; 0
        otherwise). Not replicable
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

        A preamble and a postamble 100 symbols apart, with a frequency offset of 0.0123:
        the phase turns by 7.7 radians from one to the other. The plain score loses half of
        its peak, Chiani keeps most of it, and JDA all of it and finds the frequency:

        >>> pre, post = np.exp(1j * np.pi / 2 * rng.integers(0, 4, (2, 16)))
        >>> f = rng.standard_normal(160) * (1 + 0j)
        >>> f[30:46], f[130:146] = pre, post
        >>> f = f * np.exp(2j * np.pi * 0.0123 * np.arange(160))
        >>> x = r4.array(np.tile(f, 2).reshape(2, -1).astype(np.complex64), n_frames=2)
        >>> for m in ("ncc", "chiani", "jda"):
        ...     t = r4.detect(x, [(0, pre), (100, post)], method=m, n_nu=64).task
        ...     print(m, t["offset"].numpy[1, 0], round(float(t["peak"].numpy[1, 0]), 2), t["nu"].numpy[1, 0])
        ncc 30 0.49 0.0
        chiani 30 0.88 0.0
        jda 30 1.0 0.0125
    """
    iq = resolve_iq(x, iq)
    p, pos, fields = _known_fields(preamble)
    if p.size == 0 or not np.any(p):
        raise ValueError("the preamble has to contain at least one non-null value.")
    if sps < 1:
        raise ValueError("'sps' has to be at least 1.")
    n = n_samples(x, iq)
    if threshold > 0 and n_frames(x) > 1:
        raise ValueError(
            "a threshold needs one frame per execution: a skipped frame would skip the other frames of the execution."
        )
    span = max(pos) * sps + 1
    if span > n:
        raise ValueError(f"the preamble spans {span} samples, more than a frame ({n}).")
    methods = {"ncc": 0, "dncc": 0, "chiani": 1, "jda": 2}
    if method not in methods:
        raise ValueError(f"'method' has to be 'ncc', 'dncc', 'chiani' or 'jda', got {method!r}.")
    if method == "dncc":
        longest = max(fields.count(f) for f in set(fields))
        n_lags = max(1, longest // 4) if n_lags is None else int(n_lags)
        if not 1 <= n_lags < longest:
            raise ValueError(f"'n_lags' has to be in [1, {longest - 1}], got {n_lags}.")
    else:
        n_lags = 0
    if method == "jda":
        if not iq:
            raise ValueError("method='jda' searches a frequency: it needs an IQ signal.")
        if not 0 < nu_max <= 0.5 or int(n_nu) < 1:
            raise ValueError(f"'nu_max' has to be in (0, 0.5] and 'n_nu' at least 1, got {nu_max} and {n_nu}.")
    mdl = build(
        "Detector", x, iq, n, p.tolist(), pos, fields, int(sps), float(threshold), n_lags, methods[method],
        float(nu_max), int(n_nu), bool(correct),
    )
    register(mdl.detect)
    return mdl.detect(x)[0]


def gardner(
    x: spu.Socket,
    sps: int,
    bandwidth: float = 0.01,
    damping: float = 0.7071,
    detector_gain: float = 2.0,
    n_lead: int = 4,
    hold: int = 1,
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

    Each interpolation waits for the loop to place the previous symbol: this chain bounds
    the speed. With `hold` $= H > 1$, the loop places $H$ symbols at once, at the period of
    its integrator (without the jitter of the proportional term),
    $t_{k+j} = t_k + j\\,s_{ps}(1 + K_i \\sum_{i<k} e_i)$: their interpolations run without
    waiting; then the loop runs on their errors, and the next block starts where the loop
    would have placed it, $t_{k+H} = t_k + s_{ps} \\sum_{j<H} (1 + v_{k+j})$ (from the idea of
    the Gardner `ultra_osf2` of dvbs2, which holds the interpolation for a block of samples).
    On QPSK at 20 dB with 0.05 % of clock drift, one core:

    | `hold` | 1 | 4 | 8 | 16 |
    |--------|---|---|---|----|
    | symbols per second | 50-55 M | 120-140 M | 160-190 M | 190-230 M |
    | EVM | -20.7 dB | -20.7 dB | -20.7 dB | -20.7 dB |

    With 0.2 % of drift at 30 dB, the EVM moves by less than 0.15 dB up to $H = 16$.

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
        hold: number $H$ of symbols placed at once, in $[1, 64]$: 1 is the exact loop;
            8 is about 3 times faster.

    Returns:
        The symbols: IQ socket of $N / s_{ps}$ samples per frame, same dtype.

    Raises:
        ValueError: `x` real, several frames per execution, `sps < 2` or not dividing $N$,
            or loop parameters out of range.

    Notes:
        Module `Gardner_<dtype>`, task `synchronize`, sockets `in` and `out`. One frame per
        execution: a skipped frame skips the whole execution. Not replicable (loop state).
        `period` (estimate of the symbol period in samples, from the integrator), `n_skipped` and `queue_size` tell
        the state of the loop; `hold` can be changed between executions. Gains from $\\theta = B_n T / (\\zeta + 1/(4\\zeta))$,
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
    if not 1 <= hold <= 64:
        raise ValueError(f"'hold' has to be in [1, 64], got {hold}.")
    mdl = getattr(_cpp, f"Gardner_{dtype}")(n, int(sps), float(bandwidth), float(damping), float(detector_gain), int(n_lead))
    mdl.hold = int(hold)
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
    pilots: Sequence,
    positions: Optional[Sequence[int]] = None,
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
    | `"fine"` | phase turned from the first block to the last: $\hat\nu = \frac{\arg\left(c_{last}\overline{c_{first}}\right)}{2\pi D}$ | $\lvert\nu\rvert < 1/(2D)$ |
    | `"phase"` | none: $\hat\nu = 0$, only the phase | |

    with $w(m) = 3\frac{(L-m)(L-m+1) - K(L-K)}{K(4K^2 - 6KL + 3L^2 - 1)}$. LR and MM
    reach the Cramér-Rao bound with $K = L/2$; MM keeps it over the whole range, LR only for
    small offsets. RB is the maximum likelihood estimator, for the cost of an FFT; with
    blocks far apart, its periodogram has fringes $1/\Delta q$ apart, and at low SNR the
    peak may land on the wrong one: prefer one contiguous block. `"fine"`, with
    $c_b = \sum_k z_b[k]$ and $D$ the distance between the centres of the first and of the
    last blocks, is the most accurate when they are far apart, for small residual offsets
    (after a coarse estimate, or `detect(method="jda")`). The estimate is smoothed across frames by
    `alpha`; then the phase at the start of the frame
    $\hat\varphi = \arg \sum_b \sum_k z_b[k]\, e^{-2j\pi\hat\nu (q_b + k)}$, and the
    output is $x[n]\, e^{-j(2\pi\hat\nu n + \hat\varphi)}$: the pilots come out as sent.

    Args:
        x: IQ socket of $N$ samples per frame, one sample per symbol, `float32` or `float64`.
        pilots: the $L \geq 2$ known symbols of a pilot block, repeated at each of the
            `positions`; or, without `positions`, a list of known fields `(position, symbols)`
            of their own (a preamble, pilots, a postamble). With fields of different
            lengths, the autocorrelations of LR and MM average the products of each lag over
            the blocks long enough, and $L$ of MM is the longest block.
        positions: start of each pilot block in the frame.
        n_lags: number $K$ of autocorrelation lags (LR and MM), $1 \leq K < L$; $L/2$ by
            default (the best accuracy).
        alpha: smoothing factor of the frequency, in $(0, 1]$.
        method: `"lr"`, `"mm"`, `"rb"`, `"fine"` (two blocks at least) or `"phase"`.
        n_fft: size of the FFT of RB, at least the span of the pilots (from the start of
            the first block to the end of the last); 4 times the span, rounded up to a power
            of 2, by default.

    Returns:
        The corrected signal (socket `out`), same dtype and size.

    Raises:
        ValueError: `x` real, empty pilots or positions, `pilots` not a list of fields
            without `positions`, a block past the end of a frame, `n_lags`, `alpha`,
            `method` or `n_fft` out of range, `"fine"` with one block.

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

        A preamble and a postamble 100 symbols apart, as fields, and a small offset:

        >>> pre, post = np.exp(1j * np.pi / 2 * np.arange(8)), np.exp(-1j * np.pi / 2 * np.arange(8))
        >>> f = np.r_[pre, np.ones(92), post] * np.exp(2j * np.pi * 0.001 * np.arange(108) + 0.5j)
        >>> y = r4.pilot_sync(r4.array(f.astype(np.complex64)), [(0, pre), (100, post)], method="fine")
        >>> print(np.round(y.task["nu"].numpy[0, 0], 5), np.round(y.task["phase"].numpy[0, 0], 4))
        0.001 0.5
    """
    _iq_float(x, "pilot_sync")
    n = n_samples(x, True)
    if positions is None:  # known fields (position, symbols)
        try:
            q = [int(f[0]) for f in pilots]
            blocks = [np.asarray(f[1], dtype=np.complex128).ravel() for f in pilots]
        except (TypeError, IndexError, ValueError):
            raise ValueError("without 'positions', 'pilots' is a list of fields (position, symbols).") from None
    else:
        p = np.asarray(pilots, dtype=np.complex128).ravel()
        q = [int(v) for v in np.asarray(positions).ravel()]
        blocks = [p] * len(q)
    methods = {"lr": 0, "mm": 1, "rb": 2, "phase": 3, "fine": 4}
    if method not in methods:
        raise ValueError(f"'method' has to be 'lr', 'mm', 'rb', 'phase' or 'fine', got {method!r}.")
    longest = max((b.size for b in blocks), default=0)
    if n_lags is None:
        n_lags = max(1, longest // 2)
    if not q or any(b.size == 0 for b in blocks) or not 0 < alpha <= 1:
        raise ValueError("at least one block of pilots, none empty, and 'alpha' in (0, 1].")
    if method in ("lr", "mm") and (longest < 2 or not 1 <= n_lags < longest):
        raise ValueError("at least 2 pilots, and 1 <= 'n_lags' < number of pilots (of the longest block).")
    if method == "fine" and len(q) < 2:
        raise ValueError("method='fine' needs two blocks at least (the first and the last).")
    for start, b in zip(q, blocks):
        if start < 0 or start + b.size > n:
            raise ValueError(f"a pilot block of {b.size} symbols at {start} does not fit in the frame of {n} samples.")
    span = max(s + b.size for s, b in zip(q, blocks)) - min(q)
    if n_fft is None:
        n_fft = 1 << int(np.ceil(np.log2(4 * span))) if method == "rb" else 0
    elif n_fft < span:
        raise ValueError(f"'n_fft' has to cover the {span} samples of the pilots, got {n_fft}.")
    if positions is not None:  # the same pilots everywhere
        args = (blocks[0].tolist(), q)
    else:
        args = ([b.tolist() for b in blocks], q)
    return _carrier("Pilots", "correct", x, n, *args, int(n_lags), float(alpha), methods[method], int(n_fft))


def costas(
    x: spu.Socket, M: int, offset: float = 0.0, bandwidth: float = 0.01, damping: float = 0.7071, nu0: float = 0.0
) -> spu.Socket:
    """Phase loop of an M-PSK signal: removes the phase and a small residual frequency.

    The constellation has the points $e^{j(\\varphi_0 + 2\\pi k / M)}$. Sample by sample,
    $y = x\\, e^{-j\\theta}$, the error $e = \\arg(y^M e^{-jM\\varphi_0}) / M$ (the phase of
    $y$ to the nearest point of the constellation) drives a second order loop:
    $\\omega \\leftarrow \\omega + K_i e$, $\\theta \\leftarrow \\theta + K_p e + \\omega$.
    $M = 2$ is the Costas loop of BPSK. $M = 1$ is the phase-locked loop (PLL) of an
    unmodulated carrier or of a tone: $e = \\arg(y)$, and `nu0` starts the loop at the
    known frequency of the tone (in cycles per sample), around which it locks within
    roughly its bandwidth.

    Args:
        x: IQ socket, one sample per symbol, `float32` or `float64`.
        M: order of the PSK, $M \\geq 1$.
        offset: phase $\\varphi_0$ of the constellation, in radians: 0 for BPSK $\\pm 1$,
            $\\pi/4$ for the QPSK $(\\pm 1 \\pm j)/\\sqrt 2$.
        bandwidth: normalized loop bandwidth $B_n T$, in $(0, 1)$.
        damping: damping factor $\\zeta$.
        nu0: initial frequency $\\omega_0 / 2\\pi$ of the loop, in cycles per sample, also
            after `reset()`.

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

        A PLL ($M = 1$) on a tone at 0.1013 cycle per sample, started at 0.1:

        >>> tone = np.exp(2j * np.pi * 0.1013 * np.arange(20_000) + 1.0j)
        >>> y = r4.costas(r4.array(tone), 1, nu0=0.1, bandwidth=0.02)
        >>> print(round(y.task.module.nu, 4), np.round(y.numpy.view(np.complex128)[0, -1], 3) + 0)  # + 0: no -0.0
        0.1013 (1+0j)
    """
    _iq_float(x, "costas")
    if M < 1 or not 0 < bandwidth < 1 or not damping > 0:
        raise ValueError("'M' >= 1, 'bandwidth' in (0, 1) and 'damping' > 0 are required.")
    if not -0.5 <= nu0 < 0.5:
        raise ValueError(f"'nu0' has to be in [-0.5, 0.5), got {nu0}.")
    mdl = getattr(_cpp, f"Costas_{x.dtype.name}")(
        n_samples(x, True), int(M), float(bandwidth), float(damping), float(offset), float(nu0)
    )
    mdl.n_frames = n_frames(x)
    register(mdl.track)
    return mdl.track(x)
