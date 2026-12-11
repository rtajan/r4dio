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
) -> spu.Socket:
    """Finds a known sequence (preamble) in each frame and outputs the frames aligned on it.

    $$s[d] = \\frac{\\left|\\sum_i \\overline{p[i]}\\, x[d + i\\, s_{ps}]\\right|^2}
    {\\sum_i |x[d + i\\, s_{ps}]|^2 \\sum_i |p[i]|^2} \\in [0, 1]$$

    is computed for every offset $d$ of a frame, over the previous frame followed by the
    current one; the output is the $N$ samples from the best offset, so that each output
    frame starts with the preamble. The score does not depend on the phase or the gain of
    the signal: the detection works before the phase is corrected. The signal has to
    carry one preamble every $N$ samples (frames of a known length, as DVB-S2 or the
    bursts of qpsk).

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

    Returns:
        The aligned frames (socket `out`), one frame late, same dtype, size and mode.

    Raises:
        ValueError: empty or null preamble, preamble longer than a frame, `sps < 1`,
            a threshold with several frames per execution, or unknown real/IQ mode.

    Notes:
        Module `Detector_<dtype>_<iq|real>`, task `detect`. The other output sockets are
        reached through the task: `score` ($s[d]$ for each $d$), `offset` (best $d$,
        int32), `peak` (best score) and `phase` (phase of the correlation at $d$, in
        radians: the phase of the signal relative to the preamble). Not replicable
        (memory of one frame); `n_skipped` counts the skipped frames. Generalizes the
        Sequence_detector of qpsk and the frame synchronization of adsb and dvbs2.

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
    mdl = build("Detector", x, iq, n, p.tolist(), int(sps), float(threshold))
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
        $K_i = 4\\theta^2 / ((1 + 2\\zeta\\theta + \\theta^2) K_d)$, as the loop of dvbs2.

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
