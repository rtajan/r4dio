"""Channels: a test channel (impairments and noise), and measures of the signal-to-noise ratio and of the EVM."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

import streampu as spu

from . import _cpp
from ._factory import build, n_frames, n_samples, register, resolve_iq
from .spectral import _float_dtype


def channel(
    x: spu.Socket,
    noise: float = 0.0,
    gain: float = 1.0,
    nu: float = 0.0,
    phase: float = 0.0,
    phase_noise: float = 0.0,
    snr: Optional[float] = None,
    seed: int = 0,
    iq: Optional[bool] = None,
    fading: Optional[str] = None,
    doppler: float = 0.0,
    k_factor: float = 0.0,
    n_sinusoids: int = 16,
) -> spu.Socket:
    """Test channel: gain, phase and frequency offset, phase noise, flat fading and white Gaussian noise.

    $$y[t] = g\\, e^{j(\\theta + 2\\pi \\nu t + \\phi[t])}\\, x[t] + w[t], \\qquad
    \\phi[t] = \\phi[t-1] + \\mathcal{N}(0, \\sigma_\\phi^2)$$

    for an IQ signal, with $w$ a complex white Gaussian noise of power `noise`
    ($\\sigma^2/2$ per component). For a real signal, $y[t] = g\\, x[t] + w[t]$ with $w$ of
    power `noise`. The frequency, the phases and the noise go on from frame to frame.

    With `fading`, the signal is also multiplied by the gain $h[t]$ of a flat fading
    (narrowband: one path, or paths closer than a sample), of power $E|h|^2 = 1$, whose
    Doppler spectrum is that of Clarke's model (autocorrelation $J_0(2\\pi f_d \\tau)$, for
    a receiver moving among scatterers all around it), with $f_d$ = `doppler`:

    - `"rayleigh"`: $h = g$, a complex Gaussian process, $|h|$ of Rayleigh law;
    - `"rice"`: $h = \\sqrt{K/(K+1)} + \\sqrt{1/(K+1)}\\, g$, a fixed line-of-sight path of
      `k_factor` $K$ times the power of the scattered ones.

    $g$ is the sum of `n_sinusoids` $M$ sinusoids with random phases of Zheng and Xiao,
    $g(t) = \\frac{1}{\\sqrt{M}} \\sum_m \\left[\\cos(2\\pi f_d \\cos(\\alpha_m) t + \\phi_m) +
    j \\cos(2\\pi f_d \\sin(\\alpha_m) t + \\psi_m)\\right]$,
    $\\alpha_m = (2\\pi m - \\pi + \\theta) / (4M)$: its statistics are those of Clarke's model
    for $M \\geq 8$ or so. `doppler` $= 0$ gives a constant random gain.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        noise: power $\\sigma^2$ of the noise, positive or null.
        gain: gain $g$ applied to the signal.
        nu: frequency offset $\\nu$ in cycles per sample (IQ only).
        phase: phase offset $\\theta$ in radians (IQ only).
        phase_noise: standard deviation $\\sigma_\\phi$ of the phase increments, in radians
            per sample (a Wiener phase noise, IQ only).
        snr: instead of `noise`, the signal-to-noise ratio in dB, for a signal of power 1
            before the gain: $\\sigma^2 = g^2\\, 10^{-\\mathrm{snr}/10}$.
        seed: seed of the random generator: the same seed gives the same noise.
        iq: real/IQ mode of `x`, optional when known.
        fading: `None` (no fading), `"rayleigh"` or `"rice"` (IQ only).
        doppler: maximal Doppler frequency $f_d$ of the fading, in cycles per sample, in
            $[0, 0.5)$: $f_d = v f_c / (c f_s)$ for a speed $v$ and a carrier $f_c$.
        k_factor: Rice factor $K$ (linear), for `"rice"`.
        n_sinusoids: number $M$ of sinusoids of the fading.

    Returns:
        The signal through the channel, same dtype, size and real/IQ mode.

    Raises:
        ValueError: `noise` or `phase_noise` negative, both `noise` and `snr` given, a
            frequency, a phase, a phase noise or a fading for a real signal, unknown
            `fading`, `doppler`, `k_factor` or `n_sinusoids` out of range, or unknown
            real/IQ mode.

    Notes:
        Module `Channel_<dtype>_<iq|real>`, task `apply`, sockets `in` and `out`. `noise`,
        `gain` and `nu` can be changed while the sequence runs, from the next frame:
        `y.task.module.noise = 0.1`. `reset()` starts the phases and the noise again. Not
        replicable (state).

    Examples:
        >>> x = r4.array(np.ones(100_000, np.complex128))
        >>> y = r4.channel(x, snr=10.0, seed=1).numpy.view(np.complex128)
        >>> print(round(float(np.var(y - 1)), 2))  # noise power: 10^-1
        0.1
        >>> y = r4.channel(r4.array(np.ones(4, np.complex128)), nu=0.25).numpy.view(np.complex128)
        >>> print(np.round(y, 6))  # a quarter of a turn per sample
        [[ 1.+0.j  0.+1.j -1.+0.j -0.-1.j]]

        A Rayleigh fading of Doppler $10^{-3}$: power 1 on average, deep fades of -20 dB
        about 1 % of the time:

        >>> h = r4.channel(r4.array(np.ones(1_000_000, np.complex128)), fading="rayleigh", doppler=1e-3)
        >>> p = np.abs(h.numpy.view(np.complex128)) ** 2
        >>> print(round(float(p.mean()), 1), round(float(np.mean(p < 0.01)), 2))
        1.0 0.01
    """
    iq = resolve_iq(x, iq)
    if snr is not None:
        if noise:
            raise ValueError("give 'noise' or 'snr', not both.")
        noise = gain * gain * 10 ** (-snr / 10)
    if not noise >= 0 or not phase_noise >= 0:
        raise ValueError("'noise' and 'phase_noise' have to be positive or null.")
    if not iq and (nu or phase or phase_noise or fading):
        raise ValueError("a frequency, a phase, a phase noise or a fading needs an IQ signal.")
    args = [float(noise), float(gain), float(nu), float(phase), float(phase_noise), int(seed)]
    if fading is not None:
        if fading not in ("rayleigh", "rice"):
            raise ValueError(f"'fading' has to be None, 'rayleigh' or 'rice', got {fading!r}.")
        if fading == "rayleigh" and k_factor:
            raise ValueError("a Rayleigh fading has no 'k_factor': use fading='rice'.")
        if not 0 <= doppler < 0.5 or not k_factor >= 0 or n_sinusoids < 1:
            raise ValueError("'doppler' in [0, 0.5), 'k_factor' >= 0 and 'n_sinusoids' >= 1 are required.")
        args += [float(doppler), float(k_factor), int(n_sinusoids)]
    elif doppler or k_factor:
        raise ValueError("'doppler' and 'k_factor' need a fading ('rayleigh' or 'rice').")
    mdl = build("Channel", x, iq, n_samples(x, iq), *args)
    register(mdl.apply)
    return mdl.apply(x)


def snr_m2m4(x: spu.Socket, alpha: float = 1.0, iq: Optional[bool] = None) -> spu.Socket:
    """Estimates the signal-to-noise ratio of a constant-modulus signal (M2M4 method).

    From the moments $M_2 = E|x|^2$ and $M_4 = E|x|^4$ of an M-PSK signal (constant
    modulus) in complex white Gaussian noise:

    $$S = \\sqrt{2 M_2^2 - M_4}, \\qquad N = M_2 - S, \\qquad \\mathrm{SNR} = 10 \\log_{10} \\frac{S}{N}$$

    No knowledge of the symbols or of the carrier is needed: it works before the frequency
    and phase synchronization, on one sample per symbol. The moments are averaged over each
    frame, and smoothed from frame to frame by $M \\leftarrow (1 - \\alpha) M + \\alpha M_\\text{frame}$.

    Args:
        x: IQ socket of symbols, `float32` or `float64`.
        alpha: smoothing from frame to frame, in (0, 1]; 1: each frame alone.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The input samples, unchanged (so that the estimator sits in a chain). Its task also
        has the output sockets `snr` (in dB), `signal` ($S$) and `noise` ($N$), one value per
        frame.

    Raises:
        ValueError: real input, or `alpha` out of (0, 1].

    Notes:
        Module `SNR_M2M4_<dtype>`, task `estimate`. The estimate is biased at low SNR (below
        about 0 dB) and for signals whose modulus is not constant (QAM). Without noise, the
        SNR saturates at 300 dB. Not replicable (memory); `reset()` forgets the moments.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> s = np.exp(1j * np.pi / 2 * rng.integers(0, 4, 20_000))  # QPSK, power 1
        >>> y = r4.channel(r4.array(s), snr=8.0, seed=2)
        >>> e = r4.snr_m2m4(y)
        >>> print(round(float(e.task["snr"].numpy[0, 0])))  # within 0.1 dB
        8
    """
    if not resolve_iq(x, iq):
        raise ValueError(f"the SNR estimator processes IQ samples, the socket '{x.name}' holds a real signal.")
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    mdl = getattr(_cpp, f"SNR_M2M4_{_float_dtype(x)}")(n_samples(x, True), float(alpha))
    mdl.n_frames = n_frames(x)
    register(mdl.estimate)
    out = mdl.estimate(x)
    return out[0] if isinstance(out, tuple) else out




def evm(x: spu.Socket, constellation: Sequence[complex], alpha: float = 1.0, iq: Optional[bool] = None) -> spu.Socket:
    """Measures the error vector magnitude (EVM) and the modulation error ratio (MER) of symbols.

    Each symbol $x_k$ is decided to the nearest point $d_k$ of the constellation; with the
    error $e_k = x_k - d_k$ and $P$ the mean power of the constellation:

    $$\\mathrm{EVM} = \\sqrt{\\frac{E|e_k|^2}{P}}, \\qquad
    \\mathrm{MER} = 10 \\log_{10} \\frac{E|d_k|^2}{E|e_k|^2}\\ \\mathrm{dB}$$

    and the peak EVM of the frame $\\max_k |e_k| / \\sqrt{P}$. The decisions make it blind
    to the data but biased when symbols are wrongly decided (low SNR: below about 10 dB for
    QPSK, more for denser constellations): the error is then underestimated. The means are
    taken over each frame and smoothed from frame to frame,
    $E \\leftarrow (1 - \\alpha) E + \\alpha E_\\text{frame}$.

    Args:
        x: IQ socket of symbols at the scale of the constellation (after the gain, frequency
            and phase corrections), `float32` or `float64`.
        constellation: the points of the constellation.
        alpha: smoothing from frame to frame, in (0, 1]; 1: each frame alone.
        iq: `True` (the only possible mode), optional when known.

    Returns:
        The input symbols, unchanged (so that the measure sits in a chain). Its task also
        has the output sockets `evm` (rms, a ratio: 0.05 is 5 %), `mer` (in dB) and `peak`
        (peak EVM of the last frame), one value per frame.

    Raises:
        ValueError: real input, an empty or null constellation, or `alpha` out of (0, 1].

    Notes:
        Module `EVM_<dtype>`, task `measure`. In white Gaussian noise of power $\\sigma^2$
        and without wrong decisions, $\\mathrm{MER} = \\mathrm{SNR}$ and
        $\\mathrm{EVM} = \\sigma / \\sqrt{P}$. Without error, the MER saturates at 300 dB.
        The nearest point is searched among all the points: the cost grows with their
        number. Not replicable (memory); `reset()` forgets the means.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> qpsk = np.exp(1j * np.pi / 2 * np.arange(4) + 1j * np.pi / 4)
        >>> s = qpsk[rng.integers(0, 4, 20_000)]
        >>> m = r4.evm(r4.channel(r4.array(s), snr=20.0, seed=3), qpsk)
        >>> t = m.task
        >>> print(round(float(t["mer"].numpy[0, 0]), 1), round(float(t["evm"].numpy[0, 0]), 3))
        20.0 0.1
    """
    if not resolve_iq(x, iq):
        raise ValueError(f"the EVM is measured on IQ symbols, the socket '{x.name}' holds a real signal.")
    c = np.asarray(constellation, dtype=np.complex128).ravel()
    if c.size == 0 or not np.any(c):
        raise ValueError("the constellation has to hold at least one non-null point.")
    if not 0 < alpha <= 1:
        raise ValueError(f"'alpha' has to be in (0, 1], got {alpha}.")
    mdl = getattr(_cpp, f"EVM_{_float_dtype(x)}")(n_samples(x, True), c.tolist(), float(alpha))
    mdl.n_frames = n_frames(x)
    register(mdl.measure)
    out = mdl.measure(x)
    return out[0] if isinstance(out, tuple) else out
