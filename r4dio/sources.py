"""Test signals: white Gaussian noise and linear chirp, as sources of a sequence."""

from __future__ import annotations

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import register


def _dtype(dtype) -> str:
    name = np.dtype(dtype).name
    if name not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {name}.")
    return name


def noise(
    n: int, power: float = 1.0, iq: bool = True, seed: int = 0, dtype: str = "float32", n_frames: int = 1
) -> spu.Socket:
    """Source of white Gaussian noise.

    $$E|y[t]|^2 = P$$

    (for an IQ signal, $P/2$ on I and on Q, a circular noise).

    Args:
        n: number of samples per frame.
        power: power $P \\geq 0$; `y.task.module.power` changes it between two frames.
        iq: `True` for an IQ (complex) noise, `False` for a real one.
        seed: seed of the generator: the same seed gives the same noise.
        dtype: `"float32"` or `"float64"`.
        n_frames: number of frames per execution.

    Returns:
        The output socket of the task `generate`, IQ or real.

    Raises:
        ValueError: `n` or `n_frames` not positive, or negative `power`.
        TypeError: dtype other than float32 or float64.

    Notes:
        Module `Noise_<dtype>_<iq|real>`, task `generate`, socket `out`. Not replicable (one
        random generator); `reset()` starts the same noise again.

    Examples:
        >>> y = r4.noise(100_000, power=0.5, seed=1)
        >>> z = y.numpy[0].view(np.complex64)
        >>> print(round(float(np.mean(np.abs(z) ** 2)), 2))
        0.5
    """
    name = _dtype(dtype)
    if n < 1 or n_frames < 1:
        raise ValueError("'n' and 'n_frames' have to be positive.")
    if not power >= 0:
        raise ValueError(f"'power' has to be >= 0, got {power}.")
    mdl = getattr(_cpp, f"Noise_{name}_{'iq' if iq else 'real'}")(int(n), float(power), int(seed))
    mdl.n_frames = int(n_frames)
    register(mdl.generate)
    return mdl.generate()


def chirp(
    n: int,
    f0: float,
    f1: float,
    period: int,
    fs: float = 1.0,
    amplitude: float = 1.0,
    dtype: str = "float32",
    n_frames: int = 1,
) -> spu.Socket:
    """Source of a linear chirp: the frequency sweeps from `f0` to `f1`, again and again.

    $$y[t] = a\\, e^{2j\\pi \\varphi[t]}, \\qquad \\varphi[t+1] = \\varphi[t] + \\nu_0 + (\\nu_1 - \\nu_0)\\, \\frac{t \\bmod T}{T}$$

    with $\\nu = f / f_s$: the frequency rises (or falls) linearly over `period` samples $T$,
    then starts again at $f_0$, with a continuous phase. A sweep over the band shows the
    frequency response of a filter or of a radio.

    Args:
        n: number of samples per frame.
        f0: start frequency, in the unit of `fs`.
        f1: end frequency, in the unit of `fs` (below `f0` for a falling chirp).
        period: length of one sweep $T$ in samples, independent of the frames.
        fs: sampling rate; 1 by default (frequencies in cycles per sample).
        amplitude: amplitude $a$.
        dtype: `"float32"` or `"float64"`.
        n_frames: number of frames per execution.

    Returns:
        The output socket (IQ) of the task `generate`.

    Raises:
        ValueError: `n`, `n_frames`, `period` or `fs` not positive.
        TypeError: dtype other than float32 or float64.

    Notes:
        Module `Chirp_<dtype>`, task `generate`, socket `out`. The phase is accumulated in
        double precision. Not replicable; `reset()` starts the sweep again. `r4.real(y)` gives
        a real chirp.

    Examples:
        >>> y = r4.chirp(1000, f0=0.0, f1=0.25, period=1000)
        >>> f = np.diff(np.unwrap(np.angle(y.numpy[0].view(np.complex64)))) / (2 * np.pi)
        >>> print(np.round(f[[0, 500, 998]], 4))  # the frequency rises linearly
        [0.     0.125  0.2495]
    """
    name = _dtype(dtype)
    if n < 1 or n_frames < 1 or period < 1 or not fs > 0:
        raise ValueError("'n', 'n_frames', 'period' and 'fs' have to be positive.")
    mdl = getattr(_cpp, f"Chirp_{name}")(int(n), float(f0) / fs, float(f1) / fs, int(period), float(amplitude))
    mdl.n_frames = int(n_frames)
    register(mdl.generate)
    return mdl.generate()
