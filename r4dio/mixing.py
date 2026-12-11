"""Oscillator (NCO) and frequency shift. Both keep their phase from one frame to the next.

The frequency can be changed while the sequence runs, through the `nu` property of the
module (cycles per sample): the new value applies from the next frame, without phase jump.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import build, n_samples, register, resolve_iq


def shift(x: spu.Socket, f: float, fs: float = 1.0, iq: Optional[bool] = None) -> spu.Socket:
    """Shifts the spectrum of a signal by the frequency `f` (multiplication by a complex exponential).

    $$y[t] = x[t]\\, e^{2j\\pi \\nu t}, \\qquad \\nu = f / f_s$$

    with $t$ counted from the first sample of the first frame: the phase continues from one
    frame to the next. A negative `f` shifts towards the negative frequencies (bring a
    signal at $+f_0$ to 0 with `shift(x, -f0, fs)`).

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        f: frequency shift, in the unit of `fs` (Hz with `fs` in Hz).
        fs: sampling rate; 1 by default, `f` being then in cycles per sample.
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        An IQ socket, same dtype and number of samples.

    Raises:
        ValueError: `fs` not positive, or unknown real/IQ mode.

    Notes:
        Module `Mixer_<dtype>_<iq|real>`, task `shift`, sockets `in` and `out`. Not
        replicable (phase). `y.task.module.nu = f / fs` changes the frequency between two
        frames; `y.task.module.reset()` sets the phase back to 0. The phase is accumulated
        in double precision.

    Examples:
        >>> x = r4.array(np.ones(4, dtype=np.complex64))
        >>> print(np.round(r4.shift(x, 0.25).numpy.view(np.complex64), 6))  # e^{j pi t / 2}
        [[ 1.+0.j  0.+1.j -1.+0.j -0.-1.j]]
    """
    iq = resolve_iq(x, iq)
    if not fs > 0:
        raise ValueError("'fs' has to be positive.")
    mdl = build("Mixer", x, iq, n_samples(x, iq), float(f) / float(fs))
    register(mdl.shift)
    return mdl.shift(x)


def nco(
    n: int, f: float, fs: float = 1.0, amplitude: float = 1.0, dtype: str = "float32", n_frames: int = 1
) -> spu.Socket:
    """Source of a complex exponential (numerically controlled oscillator).

    $$y[t] = a\\, e^{2j\\pi \\nu t}, \\qquad \\nu = f / f_s$$

    Args:
        n: number of samples per frame.
        f: frequency, in the unit of `fs`; negative for a negative frequency.
        fs: sampling rate; 1 by default (`f` in cycles per sample).
        amplitude: amplitude $a$.
        dtype: `"float32"` or `"float64"`.
        n_frames: number of frames per execution.

    Returns:
        The output socket (IQ) of the task `generate`.

    Raises:
        ValueError: `n`, `n_frames` or `fs` not positive.
        TypeError: dtype other than float32 or float64.

    Notes:
        Module `NCO_<dtype>`, task `generate`, socket `out`. Not replicable (phase). The
        property `nu` changes the frequency between two frames.

    Examples:
        >>> y = r4.nco(4, -0.25)
        >>> print(np.round(y.numpy.view(np.complex64), 6))
        [[ 1.+0.j  0.-1.j -1.-0.j -0.+1.j]]
    """
    name = np.dtype(dtype).name
    if name not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {name}.")
    if n < 1 or n_frames < 1 or not fs > 0:
        raise ValueError("'n', 'n_frames' and 'fs' have to be positive.")
    mdl = getattr(_cpp, f"NCO_{name}")(int(n), float(f) / float(fs), float(amplitude))
    mdl.n_frames = int(n_frames)
    register(mdl.generate)
    return mdl.generate()
