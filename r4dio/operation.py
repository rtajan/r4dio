"""Element-wise operations on real or IQ signals."""

from __future__ import annotations

from typing import Optional

import streampu as spu

from ._factory import build, n_samples, register, resolve_iq


def abs2(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Squared magnitude of a real or IQ signal; the output is real.

    $$y[n] = |x[n]|^2 = I[n]^2 + Q[n]^2$$

    For a real signal, $y[n] = x[n]^2$. Each sample is processed alone (no memory).

    Args:
        x: input socket, `float32` or `float64`.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        A real socket, same dtype, one value per sample of `x`.

    Raises:
        ValueError: if the real/IQ mode of `x` is unknown or contradicts its producer.

    Notes:
        Module `Abs2_<dtype>_<iq|real>`, task `abs2`, sockets `in` and `out`. Replicable.

    Examples:
        >>> x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
        >>> print(r4.abs2(x).numpy)
        [[ 5. 25.]]
    """
    iq = resolve_iq(x, iq)
    mdl = build("Abs2", x, iq, n_samples(x, iq))
    register(mdl.abs2)
    return mdl.abs2(x)
