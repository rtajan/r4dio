"""Element-wise operations on real or IQ signals."""

from __future__ import annotations

from typing import Optional

import streampu as spu

from ._factory import module_class, n_samples, register, resolve_iq


def abs2(x: spu.Socket, iq: Optional[bool] = None) -> spu.Socket:
    """Squared magnitude |x|^2 of a real or IQ signal; the output is real.

    Args:
        x: input socket, float32 or float64.
        iq: True if `x` holds interleaved I/Q samples, False if it is real. Optional when
            `x` was produced by an R4DIO module, which tells its mode.

    Returns:
        The output socket (real, same dtype, one value per sample).
    """
    iq = resolve_iq(x, iq)
    mdl = module_class("Abs2", x, iq)(n_samples(x, iq))
    register(mdl.abs2)
    return mdl.abs2(x)
