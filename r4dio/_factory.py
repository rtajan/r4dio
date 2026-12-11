"""Helpers shared by the factories: dtype, real/IQ mode and registration of the modules."""

from __future__ import annotations

from typing import Optional

import streampu as spu

from . import _cpp

_FLOAT_DTYPES = ("float32", "float64")


def producer_iq(x: spu.Socket) -> Optional[bool]:
    """Return whether `x` holds an IQ signal, when the task that produces it tells.

    Sockets produced by an R4DIO module know whether they are real or IQ (attribute `iq_out`
    of the module). For any other socket (spu.array, StreamPU operators...) the answer is
    unknown and `None` is returned.
    """
    try:
        mdl = x.task.module
    except Exception:  # socket without task
        return None
    return getattr(type(mdl), "iq_out", None)


def resolve_iq(x: spu.Socket, iq: Optional[bool]) -> bool:
    """Real/IQ mode of `x`: the given `iq`, else the one of its producer.

    Raises:
        ValueError: if the mode is unknown, or contradicts the producer of `x`.
    """
    inferred = producer_iq(x)
    if iq is None:
        if inferred is None:
            msg = (
                f"cannot tell whether the socket '{x.name}' holds a real or an IQ signal: "
                "pass iq=True (interleaved I/Q) or iq=False (real)."
            )
            raise ValueError(msg)
        return inferred
    if inferred is not None and bool(iq) != inferred:
        kind = "IQ" if inferred else "real"
        msg = f"the socket '{x.name}' holds a {kind} signal (iq={inferred}), but iq={iq} was given."
        raise ValueError(msg)
    return bool(iq)


def n_frames(x: spu.Socket) -> int:
    """Number of frames of `x` (the one of the module that owns it)."""
    return x.task.module.n_frames


def n_samples(x: spu.Socket, iq: bool) -> int:
    """Number of samples per frame of `x`."""
    n = x.n_elmts // n_frames(x)
    if iq and n % 2:
        msg = f"an IQ socket holds an even number of reals, '{x.name}' holds {n}."
        raise ValueError(msg)
    return n // 2 if iq else n


def module_class(base: str, x: spu.Socket, iq: bool):
    """C++ class `<base>_<dtype>_<iq|real>` matching the socket `x`."""
    dtype = x.dtype.name
    if dtype not in _FLOAT_DTYPES:
        msg = f"R4DIO processes float32 or float64 samples, the socket '{x.name}' is {dtype}."
        raise TypeError(msg)
    return getattr(_cpp, f"{base}_{dtype}_{'iq' if iq else 'real'}")


def build(base: str, x: spu.Socket, iq: bool, *args):
    """Instantiates `<base>_<dtype>_<iq|real>(*args)` with the number of frames of `x`."""
    mdl = module_class(base, x, iq)(*args)
    mdl.n_frames = n_frames(x)
    return mdl


def register(task) -> None:
    """Keep the module of `task` alive and record it in the current StreamPU context.

    Note: uses `streampu._context_manager`, a private API of pyStreamPU (as adsb does);
    a public entry point for extensions is to be proposed to pyStreamPU.
    """
    spu._context_manager.store_task(task)
