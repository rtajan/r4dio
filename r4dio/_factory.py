"""Helpers shared by the factories: dtype, real/IQ mode and registration of the modules."""

from __future__ import annotations

from typing import Optional

import streampu as spu

from . import _cpp

_FLOAT_DTYPES = ("float32", "float64")


_MARK = "_r4dio_iq"  # attribute set on a socket by r4dio.as_iq / r4dio.as_real


def producer_iq(x: spu.Socket) -> Optional[bool]:
    """Return whether `x` holds an IQ signal, when the module that produces it tells.

    Sockets produced by an R4DIO module know whether they are real or IQ (attribute `iq_out`
    of the module for its socket `out`; its other output sockets are real). For any other socket (spu.array, StreamPU operators...) the answer is
    unknown and `None` is returned.
    """
    try:
        mdl = x.task.module
    except Exception:  # socket without task
        return None
    iq = getattr(type(mdl), "iq_out", None)
    if iq is not None and x.name != "out":
        return False  # the auxiliary outputs of R4DIO modules (estimates, counters) are real
    return iq


def known_iq(x: spu.Socket) -> Optional[bool]:
    """Real/IQ mode of `x` told by its producer or by a mark (as_iq / as_real), else None."""
    inferred = producer_iq(x)
    return inferred if inferred is not None else getattr(x, _MARK, None)


def resolve_iq(x: spu.Socket, iq: Optional[bool]) -> bool:
    """Real/IQ mode of `x`: the given `iq`, else the one known for `x`.

    Raises:
        ValueError: if the mode is unknown, or contradicts what is known of `x`.
    """
    known = known_iq(x)
    if iq is None:
        if known is None:
            msg = (
                f"cannot tell whether the socket '{x.name}' holds a real or an IQ signal: "
                "mark it once with r4.as_iq(x) or r4.as_real(x), or pass iq=True or iq=False."
            )
            raise ValueError(msg)
        return known
    if known is not None and bool(iq) != known:
        kind = "an IQ" if known else "a real"
        msg = f"the socket '{x.name}' holds {kind} signal (iq={known}), but iq={iq} was given."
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


def register(task, called: bool = True) -> None:
    """Keep the module of `task` alive in the current StreamPU context.

    `called`: the factory calls the task next (`task(x)`), which records the task in the
    context itself; only the module is stored here, or a source would be recorded twice
    among the first tasks and a sequence built from the context would hold its chain
    twice. `False` for a task that is not called (bound with `Socket.bind`, or whose
    socket is returned as is): the task is recorded here.

    Note: uses `streampu._context_manager`, a private API of pyStreamPU;
    a public entry point for extensions is to be proposed to pyStreamPU.
    """
    if called:
        spu._context_manager.store_module(task.module)
    else:
        spu._context_manager.store_task(task)


# Sources that do not run when they are created, even in immediate mode (a radio would start
# streaming): names of their modules.
DEFERRED_SOURCES = ("Radio_rx",)


def upstream_ran(x: spu.Socket, limit: int = 10_000) -> bool:
    """False if a source before `x` (through the bound inputs) has not run yet because it
    does not run when it is created (`DEFERRED_SOURCES`: a radio).

    In immediate mode (`streampu.Task.call_auto_exec`), a sink checks this before running at
    its creation: such a source leaves zeros in the chain, which the sink would otherwise
    write as a first frame.
    """
    stack, seen = [x.task], set()
    while stack and len(seen) < limit:
        t = stack.pop()
        key = (id(t.module), t.name)
        if key in seen:
            continue
        seen.add(key)
        if t.n_calls == 0 and t.module.name in DEFERRED_SOURCES:
            return False
        for s in t.sockets:
            if str(s.direction).split(".")[-1] not in ("IN", "FWD"):
                continue
            try:
                stack.append(s.get_bound_socket().task)
            except spu.exceptions.RuntimeError:  # not bound
                pass
    return True
