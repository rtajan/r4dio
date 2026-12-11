"""Reading and writing samples in raw binary files (IQ recordings of SDR software...)."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import module_class, n_frames, n_samples, register, resolve_iq, upstream_ran

#: File formats: name -> (type of one real, IQ). An IQ file stores I then Q for each sample.
FORMATS = {
    "cf32": ("f32", True),
    "cf64": ("f64", True),
    "ci16": ("i16", True),
    "ci8": ("i8", True),
    "cu8": ("u8", True),
    "f32": ("f32", False),
    "f64": ("f64", False),
    "i16": ("i16", False),
    "i8": ("i8", False),
    "u8": ("u8", False),
}


def _format(fmt: str):
    try:
        real, iq = FORMATS[fmt]
    except KeyError:
        raise ValueError(f"unknown file format '{fmt}', expected one of: {', '.join(FORMATS)}.") from None
    return getattr(_cpp.Sample_format, real), iq


def _dtype_name(dtype) -> str:
    name = getattr(dtype, "name", None) or np.dtype(dtype).name
    if name not in ("float32", "float64"):
        raise TypeError(f"R4DIO processes float32 or float64 samples, got {name}.")
    return name


def source_file(
    path: str,
    n: int,
    fmt: str = "cf32",
    dtype: Optional[Union[str, type, spu.dtype]] = None,
    n_frames: int = 1,
    repeat: int = 1,
    offset: int = 0,
) -> spu.Socket:
    """Reads a real or IQ signal from a raw binary file, `n` samples per frame.

    The file holds little-endian reals of the format `fmt`, with no header; an IQ file
    stores I then Q for each sample. Integer formats are scaled to [-1, 1]:

    | Format | Content | Reals of the socket |
    |--------|---------|---------------------|
    | `cf32`, `f32` | float32 | as is |
    | `cf64`, `f64` | float64 | as is |
    | `ci16`, `i16` | int16 | $v / 32768$ |
    | `ci8`, `i8` | int8 | $v / 128$ |
    | `cu8`, `u8` | uint8 (RTL-SDR) | $(v - 127.5) / 127.5$ |

    The formats starting with `c` give an IQ signal, the others a real one. The last frame is
    completed with zeros; the socket `count` of the task tells how many samples of the frame
    come from the file. Once the file has been read `repeat` times, the source is done, which
    stops a `Sequence` or a `Pipeline` run with `exec()`.

    Args:
        path: path of the file.
        n: number of samples per frame.
        fmt: format of the file, see the table.
        dtype: `float32` or `float64` (a numpy or StreamPU dtype, or its name); by default
            `float64` for `cf64` and `f64`, `float32` otherwise.
        n_frames: number of frames per execution.
        repeat: number of readings of the file, one after the other; 0 for endless.
        offset: number of samples skipped at the beginning of the file, at each reading.

    Returns:
        The output socket `out` (marked IQ or real by the format). Its task also has the
        output socket `count` (uint32), `y.task["count"]`.

    Raises:
        ValueError: unknown format, or no sample in the file after `offset`.
        TypeError: if `dtype` is not `float32` or `float64`.
        RuntimeError: if the file cannot be opened.

    Notes:
        Module `Source_File_<dtype>_<iq|real>`, task `generate`, sockets `out` and `count`;
        `y.task.module.reset()` starts again from the beginning, `is_done()` tells whether
        the file has been read. Not replicable (position in the file).

    Examples:
        >>> np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64).tofile("x.cf32")
        >>> x = r4.source_file("x.cf32", 2)  # 2 IQ samples per frame
        >>> print(x.numpy.view(np.complex64), x.task["count"].numpy)
        [[1.+2.j 3.+4.j]] [[2]]
        >>> x.task.exec()  # the second (last) frame, completed with zeros
        >>> print(x.numpy.view(np.complex64), x.task["count"].numpy, x.task.module.is_done())
        [[5.+6.j 0.+0.j]] [[1]] True
    """
    real_fmt, iq = _format(fmt)
    if dtype is None:
        dtype = "float64" if fmt in ("cf64", "f64") else "float32"
    if n_frames < 1 or repeat < 0 or offset < 0 or n < 1:
        raise ValueError("'n' and 'n_frames' have to be positive, 'repeat' and 'offset' positive or null.")
    cls = getattr(_cpp, f"Source_File_{_dtype_name(dtype)}_{'iq' if iq else 'real'}")
    mdl = cls(int(n), str(path), real_fmt, int(repeat), int(offset))
    mdl.n_frames = int(n_frames)
    register(mdl.generate)
    out, _count = mdl.generate()
    return out


def sink_file(
    x: spu.Socket,
    path: str,
    fmt: Optional[str] = None,
    count: Optional[spu.Socket] = None,
    iq: Optional[bool] = None,
):
    """Writes a real or IQ signal to a raw binary file, frame after frame.

    The formats are those of [`source_file`][r4dio.io.source_file]; integer formats are
    rounded and saturated (for `ci16`, $1.0$ gives $32767$). The file is created, or emptied,
    when the sink is built and by `reset()`, and it is flushed after each frame.

    Args:
        x: input socket, `float32` or `float64`.
        path: path of the file.
        fmt: format of the file; by default `cf32`/`f32` for `float32`, `cf64`/`f64` for
            `float64`. Its real/IQ kind has to match `x`.
        count: socket of the number of valid samples of each frame (the socket `count` of
            a [`source_file`][r4dio.io.source_file]): only these samples are written.
        iq: `True` if `x` holds interleaved I/Q samples, `False` if it is real. Optional
            when `x` comes from an R4DIO module or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        The task of the sink (`send` or `send_count`), e.g. the last task of a `Sequence`.

    Raises:
        ValueError: unknown format, or a format whose real/IQ kind differs from `x`.
        RuntimeError: if the file cannot be created.

    Notes:
        Module `Sink_File_<dtype>_<iq|real>`, tasks `send` (socket `in`) and `send_count`
        (sockets `in` and `count`). Not replicable (the frames are written in order).
        In immediate mode (`streampu.Task.call_auto_exec`), the sink writes the frame
        computed when it is created only if every task before it has run: a chain fed by
        a source that does not run when it is created (a radio) starts empty.

    Examples:
        >>> x = r4.array(np.array([0.5 - 0.25j, 1.0 + 0.0j], dtype=np.complex64))
        >>> _ = r4.sink_file(x, "y.ci16", "ci16")
        >>> print(np.fromfile("y.ci16", dtype=np.int16))
        [16384 -8192 32767     0]
    """
    iq = resolve_iq(x, iq)
    dtype = x.dtype.name
    if fmt is None:
        fmt = ("c" if iq else "") + ("f64" if dtype == "float64" else "f32")
    real_fmt, fmt_iq = _format(fmt)
    if fmt_iq != iq:
        kind = "an IQ" if iq else "a real"
        raise ValueError(f"the format '{fmt}' does not match {kind} signal.")
    mdl = module_class("Sink_File", x, iq)(n_samples(x, iq), str(path), real_fmt)
    mdl.n_frames = n_frames(x)
    run = upstream_ran(x)  # immediate mode: do not write the zeros of a chain that has not run
    if count is None:
        register(mdl.send)
        mdl.send(x, auto_exec=run)
        return mdl.send
    register(mdl.send_count)
    mdl.send_count(x, count, auto_exec=run)
    return mdl.send_count
