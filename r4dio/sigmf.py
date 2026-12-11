"""Recordings in the SigMF format (Signal Metadata Format, https://sigmf.org): a binary file
of samples, `<name>.sigmf-data`, described by a JSON file, `<name>.sigmf-meta`.

R4DIO reads and writes the little-endian datatypes of SigMF and the fields of its `core`
namespace that describe the samples (datatype, sampling rate, center frequency); the other
fields are kept as they are in the metadata returned by [`read_meta`][r4dio.sigmf.read_meta].
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Optional, Union

import streampu as spu

from ._factory import resolve_iq
from .io import sink_file, source_file

VERSION = "1.2.0"  #: version of the specification written in `core:version`

#: SigMF datatype -> format of [`source_file`][r4dio.io.source_file].
DATATYPES = {
    "cf32_le": "cf32", "cf64_le": "cf64", "ci16_le": "ci16", "ci8": "ci8", "cu8": "cu8",
    "rf32_le": "f32", "rf64_le": "f64", "ri16_le": "i16", "ri8": "i8", "ru8": "u8",
}  # fmt: skip


def _base(path: Union[str, Path]) -> Path:
    p = Path(path)
    return p.with_suffix("") if p.suffix in (".sigmf-meta", ".sigmf-data", ".sigmf") else p


def read_meta(path: Union[str, Path]) -> dict:
    """Reads the metadata of a SigMF recording.

    Args:
        path: the recording, with or without its extension (`.sigmf-meta`, `.sigmf-data`).

    Returns:
        The content of `<name>.sigmf-meta`: a dict with `global`, `captures` and `annotations`.

    Raises:
        FileNotFoundError: no `.sigmf-meta` file.
        ValueError: a file without `global` or `core:datatype`.

    Notes:
        `meta["global"]["core:sample_rate"]` is the rate in Hz and
        `meta["captures"][0]["core:frequency"]` the center frequency, when the recording
        gives them.

    Examples:
        >>> x = r4.array(np.ones(4, dtype=np.complex64))
        >>> _ = r4.sigmf.sink_sigmf(x, "rec", fs=1e6, freq=2.45e9)
        >>> m = r4.sigmf.read_meta("rec")
        >>> print(m["global"]["core:datatype"], m["global"]["core:sample_rate"], m["captures"][0]["core:frequency"])
        cf32_le 1000000.0 2450000000.0
    """
    meta = json.loads(_base(path).with_suffix(".sigmf-meta").read_text())
    if "core:datatype" not in meta.get("global", {}):
        raise ValueError(f"'{path}': a SigMF metadata file has 'global' with 'core:datatype'.")
    return meta


def source_sigmf(
    path: Union[str, Path],
    n: int,
    dtype=None,
    n_frames: int = 1,
    repeat: int = 1,
    offset: int = 0,
) -> spu.Socket:
    """Reads a SigMF recording, `n` samples per frame.

    The format of the samples comes from `core:datatype`; the file is then read by
    [`source_file`][r4dio.io.source_file] (integers scaled to $[-1, 1]$).

    Args:
        path: the recording, with or without its extension.
        n: number of samples per frame.
        dtype: `float32` (default) or `float64`.
        n_frames: number of frames per task execution.
        repeat: as [`source_file`][r4dio.io.source_file] (0: loops forever).
        offset: number of samples skipped at the start.

    Returns:
        The socket of the samples, IQ for a complex datatype (`c...`), else real. Its task
        has the socket `count` of [`source_file`][r4dio.io.source_file]; the metadata are in
        `read_meta(path)`.

    Raises:
        ValueError: a big-endian (`_be`) or unknown datatype, or a file with several
            channels (`core:num_channels` > 1).

    Notes:
        The captures and annotations are not applied (a jump of frequency in the middle of
        the recording is not seen): read them in `read_meta`.

    Examples:
        >>> z = np.exp(2j * np.pi * 0.1 * np.arange(8)).astype(np.complex64)
        >>> _ = r4.sigmf.sink_sigmf(r4.array(z), "tone", fs=48e3)
        >>> y = r4.sigmf.source_sigmf("tone", 8)
        >>> print(np.allclose(y.numpy[0].view(np.complex64), z))
        True
    """
    g = read_meta(path)["global"]
    dt = g["core:datatype"]
    if dt.endswith("_be"):
        raise ValueError(f"the big-endian datatype '{dt}' is not supported.")
    if dt not in DATATYPES:
        raise ValueError(f"unknown SigMF datatype '{dt}', expected one of: {', '.join(DATATYPES)}.")
    if g.get("core:num_channels", 1) != 1:
        raise ValueError("SigMF recordings of several channels are not supported.")
    data = _base(path).with_suffix(".sigmf-data")
    return source_file(str(data), n, DATATYPES[dt], dtype, n_frames, repeat, offset)


def sink_sigmf(
    x: spu.Socket,
    path: Union[str, Path],
    fs: float,
    freq: Optional[float] = None,
    datatype: Optional[str] = None,
    description: Optional[str] = None,
    meta: Optional[dict] = None,
    iq: Optional[bool] = None,
):
    """Records a signal as SigMF: `<path>.sigmf-data` and its metadata `<path>.sigmf-meta`.

    Args:
        x: input socket, real or IQ, `float32` or `float64`.
        path: name of the recording, with or without its extension.
        fs: sampling rate in Hz (`core:sample_rate`).
        freq: center frequency in Hz (`core:frequency` of the capture), if known.
        datatype: SigMF datatype (see `DATATYPES`); by default `cf32_le`/`rf32_le` for
            `float32`, `cf64_le`/`rf64_le` for `float64`. Integers are saturated.
        description: `core:description`.
        meta: other fields of `global` (`core:author`, `core:hw`...).
        iq: real/IQ mode of `x`, optional when known.

    Returns:
        The task of the sink, as [`sink_file`][r4dio.io.sink_file].

    Raises:
        ValueError: unknown datatype, or one whose real/complex kind differs from `x`.

    Notes:
        The metadata are written when the sink is built, with `core:recorder` "R4DIO",
        `core:version` 1.2.0, the date of the start (`core:datetime`) and one capture at
        sample 0. The samples are written frame after frame by
        [`sink_file`][r4dio.io.sink_file].

    Examples:
        >>> x = r4.array(np.array([0.5, -0.25]))
        >>> _ = r4.sigmf.sink_sigmf(x, "real.sigmf-data", fs=8000, datatype="ri16_le")
        >>> print(np.fromfile("real.sigmf-data", dtype=np.int16))
        [16384 -8192]
    """
    iq = resolve_iq(x, iq)
    if datatype is None:
        datatype = ("c" if iq else "r") + ("f64_le" if x.dtype.name == "float64" else "f32_le")
    if datatype not in DATATYPES:
        raise ValueError(f"unknown SigMF datatype '{datatype}', expected one of: {', '.join(DATATYPES)}.")
    if datatype.startswith("c") != iq:
        raise ValueError(f"the datatype '{datatype}' does not match {'an IQ' if iq else 'a real'} signal.")
    base = _base(path)
    g = {"core:datatype": datatype, "core:sample_rate": float(fs), "core:version": VERSION, "core:recorder": "R4DIO"}
    if description:
        g["core:description"] = description
    g.update(meta or {})
    cap = {"core:sample_start": 0, "core:datetime": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")}
    if freq is not None:
        cap["core:frequency"] = float(freq)
    base.with_suffix(".sigmf-meta").write_text(json.dumps({"global": g, "captures": [cap], "annotations": []}, indent=2))
    return sink_file(x, str(base.with_suffix(".sigmf-data")), DATATYPES[datatype], iq=iq)
