"""Reception and transmission of IQ samples with a radio device."""

from __future__ import annotations

from typing import Optional, Union

import streampu as spu

from . import _cpp
from ._factory import n_frames, n_samples, register, resolve_iq
from .io import _dtype_name

def _check(n: int, timeout: float, max_frames: int) -> None:
    if n < 1:
        raise ValueError("'n' has to be positive.")
    if not timeout > 0:
        raise ValueError("'timeout' has to be positive.")
    if max_frames < 0:
        raise ValueError("'max_frames' has to be positive or null.")


def drivers() -> list:
    """Names of the radio drivers available in this build of R4DIO.

    Args:
        None.

    Returns:
        The names: `sim`, `uhd` if R4DIO is built with the native UHD driver, then the
        SoapySDR modules installed (`null`, the empty device of SoapySDR, is always there).

    Raises:
        Nothing.

    Notes:
        The driver of a device is chosen by the key `driver` of its string, see
        [`radio_rx`][r4dio.radio.radio_rx].

    Examples:
        >>> print("sim" in r4.radio.drivers())
        True
    """
    return list(_cpp.radio_drivers())


def _parse_device(device: str) -> dict:
    """Checks a device string "driver=<name>,key=value,..." and returns its pairs."""
    pairs = {}
    for item in str(device).split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"device argument '{item.strip()}' is not of the form key=value.")
        k, v = item.split("=", 1)
        pairs[k.strip()] = v.strip()
    name = pairs.get("driver", "")
    if name not in drivers():
        raise ValueError(f"unknown radio driver '{name}' (device '{device}'); this build has: {', '.join(drivers())}.")
    return pairs


def _settings(**kw):
    return {k: (float(v) if k in ("freq", "rate", "gain", "bandwidth") else v) for k, v in kw.items() if v is not None}


def radio_rx(
    device: str,
    n: int,
    freq: Optional[float] = None,
    rate: Optional[float] = None,
    gain: Optional[float] = None,
    bandwidth: Optional[float] = None,
    antenna: Optional[str] = None,
    agc: Optional[bool] = None,
    dtype: Union[str, type, spu.dtype] = "float32",
    n_frames: int = 1,
    timeout: float = 2.0,
    max_frames: int = 0,
) -> spu.Socket:
    """Receives IQ samples from a radio device, `n` samples per frame.

    The device is given by a string of `key=value` pairs separated by commas, whose key
    `driver` names the driver; the other keys are passed to it. The settings left to `None`
    keep the value of the device. They can be changed while a `Sequence` or a `Pipeline`
    runs, from another thread: `y.task.module.freq = 101.1e6` is applied before the next
    frame.

    The module has no thread of its own: the device is read by the thread that runs the
    task, which waits for the samples. In a `Pipeline`, put the radio alone in the first
    stage, so that it reads the device while the other stages process the previous frames.
    The socket `ovf` tells when samples were lost because the chain was too slow.

    | Driver | Device | Keys |
    |--------|--------|------|
    | `sim` | simulated radio: a tone in noise | `tone` (frequency of the tone, Hz), `noise` (power of the noise), `realtime` (1: waits for the time the samples take at `rate`), `overflow` (an overflow every `overflow` frames), `seed`, `fm_dev` and `fm_freq` (frequency modulation of the tone by a sine of `fm_freq` Hz, deviation `fm_dev` Hz) |
    | `uhd` (native, see the installation) | USRP | the device address of UHD: `type`, `addr`, `serial`, `master_clock_rate`... |
    | a SoapySDR module (`rtlsdr`, `hackrf`, `plutosdr`, `uhd`...) | its devices | the keys of the module (`serial`, `hostname`...) |

    Every driver also takes the key `channel` (0 by default). `r4.radio.drivers()` lists
    the drivers of the installed build.

    The simulated tone has the amplitude $0.1 \\cdot 10^{g/20}$ for the gain $g$ (dB), and
    the frequency `tone - freq` in the signal: it follows the settings as a real radio would.

    Args:
        device: the device, e.g. `"driver=sim,tone=100e3"`.
        n: number of IQ samples per frame.
        freq: center frequency, Hz.
        rate: sampling rate, samples per second.
        gain: overall gain, dB.
        bandwidth: bandwidth of the analog filter, Hz.
        antenna: name of the antenna.
        agc: automatic gain control of the device, on or off.
        dtype: `float32` or `float64` (a numpy or StreamPU dtype, or its name).
        n_frames: number of frames per execution.
        timeout: the task raises an error if no sample comes for `timeout` seconds.
        max_frames: number of frames after which the module is done (0: never), which
            stops a `Sequence` or a `Pipeline` run with `exec()`.

    Returns:
        The IQ output socket `out`. Its task `receive` also has the output sockets `ovf`
        (int32: overflows met while receiving the frame) and `time` (float64: time of the
        first sample in seconds, as the device counts it, NaN if unknown).

    Raises:
        ValueError: unknown driver, malformed device string, or a size not positive.
        TypeError: if `dtype` is not `float32` or `float64`.
        streampu.exceptions.RuntimeError: the device cannot be opened (not found...).
        streampu.exceptions.InvalidArgument: the device has no such channel.
        streampu.exceptions.RuntimeError: at execution, no sample for `timeout` seconds,
            or an error of the device.

    Notes:
        Module `Radio_rx_<dtype>`, task `receive`. Building the module opens the device but
        receives nothing: the stream starts at the first execution. `stop()` ends the
        current frame (completed with zeros) and makes the module done, from any thread;
        `reset()` makes it ready again. `n_received` and `n_overflows` count the samples
        received and the overflows since the start. Not replicable, not clonable (it owns
        the device).

    Examples:
        >>> y = r4.radio_rx("driver=sim,tone=100e3", 1000, freq=0.0, rate=1e6)
        >>> rx = y.task.module
        >>> y.task.exec()
        >>> z = y.numpy.view(np.complex64)[0]
        >>> print(round(float(np.angle(np.mean(z[1:] * np.conj(z[:-1]))) / (2 * np.pi)), 3))
        0.1
        >>> rx.freq = 50e3  # applied before the next frame
        >>> y.task.exec()
        >>> z = y.numpy.view(np.complex64)[0]
        >>> print(round(float(np.angle(np.mean(z[1:] * np.conj(z[:-1]))) / (2 * np.pi)), 3))
        0.05
    """
    _check(n, timeout, max_frames)
    _parse_device(device)
    if n_frames < 1:
        raise ValueError("'n_frames' has to be positive.")
    cls = getattr(_cpp, f"Radio_rx_{_dtype_name(dtype)}")
    s = _settings(freq=freq, rate=rate, gain=gain, bandwidth=bandwidth, antenna=antenna, agc=agc)
    mdl = cls(int(n), str(device), timeout=float(timeout), max_frames=int(max_frames), **s)
    mdl.n_frames = int(n_frames)
    register(mdl.receive, called=False)
    return mdl.receive["out"]


def radio_tx(
    x: spu.Socket,
    device: str,
    freq: Optional[float] = None,
    rate: Optional[float] = None,
    gain: Optional[float] = None,
    bandwidth: Optional[float] = None,
    antenna: Optional[str] = None,
    agc: Optional[bool] = None,
    timeout: float = 2.0,
    max_frames: int = 0,
    iq: Optional[bool] = None,
):
    """Sends IQ samples to a radio device, frame after frame.

    The device and the settings are those of [`radio_rx`][r4dio.radio.radio_rx], and can
    also be changed while the chain runs. The task waits until the device has taken the
    whole frame.

    Args:
        x: IQ input socket, `float32` or `float64`.
        device: the device, e.g. `"driver=sim"`.
        freq: center frequency, Hz.
        rate: sampling rate, samples per second.
        gain: overall gain, dB.
        bandwidth: bandwidth of the analog filter, Hz.
        antenna: name of the antenna.
        agc: automatic gain control of the device, on or off.
        timeout: the task raises an error if the device takes no sample for `timeout`
            seconds.
        max_frames: number of frames after which the module is done (0: never).
        iq: `True` (the only possible mode); optional when `x` comes from an R4DIO module
            or is marked (`r4.as_iq`, `r4.array`).

    Returns:
        The task `send` of the module, bound to `x` but not executed: nothing is sent
        before the chain runs.

    Raises:
        ValueError: if `x` holds a real signal, unknown driver or malformed device string.
        TypeError: if `x` is not `float32` or `float64`.
        streampu.exceptions.RuntimeError: the device cannot be opened (not found...).
        streampu.exceptions.InvalidArgument: the device has no such channel.
        streampu.exceptions.RuntimeError: at execution, the device takes no sample for
            `timeout` seconds, or an error of the device.

    Notes:
        Module `Radio_tx_<dtype>`, task `send`, socket `in`. `n_sent` counts the samples
        sent; `stop()` and `reset()` as for [`radio_rx`][r4dio.radio.radio_rx]. Not
        replicable, not clonable.

    Examples:
        >>> x = r4.nco(1000, 0.01)
        >>> tx = r4.radio_tx(x, "driver=sim", freq=2.4e9, rate=1e6)
        >>> tx.exec()
        >>> print(tx.module.n_sent, tx.module.freq)
        1000 2400000000.0
    """
    if not resolve_iq(x, iq):
        raise ValueError(f"a radio sends IQ samples, the socket '{x.name}' holds a real signal.")
    _check(1, timeout, max_frames)
    _parse_device(device)
    cls = getattr(_cpp, f"Radio_tx_{_dtype_name(x.dtype)}")
    s = _settings(freq=freq, rate=rate, gain=gain, bandwidth=bandwidth, antenna=antenna, agc=agc)
    mdl = cls(n_samples(x, True), str(device), timeout=float(timeout), max_frames=int(max_frames), **s)
    mdl.n_frames = n_frames(x)
    register(mdl.send, called=False)
    mdl.send["in"].bind(x)
    return mdl.send
