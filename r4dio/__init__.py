"""R4DIO: Real-time Accelerated DSP and I/Q Operations.

Signal processing and SDR modules for StreamPU. A signal is either real (one value per
sample) or IQ (two interleaved values I, Q per sample) in float32 or float64 sockets.

    import streampu as spu
    import r4dio as r4

    y = r4.abs2(x, iq=True)
"""

from . import _cpp
from .filter import delay, fir, pad
from .operation import abs2

__version__ = "0.0.1"

__all__ = ["abs2", "delay", "fir", "pad"]
