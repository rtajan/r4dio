"""R4DIO: Real-time Accelerated DSP and I/Q Operations.

Signal processing and software-defined radio modules for StreamPU. A signal is either real
(one value per sample) or IQ (two interleaved values I, Q per sample) in `float32` or
`float64` sockets. Each function builds a module, connects it to its input socket and
returns its output socket:

    import streampu as spu
    import r4dio as r4

    x = r4.array(z)  # z: complex numpy array, x: IQ socket
    y = r4.fir(x, h)
"""

from . import _cpp, audio, bitseq, channels, demod, design, frontend, modem, monitor, multirate, ofdm, radio, sigmf, sources
from .audio import audio_out
from .channels import channel, evm, snr_m2m4
from .demod import am_demod, diff_demod, fm_demod, fsk_demod
from .filter import convolve, delay, farrow, fir, pad
from .frontend import dc_block, iq_balance, squelch
from .gain import agc, normalize
from .io import sink_file, source_file
from .mixing import nco, shift
from .modem import fsk_mod, ppm_demod, ppm_mod
from .monitor import stats
from .multirate import cic_decimate, cic_interpolate, decimate, interpolate, resample
from .ofdm import ofdm_demod, ofdm_mod, ofdm_sync
from .radio import radio_rx, radio_tx
from .operation import abs, abs2, add, angle, conj, div, imag, mul, mul_conj, real, select, sub, to_iq  # noqa: A004
from .bitseq import descramble, gold, lfsr, scramble
from .sources import chirp, noise
from .signal import array, as_iq, as_real, is_iq
from .spectral import fft, ifft, irfft, psd, rfft
from .sync import coarse_freq, costas, detect, gardner, pilot_sync

__version__ = "0.0.1"

__all__ = ["array", "as_iq", "as_real", "is_iq", "abs2", "abs", "angle", "real", "imag", "conj", "to_iq", "add", "sub", "mul", "div", "mul_conj", "select", "delay", "fir", "pad", "convolve", "farrow", "resample", "decimate", "interpolate", "shift", "nco", "normalize", "agc", "detect", "gardner", "coarse_freq", "pilot_sync", "costas", "design", "multirate", "fft", "ifft", "rfft", "irfft", "psd", "sink_file", "source_file", "radio_rx", "radio_tx", "radio", "ofdm_mod", "ofdm_demod", "ofdm_sync", "ofdm", "channel", "snr_m2m4", "evm", "channels", "stats", "monitor", "fm_demod", "am_demod", "fsk_demod", "diff_demod", "demod", "dc_block", "iq_balance", "squelch", "frontend", "cic_decimate", "cic_interpolate", "audio_out", "audio", "sigmf", "ppm_mod", "ppm_demod", "fsk_mod", "modem", "noise", "chirp", "sources", "lfsr", "gold", "scramble", "descramble", "bitseq"]
