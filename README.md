# R4DIO

**R**eal-time **A**ccelerated **D**SP and **I**/Q **O**perations: signal processing and
software-defined radio for [StreamPU](https://github.com/aff3ct/streampu), written in C++
and used from Python like numpy.

Each R4DIO function builds a StreamPU module, connects it to its input and returns its
output. A receiver reads like a few lines of numpy, and it runs as a StreamPU sequence or
pipeline: frame after frame, on several threads, in real time behind a radio.

- **Real and IQ signals alike**, in `float32` or `float64`: the same function handles both.
- **Fast**: C++ modules, optimized and measured (on one core, a Gardner loop up to
  160 Msymbols/s, a LFSR at 5 Gbit/s); StreamPU spreads them over threads.
- **Generic**: no standard built in. Known symbols, polynomials, constellations and
  filters are parameters, so the same modules serve DVB-S2, 5G NR, AIS, ADS-B or your own
  waveform.
- **Tested and documented**: every function is compared with numpy, scipy or the code it
  replaces, and every example of the documentation runs in the tests.

## A receiver in a few lines

A QPSK signal through a channel (carrier offset, phase, noise), then a whole receiver:
matched filter, symbol timing, frequency, frame synchronization, phase, and the quality of
the symbols.

```python
import numpy as np
import streampu as spu

import r4dio as r4

# a transmitter, in numpy: QPSK frames of 1000 symbols with a preamble and a postamble
rng = np.random.default_rng(0)
qpsk = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
pre, post = qpsk[rng.integers(0, 4, (2, 32))]  # 2 x 32 known symbols
frames = qpsk[rng.integers(0, 4, (60, 1000))]
frames[:, :32], frames[:, 968:] = pre, post
h = r4.design.rrc(0.35, 4, 8)  # root raised cosine, 4 samples per symbol
tx = np.convolve(np.kron(frames.ravel(), [1, 0, 0, 0]), h)[: frames.size * 4]
tx.astype(np.complex64).tofile("tx.cf32")

# the receiver, in R4DIO: a StreamPU sequence, run frame after frame
with spu.sequence() as seq:
    x = r4.source_file("tx.cf32", 4000)  # frames of 4000 IQ samples
    x = r4.channel(x, snr=15, nu=1e-3, phase=0.5, seed=1)  # carrier offset, phase, noise
    y = r4.normalize(r4.fir(x, h))  # matched filter
    s = r4.gardner(y, 4)  # symbol timing: 1000 symbols per frame
    s = r4.coarse_freq(s, 4, alpha=0.2)  # blind frequency estimate (4th power)
    known = [(0, pre), (968, post)]  # (position, symbols) of the known fields
    f = r4.detect(s, known, threshold=0.5)  # frames aligned on the known symbols
    z = r4.pilot_sync(f, known, method="fine")  # residual frequency and phase
    m = r4.evm(z, qpsk, alpha=0.1)  # quality of the symbols

seq.exec()  # until the end of the file
print(f"MER {m.task.module.mer:.1f} dB")  # MER 14.5 dB, for an SNR of 15 dB
```

## What is in R4DIO

| Family | Functions |
|--------|-----------|
| Signals and operations | `array`, `as_iq`, `as_real`, `abs`, `abs2`, `angle`, `conj`, `add`, `mul`, `mul_conj`, `select`... |
| Filters and sampling rate | `fir`, `delay`, `pad`, `convolve`, `farrow`, `resample`, `decimate`, `interpolate`, `cic_decimate`, `cic_interpolate`, `r4.design` (low-pass, RRC...) |
| Mixing and gain | `nco`, `shift`, `normalize`, `agc` |
| Spectrum | `fft`, `ifft`, `rfft`, `irfft`, `psd` |
| Synchronization | `detect` (correlation, differential, Chiani, joint frequency search), `gardner`, `coarse_freq`, `pilot_sync`, `costas` (and PLL) |
| Demodulation | `fm_demod`, `am_demod`, `fsk_demod`, `diff_demod` (DPSK, GMSK), `ppm_mod`, `ppm_demod` |
| Binary sequences | `lfsr`, `gold`, `scramble`, `descramble` |
| OFDM | `ofdm_mod`, `ofdm_demod`, `ofdm_sync`, channel estimation and equalization |
| Channels and measures | `channel` (offsets, phase noise, Rayleigh or Rice fading, noise), `snr_m2m4`, `evm`, `stats` |
| Front end | `dc_block`, `iq_balance`, `squelch` |
| Radios and files | `radio_rx`, `radio_tx` (SoapySDR, UHD, simulated), `source_file`, `sink_file`, SigMF, `audio_out` |

Channel coding and the classical modulations (CRC, LDPC, polar codes, QAM...) come from
[AFF3CT](https://github.com/aff3ct/aff3ct) through pyAFF3CT, on the same StreamPU sockets.

## Documentation

The guide and the API reference: <https://rtajan.pages.bordeaux-inp.fr/r4dio>, or locally
`mkdocs serve` after `pip install ".[docs]"`. Start with the *Concepts* page (real and IQ
signals, frames, memory and threads).

## Installation

R4DIO is not on PyPI yet: it is built from its sources (a C++20 compiler and CMake are
needed), against the pyStreamPU it runs with.

```bash
python -m venv .venv
.venv/bin/pip install "streampu @ git+https://github.com/rtajan/pystreampu.git@d40e3982f68cf605c1218ab003e7090f6d2dfb08"
.venv/bin/pip install numpy scikit-build-core "pybind11>=3.0.4,<3.1"  # pyStreamPU's ABI
.venv/bin/pip install --no-build-isolation --no-deps .
.venv/bin/pip install pytest scipy && .venv/bin/pytest  # optional: the tests
```

Radios: SoapySDR (RTL-SDR, HackRF, Pluto, LimeSDR, USRP...) when it is found at build time,
the native UHD driver with `-C cmake.define.R4DIO_UHD=ON`; see the installation page of
the documentation.

## License and credits

MIT (see `LICENSE`; the third-party code of the wheels is listed in
`THIRD_PARTY_NOTICES.md`). R4DIO is written by Romain Tajan; many modules are rewritten
from earlier projects, whose authors are credited in [AUTHORS.md](AUTHORS.md).
