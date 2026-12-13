# R4DIO

**R**eal-time **A**ccelerated **D**SP and **I**/Q **O**perations: signal processing and
software-defined radio modules for [StreamPU](https://github.com/aff3ct/streampu), used
from Python with pyStreamPU.

R4DIO handles **real** and **complex (IQ)** signals in the same way, in `float32` or
`float64`. Each function builds a StreamPU module, connects it and returns its output, so a
processing chain reads like numpy code, and runs as a StreamPU sequence or pipeline on
several threads:

```python
--8<-- "quickstart.py:quickstart"
```

## A receiver in a few lines

A QPSK signal through a channel (carrier offset, phase, noise), then a whole receiver:
matched filter, symbol timing, frequency, frame synchronization, phase, and the quality of
the symbols. The transmitter is plain numpy; the receiver is a StreamPU sequence that runs
frame after frame, as it would behind a radio:

```python
--8<-- "showcase.py:showcase"
```

## What is in R4DIO

| Family | Functions | Guide |
|--------|-----------|-------|
| Signals | `array`, `as_iq`, `as_real`, `is_iq` | [Concepts](concepts.md) |
| Operations | `abs`, `abs2`, `angle`, `real`, `imag`, `conj`, `to_iq`, `add`, `sub`, `mul`, `div`, `mul_conj`, `select` | [Operations](guides/operations.md) |
| Filters | `fir`, `delay`, `pad`, `convolve`, `farrow`, `r4.design` | [Filters](guides/filters.md) |
| Fourier transforms | `fft`, `ifft`, `rfft`, `irfft`, `psd` | [Fourier transforms](guides/spectral.md) |
| Radio front end | `resample`, `decimate`, `interpolate`, `cic_decimate`, `cic_interpolate`, `nco`, `shift`, `normalize`, `agc` | [Radio front end](guides/radio.md) |
| Synchronization | `detect`, `gardner`, `coarse_freq`, `pilot_sync`, `costas` | [Synchronization](guides/sync.md) |
| Demodulation and front end | `fm_demod`, `am_demod`, `fsk_demod`, `diff_demod`, `fsk_mod`, `ppm_mod`, `ppm_demod`, `dc_block`, `iq_balance`, `squelch` | [Demodulation](guides/receiver.md) |
| Binary sequences | `lfsr`, `gold`, `scramble`, `descramble` (additive or self-synchronizing), `bitseq.barker` | [Binary sequences](guides/bitseq.md) |
| OFDM | `ofdm_mod`, `ofdm_demod`, `ofdm_sync`, `r4.ofdm` | [OFDM](guides/ofdm.md) |
| Channels and measures | `channel`, `snr_m2m4`, `evm`, `noise`, `chirp` | [Channels](guides/channels.md) |
| Statistics | `stats`, `r4.monitor` | [Measuring estimators](guides/stats.md) |
| Files | `source_file`, `sink_file`, `r4.sigmf` | [Files of samples](guides/files.md) |
| Radios and sound | `radio_rx`, `radio_tx`, `audio_out` | [Radio devices](guides/devices.md) |

R4DIO is generic: no standard is built in. Known symbols, polynomials, constellations and
filters are parameters, so the same modules serve DVB-S2, 5G NR, AIS, ADS-B or a waveform
of your own. Channel coding and the classical modulations come from
[AFF3CT](https://github.com/aff3ct/aff3ct) through pyAFF3CT, on the same StreamPU sockets.

Every function of this site is tested, against numpy, scipy or the code it replaces, and
so is every example: the code shown here is the code that runs in the tests.

## Where to start

- [Installation](install.md)
- [Concepts](concepts.md): real and IQ signals, frames, memory and threads. Read it once.
- The [guides](guides/filters.md) show each family with complete examples.
- The [API reference](reference/index.md) details every function.
