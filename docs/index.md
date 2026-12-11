# R4DIO

**R**eal-time **A**ccelerated **D**SP and **I**/Q **O**perations: signal processing and
software-defined radio modules for [StreamPU](https://github.com/aff3ct/streampu), used
from Python with pyStreamPU.

R4DIO handles **real** and **complex (IQ)** signals in the same way, in `float32` or
`float64`. Each function builds a StreamPU module, connects it and returns its output, so a
processing chain reads like numpy code, and runs as a StreamPU sequence or pipeline on
several threads.

```python
--8<-- "quickstart.py:quickstart"
```

## What is in R4DIO

| Family | Functions | Guide |
|--------|-----------|-------|
| Signals | `array`, `as_iq`, `as_real`, `is_iq` | [Concepts](concepts.md) |
| Filters | `fir`, `delay`, `pad`, `convolve` | [Filters](guides/filters.md) |
| Fourier transforms | `fft`, `ifft`, `rfft`, `irfft` | [Fourier transforms](guides/spectral.md) |
| Synchronization | `detect`, `gardner`, `coarse_freq`, `pilot_sync`, `costas` | [Synchronization](guides/sync.md) |
| Radio front end | `design.rrc`, `resample`, `decimate`, `interpolate`, `nco`, `shift`, `farrow`, `normalize`, `agc` | [Radio front end](guides/radio.md) |
| Operations | `abs`, `abs2`, `angle`, `real`, `imag`, `conj`, `to_iq`, `add`, `sub`, `mul`, `div`, `mul_conj` | [Operations](guides/operations.md) |
| Files | `source_file`, `sink_file` | [Files of samples](guides/files.md) |

R4DIO is young: the families above grow step by step (multirate filters, FFT,
synchronization, radios and files...). Every function of this site is tested, and so is
every example: the code shown here is the code that runs in the tests.

## Where to start

- [Installation](install.md)
- [Concepts](concepts.md): real and IQ signals, frames, memory and threads. Read it once.
- The [guides](guides/filters.md) show each family with complete examples.
- The [API reference](reference/index.md) details every function.
