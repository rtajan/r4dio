# Fourier transforms

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

[`fft`](../reference/spectral.md#r4dio.spectral.fft) transforms each frame, of size the
number of samples per frame; [`ifft`](../reference/spectral.md#r4dio.spectral.ifft),
[`rfft`](../reference/spectral.md#r4dio.spectral.rfft) and
[`irfft`](../reference/spectral.md#r4dio.spectral.irfft) follow `numpy.fft`, normalization
included (`norm`). They are computed by [pocketfft](https://github.com/mreineck/pocketfft),
the FFT library of numpy and scipy, and have no memory: they are replicable.

## Spectrum of a signal

A window, the FFT, then the power of each bin:

```python
--8<-- "spectrum.py:spectrum"
```

Bin $k$ is the frequency $k f_s / n$; the second half of the bins holds the negative
frequencies, as with `numpy.fft.fftfreq`.

## Back to the signal

```python
--8<-- "spectrum.py:round_trip"
```

## Real signals

`rfft` computes only the $n/2 + 1$ bins of the positive frequencies of a real signal,
about twice as fast as `fft`; `irfft` gives the real signal back.

## Speed

Measured on an Apple M4 Pro, one core, `float32` IQ, time per FFT, the sequence included:

| Size | `r4.fft` | FFTW 3.3.10 (`FFTW_MEASURE`) |
|------|----------|------------------------------|
| 256 | 0.81 µs | 0.58 µs |
| 1024 | 3.6 µs | 3.1 µs |
| 4096 | 17 µs | 15 µs |
| 65536 | 498 µs | 623 µs |
| 1000 | 4.5 µs | 3.7 µs |

A 1024-point FFT in 3.6 µs is more than 280 M samples/s on one core.
