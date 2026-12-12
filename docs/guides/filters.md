# Filters

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

## Filtering with a FIR

[`fir`](../reference/filters.md#r4dio.filter.fir) filters a real or IQ signal with real coefficients. Here,
a low-pass filter keeps a wanted tone and removes an interferer, in an IQ signal sampled at
1 MHz:

```python
--8<-- "lowpass.py:lowpass"
```

The filter keeps its memory across frames, see [Frames and memory](../concepts.md#frames-and-memory).

## Delaying a signal

[`delay`](../reference/filters.md#r4dio.filter.delay) delays by an integer number of samples, which may exceed
the frame size:

```python
--8<-- "delay_and_padding.py:delay"
```

With `max_delay`, the delay can change while the sequence runs, between 0 and `max_delay`
(`y.task.module.n_delay = k`, from the next frame), to align two branches whose lag is
measured on the fly. A fractional delay is the job of
[`farrow`](../reference/filters.md#r4dio.filter.farrow): parabolic by default, cubic
(Lagrange) with `order=3`, closer to the ideal delay for a signal less oversampled.

## Convolving each frame

[`convolve`](../reference/filters.md#r4dio.filter.convolve) convolves each frame alone,
from zeros, as `numpy.convolve` (modes `full`, `same`, `valid`), by fixed coefficients or
by another signal; unlike `fir`, it has no memory between frames:

```python
--8<-- "delay_and_padding.py:convolve"
```

## Padding each frame

[`pad`](../reference/filters.md#r4dio.filter.pad) lengthens each frame with a constant value, for instance
before an FFT of a larger size:

```python
--8<-- "delay_and_padding.py:pad"
```
