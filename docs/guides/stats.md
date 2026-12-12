# Measuring estimators

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

A synchronizer or an estimator is judged by the statistics of its error over many frames,
as a decoder is judged by its bit and frame error rates.
[`stats`](../reference/monitor.md#r4dio.monitor.stats) is the monitor for real values: it
ends a chain, accumulates $e = v - \mathrm{ref}$ frame after frame, and gives a
[`Summary`](../reference/monitor.md#r4dio.monitor.Summary): count, mean (the bias when
`ref` is the true value), variance, MSE, min, max and, with `bins` and `range`, a
histogram and its quantiles.

## Frequency estimators against the Cramér-Rao bound

The whole measurement is a chain of R4DIO: a frame of 32 pilots, the test
[`channel`](../reference/channels.md#r4dio.channels.channel) (a new noise at each frame),
[`pilot_sync`](../reference/sync.md#r4dio.sync.pilot_sync), and the monitor on its `nu`
socket. The ratio of the MSE to the bound
[`crb_frequency`](../reference/monitor.md#r4dio.monitor.crb_frequency) tells how far each
estimator is from the best possible:

```python
--8<-- "estimators.py:crb"
```

The three estimators stay within 10 % of the bound from 5 dB on. Below, each one meets its
threshold: Mengali and Morelli, then Rife and Boorstyn, give outliers (a phase difference
that wraps, a wrong peak of the periodogram) that multiply their MSE, while Luise and
Reggiannini, whose range is narrow, degrades more slowly for this small offset.

![MSE of the three frequency estimators and the Cramér-Rao bound, 32 pilots](../assets/frequency_crb.svg)

## Bias and spread of the SNR estimator

With a histogram, the monitor also gives quantiles, here the interval that holds 90 % of
the estimates of [`snr_m2m4`](../reference/channels.md#r4dio.channels.snr_m2m4) on frames
of 1000 QPSK symbols:

```python
--8<-- "estimators.py:snr"
```

![Error of snr_m2m4: median, bias and interval of 90 % of the estimates](../assets/snr_m2m4.svg)

The figures of this page are measured by `docs/figures.py` with the same chains, over more
points (it needs matplotlib, in the extra `docs`).

## Several threads

The monitor is replicable: in a `Sequence` of several threads or in a stage of a
`Pipeline`, each thread accumulates its share in its own copy.
`monitor.attach(runtime)` tells the monitor where its copies are, and `summary()` merges
them: exactly for the count, the moments, the extrema and the histogram, so the merged
statistics are those of all the values together. The quantiles are as accurate as the
width of a bin.

```python
with spu.sequence(n_threads=4) as seq:  # 4 threads
    x = ...  # chain of replicable modules, ending in y
    mon = r4.stats(y, ref=0.0, bins=100, range=(-1, 1))
mon.attach(seq)
seq.exec_n_times(1000)
print(mon.summary())
```
