# Channels, SNR and test signals

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

To test a receiver without a radio, [`channel`](../reference/channels.md#r4dio.channels.channel)
applies what a real link does to a signal: a gain, a phase and a carrier frequency offset, a
phase noise (the drift of the oscillators) and a white Gaussian noise. Its state goes on from
frame to frame, so the impairments are continuous over a long run, and the same `seed` gives
the same noise. [`snr_m2m4`](../reference/channels.md#r4dio.channels.snr_m2m4) measures the
signal-to-noise ratio of the received symbols, and [`evm`](../reference/channels.md#r4dio.channels.evm)
their EVM and MER once they are synchronized.

## A simulated link

Frames of 1000 QPSK symbols at 10 dB, with a small frequency offset, a phase and a phase
noise. The noise power is then raised to 1 (0 dB) while the sequence runs:

```python
--8<-- "channels.py:link"
```

`noise`, `gain` and `nu` are read at the start of each frame: they can be changed between
two executions, or from another thread while a pipeline runs (from a slider of spulse, for
instance). `snr=` sets the noise for a signal of power 1 before the gain,
$\sigma^2 = g^2\, 10^{-\mathrm{SNR}/10}$; [`normalize`](../reference/gain.md#r4dio.gain.normalize)
brings a signal to that power first.

## Blind SNR estimation

The M2M4 estimator uses only the second and fourth moments of the samples, so it needs
neither the symbols nor the carrier: it can sit before the synchronization, on one sample
per symbol, and it does not change the samples it reads. It assumes a constant modulus
(M-PSK) and a circular Gaussian noise; it is biased for QAM, and below about 0 dB its
spread grows. With `alpha` < 1 the moments are averaged over several frames, which steadies
the estimate of short frames.

The estimate of each frame is on the sockets `snr` (dB), `signal` and `noise` of the task,
so that a probe or a breakpoint can read it, and the last one on the module
(`e.task.module.snr`).

## Fading

A mobile link adds a fading: the paths reflected around the receiver add up with phases
that turn as it moves, and the received power fades by tens of dB, every half wavelength.
`fading="rayleigh"` multiplies the signal by such a gain (one path, Clarke's model: power 1,
a Doppler spectrum up to `doppler` $f_d = v f_c / (c f_s)$ in cycles per sample);
`fading="rice"` adds a line-of-sight path of `k_factor` times the power of the others,
which makes the fades shallower. The gain changes over about $0.4 / f_d$ samples (the
coherence time), continuously from frame to frame:

```python
--8<-- "channels.py:fading"
```

The fading is flat (one gain for all the frequencies of the signal): it fits signals
narrower than the coherence bandwidth of the channel. For a frequency-selective channel,
convolve with the impulse response first ([`fir`](../reference/filters.md#r4dio.filter.fir)).

## EVM and MER

Once the symbols are synchronized (gain, frequency and phase corrected),
[`evm`](../reference/channels.md#r4dio.channels.evm) compares each one with the nearest
point of the constellation: the error vector magnitude (EVM, rms, relative to the mean
power of the constellation) and the modulation error ratio (MER, in dB) are the figures
of merit of a transmitter or of a receiver chain. In white Gaussian noise, the MER is the
SNR, for any constellation, as long as the decisions are right; at low SNR the wrong
decisions make it optimistic, the more so as the constellation is dense:

```python
--8<-- "channels.py:evm"
```

Like `snr_m2m4`, it lets the symbols through, and gives its measures on the sockets `evm`,
`mer` and `peak` of its task, and on its module.

## Test signals

[`chirp`](../reference/sources.md#r4dio.sources.chirp) sweeps the frequency linearly
from `f0` to `f1`, again and again, with a continuous phase: through a filter or a radio, the
magnitude of the output along the sweep is the frequency response.
[`noise`](../reference/sources.md#r4dio.sources.noise) is a white Gaussian noise, real or
circular IQ, whose power can change while running.

```python
--8<-- "channels.py:sources"
```
