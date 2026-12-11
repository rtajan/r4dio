# Radio front end

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

These modules build the front end of a transmitter or a receiver: coefficients of filters,
change of sampling rate, oscillator and frequency shift, fractional delay, gain control.
All but [`normalize`](../reference/gain.md#r4dio.gain.normalize) keep a memory from one
frame to the next (phase, previous samples, power estimate): a signal cut into frames is
processed as one continuous signal, and they are not replicable.

## A QPSK link

The transmitter shapes the symbols with a root raised cosine
([`r4.design.rrc`](../reference/design.md#r4dio.design.rrc)) while interpolating, then puts
them on a carrier:

```python
--8<-- "qpsk_link.py:transmitter"
```

The receiver does the opposite: back to baseband, matched filter, gain, one sample per
symbol.

```python
--8<-- "qpsk_link.py:receiver"
```

## Changing the sampling rate

[`resample`](../reference/multirate.md#r4dio.multirate.resample) changes the rate by a
ratio `up / down`, with a polyphase filter that computes only the products needed;
[`decimate`](../reference/multirate.md#r4dio.multirate.decimate) and
[`interpolate`](../reference/multirate.md#r4dio.multirate.interpolate) are the cases
`up = 1` and `down = 1`. Without `h`, the anti-aliasing filter is the one of
`scipy.signal.resample_poly`.

```python
--8<-- "resampling.py:resample"
```

For a large factor right after the radio, a CIC filter
([`cic_decimate`](../reference/multirate.md#r4dio.multirate.cic_decimate)) decimates without
multiplications; its passband droops and its rejection is limited near the band edge
([`cic_response`](../reference/multirate.md#r4dio.multirate.cic_response)), so a short FIR
after it finishes the job:

```python
--8<-- "cic.py:cic"
```

## Gain

[`normalize`](../reference/gain.md#r4dio.gain.normalize) scales each frame on its own;
[`agc`](../reference/gain.md#r4dio.gain.agc) follows the level sample by sample:

```python
--8<-- "resampling.py:agc"
```

## Changing a parameter while running

The frequency of [`nco`](../reference/mixing.md#r4dio.mixing.nco) and
[`shift`](../reference/mixing.md#r4dio.mixing.shift) (property `nu`, in cycles per sample)
and the fractional delay of [`farrow`](../reference/filters.md#r4dio.filter.farrow)
(property `mu`) can be changed while the sequence runs, from another thread: the new value
applies from the next frame, without a jump of phase.

```python
--8<-- "resampling.py:live"
```
