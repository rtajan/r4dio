# OFDM

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

An OFDM signal carries values (QAM symbols, pilots) on subcarriers:
[`ofdm_mod`](../reference/ofdm.md#r4dio.ofdm.ofdm_mod) places them and adds a cyclic prefix,
[`ofdm_demod`](../reference/ofdm.md#r4dio.ofdm.ofdm_demod) gives them back. Nothing in these
modules is tied to a standard: the FFT size, the prefix, the subcarriers used, the pilots
and the preamble are parameters.

## A transmitter

Frames of a preamble and 10 OFDM symbols of 52 subcarriers, with a pilot on every sixth
subcarrier:

```python
--8<-- "ofdm_link.py:transmitter"
```

## A receiver

The channel of the example has three paths, a frequency offset of 0.3 subcarrier, a noise
at 25 dB and an unknown start.
[`ofdm_sync`](../reference/ofdm.md#r4dio.ofdm.ofdm_sync) aligns the frames on the preamble
(Schmidl-Cox) and corrects the frequency offset;
[`channel_estimate`](../reference/ofdm.md#r4dio.ofdm.channel_estimate) interpolates the
channel between the pilots, [`equalize`](../reference/ofdm.md#r4dio.ofdm.equalize) removes
it, and [`select`](../reference/operations.md#r4dio.operation.select) keeps the data:

```python
--8<-- "ofdm_link.py:receiver"
```

The QPSK values come out with an EVM of about 9 %.

## Spectrum

[`psd`](../reference/spectral.md#r4dio.spectral.psd) estimates the power spectral density
of each frame (Welch's method, as `scipy.signal.welch`), averaged from frame to frame: the
spectrum of a radio, of an OFDM signal...
