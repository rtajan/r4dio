# Demodulation and front end

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

The bricks of a receiver after the radio: the corrections of its front end
([`dc_block`](../reference/frontend.md#r4dio.frontend.dc_block),
[`iq_balance`](../reference/frontend.md#r4dio.frontend.iq_balance)), a gate on the power
([`squelch`](../reference/frontend.md#r4dio.frontend.squelch)), the pulse-position and
frequency-shift modulators ([`ppm_mod`](../reference/modem.md#r4dio.modem.ppm_mod),
[`fsk_mod`](../reference/modem.md#r4dio.modem.fsk_mod)), and the demodulators of
analog and frequency modulations ([`fm_demod`](../reference/demod.md#r4dio.demod.fm_demod),
[`am_demod`](../reference/demod.md#r4dio.demod.am_demod),
[`fsk_demod`](../reference/demod.md#r4dio.demod.fsk_demod),
[`diff_demod`](../reference/demod.md#r4dio.demod.diff_demod)). Each one keeps its state from
frame to frame, so a long signal cut into frames gives the same output as in one piece.

## DC offset and IQ imbalance

A direct-conversion receiver, as most SDRs, leaves a DC offset (its local oscillator leaks
into the band) and an imbalance of gain and phase between its I and Q branches, which puts a
mirror image of the band around 0 Hz. `dc_block` removes the mean; `iq_balance` then makes
Q orthogonal to I and of the same power, from the moments $E[I^2]$, $E[Q^2]$ and $E[IQ]$: it
needs no reference, only a signal whose I and Q are alike (a modulation, the noise).

```python
--8<-- "receiver.py:frontend"
```

The image rejection is the ratio of the tone to its mirror: about 20 dB for this front end,
70 dB once corrected. The estimates of the imbalance are on the module
(`gain_error`, `phase_error`).

## AM

`am_demod` takes the envelope $|x[t]|$ and divides it by its mean, the amplitude of the
carrier, which it tracks: the output is the message times the modulation index, whatever
the level, the phase or a small frequency offset of the carrier.

```python
--8<-- "receiver.py:am"
```

## FM

`fm_demod` is the discriminator $\arg(x[t]\, x^*[t-1])$, the phase step between two
samples, scaled so that the deviation gives $\pm 1$, with the optional de-emphasis of the
broadcast receivers (`tau`, 50 µs in Europe, 75 µs in America). See the
[FM receiver](devices.md#an-fm-receiver), which plays the sound with
[`audio_out`](../reference/audio.md#r4dio.audio.audio_out).

## FSK

[`fsk_mod`](../reference/modem.md#r4dio.modem.fsk_mod) gives each symbol $\pm 1$ the tone
$\pm \Delta f$, with a phase that never jumps (CPFSK). `fsk_demod` averages the
instantaneous frequency over each symbol: the tones $\pm \Delta f$ give $\pm 1$, the soft
bits. It is non-coherent, so a carrier offset small before the deviation only shifts the
values:

```python
--8<-- "receiver.py:fsk"
```

The frames have to start on a symbol; [`detect`](../reference/sync.md#r4dio.sync.detect)
finds a preamble first.

## GMSK and differential detection

[`diff_demod`](../reference/demod.md#r4dio.demod.diff_demod) reads, once per symbol, the
phase turned over one or several symbols. It demodulates the differential PSK, and the
continuous-phase modulations such as GMSK, where each bit turns the phase by about
$\pm\pi/2$: over one bit its sign is the bit; over two bits, the phase is about $\pm\pi$
or 0, whether the two bits are equal or not, which is less sensitive to the interference
between bits of a narrow Gaussian filter (here BT = 0.3) and directly undoes a NRZI coding.
`fsk_mod` makes the GMSK: a deviation of a quarter of the bit rate ($h = 1/2$) and `bt`.
Like `fsk_demod`, it needs neither the phase nor, if small, the frequency of the carrier.
A low-pass filter at about the bit rate comes first:

```python
--8<-- "receiver.py:gmsk"
```

## PPM

In binary pulse-position modulation, each bit is a pulse in the first half of its time (a
1) or in the second (a 0). [`ppm_mod`](../reference/modem.md#r4dio.modem.ppm_mod) makes the
pulses from bits stored as reals (0 or 1);
[`ppm_demod`](../reference/modem.md#r4dio.modem.ppm_demod) compares the energies of the two
halves, so it needs neither the phase nor the amplitude of the carrier:

```python
--8<-- "receiver.py:ppm"
```

## Squelch and energy detection

`squelch` tracks the power and lets the signal through while it is above a level, with a
hysteresis so that it does not flicker. Its sockets `open` and `power` (dB) tell, for each
frame, whether something was received: an energy detector.

```python
--8<-- "receiver.py:squelch"
```
