"""Low-pass filtering of an IQ signal: a wanted tone and an interferer, the interferer is removed."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:lowpass]
fs = 1.0e6  # sampling frequency (Hz)
n = 4160  # samples per frame
t = np.arange(n) / fs
f1, f2 = 31.25e3, 312.5e3  # wanted tone, interferer (on bins of a 4096-point FFT)
signal = np.exp(2j * np.pi * f1 * t) + 0.5 * np.exp(2j * np.pi * f2 * t)

# Windowed-sinc low-pass filter, cut-off at 100 kHz, 63 coefficients
L, fc = 63, 100e3
k = np.arange(L) - (L - 1) / 2
h = 2 * fc / fs * np.sinc(2 * fc / fs * k) * np.hamming(L)

x = r4.array(signal.astype(np.complex64))  # IQ socket, float32
y = r4.fir(x, h)

z = y.numpy[0].view(np.complex64)  # back to complex numbers
spectrum = np.abs(np.fft.fft(z[-4096:])) / 4096  # last 4096 samples: after the transient
freqs = np.fft.fftfreq(4096, 1 / fs)
for f0 in (f1, f2):
    print(f"{f0 / 1e3:6.2f} kHz: {spectrum[np.argmin(np.abs(freqs - f0))]:.3f}")
#  31.25 kHz: 0.999  (kept)
# 312.50 kHz: 0.000  (removed)
# --8<-- [end:lowpass]

at = lambda f0: spectrum[np.argmin(np.abs(freqs - f0))]
assert abs(at(f1) - 1.0) < 0.01
assert at(f2) < 1e-3
