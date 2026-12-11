"""Spectrum of an IQ signal with the FFT, and back with the inverse FFT."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:spectrum]
fs, n = 1.0e6, 1024  # 1 MHz, FFT of 1024 points: bins of fs / n = 976.5625 Hz
f1, f2 = 102 * fs / n, -256 * fs / n  # two tones on bins: 99.6 kHz and -250 kHz, 20 dB lower
t = np.arange(n) / fs
z = np.exp(2j * np.pi * f1 * t) + 0.1 * np.exp(2j * np.pi * f2 * t)

x = r4.array(z.astype(np.complex64))
w = r4.mul(x, r4.array(np.hanning(n).astype(np.float32)))  # Hann window (a real gain per sample)
p = r4.abs2(r4.fft(w))  # power per bin

power = 10 * np.log10(p.numpy[0] / p.numpy[0].max())  # dB, relative to the strongest bin
freqs = np.fft.fftfreq(n, 1 / fs)  # bin k: k fs / n, the second half being negative
for f in (f1, f2):
    print(f"{f / 1e3:7.1f} kHz: {power[np.argmin(np.abs(freqs - f))]:6.1f} dB")
#   99.6 kHz:    0.0 dB
# -250.0 kHz:  -20.0 dB
# --8<-- [end:spectrum]

at = lambda f: power[np.argmin(np.abs(freqs - f))]
assert np.argmax(power) == 102 and abs(at(f1)) < 1e-6 and abs(at(f2) + 20) < 0.05

# --8<-- [start:round_trip]
y = r4.ifft(r4.fft(x))  # numpy normalization: ifft(fft(x)) == x
print(np.max(np.abs(y.numpy.view(np.complex64) - z)) < 1e-5)  # True
# --8<-- [end:round_trip]

assert np.max(np.abs(y.numpy.view(np.complex64) - z)) < 1e-5
