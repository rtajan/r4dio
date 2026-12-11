"""CIC: a large decimation without multiplications, then a short FIR that finishes the job."""

import numpy as np

import r4dio as r4

fs = 2.048e6
t = np.arange(1 << 16) / fs

# --8<-- [start:cic]
# a wanted tone at 3 kHz and an interferer at 70 kHz, at 2.048 MHz
z = np.exp(2j * np.pi * 3e3 * t) + np.exp(2j * np.pi * 70e3 * t)
x = r4.array(z.reshape(8, -1), n_frames=8)

c = r4.cic_decimate(x, 32, stages=4)  # 2.048 MHz -> 64 kHz: the interferer aliases to 6 kHz
y = r4.decimate(c, 2)  # 64 kHz -> 32 kHz with a FIR

H = r4.multirate.cic_response(np.array([3e3, 70e3]) / fs, 32, 4)
print(np.round(20 * np.log10(H), 1))  # [ -0.1 -85.8] dB: the droop at 3 kHz, the alias rejection
w = y.numpy[-1].view(np.complex128)
S = np.abs(np.fft.fft(w)) ** 2
f = np.fft.fftfreq(w.size, 1 / 32e3)
level = 10 * np.log10(S[np.argmin(np.abs(f - 6e3))] / S.max())
print(f"alias at 6 kHz: {level:.0f} dB")  # alias at 6 kHz: -86 dB
# --8<-- [end:cic]
assert level < -80
