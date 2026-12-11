"""Rational resampling, NCO and AGC."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:resample]
fs = 48000.0
x = r4.nco(480, 1000.0, fs=fs, n_frames=4)  # a 1 kHz tone at 48 kHz, 4 frames of 10 ms
y = r4.resample(x, 2, 3)  # 48 kHz * 2 / 3 = 32 kHz: 320 samples per frame
print(y.numpy.shape)  # (4, 640): 4 frames of 320 IQ samples

z = y.numpy.view(np.complex64).ravel()[100:]  # past the delay of the filter
f = np.angle(np.mean(z[1:] * np.conj(z[:-1]))) / (2 * np.pi) * 32000
print(f"{f:.1f} Hz")  # 1000.0 Hz
# --8<-- [end:resample]

assert y.numpy.shape == (4, 640) and abs(f - 1000) < 0.1

# --8<-- [start:agc]
rng = np.random.default_rng(1)
level = np.repeat([0.01, 1.0], 2000)  # a weak signal, then a strong one
s = (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) * level
x = r4.array(s.astype(np.complex64).reshape(2, 2000), n_frames=2)
y = r4.agc(x, power=1.0, alpha=0.01)  # time constant: 1 / alpha = 100 samples

p = np.abs(y.numpy.view(np.complex64)) ** 2
print(np.round(p[:, 1000:].mean(axis=1), 1))  # about 1 on both frames: [1. 1.]
# --8<-- [end:agc]

assert np.all(np.abs(p[:, 1000:].mean(axis=1) - 1) < 0.2)

# --8<-- [start:live]
x = r4.nco(1000, 0.01)
mdl = x.task.module
mdl.nu = 0.02  # the next execution uses the new frequency, from the current phase
x.task.exec()
# --8<-- [end:live]

z = x.numpy.view(np.complex64).ravel()
assert np.allclose(np.angle(z[1:] * np.conj(z[:-1])), 2 * np.pi * 0.02, atol=1e-5)
