"""A phase-locked loop: the costas loop with M = 1 locks on a pilot tone and recovers it clean."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)
fs = 240e3  # samples per second
n = 4800  # samples per frame: 20 ms

# --8<-- [start:pll]
# a pilot tone at 19 kHz + 3 Hz of drift, in a strong noise, cut into frames
t = np.arange(50 * n) / fs
tone = np.exp(2j * np.pi * (19e3 + 3.0) * t + 0.8j)
x = (tone + 0.5 * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))).astype(np.complex64)
src = r4.array(x[:n].copy())
with spu.sequence() as seq:
    y = r4.costas(src, 1, nu0=19e3 / fs, bandwidth=0.001)  # M = 1: the PLL, started at 19 kHz
for k in range(50):
    src.numpy[:] = x[k * n : (k + 1) * n].view(np.float32).reshape(1, -1)
    seq.exec_n_times(1)
print(f"{y.task.module.nu * fs:.0f} Hz")  # about 19003 Hz
z = y.numpy.view(np.complex64)[0]  # the tone brought to 0 Hz and phase 0: its mean is the amplitude
print(f"{abs(np.mean(z)):.2f} {np.angle(np.mean(z)):.2f}")  # about 1.00 -0.01
# --8<-- [end:pll]
assert abs(abs(np.mean(z)) - 1) < 0.05 and abs(np.angle(np.mean(z))) < 0.05
assert abs(y.task.module.nu * fs - 19003) < 20
