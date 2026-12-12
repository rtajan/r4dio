"""Channels: a QPSK signal through a test channel, and the blind estimation of its SNR."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)
n_sym = 1000  # symbols per frame
sym = np.exp(1j * np.pi / 2 * rng.integers(0, 4, (20, n_sym)) + 1j * np.pi / 4).astype(np.complex64)
sym.tofile("tx.cf32")

# --8<-- [start:link]
with spu.sequence() as seq:  # the chain is described here, and run later
    x = r4.source_file("tx.cf32", n_sym)
    y = r4.channel(x, snr=10.0, nu=1e-4, phase=0.5, phase_noise=0.002, seed=1)
    e = r4.snr_m2m4(y, alpha=0.2)  # blind: before any synchronization
    r4.sink_file(e, "rx.cf32")

seq.exec_n_times(10)
snr_10 = e.task.module.snr
print(f"{snr_10:.1f} dB")  # about 10 dB (the noise drawn depends on the C++ library)

y.task.module.noise = 1.0  # the noise power can change while running: 0 dB
seq.exec_n_times(10)
print(f"{e.task.module.snr:.1f} dB")  # about 0 dB
# --8<-- [end:link]

# a 0.7 dB margin: 10 frames of 1000 symbols, and the noise differs between C++ libraries (libc++, libstdc++)
assert abs(snr_10 - 10) < 0.7 and abs(e.task.module.snr) < 0.7
assert np.fromfile("rx.cf32", np.complex64).size == 20 * n_sym

# --8<-- [start:sources]
# the frequency response of a filter, measured with a chirp that sweeps the whole band
y = r4.chirp(4096, f0=-0.5, f1=0.5, period=4096, dtype="float64")
h = r4.design.lowpass(63, 0.1)
filtered = r4.fir(y, h)
gain = np.abs(filtered.numpy[0].view(np.complex128)[63:])  # after the transient
nu = -0.5 + np.arange(63, 4096) / 4096  # the frequency of each sample of the sweep
print(f"{gain[np.argmin(np.abs(nu))]:.2f} at 0, {gain[np.argmin(np.abs(nu - 0.3))]:.3f} at 0.3")  # 1.00 at 0, 0.001 at 0.3

w = r4.noise(10_000, power=0.1, seed=7)  # circular white Gaussian noise, power 0.1
print(round(float(np.mean(np.abs(w.numpy[0].view(np.complex64)) ** 2)), 2))  # 0.1
# --8<-- [end:sources]
assert abs(gain[np.argmin(np.abs(nu))] - 1) < 0.02 and gain[np.argmin(np.abs(nu - 0.3))] < 0.01
