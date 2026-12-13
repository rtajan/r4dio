"""Channels: a QPSK signal through a test channel, the blind estimation of its SNR, a fading, the EVM and MER of 16-QAM."""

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

# --8<-- [start:fading]
# a carrier of 900 MHz, 100 km/h, 1 Msample/s: fd = v fc / (c fs) = 8.3e-5 cycle per sample
fd = 100 / 3.6 * 900e6 / (3e8 * 1e6)
ones = r4.array(np.ones(2_000_000, np.complex64))
for fading, K in (("rayleigh", 0.0), ("rice", 10.0)):
    h = r4.channel(ones, fading=fading, doppler=fd, k_factor=K, seed=1).numpy.view(np.complex64)[0]
    p_db = 10 * np.log10(np.abs(h) ** 2)
    print(f"{fading}: {100 * np.mean(p_db < -10):.1f} % of the time below -10 dB")
# rayleigh: 10.8 % of the time below -10 dB (theory: 9.5 %)
# rice: 0.0 % of the time below -10 dB
# --8<-- [end:fading]
assert 0.06 < np.mean(10 * np.log10(np.abs(r4.channel(ones, fading="rayleigh", doppler=fd, seed=1).numpy.view(np.complex64)[0]) ** 2) < -10) < 0.13

# --8<-- [start:evm]
qam16 = np.array([a + 1j * b for a in (-3, -1, 1, 3) for b in (-3, -1, 1, 3)]) / np.sqrt(10)  # power 1
for snr in (25, 15, 8):
    s = qam16[rng.integers(0, 16, 50_000)]
    m = r4.evm(r4.channel(r4.array(s), snr=snr, seed=4), qam16)
    print(f"SNR {snr} dB: MER {m.task.module.mer:.1f} dB, EVM {100 * m.task.module.evm:.1f} %")
# SNR 25 dB: MER 25.0 dB, EVM 5.6 %
# SNR 15 dB: MER 15.1 dB, EVM 17.5 %
# SNR 8 dB: MER 10.6 dB, EVM 29.6 %  (wrong decisions: optimistic)
# --8<-- [end:evm]
assert abs(r4.evm(r4.channel(r4.array(qam16[rng.integers(0, 16, 50_000)]), snr=25, seed=5), qam16).task.module.mer - 25) < 0.2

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
