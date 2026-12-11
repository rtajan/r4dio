"""Channels: a QPSK signal through a test channel, and the blind estimation of its SNR."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)
n_sym = 1000  # symbols per frame
sym = np.exp(1j * np.pi / 2 * rng.integers(0, 4, (20, n_sym)) + 1j * np.pi / 4).astype(np.complex64)
sym.tofile("tx.cf32")

# --8<-- [start:link]
spu.Task.call_auto_exec = False  # build the chain, run it later in a Sequence

x = r4.source_file("tx.cf32", n_sym)
y = r4.channel(x, snr=10.0, nu=1e-4, phase=0.5, phase_noise=0.002, seed=1)
e = r4.snr_m2m4(y, alpha=0.2)  # blind: before any synchronization
sink = r4.sink_file(e, "rx.cf32")

seq = spu.Sequence(x.task, sink, 1)
seq.exec_n_times(10)
snr_10 = e.task.module.snr
print(f"{snr_10:.1f} dB")  # 10.1 dB

y.task.module.noise = 1.0  # the noise power can change while running: 0 dB
seq.exec_n_times(10)
print(f"{e.task.module.snr:.1f} dB")  # -0.1 dB
# --8<-- [end:link]

spu.Task.call_auto_exec = True
assert abs(snr_10 - 10) < 0.3 and abs(e.task.module.snr) < 0.3
assert np.fromfile("rx.cf32", np.complex64).size == 20 * n_sym
