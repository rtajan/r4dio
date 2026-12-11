"""OFDM link: preamble, pilots, multipath channel and frequency offset; synchronization,
demodulation, channel estimation and equalization in a Sequence."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)

# --8<-- [start:transmitter]
N, L, M, F = 64, 16, 10, 40  # FFT, cyclic prefix, data OFDM symbols per frame, frames
ks = [*range(-26, 0), *range(1, 27)]  # 52 subcarriers around the center, DC unused
K = len(ks)
pilots = np.zeros((M, K), bool)
pilots[:, ::6] = pilots[:, -1] = True  # comb: every 6th subcarrier and the last one
n_data = int((~pilots).sum())  # 420 QPSK values per frame

qpsk = (rng.choice([-1, 1], (F, n_data)) + 1j * rng.choice([-1, 1], (F, n_data))) / np.sqrt(2)
grid = np.ones((F, M, K), complex)  # pilots of value 1
grid[:, ~pilots] = qpsk
symbols = r4.ofdm_mod(r4.array(grid.reshape(F, -1).astype(np.complex64), n_frames=F), N, L, ks)
pre = r4.ofdm.preamble(N, L)  # two identical halves, for the synchronization
tx = np.c_[np.tile(pre, (F, 1)), symbols.numpy.view(np.complex64)].ravel()  # F frames of 880 samples
# --8<-- [end:transmitter]

# channel: 3 paths, frequency offset of 0.3 subcarrier, noise at 25 dB, unknown start
rx = np.convolve(tx, [1, 0.4j, 0.2])[: tx.size]
rx = rx * np.exp(2j * np.pi * 0.3 / N * np.arange(rx.size))
rx = np.r_[np.zeros(123), rx][: tx.size]
rx += 10 ** (-25 / 20) * (rng.normal(size=rx.size) + 1j * rng.normal(size=rx.size)) / np.sqrt(2)
rx.astype(np.complex64).tofile("ofdm.cf32")

# --8<-- [start:receiver]
spu.Task.call_auto_exec = False
n = (N + L) * (M + 1)  # samples per frame: the preamble and M symbols

x = r4.source_file("ofdm.cf32", n)
s = r4.ofdm_sync(x, N, L, threshold=0.8)  # frames aligned on the preamble, frequency corrected
d = r4.select(s, np.arange(N + L, n))  # the M data symbols, without the preamble
y = r4.ofdm_demod(d, N, L, ks, backoff=L // 4)  # grid of M x K values
h = r4.ofdm.channel_estimate(y, N, ks, pilots, np.ones((M, K)))  # channel from the pilots
e = r4.ofdm.equalize(y, h, noise=10 ** (-25 / 10))  # MMSE
data = r4.select(e, ~pilots.ravel())  # the QPSK values, without the pilots
sink = r4.sink_file(data, "data.cf32")

spu.Sequence(x.task, sink, 1).exec()  # until the end of the file
# --8<-- [end:receiver]

out = np.fromfile("data.cf32", np.complex64).reshape(-1, n_data)
sync = s.task.module
print(f"{out.shape[0]} frames, {sync.n_skipped} skipped, frequency offset {sync.nu * N:.3f} subcarrier")
ref = qpsk[: out.shape[0]]  # the first execution, with an empty memory, is skipped
evm = np.sqrt(np.mean(np.abs(out - ref) ** 2))
print(f"EVM {100 * evm:.1f} %")
assert out.shape[0] >= F - 3 and abs(sync.nu * N - 0.3) < 0.02 and evm < 0.11
