"""Synchronization: symbol timing with a Gardner loop, then frames aligned on a preamble."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)
sps, n_sym = 4, 200  # 4 samples per symbol, frames of 200 symbols
preamble = (rng.choice([-1, 1], 32) + 1j * rng.choice([-1, 1], 32)) / np.sqrt(2)

# transmitted signal: 60 frames, each starting with the preamble, shaped by an RRC
data = (rng.choice([-1, 1], (60, n_sym)) + 1j * rng.choice([-1, 1], (60, n_sym))) / np.sqrt(2)
data[:, :32] = preamble
h = r4.design.rrc(0.35, sps, 8)
tx = np.convolve(np.kron(data.ravel(), np.r_[1, np.zeros(sps - 1)]), h)
t = np.arange(0, tx.size - 10, 1.001)  # receiver clock 0.1 % faster, unknown start
rx = np.interp(t + 2.6, np.arange(tx.size), tx.real) + 1j * np.interp(t + 2.6, np.arange(tx.size), tx.imag)
rx = rx[: rx.size // (n_sym * sps) * n_sym * sps].astype(np.complex64)
rx.tofile("rx.cf32")

# --8<-- [start:chain]
with spu.sequence() as seq:  # the chain is described here, and run later
    x = r4.source_file("rx.cf32", n_sym * sps)  # 800 samples per frame
    y = r4.normalize(r4.fir(x, h))  # matched filter, power 1
    s = r4.gardner(y, sps)  # 200 symbols per frame, at the right instants
    f = r4.detect(s, preamble, threshold=0.5)  # frames aligned on the preamble
    r4.sink_file(f, "frames.cf32")

seq.exec()  # until the end of the file
print(f"{s.task.module.period:.3f}")  # 3.996 samples per symbol: the clock drift is followed
# --8<-- [end:chain]

frames = np.fromfile("frames.cf32", dtype=np.complex64).reshape(-1, n_sym)
corr = frames[-10:, :32] @ np.conj(preamble) / 32  # the preamble at the start of each frame
assert abs(s.task.module.period - 4 / 1.001) < 0.001
assert np.all(np.abs(corr) > 0.8), np.abs(corr)

# a carrier offset of 0.2 % of the sampling rate, and an unknown phase
n_rx = rx.size
(rx * np.exp(2j * np.pi * 0.002 * np.arange(n_rx) + 0.7j)).astype(np.complex64).tofile("rx_carrier.cf32")

# --8<-- [start:carrier]
with spu.sequence() as seq:
    x = r4.source_file("rx_carrier.cf32", n_sym * sps)
    s = r4.gardner(r4.normalize(r4.fir(x, h)), sps)  # one sample per symbol
    c = r4.coarse_freq(s, 4, alpha=0.2)  # QPSK: 4th power, estimate smoothed over frames
    f = r4.detect(c, preamble, threshold=0.5)  # frames aligned on the preamble
    z = r4.pilot_sync(f, preamble, [0])  # the preamble as pilots: residual frequency and phase
    r4.sink_file(z, "symbols.cf32")

seq.exec()
print(f"{c.task['nu'].numpy[0, 0] / sps:.5f}")  # 0.00200 cycle per sample
# --8<-- [end:carrier]

out = np.fromfile("symbols.cf32", dtype=np.complex64).reshape(-1, n_sym)
last = out[-10:]
ref = np.round(last.real * np.sqrt(2)) / np.sqrt(2) + 1j * np.round(last.imag * np.sqrt(2)) / np.sqrt(2)
evm = np.sqrt(np.mean(np.abs(last - ref) ** 2))
assert abs(c.task["nu"].numpy[0, 0] / sps - 0.002) < 2e-5, c.task["nu"].numpy
assert evm < 0.2, evm
assert np.allclose(last[:, :32], preamble, atol=0.3)  # no ambiguity left: the preamble is back in place

# --8<-- [start:fields]
# frames of 200 symbols: a preamble, two blocks of pilots and a postamble, the known fields
pre, pil, post = (np.exp(1j * np.pi / 2 * rng.integers(0, 4, k) + 1j * np.pi / 4) for k in (16, 4, 16))
fields = [(0, pre), (60, pil), (120, pil), (180, post)]  # (position in symbols, symbols)
burst = np.exp(1j * np.pi / 2 * rng.integers(0, 4, (4, n_sym)) + 1j * np.pi / 4)
for pos, sym in fields:
    burst[:, pos : pos + len(sym)] = sym
rx_b = np.roll(burst.ravel(), 37) * np.exp(2j * np.pi * 0.004 * np.arange(burst.size))  # 0.72 turn per frame
rx_b += 0.3 * (rng.standard_normal(rx_b.size) + 1j * rng.standard_normal(rx_b.size))

x = r4.array(rx_b.reshape(4, n_sym).astype(np.complex64), n_frames=4)
f = r4.detect(x, fields, method="jda", nu_max=0.01, n_nu=100)  # offset and frequency together
t = f.task
print(t["offset"].numpy[1:, 0], t["nu"].numpy[1:, 0])  # [37 37 37], about 0.004 (grid step 0.0002)

for m in ("ncc", "chiani"):  # the plain score loses the coherence of the fields, not Chiani
    print(m, np.round(r4.detect(x, fields, method=m).task["peak"].numpy[1:, 0], 2))  # about 0.15, 0.85
# --8<-- [end:fields]

assert np.all(t["offset"].numpy[1:, 0] == 37) and np.allclose(t["nu"].numpy[1:, 0], 0.004, atol=3e-4)
