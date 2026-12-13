"""The showcase of the README and of the home page: a whole QPSK receiver, from the samples to its EVM."""

# --8<-- [start:showcase]
import numpy as np
import streampu as spu

import r4dio as r4

# a transmitter, in numpy: QPSK frames of 1000 symbols with a preamble and a postamble
rng = np.random.default_rng(0)
qpsk = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
pre, post = qpsk[rng.integers(0, 4, (2, 32))]  # 2 x 32 known symbols
frames = qpsk[rng.integers(0, 4, (60, 1000))]
frames[:, :32], frames[:, 968:] = pre, post
h = r4.design.rrc(0.35, 4, 8)  # root raised cosine, 4 samples per symbol
tx = np.convolve(np.kron(frames.ravel(), [1, 0, 0, 0]), h)[: frames.size * 4]
tx.astype(np.complex64).tofile("tx.cf32")

# the receiver, in R4DIO: a StreamPU sequence, run frame after frame
with spu.sequence() as seq:
    x = r4.source_file("tx.cf32", 4000)  # frames of 4000 IQ samples
    x = r4.channel(x, snr=15, nu=1e-3, phase=0.5, seed=1)  # carrier offset, phase, noise
    y = r4.normalize(r4.fir(x, h))  # matched filter
    s = r4.gardner(y, 4)  # symbol timing: 1000 symbols per frame
    s = r4.coarse_freq(s, 4, alpha=0.2)  # blind frequency estimate (4th power)
    known = [(0, pre), (968, post)]  # (position, symbols) of the known fields
    f = r4.detect(s, known, threshold=0.5)  # frames aligned on the known symbols
    z = r4.pilot_sync(f, known, method="fine")  # residual frequency and phase
    m = r4.evm(z, qpsk, alpha=0.1)  # quality of the symbols

seq.exec()  # until the end of the file
print(f"MER {m.task.module.mer:.1f} dB")  # MER 14.5 dB, for an SNR of 15 dB
# --8<-- [end:showcase]
assert 14 < m.task.module.mer < 15, m.task.module.mer
