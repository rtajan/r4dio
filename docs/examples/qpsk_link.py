"""A QPSK link: pulse shaping, frequency shift, gain, then the receiver brings the symbols back."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)
n_sym = 256
symbols = (rng.choice([-1, 1], n_sym) + 1j * rng.choice([-1, 1], n_sym)) / np.sqrt(2)

# --8<-- [start:transmitter]
sps, span = 4, 8  # 4 samples per symbol, filters of 8 symbols
h = r4.design.rrc(0.35, sps, span)  # root raised cosine, unit energy

x = r4.array(symbols.astype(np.complex64))
tx = r4.interpolate(x, sps, h)  # zeros inserted, then RRC: 1024 samples
tx = r4.shift(tx, 0.1)  # carrier at 0.1 cycle per sample
rx = r4.mul(tx, 0.05)  # attenuated by the channel
# --8<-- [end:transmitter]

# --8<-- [start:receiver]
y = r4.shift(rx, -0.1)  # back to baseband
y = r4.fir(y, h)  # matched filter: RRC * RRC = raised cosine, no interference
y = r4.normalize(y)  # mean power 1 on the frame
y = r4.decimate(y, sps, h=[1.0])  # one sample per symbol (the filters delay by span symbols)

est = y.numpy.view(np.complex64)[0, span:]  # the symbols, `span` symbols late
err = est / np.sqrt(np.mean(np.abs(est) ** 2)) - symbols[: n_sym - span]
print(f"EVM: {100 * np.sqrt(np.mean(np.abs(err) ** 2)):.1f} %")  # EVM: 1.6 %
# --8<-- [end:receiver]

evm = np.sqrt(np.mean(np.abs(err) ** 2))
assert evm < 0.03, evm
