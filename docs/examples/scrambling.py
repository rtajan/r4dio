"""Binary sequences: a scrambler and its descrambler, a self-synchronizing one, a Barker code, an LFSR
source and a Gold sequence."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:scramble]
poly = "1 + x^14 + x^15"  # the base-band scrambler of DVB-S2 (or [15, 14], the exponents of its taps)
seed = "100101010000000"  # its initial content, as written in the standard

bits = np.zeros((4, 1000), dtype=np.int32)  # four frames of zeros: not one transition
tx = r4.scramble(spu.array(bits), poly, seed)
print(f"{tx.numpy.mean():.2f}")  # half ones once scrambled: 0.50

llr = (4 * (1 - 2 * tx.numpy)).astype(np.float32)  # a perfect demodulator: positive for a 0
rx = r4.descramble(spu.array(llr), poly, seed, soft=True)  # the LLR, descrambled
decided = (rx.numpy < 0).astype(np.int32)
print(np.array_equal(decided, bits))  # True
# --8<-- [end:scramble]

assert abs(tx.numpy.mean() - 0.5) < 0.05 and np.array_equal(decided, bits)

# --8<-- [start:self_sync]
data = np.random.default_rng(0).integers(0, 2, 1000).astype(np.int32)
line = r4.scramble(spu.array(data), [7, 4], "1101100", self_sync=True)  # x^7 + x^4 + 1, as in 802.11b
y = line.numpy.copy()
y[0, 500] ^= 1  # one error on the line
rx = r4.descramble(spu.array(y), [7, 4], "0000000", self_sync=True)  # not the seed of the scrambler
print(np.flatnonzero(rx.numpy[0, 7:] != data[7:]) + 7)  # [500 504 507]: the error, then once per tap
# --8<-- [end:self_sync]

assert list(np.flatnonzero(rx.numpy[0, 7:] != data[7:]) + 7) == [500, 504, 507]

# --8<-- [start:barker]
chips = r4.bitseq.barker(11).astype(np.float32)  # the code of 802.11b at 1 Mbit/s
symbols = np.array([1, -1, -1, 1], dtype=np.float32)
tx = r4.as_real(spu.array(np.kron(symbols, chips)))  # each symbol spread over 11 chips
rx = r4.fir(tx, chips[::-1])  # the matched filter
print(rx.numpy[0, 10::11])  # the peaks, one per symbol: [ 11. -11. -11.  11.]
# --8<-- [end:barker]

assert np.array_equal(rx.numpy[0, 10::11], 11 * symbols)

# --8<-- [start:sources]
prbs = r4.lfsr(2**9 - 1, [9, 5])  # a PRBS9 (x^9 + x^5 + 1, period 511), as a test pattern
print(prbs.numpy.sum())  # 256 ones and 255 zeros per period

c_init = 0x1234
nr = ([31, 28], [31, 30, 29, 28])  # x(n + 31) = x(n + 3) + x(n), and the same with x(n + 2), x(n + 1)
c = r4.gold(48, nr, ("0" * 30 + "1", f"{c_init:031b}"), skip=1600 - 31)  # the sequence of 5G NR
print("".join(map(str, c.numpy[0][:16])))
# --8<-- [end:sources]

assert prbs.numpy.sum() == 256 and c.numpy.shape == (1, 48)
