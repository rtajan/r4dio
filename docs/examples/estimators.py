"""Measuring estimators: MSE of the frequency against the Cramer-Rao bound, bias and spread of the SNR."""

import numpy as np
import streampu as spu

import r4dio as r4

rng = np.random.default_rng(0)
L, nu = 32, 0.004  # 32 pilots, offset of 0.004 cycle per symbol
pilots = np.exp(1j * np.pi / 2 * rng.integers(0, 4, L))

# --8<-- [start:crb]
spu.Task.call_auto_exec = False  # build the chains, run them in Sequences


def mse_over_crb(method, snr, n=2000):
    x = r4.array(pilots)  # one frame: the pilots
    y = r4.channel(x, snr=snr, nu=nu, seed=1)  # new noise at each frame
    z = r4.pilot_sync(y, pilots, [0], method=method)
    mon = r4.stats(z.task["nu"], ref=nu)  # error of the estimate, frame after frame
    spu.Sequence(x.task, mon.task, 1).exec_n_times(n)
    return mon.summary().mse / r4.monitor.crb_frequency(L, snr)


snrs = [0, 5, 10, 15, 20]
print("SNR (dB)  " + "  ".join(f"{s:5d}" for s in snrs))
for method in ("lr", "mm", "rb"):
    ratios = [mse_over_crb(method, s) for s in snrs]
    print(f"MSE/CRB {method}  " + "  ".join(f"{r:5.2f}" for r in ratios))
# SNR (dB)      0      5     10     15     20
# MSE/CRB lr   1.19   1.11   1.08   1.07   1.07
# MSE/CRB mm   2.07   1.11   1.08   1.07   1.06
# MSE/CRB rb   1.11   1.07   1.07   1.06   1.06
# --8<-- [end:crb]
assert all(0.8 < mse_over_crb(m, 10) < 1.3 for m in ("lr", "mm", "rb"))

# --8<-- [start:snr]
sym = np.exp(1j * np.pi / 2 * rng.integers(0, 4, 1000) + 1j * np.pi / 4)  # QPSK frames of 1000 symbols
for snr in (0, 10, 20):
    x = r4.array(sym)
    e = r4.snr_m2m4(r4.channel(x, snr=snr, seed=2))
    mon = r4.stats(e.task["snr"], ref=snr, bins=200, range=(-2, 2))
    spu.Sequence(x.task, mon.task, 1).exec_n_times(500)
    s = mon.summary()
    q05, q95 = s.quantile([0.05, 0.95])
    print(f"{snr:2d} dB: bias {s.mean:+.2f} dB, std {s.std:.2f} dB, 90 % in [{q05:+.2f}, {q95:+.2f}] dB")
#  0 dB: bias -0.02 dB, std 0.75 dB, 90 % in [-1.43, +1.16] dB
# 10 dB: bias +0.02 dB, std 0.24 dB, 90 % in [-0.38, +0.43] dB
# 20 dB: bias +0.02 dB, std 0.20 dB, 90 % in [-0.33, +0.36] dB
# --8<-- [end:snr]
spu.Task.call_auto_exec = True
