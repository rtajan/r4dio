"""Receiver bricks: front-end corrections, AM and FSK demodulation, squelch."""

import numpy as np

import r4dio as r4

rng = np.random.default_rng(0)
n = 1 << 14
t = np.arange(4 * n)

# --8<-- [start:frontend]
# a tone at 0.1 cycles per sample seen by a radio with a DC offset and an IQ imbalance
z = np.exp(2j * np.pi * 0.1 * t)
g, phi = 1.1, 0.15  # Q branch: 10 % too strong, 0.15 rad off quadrature
rx = z.real + 1j * g * (np.cos(phi) * z.imag + np.sin(phi) * z.real) + (0.2 - 0.1j)
x = r4.array(rx.reshape(4, -1), n_frames=4)  # 4 frames of 16384 samples

y = r4.iq_balance(r4.dc_block(x, 1e-3), 1e-3)  # the offset first, then the imbalance
m = y.task.module
print(f"gain {m.gain_error:.3f}, phase {m.phase_error:.3f} rad")  # gain 1.099, phase 0.149 rad


def image_rejection(v):  # tone over its mirror at -0.1, in dB
    S = np.abs(np.fft.fft(v[-8192:])) ** 2
    return 10 * np.log10(S[819] / S[-819])


w = y.numpy[-1].view(np.complex128)
print(f"{image_rejection(rx):.0f} dB -> {image_rejection(w):.0f} dB")  # 21 dB -> 69 dB
# --8<-- [end:frontend]
assert abs(m.gain_error - g) < 1e-2 and abs(m.phase_error - phi) < 1e-2
assert image_rejection(rx) < 30 and image_rejection(w) > 60

# --8<-- [start:am]
s = np.sin(2 * np.pi * 1e-3 * t)  # the message
am = 0.05 * (1 + 0.8 * s) * np.exp(2j * np.pi * (0.003 * t + 0.1))  # 80 % AM, carrier off by 0.003
noisy = am + 0.002 * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
a = r4.am_demod(r4.array(noisy.reshape(4, -1), n_frames=4), alpha=1e-4)
out = a.numpy.ravel()
print(f"carrier {a.task.module.carrier:.3f}, error {np.std(out[-n:] - 0.8 * s[-n:]):.3f}")  # carrier 0.051, error 0.041
# --8<-- [end:am]
assert abs(a.task.module.carrier - 0.05) < 2e-3 and np.std(out[-n:] - 0.8 * s[-n:]) < 0.06

# --8<-- [start:fsk]
sps, dev = 8, 0.05  # 8 samples per bit, tones at +-0.05 cycles per sample
bits = rng.integers(0, 2, 1024)
f = np.repeat(np.where(bits, dev, -dev), sps) + 0.01  # with a carrier offset of 0.01
fsk = np.exp(2j * np.pi * np.cumsum(f))
fsk += 0.3 * (rng.standard_normal(fsk.size) + 1j * rng.standard_normal(fsk.size))
soft = r4.fsk_demod(r4.array(fsk), sps, dev)  # one value per bit, near +-1
errors = np.sum((soft.numpy.ravel() > 0) != bits)
print(f"{errors} errors out of {bits.size}")  # 0 errors out of 1024
# --8<-- [end:fsk]
assert errors == 0

# --8<-- [start:squelch]
# a burst of 2000 samples at -10 dB in a noise at -40 dB
burst = 0.01 * (rng.standard_normal(8000) + 1j * rng.standard_normal(8000)) / np.sqrt(2)
burst[3000:5000] += np.sqrt(0.1) * np.exp(2j * np.pi * 0.05 * np.arange(2000))
q = r4.squelch(r4.array(burst.reshape(8, -1), n_frames=8), level=-25.0, alpha=0.05)
print(q.task["open"].numpy.ravel())  # [0. 0. 0. 1. 1. 0. 0. 0.]
print(np.round(q.task["power"].numpy.ravel(), -1))  # dB: [-40. -40. -40. -10. -10. -40. -40. -40.]
# --8<-- [end:squelch]
np.testing.assert_array_equal(q.task["open"].numpy.ravel(), [0, 0, 0, 1, 1, 0, 0, 0])

# --8<-- [start:ppm]
# 112 bits in pulse-position modulation, 2 samples per half bit, through a carrier of unknown phase
bits = rng.integers(0, 2, 112).astype(np.float32)
p = r4.ppm_mod(r4.array(bits), 4)  # 448 samples: 1 1 0 0 for a 1, 0 0 1 1 for a 0
rx = r4.channel(r4.to_iq(p, r4.array(np.zeros(448, np.float32))), snr=10.0, phase=2.0, seed=3)
soft = r4.ppm_demod(rx, 4)  # energy of the first half minus that of the second
print(int(np.sum((soft.numpy[0] > 0) != bits)), "errors")  # 0 errors
# --8<-- [end:ppm]
assert np.all((soft.numpy[0] > 0) == bits)

# --8<-- [start:gmsk]
from math import erf


def gmsk(bits, sps, bt):
    """GMSK (h = 1/2): each bit turns the phase by +-pi/2 through a Gaussian frequency pulse."""
    u = np.arange(-2 * sps, 2 * sps) / sps  # 4 bits of pulse, centred on its bit
    a = 2 * np.pi * bt / np.sqrt(np.log(2))
    g = np.array([erf(a * (v + 0.5) / np.sqrt(2)) - erf(a * (v - 0.5) / np.sqrt(2)) for v in u])
    pulses = np.kron(2.0 * bits - 1, np.r_[np.zeros(sps // 2), 1, np.zeros(sps - sps // 2 - 1)])
    f = np.convolve(pulses, g / g.sum() / 4)[2 * sps : 2 * sps + pulses.size]  # cycles per sample
    return np.exp(2j * np.pi * np.cumsum(f))


sps = 8
bits = rng.integers(0, 2, 20_000)
x = r4.array(gmsk(bits, sps, bt=0.3).astype(np.complex64))
y = r4.channel(x, snr=10.0 - 10 * np.log10(sps), nu=1e-3, phase=1.0, seed=1)  # Eb/N0 = 10 dB
z = r4.fir(y, r4.design.lowpass(4 * sps + 1, 0.6 / sps))  # about the bit rate
d1 = r4.diff_demod(z, sps, delay=1).numpy[0][2:]  # the filter delays by 2 bits
d2 = r4.diff_demod(z, sps, delay=2).numpy[0][2:]
b = bits[:-2]
print(f"1 bit: {np.mean((d1 > 0) != b):.3f}, 2 bits: {np.mean((np.abs(d2[1:]) < np.pi / 2) != (b[1:] ^ b[:-1])):.3f}")
# 1 bit: 0.038, 2 bits: 0.021  (bit error rates; the 2-bit decision gives b[k] xor b[k-1])
# --8<-- [end:gmsk]
assert np.mean((d1 > 0) != b) < 0.06 and np.mean((np.abs(d2[1:]) < np.pi / 2) != (b[1:] ^ b[:-1])) < 0.03
