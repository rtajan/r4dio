"""Operations on complex signals: parts, magnitude and phase, and a frequency discriminator."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:parts]
x = r4.array(np.array([3 + 4j, -1 + 0j], dtype=np.complex64))
print(r4.real(x).numpy, r4.imag(x).numpy)  # [[ 3. -1.]] [[4. 0.]]
print(r4.abs(x).numpy, r4.angle(x).numpy)  # [[5. 1.]] [[0.9272952 3.1415925]]
y = r4.to_iq(r4.abs(x), r4.angle(x))  # magnitude and phase as a new IQ signal
print(y.numpy.view(np.complex64))  # [[5.+0.9272952j 1.+3.1415925j]]
# --8<-- [end:parts]

np.testing.assert_array_equal(r4.real(x).numpy, [[3, -1]])
np.testing.assert_allclose(r4.angle(x).numpy, [[np.angle(3 + 4j), np.pi]], rtol=1e-6)

# --8<-- [start:discriminator]
fs, f0, n = 1.0e6, 12.5e3, 4096  # a tone at 12.5 kHz, sampled at 1 MHz
z = np.exp(2j * np.pi * f0 / fs * np.arange(n))

x = r4.array(z.astype(np.complex64))
d = r4.mul_conj(x, r4.delay(x, 1))  # z[n] conj(z[n-1]) = exp(j 2 pi f0 / fs)
f = r4.mul(r4.angle(d), fs / (2 * np.pi))  # instantaneous frequency (Hz)
print(f"{np.mean(f.numpy[0, 1:]):.1f} Hz")  # 12500.0 Hz (the first sample sees the zeros of the delay)
# --8<-- [end:discriminator]

np.testing.assert_allclose(f.numpy[0, 1:], f0, rtol=1e-3)
