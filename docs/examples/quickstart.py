"""Quick start: an IQ signal from a complex numpy array, its power, then a FIR filter."""

# --8<-- [start:quickstart]
import numpy as np
import streampu as spu

import r4dio as r4

x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))  # an IQ socket (float32)

p = r4.abs2(x)  # |x|^2, a real signal: one value per sample
print(p.numpy)  # [[ 5. 25.]]

y = r4.fir(x, [0.5, 0.5])  # mean of two consecutive samples
print(y.numpy.view(np.complex64))  # [[0.5+1.j 2. +3.j]]
# --8<-- [end:quickstart]

np.testing.assert_array_equal(p.numpy, [[5.0, 25.0]])
np.testing.assert_array_equal(y.numpy.view(np.complex64), [[0.5 + 1j, 2 + 3j]])
