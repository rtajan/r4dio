"""Delay by an integer number of samples, and padding of each frame."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:delay]
x = spu.array(np.arange(1.0, 7.0).reshape(2, 3).copy(), n_frames=2)  # frames [1 2 3], [4 5 6]
y = r4.delay(x, 4, iq=False)  # the delay may be longer than a frame
print(y.numpy)  # [[0. 0. 0.] [0. 1. 2.]]
# --8<-- [end:delay]

np.testing.assert_array_equal(y.numpy, [[0.0, 0.0, 0.0], [0.0, 1.0, 2.0]])

# --8<-- [start:pad]
x = r4.array(np.array([1 + 2j, 3 + 4j], dtype=np.complex64))
y = r4.pad(x, 3)  # 3 IQ samples per frame: one zero sample added
print(y.numpy.view(np.complex64))  # [[1.+2.j 3.+4.j 0.+0.j]]
# --8<-- [end:pad]

np.testing.assert_array_equal(y.numpy.view(np.complex64), [[1 + 2j, 3 + 4j, 0]])

# --8<-- [start:convolve]
x = r4.array(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), n_frames=2)  # two frames
y = r4.convolve(x, [1.0, 1.0])  # each frame alone, from zeros: N + M - 1 = 4 samples
print(y.numpy)  # [[ 1.  3.  5.  3.] [ 4.  9. 11.  6.]]
# --8<-- [end:convolve]

np.testing.assert_array_equal(y.numpy, [[1, 3, 5, 3], [4, 9, 11, 6]])
