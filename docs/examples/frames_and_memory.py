"""A filter keeps its memory from one frame to the next: a signal cut into frames is
filtered as one long signal. reset() clears the memory."""

import numpy as np
import streampu as spu

import r4dio as r4

signal = np.arange(1.0, 13.0)  # 12 real samples: 1, 2, ..., 12
h = [1.0, 1.0, 1.0]  # sum of the last three samples

# --8<-- [start:frames]
x = spu.array(signal[:4].copy())  # the first frame of 4 samples
y = r4.fir(x, h, iq=False)  # executed at once on the first frame
out = [y.numpy.copy()]
for k in (1, 2):  # the next frames
    x.numpy[:] = signal[4 * k : 4 * k + 4]
    y.task.exec()
    out.append(y.numpy.copy())
print(np.concatenate(out, axis=1))
# [[ 1.  3.  6.  9. 12. 15. 18. 21. 24. 27. 30. 33.]]: the frames are not filtered apart
# --8<-- [end:frames]

expected = np.convolve(signal, h)[: len(signal)]
np.testing.assert_array_equal(np.concatenate(out, axis=1)[0], expected)

# --8<-- [start:reset]
y.task.module.reset()  # forget the previous frames
y.task.exec()  # the last frame again (9, 10, 11, 12), as if it were the first one
print(y.numpy)  # [[ 9. 19. 30. 33.]]
# --8<-- [end:reset]

np.testing.assert_array_equal(y.numpy, [[9.0, 19.0, 30.0, 33.0]])

# --8<-- [start:n_frames]
x3 = spu.array(signal.reshape(3, 4).copy(), n_frames=3)  # 3 frames per execution
y3 = r4.fir(x3, h, iq=False)  # the module takes the number of frames of its input
print(y3.numpy)  # one row per frame, the memory goes from row to row
# --8<-- [end:n_frames]

np.testing.assert_array_equal(y3.numpy.ravel(), expected)
