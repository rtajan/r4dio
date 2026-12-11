"""Sockets from outside R4DIO: give the real/IQ mode once, with a mark."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:marking]
x = spu.array(np.array([3.0, 4.0, 1.0, 0.0], dtype=np.float32))  # from outside R4DIO
r4.as_iq(x)  # marked once: two IQ samples 3+4j, 1+0j

y = r4.fir(x, [1.0, 1.0])  # no iq=True needed any more
p = r4.abs2(x)
print(r4.is_iq(x), r4.is_iq(y), r4.is_iq(p))  # True True False
print(p.numpy)  # [[25.  1.]]
# --8<-- [end:marking]

assert (r4.is_iq(x), r4.is_iq(y), r4.is_iq(p)) == (True, True, False)
np.testing.assert_array_equal(p.numpy, [[25.0, 1.0]])
