"""The same samples read as a real signal or as an IQ signal, and the IQ mode that follows
the signal from one R4DIO module to the next."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:modes]
x = spu.array(np.array([3.0, 4.0, 1.0, 0.0], dtype=np.float32))

print(r4.abs2(x, iq=False).numpy)  # 4 real samples:  [[ 9. 16.  1.  0.]]
print(r4.abs2(x, iq=True).numpy)  # 2 IQ samples 3+4j, 1+0j: [[25.  1.]]
# --8<-- [end:modes]

# --8<-- [start:inference]
y = r4.delay(x, 1, iq=True)  # x comes from spu.array: its mode has to be given
z = r4.fir(y, [1.0, -1.0])  # y comes from an R4DIO module: IQ is known
p = r4.abs2(z)  # still IQ at the input; the output is real
print(p.numpy)  # [[ 0. 25.]]: delayed 0, 3+4j; differences 0, 3+4j
# --8<-- [end:inference]

np.testing.assert_array_equal(r4.abs2(x, iq=False).numpy, [[9.0, 16.0, 1.0, 0.0]])
np.testing.assert_array_equal(r4.abs2(x, iq=True).numpy, [[25.0, 1.0]])
np.testing.assert_array_equal(p.numpy, [[0.0, 25.0]])
