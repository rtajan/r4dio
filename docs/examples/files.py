"""Files of samples: write a recording, read it back frame by frame, filter it into a new file."""

import numpy as np
import streampu as spu

import r4dio as r4

# A recording of 1000 IQ samples in int16, as written by many SDR programs
z = 0.5 * np.exp(2j * np.pi * 0.01 * np.arange(1000))
np.round(z.view(np.float64) * 32767).astype(np.int16).tofile("rec.ci16")

# --8<-- [start:sequence]
with spu.sequence() as seq:  # build the graph, executed by seq.exec()
    x = r4.source_file("rec.ci16", 256, "ci16")  # 256 IQ samples per frame, scaled to [-1, 1]
    y = r4.fir(x, np.ones(8) / 8)  # a moving average
    r4.sink_file(y, "out.cf32", count=x.task["count"])  # only the samples read from the file
seq.exec()  # runs until the end of the file: 4 frames, the last one of 232 samples

out = np.fromfile("out.cf32", dtype=np.complex64)
print(len(out))  # 1000
# --8<-- [end:sequence]

assert len(out) == 1000
raw = np.fromfile("rec.ci16", dtype=np.int16) / 32768
ref = np.convolve(raw[0::2] + 1j * raw[1::2], np.ones(8) / 8)[:1000]
np.testing.assert_allclose(out, ref, atol=1e-6)

# --8<-- [start:pipeline]
with spu.pipeline(buffer_size=8) as pip:
    with spu.stage():  # reading the file: one thread
        x = r4.source_file("rec.ci16", 256, "ci16")
    with spu.stage():  # the FIR has a memory: one thread
        y = r4.fir(x, np.ones(8) / 8)
    with spu.stage():
        r4.sink_file(y, "out2.cf32", count=x.task["count"])
pip.exec()  # runs until the end of the file
# --8<-- [end:pipeline]

np.testing.assert_array_equal(np.fromfile("out2.cf32", dtype=np.complex64), out)
