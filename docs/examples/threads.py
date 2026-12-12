"""A Sequence on several threads: modules without memory are cloned on each thread,
modules with memory are not replicable."""

import numpy as np
import streampu as spu

import r4dio as r4

# --8<-- [start:replicable]
with spu.sequence(n_threads=4) as seq:  # 4 threads, one Abs2 per thread
    x = r4.array(np.ones(4, dtype=np.complex64))
    p = r4.abs2(x)  # no memory: replicable
    fin = spu.finalizer(len(p), dtype=spu.float32)
    fin.finalize(p)
seq.exec_n_times(10)

y = r4.fir(x, [0.5, 0.5])  # memory: not replicable
print(y.task.replicable)  # False
# --8<-- [end:replicable]

assert p.task.replicable and not y.task.replicable
