# Operations

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

## Power of a signal

[`abs2`](../reference/operations.md#r4dio.operation.abs2) computes the squared magnitude, sample by sample; the
output is always real. On an IQ signal, it is the instantaneous power $I^2 + Q^2$:

```python
--8<-- "real_and_iq.py:modes"
```

More operations on complex signals are coming: `abs`, `angle`, `real`, `imag`, `conj`,
products and quotients.
