# R4DIO

**R**eal-time **A**ccelerated **D**SP and **I**/Q **O**perations: signal processing and
software-defined radio modules for [StreamPU](https://github.com/aff3ct/streampu) / pyStreamPU.

Signals are real (one value per sample) or IQ (interleaved I, Q values per sample) in
`float32` or `float64` sockets; StreamPU itself is not modified.

Work in progress. Documentation: `docs/` (MkDocs), `mkdocs serve` after `pip install ".[docs]"`.

## Install (development)

```bash
python -m venv .venv
.venv/bin/pip install "streampu @ git+https://github.com/rtajan/pystreampu.git@d40e3982f68cf605c1218ab003e7090f6d2dfb08"
.venv/bin/pip install numpy pytest scikit-build-core "pybind11>=3.0.4,<3.1"  # pyStreamPU's ABI
.venv/bin/pip install --no-build-isolation --no-deps -v .
.venv/bin/pytest
```

## Example

```python
import numpy as np
import streampu as spu
import r4dio as r4

x = spu.array(np.array([1, 2, 3, 4], dtype=np.float32))  # two IQ samples: 1+2j, 3+4j
y = r4.abs2(x, iq=True)                                    # [[ 5. 25.]]
```
