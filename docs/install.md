# Installation

R4DIO is not published on PyPI yet: it is built from its sources, against the `streampu`
package (pyStreamPU) installed in the same environment. For now, pyStreamPU is taken from
[github.com/rtajan/pystreampu](https://github.com/rtajan/pystreampu) (branch `develop`), built from
its sources (a few minutes).

```bash
python -m venv .venv
.venv/bin/pip install "streampu @ git+https://github.com/rtajan/pystreampu.git@d40e3982f68cf605c1218ab003e7090f6d2dfb08"
.venv/bin/pip install numpy scikit-build-core "pybind11>=3.0.4,<3.1"  # pyStreamPU's ABI, stable within the 3.0 series
.venv/bin/pip install --no-build-isolation --no-deps .
```

`--no-build-isolation` is required: R4DIO has to be compiled against the very `streampu`
that it will run with, not against another copy downloaded for the build. `--no-deps` keeps pip
from building pyStreamPU again from GitHub: it is already installed by the first line.

A C++20 compiler and CMake are needed.

## Instruction set

The FIR filters use SIMD registers through [MIPP](https://github.com/aff3ct/MIPP). By default R4DIO is
built for every processor of the platform (SSE2 on x86-64, NEON on ARM64). To use all the instructions
of this computer:

```bash
.venv/bin/pip install --no-build-isolation --no-deps -C cmake.define.R4DIO_SIMD_FLAGS=-march=native .
```

This build may not run on an older processor.

## Radio drivers

The driver `sim` (simulated radio) is always there. The others depend on the libraries
found when R4DIO is built:

| Driver | Library | CMake option | License of the build |
|--------|---------|--------------|----------------------|
| SoapySDR modules (`rtlsdr`, `hackrf`, `plutosdr`, `lime`, `uhd`...) | SoapySDR and its modules | `R4DIO_SOAPYSDR`, on when SoapySDR is found | MIT |
| `uhd`, native driver of the USRP | UHD 4 | `R4DIO_UHD`, off | GPLv3 |

```bash
.venv/bin/pip install --no-build-isolation --no-deps -C cmake.define.R4DIO_UHD=ON .  # native UHD
```

`r4.radio.drivers()` lists the drivers of the installed build. The SoapySDR modules are
found at run time: installing one (e.g. `SoapyRTLSDR`) needs no new build of R4DIO. With the
native UHD driver, `driver=uhd` goes to UHD directly, without SoapySDR.

## Checking the installation

```bash
.venv/bin/pip install pytest
.venv/bin/pytest
```

The tests also run every example of this documentation.

## Building this documentation

```bash
.venv/bin/pip install ".[docs]"   # or: mkdocs mkdocs-material "mkdocstrings[python]" "pymdown-extensions<12"
.venv/bin/mkdocs serve
```
