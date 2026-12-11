# Installation

R4DIO is not published on PyPI yet: it is built from its sources, against the `streampu`
package (pyStreamPU) installed in the same environment.

```bash
python -m venv .venv
.venv/bin/pip install streampu numpy scikit-build-core pybind11
.venv/bin/pip install --no-build-isolation .
```

`--no-build-isolation` is required: R4DIO has to be compiled against the very `streampu`
that it will run with, not against another copy downloaded for the build.

A C++20 compiler and CMake are needed.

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
