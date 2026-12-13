#!/usr/bin/env bash
# Generate the type stubs (r4dio/_cpp.pyi) of the compiled extension `r4dio._cpp`.
#
# The stubs describe the modules implemented in C++ (their constructors, properties and
# tasks): IDEs and type checkers read them, for the autocompletion of `y.task.module.<...>`.
# The Python functions of R4DIO (r4.fir, r4.detect...) are typed in their own sources.
#
# Usage, from any folder, in an environment where `r4dio` is installed:
#     pip install pybind11-stubgen==2.5.5    # the version of pyStreamPU
#     scripts/generate_stubs.sh
# Run it each time the C++ bindings change, then commit r4dio/_cpp.pyi: the CI (job `stubs`)
# fails when they are outdated. The output is not reformatted, so that it is the same everywhere.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

if ! python -c "import pybind11_stubgen" 2>/dev/null; then
    echo "pybind11-stubgen is not installed: pip install pybind11-stubgen==2.5.5" >&2
    exit 1
fi

# Run from a temporary folder: from the root of the repository, `import r4dio` would load
# the sources of the repository, which do not contain the compiled `_cpp` module.
cd "${WORK}"
if ! python -c "import r4dio._cpp" 2>/dev/null; then
    echo "r4dio is not installed in this environment (pip install .)" >&2
    exit 1
fi

# The types of StreamPU (Stateful, Interface_reset...) are written as streampu._ext.<...>
python -m pybind11_stubgen r4dio._cpp --output-dir "${WORK}/out" --ignore-all-errors \
    > "${WORK}/stubgen.log" 2>&1 || { cat "${WORK}/stubgen.log"; exit 1; }

if [[ -d "${WORK}/out/r4dio/_cpp" ]]; then
    echo "r4dio._cpp has submodules: update this script to copy the folder." >&2
    exit 1
fi
cp "${WORK}/out/r4dio/_cpp.pyi" "${ROOT}/r4dio/_cpp.pyi"

n_errors=$(grep -c -i "error" "${WORK}/stubgen.log" || true)
echo "Stubs written to r4dio/_cpp.pyi (${n_errors} ignored error line(s) reported by pybind11-stubgen)."
if [[ "${n_errors}" != "0" ]]; then
    echo "First ignored errors:"
    grep -i "error" "${WORK}/stubgen.log" | head -n 20
fi
