# MIPP (C++, header-only)

Copy of the folder `include` and of `LICENSE` from https://github.com/aff3ct/MIPP, branch
`master`, commit 9582f844b2b111829d3aa52f97ebd1efcec66ac7 (2026-04-15). MIT.

R4DIO uses it through `cpp/include/r4dio/Kernel/fir.hpp` only. MIPP takes the instruction set from
the options of the compiler: see the CMake option `R4DIO_SIMD_FLAGS`. To update: replace the folder,
the license and the commit above, then run the tests.
