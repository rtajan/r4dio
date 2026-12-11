# pocketfft (C++, header-only)

Copy of `pocketfft_hdronly.h` and `LICENSE.md` from https://github.com/mreineck/pocketfft,
branch `cpp`, commit 2b80f5e8f323e5c5f5aa8f4f579265d9c364728d (2026-12-01). BSD-3-Clause.

R4DIO uses it through `cpp/include/r4dio/Kernel/fft.hpp` only, built with
`POCKETFFT_NO_MULTITHREADING` (StreamPU handles the threads). To update: replace both files
and the commit above, then run the tests.
