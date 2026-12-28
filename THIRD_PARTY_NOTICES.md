# Third-party notices

The `r4dio` package (R4DIO) is released under the MIT License (see `LICENSE`).
Its binary distributions (wheels) also include the following third-party code. The full
text of each license is installed with the package metadata, in the folder
`r4dio-<version>.dist-info/licenses/` (paths of the source distribution).

| Component | Included as | License | License file |
|-----------|-------------|---------|--------------|
| [StreamPU](https://github.com/aff3ct/streampu) | static library linked in `r4dio/_cpp`, headers | MIT | `licenses/streampu/LICENSE` |
| [cpptrace](https://github.com/jeremy-rifkin/cpptrace) | static library linked in `r4dio/_cpp` | MIT | `licenses/cpptrace/LICENSE` |
| [nlohmann/json](https://github.com/nlohmann/json) | headers (through StreamPU) | MIT | `licenses/json/LICENSE.MIT` |
| [rang](https://github.com/agauniyal/rang) | headers (through StreamPU) | Unlicense (public domain) | `licenses/rang/LICENSE` |
| [pybind11](https://github.com/pybind/pybind11) | compiled in `r4dio/_cpp` | BSD-3-Clause | `licenses/pybind11/LICENSE` |
| [pocketfft](https://github.com/mreineck/pocketfft) (C++) | compiled in `r4dio/_cpp`, copy in `lib/pocketfft/` | BSD-3-Clause | `licenses/pocketfft/LICENSE.md` |
| [MIPP](https://github.com/aff3ct/MIPP) | compiled in `r4dio/_cpp`, copy in `lib/MIPP/` | MIT | `licenses/MIPP/LICENSE` |

StreamPU, cpptrace and the headers come from the `streampu` package (pyStreamPU) that
`r4dio` is built against; pybind11 comes from pip; pocketfft and MIPP are copied in `lib/`. Only their license texts are kept in the
folder `licenses/` of this repository.

An optional FFTW3 backend (CMake option `R4DIO_FFTW`, not enabled in the wheels) would make
the resulting binary subject to the GPL (FFTW is GPL v2 or later, or commercially licensed by MIT).

## Radio drivers

The radio drivers link to libraries installed on the system; they are not copied in the
package:

- [SoapySDR](https://github.com/pothosware/SoapySDR) (Boost Software License 1.0) is
  linked dynamically when CMake finds it (option `R4DIO_SOAPYSDR`, on by default). A wheel
  that bundles `libSoapySDR` (e.g. with `delocate` or `auditwheel`) has to carry its license.
- [UHD](https://github.com/EttusResearch/uhd) (GPLv3) is linked only with the CMake option
  `R4DIO_UHD` (off by default). A build with this option is distributed under the GPLv3.
