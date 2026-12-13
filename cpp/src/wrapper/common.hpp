/*!
 * \file
 * \brief Helpers of the pybind11 bindings: class names and the real/IQ variants.
 */
#ifndef R4DIO_WRAPPER_COMMON_HPP_
#define R4DIO_WRAPPER_COMMON_HPP_

#include <string>
#include <type_traits>

#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <streampu.hpp>

namespace r4dio
{
namespace wrapper
{

namespace py = pybind11;

template<typename R>
std::string
dtype_name()
{
    return std::is_same<R, float>::value ? "float32" : "float64";
}

//! Name of a wrapped class: <Name>_<dtype>_<iq|real>, e.g. FIR_float32_iq.
template<typename R, bool IQ>
std::string
class_name(const std::string& base)
{
    return base + "_" + dtype_name<R>() + (IQ ? "_iq" : "_real");
}

//! Properties shared by every block: sizes in samples and real/IQ modes (class attributes).
template<class M, class PyClass>
void
def_block_properties(PyClass& c)
{
    c.def_property_readonly("n_in", &M::get_n_in, "Number of input samples per frame.")
      .def_property_readonly("n_out", &M::get_n_out, "Number of output samples per frame.")
      .def_property_readonly_static("iq_in", [](py::object) { return M::iq_in; })
      .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
}

//! Calls f.template operator()<R, IQ>() for R in {float, double} and IQ in {false, true}.
template<class F>
void
for_each_variant(F&& f)
{
    f.template operator()<float, false>();
    f.template operator()<float, true>();
    f.template operator()<double, false>();
    f.template operator()<double, true>();
}

void wrap_operation(py::module_& m);
void wrap_filter(py::module_& m);
void wrap_io(py::module_& m);
void wrap_spectral(py::module_& m);
void wrap_mixing(py::module_& m);
void wrap_sync(py::module_& m);
void wrap_radio(py::module_& m);
void wrap_ofdm(py::module_& m);
void wrap_channel(py::module_& m);
void wrap_receiver(py::module_& m);
void wrap_sequence(py::module_& m);

} // namespace wrapper
} // namespace r4dio

#endif // R4DIO_WRAPPER_COMMON_HPP_
