#include <string>

#include <pybind11/pybind11.h>
#include <streampu.hpp>

#include "r4dio/Module/Operation/Abs2.hpp"

namespace py = pybind11;
using namespace py::literals;

namespace
{

template<typename R>
std::string
dtype_name()
{
    return std::is_same<R, float>::value ? "float32" : "float64";
}

// Name of a wrapped class: <Name>_<dtype>_<iq|real>, e.g. Abs2_float32_iq.
template<typename R, bool IQ>
std::string
class_name(const std::string& base)
{
    return base + "_" + dtype_name<R>() + (IQ ? "_iq" : "_real");
}

template<typename R, bool IQ>
void
wrap_abs2(py::module_& m)
{
    using M = r4dio::Abs2<R, IQ>;
    py::class_<M, spu::module::Stateful>(m, class_name<R, IQ>("Abs2").c_str(), "Squared magnitude |x|^2 (real output).")
      .def(py::init<const size_t>(), "n"_a, "n: number of samples per frame.")
      .def_property_readonly("n_in", &M::get_n_in)
      .def_property_readonly("n_out", &M::get_n_out)
      .def_property_readonly_static("iq_in", [](py::object) { return M::iq_in; })
      .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
}

template<typename R>
void
wrap_all_iq(py::module_& m)
{
    wrap_abs2<R, false>(m);
    wrap_abs2<R, true>(m);
}

} // namespace

PYBIND11_MODULE(_cpp, m)
{
    // Registers spu::module::Stateful with pybind11 before the R4DIO classes are declared.
    py::module_::import("streampu");
    // This extension has its own copy of the static StreamPU library: enable the automatic
    // allocation of the socket buffers, as streampu does for its own modules.
    spu::tools::Buffer_allocator::set_task_autoalloc(true);

    m.doc() = "R4DIO modules implemented in C++ (internal: use the factories of the r4dio package).";
    wrap_all_iq<float>(m);
    wrap_all_iq<double>(m);
}
