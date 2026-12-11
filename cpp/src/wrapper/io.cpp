#include "common.hpp"
#include "r4dio/Module/IO/Sink_File.hpp"
#include "r4dio/Module/IO/Source_File.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_io(py::module_& m)
{
    py::enum_<r4dio::Sample_format>(m, "Sample_format", "Type of one real in a file (little-endian).")
      .value("f32", r4dio::Sample_format::f32)
      .value("f64", r4dio::Sample_format::f64)
      .value("i16", r4dio::Sample_format::i16)
      .value("i8", r4dio::Sample_format::i8)
      .value("u8", r4dio::Sample_format::u8);

    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Source_File<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_is_done, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Source_File").c_str(), "Samples read from a raw binary file.");
          c.def(py::init<const size_t, const std::string&, const r4dio::Sample_format, const size_t, const size_t>(),
                "n"_a, "path"_a, "fmt"_a, "repeat"_a = 1, "offset"_a = 0);
          c.def_property_readonly("n_out", &M::get_n_out)
            .def_property_readonly("path", &M::get_path)
            .def_property_readonly("fmt", &M::get_format)
            .def_property_readonly("repeat", &M::get_repeat)
            .def_property_readonly("offset", &M::get_offset)
            .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
      });

    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Sink_File<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Sink_File").c_str(), "Samples written to a raw binary file.");
          c.def(py::init<const size_t, const std::string&, const r4dio::Sample_format>(), "n"_a, "path"_a, "fmt"_a);
          c.def_property_readonly("n_in", &M::get_n_in)
            .def_property_readonly("path", &M::get_path)
            .def_property_readonly("fmt", &M::get_format)
            .def_property_readonly_static("iq_in", [](py::object) { return M::iq_in; });
      });
}
