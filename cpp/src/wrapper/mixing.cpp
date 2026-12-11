#include "common.hpp"
#include "r4dio/Module/Gain/AGC.hpp"
#include "r4dio/Module/Mixing/Mixer.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_mixing(py::module_& m)
{
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Mixer<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Mixer").c_str(), "Frequency shift by nu cycles per sample, continuous across frames.");
          c.def(py::init<const size_t, const double>(), "n"_a, "nu"_a);
          c.def_property("nu", &M::get_nu, &M::set_nu, "Frequency in cycles per sample; a change applies from the next frame.");
          c.def_property_readonly("phase", &M::get_phase, "Phase of the next sample, in cycles.");
          def_block_properties<M>(c);
      });
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Normalize<R, IQ>;
          py::class_<M, spu::module::Stateful> c(m, class_name<R, IQ>("Normalize").c_str(), "Scales each frame to a mean power.");
          c.def(py::init<const size_t, const R>(), "n"_a, "power"_a);
          c.def_property_readonly("power", &M::get_power);
          def_block_properties<M>(c);
      });
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::AGC<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("AGC").c_str(), "Automatic gain control, sample by sample.");
          c.def(py::init<const size_t, const R, const R, const R>(), "n"_a, "power"_a, "alpha"_a, "max_gain"_a);
          c.def_property_readonly("power", &M::get_power)
            .def_property_readonly("alpha", &M::get_alpha)
            .def_property_readonly("max_gain", &M::get_max_gain)
            .def_property_readonly("gain", &M::get_gain, "Gain applied to the last sample.");
          def_block_properties<M>(c);
      });
    auto nco = [&m]<typename R>()
    {
        using M = r4dio::NCO<R>;
        py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, ("NCO_" + dtype_name<R>()).c_str(),
                                                                           "Source of a complex exponential.");
        c.def(py::init<const size_t, const double, const R>(), "n"_a, "nu"_a, "amplitude"_a);
        c.def_property("nu", &M::get_nu, &M::set_nu, "Frequency in cycles per sample; a change applies from the next frame.");
        c.def_property_readonly("phase", &M::get_phase)
          .def_property_readonly("amplitude", &M::get_amplitude)
          .def_property_readonly("n_out", &M::get_n_out)
          .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
    };
    nco.template operator()<float>();
    nco.template operator()<double>();
}
