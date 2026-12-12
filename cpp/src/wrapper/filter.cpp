#include "common.hpp"
#include "r4dio/Module/Filter/Convolve.hpp"
#include "r4dio/Module/Filter/Delay.hpp"
#include "r4dio/Module/Filter/FIR.hpp"
#include "r4dio/Module/Filter/Farrow.hpp"
#include "r4dio/Module/Multirate/Resampler.hpp"
#include "r4dio/Module/Filter/Padding.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_filter(py::module_& m)
{
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::FIR<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("FIR").c_str(), "FIR filter with real coefficients, continuous across frames.");
          c.def(py::init<const size_t, const std::vector<R>&>(), "n"_a, "h"_a,
                "n: number of samples per frame; h: coefficients, h[0] applies to the current sample.");
          c.def_property_readonly("h", &M::get_h, "Coefficients of the filter.");
          def_block_properties<M>(c);
      });

    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Delay<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Delay").c_str(), "Delay by an integer number of samples, continuous across frames.");
          c.def(py::init<const size_t, const size_t>(), "n"_a, "delay"_a,
                "n: number of samples per frame; delay: in samples, may exceed n.");
          c.def_property_readonly("n_delay", &M::get_delay, "Delay in samples.");
          def_block_properties<M>(c);
      });

    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Padding<R, IQ>;
          py::class_<M, spu::module::Stateful> c(
            m, class_name<R, IQ>("Padding").c_str(), "Lengthens each frame to n_out samples with a constant value.");
          c.def(py::init<const size_t, const size_t, const R>(), "n_in"_a, "n_out"_a, "value"_a = R(0),
                "n_in, n_out: number of samples per frame at the input and at the output (n_out >= n_in).");
          c.def_property_readonly("value", &M::get_value, "Value of the added reals.");
          def_block_properties<M>(c);
      });

    auto convolve = [&m]<typename R, bool IQ_A, bool IQ_B>()
    {
        using M = r4dio::Convolve<R, IQ_A, IQ_B>;
        const std::string name = std::string("Convolve_") + dtype_name<R>() + (IQ_A ? "_iq" : "_real") + (IQ_B ? "_iq" : "_real");
        py::class_<M, spu::module::Stateful> c(m, name.c_str(), "Convolution of two signals, frame by frame.");
        c.def(py::init<const size_t, const size_t, const size_t, const size_t>(), "n0"_a, "n1"_a, "start"_a, "n_out"_a);
        c.def_property_readonly("n0", &M::get_n0)
          .def_property_readonly("n1", &M::get_n1)
          .def_property_readonly("start", &M::get_start)
          .def_property_readonly("n_out", &M::get_n_out)
          .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
    };
    convolve.template operator()<float, false, false>();
    convolve.template operator()<float, false, true>();
    convolve.template operator()<float, true, false>();
    convolve.template operator()<float, true, true>();
    convolve.template operator()<double, false, false>();
    convolve.template operator()<double, false, true>();
    convolve.template operator()<double, true, false>();
    convolve.template operator()<double, true, true>();

    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Resampler<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Resampler").c_str(), "Rational resampler (polyphase FIR), continuous across frames.");
          c.def(py::init<const size_t, const size_t, const size_t, const std::vector<R>&>(), "n_in"_a, "up"_a, "down"_a, "h"_a);
          c.def_property_readonly("up", &M::get_up).def_property_readonly("down", &M::get_down).def_property_readonly("h", &M::get_h);
          def_block_properties<M>(c);
      });
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Farrow<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Farrow").c_str(), "Fractional delay of 1 + mu samples (piecewise parabolic Farrow).");
          c.def(py::init<const size_t, const double>(), "n"_a, "mu"_a);
          c.def_property("mu", &M::get_mu, &M::set_mu, "Fractional part of the delay; a change applies from the next frame.");
          def_block_properties<M>(c);
      });
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Farrow_cubic<R, IQ>;
          py::class_<M, r4dio::Farrow<R, IQ>> c(
            m, class_name<R, IQ>("Farrow_cubic").c_str(), "Fractional delay of 1 + mu samples (cubic Lagrange).");
          c.def(py::init<const size_t, const double>(), "n"_a, "mu"_a);
      });
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Variable_delay<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Variable_delay").c_str(), "Integer delay that can change while running.");
          c.def(py::init<const size_t, const size_t, const size_t>(), "n"_a, "delay"_a, "max_delay"_a);
          c.def_property("n_delay", &M::get_delay, &M::set_delay, "Delay in samples; a change applies from the next frame.")
            .def_property_readonly("max_delay", &M::get_max_delay);
          def_block_properties<M>(c);
      });
}
