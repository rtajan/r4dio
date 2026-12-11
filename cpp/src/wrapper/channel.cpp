#include "common.hpp"
#include "r4dio/Module/Channel/Channel.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_channel(py::module_& m)
{
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Channel<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Channel").c_str(), "Test channel: gain, phase, frequency, phase noise, AWGN.");
          c.def(py::init<const size_t, const R, const R, const double, const R, const R, const uint64_t>(), "n"_a,
                "noise"_a, "gain"_a, "nu"_a, "phase"_a, "phase_noise"_a, "seed"_a);
          c.def_property("noise", &M::get_noise, &M::set_noise, "Noise power; a change applies from the next frame.")
            .def_property("gain", &M::get_gain, &M::set_gain, "Gain; a change applies from the next frame.")
            .def_property("nu", &M::get_nu, &M::set_nu, "Frequency offset in cycles per sample; from the next frame.")
            .def_property_readonly("phase", &M::get_phase)
            .def_property_readonly("phase_noise", &M::get_phase_noise)
            .def_property_readonly("seed", &M::get_seed);
          def_block_properties<M>(c);
      });
    auto snr = [&m]<typename R>()
    {
        using M = r4dio::SNR_M2M4<R>;
        py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
          m, ("SNR_M2M4_" + dtype_name<R>()).c_str(), "Signal-to-noise ratio of a constant-modulus signal (M2M4).");
        c.def(py::init<const size_t, const R>(), "n"_a, "alpha"_a);
        c.def_property_readonly("alpha", &M::get_alpha)
          .def_property_readonly("snr", &M::get_snr, "Last estimate of S/N, in dB.")
          .def_property_readonly("signal", &M::get_signal, "Last estimate of the signal power.")
          .def_property_readonly("noise", &M::get_noise, "Last estimate of the noise power.");
        def_block_properties<M>(c);
    };
    snr.template operator()<float>();
    snr.template operator()<double>();
}
