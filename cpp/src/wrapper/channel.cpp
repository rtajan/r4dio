#include "common.hpp"
#include "r4dio/Module/Channel/Channel.hpp"
#include "r4dio/Module/Stats/Stats.hpp"

#include <pybind11/stl.h>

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
          c.def(py::init<const size_t, const R, const R, const double, const R, const R, const uint64_t, const double,
                         const double, const size_t>(),
                "n"_a, "noise"_a, "gain"_a, "nu"_a, "phase"_a, "phase_noise"_a, "seed"_a, "doppler"_a, "k_factor"_a,
                "n_sinusoids"_a);
          c.def_property_readonly("faded", &M::get_faded, "With a flat fading.")
            .def_property_readonly("doppler", &M::get_doppler, "Maximal Doppler of the fading, cycles per sample.")
            .def_property_readonly("k_factor", &M::get_k_factor, "Rice factor of the fading (0: Rayleigh).")
            .def_property_readonly("n_sinusoids", &M::get_n_sinusoids);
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
    auto evm = [&m]<typename R>()
    {
        using M = r4dio::EVM<R>;
        py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
          m, ("EVM_" + dtype_name<R>()).c_str(), "Error vector magnitude and MER against a constellation.");
        c.def(py::init<const size_t, const std::vector<std::complex<R>>&, const R>(), "n"_a, "points"_a, "alpha"_a);
        c.def_property_readonly("alpha", &M::get_alpha)
          .def_property_readonly("points", &M::get_points)
          .def_property_readonly("evm", &M::get_evm, "Last EVM (rms, relative to the constellation).")
          .def_property_readonly("mer", &M::get_mer, "Last MER, in dB.")
          .def_property_readonly("peak", &M::get_peak, "Peak EVM of the last frame.");
        def_block_properties<M>(c);
    };
    evm.template operator()<float>();
    evm.template operator()<double>();
    auto stats = [&m]<typename R>()
    {
        using M = r4dio::Stats<R>;
        py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
          m, ("Stats_" + dtype_name<R>()).c_str(), "Statistics of the values of a socket, accumulated over the frames.");
        c.def(py::init<const size_t, const double, const size_t, const double, const double>(), "n"_a, "ref"_a,
              "bins"_a, "lo"_a, "hi"_a);
        c.def_property_readonly("n_in", &M::get_n_in)
          .def_property_readonly("ref", &M::get_ref)
          .def_property_readonly("bins", &M::get_bins)
          .def_property_readonly("lo", &M::get_lo)
          .def_property_readonly("hi", &M::get_hi)
          .def_property_readonly("count", &M::get_count)
          .def_property_readonly("mean", &M::get_mean)
          .def_property_readonly("m2", &M::get_m2, "Sum of the squared deviations from the mean.")
          .def_property_readonly("min", &M::get_min)
          .def_property_readonly("max", &M::get_max)
          .def_property_readonly("hist", &M::get_hist, "Counts: below lo, the bins, at or above hi.");
    };
    stats.template operator()<float>();
    stats.template operator()<double>();
}
