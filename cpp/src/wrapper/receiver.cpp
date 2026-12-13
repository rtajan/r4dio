#include "common.hpp"
#include "r4dio/Module/Correction/Correction.hpp"
#include "r4dio/Module/Demod/Demod.hpp"
#include "r4dio/Module/Modem/FSK.hpp"
#include "r4dio/Module/Modem/PPM.hpp"
#include "r4dio/Module/Multirate/CIC.hpp"
#include "r4dio/Module/Source/Test_sources.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_receiver(py::module_& m)
{
    auto iq_only = [&m]<typename R>()
    {
        {
            using M = r4dio::FM_demod<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, class_name<R, true>("FM_demod").c_str(), "Frequency discriminator, with an optional de-emphasis.");
            c.def(py::init<const size_t, const R, const R>(), "n"_a, "gain"_a, "a"_a);
            c.def_property_readonly("gain", &M::get_gain).def_property_readonly("a", &M::get_a);
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::AM_demod<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, class_name<R, true>("AM_demod").c_str(), "Envelope detector.");
            c.def(py::init<const size_t, const R>(), "n"_a, "alpha"_a);
            c.def_property_readonly("alpha", &M::get_alpha)
              .def_property_readonly("carrier", &M::get_carrier, "Mean envelope (amplitude of the carrier).");
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::Diff_demod<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, class_name<R, true>("Diff_demod").c_str(), "Phase turned over a number of symbols.");
            c.def(py::init<const size_t, const size_t, const size_t, const size_t>(), "n"_a, "sps"_a, "delay"_a,
                  "offset"_a);
            c.def_property_readonly("sps", &M::get_sps)
              .def_property_readonly("delay", &M::get_delay)
              .def_property_readonly("offset", &M::get_offset);
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::FSK_demod<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, class_name<R, true>("FSK_demod").c_str(), "Mean frequency of each symbol.");
            c.def(py::init<const size_t, const size_t, const R>(), "n"_a, "sps"_a, "deviation"_a);
            c.def_property_readonly("sps", &M::get_sps).def_property_readonly("deviation", &M::get_deviation);
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::IQ_balance<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, class_name<R, true>("IQ_balance").c_str(), "Blind correction of the IQ imbalance.");
            c.def(py::init<const size_t, const R>(), "n"_a, "alpha"_a);
            c.def_property_readonly("alpha", &M::get_alpha)
              .def_property_readonly("gain_error", &M::get_gain_error, "Estimated amplitude ratio Q / I.")
              .def_property_readonly("phase_error", &M::get_phase_error, "Estimated phase error, in radians.");
            def_block_properties<M>(c);
        }
    };
    auto ppm_mod = [&m]<typename R>()
    {
        using M = r4dio::PPM_mod<R>;
        py::class_<M, spu::module::Stateful> c(m, class_name<R, false>("PPM_mod").c_str(), "Binary pulse-position modulation.");
        c.def(py::init<const size_t, const size_t>(), "n"_a, "sps"_a);
        c.def_property_readonly("sps", &M::get_sps);
        def_block_properties<M>(c);
        {
            using F = r4dio::FSK_mod<R>;
            py::class_<F, spu::module::Stateful, spu::tools::Interface_reset> f(
              m, class_name<R, false>("FSK_mod").c_str(), "Continuous-phase FSK modulator.");
            f.def(py::init<const size_t, const size_t, const R, const std::vector<R>&>(), "n"_a, "sps"_a, "deviation"_a,
                  "g"_a);
            f.def_property_readonly("sps", &F::get_sps)
              .def_property_readonly("deviation", &F::get_deviation)
              .def_property_readonly("g", &F::get_g);
            def_block_properties<F>(f);
        }
    };
    auto sources = [&m]<typename R>()
    {
        {
            using M = r4dio::Chirp<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, ("Chirp_" + dtype_name<R>()).c_str(),
                                                                               "Source of a linear chirp.");
            c.def(py::init<const size_t, const double, const double, const size_t, const R>(), "n"_a, "nu0"_a, "nu1"_a,
                  "period"_a, "amplitude"_a);
            c.def_property_readonly("n_out", &M::get_n_out)
              .def_property_readonly("period", &M::get_period)
              .def_property_readonly("nu0", &M::get_nu0)
              .def_property_readonly("nu1", &M::get_nu1)
              .def_property_readonly("amplitude", &M::get_amplitude)
              .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
        }
        auto noise = [&m]<bool IQ>()
        {
            using M = r4dio::Noise<R, IQ>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, class_name<R, IQ>("Noise").c_str(),
                                                                               "Source of white Gaussian noise.");
            c.def(py::init<const size_t, const R, const uint64_t>(), "n"_a, "power"_a, "seed"_a);
            c.def_property("power", &M::get_power, &M::set_power, "Power; a change applies from the next frame.")
              .def_property_readonly("seed", &M::get_seed)
              .def_property_readonly("n_out", &M::get_n_out)
              .def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
        };
        noise.template operator()<false>();
        noise.template operator()<true>();
    };
    sources.template operator()<float>();
    sources.template operator()<double>();
    ppm_mod.template operator()<float>();
    ppm_mod.template operator()<double>();
    iq_only.template operator()<float>();
    iq_only.template operator()<double>();

    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          {
              using M = r4dio::DC_block<R, IQ>;
              py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
                m, class_name<R, IQ>("DC_block").c_str(), "Removes the mean (DC offset).");
              c.def(py::init<const size_t, const R>(), "n"_a, "alpha"_a);
              c.def_property_readonly("alpha", &M::get_alpha)
                .def_property_readonly("dc", &M::get_dc, "Current estimate of the DC offset.");
              def_block_properties<M>(c);
          }
          {
              using M = r4dio::Squelch<R, IQ>;
              py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
                m, class_name<R, IQ>("Squelch").c_str(), "Gate on the power, with a hysteresis.");
              c.def(py::init<const size_t, const R, const R, const R>(), "n"_a, "open_level"_a, "close_level"_a, "alpha"_a);
              c.def_property_readonly("open_level", &M::get_open_level)
                .def_property_readonly("close_level", &M::get_close_level)
                .def_property_readonly("alpha", &M::get_alpha)
                .def_property_readonly("power", &M::get_power, "Tracked power (linear).")
                .def_property_readonly("is_open", &M::get_is_open);
              def_block_properties<M>(c);
          }
          {
              using M = r4dio::PPM_demod<R, IQ>;
              py::class_<M, spu::module::Stateful> c(
                m, class_name<R, IQ>("PPM_demod").c_str(), "Binary PPM demodulator (soft values).");
              c.def(py::init<const size_t, const size_t>(), "n"_a, "sps"_a);
              c.def_property_readonly("sps", &M::get_sps);
              def_block_properties<M>(c);
          }
          {
              using M = r4dio::CIC<R, IQ>;
              py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
                m, class_name<R, IQ>("CIC").c_str(), "Cascaded integrator-comb decimator or interpolator.");
              c.def(py::init<const size_t, const size_t, const size_t, const size_t, const bool>(),
                    "n"_a, "factor"_a, "stages"_a, "delay"_a, "interpolate"_a);
              c.def_property_readonly("factor", &M::get_factor)
                .def_property_readonly("stages", &M::get_stages)
                .def_property_readonly("delay", &M::get_delay)
                .def_property_readonly("interpolate", &M::get_interpolate);
              def_block_properties<M>(c);
          }
      });
}
