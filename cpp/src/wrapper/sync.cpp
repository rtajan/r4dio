#include <pybind11/complex.h>

#include "common.hpp"
#include "r4dio/Module/Sync/Detector.hpp"
#include "r4dio/Module/Sync/Frequency.hpp"
#include "r4dio/Module/Sync/Gardner.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_sync(py::module_& m)
{
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Detector<R, IQ>;
          py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
            m, class_name<R, IQ>("Detector").c_str(), "Detection of a known sequence and alignment of the frames.");
          c.def(py::init<const size_t, const std::vector<std::complex<R>>&, const size_t, const R, const size_t>(), "n"_a,
                "preamble"_a, "sps"_a, "threshold"_a, "n_lags"_a = 0);
          c.def(py::init<const size_t, const std::vector<std::complex<R>>&, const std::vector<size_t>&,
                         const std::vector<size_t>&, const size_t, const R, const size_t, const int, const double,
                         const size_t, const bool>(),
                "n"_a, "symbols"_a, "positions"_a, "fields"_a, "sps"_a, "threshold"_a, "n_lags"_a, "method"_a,
                "nu_max"_a, "n_nu"_a, "correct"_a);
          c.def_property_readonly("sps", &M::get_sps)
            .def_property_readonly("n_lags", &M::get_n_lags, "0: NCC; K > 0: differential score (DNCC) on K lags.")
            .def_property_readonly("threshold", &M::get_threshold)
            .def_property_readonly("preamble", &M::get_preamble, "The known symbols.")
            .def_property_readonly("positions", &M::get_positions, "Positions of the known symbols, in symbols.")
            .def_property_readonly("fields", &M::get_fields, "Field of each known symbol.")
            .def_property_readonly("method", &M::get_method, "0: NCC (DNCC if n_lags > 0), 1: Chiani, 2: JDA.")
            .def_property_readonly("nu_max", &M::get_nu_max)
            .def_property_readonly("n_nu", &M::get_n_nu)
            .def_property_readonly("correct", &M::get_correct)
            .def_property_readonly("n_skipped", &M::get_n_skipped, "Frames skipped (best score below the threshold).");
          def_block_properties<M>(c);
      });

    auto gardner = [&m]<typename R>()
    {
        using M = r4dio::Gardner<R>;
        py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, ("Gardner_" + dtype_name<R>()).c_str(),
                                                                           "Symbol timing recovery (Gardner loop).");
        c.def(py::init<const size_t, const size_t, const double, const double, const double, const size_t>(), "n"_a,
              "sps"_a, "bandwidth"_a, "damping"_a, "detector_gain"_a, "n_lead"_a);
        c.def_property_readonly("sps", &M::get_sps)
          .def_property_readonly("n_lead", &M::get_n_lead)
          .def_property_readonly("bandwidth", &M::get_bandwidth)
          .def_property_readonly("damping", &M::get_damping)
          .def_property_readonly("detector_gain", &M::get_detector_gain)
          .def_property_readonly("period", &M::get_period, "Current symbol period, in samples.")
          .def_property_readonly("n_skipped", &M::get_n_skipped, "Frames skipped for lack of symbols.")
          .def_property_readonly("queue_size", &M::get_queue_size, "Symbols waiting in the queue.")
          .def_property("hold", &M::get_hold, &M::set_hold, "Symbols over which the period is held (1: every symbol).");
        def_block_properties<M>(c);
    };
    gardner.template operator()<float>();
    gardner.template operator()<double>();

    auto carrier = [&m]<typename R>()
    {
        const std::string d = dtype_name<R>();
        {
            using M = r4dio::Freq_power<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, ("Freq_power_" + d).c_str(),
                                                                               "Coarse frequency of an M-PSK signal.");
            c.def(py::init<const size_t, const size_t, const size_t, const double>(), "n"_a, "M"_a, "n_fft"_a, "alpha"_a);
            c.def_property_readonly("M", &M::get_M)
              .def_property_readonly("n_fft", &M::get_n_fft)
              .def_property_readonly("alpha", &M::get_alpha)
              .def_property_readonly("nu", &M::get_nu, "Estimate of the frequency, in cycles per sample.");
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::Pilots<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, ("Pilots_" + d).c_str(),
                                                                               "Frequency and phase from pilots.");
            c.def(py::init<const size_t, const std::vector<std::complex<R>>&, const std::vector<size_t>&, const size_t,
                           const double, const int, const size_t>(),
                  "n"_a, "pilots"_a, "positions"_a, "n_lags"_a, "alpha"_a, "method"_a = 0, "n_fft"_a = 0);
            c.def(py::init<const size_t, const std::vector<std::vector<std::complex<R>>>&, const std::vector<size_t>&,
                           const size_t, const double, const int, const size_t>(),
                  "n"_a, "blocks"_a, "positions"_a, "n_lags"_a, "alpha"_a, "method"_a, "n_fft"_a);
            c.def_property_readonly("n_lags", &M::get_n_lags)
              .def_property_readonly("method", &M::get_method,
                                     "0: Luise-Reggiannini, 1: Mengali-Morelli, 2: Rife-Boorstyn, 3: phase only, 4: fine "
                                     "(first and last blocks).")
              .def_property_readonly("blocks", &M::get_blocks)
              .def_property_readonly("n_fft", &M::get_n_fft)
              .def_property_readonly("alpha", &M::get_alpha)
              .def_property_readonly("positions", &M::get_positions)
              .def_property_readonly("pilots", &M::get_pilots)
              .def_property_readonly("nu", &M::get_nu, "Estimate of the frequency, in cycles per sample.");
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::Costas<R>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(m, ("Costas_" + d).c_str(),
                                                                               "Phase loop for M-PSK signals.");
            c.def(py::init<const size_t, const size_t, const double, const double, const double, const double>(),
                  "n"_a, "M"_a, "bandwidth"_a, "damping"_a, "offset"_a, "nu0"_a = 0.0);
            c.def_property_readonly("M", &M::get_M)
              .def_property_readonly("nu0", &M::get_nu0, "Initial frequency of the loop, in cycles per sample.")
              .def_property_readonly("bandwidth", &M::get_bandwidth)
              .def_property_readonly("damping", &M::get_damping)
              .def_property_readonly("offset", &M::get_offset)
              .def_property_readonly("phase", &M::get_phase, "Current phase correction, in radians.")
              .def_property_readonly("nu", &M::get_nu, "Residual frequency followed, in cycles per sample.");
            def_block_properties<M>(c);
        }
    };
    carrier.template operator()<float>();
    carrier.template operator()<double>();
}
