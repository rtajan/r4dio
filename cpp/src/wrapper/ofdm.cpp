#include <complex>
#include <vector>

#include <pybind11/complex.h>

#include "common.hpp"
#include "r4dio/Module/OFDM/Channel.hpp"
#include "r4dio/Module/OFDM/OFDM.hpp"
#include "r4dio/Module/Operation/Select.hpp"
#include "r4dio/Module/OFDM/OFDM_sync.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_ofdm(py::module_& m)
{
    auto variants = [&m]<typename R>()
    {
        {
            using M = r4dio::OFDM_mod<R>;
            py::class_<M, spu::module::Stateful> c(m, ("OFDM_mod_" + dtype_name<R>()).c_str(), "OFDM modulation.");
            c.def(py::init<const size_t, const size_t, const std::vector<size_t>&, const size_t>(), "n_fft"_a, "n_cp"_a,
                  "carriers"_a, "n_symbols"_a);
            def_block_properties<M>(c);
            c.def_property_readonly("n_fft", &M::get_n_fft)
              .def_property_readonly("n_cp", &M::get_n_cp)
              .def_property_readonly("n_symbols", &M::get_n_symbols)
              .def_property_readonly("carriers", &M::get_carriers);
        }
        {
            using M = r4dio::OFDM_demod<R>;
            py::class_<M, spu::module::Stateful> c(m, ("OFDM_demod_" + dtype_name<R>()).c_str(), "OFDM demodulation.");
            c.def(py::init<const size_t, const size_t, const std::vector<size_t>&, const size_t, const size_t>(),
                  "n_fft"_a, "n_cp"_a, "carriers"_a, "n_symbols"_a, "backoff"_a = 0);
            def_block_properties<M>(c);
            c.def_property_readonly("n_fft", &M::get_n_fft)
              .def_property_readonly("n_cp", &M::get_n_cp)
              .def_property_readonly("n_symbols", &M::get_n_symbols)
              .def_property_readonly("backoff", &M::get_backoff)
              .def_property_readonly("carriers", &M::get_carriers);
        }
        {
            using M = r4dio::OFDM_sync<R>;
            py::class_<M, spu::module::Stateful> c(m, ("OFDM_sync_" + dtype_name<R>()).c_str(),
                                                   "OFDM synchronization (Schmidl-Cox).");
            c.def(py::init<const size_t, const size_t, const size_t, const R, const R, const bool>(), "n"_a,
                  "n_fft"_a, "n_cp"_a, "threshold"_a, "alpha"_a, "correct"_a);
            def_block_properties<M>(c);
            c.def_property_readonly("n_fft", &M::get_n_fft)
              .def_property_readonly("n_cp", &M::get_n_cp)
              .def_property("threshold", &M::get_threshold, &M::set_threshold, "Detection threshold; a change applies from the next frame.")
              .def_property_readonly("alpha", &M::get_alpha)
              .def_property_readonly("correct", &M::get_correct)
              .def_property_readonly("nu", &M::get_nu)
              .def_property_readonly("n_skipped", &M::get_n_skipped);
        }
        {
            using M = r4dio::Channel_est<R>;
            py::class_<M, spu::module::Stateful> c(m, ("Channel_est_" + dtype_name<R>()).c_str(),
                                                   "Channel estimation on pilots.");
            c.def(py::init<const size_t, const size_t, const std::vector<size_t>&, const std::vector<std::complex<R>>&,
                           const std::vector<double>&>(),
                  "K"_a, "M"_a, "positions"_a, "pilots"_a, "freqs"_a);
            def_block_properties<M>(c);
            c.def_property_readonly("n_carriers", &M::get_n_carriers)
              .def_property_readonly("n_symbols", &M::get_n_symbols);
        }
        {
            using M = r4dio::Equalizer<R>;
            py::class_<M, spu::module::Stateful> c(m, ("Equalizer_" + dtype_name<R>()).c_str(), "Equalization.");
            c.def(py::init<const size_t, const R>(), "n"_a, "noise"_a);
            c.def_property_readonly("n", &M::get_n)
              .def_property("noise", &M::get_noise, &M::set_noise, "Noise power of the MMSE (0: zero forcing); a change applies from the next frame.")
              .def_property_readonly_static("iq_out", [](py::object) { return true; });
        }
    };
    variants.template operator()<float>();
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Select<R, IQ>;
          py::class_<M, spu::module::Stateful> c(m, class_name<R, IQ>("Select").c_str(), "Samples chosen by index.");
          c.def(py::init<const size_t, const std::vector<size_t>&>(), "n_in"_a, "indices"_a);
          def_block_properties<M>(c);
          c.def_property_readonly("indices", &M::get_indices);
      });
    variants.template operator()<double>();
}
