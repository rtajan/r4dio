#include "common.hpp"
#include "r4dio/Module/Spectral/FFT.hpp"
#include "r4dio/Module/Spectral/PSD.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_spectral(py::module_& m)
{
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::FFT<R, IQ>;
          py::class_<M, spu::module::Stateful> c(m, class_name<R, IQ>("FFT").c_str(), "FFT or inverse FFT of each frame.");
          c.def(py::init<const size_t, const bool, const R>(), "n"_a, "inverse"_a, "scale"_a);
          c.def_property_readonly("inverse", &M::is_inverse).def_property_readonly("scale", &M::get_scale);
          def_block_properties<M>(c);
      });

    auto per_dtype = [&m]<typename R>()
    {
        {
            using M = r4dio::RFFT<R>;
            py::class_<M, spu::module::Stateful> c(m, ("RFFT_" + dtype_name<R>()).c_str(), "FFT of real frames.");
            c.def(py::init<const size_t, const R>(), "n"_a, "scale"_a);
            c.def_property_readonly("scale", &M::get_scale);
            def_block_properties<M>(c);
        }
        {
            using M = r4dio::IRFFT<R>;
            py::class_<M, spu::module::Stateful> c(m, ("IRFFT_" + dtype_name<R>()).c_str(), "Inverse FFT to real frames.");
            c.def(py::init<const size_t, const R>(), "n"_a, "scale"_a);
            c.def_property_readonly("scale", &M::get_scale);
            def_block_properties<M>(c);
        }
    };
    per_dtype.template operator()<float>();
    per_dtype.template operator()<double>();
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::PSD<R, IQ>;
          py::class_<M, spu::module::Stateful> c(m, class_name<R, IQ>("PSD").c_str(), "Power spectral density.");
          c.def(py::init<const size_t, const size_t, const std::vector<R>&, const R>(), "n"_a, "n_fft"_a, "window"_a,
                "alpha"_a);
          def_block_properties<M>(c);
          c.def_property_readonly("n_fft", &M::get_n_fft)
            .def_property_readonly("alpha", &M::get_alpha)
            .def_property_readonly("window", &M::get_window)
            .def("reset", &M::reset, "Forgets the average: the next frame sets it.");
      });
}
