#include <pybind11/complex.h>

#include "common.hpp"
#include "r4dio/Module/Sync/Detector.hpp"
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
          c.def(py::init<const size_t, const std::vector<std::complex<R>>&, const size_t, const R>(), "n"_a,
                "preamble"_a, "sps"_a, "threshold"_a);
          c.def_property_readonly("sps", &M::get_sps)
            .def_property_readonly("threshold", &M::get_threshold)
            .def_property_readonly("preamble", &M::get_preamble)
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
          .def_property_readonly("queue_size", &M::get_queue_size, "Symbols waiting in the queue.");
        def_block_properties<M>(c);
    };
    gardner.template operator()<float>();
    gardner.template operator()<double>();
}
