#include <cstdint>
#include <vector>

#include "common.hpp"
#include "r4dio/Module/LFSR/LFSR.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_lfsr(py::module_& m)
{
    using V = std::vector<uint64_t>;
    auto variants = [&m]<typename D>(const std::string& dname)
    {
        {
            using M = r4dio::LFSR_source<D>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, ("LFSR_source_" + dname).c_str(), "Source of the bits of an LFSR or Gold sequence.");
            c.def(py::init<const size_t, const V&, const V&, const size_t, const bool>(), "n"_a, "polynomials"_a,
                  "seeds"_a, "skip"_a, "per_frame"_a);
            c.def_property_readonly("n", &M::get_n)
              .def_property_readonly("skip", &M::get_skip)
              .def_property_readonly("per_frame", &M::get_per_frame);
        }
        {
            using M = r4dio::Scrambler<D>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, ("Scrambler_" + dname).c_str(), "Additive scrambler by an LFSR or Gold sequence.");
            c.def(py::init<const size_t, const V&, const V&, const size_t, const bool, const bool, const std::string&>(),
                  "n"_a, "polynomials"_a, "seeds"_a, "skip"_a, "per_frame"_a, "soft"_a, "task"_a);
            c.def_property_readonly("n", &M::get_n)
              .def_property_readonly("skip", &M::get_skip)
              .def_property_readonly("per_frame", &M::get_per_frame)
              .def_property_readonly("soft", &M::get_soft);
        }
        {
            using M = r4dio::Self_scrambler<D>;
            py::class_<M, spu::module::Stateful, spu::tools::Interface_reset> c(
              m, ("Self_scrambler_" + dname).c_str(), "Self-synchronizing (multiplicative) scrambler of hard bits.");
            c.def(py::init<const size_t, const uint64_t, const size_t, const uint64_t, const bool, const bool>(), "n"_a,
                  "taps"_a, "m"_a, "seed"_a, "per_frame"_a, "descramble"_a);
            c.def_property_readonly("n", &M::get_n)
              .def_property_readonly("per_frame", &M::get_per_frame)
              .def_property_readonly("inverse", &M::get_descramble);
        }
    };
    variants.template operator()<int8_t>("int8");
    variants.template operator()<int32_t>("int32");
    variants.template operator()<float>("float32");
    variants.template operator()<double>("float64");
}
