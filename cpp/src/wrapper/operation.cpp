#include "common.hpp"
#include "r4dio/Module/Operation/Abs2.hpp"

namespace py = pybind11;
using namespace py::literals;

void
r4dio::wrapper::wrap_operation(py::module_& m)
{
    for_each_variant(
      [&m]<typename R, bool IQ>()
      {
          using M = r4dio::Abs2<R, IQ>;
          py::class_<M, spu::module::Stateful> c(m, class_name<R, IQ>("Abs2").c_str(), "Squared magnitude |x|^2 (real output).");
          c.def(py::init<const size_t>(), "n"_a, "n: number of samples per frame.");
          def_block_properties<M>(c);
      });
}
