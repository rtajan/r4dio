#include <pybind11/complex.h>

#include "common.hpp"
#include "r4dio/Module/Operation/Abs2.hpp"
#include "r4dio/Module/Operation/Elementwise.hpp"

namespace py = pybind11;
using namespace py::literals;

namespace
{
using namespace r4dio;
using namespace r4dio::wrapper;

const char*
mode(const bool iq)
{
    return iq ? "iq" : "real";
}

//! Unary operator: `<Base>_<dtype>_<iq|real>` (mode of the input).
template<class Op, bool KEEP_IQ>
void
wrap_unary(py::module_& m, const std::string& base, const char* doc)
{
    for_each_variant(
      [&]<typename R, bool IQ>()
      {
          using M = Unary<R, IQ, KEEP_IQ && IQ, Op>;
          py::class_<M, spu::module::Stateful> c(m, class_name<R, IQ>(base).c_str(), doc);
          c.def(py::init<const size_t>(), "n"_a);
          def_block_properties<M>(c);
      });
}

//! Binary operator: `<Base>_<dtype>_<iq|real>_<iq|real>` (modes of in0 and in1).
template<class Op, typename R, bool IQ_A, bool IQ_B, bool IQ_OUT>
void
wrap_binary_variant(py::module_& m, const std::string& base, const char* doc)
{
    using M = Binary<R, IQ_A, IQ_B, IQ_OUT, Op>;
    const std::string name = base + "_" + dtype_name<R>() + "_" + mode(IQ_A) + "_" + mode(IQ_B);
    py::class_<M, spu::module::Stateful> c(m, name.c_str(), doc);
    c.def(py::init<const size_t>(), "n"_a);
    c.def_property_readonly("n", &M::get_n, "Number of samples per frame.");
    c.def_property_readonly_static("iq_out", [](py::object) { return M::iq_out; });
}

template<class Op>
void
wrap_binary(py::module_& m, const std::string& base, const char* doc)
{
    auto per_dtype = [&]<typename R>()
    {
        wrap_binary_variant<Op, R, false, false, false>(m, base, doc);
        wrap_binary_variant<Op, R, false, true, true>(m, base, doc);
        wrap_binary_variant<Op, R, true, false, true>(m, base, doc);
        wrap_binary_variant<Op, R, true, true, true>(m, base, doc);
    };
    per_dtype.template operator()<float>();
    per_dtype.template operator()<double>();
}

template<class Op, typename R, bool IQ_IN, bool IQ_OUT>
void
wrap_const(py::module_& m, const std::string& base)
{
    using M = Const<R, IQ_IN, IQ_OUT, Op>;
    const std::string name = base + "_" + dtype_name<R>() + "_" + mode(IQ_IN) + "_" + mode(IQ_OUT);
    py::class_<M, spu::module::Stateful> c(m, name.c_str(), "Operation with a real or complex constant.");
    c.def(py::init<const size_t, const std::complex<R>>(), "n"_a, "c"_a);
    c.def_property_readonly("c", &M::get_c, "The constant.");
    def_block_properties<M>(c);
}

template<class Op>
void
wrap_consts(py::module_& m, const std::string& base)
{
    wrap_const<Op, float, true, true>(m, base);
    wrap_const<Op, float, false, false>(m, base);
    wrap_const<Op, float, false, true>(m, base);
    wrap_const<Op, double, true, true>(m, base);
    wrap_const<Op, double, false, false>(m, base);
    wrap_const<Op, double, false, true>(m, base);
}
} // namespace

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

    wrap_unary<kernel::Op_abs, false>(m, "Abs", "Magnitude |x| (real output).");
    wrap_unary<kernel::Op_angle, false>(m, "Angle", "Argument of x in radians, in [-pi, pi] (real output).");
    wrap_unary<kernel::Op_real, false>(m, "Real", "Real part of x (real output).");
    wrap_unary<kernel::Op_imag, false>(m, "Imag", "Imaginary part of x (real output).");
    wrap_unary<kernel::Op_conj, true>(m, "Conj", "Complex conjugate of x.");

    wrap_binary<kernel::Op_add>(m, "Add", "Sum in0 + in1, sample by sample.");
    wrap_binary<kernel::Op_sub>(m, "Sub", "Difference in0 - in1, sample by sample.");
    wrap_binary<kernel::Op_mul>(m, "Mul", "Product in0 * in1, sample by sample.");
    wrap_binary<kernel::Op_div>(m, "Div", "Quotient in0 / in1, sample by sample.");
    wrap_binary<kernel::Op_mul_conj>(m, "Mul_conj", "Product in0 * conj(in1), sample by sample.");
    wrap_binary_variant<kernel::Op_to_iq, float, false, false, true>(m, "To_iq", "IQ signal in0 + j in1.");
    wrap_binary_variant<kernel::Op_to_iq, double, false, false, true>(m, "To_iq", "IQ signal in0 + j in1.");

    wrap_consts<kernel::Op_mul>(m, "Mul_const");
    wrap_consts<kernel::Op_add>(m, "Add_const");
}
