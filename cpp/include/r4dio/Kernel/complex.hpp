/*!
 * \file
 * \brief Element-wise operations on samples seen as complex numbers: load and store of real
 *        or IQ samples, and the operators of the element-wise modules.
 */
#ifndef R4DIO_KERNEL_COMPLEX_HPP_
#define R4DIO_KERNEL_COMPLEX_HPP_

#include <cmath>
#include <complex>
#include <cstddef>

namespace r4dio
{
namespace kernel
{

//! Sample `i` of a real (imaginary part 0) or IQ signal.
template<bool IQ, typename R>
inline std::complex<R>
load(const R* p, const size_t i)
{
    if constexpr (IQ)
        return { p[2 * i], p[2 * i + 1] };
    else
        return { p[i], R(0) };
}

//! Writes sample `i` of a real (real part only) or IQ signal.
template<bool IQ, typename R>
inline void
store(R* p, const size_t i, const std::complex<R>& z)
{
    if constexpr (IQ)
    {
        p[2 * i] = z.real();
        p[2 * i + 1] = z.imag();
    }
    else
        p[i] = z.real();
}

//! out[i] = Op(in[i]) for n samples.
template<class Op, bool IQ_IN, bool IQ_OUT, typename R>
inline void
unary(const R* in, R* out, const size_t n)
{
    for (size_t i = 0; i < n; i++)
        store<IQ_OUT>(out, i, Op::f(load<IQ_IN>(in, i)));
}

//! out[i] = Op(a[i], b[i]) for n samples.
template<class Op, bool IQ_A, bool IQ_B, bool IQ_OUT, typename R>
inline void
binary(const R* a, const R* b, R* out, const size_t n)
{
    for (size_t i = 0; i < n; i++)
        store<IQ_OUT>(out, i, Op::f(load<IQ_A>(a, i), load<IQ_B>(b, i)));
}

// Operators. Name: name of the module and of its task; iq_out(iq...): whether the output is IQ.
// clang-format off
struct Op_abs   { static constexpr const char* name = "abs";   template<typename R> static std::complex<R> f(const std::complex<R>& z) { return std::abs(z); } };
struct Op_angle { static constexpr const char* name = "angle"; template<typename R> static std::complex<R> f(const std::complex<R>& z) { return std::arg(z); } };
struct Op_real  { static constexpr const char* name = "real";  template<typename R> static std::complex<R> f(const std::complex<R>& z) { return z.real(); } };
struct Op_imag  { static constexpr const char* name = "imag";  template<typename R> static std::complex<R> f(const std::complex<R>& z) { return z.imag(); } };
struct Op_conj  { static constexpr const char* name = "conj";  template<typename R> static std::complex<R> f(const std::complex<R>& z) { return std::conj(z); } };

struct Op_add      { static constexpr const char* name = "add";      template<typename R> static std::complex<R> f(const std::complex<R>& a, const std::complex<R>& b) { return a + b; } };
struct Op_sub      { static constexpr const char* name = "sub";      template<typename R> static std::complex<R> f(const std::complex<R>& a, const std::complex<R>& b) { return a - b; } };
struct Op_mul      { static constexpr const char* name = "mul";      template<typename R> static std::complex<R> f(const std::complex<R>& a, const std::complex<R>& b) { return a * b; } };
struct Op_div      { static constexpr const char* name = "div";      template<typename R> static std::complex<R> f(const std::complex<R>& a, const std::complex<R>& b) { return a / b; } };
struct Op_mul_conj { static constexpr const char* name = "mul_conj"; template<typename R> static std::complex<R> f(const std::complex<R>& a, const std::complex<R>& b) { return a * std::conj(b); } };
struct Op_to_iq    { static constexpr const char* name = "to_iq";    template<typename R> static std::complex<R> f(const std::complex<R>& a, const std::complex<R>& b) { return { a.real(), b.real() }; } };
// clang-format on

} // namespace kernel
} // namespace r4dio

#endif // R4DIO_KERNEL_COMPLEX_HPP_
