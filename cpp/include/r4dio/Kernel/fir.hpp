/*!
 * \file
 * \brief FIR kernel with real coefficients, for real or interleaved IQ signals.
 *
 * The kernels are free functions, independent of StreamPU: they can be tested and
 * benchmarked alone, and optimized (MIPP) without touching the modules.
 */
#ifndef R4DIO_KERNEL_FIR_HPP_
#define R4DIO_KERNEL_FIR_HPP_

#include <cstddef>

namespace r4dio
{
namespace kernel
{

/*!
 * y[i] = sum_{k=0}^{L-1} h[k] ext[i + S (L-1-k)], for i in [0, n_reals).
 *
 * `ext` holds the L-1 previous samples followed by the current ones (S (L-1) + n_reals
 * reals). S is the stride between two samples: 1 for a real signal, 2 for an IQ signal
 * (the same real coefficient multiplies I and Q).
 */
template<typename R, size_t S>
inline void
fir(const R* h, const size_t L, const R* ext, R* y, const size_t n_reals)
{
    for (size_t i = 0; i < n_reals; i++)
        y[i] = R(0);
    // Loop on the coefficients outside: the inner loop is contiguous and vectorizable.
    for (size_t k = 0; k < L; k++)
    {
        const R hk = h[k];
        const R* e = ext + S * (L - 1 - k);
        for (size_t i = 0; i < n_reals; i++)
            y[i] += hk * e[i];
    }
}

} // namespace kernel
} // namespace r4dio

#endif // R4DIO_KERNEL_FIR_HPP_
