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

/*!
 * The same filter when its L coefficients are all equal to c (a moving sum or average):
 * y[i] = c sum_{k=0}^{L-1} ext[i + S k], with the same `ext` as `fir`.
 *
 * The sum of L shifted copies is built by doubling, W_2w[i] = W_w[i] + W_w[i + S w], and
 * adding the W_w of the bits of L: about log2(L) + popcount(L) passes on the data instead of
 * L, each one contiguous and vectorizable; no running sum, so no error that grows with the
 * frames. `work` is a buffer of S (L-1) + n_reals reals, overwritten.
 */
template<typename R, size_t S>
inline void
fir_equal(const R c, const size_t L, const R* ext, R* work, R* y, const size_t n_reals)
{
    size_t len = S * (L - 1) + n_reals; // reals of the current window sums W_w
    const R* cur = ext;                 // W_1: the samples themselves
    size_t w = 1, off = 0;              // W_w, and the samples already summed in y
    bool first = true;
    while (true)
    {
        if (L & w)
        {
            const R* src = cur + S * off;
            if (first)
                for (size_t i = 0; i < n_reals; i++)
                    y[i] = src[i];
            else
                for (size_t i = 0; i < n_reals; i++)
                    y[i] += src[i];
            first = false;
            off += w;
        }
        if (2 * w > L) break;
        // W_2w, in place in `work`: each value reads one further on, not yet overwritten
        len -= S * w;
        const R* a = cur;
        const R* b = cur + S * w;
        for (size_t i = 0; i < len; i++)
            work[i] = a[i] + b[i];
        cur = work;
        w *= 2;
    }
    for (size_t i = 0; i < n_reals; i++)
        y[i] *= c;
}

} // namespace kernel
} // namespace r4dio

#endif // R4DIO_KERNEL_FIR_HPP_
