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
#include <mipp.h>

namespace r4dio
{
namespace kernel
{

/*!
 * Outputs [i, i + B V) of `fir`, V being the number of reals of a MIPP register: the sums stay in B
 * registers during the loop on the coefficients, instead of going through the memory for each one.
 */
template<typename R, size_t S, size_t B>
inline void
fir_block(const R* h, const size_t L, const R* ext, R* y, const size_t i)
{
    constexpr size_t V = mipp::N<R>();
    mipp::Reg<R> sum[B];
    for (size_t b = 0; b < B; b++)
        sum[b].set0();
    for (size_t k = 0; k < L; k++)
    {
        const mipp::Reg<R> hk = h[k];
        const R* e = ext + i + S * (L - 1 - k);
        for (size_t b = 0; b < B; b++)
        {
            mipp::Reg<R> x;
            x.loadu(e + b * V);
            sum[b] = mipp::fmadd(hk, x, sum[b]);
        }
    }
    for (size_t b = 0; b < B; b++)
        sum[b].storeu(y + i + b * V);
}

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
    size_t i = 0;
#ifndef MIPP_64BIT
    if constexpr (sizeof(R) < 8) // no register of float64 on this processor (ARMv7)
#endif
    {
        constexpr size_t V = mipp::N<R>(), B = 8;
        for (; i + B * V <= n_reals; i += B * V)
            fir_block<R, S, B>(h, L, ext, y, i);
        for (; i + V <= n_reals; i += V)
            fir_block<R, S, 1>(h, L, ext, y, i);
    }
    for (; i < n_reals; i++)
    {
        R sum = R(0);
        for (size_t k = 0; k < L; k++)
            sum += h[k] * ext[i + S * (L - 1 - k)];
        y[i] = sum;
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
