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
#include <cstring>

// SIMD version of `fir`, with the vector extensions of GCC and Clang. On x86-64 it is compiled for
// AVX2 whatever the options of the build, and `fir` calls it when the processor has AVX2.
#if defined(__GNUC__) || defined(__clang__)
#define R4DIO_FIR_SIMD
#if defined(__x86_64__)
#define R4DIO_FIR_TARGET __attribute__((target("avx2")))
#else
#define R4DIO_FIR_TARGET
#endif
#endif

namespace r4dio
{
namespace kernel
{

#ifdef R4DIO_FIR_SIMD
/*!
 * Outputs [i, i + N V) of `fir`, by registers of V reals: the sums stay in N registers during the
 * loop on the coefficients, instead of going through the memory for each coefficient.
 */
template<typename R, size_t S, size_t V, size_t N>
R4DIO_FIR_TARGET __attribute__((always_inline)) inline void
fir_block(const R* h, const size_t L, const R* ext, R* y, const size_t i)
{
    typedef R vec __attribute__((vector_size(V * sizeof(R))));
    vec sum[N] = {};
    for (size_t k = 0; k < L; k++)
    {
        const R* e = ext + i + S * (L - 1 - k);
        const vec hk = h[k] - vec{};
        for (size_t v = 0; v < N; v++)
        {
            vec x;
            std::memcpy(&x, e + v * V, sizeof(vec));
            sum[v] += hk * x;
        }
    }
    std::memcpy(y + i, sum, sizeof(sum));
}

/*!
 * `fir` by blocks of 6 registers of 32 bytes, then of 1, then real by real. Each output is the same
 * sum, in the same order, as in the plain loops of `fir`: the results are the same, bit for bit
 * (AVX2 without FMA: a fused product would change the last bits).
 */
template<typename R, size_t S>
R4DIO_FIR_TARGET void
fir_simd(const R* h, const size_t L, const R* ext, R* y, const size_t n_reals)
{
    constexpr size_t V = 32 / sizeof(R);
    size_t i = 0;
    for (; i + 6 * V <= n_reals; i += 6 * V)
        fir_block<R, S, V, 6>(h, L, ext, y, i);
    for (; i + V <= n_reals; i += V)
        fir_block<R, S, V, 1>(h, L, ext, y, i);
    for (; i < n_reals; i++)
    {
        R sum = R(0);
        for (size_t k = 0; k < L; k++)
            sum += h[k] * ext[i + S * (L - 1 - k)];
        y[i] = sum;
    }
}
#endif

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
#ifdef R4DIO_FIR_SIMD
#ifdef __x86_64__
    static const bool simd = __builtin_cpu_supports("avx2");
#else
    constexpr bool simd = true;
#endif
    if (simd)
        return fir_simd<R, S>(h, L, ext, y, n_reals);
#endif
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
