/*!
 * \file
 * \brief FFT of one frame, with pocketfft (the only file of R4DIO that includes it).
 */
#ifndef R4DIO_KERNEL_FFT_HPP_
#define R4DIO_KERNEL_FFT_HPP_

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

#include <pocketfft_hdronly.h>

namespace r4dio
{
namespace kernel
{

/*!
 * \class FFT
 * Complex and real FFTs of size n; the plan is computed once, at construction. Not
 * thread-safe: each clone of a module has its own FFT object.
 */
template<typename R>
class FFT
{
    size_t n;
    std::shared_ptr<pocketfft::detail::pocketfft_c<R>> plan_c;
    std::shared_ptr<pocketfft::detail::pocketfft_r<R>> plan_r;
    std::vector<R> work;

  public:
    explicit FFT(const size_t n)
      : n(n)
      , plan_c(std::make_shared<pocketfft::detail::pocketfft_c<R>>(n))
      , plan_r(std::make_shared<pocketfft::detail::pocketfft_r<R>>(n))
      , work(n)
    {
    }

    // The plans are read-only once built: copies may share them; the work buffer is copied.
    FFT(const FFT&) = default;

    size_t size() const { return this->n; }

    //! In place: c[k] = scale * sum_t c[t] exp(-+2j pi k t / n) (forward: minus sign).
    void c2c(std::complex<R>* c, const bool forward, const R scale) const
    {
        this->plan_c->exec(reinterpret_cast<pocketfft::detail::cmplx<R>*>(c), scale, forward);
    }

    //! Forward FFT of n reals: the n / 2 + 1 first bins in `out`.
    void r2c(const R* in, std::complex<R>* out, const R scale)
    {
        std::copy(in, in + this->n, this->work.begin());
        this->plan_r->exec(this->work.data(), scale, true); // FFTPACK order: r0, r1, i1, r2, i2...
        out[0] = { this->work[0], R(0) };
        for (size_t k = 1; k < (this->n + 1) / 2; k++)
            out[k] = { this->work[2 * k - 1], this->work[2 * k] };
        if (this->n % 2 == 0) out[this->n / 2] = { this->work[this->n - 1], R(0) };
    }

    //! Inverse FFT of the n / 2 + 1 first bins of a Hermitian spectrum: n reals in `out`.
    void c2r(const std::complex<R>* in, R* out, const R scale)
    {
        out[0] = in[0].real();
        for (size_t k = 1; k < (this->n + 1) / 2; k++)
        {
            out[2 * k - 1] = in[k].real();
            out[2 * k] = in[k].imag();
        }
        if (this->n % 2 == 0) out[this->n - 1] = in[this->n / 2].real();
        this->plan_r->exec(out, scale, false);
    }
};

} // namespace kernel
} // namespace r4dio

#endif // R4DIO_KERNEL_FFT_HPP_
