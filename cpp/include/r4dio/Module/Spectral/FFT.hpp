/*!
 * \file
 * \brief FFT, inverse FFT, real FFT and inverse real FFT of each frame (pocketfft).
 */
#ifndef R4DIO_SPECTRAL_FFT_HPP_
#define R4DIO_SPECTRAL_FFT_HPP_

#include <algorithm>
#include <complex>

#include "r4dio/Kernel/fft.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class FFT
 * FFT (or inverse FFT) of size n of each frame; a real input is seen as complex numbers of
 * null imaginary part. out[k] = scale * sum_t in[t] exp(-+2j pi k t / n), minus sign for the
 * forward transform. Task `fft` or `ifft`, sockets `in` and `out` (IQ). No memory: replicable.
 */
template<typename R, bool IQ_IN>
class FFT : public Block<R, IQ_IN, true>
{
  protected:
    const bool inverse;
    const R scale;
    kernel::FFT<R> fft;

  public:
    FFT(const size_t n, const bool inverse, const R scale)
      : Block<R, IQ_IN, true>(inverse ? "IFFT" : "FFT", inverse ? "ifft" : "fft", n, n)
      , inverse(inverse)
      , scale(scale)
      , fft(n)
    {
        this->make_replicable();
    }

    virtual ~FFT() = default;

    FFT* clone() const override
    {
        auto m = new FFT(*this);
        m->deep_copy(*this);
        return m;
    }

    bool is_inverse() const { return this->inverse; }
    R get_scale() const { return this->scale; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        auto c = reinterpret_cast<std::complex<R>*>(out);
        if constexpr (IQ_IN)
            std::copy(in, in + 2 * this->n_in, out);
        else
            for (size_t i = 0; i < this->n_in; i++)
                c[i] = { in[i], R(0) };
        this->fft.c2c(c, !this->inverse, this->scale);
    }
};

/*!
 * \class RFFT
 * Forward FFT of n reals: the n / 2 + 1 first bins (IQ). Task `rfft`. Replicable.
 */
template<typename R>
class RFFT : public Block<R, false, true>
{
  protected:
    const R scale;
    kernel::FFT<R> fft;

  public:
    RFFT(const size_t n, const R scale)
      : Block<R, false, true>("RFFT", "rfft", n, n / 2 + 1)
      , scale(scale)
      , fft(n)
    {
        this->make_replicable();
    }

    virtual ~RFFT() = default;

    RFFT* clone() const override
    {
        auto m = new RFFT(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_scale() const { return this->scale; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        this->fft.r2c(in, reinterpret_cast<std::complex<R>*>(out), this->scale);
    }
};

/*!
 * \class IRFFT
 * Inverse FFT of the n / 2 + 1 first bins of a Hermitian spectrum (IQ): n reals. The
 * imaginary parts of the bins 0 and n / 2 (n even) are ignored. Task `irfft`. Replicable.
 */
template<typename R>
class IRFFT : public Block<R, true, false>
{
  protected:
    const R scale;
    kernel::FFT<R> fft;

  public:
    IRFFT(const size_t n, const R scale)
      : Block<R, true, false>("IRFFT", "irfft", n / 2 + 1, n)
      , scale(scale)
      , fft(n)
    {
        this->make_replicable();
    }

    virtual ~IRFFT() = default;

    IRFFT* clone() const override
    {
        auto m = new IRFFT(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_scale() const { return this->scale; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        this->fft.c2r(reinterpret_cast<const std::complex<R>*>(in), out, this->scale);
    }
};

} // namespace r4dio

#endif // R4DIO_SPECTRAL_FFT_HPP_
