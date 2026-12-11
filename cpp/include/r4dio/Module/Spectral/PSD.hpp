/*!
 * \file
 * \brief Power spectral density of each frame (Welch, no overlap), averaged over frames.
 */
#ifndef R4DIO_SPECTRAL_PSD_HPP_
#define R4DIO_SPECTRAL_PSD_HPP_

#include <algorithm>
#include <complex>
#include <vector>

#include "r4dio/Kernel/fft.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class PSD
 * A frame of n samples is cut in n / n_fft segments; each one is multiplied by the window w,
 * then P[k] = mean over the segments of |FFT[k]|^2 / sum(w^2) (density per unit of normalized
 * frequency, as scipy.signal.welch with fs = 1). IQ input: the n_fft bins, the negative
 * frequencies first (fftshift). Real input: the n_fft / 2 + 1 bins of the positive
 * frequencies, doubled except at 0 and n_fft / 2 (one-sided). Averaged over the frames:
 * S += alpha (P - S), the first frame sets S. Output: S (reals). Task `psd`. Replicable
 * only if alpha = 1 (no memory).
 */
template<typename R, bool IQ>
class PSD : public Block<R, IQ, false>
{
  protected:
    const size_t n_fft;
    const std::vector<R> window;
    const R alpha;
    kernel::FFT<R> fft;
    std::vector<std::complex<R>> work;
    std::vector<double> acc, avg;
    double wpow = 0;
    bool first = true;

  public:
    PSD(const size_t n, const size_t n_fft, const std::vector<R>& window, const R alpha)
      : Block<R, IQ, false>("PSD", "psd", n, IQ ? std::max<size_t>(n_fft, 1) : std::max<size_t>(n_fft, 1) / 2 + 1)
      , n_fft(n_fft)
      , window(window)
      , alpha(alpha)
      , fft(std::max<size_t>(n_fft, 1))
      , work(n_fft)
      , acc(this->n_out)
      , avg(this->n_out)
    {
        if (n_fft == 0 || n % n_fft)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the frame has to be a whole number of segments of 'n_fft' samples.");
        if (window.size() != n_fft)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "the window has 'n_fft' values.");
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
        for (auto w : window)
            this->wpow += double(w) * double(w);
        if (!(this->wpow > 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "the window is null.");
        if (alpha == 1) this->make_replicable();
    }

    PSD* clone() const override
    {
        auto m = new PSD(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_fft() const { return this->n_fft; }
    R get_alpha() const { return this->alpha; }
    const std::vector<R>& get_window() const { return this->window; }

    void reset() { this->first = true; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t N = this->n_fft, S = this->n_in / N, B = this->n_out;
        std::fill(this->acc.begin(), this->acc.end(), 0.0);
        for (size_t s = 0; s < S; s++)
        {
            for (size_t t = 0; t < N; t++)
            {
                const size_t i = s * N + t;
                if constexpr (IQ)
                    this->work[t] = std::complex<R>(in[2 * i], in[2 * i + 1]) * this->window[t];
                else
                    this->work[t] = std::complex<R>(in[i] * this->window[t], R(0));
            }
            this->fft.c2c(this->work.data(), true, R(1));
            for (size_t b = 0; b < B; b++)
            {
                const size_t k = IQ ? (b + (N + 1) / 2) % N : b; // fftshift: bin -N/2 first
                this->acc[b] += std::norm(std::complex<double>(this->work[k]));
            }
        }
        for (size_t b = 0; b < B; b++)
        {
            double p = this->acc[b] / (double(S) * this->wpow);
            if constexpr (!IQ)
                if (b != 0 && !(N % 2 == 0 && b == N / 2)) p *= 2;
            this->avg[b] = this->first ? p : this->avg[b] + double(this->alpha) * (p - this->avg[b]);
            out[b] = R(this->avg[b]);
        }
        this->first = false;
    }
};

} // namespace r4dio

#endif // R4DIO_SPECTRAL_PSD_HPP_
