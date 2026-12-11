/*!
 * \file
 * \brief OFDM modulation and demodulation: subcarriers, inverse FFT and cyclic prefix.
 */
#ifndef R4DIO_MODULE_OFDM_HPP_
#define R4DIO_MODULE_OFDM_HPP_

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <sstream>
#include <vector>

#include "r4dio/Kernel/fft.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{
namespace detail
{
//! Checks the subcarriers (indices in [0, n_fft), each once) and the sizes.
inline void
check_ofdm(const size_t n_fft, const size_t n_cp, const std::vector<size_t>& carriers, const size_t n_symbols)
{
    std::stringstream message;
    if (n_fft == 0 || n_symbols == 0)
        message << "'n_fft' and 'n_symbols' have to be greater than 0.";
    else if (n_cp > n_fft)
        message << "'n_cp' (" << n_cp << ") cannot exceed 'n_fft' (" << n_fft << ").";
    else if (carriers.empty())
        message << "at least one subcarrier is needed.";
    else
    {
        std::vector<bool> seen(n_fft, false);
        for (auto k : carriers)
        {
            if (k >= n_fft)
            {
                message << "subcarrier " << k << " out of [0, " << n_fft << ").";
                break;
            }
            if (seen[k])
            {
                message << "subcarrier " << k << " given twice.";
                break;
            }
            seen[k] = true;
        }
    }
    if (!message.str().empty()) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
}
} // namespace detail

/*!
 * \class OFDM_mod
 * Each frame holds n_symbols OFDM symbols of K = carriers.size() complex values each. Symbol
 * m: X[carriers[k]] = in[m K + k], the other bins at 0, then
 * s[t] = 1/sqrt(K) sum_k X[k] exp(2j pi k t / n_fft) (unit power out for unit power in), and
 * the n_cp last samples are copied in front (cyclic prefix). Task `modulate`. Replicable.
 */
template<typename R>
class OFDM_mod : public Block<R, true, true>
{
  protected:
    const size_t n_fft, n_cp, n_symbols;
    const std::vector<size_t> carriers;
    kernel::FFT<R> fft;
    std::vector<std::complex<R>> work;

  public:
    OFDM_mod(const size_t n_fft, const size_t n_cp, const std::vector<size_t>& carriers, const size_t n_symbols)
      : Block<R, true, true>("OFDM_mod",
                             "modulate",
                             std::max<size_t>(carriers.size(), 1) * std::max<size_t>(n_symbols, 1),
                             (n_fft + n_cp) * std::max<size_t>(n_symbols, 1))
      , n_fft(n_fft)
      , n_cp(n_cp)
      , n_symbols(n_symbols)
      , carriers(carriers)
      , fft(std::max<size_t>(n_fft, 1))
      , work(n_fft)
    {
        detail::check_ofdm(n_fft, n_cp, carriers, n_symbols);
        this->make_replicable();
    }

    OFDM_mod* clone() const override
    {
        auto m = new OFDM_mod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_fft() const { return this->n_fft; }
    size_t get_n_cp() const { return this->n_cp; }
    size_t get_n_symbols() const { return this->n_symbols; }
    const std::vector<size_t>& get_carriers() const { return this->carriers; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const auto* x = reinterpret_cast<const std::complex<R>*>(in);
        auto* y = reinterpret_cast<std::complex<R>*>(out);
        const size_t K = this->carriers.size(), L = this->n_fft + this->n_cp;
        const R scale = R(1) / std::sqrt(R(K));
        for (size_t m = 0; m < this->n_symbols; m++)
        {
            std::fill(this->work.begin(), this->work.end(), std::complex<R>(0));
            for (size_t k = 0; k < K; k++)
                this->work[this->carriers[k]] = x[m * K + k];
            this->fft.c2c(this->work.data(), false, scale);
            auto* s = y + m * L;
            std::copy(this->work.end() - this->n_cp, this->work.end(), s);
            std::copy(this->work.begin(), this->work.end(), s + this->n_cp);
        }
    }
};

/*!
 * \class OFDM_demod
 * Inverse of OFDM_mod: for each symbol, the window of n_fft samples starts `backoff`
 * samples before the end of the cyclic prefix (a margin against timing errors), then
 * X[k] = sqrt(K)/n_fft sum_t s[t] exp(-2j pi k t / n_fft), corrected for the back-off, and
 * the values of the subcarriers are output. Task `demodulate`. Replicable.
 */
template<typename R>
class OFDM_demod : public Block<R, true, true>
{
  protected:
    const size_t n_fft, n_cp, n_symbols, backoff;
    const std::vector<size_t> carriers;
    kernel::FFT<R> fft;
    std::vector<std::complex<R>> work, correction;

  public:
    OFDM_demod(const size_t n_fft,
               const size_t n_cp,
               const std::vector<size_t>& carriers,
               const size_t n_symbols,
               const size_t backoff = 0)
      : Block<R, true, true>("OFDM_demod",
                             "demodulate",
                             (n_fft + n_cp) * std::max<size_t>(n_symbols, 1),
                             std::max<size_t>(carriers.size(), 1) * std::max<size_t>(n_symbols, 1))
      , n_fft(n_fft)
      , n_cp(n_cp)
      , n_symbols(n_symbols)
      , backoff(backoff)
      , carriers(carriers)
      , fft(std::max<size_t>(n_fft, 1))
      , work(n_fft)
      , correction(carriers.size())
    {
        detail::check_ofdm(n_fft, n_cp, carriers, n_symbols);
        if (backoff > n_cp)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "'backoff' cannot exceed 'n_cp'.");
        // starting d samples early delays the symbol by d: bin k turns by exp(-2j pi k d / n)
        for (size_t k = 0; k < carriers.size(); k++)
            this->correction[k] = std::polar(
              R(1), R(2 * std::numbers::pi * double(carriers[k]) * double(backoff) / double(n_fft)));
        this->make_replicable();
    }

    OFDM_demod* clone() const override
    {
        auto m = new OFDM_demod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_fft() const { return this->n_fft; }
    size_t get_n_cp() const { return this->n_cp; }
    size_t get_n_symbols() const { return this->n_symbols; }
    size_t get_backoff() const { return this->backoff; }
    const std::vector<size_t>& get_carriers() const { return this->carriers; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const auto* x = reinterpret_cast<const std::complex<R>*>(in);
        auto* y = reinterpret_cast<std::complex<R>*>(out);
        const size_t K = this->carriers.size(), L = this->n_fft + this->n_cp;
        const R scale = std::sqrt(R(K)) / R(this->n_fft);
        for (size_t m = 0; m < this->n_symbols; m++)
        {
            const auto* s = x + m * L + this->n_cp - this->backoff;
            std::copy(s, s + this->n_fft, this->work.begin());
            this->fft.c2c(this->work.data(), true, scale);
            for (size_t k = 0; k < K; k++)
                y[m * K + k] = this->work[this->carriers[k]] * this->correction[k];
        }
    }
};

} // namespace r4dio

#endif // R4DIO_MODULE_OFDM_HPP_
