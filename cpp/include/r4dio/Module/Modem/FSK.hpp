/*!
 * \file
 * \brief Continuous-phase FSK modulator (CPFSK), with an optional shaping of the frequency.
 */
#ifndef R4DIO_FSK_HPP_
#define R4DIO_FSK_HPP_

#include <cmath>
#include <numbers>
#include <vector>

#include "r4dio/Kernel/fir.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class FSK_mod
 * Continuous-phase FSK: each symbol a[m] (a real: +-1 for a 2-FSK, +-1, +-3... for a M-FSK)
 * holds the frequency a[m] deviation (cycles per sample) during `sps` samples; this
 * rectangular frequency goes through the filter `g` (one coefficient 1: none; a Gaussian
 * pulse: GFSK), then the phase accumulates it:
 * phi[t] = phi[t-1] + 2 pi deviation f[t], out[t] = exp(j phi[t]).
 * Continuous across frames (the phase and the end of the filter are kept), not replicable;
 * `reset()` starts again from phase 0. Task `modulate`, real in (n symbols), IQ out (n sps).
 */
template<typename R>
class FSK_mod
  : public Block<R, false, true>
  , public spu::tools::Interface_reset
{
  protected:
    const size_t sps;
    const R deviation;
    const std::vector<R> g; /*!< Filter of the frequency, g[0] on the current sample. */
    std::vector<R> ext;     /*!< The g.size() - 1 previous frequencies, then the current frame. */
    std::vector<R> f;       /*!< The filtered frequency of the frame. */
    double phase;

  public:
    FSK_mod(const size_t n, const size_t sps, const R deviation, const std::vector<R>& g)
      : Block<R, false, true>("FSK_mod", "modulate", n, n * sps)
      , sps(sps)
      , deviation(deviation)
      , g(g)
      , ext(g.empty() ? 0 : g.size() - 1 + n * sps, R(0))
      , f(n * sps)
      , phase(0)
    {
        if (sps == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to be > 0.");
        if (!(deviation > 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'deviation' has to be > 0.");
        if (g.empty())
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'g' has to hold at least one coefficient.");
    }

    virtual ~FSK_mod() = default;

    FSK_mod* clone() const override
    {
        auto m = new FSK_mod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_sps() const { return this->sps; }
    R get_deviation() const { return this->deviation; }
    const std::vector<R>& get_g() const { return this->g; }
    void reset() override
    {
        std::fill(this->ext.begin(), this->ext.end(), R(0));
        this->phase = 0;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t L = this->g.size(), h = L - 1, n = this->n_out;
        for (size_t m = 0; m < this->n_in; m++)
            std::fill(this->ext.begin() + h + m * this->sps, this->ext.begin() + h + (m + 1) * this->sps, in[m]);
        kernel::fir<R, 1>(this->g.data(), L, this->ext.data(), this->f.data(), n);
        std::copy(this->ext.begin() + n, this->ext.begin() + n + h, this->ext.begin());

        const double k = 2 * std::numbers::pi * double(this->deviation);
        double phi = this->phase;
        for (size_t t = 0; t < n; t++)
        {
            phi += k * double(this->f[t]);
            out[2 * t] = R(std::cos(phi));
            out[2 * t + 1] = R(std::sin(phi));
        }
        this->phase = std::remainder(phi, 2 * std::numbers::pi);
    }
};

} // namespace r4dio

#endif // R4DIO_FSK_HPP_
