/*!
 * \file
 * \brief Analog and frequency demodulators of an IQ signal: FM (with an optional
 *        de-emphasis), AM (envelope) and FSK (mean frequency of each symbol).
 */
#ifndef R4DIO_DEMOD_HPP_
#define R4DIO_DEMOD_HPP_

#include <cmath>
#include <algorithm>
#include <complex>
#include <vector>
#include <numbers>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class FM_demod
 * Frequency discriminator: d[t] = gain arg(x[t] conj(x[t-1])) / (2 pi), the instantaneous
 * frequency in cycles per sample times `gain`, then an optional one-pole low-pass
 * (de-emphasis) y[t] = (1 - a) d[t] + a y[t-1] (a = 0: none). Continuous across frames
 * (the last sample and y are kept), not replicable. Task `demodulate`, IQ in, real out.
 */
template<typename R>
class FM_demod
  : public Block<R, true, false>
  , public spu::tools::Interface_reset
{
  protected:
    const R gain, a;
    std::complex<R> last;
    R y;

  public:
    FM_demod(const size_t n, const R gain, const R a)
      : Block<R, true, false>("FM_demod", "demodulate", n, n)
      , gain(gain)
      , a(a)
      , last(R(1), R(0))
      , y(0)
    {
        if (!(a >= 0 && a < 1)) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'a' has to be in [0, 1).");
    }

    virtual ~FM_demod() = default;

    FM_demod* clone() const override
    {
        auto m = new FM_demod(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_gain() const { return this->gain; }
    R get_a() const { return this->a; }
    void reset() override
    {
        this->last = { R(1), R(0) };
        this->y = 0;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const R k = this->gain / R(2 * std::numbers::pi);
        auto prev = this->last;
        if (this->a == 0)
            for (size_t i = 0; i < this->n_in; i++)
            {
                const auto x = kernel::load<true>(in, i);
                out[i] = k * std::arg(x * std::conj(prev));
                prev = x;
            }
        else
        {
            const R a = this->a, b = R(1) - a;
            R y = this->y;
            for (size_t i = 0; i < this->n_in; i++)
            {
                const auto x = kernel::load<true>(in, i);
                y = b * k * std::arg(x * std::conj(prev)) + a * y;
                out[i] = y;
                prev = x;
            }
            this->y = y;
        }
        this->last = prev;
    }
};

/*!
 * \class AM_demod
 * Envelope detector: e[t] = |x[t]|. With alpha > 0 the mean envelope (the carrier) is
 * tracked, A <- A + alpha (e[t] - A), and y[t] = e[t] / A - 1 (the modulating signal times
 * the modulation index); with alpha = 0, y[t] = e[t]. Not replicable (A). Task `demodulate`,
 * IQ in, real out.
 */
template<typename R>
class AM_demod
  : public Block<R, true, false>
  , public spu::tools::Interface_reset
{
  protected:
    const R alpha;
    R A;

  public:
    AM_demod(const size_t n, const R alpha)
      : Block<R, true, false>("AM_demod", "demodulate", n, n)
      , alpha(alpha)
      , A(0)
    {
        if (!(alpha >= 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in [0, 1].");
        if (alpha == 0) this->make_replicable();
    }

    virtual ~AM_demod() = default;

    AM_demod* clone() const override
    {
        auto m = new AM_demod(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_alpha() const { return this->alpha; }
    R get_carrier() const { return this->A; }
    void reset() override { this->A = 0; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        if (this->alpha == 0)
        {
            for (size_t i = 0; i < this->n_in; i++)
                out[i] = std::abs(kernel::load<true>(in, i));
            return;
        }
        R A = this->A;
        size_t i = 0;
        if (A == 0 && this->n_in) // first frame: start from the mean of the frame, not from 0
        {
            double s = 0;
            for (size_t j = 0; j < this->n_in; j++)
                s += std::abs(kernel::load<true>(in, j));
            A = R(s / double(this->n_in));
        }
        for (; i < this->n_in; i++)
        {
            const R e = std::abs(kernel::load<true>(in, i));
            A += this->alpha * (e - A);
            out[i] = A > 0 ? e / A - R(1) : R(0);
        }
        this->A = A;
    }
};

/*!
 * \class Diff_demod
 * Differential phase detector: for each symbol k of `sps` samples, at the sample
 * t = k sps + offset, y[k] = arg(x[t] conj(x[t - delay sps])) in radians: the phase turned
 * over `delay` symbols. Non-coherent: no carrier phase needed, and a frequency offset nu only
 * adds 2 pi nu delay sps. The frames start on a symbol. Continuous across frames (the last
 * delay sps samples are kept), not replicable. Task `demodulate`, IQ in, `n / sps` reals out.
 */
template<typename R>
class Diff_demod
  : public Block<R, true, false>
  , public spu::tools::Interface_reset
{
  protected:
    using C = std::complex<R>;
    const size_t sps, delay, offset, D;
    std::vector<C> hist; // the last D samples of the previous frames

  public:
    Diff_demod(const size_t n, const size_t sps, const size_t delay, const size_t offset)
      : Block<R, true, false>("Diff_demod", "demodulate", n, sps ? n / sps : 1)
      , sps(sps)
      , delay(delay)
      , offset(offset)
      , D(delay * sps)
      , hist(delay * sps, C(1))
    {
        if (sps == 0 || n % sps)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to divide 'n'.");
        if (delay == 0 || offset >= sps)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "'delay' >= 1 and 0 <= 'offset' < 'sps' are required.");
    }

    virtual ~Diff_demod() = default;

    Diff_demod* clone() const override
    {
        auto m = new Diff_demod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_sps() const { return this->sps; }
    size_t get_delay() const { return this->delay; }
    size_t get_offset() const { return this->offset; }
    void reset() override { std::fill(this->hist.begin(), this->hist.end(), C(1)); }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t n = this->n_in, D = this->D;
        for (size_t k = 0; k < this->n_out; k++)
        {
            const size_t t = k * this->sps + this->offset;
            const C x = kernel::load<true>(in, t);
            const C p = t >= D ? kernel::load<true>(in, t - D) : this->hist[t]; // hist[j]: sample j - D
            out[k] = std::arg(x * std::conj(p));
        }
        if (n >= D)
            for (size_t j = 0; j < D; j++)
                this->hist[j] = kernel::load<true>(in, n - D + j);
        else
        {
            std::move(this->hist.begin() + n, this->hist.end(), this->hist.begin());
            for (size_t j = 0; j < n; j++)
                this->hist[D - n + j] = kernel::load<true>(in, j);
        }
    }
};

/*!
 * \class FSK_demod
 * FSK demodulator: mean instantaneous frequency (cycles per sample) of each symbol of `sps`
 * samples, divided by `deviation`, so that the tones +-deviation give +-1 (and +-3, +-5...
 * for a M-FSK of spacing 2 deviation). The frames start on a symbol. Continuous across
 * frames (the last sample is kept), not replicable. Task `demodulate`, IQ in, `n / sps`
 * reals out.
 */
template<typename R>
class FSK_demod
  : public Block<R, true, false>
  , public spu::tools::Interface_reset
{
  protected:
    const size_t sps;
    const R deviation;
    std::complex<R> last;

  public:
    FSK_demod(const size_t n, const size_t sps, const R deviation)
      : Block<R, true, false>("FSK_demod", "demodulate", n, sps ? n / sps : 1)
      , sps(sps)
      , deviation(deviation)
      , last(R(1), R(0))
    {
        if (sps == 0 || n % sps)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to divide 'n'.");
        if (!(deviation > 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'deviation' has to be > 0.");
    }

    virtual ~FSK_demod() = default;

    FSK_demod* clone() const override
    {
        auto m = new FSK_demod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_sps() const { return this->sps; }
    R get_deviation() const { return this->deviation; }
    void reset() override { this->last = { R(1), R(0) }; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const R k = R(1) / (R(2 * std::numbers::pi) * this->deviation * R(this->sps));
        auto prev = this->last;
        for (size_t s = 0; s < this->n_out; s++)
        {
            R acc = 0;
            for (size_t j = 0; j < this->sps; j++)
            {
                const auto x = kernel::load<true>(in, s * this->sps + j);
                acc += std::arg(x * std::conj(prev));
                prev = x;
            }
            out[s] = k * acc;
        }
        this->last = prev;
    }
};

} // namespace r4dio

#endif // R4DIO_DEMOD_HPP_
