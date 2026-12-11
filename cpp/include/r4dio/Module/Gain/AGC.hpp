/*!
 * \file
 * \brief Gain control: normalization of each frame, and automatic gain control (AGC).
 */
#ifndef R4DIO_AGC_HPP_
#define R4DIO_AGC_HPP_

#include <cmath>
#include <complex>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Normalize
 * Scales each frame to a mean power: out = in sqrt(power / mean(|in|^2)); a null frame stays
 * null. No memory: replicable. Task `normalize`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class Normalize : public Block<R, IQ, IQ>
{
  protected:
    const R power;

  public:
    Normalize(const size_t n, const R power)
      : Block<R, IQ, IQ>("Normalize", "normalize", n, n)
      , power(power)
    {
        if (!(power > 0)) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'power' has to be > 0.");
        this->make_replicable();
    }

    virtual ~Normalize() = default;

    Normalize* clone() const override
    {
        auto m = new Normalize(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_power() const { return this->power; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t nr = n_reals<IQ>(this->n_in);
        double e = 0;
        for (size_t i = 0; i < nr; i++)
            e += double(in[i]) * double(in[i]);
        const R g = e > 0 ? R(std::sqrt(double(this->power) * double(this->n_in) / e)) : R(0);
        for (size_t i = 0; i < nr; i++)
            out[i] = g * in[i];
    }
};

/*!
 * \class AGC
 * Automatic gain control, sample by sample: p <- (1 - alpha) p + alpha |in[t]|^2, then
 * out[t] = in[t] min(sqrt(power / p), max_gain). The estimate p starts at `power` (gain 1).
 * Not replicable (memory, decision D9). Task `control`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class AGC
  : public Block<R, IQ, IQ>
  , public spu::tools::Interface_reset
{
  protected:
    const R power, alpha, max_gain;
    R p;

  public:
    AGC(const size_t n, const R power, const R alpha, const R max_gain)
      : Block<R, IQ, IQ>("AGC", "control", n, n)
      , power(power)
      , alpha(alpha)
      , max_gain(max_gain)
      , p(power)
    {
        if (!(power > 0)) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'power' has to be > 0.");
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
        if (!(max_gain > 0)) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'max_gain' has to be > 0.");
    }

    virtual ~AGC() = default;

    AGC* clone() const override
    {
        auto m = new AGC(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_power() const { return this->power; }
    R get_alpha() const { return this->alpha; }
    R get_max_gain() const { return this->max_gain; }
    R get_gain() const { return std::min(std::sqrt(this->power / this->p), this->max_gain); }
    void reset() override { this->p = this->power; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const R min_p = this->power / (this->max_gain * this->max_gain);
        for (size_t i = 0; i < this->n_in; i++)
        {
            const auto x = kernel::load<IQ>(in, i);
            this->p += this->alpha * (std::norm(x) - this->p);
            const R g = this->p > min_p ? std::sqrt(this->power / this->p) : this->max_gain;
            kernel::store<IQ>(out, i, x * g);
        }
    }
};

} // namespace r4dio

#endif // R4DIO_AGC_HPP_
