/*!
 * \file
 * \brief Cascaded integrator-comb (CIC) decimator and interpolator (E. B. Hogenauer, 1981).
 */
#ifndef R4DIO_CIC_HPP_
#define R4DIO_CIC_HPP_

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Moving_sum
 * Sum of the last D samples, s[t] = s[t-1] + x[t] - x[t-D], on a ring buffer. The sum is
 * computed again exactly from the buffer every D samples, so that the rounding errors of
 * the floating-point recursion do not build up (the integer arithmetic of a hardware CIC
 * wraps around instead).
 */
class Moving_sum
{
    std::vector<std::complex<double>> buf;
    std::complex<double> s;
    size_t i;

  public:
    explicit Moving_sum(const size_t D = 1)
      : buf(D, 0.0)
      , s(0.0)
      , i(0)
    {
    }

    inline std::complex<double> push(const std::complex<double>& x)
    {
        this->s += x - this->buf[this->i];
        this->buf[this->i] = x;
        if (++this->i == this->buf.size())
        {
            this->i = 0;
            std::complex<double> t = 0;
            for (const auto& v : this->buf)
                t += v;
            this->s = t;
        }
        return this->s;
    }

    void reset()
    {
        std::fill(this->buf.begin(), this->buf.end(), 0.0);
        this->s = 0;
        this->i = 0;
    }
};

/*!
 * \class CIC
 * CIC filter of N stages and differential delay M, with a rate change R:
 * H(z) = ((1 - z^{-RM}) / (1 - z^{-1}))^N, the cascade of N moving sums of RM samples
 * (computed in double precision, see Moving_sum), normalized to a gain of 1 at DC.
 * Decimator: the N moving sums at the input rate, then one output every R samples (y[m R]).
 * Interpolator: R - 1 zeros after each sample, then the N moving sums.
 * Continuous across frames, not replicable. Task `filter`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class CIC
  : public Block<R, IQ, IQ>
  , public spu::tools::Interface_reset
{
  protected:
    const size_t factor, stages, delay;
    const bool interpolate;
    std::vector<Moving_sum> sums;
    double norm;

  public:
    CIC(const size_t n, const size_t factor, const size_t stages, const size_t delay, const bool interpolate)
      : Block<R, IQ, IQ>("CIC",
                         "filter",
                         n,
                         interpolate ? n * factor : (factor && n % factor == 0 ? n / factor : 1))
      , factor(factor)
      , stages(stages)
      , delay(delay)
      , interpolate(interpolate)
      , sums(stages, Moving_sum(factor * delay))
      , norm(std::pow(double(factor * delay), -double(stages)) * (interpolate ? double(factor) : 1.0))
    {
        if (factor == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'factor' has to be > 0.");
        if (!interpolate && n % factor)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'factor' has to divide 'n'.");
        if (stages == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'stages' has to be > 0.");
        if (delay == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'delay' has to be > 0.");
    }

    virtual ~CIC() = default;

    CIC* clone() const override
    {
        auto m = new CIC(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_factor() const { return this->factor; }
    size_t get_stages() const { return this->stages; }
    size_t get_delay() const { return this->delay; }
    bool get_interpolate() const { return this->interpolate; }
    void reset() override
    {
        for (auto& s : this->sums)
            s.reset();
    }

  protected:
    inline std::complex<double> cascade(std::complex<double> v)
    {
        for (auto& s : this->sums)
            v = s.push(v);
        return v;
    }

    void _process(const R* in, R* out, const size_t) override
    {
        const double g = this->norm;
        if (this->interpolate)
        {
            size_t k = 0;
            for (size_t i = 0; i < this->n_in; i++)
            {
                kernel::store<IQ>(out, k++, std::complex<R>(g * this->cascade(std::complex<double>(kernel::load<IQ>(in, i)))));
                for (size_t j = 1; j < this->factor; j++)
                    kernel::store<IQ>(out, k++, std::complex<R>(g * this->cascade(0.0)));
            }
        }
        else
        {
            size_t k = 0;
            for (size_t i = 0; i < this->n_in; i++)
            {
                const auto v = this->cascade(std::complex<double>(kernel::load<IQ>(in, i)));
                if (i % this->factor == 0) kernel::store<IQ>(out, k++, std::complex<R>(g * v));
            }
        }
    }
};

} // namespace r4dio

#endif // R4DIO_CIC_HPP_
