/*!
 * \file
 * \brief Fractional delay by a piecewise parabolic Farrow interpolator.
 */
#ifndef R4DIO_FARROW_HPP_
#define R4DIO_FARROW_HPP_

#include <atomic>

#include "r4dio/Module/Filter/Filter.hpp"

namespace r4dio
{

/*!
 * \class Farrow
 * y[n] = x(n - 1 - mu), 0 <= mu <= 1, by the piecewise parabolic interpolator (Farrow
 * structure, alpha = 1/2, 4 samples). `mu` can be
 * changed while the sequence runs: the new value applies from the next frame. Continuous
 * across frames: not replicable (decision D9). Task `filter`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class Farrow : public Filter<R, IQ>
{
  protected:
    std::atomic<double> mu;

    static double check(const double mu)
    {
        if (!(mu >= 0 && mu <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'mu' has to be in [0, 1].");
        return mu;
    }

  public:
    Farrow(const size_t n, const double mu)
      : Filter<R, IQ>("Farrow", "filter", n, n, 3)
      , mu(check(mu))
    {
    }

    Farrow(const Farrow& o)
      : Filter<R, IQ>(o)
      , mu(o.mu.load())
    {
    }

    virtual ~Farrow() = default;

    Farrow* clone() const override
    {
        auto m = new Farrow(*this);
        m->deep_copy(*this);
        return m;
    }

    double get_mu() const { return this->mu.load(); }
    void set_mu(const double mu) { this->mu.store(check(mu)); }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        constexpr size_t S = IQ ? 2 : 1;
        const R* e = this->extend(in);
        const R mu = R(this->mu.load());
        for (size_t i = 0; i < S * this->n_in; i++) // e[i + 3S] is x[n], e[i] is x[n - 3]
        {
            const R a = e[i], b = e[i + S], c = e[i + 2 * S], d = e[i + 3 * S];
            const R s1 = R(0.5) * (a - b - c + d);
            const R s2 = R(0.5) * (-a + 3 * b - c - d);
            out[i] = (s1 * mu + s2) * mu + c;
        }
        this->remember();
    }
};

/*!
 * \class Farrow_cubic
 * y[n] = x(n - 1 - mu), 0 <= mu <= 1, by the cubic Lagrange interpolator on the same 4 samples
 * (exact for polynomials of degree 3, better for signals closer to the Nyquist frequency than
 * the parabolic one). Coefficients computed once per frame from `mu`, which can change while
 * running. Not replicable. Task `filter`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class Farrow_cubic : public Farrow<R, IQ>
{
  public:
    Farrow_cubic(const size_t n, const double mu)
      : Farrow<R, IQ>(n, mu)
    {
        this->set_name("Farrow_cubic");
        this->set_short_name("Farrow_cubic");
    }

    virtual ~Farrow_cubic() = default;

    Farrow_cubic* clone() const override
    {
        auto m = new Farrow_cubic(*this);
        m->deep_copy(*this);
        return m;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        constexpr size_t S = IQ ? 2 : 1;
        const R* e = this->extend(in);
        const double d = 1.0 + this->mu.load(); // delay from x[n]; the samples are at delays 3, 2, 1, 0
        const R h3 = R(-(d - 1) * (d - 2) * (d - 3) / 6), h2 = R(d * (d - 2) * (d - 3) / 2),
                h1 = R(-d * (d - 1) * (d - 3) / 2), h0 = R(d * (d - 1) * (d - 2) / 6);
        for (size_t i = 0; i < S * this->n_in; i++) // e[i + 3S] is x[n], e[i] is x[n - 3]
            out[i] = h0 * e[i] + h1 * e[i + S] + h2 * e[i + 2 * S] + h3 * e[i + 3 * S];
        this->remember();
    }
};

} // namespace r4dio

#endif // R4DIO_FARROW_HPP_
