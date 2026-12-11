/*!
 * \file
 * \brief Corrections of the front end of a receiver: DC offset, IQ imbalance, and a squelch
 *        (gate on the power).
 */
#ifndef R4DIO_CORRECTION_HPP_
#define R4DIO_CORRECTION_HPP_

#include <algorithm>
#include <cmath>
#include <complex>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class DC_block
 * Removes the mean (DC offset), sample by sample: m <- m + alpha (x[t] - m), y[t] = x[t] - m
 * (a one-pole high-pass of cutoff about alpha / (2 pi) cycles per sample). m starts at the
 * mean of the first frame. Not replicable. Task `remove`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class DC_block
  : public Block<R, IQ, IQ>
  , public spu::tools::Interface_reset
{
  protected:
    const R alpha;
    std::complex<R> m;
    bool started;

  public:
    DC_block(const size_t n, const R alpha)
      : Block<R, IQ, IQ>("DC_block", "remove", n, n)
      , alpha(alpha)
      , m(0)
      , started(false)
    {
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
    }

    virtual ~DC_block() = default;

    DC_block* clone() const override
    {
        auto c = new DC_block(*this);
        c->deep_copy(*this);
        return c;
    }

    R get_alpha() const { return this->alpha; }
    std::complex<R> get_dc() const { return this->m; }
    void reset() override
    {
        this->m = 0;
        this->started = false;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        auto m = this->m;
        if (!this->started)
        {
            std::complex<double> s = 0;
            for (size_t i = 0; i < this->n_in; i++)
                s += std::complex<double>(kernel::load<IQ>(in, i));
            m = std::complex<R>(s / double(this->n_in));
            this->started = true;
        }
        const R a = this->alpha;
        for (size_t i = 0; i < this->n_in; i++)
        {
            const auto x = kernel::load<IQ>(in, i);
            m += a * (x - m);
            kernel::store<IQ>(out, i, x - m);
        }
        this->m = m;
    }
};

/*!
 * \class IQ_balance
 * Blind correction of the IQ imbalance (gain and phase between the I and Q branches), from
 * the second-order moments tracked with a forgetting factor alpha:
 * P_I <- E[I^2], P_Q <- E[Q^2], C <- E[I Q]. A proper signal has P_I = P_Q and C = 0; the
 * correction makes Q orthogonal to I and of the same power (Gram-Schmidt):
 * I' = I, Q' = g (Q - (C / P_I) I), g = sqrt(P_I / (P_Q - C^2 / P_I)).
 * The coefficients are updated once per frame, from the moments at its end; the first
 * frame is corrected with its own moments. The DC has to be removed before. Not
 * replicable. Task `correct`, IQ in and out.
 */
template<typename R>
class IQ_balance
  : public Block<R, true, true>
  , public spu::tools::Interface_reset
{
  protected:
    const R alpha;
    double pi, pq, c;
    bool started;

  public:
    IQ_balance(const size_t n, const R alpha)
      : Block<R, true, true>("IQ_balance", "correct", n, n)
      , alpha(alpha)
      , pi(0)
      , pq(0)
      , c(0)
      , started(false)
    {
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
    }

    virtual ~IQ_balance() = default;

    IQ_balance* clone() const override
    {
        auto m = new IQ_balance(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_alpha() const { return this->alpha; }
    //! Estimated amplitude ratio of Q to I (1: balanced).
    double get_gain_error() const { return this->pi > 0 ? std::sqrt(this->pq / this->pi) : 1.0; }
    //! Estimated phase error of Q, in radians (0: orthogonal to I): sin(phi) = C / sqrt(P_I P_Q).
    double get_phase_error() const
    {
        return this->pi > 0 && this->pq > 0 ? std::asin(std::clamp(this->c / std::sqrt(this->pi * this->pq), -1.0, 1.0))
                                            : 0.0;
    }
    void reset() override
    {
        this->pi = this->pq = this->c = 0;
        this->started = false;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t n = this->n_in;
        if (!this->started)
        {
            double si = 0, sq = 0, sc = 0;
            for (size_t i = 0; i < n; i++)
            {
                const double I = in[2 * i], Q = in[2 * i + 1];
                si += I * I;
                sq += Q * Q;
                sc += I * Q;
            }
            this->pi = si / double(n);
            this->pq = sq / double(n);
            this->c = sc / double(n);
            this->started = true;
        }
        // coefficients from the moments at the start of the frame
        R k = 0, g = 1;
        if (this->pi > 0)
        {
            const double r = this->c / this->pi, q2 = this->pq - this->c * r;
            if (q2 > 0)
            {
                k = R(r);
                g = R(std::sqrt(this->pi / q2));
            }
        }
        double pi = this->pi, pq = this->pq, c = this->c;
        const double a = this->alpha;
        for (size_t i = 0; i < n; i++)
        {
            const R I = in[2 * i], Q = in[2 * i + 1];
            pi += a * (double(I) * I - pi);
            pq += a * (double(Q) * Q - pq);
            c += a * (double(I) * Q - c);
            out[2 * i] = I;
            out[2 * i + 1] = g * (Q - k * I);
        }
        this->pi = pi;
        this->pq = pq;
        this->c = c;
    }
};

/*!
 * \class Squelch
 * Gate on the power: p <- p + alpha (|x[t]|^2 - p); the gate opens when p goes above
 * `open_level` and closes when p goes below `close_level` (<= open_level, a hysteresis);
 * y[t] = x[t] while open, 0 while closed. Auxiliary outputs: `open` (1 if the gate is open
 * at the end of the frame, else 0) and `power` (p at the end of the frame, in dB: an energy
 * detector). Not replicable. Task `gate`, sockets `in`, `out`, `open`, `power`.
 */
template<typename R, bool IQ>
class Squelch
  : public Block<R, IQ, IQ>
  , public spu::tools::Interface_reset
{
  protected:
    const R open_level, close_level, alpha;
    R p;
    bool is_open;

  public:
    Squelch(const size_t n, const R open_level, const R close_level, const R alpha)
      : Block<R, IQ, IQ>("Squelch", "gate", n, n, { "open", "power" })
      , open_level(open_level)
      , close_level(close_level)
      , alpha(alpha)
      , p(0)
      , is_open(false)
    {
        if (!(open_level > 0 && close_level > 0 && close_level <= open_level))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the levels have to be > 0, with 'close_level' <= 'open_level'.");
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
    }

    virtual ~Squelch() = default;

    Squelch* clone() const override
    {
        auto m = new Squelch(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_open_level() const { return this->open_level; }
    R get_close_level() const { return this->close_level; }
    R get_alpha() const { return this->alpha; }
    R get_power() const { return this->p; }
    bool get_is_open() const { return this->is_open; }
    void reset() override
    {
        this->p = 0;
        this->is_open = false;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        R p = this->p;
        bool open = this->is_open;
        const R a = this->alpha;
        for (size_t i = 0; i < this->n_in; i++)
        {
            const auto x = kernel::load<IQ>(in, i);
            p += a * (std::norm(x) - p);
            if (open ? p < this->close_level : p > this->open_level) open = !open;
            kernel::store<IQ>(out, i, open ? x : std::complex<R>(0));
        }
        this->p = p;
        this->is_open = open;
        this->aux[0][0] = open ? R(1) : R(0);
        this->aux[1][0] = R(10) * std::log10(std::max(p, R(1e-30)));
    }
};

} // namespace r4dio

#endif // R4DIO_CORRECTION_HPP_
