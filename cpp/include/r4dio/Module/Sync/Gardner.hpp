/*!
 * \file
 * \brief Symbol timing recovery: Gardner loop with a piecewise parabolic interpolator.
 */
#ifndef R4DIO_GARDNER_HPP_
#define R4DIO_GARDNER_HPP_

#include <cmath>
#include <complex>
#include <deque>
#include <vector>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Gardner
 * Takes n IQ samples at `sps` samples per symbol (sps >= 2), outputs n / sps symbols.
 *
 * The strobe instants t_k are fractional positions in the input stream; the symbol
 * y_k = x(t_k) and the middle sample x(t_k - T/2) are interpolated (piecewise parabolic,
 * Farrow alpha = 1/2). The Gardner error e_k = Re{conj(x(t_k - T/2)) (y_{k-1} - y_k)}
 * drives a proportional-integral loop filter: t_{k+1} = t_k + sps (1 + v_k), with
 * v_k = Kp e_k + Ki sum e. The gains come from the normalized bandwidth Bn T, the damping
 * and the detector gain, as in the loop of dvbs2.
 *
 * The number of symbols per frame varies around n / sps with the clock drift: the symbols
 * go through a queue, primed with `n_lead` null symbols. When the queue has fewer than
 * n / sps symbols, the frame is skipped (processing_aborted) and counted. Task
 * `synchronize`, sockets `in` and `out`. Not replicable (loop state).
 */
template<typename R>
class Gardner : public Block<R, true, true>, public spu::tools::Interface_reset
{
  protected:
    using C = std::complex<R>;
    const size_t sps, n_lead;
    const double bandwidth, damping, detector_gain;
    double kp, ki;
    // state
    std::vector<C> buf;  // input samples not yet consumed; buf[0] is at position `origin`
    double t;            // next strobe, in samples from buf[0]
    double integ;        // integrator of the loop filter
    double period;       // current symbol period, in samples
    C prev;              // previous symbol
    std::deque<C> queue; // symbols waiting to go out
    size_t n_skipped;

    static size_t n_symbols(const size_t n, const size_t sps)
    {
        if (sps < 2) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to be at least 2.");
        if (n % sps) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be a multiple of 'sps'.");
        return n / sps;
    }

    //! Piecewise parabolic interpolation x(i + mu), 0 <= mu < 1, from x[i - 1] ... x[i + 2].
    C interp(const double pos) const
    {
        const auto i = size_t(std::floor(pos));
        const R mu = R(pos - double(i));
        const C xm = this->buf[i - 1], x0 = this->buf[i], x1 = this->buf[i + 1], x2 = this->buf[i + 2];
        const C c2 = R(0.5) * (x2 - x1 - x0 + xm);
        const C c1 = R(0.5) * (-x2 + R(3) * x1 - x0 - xm);
        return (c2 * mu + c1) * mu + x0;
    }

  public:
    Gardner(const size_t n, const size_t sps, const double bandwidth, const double damping, const double detector_gain,
            const size_t n_lead)
      : Block<R, true, true>("Gardner", "synchronize", n, n_symbols(n, sps))
      , sps(sps)
      , n_lead(n_lead)
      , bandwidth(bandwidth)
      , damping(damping)
      , detector_gain(detector_gain)
    {
        if (!(bandwidth > 0 && bandwidth < 1) || !(damping > 0) || !(detector_gain > 0))
            throw spu::tools::invalid_argument(
              __FILE__, __LINE__, __func__, "'bandwidth' has to be in (0, 1), 'damping' and 'detector_gain' > 0.");
        const double th = bandwidth / (damping + 0.25 / damping);
        const double d = (1 + 2 * damping * th + th * th) * detector_gain;
        this->kp = 4 * damping * th / d;
        this->ki = 4 * th * th / d;
        this->reset();
    }

    virtual ~Gardner() = default;

    Gardner* clone() const override
    {
        auto m = new Gardner(*this);
        m->deep_copy(*this);
        return m;
    }

    void reset() override
    {
        this->buf.assign(2, C(0)); // x[-1] for the first interpolation
        this->t = 1 + double(this->sps) / 2 + 1;
        this->integ = 0;
        this->period = double(this->sps);
        this->prev = 0;
        this->queue.assign(this->n_lead, C(0));
        this->n_skipped = 0;
    }

    size_t get_sps() const { return this->sps; }
    size_t get_n_lead() const { return this->n_lead; }
    double get_bandwidth() const { return this->bandwidth; }
    double get_damping() const { return this->damping; }
    double get_detector_gain() const { return this->detector_gain; }
    //! Estimate of the symbol period, in samples: the integral part of the loop (without its jitter).
    double get_period() const { return double(this->sps) * (1 + this->integ); }
    size_t get_n_skipped() const { return this->n_skipped; }
    size_t get_queue_size() const { return this->queue.size(); }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        auto cin = reinterpret_cast<const C*>(in);
        this->buf.insert(this->buf.end(), cin, cin + this->n_in);
        const double half = double(this->sps) / 2;
        while (this->t + 2 < double(this->buf.size()))
        {
            const C y = this->interp(this->t);
            const C ym = this->interp(this->t - half * (this->period / double(this->sps)));
            const double e = double(std::real(std::conj(ym) * (this->prev - y)));
            this->integ += this->ki * e;
            const double v = this->kp * e + this->integ;
            this->period = double(this->sps) * (1 + v);
            this->prev = y;
            this->queue.push_back(y);
            this->t += this->period;
        }
        // drop the samples that no interpolation needs any more
        const double keep_from = this->t - double(this->sps) - 2;
        if (keep_from > 1)
        {
            const auto k = size_t(keep_from);
            this->buf.erase(this->buf.begin(), this->buf.begin() + k);
            this->t -= double(k);
        }
        if (this->queue.size() < this->n_out)
        {
            this->n_skipped++;
            throw spu::tools::processing_aborted(__FILE__, __LINE__, __func__);
        }
        auto cout = reinterpret_cast<C*>(out);
        for (size_t i = 0; i < this->n_out; i++)
        {
            cout[i] = this->queue.front();
            this->queue.pop_front();
        }
    }
};

} // namespace r4dio

#endif // R4DIO_GARDNER_HPP_
