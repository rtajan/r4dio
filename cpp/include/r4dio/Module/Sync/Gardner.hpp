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
 * and the detector gain.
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
    size_t hold = 1; // symbols over which the period is held
    const double bandwidth, damping, detector_gain;
    double kp, ki;
    // state
    std::vector<C> buf;  // input samples not yet consumed; buf[0] is at position `origin`
    double t;            // next strobe, in samples from buf[0]
    double integ;        // integrator of the loop filter
    double period;       // current symbol period, in samples
    C prev;              // previous symbol
    std::vector<C> queue; // symbols waiting to go out, from queue[head]
    size_t head;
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
        this->head = 0;
        this->n_skipped = 0;
    }

    size_t get_sps() const { return this->sps; }
    size_t get_hold() const { return this->hold; }
    void set_hold(const size_t h)
    {
        if (h < 1 || h > 64) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'hold' has to be in [1, 64].");
        this->hold = h;
    }
    size_t get_n_lead() const { return this->n_lead; }
    double get_bandwidth() const { return this->bandwidth; }
    double get_damping() const { return this->damping; }
    double get_detector_gain() const { return this->detector_gain; }
    //! Estimate of the symbol period, in samples: the integral part of the loop (without its jitter).
    double get_period() const { return double(this->sps) * (1 + this->integ); }
    size_t get_n_skipped() const { return this->n_skipped; }
    size_t get_queue_size() const { return this->queue.size() - this->head; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        auto cin = reinterpret_cast<const C*>(in);
        this->buf.insert(this->buf.end(), cin, cin + this->n_in);
        // the loop runs on the state in locals: a chain of dependencies from one symbol to the next
        const C* x = this->buf.data();
        const double sps_d = double(this->sps), end = double(this->buf.size()) - 2;
        const double kp = this->kp, ki = this->ki;
        const double half = sps_d / 2;
        double t = this->t, integ = this->integ, period = this->period;
        C prev = this->prev;
        auto interp = [x](const double pos) {
            const auto i = size_t(pos); // pos >= 1
            const R mu = R(pos - double(i));
            const C xm = x[i - 1], x0 = x[i], x1 = x[i + 1], x2 = x[i + 2];
            const C c2 = R(0.5) * (x2 - x1 - x0 + xm);
            const C c1 = R(0.5) * (-x2 + R(3) * x1 - x0 - xm);
            return (c2 * mu + c1) * mu + x0;
        };
        this->queue.reserve(this->queue.size() + this->n_in / this->sps + 2);
        const size_t H = this->hold;
        if (H > 1)
        {
            // the period held over H symbols: their positions are known ahead and the
            // interpolations run without waiting for the loop (dvbs2's Gardner ultra_osf2)
            C ys[64], yms[64];
            double held = sps_d * (1 + integ);
            while (t + double(H - 1) * held < end)
            {
                for (size_t k = 0; k < H; k++)
                {
                    const double tk = t + double(k) * held;
                    ys[k] = interp(tk);
                    yms[k] = interp(tk - 0.5 * held);
                }
                double v = 0, sum_v = 0;
                for (size_t k = 0; k < H; k++)
                {
                    const C y = ys[k], ym = yms[k];
                    const double e = double(std::real(std::conj(ym) * (prev - y)));
                    integ += ki * e;
                    v = kp * e + integ;
                    sum_v += v;
                    prev = y;
                }
                this->queue.insert(this->queue.end(), ys, ys + H);
                t += sps_d * (double(H) + sum_v); // where the loop would be after these H symbols
                period = sps_d * (1 + v);
                held = sps_d * (1 + integ); // the next block: the period without the jitter of the last error
            }
        }
        while (t < end)
        {
            const C y = interp(t);
            const C ym = interp(t - half * (period / sps_d)); // as before: same rounding
            const double e = double(std::real(std::conj(ym) * (prev - y)));
            integ += ki * e;
            const double v = kp * e + integ;
            period = sps_d * (1 + v);
            prev = y;
            this->queue.push_back(y);
            t += period;
        }
        this->t = t;
        this->integ = integ;
        this->period = period;
        this->prev = prev;
        // drop the samples that no interpolation needs any more
        const double keep_from = this->t - sps_d - 2;
        if (keep_from > 1)
        {
            const auto k = size_t(keep_from);
            this->buf.erase(this->buf.begin(), this->buf.begin() + k);
            this->t -= double(k);
        }
        if (this->queue.size() - this->head < this->n_out)
        {
            this->n_skipped++;
            throw spu::tools::processing_aborted(__FILE__, __LINE__, __func__);
        }
        auto cout = reinterpret_cast<C*>(out);
        std::copy_n(this->queue.begin() + this->head, this->n_out, cout);
        this->head += this->n_out;
        if (this->head > this->n_out) // keep the queue short: move the rest to its front
        {
            this->queue.erase(this->queue.begin(), this->queue.begin() + this->head);
            this->head = 0;
        }
    }
};

} // namespace r4dio

#endif // R4DIO_GARDNER_HPP_
