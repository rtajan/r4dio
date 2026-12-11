/*!
 * \file
 * \brief OFDM synchronization on a preamble of two identical halves (Schmidl-Cox).
 */
#ifndef R4DIO_MODULE_OFDM_SYNC_HPP_
#define R4DIO_MODULE_OFDM_SYNC_HPP_

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

#include "r4dio/Module/Block/Block.hpp"
#include "r4dio/Tools/Live_value.hpp"

namespace r4dio
{

/*!
 * \class OFDM_sync
 *
 * Each frame of n samples holds one preamble: an OFDM symbol of n_fft samples whose two
 * halves are identical, after its cyclic prefix of n_cp samples. With h = n_fft / 2,
 *   P(d) = sum_{i<h} conj(r[d+i]) r[d+i+h],  E(d) = 1/2 sum_{i<2h} |r[d+i]|^2,
 *   M(d) = |P(d)|^2 / E(d)^2 (at most 1),
 * M is near 1 on a plateau of n_cp + 1 positions. First, the d that maximizes the mean of
 * M(d), ..., M(d + n_cp) (compared to `threshold`); then the plateau around it (M at least
 * 90 % of its peak), whose centre minus n_cp / 2 is the start of the preamble (its cyclic
 * prefix): less sensitive to the noise than the maximum alone. The search runs over
 * the previous frame followed by the current one, d in [0, n): the output is one frame late.
 * The frequency offset is nu = arg(P) / (2 pi h) cycles per sample, P at the centre (|nu| < 1/n_fft),
 * smoothed from frame to frame (nu += alpha (estimate - nu)). Output: the n samples from the
 * start, multiplied by exp(-2j pi nu t) if `correct`. If the mean metric is below `threshold`
 * the frame is skipped (processing_aborted; the first frame, with an empty memory, is skipped
 * when threshold > 0). Auxiliary outputs: `nu`, `metric`, `offset`.
 *
 * Not replicable (memory of one frame, smoothing).
 */
template<typename R>
class OFDM_sync : public Block<R, true, true>
{
  protected:
    const size_t n, n_fft, n_cp;
    Live_value<R> threshold; // can be changed while the sequence runs
    const R alpha;
    const bool correct;
    std::vector<std::complex<R>> buf; // previous frame, then current one
    std::vector<double> metric;       // M(d) for d in [0, n + n_cp]
    double nu = 0;
    size_t n_skipped = 0;

  public:
    OFDM_sync(const size_t n,
              const size_t n_fft,
              const size_t n_cp,
              const R threshold,
              const R alpha,
              const bool correct)
      : Block<R, true, true>("OFDM_sync", "synchronize", n, n, { "nu", "metric", "offset" })
      , n(n)
      , n_fft(n_fft)
      , n_cp(n_cp)
      , threshold(threshold)
      , alpha(alpha)
      , correct(correct)
      , buf(2 * n)
      , metric(n + n_cp + 1)
    {
        if (n_fft < 2 || n_fft % 2)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n_fft' has to be even and positive.");
        if (n_cp > n_fft)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n_cp' cannot exceed 'n_fft'.");
        if (n < n_fft + n_cp)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "a frame has to hold at least the preamble (n_fft + n_cp samples).");
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
    }

    OFDM_sync* clone() const override
    {
        auto m = new OFDM_sync(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_fft() const { return this->n_fft; }
    size_t get_n_cp() const { return this->n_cp; }
    R get_threshold() const { return this->threshold.load(); }
    void set_threshold(const R threshold) { this->threshold.store(threshold); }
    R get_alpha() const { return this->alpha; }
    bool get_correct() const { return this->correct; }
    double get_nu() const { return this->nu; }
    size_t get_n_skipped() const { return this->n_skipped; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const auto* x = reinterpret_cast<const std::complex<R>*>(in);
        auto* y = reinterpret_cast<std::complex<R>*>(out);
        const R threshold = this->threshold.load(); // read once per frame
        auto& b = this->buf;
        std::copy(b.begin() + this->n, b.end(), b.begin()); // current -> previous
        std::copy(x, x + this->n, b.begin() + this->n);

        // P and E for d in [0, n + n_cp], by a sliding sum (in double)
        const size_t h = this->n_fft / 2, D = this->n + this->n_cp + 1;
        const size_t avail = 2 * this->n; // samples d + 2h - 1 < avail are needed
        std::complex<double> P = 0;
        double E = 0;
        auto cd = [&b](size_t i) { return std::complex<double>(b[i]); };
        for (size_t i = 0; i < h; i++)
        {
            P += std::conj(cd(i)) * cd(i + h);
            E += 0.5 * (std::norm(cd(i)) + std::norm(cd(i + h)));
        }
        std::vector<std::complex<double>> Ps(D);
        for (size_t d = 0; d < D; d++)
        {
            if (d + 2 * h > avail) // beyond the buffer: no metric
            {
                this->metric[d] = 0;
                continue;
            }
            Ps[d] = P;
            this->metric[d] = E > 0 ? std::norm(P) / (E * E) : 0.0;
            if (d + 2 * h < avail)
            {
                P += std::conj(cd(d + h)) * cd(d + 2 * h) - std::conj(cd(d)) * cd(d + h);
                E += 0.5 * (std::norm(cd(d + 2 * h)) - std::norm(cd(d)));
            }
        }
        // start: the d in [0, n) that maximizes the mean of M over the plateau
        double s = 0, best = -1;
        size_t start = 0;
        for (size_t j = 0; j <= this->n_cp; j++)
            s += this->metric[j];
        for (size_t d = 0; d < this->n; d++)
        {
            if (s > best)
            {
                best = s;
                start = d;
            }
            s += this->metric[d + this->n_cp + 1 < D ? d + this->n_cp + 1 : D - 1] - this->metric[d];
        }
        best /= double(this->n_cp + 1);
        if (best < threshold)
        {
            this->n_skipped++;
            this->aux[1][0] = R(best);
            throw spu::tools::processing_aborted(__FILE__, __LINE__, __func__);
        }
        // refinement: the centre of the plateau (M >= 90 % of its peak) is n_cp / 2 after the start
        size_t km = start;
        for (size_t d = start; d <= start + this->n_cp && d < D; d++)
            if (this->metric[d] > this->metric[km]) km = d;
        const double floor = 0.9 * this->metric[km];
        size_t lo = km, hi = km;
        while (lo > 0 && this->metric[lo - 1] >= floor)
            lo--;
        while (hi + 1 < D && this->metric[hi + 1] >= floor)
            hi++;
        const size_t centre = (lo + hi) / 2;
        start = centre >= this->n_cp / 2 ? centre - this->n_cp / 2 : 0;
        if (start >= this->n) // the plateau starts in the current frame: the preamble of the next one
        {
            if (threshold > 0)
            {
                this->n_skipped++;
                this->aux[1][0] = R(0);
                throw spu::tools::processing_aborted(__FILE__, __LINE__, __func__);
            }
            start = this->n - 1;
        }
        const double est = std::arg(Ps[centre]) / (2 * std::numbers::pi * double(h));
        this->nu += this->alpha * (est - this->nu);
        if (this->alpha == 1) this->nu = est;

        const auto* src = b.data() + start;
        if (this->correct)
        {
            const std::complex<double> w = std::polar(1.0, -2 * std::numbers::pi * this->nu);
            std::complex<double> p = 1;
            for (size_t t = 0; t < this->n; t++)
            {
                y[t] = std::complex<R>(std::complex<double>(src[t]) * p);
                p *= w;
                if ((t & 1023) == 1023) p /= std::abs(p);
            }
        }
        else
            std::copy(src, src + this->n, y);
        this->aux[0][0] = R(this->nu);
        this->aux[1][0] = R(best);
        this->aux[2][0] = R(start);
    }
};

} // namespace r4dio

#endif // R4DIO_MODULE_OFDM_SYNC_HPP_
