/*!
 * \file
 * \brief Monitor of statistics: count, mean, variance, min, max and histogram of the values
 * of a socket, accumulated over the frames (the counterpart of a BFER monitor for real values).
 */
#ifndef R4DIO_STATS_HPP_
#define R4DIO_STATS_HPP_

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <streampu.hpp>

namespace r4dio
{

/*!
 * \class Stats
 * Task `collect`, socket `in` (n reals, no output): for each value v, e = v - ref is
 * accumulated: count, mean and sum of squared deviations (Welford, merged frame by frame
 * with the formula of Chan et al., in double precision), min, max, and a histogram of
 * `bins` bins over [lo, hi) with two counters below and above. Replicable: each clone of a
 * Sequence or of a Pipeline stage accumulates its own share, merged afterwards (exactly).
 */
template<typename R>
class Stats
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  protected:
    const size_t n;
    const double ref, lo, hi;
    const size_t bins;
    uint64_t count = 0;
    double mean = 0, m2 = 0;
    double min = std::numeric_limits<double>::infinity(), max = -std::numeric_limits<double>::infinity();
    std::vector<uint64_t> hist; // bins + 2: [below, bin 0, ..., bin bins-1, above]
    std::vector<double> frame;  // values of the current frame

  public:
    Stats(const size_t n, const double ref, const size_t bins, const double lo, const double hi)
      : spu::module::Stateful()
      , n(n)
      , ref(ref)
      , lo(lo)
      , hi(hi)
      , bins(bins)
      , hist(bins ? bins + 2 : 0, 0)
      , frame(n)
    {
        this->set_name("Stats");
        this->set_short_name("Stats");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be greater than 0.");
        if (bins && !(hi > lo))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "the range of the histogram is empty.");

        auto& t = this->create_task("collect");
        auto s_in = this->template create_socket_in<R>(t, "in", n);
        this->create_codelet(t,
                             [s_in](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Stats&>(m)._collect(tsk[s_in].template get_dataptr<const R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(true);
    }

    virtual ~Stats() = default;

    Stats* clone() const override
    {
        auto m = new Stats(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_in() const { return this->n; }
    double get_ref() const { return this->ref; }
    size_t get_bins() const { return this->bins; }
    double get_lo() const { return this->lo; }
    double get_hi() const { return this->hi; }
    uint64_t get_count() const { return this->count; }
    double get_mean() const { return this->mean; }
    double get_m2() const { return this->m2; }
    double get_min() const { return this->min; }
    double get_max() const { return this->max; }
    const std::vector<uint64_t>& get_hist() const { return this->hist; }

    void reset() override
    {
        this->count = 0;
        this->mean = this->m2 = 0;
        this->min = std::numeric_limits<double>::infinity();
        this->max = -std::numeric_limits<double>::infinity();
        std::fill(this->hist.begin(), this->hist.end(), 0);
    }

  protected:
    void _collect(const R* in)
    {
        // moments of the frame (two passes, exact), then merged into the totals (Chan et al.)
        double s = 0;
        for (size_t i = 0; i < this->n; i++)
        {
            const double e = double(in[i]) - this->ref;
            this->frame[i] = e;
            s += e;
        }
        const double nb = double(this->n), mb = s / nb;
        double m2b = 0;
        for (size_t i = 0; i < this->n; i++)
        {
            const double e = this->frame[i];
            const double d = e - mb;
            m2b += d * d;
            if (e < this->min) this->min = e;
            if (e > this->max) this->max = e;
        }
        const double na = double(this->count), nt = na + nb, delta = mb - this->mean;
        this->mean += delta * nb / nt;
        this->m2 += m2b + delta * delta * na * nb / nt;
        this->count += this->n;
        if (this->bins)
        {
            const double scale = double(this->bins) / (this->hi - this->lo);
            for (size_t i = 0; i < this->n; i++)
            {
                const double e = this->frame[i];
                size_t k;
                if (e < this->lo) k = 0;
                else if (e >= this->hi) k = this->bins + 1;
                else k = 1 + std::min(this->bins - 1, size_t((e - this->lo) * scale));
                this->hist[k]++; // NaN goes above (comparisons false)
            }
        }
    }
};

} // namespace r4dio

#endif // R4DIO_STATS_HPP_
