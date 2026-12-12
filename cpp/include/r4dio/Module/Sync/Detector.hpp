/*!
 * \file
 * \brief Detection of a known sequence (preamble) by normalized correlation, and alignment of the frames.
 */
#ifndef R4DIO_DETECTOR_HPP_
#define R4DIO_DETECTOR_HPP_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Detector
 * Looks for known symbols p[k] at positions pos[k] (in samples: symbol index times `sps`) after
 * each offset d of [0, n) of the previous frame followed by the current one. The known symbols
 * form one or more fields (a preamble, blocks of pilots, a postamble); with one field at
 * positions 0, sps, 2 sps..., it is a preamble. With c = sum_k conj(p[k]) x[d + pos[k]] and
 * E = sum_k |x[d + pos[k]]|^2:
 *
 * - NCC:    score[d] = |c|^2 / (E sum_k |p[k]|^2);
 * - Chiani: score[d] = (sum_f |c_f|)^2 / (E sum_k |p[k]|^2), c_f the correlation of field f:
 *           the fields are combined without their phase (non-coherently), so that a frequency
 *           offset that turns the phase from one field to the next does not lower the score;
 * - JDA:    score[d] = max_nu |c(nu)|^2 / (E sum_k |p[k]|^2), c(nu) the correlation of the
 *           symbols turned by exp(2 j pi nu pos[k]), on a grid of `n_nu` frequencies of
 *           [-nu_max, nu_max): the joint search of the offset and of the frequency; the frames
 *           come out corrected in frequency if `correct`;
 * - DNCC (n_lags = K > 0): with dx_m[k] = x[d + pos[k]] conj(x[d + pos[k - m]]) and dp_m[k]
 *           = p[k] conj(p[k - m]) for k and k - m in the same field,
 *           score[d] = 1/K sum_{m=1}^{K} |sum_k conj(dp_m[k]) dx_m[k]|^2 / (sum_k |dx_m[k]|^2 sum_k |dp_m[k]|^2).
 *
 * All the scores are in [0, 1], insensitive to the phase and to the gain. `out` is the n
 * samples from the best offset: the frames come out aligned, one frame late. When the best
 * score is below `threshold`, the frame is skipped (processing_aborted).
 *
 * Sockets: `in`, `out`, `score` (n reals), `offset` (int32), `peak` (best score), `phase` (phase
 * of the correlation at the best offset, in radians; of the first field for Chiani), `nu`
 * (frequency found by JDA, cycles per sample; 0 otherwise). Not replicable (memory of one frame).
 */
template<typename R, bool IQ>
class Detector
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  public:
    static constexpr bool iq_in = IQ;
    static constexpr bool iq_out = IQ;
    enum class Method : int { NCC = 0, CHIANI = 1, JDA = 2 };

  protected:
    const size_t n, sps;
    const std::vector<std::complex<R>> preamble; // the known symbols p[k]
    std::vector<size_t> pos;                     // their positions, in samples
    std::vector<size_t> field;                   // their field, 0 ... n_fields - 1
    size_t n_fields = 1;
    const R threshold;
    const size_t n_lags;
    const Method method;
    const double nu_max;
    const size_t n_nu;
    const bool correct;
    R energy_p = 0;
    std::vector<std::vector<std::complex<R>>> dp;               // DNCC: conj(dp_m[k]), m = 1..K
    std::vector<std::vector<std::pair<size_t, size_t>>> pairs;  // DNCC: (k, k - m) in the same field
    std::vector<R> energy_dp;
    std::vector<std::vector<std::complex<R>>> q;                // JDA: conj(p[k]) exp(-2 j pi nu pos[k])
    std::vector<double> nus;
    std::vector<R> mem; // previous frame, then current frame (reals)
    size_t n_skipped = 0;

  public:
    //! One preamble: the symbols at 0, sps, 2 sps...
    Detector(const size_t n, const std::vector<std::complex<R>>& preamble, const size_t sps, const R threshold,
             const size_t n_lags = 0)
      : Detector(n, preamble, positions_of(preamble.size()), std::vector<size_t>(preamble.size(), 0), sps,
                 threshold, n_lags, 0, 0.0, 1, false)
    {
    }

    /*!
     * Known symbols at `positions` (symbol indices from the start of the frame), in `fields`;
     * `method`: 0 NCC (or DNCC if n_lags > 0), 1 Chiani, 2 JDA (with nu_max, n_nu, correct).
     */
    Detector(const size_t n, const std::vector<std::complex<R>>& symbols, const std::vector<size_t>& positions,
             const std::vector<size_t>& fields, const size_t sps, const R threshold, const size_t n_lags,
             const int method, const double nu_max, const size_t n_nu, const bool correct)
      : spu::module::Stateful()
      , n(n)
      , sps(sps)
      , preamble(symbols)
      , field(fields)
      , threshold(threshold)
      , n_lags(n_lags)
      , method(Method(method))
      , nu_max(nu_max)
      , n_nu(n_nu)
      , correct(correct)
      , mem(n_reals<IQ>(2 * n), R(0))
    {
        this->set_name("Detector");
        this->set_short_name("Detector");
        auto fail = [](const char* msg) { throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, msg); };
        if (n == 0 || sps == 0 || symbols.empty()) fail("'n', 'sps' and the known symbols have to be non-empty.");
        if (positions.size() != symbols.size() || fields.size() != symbols.size())
            fail("give one position and one field per known symbol.");
        if (method < 0 || method > 2) fail("unknown method.");
        if (n_lags && method != 0) fail("'n_lags' is for the differential score (NCC method) only.");
        if (this->method == Method::JDA && (n_nu == 0 || !(nu_max > 0))) fail("JDA needs 'n_nu' > 0 and 'nu_max' > 0.");
        for (size_t k = 0; k < symbols.size(); k++)
        {
            this->pos.push_back(positions[k] * sps);
            if (this->pos[k] >= n) fail("the known symbols have to fit in a frame.");
            this->n_fields = std::max(this->n_fields, fields[k] + 1);
            this->energy_p += std::norm(symbols[k]);
        }
        if (!(this->energy_p > 0)) fail("the known symbols have to be non-null.");
        for (size_t m = 1; m <= n_lags; m++)
        {
            std::vector<std::complex<R>> d;
            std::vector<std::pair<size_t, size_t>> pr;
            R e = 0;
            for (size_t k = m; k < symbols.size(); k++)
                if (fields[k] == fields[k - m])
                {
                    d.push_back(std::conj(symbols[k] * std::conj(symbols[k - m])));
                    pr.push_back({k, k - m});
                    e += std::norm(d.back());
                }
            if (!(e > 0)) fail("a lag of the known symbols has no energy: lower 'n_lags'.");
            this->dp.push_back(d);
            this->pairs.push_back(pr);
            this->energy_dp.push_back(e);
        }
        if (this->method == Method::JDA)
            for (size_t f = 0; f < n_nu; f++)
            {
                const double nu = -nu_max + 2.0 * nu_max * double(f) / double(n_nu);
                std::vector<std::complex<R>> qf(symbols.size());
                for (size_t k = 0; k < symbols.size(); k++)
                    qf[k] = std::conj(symbols[k]) *
                            std::complex<R>(std::polar(1.0, -2.0 * std::numbers::pi * nu * double(this->pos[k])));
                this->q.push_back(qf);
                this->nus.push_back(nu);
            }

        auto& t = this->create_task("detect");
        auto s_in = this->template create_socket_in<R>(t, "in", n_reals<IQ>(n));
        auto s_out = this->template create_socket_out<R>(t, "out", n_reals<IQ>(n));
        auto s_score = this->template create_socket_out<R>(t, "score", n);
        auto s_off = this->template create_socket_out<int32_t>(t, "offset", 1);
        auto s_peak = this->template create_socket_out<R>(t, "peak", 1);
        auto s_phase = this->template create_socket_out<R>(t, "phase", 1);
        auto s_nu = this->template create_socket_out<R>(t, "nu", 1);
        this->create_codelet(t,
                             [=](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 const bool found = static_cast<Detector&>(m)._detect(
                                   tsk[s_in].template get_dataptr<const R>(), tsk[s_out].template get_dataptr<R>(),
                                   tsk[s_score].template get_dataptr<R>(), tsk[s_off].template get_dataptr<int32_t>(),
                                   tsk[s_peak].template get_dataptr<R>(), tsk[s_phase].template get_dataptr<R>(),
                                   tsk[s_nu].template get_dataptr<R>());
                                 if (!found) throw spu::tools::processing_aborted(__FILE__, __LINE__, __func__);
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(false);
    }

    virtual ~Detector() = default;

    Detector* clone() const override
    {
        auto m = new Detector(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_in() const { return this->n; }
    size_t get_n_out() const { return this->n; }
    size_t get_sps() const { return this->sps; }
    R get_threshold() const { return this->threshold; }
    size_t get_n_lags() const { return this->n_lags; }
    int get_method() const { return int(this->method); }
    size_t get_n_fields() const { return this->n_fields; }
    double get_nu_max() const { return this->nu_max; }
    size_t get_n_nu() const { return this->n_nu; }
    bool get_correct() const { return this->correct; }
    const std::vector<std::complex<R>>& get_preamble() const { return this->preamble; }
    std::vector<size_t> get_positions() const
    {
        std::vector<size_t> p;
        for (auto v : this->pos)
            p.push_back(v / this->sps);
        return p;
    }
    const std::vector<size_t>& get_fields() const { return this->field; }
    size_t get_n_skipped() const { return this->n_skipped; }
    void reset() override
    {
        std::fill(this->mem.begin(), this->mem.end(), R(0));
        this->n_skipped = 0;
    }

  protected:
    static std::vector<size_t> positions_of(const size_t L)
    {
        std::vector<size_t> p(L);
        for (size_t k = 0; k < L; k++)
            p[k] = k;
        return p;
    }

    //! Differential score at offset d (n_lags > 0).
    R dncc(const R* x, const size_t d) const
    {
        R s = 0;
        for (size_t m = 1; m <= this->n_lags; m++)
        {
            const auto& dp = this->dp[m - 1];
            const auto& pr = this->pairs[m - 1];
            std::complex<R> c = 0;
            R e = 0;
            for (size_t j = 0; j < pr.size(); j++)
            {
                const auto v = kernel::load<IQ>(x, d + this->pos[pr[j].first]) *
                               std::conj(kernel::load<IQ>(x, d + this->pos[pr[j].second]));
                c += dp[j] * v;
                e += std::norm(v);
            }
            if (e > 0) s += std::norm(c) / (e * this->energy_dp[m - 1]);
        }
        return s / R(this->n_lags);
    }

    bool _detect(const R* in, R* out, R* score, int32_t* offset, R* peak, R* phase, R* nu_out)
    {
        const size_t nr = n_reals<IQ>(this->n);
        const size_t L = this->preamble.size();
        std::copy(in, in + nr, this->mem.begin() + nr);
        const R* x = this->mem.data();
        size_t best = 0;
        std::complex<R> best_c = 0;
        R best_s = -1;
        double best_nu = 0;
        std::vector<std::complex<R>> cf(this->method == Method::CHIANI ? this->n_fields : 0);
        for (size_t d = 0; d < this->n; d++)
        {
            std::complex<R> c = 0;
            R e = 0, s = 0;
            double nu_d = 0;
            if (this->method == Method::NCC)
            {
                if (this->n_lags) s = this->dncc(x, d); // the NCC loop below gives c (phase)
                for (size_t k = 0; k < L; k++)
                {
                    const auto v = kernel::load<IQ>(x, d + this->pos[k]);
                    c += std::conj(this->preamble[k]) * v;
                    e += std::norm(v);
                }
                if (!this->n_lags) s = e > 0 ? std::norm(c) / (e * this->energy_p) : R(0);
            }
            else if (this->method == Method::CHIANI)
            {
                std::fill(cf.begin(), cf.end(), std::complex<R>(0));
                for (size_t k = 0; k < L; k++)
                {
                    const auto v = kernel::load<IQ>(x, d + this->pos[k]);
                    cf[this->field[k]] += std::conj(this->preamble[k]) * v;
                    e += std::norm(v);
                }
                R a = 0;
                for (const auto& v : cf)
                    a += std::abs(v);
                c = cf[0];
                s = e > 0 ? a * a / (e * this->energy_p) : R(0);
            }
            else // JDA
            {
                for (size_t k = 0; k < L; k++)
                    e += std::norm(kernel::load<IQ>(x, d + this->pos[k]));
                R best_f = -1;
                for (size_t f = 0; f < this->n_nu; f++)
                {
                    std::complex<R> cv = 0;
                    const auto& qf = this->q[f];
                    for (size_t k = 0; k < L; k++)
                        cv += qf[k] * kernel::load<IQ>(x, d + this->pos[k]);
                    const R a = std::norm(cv);
                    if (a > best_f)
                    {
                        best_f = a;
                        c = cv;
                        nu_d = this->nus[f];
                    }
                }
                s = e > 0 ? best_f / (e * this->energy_p) : R(0);
            }
            score[d] = s;
            if (s > best_s)
            {
                best_s = s;
                best = d;
                best_c = c;
                best_nu = nu_d;
            }
        }
        *offset = int32_t(best);
        *peak = best_s;
        *phase = std::arg(best_c);
        *nu_out = R(best_nu);
        std::copy(x + n_reals<IQ>(best), x + n_reals<IQ>(best) + nr, out);
        if constexpr (IQ)
            if (this->method == Method::JDA && this->correct && best_nu != 0)
                for (size_t t = 0; t < this->n; t++)
                {
                    const auto r = std::complex<R>(std::polar(1.0, -2.0 * std::numbers::pi * best_nu * double(t)));
                    kernel::store<IQ>(out, t, kernel::load<IQ>(out, t) * r);
                }
        std::copy(this->mem.begin() + nr, this->mem.end(), this->mem.begin());
        if (best_s < this->threshold)
        {
            this->n_skipped++;
            return false;
        }
        return true;
    }
};

} // namespace r4dio

#endif // R4DIO_DETECTOR_HPP_
