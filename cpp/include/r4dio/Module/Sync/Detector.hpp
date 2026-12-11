/*!
 * \file
 * \brief Detection of a known sequence (preamble) by normalized correlation, and alignment of the frames.
 */
#ifndef R4DIO_DETECTOR_HPP_
#define R4DIO_DETECTOR_HPP_

#include <complex>
#include <cstdint>
#include <vector>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Detector
 * Looks for the preamble p (L complex values, one every `sps` samples) at each offset d of
 * [0, n) of the previous frame followed by the current one:
 *
 *   score[d] = |sum_i conj(p[i]) x[d + i sps]|^2 / (sum_i |x[d + i sps]|^2 sum_i |p[i]|^2),
 *
 * in [0, 1], insensitive to the phase and to the gain. `out` is the n samples from the best
 * offset: the frames come out aligned on the preamble, one frame late. When the best score
 * is below `threshold`, the frame is skipped (processing_aborted). Sockets: `in`, `out`,
 * `score` (n reals), `offset` (int32), `peak` (best score), `phase` (phase of the
 * correlation at the best offset, in radians). Not replicable (memory of one frame).
 */
template<typename R, bool IQ>
class Detector
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  public:
    static constexpr bool iq_in = IQ;
    static constexpr bool iq_out = IQ;

  protected:
    const size_t n, sps;
    const std::vector<std::complex<R>> preamble;
    const R threshold;
    R energy_p = 0;
    std::vector<R> mem; // previous frame, then current frame (reals)
    size_t n_skipped = 0;

  public:
    Detector(const size_t n, const std::vector<std::complex<R>>& preamble, const size_t sps, const R threshold)
      : spu::module::Stateful()
      , n(n)
      , sps(sps)
      , preamble(preamble)
      , threshold(threshold)
      , mem(n_reals<IQ>(2 * n), R(0))
    {
        this->set_name("Detector");
        this->set_short_name("Detector");
        if (n == 0 || sps == 0 || preamble.empty())
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n', 'sps' and the preamble have to be non-empty.");
        if ((preamble.size() - 1) * sps + 1 > n)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "the preamble has to fit in a frame.");
        for (const auto& v : preamble)
            this->energy_p += std::norm(v);
        if (!(this->energy_p > 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "the preamble has to be non-null.");

        auto& t = this->create_task("detect");
        auto s_in = this->template create_socket_in<R>(t, "in", n_reals<IQ>(n));
        auto s_out = this->template create_socket_out<R>(t, "out", n_reals<IQ>(n));
        auto s_score = this->template create_socket_out<R>(t, "score", n);
        auto s_off = this->template create_socket_out<int32_t>(t, "offset", 1);
        auto s_peak = this->template create_socket_out<R>(t, "peak", 1);
        auto s_phase = this->template create_socket_out<R>(t, "phase", 1);
        this->create_codelet(t,
                             [=](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 const bool found = static_cast<Detector&>(m)._detect(
                                   tsk[s_in].template get_dataptr<const R>(), tsk[s_out].template get_dataptr<R>(),
                                   tsk[s_score].template get_dataptr<R>(), tsk[s_off].template get_dataptr<int32_t>(),
                                   tsk[s_peak].template get_dataptr<R>(), tsk[s_phase].template get_dataptr<R>());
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
    const std::vector<std::complex<R>>& get_preamble() const { return this->preamble; }
    size_t get_n_skipped() const { return this->n_skipped; }
    void reset() override
    {
        std::fill(this->mem.begin(), this->mem.end(), R(0));
        this->n_skipped = 0;
    }

  protected:
    bool _detect(const R* in, R* out, R* score, int32_t* offset, R* peak, R* phase)
    {
        const size_t nr = n_reals<IQ>(this->n);
        std::copy(in, in + nr, this->mem.begin() + nr);
        const R* x = this->mem.data();
        size_t best = 0;
        std::complex<R> best_c = 0;
        R best_s = -1;
        for (size_t d = 0; d < this->n; d++)
        {
            std::complex<R> c = 0;
            R e = 0;
            for (size_t i = 0; i < this->preamble.size(); i++)
            {
                const auto v = kernel::load<IQ>(x, d + i * this->sps);
                c += std::conj(this->preamble[i]) * v;
                e += std::norm(v);
            }
            score[d] = e > 0 ? std::norm(c) / (e * this->energy_p) : R(0);
            if (score[d] > best_s)
            {
                best_s = score[d];
                best = d;
                best_c = c;
            }
        }
        *offset = int32_t(best);
        *peak = best_s;
        *phase = std::arg(best_c);
        std::copy(x + n_reals<IQ>(best), x + n_reals<IQ>(best) + nr, out);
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
