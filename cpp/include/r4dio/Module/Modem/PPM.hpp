/*!
 * \file
 * \brief Binary pulse-position modulation (PPM): a pulse in the first or the second half of
 *        each bit.
 */
#ifndef R4DIO_PPM_HPP_
#define R4DIO_PPM_HPP_

#include <complex>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class PPM_mod
 * Binary PPM: each bit gives `sps` samples (sps even), the first half at 1 and the second at 0
 * for a bit 1, the reverse for a bit 0. The bits are reals (0 or 1, any value > 0.5 being a 1).
 * No memory: replicable. Task `modulate`, real in (n bits), real out (n sps samples).
 */
template<typename R>
class PPM_mod : public Block<R, false, false>
{
  protected:
    const size_t sps;

  public:
    PPM_mod(const size_t n, const size_t sps)
      : Block<R, false, false>("PPM_mod", "modulate", n, n * sps)
      , sps(sps)
    {
        if (sps < 2 || sps % 2) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to be even and >= 2.");
        this->make_replicable();
    }

    virtual ~PPM_mod() = default;

    PPM_mod* clone() const override
    {
        auto m = new PPM_mod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_sps() const { return this->sps; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t h = this->sps / 2;
        for (size_t i = 0; i < this->n_in; i++)
        {
            const R early = in[i] > R(0.5) ? R(1) : R(0);
            R* o = out + i * this->sps;
            for (size_t j = 0; j < h; j++)
            {
                o[j] = early;
                o[h + j] = R(1) - early;
            }
        }
    }
};

/*!
 * \class PPM_demod
 * Binary PPM demodulator: for each bit of `sps` samples, the energy of the first half minus
 * the energy of the second half, sum |x|^2: > 0 for a bit 1 (soft value). Real or IQ in.
 * No memory: replicable. Task `demodulate`, n sps samples in, n reals out.
 */
template<typename R, bool IQ>
class PPM_demod : public Block<R, IQ, false>
{
  protected:
    const size_t sps;

  public:
    PPM_demod(const size_t n, const size_t sps)
      : Block<R, IQ, false>("PPM_demod", "demodulate", n, sps ? n / sps : 1)
      , sps(sps)
    {
        if (sps < 2 || sps % 2) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to be even and >= 2.");
        if (n % sps) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'sps' has to divide 'n'.");
        this->make_replicable();
    }

    virtual ~PPM_demod() = default;

    PPM_demod* clone() const override
    {
        auto m = new PPM_demod(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_sps() const { return this->sps; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const size_t h = this->sps / 2;
        for (size_t i = 0; i < this->n_out; i++)
        {
            R e = 0, l = 0;
            for (size_t j = 0; j < h; j++)
            {
                e += std::norm(kernel::load<IQ>(in, i * this->sps + j));
                l += std::norm(kernel::load<IQ>(in, i * this->sps + h + j));
            }
            out[i] = e - l;
        }
    }
};

} // namespace r4dio

#endif // R4DIO_PPM_HPP_
