/*!
 * \file
 * \brief Rational resampler (polyphase FIR): interpolation by `up`, filter, decimation by `down`.
 */
#ifndef R4DIO_RESAMPLER_HPP_
#define R4DIO_RESAMPLER_HPP_

#include <vector>

#include "r4dio/Module/Filter/Filter.hpp"

namespace r4dio
{

/*!
 * \class Resampler
 * y[m] = sum_k h[k] u[m down - k], u being the input with up - 1 zeros inserted after each
 * sample (as scipy.signal.upfirdn). Only the needed products are computed (polyphase).
 * n_in up has to be a multiple of down: n_out = n_in up / down. Continuous across frames,
 * hence not replicable (decision D9). Task `resample`, sockets `in` and `out`.
 */
template<typename R, bool IQ>
class Resampler : public Filter<R, IQ>
{
  protected:
    const size_t up, down;
    const std::vector<R> h;
    std::vector<std::vector<R>> poly; /*!< poly[p] = h[p], h[p + up]... reversed, padded with 0 to K taps. */

    static size_t n_taps_per_phase(const size_t L, const size_t up) { return up ? (L + up - 1) / up : 0; }

    static size_t check(const size_t n_in, const size_t up, const size_t down, const std::vector<R>& h)
    {
        if (up == 0 || down == 0)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'up' and 'down' have to be > 0.");
        if (h.empty())
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'h' has to contain at least one coefficient.");
        if ((n_in * up) % down)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n_in * up' has to be a multiple of 'down'.");
        return n_in * up / down;
    }

  public:
    Resampler(const size_t n_in, const size_t up, const size_t down, const std::vector<R>& h)
      : Filter<R, IQ>("Resampler", "resample", n_in, check(n_in, up, down, h), n_taps_per_phase(h.size(), up) - 1)
      , up(up)
      , down(down)
      , h(h)
      , poly(up)
    {
        const size_t K = n_taps_per_phase(h.size(), up);
        for (size_t p = 0; p < up; p++) // reversed: the inner loop reads the input forward
        {
            this->poly[p].assign(K, R(0));
            for (size_t j = 0; p + j * up < h.size(); j++)
                this->poly[p][K - 1 - j] = h[p + j * up];
        }
        // Not replicable: the memory links consecutive frames (decision D9).
    }

    virtual ~Resampler() = default;

    Resampler* clone() const override
    {
        auto m = new Resampler(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_up() const { return this->up; }
    size_t get_down() const { return this->down; }
    const std::vector<R>& get_h() const { return this->h; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const R* e = this->extend(in);
        const size_t K = this->n_hist + 1;
        for (size_t m = 0; m < this->n_out; m++)
        {
            const size_t n = m * this->down;
            const R* hp = this->poly[n % this->up].data();
            const R* x = e + n_reals<IQ>(n / this->up); // x[j] pairs with hp[j], j in [0, K)
            if constexpr (IQ)
            {
                R re = 0, im = 0;
                for (size_t j = 0; j < K; j++)
                {
                    re += hp[j] * x[2 * j];
                    im += hp[j] * x[2 * j + 1];
                }
                out[2 * m] = re;
                out[2 * m + 1] = im;
            }
            else
            {
                R acc = 0;
                for (size_t j = 0; j < K; j++)
                    acc += hp[j] * x[j];
                out[m] = acc;
            }
        }
        this->remember();
    }
};

} // namespace r4dio

#endif // R4DIO_RESAMPLER_HPP_
