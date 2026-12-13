/*!
 * \file
 * \brief FIR filter with real coefficients, real or IQ signal; continuous across frames.
 */
#ifndef R4DIO_FIR_HPP_
#define R4DIO_FIR_HPP_

#include <algorithm>
#include <sstream>
#include <vector>

#include "r4dio/Kernel/fir.hpp"
#include "r4dio/Module/Filter/Filter.hpp"

namespace r4dio
{

template<typename R, bool IQ>
class FIR : public Filter<R, IQ>
{
  protected:
    const std::vector<R> h; /*!< Coefficients, h[0] applies to the current sample. */
    const bool equal;       /*!< All the coefficients are equal: the faster kernel `fir_equal`. */
    std::vector<R> work;    /*!< Buffer of `fir_equal`. */

  public:
    FIR(const size_t n, const std::vector<R>& h)
      : Filter<R, IQ>("FIR", "filter", n, n, h.empty() ? 0 : h.size() - 1)
      , h(h)
      , equal(h.size() > 1 && std::all_of(h.begin(), h.end(), [&h](const R v) { return v == h[0]; }))
      , work(equal ? n_reals<IQ>(h.size() - 1 + n) : 0)
    {
        if (h.empty())
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'h' has to contain at least one coefficient.");
        // Not replicable: the memory links consecutive frames (decision D9).
    }

    virtual ~FIR() = default;

    FIR* clone() const override
    {
        auto m = new FIR(*this);
        m->deep_copy(*this);
        return m;
    }

    const std::vector<R>& get_h() const { return this->h; }

  protected:
    void _process(const R* in, R* out, const size_t /*frame_id*/) override
    {
        const R* e = this->extend(in);
        if (this->equal)
            kernel::fir_equal<R, IQ ? 2 : 1>(this->h[0], this->h.size(), e, this->work.data(), out,
                                             n_reals<IQ>(this->n_in));
        else
            kernel::fir<R, IQ ? 2 : 1>(this->h.data(), this->h.size(), e, out, n_reals<IQ>(this->n_in));
        this->remember();
    }
};

} // namespace r4dio

#endif // R4DIO_FIR_HPP_
