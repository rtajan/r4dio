/*!
 * \file
 * \brief Delay of a real or IQ signal by an integer number of samples, continuous across
 *        frames (the delay may be longer than a frame).
 */
#ifndef R4DIO_DELAY_HPP_
#define R4DIO_DELAY_HPP_

#include <algorithm>

#include "r4dio/Module/Filter/Filter.hpp"

namespace r4dio
{

template<typename R, bool IQ>
class Delay : public Filter<R, IQ>
{
  public:
    Delay(const size_t n, const size_t delay)
      : Filter<R, IQ>("Delay", "delay", n, n, delay)
    {
        // Not replicable: the memory links consecutive frames (decision D9).
    }

    virtual ~Delay() = default;

    Delay* clone() const override
    {
        auto m = new Delay(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_delay() const { return this->n_hist; }

  protected:
    void _process(const R* in, R* out, const size_t /*frame_id*/) override
    {
        const R* e = this->extend(in);
        std::copy(e, e + n_reals<IQ>(this->n_in), out);
        this->remember();
    }
};

} // namespace r4dio

#endif // R4DIO_DELAY_HPP_
