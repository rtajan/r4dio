/*!
 * \file
 * \brief Delay of a real or IQ signal by an integer number of samples, continuous across
 *        frames (the delay may be longer than a frame).
 */
#ifndef R4DIO_DELAY_HPP_
#define R4DIO_DELAY_HPP_

#include <algorithm>
#include <atomic>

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

/*!
 * \class Variable_delay
 * y[n] = x[n - d] with an integer delay d in [0, max_delay] that can change while running
 * (read once per frame): the module remembers max_delay samples. Not replicable. Task `delay`,
 * sockets `in` and `out`.
 */
template<typename R, bool IQ>
class Variable_delay : public Filter<R, IQ>
{
  protected:
    std::atomic<size_t> d;

  public:
    Variable_delay(const size_t n, const size_t delay, const size_t max_delay)
      : Filter<R, IQ>("Variable_delay", "delay", n, n, max_delay)
      , d(delay)
    {
        if (delay > max_delay)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'delay' has to be <= 'max_delay'.");
    }

    Variable_delay(const Variable_delay& o)
      : Filter<R, IQ>(o)
      , d(o.d.load())
    {
    }

    virtual ~Variable_delay() = default;

    Variable_delay* clone() const override
    {
        auto m = new Variable_delay(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_delay() const { return this->d.load(); }
    void set_delay(const size_t delay)
    {
        if (delay > this->n_hist)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'delay' has to be <= 'max_delay'.");
        this->d.store(delay);
    }
    size_t get_max_delay() const { return this->n_hist; }

  protected:
    void _process(const R* in, R* out, const size_t /*frame_id*/) override
    {
        const R* e = this->extend(in); // e[n_hist + i] is x[i]
        const size_t off = n_reals<IQ>(this->n_hist - this->d.load());
        std::copy(e + off, e + off + n_reals<IQ>(this->n_in), out);
        this->remember();
    }
};

} // namespace r4dio

#endif // R4DIO_DELAY_HPP_
