/*!
 * \file
 * \brief Squared magnitude of a real or IQ signal: |x|^2, always real at the output.
 */
#ifndef R4DIO_ABS2_HPP_
#define R4DIO_ABS2_HPP_

#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

template<typename R, bool IQ>
class Abs2 : public Block<R, IQ, false>
{
  public:
    explicit Abs2(const size_t n)
      : Block<R, IQ, false>("Abs2", "abs2", n, n)
    {
        this->make_replicable();
    }

    virtual ~Abs2() = default;

    Abs2* clone() const override
    {
        auto m = new Abs2(*this);
        m->deep_copy(*this);
        return m;
    }

  protected:
    void _process(const R* in, R* out, const size_t /*frame_id*/) override
    {
        if constexpr (IQ)
            for (size_t i = 0; i < this->n_in; i++)
                out[i] = in[2 * i] * in[2 * i] + in[2 * i + 1] * in[2 * i + 1];
        else
            for (size_t i = 0; i < this->n_in; i++)
                out[i] = in[i] * in[i];
    }
};

} // namespace r4dio

#endif // R4DIO_ABS2_HPP_
