/*!
 * \file
 * \brief Lengthens each frame of a real or IQ signal to n_out samples with a constant value
 *        (for instance before a filter, so that its tail is not cut).
 */
#ifndef R4DIO_PADDING_HPP_
#define R4DIO_PADDING_HPP_

#include <algorithm>
#include <sstream>

#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

template<typename R, bool IQ>
class Padding : public Block<R, IQ, IQ>
{
  protected:
    const R value; /*!< Value of the added reals (I and Q in IQ mode). */

  public:
    Padding(const size_t n_in, const size_t n_out, const R value = R(0))
      : Block<R, IQ, IQ>("Padding", "pad", n_in, n_out)
      , value(value)
    {
        if (n_out < n_in)
        {
            std::stringstream message;
            message << "'n_out' has to be greater than or equal to 'n_in' ('n_in' = " << n_in
                    << ", 'n_out' = " << n_out << ").";
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
        }
        this->make_replicable();
    }

    virtual ~Padding() = default;

    Padding* clone() const override
    {
        auto m = new Padding(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_value() const { return this->value; }

  protected:
    void _process(const R* in, R* out, const size_t /*frame_id*/) override
    {
        const size_t ni = n_reals<IQ>(this->n_in), no = n_reals<IQ>(this->n_out);
        std::copy(in, in + ni, out);
        std::fill(out + ni, out + no, this->value);
    }
};

} // namespace r4dio

#endif // R4DIO_PADDING_HPP_
