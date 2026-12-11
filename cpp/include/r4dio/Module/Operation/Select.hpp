/*!
 * \file
 * \brief Selection of samples of a frame by their indices.
 */
#ifndef R4DIO_MODULE_SELECT_HPP_
#define R4DIO_MODULE_SELECT_HPP_

#include <algorithm>
#include <vector>

#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Select
 * out[i] = in[indices[i]] (samples, real or IQ). Task `select`. Replicable.
 */
template<typename R, bool IQ>
class Select : public Block<R, IQ, IQ>
{
  protected:
    const std::vector<size_t> indices;

  public:
    Select(const size_t n_in, const std::vector<size_t>& indices)
      : Block<R, IQ, IQ>("Select", "select", n_in, std::max<size_t>(indices.size(), 1))
      , indices(indices)
    {
        if (indices.empty())
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "at least one index is needed.");
        for (auto i : indices)
            if (i >= n_in)
                throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "index out of the frame.");
        this->make_replicable();
    }

    Select* clone() const override
    {
        auto m = new Select(*this);
        m->deep_copy(*this);
        return m;
    }

    const std::vector<size_t>& get_indices() const { return this->indices; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        for (size_t i = 0; i < this->indices.size(); i++)
            if constexpr (IQ)
            {
                out[2 * i] = in[2 * this->indices[i]];
                out[2 * i + 1] = in[2 * this->indices[i] + 1];
            }
            else
                out[i] = in[this->indices[i]];
    }
};

} // namespace r4dio

#endif // R4DIO_MODULE_SELECT_HPP_
