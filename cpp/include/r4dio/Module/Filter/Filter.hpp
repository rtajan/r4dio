/*!
 * \file
 * \brief Base class of the filters: same real/IQ mode at the input and at the output,
 *        a memory of the previous samples, and reset().
 */
#ifndef R4DIO_FILTER_HPP_
#define R4DIO_FILTER_HPP_

#include <algorithm>
#include <vector>

#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Filter
 *
 * A filter remembers the last `n_hist` input samples of the previous frame. `extend(in)`
 * returns the previous samples followed by the current frame, contiguous in memory, and
 * keeps the last `n_hist` samples for the next frame. `reset()` clears the memory.
 *
 * A filter with memory is NOT replicable (decision D9): each clone would only see part of
 * the frames. Its tasks go in a sequence or a pipeline stage of one thread.
 */
template<typename R, bool IQ>
class Filter
  : public Block<R, IQ, IQ>
  , public spu::tools::Interface_reset
{
  protected:
    const size_t n_hist;   /*!< Number of previous samples remembered. */
    std::vector<R> ext;    /*!< Previous samples then current frame (reals). */

  public:
    Filter(const std::string& name, const std::string& task_name, const size_t n_in, const size_t n_out,
           const size_t n_hist)
      : Block<R, IQ, IQ>(name, task_name, n_in, n_out)
      , n_hist(n_hist)
      , ext(n_reals<IQ>(n_hist + n_in), R(0))
    {
    }

    virtual ~Filter() = default;

    void reset() override { std::fill(this->ext.begin(), this->ext.end(), R(0)); }

  protected:
    //! Copies the frame after the remembered samples and returns the whole extended buffer.
    const R* extend(const R* in)
    {
        const size_t h = n_reals<IQ>(this->n_hist);
        std::copy(in, in + n_reals<IQ>(this->n_in), this->ext.begin() + h);
        return this->ext.data();
    }

    //! Keeps the last n_hist samples of the extended buffer for the next frame.
    void remember()
    {
        const size_t h = n_reals<IQ>(this->n_hist);
        const size_t n = n_reals<IQ>(this->n_in);
        std::copy(this->ext.begin() + n, this->ext.begin() + n + h, this->ext.begin());
    }
};

} // namespace r4dio

#endif // R4DIO_FILTER_HPP_
