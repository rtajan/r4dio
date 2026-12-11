/*!
 * \file
 * \brief Base class of the one input / one output modules of R4DIO.
 *
 * A signal of `n` samples is stored in a socket of `n` reals (real signal) or of `2 n`
 * interleaved reals I0, Q0, I1, Q1... (IQ signal), the memory layout of std::complex<R>.
 * The sizes given to the constructors are always in samples.
 */
#ifndef R4DIO_BLOCK_HPP_
#define R4DIO_BLOCK_HPP_

#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

#include <streampu.hpp>

namespace r4dio
{

//! Number of reals that store `n_samples` samples.
template<bool IQ>
constexpr size_t
n_reals(const size_t n_samples)
{
    return IQ ? 2 * n_samples : n_samples;
}

/*!
 * \class Block
 *
 * \tparam R      floating-point type of the reals (float or double).
 * \tparam IQ_IN  true if the input signal is IQ (complex), false if it is real.
 * \tparam IQ_OUT true if the output signal is IQ (complex), false if it is real.
 *
 * The block creates one task, named by the derived class, with an input socket `in`
 * and an output socket `out`. The derived class implements `_process` for one frame.
 */
template<typename R, bool IQ_IN, bool IQ_OUT = IQ_IN>
class Block : public spu::module::Stateful
{
    static_assert(std::is_floating_point<R>::value, "R4DIO blocks process float or double samples.");

  public:
    static constexpr bool iq_in = IQ_IN;
    static constexpr bool iq_out = IQ_OUT;

  protected:
    const size_t n_in;  /*!< Number of input samples per frame. */
    const size_t n_out; /*!< Number of output samples per frame. */
    std::vector<size_t> aux_ids; /*!< Auxiliary output sockets (one real each). */
    std::vector<R*> aux;         /*!< During _process: the auxiliary outputs of the current frame. */

  public:
    /*!
     * `aux_out` names auxiliary output sockets of one real each (estimates of a frame...),
     * written by _process through aux[i][0].
     */
    Block(const std::string& name, const std::string& task_name, const size_t n_in, const size_t n_out,
          const std::vector<std::string>& aux_out = {})
      : spu::module::Stateful()
      , n_in(n_in)
      , n_out(n_out)
    {
        this->set_name(name);
        this->set_short_name(name);

        if (n_in == 0 || n_out == 0)
        {
            std::stringstream message;
            message << "'n_in' and 'n_out' have to be greater than 0 ('n_in' = " << n_in << ", 'n_out' = " << n_out
                    << ").";
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
        }

        auto& t = this->create_task(task_name);
        auto s_in = this->template create_socket_in<R>(t, "in", n_reals<IQ_IN>(n_in));
        auto s_out = this->template create_socket_out<R>(t, "out", n_reals<IQ_OUT>(n_out));
        for (const auto& a : aux_out)
            this->aux_ids.push_back(this->template create_socket_out<R>(t, a, 1));
        this->aux.resize(aux_out.size(), nullptr);
        this->create_codelet(t,
                             [s_in, s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t frame_id) -> int
                             {
                                 auto& b = static_cast<Block&>(m);
                                 for (size_t i = 0; i < b.aux_ids.size(); i++)
                                     b.aux[i] = tsk[b.aux_ids[i]].template get_dataptr<R>();
                                 b._process(tsk[s_in].template get_dataptr<const R>(),
                                                                 tsk[s_out].template get_dataptr<R>(),
                                                                 frame_id);
                                 return spu::runtime::status_t::SUCCESS;
                             });
    }

    virtual ~Block() = default;

    size_t get_n_in() const { return this->n_in; }
    size_t get_n_out() const { return this->n_out; }

  protected:
    /*!
     * Marks the tasks as replicable, so that a Sequence or a Pipeline stage can run them in
     * several threads. StreamPU checks that the module can be cloned by calling clone(): call
     * this at the end of the constructor of the concrete class, once clone() is its own.
     */
    void make_replicable()
    {
        for (auto& t : this->tasks)
            t->set_replicability(true);
    }

    //! Processes one frame: `in` holds n_reals<IQ_IN>(n_in) reals, `out` n_reals<IQ_OUT>(n_out) reals.
    virtual void _process(const R* in, R* out, const size_t frame_id) = 0;
};

} // namespace r4dio

#endif // R4DIO_BLOCK_HPP_
