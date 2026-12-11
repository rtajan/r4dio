/*!
 * \file
 * \brief Convolution of two signals, frame by frame (no memory between frames).
 */
#ifndef R4DIO_CONVOLVE_HPP_
#define R4DIO_CONVOLVE_HPP_

#include <algorithm>
#include <complex>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Convolve
 * out[i] = sum_k in0[start + i - k] in1[k], for i in [0, n_out), with in0 of n0 samples and
 * in1 of n1 samples, each real or IQ. `start` and `n_out` select the part of the full
 * convolution (n0 + n1 - 1 samples), as the modes of numpy.convolve. Task `convolve`,
 * sockets `in0`, `in1` and `out`. No memory: replicable.
 */
template<typename R, bool IQ_A, bool IQ_B>
class Convolve : public spu::module::Stateful
{
    static_assert(std::is_floating_point<R>::value, "R4DIO processes float or double samples.");

  public:
    static constexpr bool iq_out = IQ_A || IQ_B;

  protected:
    const size_t n0, n1, start, n_out;

  public:
    Convolve(const size_t n0, const size_t n1, const size_t start, const size_t n_out)
      : spu::module::Stateful()
      , n0(n0)
      , n1(n1)
      , start(start)
      , n_out(n_out)
    {
        this->set_name("Convolve");
        this->set_short_name("Convolve");
        if (n0 == 0 || n1 == 0 || n_out == 0 || start + n_out > n0 + n1 - 1)
            throw spu::tools::invalid_argument(
              __FILE__, __LINE__, __func__, "'n0', 'n1' and 'n_out' have to be > 0, within the full convolution.");
        auto& t = this->create_task("convolve");
        auto s0 = this->template create_socket_in<R>(t, "in0", n_reals<IQ_A>(n0));
        auto s1 = this->template create_socket_in<R>(t, "in1", n_reals<IQ_B>(n1));
        auto so = this->template create_socket_out<R>(t, "out", n_reals<iq_out>(n_out));
        this->create_codelet(t,
                             [s0, s1, so](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Convolve&>(m)._process(tsk[s0].template get_dataptr<const R>(),
                                                                    tsk[s1].template get_dataptr<const R>(),
                                                                    tsk[so].template get_dataptr<R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
    }

    virtual ~Convolve() = default;

    Convolve* clone() const override
    {
        auto m = new Convolve(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n0() const { return this->n0; }
    size_t get_n1() const { return this->n1; }
    size_t get_start() const { return this->start; }
    size_t get_n_out() const { return this->n_out; }

  protected:
    void _process(const R* a, const R* b, R* out)
    {
        for (size_t i = 0; i < this->n_out; i++)
        {
            const size_t j = this->start + i; // index in the full convolution
            const size_t k_min = j >= this->n0 ? j - this->n0 + 1 : 0;
            const size_t k_max = std::min(j, this->n1 - 1);
            std::complex<R> acc = 0;
            for (size_t k = k_min; k <= k_max; k++)
                acc += kernel::load<IQ_A>(a, j - k) * kernel::load<IQ_B>(b, k);
            kernel::store<iq_out>(out, i, acc);
        }
    }
};

} // namespace r4dio

#endif // R4DIO_CONVOLVE_HPP_
