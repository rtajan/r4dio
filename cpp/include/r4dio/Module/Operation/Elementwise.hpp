/*!
 * \file
 * \brief Element-wise modules: one operand, two operands, or one operand and a constant.
 *        No memory: they are replicable.
 */
#ifndef R4DIO_ELEMENTWISE_HPP_
#define R4DIO_ELEMENTWISE_HPP_

#include <complex>
#include <sstream>
#include <string>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Unary
 * out[i] = Op(in[i]); task named after the operator, sockets `in` and `out`.
 */
template<typename R, bool IQ_IN, bool IQ_OUT, class Op>
class Unary : public Block<R, IQ_IN, IQ_OUT>
{
  public:
    explicit Unary(const size_t n)
      : Block<R, IQ_IN, IQ_OUT>(Op::name, Op::name, n, n)
    {
        this->make_replicable();
    }

    virtual ~Unary() = default;

    Unary* clone() const override
    {
        auto m = new Unary(*this);
        m->deep_copy(*this);
        return m;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        kernel::unary<Op, IQ_IN, IQ_OUT>(in, out, this->n_in);
    }
};

/*!
 * \class Binary
 * out[i] = Op(in0[i], in1[i]); task named after the operator, sockets `in0`, `in1` and `out`.
 * Both operands have n samples, each one real or IQ.
 */
template<typename R, bool IQ_A, bool IQ_B, bool IQ_OUT, class Op>
class Binary : public spu::module::Stateful
{
    static_assert(std::is_floating_point<R>::value, "R4DIO processes float or double samples.");

  public:
    static constexpr bool iq_in0 = IQ_A;
    static constexpr bool iq_in1 = IQ_B;
    static constexpr bool iq_out = IQ_OUT;

  protected:
    const size_t n;

  public:
    explicit Binary(const size_t n)
      : spu::module::Stateful()
      , n(n)
    {
        const std::string name = Op::name;
        this->set_name(name);
        this->set_short_name(name);
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be greater than 0.");
        auto& t = this->create_task(Op::name);
        auto s0 = this->template create_socket_in<R>(t, "in0", n_reals<IQ_A>(n));
        auto s1 = this->template create_socket_in<R>(t, "in1", n_reals<IQ_B>(n));
        auto so = this->template create_socket_out<R>(t, "out", n_reals<IQ_OUT>(n));
        this->create_codelet(t,
                             [s0, s1, so](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 kernel::binary<Op, IQ_A, IQ_B, IQ_OUT>(tsk[s0].template get_dataptr<const R>(),
                                                                        tsk[s1].template get_dataptr<const R>(),
                                                                        tsk[so].template get_dataptr<R>(),
                                                                        static_cast<Binary&>(m).n);
                                 return spu::runtime::status_t::SUCCESS;
                             });
        // Created in the constructor of the final class: StreamPU already made it replicable
    }

    virtual ~Binary() = default;

    Binary* clone() const override
    {
        auto m = new Binary(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n() const { return this->n; }
};

/*!
 * \class Const
 * out[i] = Op(in[i], c), with a real or complex constant c (Op_mul or Op_add); task named
 * after the operator, sockets `in` and `out`. A real input with a complex constant gives an
 * IQ output (IQ_OUT).
 */
template<typename R, bool IQ_IN, bool IQ_OUT, class Op>
class Const : public Block<R, IQ_IN, IQ_OUT>
{
    static_assert(IQ_OUT || !IQ_IN, "an IQ input gives an IQ output.");

  protected:
    const std::complex<R> c;

  public:
    Const(const size_t n, const std::complex<R> c)
      : Block<R, IQ_IN, IQ_OUT>(std::string(Op::name) + "_const", Op::name, n, n)
      , c(c)
    {
        if (!IQ_OUT && c.imag() != R(0))
            throw spu::tools::invalid_argument(
              __FILE__, __LINE__, __func__, "a complex constant gives an IQ output: use the IQ output variant.");
        this->make_replicable();
    }

    virtual ~Const() = default;

    Const* clone() const override
    {
        auto m = new Const(*this);
        m->deep_copy(*this);
        return m;
    }

    std::complex<R> get_c() const { return this->c; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        for (size_t i = 0; i < this->n_in; i++)
            kernel::store<IQ_OUT>(out, i, Op::f(kernel::load<IQ_IN>(in, i), this->c));
    }
};

} // namespace r4dio

#endif // R4DIO_ELEMENTWISE_HPP_
