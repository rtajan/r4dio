/*!
 * \file
 * \brief Binary sequences of LFSR (m-sequences, Gold sequences) and additive scrambler.
 */
#ifndef R4DIO_SEQUENCE_HPP_
#define R4DIO_SEQUENCE_HPP_

#include <cstdint>
#include <type_traits>
#include <vector>

#include <streampu.hpp>

#include "r4dio/Kernel/lfsr.hpp"

namespace r4dio
{

/*!
 * \class Sequence_base
 * The sequence of a Bit_sequence, either restarted at each frame (`per_frame`: the n bits of a
 * frame are computed once, the tasks are replicable) or running from frame to frame (not
 * replicable; reset() starts it again).
 */
class Sequence_base
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  protected:
    const size_t n;
    const bool per_frame;
    Bit_sequence gen;
    std::vector<uint8_t> bits; // the bits of the current frame

  public:
    Sequence_base(const size_t n,
                  const std::vector<uint64_t>& polynomials,
                  const std::vector<uint64_t>& seeds,
                  const size_t skip,
                  const bool per_frame)
      : spu::module::Stateful()
      , n(n)
      , per_frame(per_frame)
      , gen(polynomials, seeds, skip)
      , bits(n)
    {
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be > 0.");
        if (per_frame) this->gen.generate(this->bits.data(), n);
    }

    virtual ~Sequence_base() = default;

    size_t get_n() const { return this->n; }
    bool get_per_frame() const { return this->per_frame; }
    size_t get_skip() const { return this->gen.get_skip(); }

    void reset() override
    {
        this->gen.reset();
        if (this->per_frame) this->gen.generate(this->bits.data(), this->n);
    }

  protected:
    //! The bits of the next frame.
    const uint8_t* frame_bits()
    {
        if (!this->per_frame) this->gen.generate(this->bits.data(), this->n);
        return this->bits.data();
    }

    void set_replicability()
    {
        for (auto& t : this->tasks)
            t->set_replicability(this->per_frame);
    }
};

/*!
 * \class Sequence_source
 * Source of the bits (0 or 1) of an LFSR or Gold sequence. Task `generate`, socket `out`.
 */
template<typename D>
class Sequence_source : public Sequence_base
{
  public:
    Sequence_source(const size_t n,
                    const std::vector<uint64_t>& polynomials,
                    const std::vector<uint64_t>& seeds,
                    const size_t skip,
                    const bool per_frame)
      : Sequence_base(n, polynomials, seeds, skip, per_frame)
    {
        this->set_name("Sequence_source");
        this->set_short_name("Sequence_source");
        auto& t = this->create_task("generate");
        auto s_out = this->template create_socket_out<D>(t, "out", n);
        this->create_codelet(t,
                             [s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Sequence_source&>(m)._generate(tsk[s_out].template get_dataptr<D>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        this->set_replicability();
    }

    Sequence_source* clone() const override
    {
        auto m = new Sequence_source(*this);
        m->deep_copy(*this);
        return m;
    }

  protected:
    void _generate(D* out)
    {
        const uint8_t* s = this->frame_bits();
        for (size_t i = 0; i < this->n; i++)
            out[i] = D(s[i]);
    }
};

/*!
 * \class Scrambler
 * Additive scrambler: the bits of the sequence s flip the data. With hard bits (0 or 1),
 * y = x XOR s; with `soft` values (LLR, +1/-1 symbols), y = (1 - 2 s) x. Scrambling twice
 * gives the data back: the same module descrambles. Task `scramble` (or `descramble`), sockets
 * `in` and `out`.
 */
template<typename D>
class Scrambler : public Sequence_base
{
  protected:
    const bool soft;

  public:
    Scrambler(const size_t n,
              const std::vector<uint64_t>& polynomials,
              const std::vector<uint64_t>& seeds,
              const size_t skip,
              const bool per_frame,
              const bool soft,
              const std::string& task_name)
      : Sequence_base(n, polynomials, seeds, skip, per_frame)
      , soft(soft)
    {
        if (task_name != "scramble" && task_name != "descramble")
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the task is 'scramble' or 'descramble'.");
        this->set_name("Scrambler");
        this->set_short_name("Scrambler");
        auto& t = this->create_task(task_name);
        auto s_in = this->template create_socket_in<D>(t, "in", n);
        auto s_out = this->template create_socket_out<D>(t, "out", n);
        this->create_codelet(t,
                             [s_in, s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Scrambler&>(m)._scramble(tsk[s_in].template get_dataptr<const D>(),
                                                                      tsk[s_out].template get_dataptr<D>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        this->set_replicability();
    }

    Scrambler* clone() const override
    {
        auto m = new Scrambler(*this);
        m->deep_copy(*this);
        return m;
    }

    bool get_soft() const { return this->soft; }

  protected:
    void _scramble(const D* in, D* out)
    {
        const uint8_t* s = this->frame_bits();
        if (this->soft)
            for (size_t i = 0; i < this->n; i++)
                out[i] = s[i] ? D(-in[i]) : in[i];
        else if constexpr (std::is_integral<D>::value)
            for (size_t i = 0; i < this->n; i++)
                out[i] = D(in[i] ^ D(s[i]));
        else
            for (size_t i = 0; i < this->n; i++)
                out[i] = s[i] ? D(1) - in[i] : in[i];
    }
};

} // namespace r4dio

#endif // R4DIO_SEQUENCE_HPP_
