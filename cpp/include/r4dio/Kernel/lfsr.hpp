/*!
 * \file
 * \brief Binary sequences of linear feedback shift registers (LFSR), alone or summed (Gold).
 */
#ifndef R4DIO_KERNEL_LFSR_HPP_
#define R4DIO_KERNEL_LFSR_HPP_

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <vector>

#include <streampu.hpp>

namespace r4dio
{

/*!
 * \class Lfsr
 * Binary sequence s of the linear recurrence of the polynomial
 * g(x) = x^m + g_{m-1} x^{m-1} + ... + g_1 x + g_0 (bit k of `polynomial` = g_k):
 *
 *     s[k + m] = g_{m-1} s[k + m - 1] + ... + g_1 s[k + 1] + g_0 s[k]   (mod 2)
 *
 * (a Fibonacci LFSR). Bit i of `seed` is s[i]: the seed is the first m bits of the sequence.
 * 1 <= m <= 63, g_0 = 1 and a non-zero seed of at most m bits.
 */
class Lfsr
{
  protected:
    uint64_t taps;  // g_0 ... g_{m-1}
    unsigned m;     // degree
    uint64_t seed;  // s[0] ... s[m-1]
    uint64_t state; // s[k] ... s[k+m-1] (bit i = s[k+i])

  public:
    Lfsr(const uint64_t polynomial, const uint64_t seed)
      : taps(0)
      , m(0)
      , seed(seed)
      , state(seed)
    {
        const unsigned w = std::bit_width(polynomial);
        if (w < 2 || w > 64)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the degree of the polynomial has to be between 1 and 63.");
        this->m = w - 1;
        this->taps = polynomial & ((uint64_t(1) << this->m) - 1);
        if ((this->taps & 1) == 0)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the constant term of the polynomial has to be 1.");
        if (seed == 0 || std::bit_width(seed) > this->m)
        {
            std::stringstream message;
            message << "the seed has to be non-zero, of at most " << this->m << " bits (the degree of the polynomial).";
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
        }
    }

    unsigned get_degree() const { return this->m; }

    void reset() { this->state = this->seed; }

    //! Returns s[k] and moves to s[k + 1].
    inline uint8_t next()
    {
        const uint64_t out = this->state & 1;
        const uint64_t fb = std::popcount(this->state & this->taps) & 1;
        this->state = (this->state >> 1) | (fb << (this->m - 1));
        return uint8_t(out);
    }

    //! The next n bits, written in `out` (or added to it, mod 2, if `add`).
    void generate(uint8_t* out, const size_t n, const bool add)
    {
        // The highest tap t of the recurrence being below m, its next d = m - t bits depend
        // only on the state: they are computed together, sum of the state shifted by each tap,
        // s[k + m + j] = sum_i g_i s[k + i + j] for j < d (no bit-by-bit feedback).
        const unsigned d = this->m - (std::bit_width(this->taps) - 1);
        const uint64_t mask = (d == 64) ? ~uint64_t(0) : (uint64_t(1) << d) - 1;
        uint64_t st = this->state;
        size_t i = 0;
        while (i < n)
        {
            uint64_t blk = 0;
            for (uint64_t tp = this->taps; tp; tp &= tp - 1)
                blk ^= st >> std::countr_zero(tp);
            blk &= mask;
            const size_t k = std::min<size_t>(d, n - i);
            if (add)
                for (size_t j = 0; j < k; j++)
                    out[i + j] ^= uint8_t((st >> j) & 1);
            else
                for (size_t j = 0; j < k; j++)
                    out[i + j] = uint8_t((st >> j) & 1);
            st = (st >> k) | ((blk & ((k == 64) ? ~uint64_t(0) : (uint64_t(1) << k) - 1)) << (this->m - k));
            i += k;
        }
        this->state = st;
    }
};

/*!
 * \class Bit_sequence
 * Sum (mod 2) of the sequences of one or more LFSR, from bit `skip` on: one LFSR gives an
 * m-sequence, two give a Gold sequence.
 */
class Bit_sequence
{
  protected:
    std::vector<Lfsr> regs;
    size_t skip;

  public:
    Bit_sequence(const std::vector<uint64_t>& polynomials, const std::vector<uint64_t>& seeds, const size_t skip)
      : skip(skip)
    {
        if (polynomials.empty() || polynomials.size() != seeds.size())
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "give as many seeds as polynomials, at least one.");
        for (size_t i = 0; i < polynomials.size(); i++)
            this->regs.emplace_back(polynomials[i], seeds[i]);
        this->reset();
    }

    size_t get_skip() const { return this->skip; }

    void reset()
    {
        for (auto& r : this->regs)
            r.reset();
        for (size_t k = 0; k < this->skip; k++)
            this->next();
    }

    inline uint8_t next()
    {
        uint8_t b = 0;
        for (auto& r : this->regs)
            b ^= r.next();
        return b;
    }

    void generate(uint8_t* out, const size_t n)
    {
        for (size_t r = 0; r < this->regs.size(); r++)
            this->regs[r].generate(out, n, r > 0);
    }
};

} // namespace r4dio

#endif // R4DIO_KERNEL_LFSR_HPP_
