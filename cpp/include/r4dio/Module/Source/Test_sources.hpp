/*!
 * \file
 * \brief Test signals: white Gaussian noise and linear chirp.
 */
#ifndef R4DIO_TEST_SOURCES_HPP_
#define R4DIO_TEST_SOURCES_HPP_

#include <cmath>
#include <complex>
#include <numbers>
#include <random>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"
#include "r4dio/Tools/Live_value.hpp"

namespace r4dio
{

/*!
 * \class Noise
 * Source of white Gaussian noise of power `power` (E|x|^2; for an IQ signal, power / 2 on I
 * and on Q). The power is live (read once per frame). Not replicable (random generator).
 * Task `generate`, socket `out`.
 */
template<typename R, bool IQ>
class Noise
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  public:
    static constexpr bool iq_out = IQ;

  protected:
    const size_t n;
    Live_value<R> power;
    const uint64_t seed;
    std::mt19937_64 gen;

  public:
    Noise(const size_t n, const R power, const uint64_t seed)
      : spu::module::Stateful()
      , n(n)
      , power(power)
      , seed(seed)
      , gen(seed)
    {
        this->set_name("Noise");
        this->set_short_name("Noise");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be > 0.");
        if (!(power >= 0)) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'power' has to be >= 0.");
        auto& t = this->create_task("generate");
        auto s_out = this->template create_socket_out<R>(t, "out", n_reals<IQ>(n));
        this->create_codelet(t,
                             [s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Noise&>(m)._generate(tsk[s_out].template get_dataptr<R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(false);
    }

    virtual ~Noise() = default;

    Noise* clone() const override
    {
        auto m = new Noise(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_out() const { return this->n; }
    R get_power() const { return this->power.load(); }
    void set_power(const R p)
    {
        if (!(p >= 0)) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'power' has to be >= 0.");
        this->power.store(p);
    }
    uint64_t get_seed() const { return this->seed; }
    void reset() override { this->gen.seed(this->seed); }

  protected:
    void _generate(R* out)
    {
        std::normal_distribution<double> w(0.0, std::sqrt(double(this->power.load()) / (IQ ? 2.0 : 1.0)));
        for (size_t i = 0; i < n_reals<IQ>(this->n); i++)
            out[i] = R(w(this->gen));
    }
};

/*!
 * \class Chirp
 * Source of a linear chirp (IQ): the frequency goes from nu0 to nu1 (cycles per sample) over
 * `period` samples, then starts again at nu0; the phase is continuous, accumulated in double
 * precision. Not replicable. Task `generate`, socket `out`.
 */
template<typename R>
class Chirp
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  public:
    static constexpr bool iq_out = true;

  protected:
    const size_t n, period;
    const double nu0, nu1;
    const R amplitude;
    size_t k;     // position in the sweep
    double phase; // cycles, in [0, 1)

  public:
    Chirp(const size_t n, const double nu0, const double nu1, const size_t period, const R amplitude)
      : spu::module::Stateful()
      , n(n)
      , period(period)
      , nu0(nu0)
      , nu1(nu1)
      , amplitude(amplitude)
      , k(0)
      , phase(0)
    {
        this->set_name("Chirp");
        this->set_short_name("Chirp");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be > 0.");
        if (period == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'period' has to be > 0.");
        auto& t = this->create_task("generate");
        auto s_out = this->template create_socket_out<R>(t, "out", 2 * n);
        this->create_codelet(t,
                             [s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Chirp&>(m)._generate(tsk[s_out].template get_dataptr<R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(false);
    }

    virtual ~Chirp() = default;

    Chirp* clone() const override
    {
        auto m = new Chirp(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_out() const { return this->n; }
    size_t get_period() const { return this->period; }
    double get_nu0() const { return this->nu0; }
    double get_nu1() const { return this->nu1; }
    R get_amplitude() const { return this->amplitude; }
    void reset() override
    {
        this->k = 0;
        this->phase = 0;
    }

  protected:
    void _generate(R* out)
    {
        const double slope = (this->nu1 - this->nu0) / double(this->period);
        const double tau = 2 * std::numbers::pi;
        for (size_t i = 0; i < this->n; i++)
        {
            const double ph = tau * this->phase;
            kernel::store<true>(out, i, std::complex<R>(R(this->amplitude * std::cos(ph)), R(this->amplitude * std::sin(ph))));
            this->phase += this->nu0 + slope * double(this->k);
            this->phase -= std::floor(this->phase);
            if (++this->k == this->period) this->k = 0;
        }
    }
};

} // namespace r4dio

#endif // R4DIO_TEST_SOURCES_HPP_
