/*!
 * \file
 * \brief Numerically controlled oscillator (NCO) and frequency shift (mixer).
 */
#ifndef R4DIO_MIXER_HPP_
#define R4DIO_MIXER_HPP_

#include <atomic>
#include <cmath>
#include <complex>
#include <numbers>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Phasor
 * Phase accumulator in cycles (double), continuous across frames. The frequency nu, in
 * cycles per sample, is read at the start of each frame: it can be changed while running.
 * Within a frame, exp(2j pi phase) is updated by a complex multiplication in double
 * precision, and recomputed exactly at each frame.
 */
class Phasor
{
    std::atomic<double> nu;
    double phase = 0; // cycles, in [0, 1)

  public:
    explicit Phasor(const double nu) : nu(nu) {}
    Phasor(const Phasor& o) : nu(o.nu.load()), phase(o.phase) {}

    double get_nu() const { return this->nu.load(); }
    void set_nu(const double nu) { this->nu.store(nu); }
    double get_phase() const { return this->phase; }
    void reset() { this->phase = 0; }

    //! Calls f(i, exp(2j pi phase_i)) for i in [0, n), then advances the phase by n samples.
    template<class F>
    void run(const size_t n, F&& f)
    {
        const double nu = this->nu.load();
        constexpr double two_pi = 2 * std::numbers::pi;
        std::complex<double> z = std::polar(1.0, two_pi * this->phase);
        const std::complex<double> rot = std::polar(1.0, two_pi * nu);
        for (size_t i = 0; i < n; i++)
        {
            f(i, z);
            z *= rot;
        }
        this->phase = std::fmod(this->phase + std::fmod(nu, 1.0) * double(n), 1.0);
        if (this->phase < 0) this->phase += 1;
    }
};

/*!
 * \class Mixer
 * out[t] = in[t] exp(2j pi nu t): shifts the spectrum by nu cycles per sample (nu f_s Hz).
 * A real input gives an IQ output. Task `shift`, sockets `in` and `out`. Not replicable
 * (phase memory, decision D9).
 */
template<typename R, bool IQ_IN>
class Mixer
  : public Block<R, IQ_IN, true>
  , public spu::tools::Interface_reset
{
  protected:
    Phasor phasor;

  public:
    Mixer(const size_t n, const double nu)
      : Block<R, IQ_IN, true>("Mixer", "shift", n, n)
      , phasor(nu)
    {
    }

    virtual ~Mixer() = default;

    Mixer* clone() const override
    {
        auto m = new Mixer(*this);
        m->deep_copy(*this);
        return m;
    }

    double get_nu() const { return this->phasor.get_nu(); }
    void set_nu(const double nu) { this->phasor.set_nu(nu); }
    double get_phase() const { return this->phasor.get_phase(); }
    void reset() override { this->phasor.reset(); }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        this->phasor.run(this->n_in,
                         [in, out](const size_t i, const std::complex<double>& z)
                         { kernel::store<true>(out, i, kernel::load<IQ_IN>(in, i) * std::complex<R>(z)); });
    }
};

/*!
 * \class NCO
 * Source of a complex exponential: out[t] = amplitude exp(2j pi nu t). Task `generate`,
 * socket `out` (IQ). Not replicable (phase memory).
 */
template<typename R>
class NCO
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
  public:
    static constexpr bool iq_out = true;

  protected:
    const size_t n;
    const R amplitude;
    Phasor phasor;

  public:
    NCO(const size_t n, const double nu, const R amplitude)
      : spu::module::Stateful()
      , n(n)
      , amplitude(amplitude)
      , phasor(nu)
    {
        this->set_name("NCO");
        this->set_short_name("NCO");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be > 0.");
        auto& t = this->create_task("generate");
        auto s_out = this->template create_socket_out<R>(t, "out", 2 * n);
        this->create_codelet(t,
                             [s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<NCO&>(m)._generate(tsk[s_out].template get_dataptr<R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(false);
    }

    virtual ~NCO() = default;

    NCO* clone() const override
    {
        auto m = new NCO(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_out() const { return this->n; }
    R get_amplitude() const { return this->amplitude; }
    double get_nu() const { return this->phasor.get_nu(); }
    void set_nu(const double nu) { this->phasor.set_nu(nu); }
    double get_phase() const { return this->phasor.get_phase(); }
    void reset() override { this->phasor.reset(); }

  protected:
    void _generate(R* out)
    {
        const double a = this->amplitude;
        this->phasor.run(this->n,
                         [out, a](const size_t i, const std::complex<double>& z)
                         { kernel::store<true>(out, i, std::complex<R>(a * z)); });
    }
};

} // namespace r4dio

#endif // R4DIO_MIXER_HPP_
