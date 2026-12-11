/*!
 * \file
 * \brief Test channel (gain, phase, frequency offset, phase noise, additive white Gaussian
 * noise) and estimation of the signal-to-noise ratio (M2M4).
 */
#ifndef R4DIO_CHANNEL_HPP_
#define R4DIO_CHANNEL_HPP_

#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <random>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Module/Block/Block.hpp"
#include "r4dio/Module/Mixing/Mixer.hpp"
#include "r4dio/Tools/Live_value.hpp"

namespace r4dio
{

/*!
 * \class Channel
 * out[t] = gain exp(j (phase + 2 pi nu t + phi[t])) in[t] + w[t] for an IQ signal, where
 * phi is a Wiener phase noise (phi[t] = phi[t-1] + N(0, phase_noise^2), in radians) and w a
 * complex white Gaussian noise of power `noise` (noise/2 per component). For a real signal:
 * out[t] = gain in[t] + w[t], w of power `noise`. The frequency, the phase and the noise are
 * continuous across frames. `noise`, `nu` and `gain` can be changed while running (from the
 * next frame). Not replicable (state, random generator). Task `apply`, sockets `in`, `out`.
 */
template<typename R, bool IQ>
class Channel
  : public Block<R, IQ, IQ>
  , public spu::tools::Interface_reset
{
  protected:
    Live_value<R> noise, gain;
    const R phase, phase_noise;
    const uint64_t seed;
    Phasor phasor;
    double phi = 0; // phase noise, radians
    std::mt19937_64 gen;

    static R check(const R v, const char* name)
    {
        if (!(v >= 0))
        {
            std::string msg = std::string("'") + name + "' has to be positive or null.";
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, msg.c_str());
        }
        return v;
    }

  public:
    Channel(const size_t n, const R noise, const R gain, const double nu, const R phase, const R phase_noise,
            const uint64_t seed)
      : Block<R, IQ, IQ>("Channel", "apply", n, n)
      , noise(check(noise, "noise"))
      , gain(gain)
      , phase(phase)
      , phase_noise(check(phase_noise, "phase_noise"))
      , seed(seed)
      , phasor(nu)
      , gen(seed)
    {
        if (!IQ && (nu != 0 || phase != 0 || phase_noise != 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "a frequency, a phase or a phase noise needs an IQ signal.");
    }

    virtual ~Channel() = default;

    Channel* clone() const override
    {
        auto m = new Channel(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_noise() const { return this->noise.load(); }
    void set_noise(const R v) { this->noise.store(check(v, "noise")); }
    R get_gain() const { return this->gain.load(); }
    void set_gain(const R v) { this->gain.store(v); }
    double get_nu() const { return this->phasor.get_nu(); }
    void set_nu(const double v) { this->phasor.set_nu(v); }
    R get_phase() const { return this->phase; }
    R get_phase_noise() const { return this->phase_noise; }
    uint64_t get_seed() const { return this->seed; }

    //! Back to the first frame: phase, phase noise and random generator restart.
    void reset() override
    {
        this->phasor.reset();
        this->phi = 0;
        this->gen.seed(this->seed);
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const R g = this->gain.load();
        const R p = this->noise.load();
        std::normal_distribution<double> w(0.0, std::sqrt(double(p) / (IQ ? 2.0 : 1.0)));
        if constexpr (IQ)
        {
            std::normal_distribution<double> dphi(0.0, double(this->phase_noise));
            const std::complex<double> c = std::polar(double(g), double(this->phase));
            this->phasor.run(this->n_in,
                             [&](const size_t i, const std::complex<double>& z)
                             {
                                 std::complex<double> r = c * z;
                                 if (this->phase_noise > 0)
                                 {
                                     this->phi += dphi(this->gen);
                                     r *= std::polar(1.0, this->phi);
                                 }
                                 std::complex<double> y = r * std::complex<double>(kernel::load<IQ>(in, i));
                                 if (p > 0) y += std::complex<double>(w(this->gen), w(this->gen));
                                 kernel::store<IQ>(out, i, std::complex<R>(y));
                             });
        }
        else
        {
            for (size_t i = 0; i < this->n_in; i++)
                out[i] = R(double(g) * in[i] + (p > 0 ? w(this->gen) : 0.0));
        }
    }
};

/*!
 * \class SNR_M2M4
 * Estimates the signal-to-noise ratio of a constant-modulus signal (M-PSK symbols) in
 * complex Gaussian noise from its moments M2 = E|x|^2 and M4 = E|x|^4:
 * S = sqrt(2 M2^2 - M4), N = M2 - S. The moments are smoothed across frames,
 * M <- (1 - alpha) M + alpha M_frame (alpha = 1: each frame alone). The samples go
 * through unchanged. Auxiliary outputs: `snr` (S/N in dB), `signal` (S), `noise` (N).
 * Not replicable (memory). Task `estimate`, sockets `in`, `out`.
 */
template<typename R>
class SNR_M2M4
  : public Block<R, true, true>
  , public spu::tools::Interface_reset
{
  protected:
    const R alpha;
    double m2 = 0, m4 = 0;
    bool first = true;

  public:
    SNR_M2M4(const size_t n, const R alpha)
      : Block<R, true, true>("SNR_M2M4", "estimate", n, n, { "snr", "signal", "noise" })
      , alpha(alpha)
    {
        if (!(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'alpha' has to be in (0, 1].");
    }

    virtual ~SNR_M2M4() = default;

    SNR_M2M4* clone() const override
    {
        auto m = new SNR_M2M4(*this);
        m->deep_copy(*this);
        return m;
    }

    R get_alpha() const { return this->alpha; }
    double get_signal() const { return std::sqrt(std::max(0.0, 2 * this->m2 * this->m2 - this->m4)); }
    double get_noise() const { return std::max(0.0, this->m2 - this->get_signal()); }
    double get_snr() const
    {
        const double s = this->get_signal(), w = this->get_noise();
        if (w <= 0) return s > 0 ? 300.0 : 0.0; // no noise measured: saturated
        if (s <= 0) return -300.0;
        return 10 * std::log10(s / w);
    }
    void reset() override
    {
        this->m2 = this->m4 = 0;
        this->first = true;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        double a2 = 0, a4 = 0;
        for (size_t i = 0; i < this->n_in; i++)
        {
            const double e = std::norm(std::complex<double>(kernel::load<true>(in, i)));
            a2 += e;
            a4 += e * e;
        }
        a2 /= double(this->n_in);
        a4 /= double(this->n_in);
        const double a = this->first ? 1.0 : double(this->alpha);
        this->m2 += a * (a2 - this->m2);
        this->m4 += a * (a4 - this->m4);
        this->first = false;
        std::copy(in, in + 2 * this->n_in, out);
        this->aux[0][0] = R(this->get_snr());
        this->aux[1][0] = R(this->get_signal());
        this->aux[2][0] = R(this->get_noise());
    }
};

} // namespace r4dio

#endif // R4DIO_CHANNEL_HPP_
