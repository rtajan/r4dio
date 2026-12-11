/*!
 * \file
 * \brief Simulated radio: a tone in noise at reception, a counter at transmission.
 */
#ifndef R4DIO_RADIO_DRIVER_SIM_HPP_
#define R4DIO_RADIO_DRIVER_SIM_HPP_

#include <chrono>
#include <numbers>
#include <random>
#include <thread>

#include "r4dio/Radio/Driver.hpp"

namespace r4dio
{
namespace radio
{

/*!
 * \class Driver_sim
 * Reception: a tone at the absolute frequency `tone_freq` (Hz), amplitude 10^(gain/20) * 0.1,
 * frequency modulated (when `fm_dev` > 0) by a sine of frequency `fm_freq` with the deviation
 * `fm_dev` (Hz),
 * plus complex Gaussian noise of power `noise`: the tone moves when the center frequency
 * changes, its level when the gain changes. With `realtime`, recv waits for the time the
 * samples take at the sampling rate. Every `overflow_every` calls of recv (0: never), it
 * reports an overflow and skips as many samples as it returns. Transmission: counts the
 * samples and keeps their energy.
 */
template<typename R>
class Driver_sim : public Driver<R>
{
    Settings s;
    const double tone_freq, noise, fm_dev, fm_freq;
    const bool realtime;
    const size_t overflow_every;
    std::mt19937_64 rng;
    std::normal_distribution<double> gauss;
    uint64_t n_rx = 0, n_calls = 0;
    double phase = 0;     // cycles
    double fm_phase = 0;  // cycles of the modulating sine
    bool started = false;
    std::chrono::steady_clock::time_point t0;

  public:
    uint64_t n_tx = 0;
    double tx_energy = 0;

    Driver_sim(const double tone_freq,
               const double noise,
               const bool realtime,
               const size_t overflow_every,
               const uint64_t seed,
               const double fm_dev = 0,
               const double fm_freq = 1e3)
      : tone_freq(tone_freq)
      , noise(noise)
      , fm_dev(fm_dev)
      , fm_freq(fm_freq)
      , realtime(realtime)
      , overflow_every(overflow_every)
      , rng(seed)
      , gauss(0.0, 1.0)
    {
        s.freq = 0;
        s.rate = 1e6;
        s.gain = 0;
        s.bandwidth = 1e6;
        s.antenna = "RX";
        s.agc = 0;
    }

    void apply(const Settings& o) override { this->s.merge(o); }
    Settings current() const override { return this->s; }
    void start() override
    {
        this->started = true;
        this->t0 = std::chrono::steady_clock::now();
    }
    void stop() override { this->started = false; }
    std::string name() const override { return "sim"; }

    size_t recv(std::complex<R>* buf, size_t n, double timeout, Rx_status& st) override
    {
        if (!this->started) this->start();
        this->n_calls++;
        if (this->realtime)
        {
            const double due = double(this->n_rx + n) / this->s.rate;
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - this->t0).count();
            if (due - now > timeout)
            {
                std::this_thread::sleep_for(std::chrono::duration<double>(timeout));
                return 0;
            }
            if (due > now) std::this_thread::sleep_for(std::chrono::duration<double>(due - now));
        }
        if (this->overflow_every && this->n_calls % this->overflow_every == 0)
        {
            st.overflows++;
            this->advance(n); // the samples of this block were lost
        }
        st.time = double(this->n_rx) / this->s.rate;
        const double a = 0.1 * std::pow(10.0, this->s.gain / 20);
        const double nu = (this->tone_freq - this->s.freq) / this->s.rate;
        const double sd = std::sqrt(this->noise / 2);
        constexpr double two_pi = 2 * std::numbers::pi;
        for (size_t i = 0; i < n; i++)
        {
            const std::complex<double> v = a * std::polar(1.0, two_pi * this->phase)
                                           + std::complex<double>(sd * this->gauss(this->rng), sd * this->gauss(this->rng));
            buf[i] = std::complex<R>(v);
            this->step(nu);
        }
        this->n_rx += n;
        return n;
    }

    size_t send(const std::complex<R>* buf, size_t n, double) override
    {
        for (size_t i = 0; i < n; i++)
            this->tx_energy += std::norm(std::complex<double>(buf[i]));
        this->n_tx += n;
        return n;
    }

  private:
    void step(const double nu)
    {
        double inc = nu;
        if (this->fm_dev > 0)
        {
            inc += this->fm_dev / this->s.rate * std::cos(2 * std::numbers::pi * this->fm_phase);
            this->fm_phase += this->fm_freq / this->s.rate;
            this->fm_phase -= std::floor(this->fm_phase);
        }
        this->phase += inc;
        this->phase -= std::floor(this->phase);
    }

    void advance(const size_t n)
    {
        const double nu = (this->tone_freq - this->s.freq) / this->s.rate;
        for (size_t i = 0; i < n; i++)
            this->step(nu);
        this->n_rx += n;
    }
};

} // namespace radio
} // namespace r4dio

#endif // R4DIO_RADIO_DRIVER_SIM_HPP_
