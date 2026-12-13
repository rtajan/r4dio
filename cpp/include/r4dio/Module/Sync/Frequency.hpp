/*!
 * \file
 * \brief Carrier recovery: coarse frequency (M-th power), frequency and phase on pilots, M-PSK phase loop.
 */
#ifndef R4DIO_FREQUENCY_HPP_
#define R4DIO_FREQUENCY_HPP_

#include <algorithm>
#include <atomic>
#include <memory>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <vector>

#include "r4dio/Kernel/complex.hpp"
#include "r4dio/Kernel/fft.hpp"
#include "r4dio/Module/Block/Block.hpp"
#include "r4dio/Module/Mixing/Mixer.hpp"

namespace r4dio
{

namespace detail
{
//! Phase wrapped in [-pi, pi).
inline double
wrap(const double p)
{
    constexpr double two_pi = 2 * std::numbers::pi;
    return p - two_pi * std::floor((p + std::numbers::pi) / two_pi);
}

//! Gains (Kp, Ki) of a second order loop from the normalized bandwidth, the damping and the detector gain.
inline std::pair<double, double>
loop_gains(const double bandwidth, const double damping, const double detector_gain)
{
    const double th = bandwidth / (damping + 0.25 / damping);
    const double d = (1 + 2 * damping * th + th * th) * detector_gain;
    return { 4 * damping * th / d, 4 * th * th / d };
}
} // namespace detail

/*!
 * \class Freq_power
 * Coarse frequency of an M-PSK signal: the M-th power removes the modulation, the peak of
 * its FFT (n_fft points, zero-padded, parabolic interpolation) gives M nu. The estimate is
 * smoothed across frames, nu <- (1 - alpha) nu + alpha nu_frame (the first frame sets it),
 * then the signal is shifted by -nu with a continuous phase. |nu| < 1 / (2 M). Task
 * `correct`, sockets `in`, `out` (IQ) and `nu` (estimate, cycles per sample). Not replicable.
 */
template<typename R>
class Freq_power
  : public Block<R, true, true>
  , public spu::tools::Interface_reset
{
  protected:
    const size_t M, n_fft;
    const double alpha;
    kernel::FFT<R> fft;
    std::vector<std::complex<R>> work;
    double nu = 0;
    bool first = true;
    Phasor phasor;

  public:
    Freq_power(const size_t n, const size_t M, const size_t n_fft, const double alpha)
      : Block<R, true, true>("Freq_power", "correct", n, n, { "nu" })
      , M(M)
      , n_fft(n_fft)
      , alpha(alpha)
      , fft(n_fft)
      , work(n_fft)
      , phasor(0)
    {
        if (M == 0 || n_fft < n || !(alpha > 0 && alpha <= 1))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "'M' > 0, 'n_fft' >= n and 'alpha' in (0, 1] are required.");
    }

    Freq_power(const Freq_power&) = default;
    virtual ~Freq_power() = default;

    Freq_power* clone() const override
    {
        auto m = new Freq_power(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_M() const { return this->M; }
    size_t get_n_fft() const { return this->n_fft; }
    double get_alpha() const { return this->alpha; }
    double get_nu() const { return this->nu; }
    void reset() override
    {
        this->nu = 0;
        this->first = true;
        this->phasor.reset();
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        std::fill(this->work.begin(), this->work.end(), std::complex<R>(0));
        for (size_t i = 0; i < this->n_in; i++)
        {
            std::complex<R> z = kernel::load<true>(in, i), p = 1;
            for (size_t m = 0; m < this->M; m++)
                p *= z;
            this->work[i] = p;
        }
        this->fft.c2c(this->work.data(), true, R(1));
        size_t k = 0;
        R best = -1;
        for (size_t i = 0; i < this->n_fft; i++)
            if (std::norm(this->work[i]) > best)
            {
                best = std::norm(this->work[i]);
                k = i;
            }
        const double a = std::abs(this->work[(k + this->n_fft - 1) % this->n_fft]);
        const double b = std::abs(this->work[k]);
        const double c = std::abs(this->work[(k + 1) % this->n_fft]);
        const double den = a - 2 * b + c;
        const double delta = den != 0 ? 0.5 * (a - c) / den : 0;
        double f = (double(k) + delta) / double(this->n_fft);
        f -= std::floor(f + 0.5); // in [-1/2, 1/2)
        const double nu_frame = f / double(this->M);
        this->nu = this->first ? nu_frame : this->nu + this->alpha * (nu_frame - this->nu);
        this->first = false;
        this->phasor.set_nu(-this->nu);
        this->phasor.run(this->n_in,
                         [in, out](const size_t i, const std::complex<double>& z)
                         { kernel::store<true>(out, i, kernel::load<true>(in, i) * std::complex<R>(z)); });
        this->aux[0][0] = R(this->nu);
    }
};

/*!
 * \class Pilots
 * Frequency and phase from blocks of known symbols at known positions of each (aligned)
 * frame: the same pilots repeated, or fields of their own (a preamble, pilots, a postamble).
 * For each block b of symbols p_b at position q_b, z_b[k] = x[q_b + k] conj(p_b[k]) removes
 * the modulation. The frequency comes from one of these data-aided estimators:
 * - LR (Luise and Reggiannini): with the autocorrelations R(m), mean over the blocks of
 *   z_b[k] conj(z_b[k - m]), m = 1..n_lags, nu = arg(sum_m R(m)) / (pi (n_lags + 1));
 *   |nu| < 1 / (n_lags + 1).
 * - MM (Mengali and Morelli): nu = 1 / (2 pi) sum_m w(m) arg(R(m) conj(R(m - 1))), with
 *   R(0) = 1 and the weights w(m) of the paper (for the length of the longest block); |nu| < 1/2.
 * - RB (Rife and Boorstyn): the peak of |FFT|^2 of the pilots in place (zeros elsewhere),
 *   on n_fft points, refined by Newton steps on the periodogram; |nu| < 1/2 if the pilots
 *   are contiguous.
 * - PHASE: no frequency (nu = 0), only the phase.
 * - FINE: the phase turned from the first block to the last, c_b = sum_k z_b[k]:
 *   nu = arg(c_last conj(c_first)) / (2 pi D), D the distance between their centres; far
 *   apart, the most accurate, for |nu| < 1 / (2 D).
 * The estimate is smoothed across frames by `alpha`. The phase at the start of the frame is
 * then phi = arg(sum_b sum_k z_b[k] e^{-2j pi nu (q_b + k)}), and the output is
 * x[n] e^{-j (2 pi nu n + phi)}. Task `correct`, sockets `in`, `out`, `nu`, `phase`.
 * Not replicable (smoothing).
 */
template<typename R>
class Pilots
  : public Block<R, true, true>
  , public spu::tools::Interface_reset
{
  public:
    enum class Method : int
    {
        LR = 0,
        MM = 1,
        RB = 2,
        PHASE = 3,
        FINE = 4
    };

  protected:
    std::vector<std::vector<std::complex<R>>> blocks; // the symbols of each block
    const std::vector<size_t> positions;
    const size_t n_lags;
    const double alpha;
    const Method method;
    const size_t q0, n_fft; // RB: first pilot, FFT size
    std::vector<double> w;  // MM: weights
    std::vector<size_t> n_pairs; // LR, MM: number of products of each lag
    std::shared_ptr<kernel::FFT<R>> fft;
    std::vector<std::complex<R>> work;
    std::vector<std::vector<std::complex<double>>> z; // pilots without their modulation, per frame
    double nu = 0;
    bool first = true;

  public:
    //! The same pilots at each position.
    Pilots(const size_t n, const std::vector<std::complex<R>>& pilots, const std::vector<size_t>& positions,
           const size_t n_lags, const double alpha, const int method = 0, const size_t n_fft = 0)
      : Pilots(n, std::vector<std::vector<std::complex<R>>>(positions.size(), pilots), positions, n_lags, alpha,
               method, n_fft)
    {
    }

    //! Blocks of their own symbols, one per position.
    Pilots(const size_t n, const std::vector<std::vector<std::complex<R>>>& blocks, const std::vector<size_t>& positions,
           const size_t n_lags, const double alpha, const int method, const size_t n_fft)
      : Block<R, true, true>("Pilots", "correct", n, n, { "nu", "phase" })
      , blocks(blocks)
      , positions(positions)
      , n_lags(n_lags)
      , alpha(alpha)
      , method(Method(method))
      , q0(positions.empty() ? 0 : *std::min_element(positions.begin(), positions.end()))
      , n_fft(n_fft)
    {
        auto fail = [](const char* msg) { throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, msg); };
        if (method < 0 || method > 4) fail("'method' has to be 0 (LR), 1 (MM), 2 (RB), 3 (PHASE) or 4 (FINE).");
        if (blocks.empty() || blocks.size() != positions.size()) fail("one position per block, at least one block.");
        size_t span = 0, longest = 0;
        for (size_t b = 0; b < blocks.size(); b++)
        {
            if (blocks[b].empty()) fail("a block of pilots is empty.");
            if (positions[b] + blocks[b].size() > n) fail("a pilot block ends after the frame.");
            span = std::max(span, positions[b] + blocks[b].size() - this->q0);
            longest = std::max(longest, blocks[b].size());
        }
        if (!(alpha > 0 && alpha <= 1)) fail("'alpha' has to be in (0, 1].");
        if (this->method == Method::LR || this->method == Method::MM)
        {
            if (n_lags == 0 || n_lags >= longest)
                fail("0 < 'n_lags' < number of pilots (of the longest block) is required.");
            for (size_t m = 1; m <= n_lags; m++)
            {
                size_t c = 0;
                for (const auto& bk : blocks)
                    c += bk.size() > m ? bk.size() - m : 0;
                this->n_pairs.push_back(c);
            }
        }
        if (this->method == Method::FINE && blocks.size() < 2) fail("FINE needs two blocks at least.");
        for (const auto& bk : blocks)
            this->z.emplace_back(bk.size());
        if (this->method == Method::MM)
        {
            const double L = double(longest), N = double(n_lags);
            for (size_t m = 1; m <= n_lags; m++)
                this->w.push_back(3 * ((L - m) * (L - m + 1) - N * (L - N)) / (N * (4 * N * N - 6 * N * L + 3 * L * L - 1)));
        }
        if (this->method == Method::RB)
        {
            if (n_fft < span) fail("'n_fft' has to cover the pilots, from the first to the last.");
            this->fft = std::make_shared<kernel::FFT<R>>(n_fft);
            this->work.resize(n_fft);
        }
    }

    Pilots(const Pilots&) = default;
    virtual ~Pilots() = default;

    Pilots* clone() const override
    {
        auto m = new Pilots(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_lags() const { return this->n_lags; }
    double get_alpha() const { return this->alpha; }
    int get_method() const { return int(this->method); }
    size_t get_n_fft() const { return this->n_fft; }
    double get_nu() const { return this->nu; }
    const std::vector<size_t>& get_positions() const { return this->positions; }
    const std::vector<std::complex<R>>& get_pilots() const { return this->blocks[0]; }
    const std::vector<std::vector<std::complex<R>>>& get_blocks() const { return this->blocks; }
    void reset() override
    {
        this->nu = 0;
        this->first = true;
    }

  protected:
    //! Peak of |FFT|^2 of the pilots in place, with a parabolic interpolation.
    double rife_boorstyn(const std::vector<std::vector<std::complex<double>>>& z)
    {
        std::fill(this->work.begin(), this->work.end(), std::complex<R>(0));
        for (size_t b = 0; b < this->positions.size(); b++)
            for (size_t k = 0; k < z[b].size(); k++)
                this->work[this->positions[b] - this->q0 + k] += std::complex<R>(z[b][k]);
        this->fft->c2c(this->work.data(), true, R(1));
        size_t k = 0;
        R best = -1;
        for (size_t i = 0; i < this->n_fft; i++)
            if (std::norm(this->work[i]) > best)
            {
                best = std::norm(this->work[i]);
                k = i;
            }
        // the peak of the periodogram gives the frequency to a bin; a few Newton steps on
        // A(f) = |S(f)|^2, S(f) = sum_t z[t] e^{-2j pi f t}, give its maximum (the ML estimate)
        const double a = std::abs(this->work[(k + this->n_fft - 1) % this->n_fft]);
        const double b = std::abs(this->work[k]);
        const double c = std::abs(this->work[(k + 1) % this->n_fft]);
        const double den = a - 2 * b + c;
        const double f0 = (double(k) + (den != 0 ? 0.5 * (a - c) / den : 0)) / double(this->n_fft);
        const double step_max = 1.0 / double(this->n_fft);
        double f = f0; // parabolic interpolation, then Newton
        constexpr double two_pi = 2 * std::numbers::pi;
        for (int it = 0; it < 4; it++)
        {
            std::complex<double> S = 0, S1 = 0, S2 = 0;
            for (size_t b = 0; b < this->positions.size(); b++)
                for (size_t i = 0; i < z[b].size(); i++)
                {
                    const double t = double(this->positions[b] - this->q0 + i);
                    const auto v = z[b][i] * std::polar(1.0, -two_pi * f * t);
                    S += v;
                    S1 += std::complex<double>(0, -two_pi * t) * v;
                    S2 += -(two_pi * t) * (two_pi * t) * v;
                }
            const double d1 = 2 * std::real(S1 * std::conj(S));
            const double d2 = 2 * std::real(S2 * std::conj(S)) + 2 * std::norm(S1);
            if (!(d2 < 0)) break; // not at a maximum: keep the bin
            const double next = f - d1 / d2;
            if (std::abs(next - f0) > step_max) break; // left the peak: keep the last estimate
            f = next;
        }
        return f - std::floor(f + 0.5); // in [-1/2, 1/2)
    }

    void _process(const R* in, R* out, const size_t) override
    {
        using Cd = std::complex<double>;
        const size_t nb = this->positions.size();
        auto& z = this->z;
        for (size_t b = 0; b < nb; b++)
            for (size_t k = 0; k < this->blocks[b].size(); k++)
                z[b][k] = Cd(kernel::load<true>(in, this->positions[b] + k) * std::conj(this->blocks[b][k]));
        constexpr double two_pi = 2 * std::numbers::pi;
        double nu_frame = 0;
        if (this->method == Method::RB)
            nu_frame = this->rife_boorstyn(z);
        else if (this->method == Method::FINE)
        {
            // first and last blocks, in the order of the positions
            size_t bf = 0, bl = 0;
            for (size_t b = 0; b < nb; b++)
            {
                if (this->positions[b] < this->positions[bf]) bf = b;
                if (this->positions[b] > this->positions[bl]) bl = b;
            }
            Cd cf = 0, cl = 0;
            for (const auto& v : z[bf])
                cf += v;
            for (const auto& v : z[bl])
                cl += v;
            const double dist = (double(this->positions[bl]) + 0.5 * double(z[bl].size() - 1)) -
                                (double(this->positions[bf]) + 0.5 * double(z[bf].size() - 1));
            nu_frame = dist > 0 ? std::arg(cl * std::conj(cf)) / (two_pi * dist) : 0;
        }
        else if (this->method != Method::PHASE)
        {
            std::vector<Cd> r(this->n_lags + 1, Cd(1));
            for (size_t m = 1; m <= this->n_lags; m++)
            {
                Cd acc = 0;
                for (const auto& zb : z)
                    for (size_t k = m; k < zb.size(); k++)
                        acc += zb[k] * std::conj(zb[k - m]);
                r[m] = acc / double(this->n_pairs[m - 1]);
            }
            if (this->method == Method::LR)
            {
                Cd acc = 0;
                for (size_t m = 1; m <= this->n_lags; m++)
                    acc += r[m];
                nu_frame = std::arg(acc) / (std::numbers::pi * double(this->n_lags + 1));
            }
            else
            {
                for (size_t m = 1; m <= this->n_lags; m++)
                    nu_frame += this->w[m - 1] * std::arg(r[m] * std::conj(r[m - 1]));
                nu_frame /= two_pi;
            }
        }
        this->nu = this->first ? nu_frame : this->nu + this->alpha * (nu_frame - this->nu);
        this->first = false;
        Cd s = 0;
        for (size_t b = 0; b < nb; b++)
            for (size_t k = 0; k < z[b].size(); k++)
                s += z[b][k] * std::polar(1.0, -two_pi * this->nu * double(this->positions[b] + k));
        const double phi = std::arg(s);
        Cd rot = std::polar(1.0, -phi);
        const Cd step = std::polar(1.0, -two_pi * this->nu);
        for (size_t i = 0; i < this->n_in; i++)
        {
            kernel::store<true>(out, i, kernel::load<true>(in, i) * std::complex<R>(rot));
            rot *= step;
        }
        this->aux[0][0] = R(this->nu);
        this->aux[1][0] = R(phi);
    }
};

/*!
 * \class Costas
 * Decision-directed phase loop for an M-PSK signal of points e^{j (offset + 2 pi k / M)}
 * (M = 2: Costas loop; M = 1: the PLL of a carrier or of a tone), sample by sample: y = x e^{-j theta}, e = arg(y^M e^{-j M offset}) / M, theta <- theta + Kp e + omega, omega <- omega + Ki e.
 * Follows a residual frequency omega / (2 pi), from nu0. The phase is known modulo 2 pi / M. Task
 * `track`, sockets `in` and `out`. Not replicable (loop state).
 */
template<typename R>
class Costas
  : public Block<R, true, true>
  , public spu::tools::Interface_reset
{
  protected:
    const size_t M;
    const double bandwidth, damping, offset, nu0;
    std::complex<double> derot; // e^{-j M offset}
    double kp, ki, theta = 0, omega = 0;

  public:
    //! `nu0`: initial frequency of the loop, in cycles per sample (a tone at a known frequency).
    Costas(const size_t n, const size_t M, const double bandwidth, const double damping, const double offset,
           const double nu0 = 0)
      : Block<R, true, true>("Costas", "track", n, n)
      , M(M)
      , bandwidth(bandwidth)
      , damping(damping)
      , offset(offset)
      , nu0(nu0)
      , derot(std::polar(1.0, -double(M) * offset))
      , omega(2 * std::numbers::pi * nu0)
    {
        if (M == 0 || !(bandwidth > 0 && bandwidth < 1) || !(damping > 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "'M' > 0, 'bandwidth' in (0, 1) and 'damping' > 0 are required.");
        std::tie(this->kp, this->ki) = detail::loop_gains(bandwidth, damping, 1.0);
    }

    virtual ~Costas() = default;

    Costas* clone() const override
    {
        auto m = new Costas(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_M() const { return this->M; }
    double get_bandwidth() const { return this->bandwidth; }
    double get_damping() const { return this->damping; }
    double get_offset() const { return this->offset; }
    double get_phase() const { return this->theta; }
    double get_nu() const { return this->omega / (2 * std::numbers::pi); }
    double get_nu0() const { return this->nu0; }
    void reset() override
    {
        this->theta = 0;
        this->omega = 2 * std::numbers::pi * this->nu0;
    }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        for (size_t i = 0; i < this->n_in; i++)
        {
            const std::complex<double> y = std::complex<double>(kernel::load<true>(in, i)) * std::polar(1.0, -this->theta);
            kernel::store<true>(out, i, std::complex<R>(y));
            std::complex<double> p = this->derot;
            for (size_t m = 0; m < this->M; m++)
                p *= y;
            const double e = std::abs(p) > 0 ? std::arg(p) / double(this->M) : 0;
            this->omega += this->ki * e;
            this->theta = detail::wrap(this->theta + this->kp * e + this->omega);
        }
    }
};

} // namespace r4dio

#endif // R4DIO_FREQUENCY_HPP_
