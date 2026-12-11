/*!
 * \file
 * \brief Channel estimation on pilots and equalization, for a grid of OFDM symbols.
 */
#ifndef R4DIO_MODULE_OFDM_CHANNEL_HPP_
#define R4DIO_MODULE_OFDM_CHANNEL_HPP_

#include <algorithm>
#include <complex>
#include <sstream>
#include <vector>

#include "r4dio/Module/Block/Block.hpp"
#include "r4dio/Tools/Live_value.hpp"

namespace r4dio
{

/*!
 * \class Channel_est
 *
 * A frame is a grid of M OFDM symbols of K subcarriers (value m K + k). The pilots are known
 * values at given positions of the grid. Least squares at each pilot, H = y / p; then, in each
 * symbol that has pilots, linear interpolation over the subcarriers (by their frequency
 * `freqs[k]`, constant beyond the first and last pilots), after removing the mean phase
 * slope of the pilots (a delay, e.g. a timing error, put back after the interpolation); then, for each subcarrier, linear
 * interpolation over the symbols that have pilots (constant before the first and after the
 * last). Output: H for the whole grid. Task `estimate`. No memory: replicable.
 */
template<typename R>
class Channel_est : public Block<R, true, true>
{
  protected:
    const size_t K, M;
    const std::vector<size_t> positions;
    const std::vector<std::complex<R>> pilots;
    const std::vector<double> freqs;
    std::vector<std::vector<std::pair<size_t, std::complex<R>>>> by_symbol; // (k, pilot) of each symbol
    std::vector<size_t> pilot_symbols;
    std::vector<std::complex<double>> hs;                                   // estimate of the grid

  public:
    Channel_est(const size_t K,
                const size_t M,
                const std::vector<size_t>& positions,
                const std::vector<std::complex<R>>& pilots,
                const std::vector<double>& freqs)
      : Block<R, true, true>("Channel_est", "estimate", std::max<size_t>(K * M, 1), std::max<size_t>(K * M, 1))
      , K(K)
      , M(M)
      , positions(positions)
      , pilots(pilots)
      , freqs(freqs)
      , by_symbol(M)
      , hs(K * M)
    {
        std::stringstream message;
        if (K == 0 || M == 0)
            message << "'K' and 'M' have to be greater than 0.";
        else if (positions.empty() || positions.size() != pilots.size())
            message << "one pilot value per position is needed, and at least one pilot.";
        else if (freqs.size() != K)
            message << "one frequency per subcarrier is needed.";
        if (!message.str().empty()) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
        std::vector<bool> seen(K * M, false);
        for (size_t i = 0; i < positions.size(); i++)
        {
            const auto p = positions[i];
            if (p >= K * M || seen[p] || pilots[i] == std::complex<R>(0))
                throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                                   "pilot positions are in the grid, each once, with non-null values.");
            seen[p] = true;
            this->by_symbol[p / K].push_back({ p % K, pilots[i] });
        }
        for (size_t m = 0; m < M; m++)
        {
            auto& v = this->by_symbol[m];
            std::sort(v.begin(), v.end(),
                      [this](const auto& a, const auto& b) { return this->freqs[a.first] < this->freqs[b.first]; });
            if (!v.empty()) this->pilot_symbols.push_back(m);
        }
        this->make_replicable();
    }

    Channel_est* clone() const override
    {
        auto m = new Channel_est(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n_carriers() const { return this->K; }
    size_t get_n_symbols() const { return this->M; }

  protected:
    void _process(const R* in, R* out, const size_t) override
    {
        const auto* y = reinterpret_cast<const std::complex<R>*>(in);
        auto* h = reinterpret_cast<std::complex<R>*>(out);
        const size_t K = this->K;
        // in frequency, in each symbol with pilots
        for (auto m : this->pilot_symbols)
        {
            const auto& v = this->by_symbol[m];
            std::vector<std::complex<double>> ls(v.size());
            std::vector<double> fp(v.size());
            for (size_t i = 0; i < v.size(); i++)
            {
                ls[i] = std::complex<double>(y[m * K + v[i].first]) / std::complex<double>(v[i].second);
                fp[i] = this->freqs[v[i].first];
            }
            // mean phase slope (radians per unit of frequency) between consecutive pilots
            double slope = 0;
            if (v.size() > 1)
            {
                std::complex<double> acc = 0;
                double span = 0;
                for (size_t i = 0; i + 1 < v.size(); i++)
                {
                    acc += ls[i + 1] * std::conj(ls[i]);
                    span += fp[i + 1] - fp[i];
                }
                slope = std::arg(acc) / (span / double(v.size() - 1));
                for (size_t i = 0; i < v.size(); i++)
                    ls[i] *= std::polar(1.0, -slope * fp[i]);
            }
            for (size_t k = 0; k < K; k++)
            {
                const double f = this->freqs[k];
                std::complex<double> e;
                if (f <= fp.front())
                    e = ls.front();
                else if (f >= fp.back())
                    e = ls.back();
                else
                {
                    const size_t j = std::upper_bound(fp.begin(), fp.end(), f) - fp.begin(); // fp[j-1] <= f < fp[j]
                    const double a = (f - fp[j - 1]) / (fp[j] - fp[j - 1]);
                    e = (1 - a) * ls[j - 1] + a * ls[j];
                }
                this->hs[m * K + k] = e * std::polar(1.0, slope * f);
            }
        }
        // in time, between the symbols with pilots
        const auto& ps = this->pilot_symbols;
        for (size_t m = 0, j = 0; m < this->M; m++)
        {
            while (j < ps.size() && ps[j] < m)
                j++; // ps[j] >= m
            if (j < ps.size() && ps[j] == m) continue;
            for (size_t k = 0; k < K; k++)
            {
                std::complex<double> e;
                if (j == 0)
                    e = this->hs[ps.front() * K + k];
                else if (j == ps.size())
                    e = this->hs[ps.back() * K + k];
                else
                {
                    const double a = double(m - ps[j - 1]) / double(ps[j] - ps[j - 1]);
                    e = (1 - a) * this->hs[ps[j - 1] * K + k] + a * this->hs[ps[j] * K + k];
                }
                this->hs[m * K + k] = e;
            }
        }
        for (size_t i = 0; i < K * this->M; i++)
            h[i] = std::complex<R>(this->hs[i]);
    }
};

/*!
 * \class Equalizer
 * out = in conj(h) / (|h|^2 + noise): MMSE for values of power 1 and a noise of power
 * `noise`; zero forcing (in / h) when noise = 0 (a null h gives 0). Task `equalize`, sockets
 * `in`, `h` and `out` (IQ, n values). Replicable.
 */
template<typename R>
class Equalizer : public spu::module::Stateful
{
  protected:
    const size_t n;
    Live_value<R> noise; // can be changed while the sequence runs

  public:
    Equalizer(const size_t n, const R noise)
      : spu::module::Stateful()
      , n(n)
      , noise(check(noise))
    {
        this->set_name("Equalizer");
        this->set_short_name("Equalizer");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be greater than 0.");
        auto& t = this->create_task("equalize");
        auto s_in = this->template create_socket_in<R>(t, "in", 2 * n);
        auto s_h = this->template create_socket_in<R>(t, "h", 2 * n);
        auto s_out = this->template create_socket_out<R>(t, "out", 2 * n);
        this->create_codelet(t,
                             [s_in, s_h, s_out](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Equalizer&>(m)._equalize(tsk[s_in].template get_dataptr<const R>(),
                                                                      tsk[s_h].template get_dataptr<const R>(),
                                                                      tsk[s_out].template get_dataptr<R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
    }

    Equalizer* clone() const override
    {
        auto m = new Equalizer(*this);
        m->deep_copy(*this);
        return m;
    }

    size_t get_n() const { return this->n; }
    R get_noise() const { return this->noise.load(); }
    void set_noise(const R noise) { this->noise.store(check(noise)); }

    static R check(const R noise)
    {
        if (!(noise >= 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'noise' has to be positive or null.");
        return noise;
    }

  protected:
    void _equalize(const R* in, const R* hh, R* out) const
    {
        const auto* y = reinterpret_cast<const std::complex<R>*>(in);
        const auto* h = reinterpret_cast<const std::complex<R>*>(hh);
        auto* x = reinterpret_cast<std::complex<R>*>(out);
        const R noise = this->noise.load(); // read once per frame
        for (size_t i = 0; i < this->n; i++)
        {
            const R d = std::norm(h[i]) + noise;
            x[i] = d > R(0) ? y[i] * std::conj(h[i]) / d : std::complex<R>(0);
        }
    }
};

} // namespace r4dio

#endif // R4DIO_MODULE_OFDM_CHANNEL_HPP_
