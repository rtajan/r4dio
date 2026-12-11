/*!
 * \file
 * \brief Reception and transmission of IQ samples with a radio device.
 */
#ifndef R4DIO_MODULE_RADIO_HPP_
#define R4DIO_MODULE_RADIO_HPP_

#include <atomic>
#include <chrono>
#include <complex>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include <streampu.hpp>

#include "r4dio/Radio/make_driver.hpp"

namespace r4dio
{

/*!
 * \class Radio
 *
 * Common part of Radio_rx and Radio_tx: one stream of a device, n IQ samples per frame.
 * No thread of its own: the device is read or written by the thread that runs the task, so
 * a Pipeline stage holding the radio sets the pace. Settings changed while the task runs
 * (from Python, another thread) are posted to a mailbox and applied before the next frame.
 * `stop()` makes the module done: the current frame ends (completed with zeros at
 * reception) and `Sequence.exec()` or `Pipeline.exec()` returns.
 *
 * Not replicable, not clonable: it owns the device.
 */
template<typename R>
class Radio
  : public spu::module::Stateful
  , public spu::tools::Interface_is_done
  , public spu::tools::Interface_reset
{
    static_assert(std::is_floating_point<R>::value, "R4DIO processes float or double samples.");

  protected:
    const size_t n;
    const std::string device;
    const double timeout;
    std::unique_ptr<radio::Driver<R>> drv;
    mutable std::mutex mtx;
    radio::Settings pending, reported;
    std::atomic<bool> dirty{ false }, stopped{ false };
    const uint64_t max_frames;
    uint64_t n_done_frames = 0;
    bool started = false;

  public:
    Radio(const size_t n,
          const std::string& device,
          const radio::Settings& s,
          const double timeout,
          const uint64_t max_frames,
          const bool tx,
          const std::string& name)
      : spu::module::Stateful()
      , n(n)
      , device(device)
      , timeout(timeout)
      , drv(radio::make_driver<R>(device, tx))
      , max_frames(max_frames)
    {
        this->set_name(name);
        this->set_short_name(name);
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be greater than 0.");
        if (!(timeout > 0))
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'timeout' has to be positive.");
        this->drv->apply(s);
        this->reported = this->drv->current();
    }

    Radio(const Radio&) = delete;
    virtual ~Radio()
    {
        if (this->started) this->drv->stop();
    }

    Radio* clone() const override
    {
        throw spu::tools::unimplemented_error(__FILE__, __LINE__, __func__, "a radio module cannot be cloned.");
    }

    //! Posts settings, applied before the next frame (the fields that are set, see radio::Settings).
    void post(const radio::Settings& s)
    {
        std::lock_guard<std::mutex> lock(this->mtx);
        this->pending.merge(s);
        this->dirty = true;
    }

    //! Settings as last reported by the device, with those posted and not yet applied.
    radio::Settings settings() const
    {
        std::lock_guard<std::mutex> lock(this->mtx);
        auto s = this->reported;
        s.merge(this->pending);
        return s;
    }

    void stop() { this->stopped = true; }
    bool is_done() const override
    {
        return this->stopped || (this->max_frames && this->n_done_frames >= this->max_frames);
    }
    void reset() override
    {
        this->stopped = false;
        this->n_done_frames = 0;
    }

    size_t get_n() const { return this->n; }
    const std::string& get_device() const { return this->device; }
    std::string get_driver() const { return this->drv->name(); }
    double get_timeout() const { return this->timeout; }
    uint64_t get_max_frames() const { return this->max_frames; }
    uint64_t get_n_frames_done() const { return this->n_done_frames; }

  protected:
    //! Applies the posted settings; called by the task, before a frame.
    void apply_pending()
    {
        if (!this->dirty) return;
        radio::Settings s;
        {
            std::lock_guard<std::mutex> lock(this->mtx);
            s = this->pending;
            this->pending = radio::Settings();
            this->dirty = false;
        }
        this->drv->apply(s);
        const auto cur = this->drv->current();
        std::lock_guard<std::mutex> lock(this->mtx);
        this->reported = cur;
    }

    void ensure_started()
    {
        if (!this->started)
        {
            this->drv->start();
            this->started = true;
        }
    }

    [[noreturn]] void throw_timeout(const char* what, const size_t got) const
    {
        std::stringstream message;
        message << "radio '" << this->device << "': no sample " << what << " for " << this->timeout << " s (" << got
                << " of " << this->n << " samples of the frame).";
        throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
    }

    //! Waiting time of one call to the driver: short, so that stop() is seen quickly.
    static constexpr double slice = 0.05;
};

/*!
 * \class Radio_rx
 * Task `receive`, output sockets `out` (n IQ samples), `ovf` (int32: overflow events met
 * while receiving the frame, samples were lost before it) and `time` (float64: time of the
 * first sample, s, as the device gives it; NaN if unknown).
 */
template<typename R>
class Radio_rx : public Radio<R>
{
  public:
    static constexpr bool iq_out = true;

  protected:
    uint64_t n_overflows = 0, n_received = 0;

  public:
    Radio_rx(const size_t n,
             const std::string& device,
             const radio::Settings& s = radio::Settings(),
             const double timeout = 2.0,
             const uint64_t max_frames = 0)
      : Radio<R>(n, device, s, timeout, max_frames, false, "Radio_rx")
    {
        auto& t = this->create_task("receive");
        auto s_out = this->template create_socket_out<R>(t, "out", 2 * n);
        auto s_ovf = this->template create_socket_out<int32_t>(t, "ovf", 1);
        auto s_time = this->template create_socket_out<double>(t, "time", 1);
        this->create_codelet(t,
                             [s_out, s_ovf, s_time](spu::module::Module& m, spu::runtime::Task& tsk, const size_t)
                               -> int
                             {
                                 static_cast<Radio_rx&>(m)._receive(tsk[s_out].template get_dataptr<R>(),
                                                                    tsk[s_ovf].template get_dataptr<int32_t>(),
                                                                    tsk[s_time].template get_dataptr<double>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(false);
    }

    uint64_t get_n_overflows() const { return this->n_overflows; }
    uint64_t get_n_received() const { return this->n_received; }

  protected:
    void _receive(R* out, int32_t* ovf, double* time)
    {
        this->apply_pending();
        this->ensure_started();
        auto* buf = reinterpret_cast<std::complex<R>*>(out);
        radio::Rx_status st;
        size_t got = 0;
        double first_time = std::numeric_limits<double>::quiet_NaN();
        auto last = std::chrono::steady_clock::now();
        while (got < this->n && !this->stopped)
        {
            radio::Rx_status s;
            const size_t k = this->drv->recv(buf + got, this->n - got, this->slice, s);
            st.overflows += s.overflows;
            if (k)
            {
                if (got == 0) first_time = s.time;
                got += k;
                last = std::chrono::steady_clock::now();
            }
            else if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count() > this->timeout)
                this->throw_timeout("received", got);
        }
        std::fill(buf + got, buf + this->n, std::complex<R>(0));
        *ovf = st.overflows;
        *time = first_time;
        this->n_overflows += st.overflows;
        this->n_received += got;
        this->n_done_frames++;
    }
};

/*!
 * \class Radio_tx
 * Task `send`, input socket `in` (n IQ samples).
 */
template<typename R>
class Radio_tx : public Radio<R>
{
  public:
    static constexpr bool iq_in = true;

  protected:
    uint64_t n_sent = 0;

  public:
    Radio_tx(const size_t n,
             const std::string& device,
             const radio::Settings& s = radio::Settings(),
             const double timeout = 2.0,
             const uint64_t max_frames = 0)
      : Radio<R>(n, device, s, timeout, max_frames, true, "Radio_tx")
    {
        auto& t = this->create_task("send");
        auto s_in = this->template create_socket_in<R>(t, "in", 2 * n);
        this->create_codelet(t,
                             [s_in](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 static_cast<Radio_tx&>(m)._send(tsk[s_in].template get_dataptr<const R>());
                                 return spu::runtime::status_t::SUCCESS;
                             });
        t.set_replicability(false);
    }

    uint64_t get_n_sent() const { return this->n_sent; }

  protected:
    void _send(const R* in)
    {
        this->apply_pending();
        this->ensure_started();
        const auto* buf = reinterpret_cast<const std::complex<R>*>(in);
        size_t put = 0;
        auto last = std::chrono::steady_clock::now();
        while (put < this->n && !this->stopped)
        {
            const size_t k = this->drv->send(buf + put, this->n - put, this->slice);
            if (k)
            {
                put += k;
                last = std::chrono::steady_clock::now();
            }
            else if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count() > this->timeout)
                this->throw_timeout("sent", put);
        }
        this->n_sent += put;
        this->n_done_frames++;
    }
};

} // namespace r4dio

#endif // R4DIO_MODULE_RADIO_HPP_
