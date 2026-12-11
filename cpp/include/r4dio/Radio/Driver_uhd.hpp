/*!
 * \file
 * \brief Native UHD driver of the USRP (Ettus Research). UHD is under the GPLv3: a build of
 * R4DIO linked with it (option R4DIO_UHD) is distributed under the GPLv3.
 */
#ifndef R4DIO_RADIO_DRIVER_UHD_HPP_
#define R4DIO_RADIO_DRIVER_UHD_HPP_

#ifdef R4DIO_LINK_UHD

#include <streampu.hpp>
#include <type_traits>
#include <uhd/usrp/multi_usrp.hpp>

#include "r4dio/Radio/Driver.hpp"

namespace r4dio
{
namespace radio
{

/*!
 * \class Driver_uhd
 * One stream of a USRP: `args` are the device address of UHD ("type=b200", "addr=192.168.10.2",
 * "serial=...", "master_clock_rate=..."), `channel` the channel of the stream. The samples
 * keep their time (`time` socket), from the time of the USRP.
 */
template<typename R>
class Driver_uhd : public Driver<R>
{
    uhd::usrp::multi_usrp::sptr usrp;
    uhd::rx_streamer::sptr rx;
    uhd::tx_streamer::sptr tx;
    const bool is_tx;
    const size_t channel;
    bool active = false;

  public:
    Driver_uhd(const std::string& args, const bool tx, const size_t channel)
      : is_tx(tx)
      , channel(channel)
    {
        try
        {
            this->usrp = uhd::usrp::multi_usrp::make(uhd::device_addr_t(args));
        }
        catch (const std::exception& e)
        {
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__,
                                            "UHD cannot open the device '" + args + "': " + e.what());
        }
        const size_t n_ch = tx ? this->usrp->get_tx_num_channels() : this->usrp->get_rx_num_channels();
        if (channel >= n_ch)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the device has no channel " + std::to_string(channel) + ".");
        uhd::stream_args_t sa(std::is_same<R, float>::value ? "fc32" : "fc64", "sc16");
        sa.channels = { channel };
        if (tx)
            this->tx = this->usrp->get_tx_stream(sa);
        else
            this->rx = this->usrp->get_rx_stream(sa);
    }

    ~Driver_uhd() override
    {
        try
        {
            this->stop();
        }
        catch (...)
        {
        }
    }

    void apply(const Settings& s) override
    {
        auto& u = *this->usrp;
        const auto c = this->channel;
        if (this->is_tx)
        {
            if (!s.antenna.empty()) u.set_tx_antenna(s.antenna, c);
            if (!std::isnan(s.rate)) u.set_tx_rate(s.rate, c);
            if (!std::isnan(s.bandwidth)) u.set_tx_bandwidth(s.bandwidth, c);
            if (!std::isnan(s.freq)) u.set_tx_freq(uhd::tune_request_t(s.freq), c);
            if (!std::isnan(s.gain)) u.set_tx_gain(s.gain, c);
        }
        else
        {
            if (!s.antenna.empty()) u.set_rx_antenna(s.antenna, c);
            if (!std::isnan(s.rate)) u.set_rx_rate(s.rate, c);
            if (!std::isnan(s.bandwidth)) u.set_rx_bandwidth(s.bandwidth, c);
            if (!std::isnan(s.freq)) u.set_rx_freq(uhd::tune_request_t(s.freq), c);
            if (s.agc >= 0) u.set_rx_agc(s.agc == 1, c);
            if (!std::isnan(s.gain)) u.set_rx_gain(s.gain, c);
        }
    }

    Settings current() const override
    {
        Settings s;
        auto& u = *this->usrp;
        const auto c = this->channel;
        if (this->is_tx)
        {
            s.freq = u.get_tx_freq(c);
            s.rate = u.get_tx_rate(c);
            s.gain = u.get_tx_gain(c);
            s.bandwidth = u.get_tx_bandwidth(c);
            s.antenna = u.get_tx_antenna(c);
            s.agc = 0;
        }
        else
        {
            s.freq = u.get_rx_freq(c);
            s.rate = u.get_rx_rate(c);
            s.gain = u.get_rx_gain(c);
            s.bandwidth = u.get_rx_bandwidth(c);
            s.antenna = u.get_rx_antenna(c);
            s.agc = -1; // UHD does not report the AGC state
        }
        return s;
    }

    void start() override
    {
        if (this->active) return;
        if (!this->is_tx)
        {
            uhd::stream_cmd_t cmd(uhd::stream_cmd_t::STREAM_MODE_START_CONTINUOUS);
            cmd.stream_now = true;
            this->rx->issue_stream_cmd(cmd);
        }
        this->active = true;
    }

    void stop() override
    {
        if (!this->active) return;
        if (this->is_tx)
        {
            uhd::tx_metadata_t md;
            md.end_of_burst = true;
            this->tx->send("", 0, md);
        }
        else
            this->rx->issue_stream_cmd(uhd::stream_cmd_t(uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS));
        this->active = false;
    }

    size_t recv(std::complex<R>* buf, size_t n, double timeout, Rx_status& st) override
    {
        uhd::rx_metadata_t md;
        const size_t k = this->rx->recv(buf, n, md, timeout, true);
        switch (md.error_code)
        {
            case uhd::rx_metadata_t::ERROR_CODE_NONE:
                break;
            case uhd::rx_metadata_t::ERROR_CODE_TIMEOUT:
                return 0;
            case uhd::rx_metadata_t::ERROR_CODE_OVERFLOW: // overflow, or sequence error (lost packet)
                st.overflows++;
                break;
            default:
                throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, "UHD reception error: " + md.strerror());
        }
        if (k && md.has_time_spec) st.time = md.time_spec.get_real_secs();
        return k;
    }

    size_t send(const std::complex<R>* buf, size_t n, double timeout) override
    {
        uhd::tx_metadata_t md;
        return this->tx->send(buf, n, md, timeout);
    }

    std::string name() const override { return "uhd"; }
};

} // namespace radio
} // namespace r4dio

#endif // R4DIO_LINK_UHD
#endif // R4DIO_RADIO_DRIVER_UHD_HPP_
