/*!
 * \file
 * \brief Radio driver through SoapySDR (RTL-SDR, HackRF, PlutoSDR, LimeSDR, USRP...).
 */
#ifndef R4DIO_RADIO_DRIVER_SOAPY_HPP_
#define R4DIO_RADIO_DRIVER_SOAPY_HPP_

#ifdef R4DIO_LINK_SOAPYSDR

#include <SoapySDR/Device.hpp>
#include <SoapySDR/Errors.hpp>
#include <SoapySDR/Formats.hpp>
#include <SoapySDR/Modules.hpp>
#include <SoapySDR/Registry.hpp>
#include <SoapySDR/Version.hpp>
#include <sstream>
#include <streampu.hpp>
#include <type_traits>

#include "r4dio/Radio/Driver.hpp"

namespace r4dio
{
namespace radio
{

/*!
 * \class Driver_soapy
 * One stream of a SoapySDR device: `args` are passed to SoapySDR::Device::make (its key
 * `driver` chooses the SoapySDR module), `channel` is the channel of the stream.
 */
template<typename R>
class Driver_soapy : public Driver<R>
{
    SoapySDR::Device* dev = nullptr;
    SoapySDR::Stream* stream = nullptr;
    const int dir;
    const size_t channel;
    const std::string args;
    bool active = false;

  public:
    Driver_soapy(const std::string& args, const bool tx, const size_t channel)
      : dir(tx ? SOAPY_SDR_TX : SOAPY_SDR_RX)
      , channel(channel)
      , args(args)
    {
        try
        {
            this->dev = SoapySDR::Device::make(args);
        }
        catch (const std::exception& e)
        {
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__,
                                            "SoapySDR cannot open the device '" + args + "': " + e.what());
        }
        if (this->dev == nullptr)
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, "SoapySDR found no device '" + args + "'.");
        if (channel >= this->dev->getNumChannels(this->dir))
        {
            SoapySDR::Device::unmake(this->dev);
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "the device has no channel " + std::to_string(channel) + ".");
        }
        const std::string fmt = std::is_same<R, float>::value ? SOAPY_SDR_CF32 : SOAPY_SDR_CF64;
        this->stream = this->dev->setupStream(this->dir, fmt, { channel });
    }

    ~Driver_soapy() override
    {
        if (this->dev == nullptr) return;
        if (this->active) this->dev->deactivateStream(this->stream);
        this->dev->closeStream(this->stream);
        SoapySDR::Device::unmake(this->dev);
    }

    void apply(const Settings& s) override
    {
        auto* d = this->dev;
        const auto c = this->channel;
        if (!s.antenna.empty()) d->setAntenna(this->dir, c, s.antenna);
        if (!std::isnan(s.rate)) d->setSampleRate(this->dir, c, s.rate);
        if (!std::isnan(s.bandwidth)) d->setBandwidth(this->dir, c, s.bandwidth);
        if (!std::isnan(s.freq)) d->setFrequency(this->dir, c, s.freq);
        if (s.agc >= 0 && d->hasGainMode(this->dir, c)) d->setGainMode(this->dir, c, s.agc == 1);
        if (!std::isnan(s.gain)) d->setGain(this->dir, c, s.gain);
    }

    Settings current() const override
    {
        Settings s;
        auto* d = this->dev;
        const auto c = this->channel;
        s.freq = d->getFrequency(this->dir, c);
        s.rate = d->getSampleRate(this->dir, c);
        s.gain = d->getGain(this->dir, c);
        s.bandwidth = d->getBandwidth(this->dir, c);
        s.antenna = d->getAntenna(this->dir, c);
        s.agc = d->hasGainMode(this->dir, c) ? (d->getGainMode(this->dir, c) ? 1 : 0) : 0;
        return s;
    }

    void start() override
    {
        if (this->active) return;
        const int r = this->dev->activateStream(this->stream);
        if (r != 0)
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__,
                                            std::string("SoapySDR cannot start the stream: ") + SoapySDR::errToStr(r));
        this->active = true;
    }

    void stop() override
    {
        if (!this->active) return;
        this->dev->deactivateStream(this->stream);
        this->active = false;
    }

    size_t recv(std::complex<R>* buf, size_t n, double timeout, Rx_status& st) override
    {
        void* buffs[] = { buf };
        int flags = 0;
        long long time_ns = 0;
        const size_t mtu = this->dev->getStreamMTU(this->stream);
        const int r = this->dev->readStream(this->stream, buffs, std::min(n, mtu ? mtu : n), flags, time_ns,
                                            static_cast<long>(timeout * 1e6));
        if (r == SOAPY_SDR_TIMEOUT) return 0;
        if (r == SOAPY_SDR_OVERFLOW)
        {
            st.overflows++;
            return 0;
        }
        if (r < 0)
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__,
                                            std::string("SoapySDR reception error: ") + SoapySDR::errToStr(r));
        if (flags & SOAPY_SDR_HAS_TIME) st.time = double(time_ns) * 1e-9;
        return static_cast<size_t>(r);
    }

    size_t send(const std::complex<R>* buf, size_t n, double timeout) override
    {
        const void* buffs[] = { buf };
        int flags = 0;
        const int r = this->dev->writeStream(this->stream, buffs, n, flags, 0, static_cast<long>(timeout * 1e6));
        if (r == SOAPY_SDR_TIMEOUT || r == SOAPY_SDR_UNDERFLOW) return 0;
        if (r < 0)
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__,
                                            std::string("SoapySDR transmission error: ") + SoapySDR::errToStr(r));
        return static_cast<size_t>(r);
    }

    std::string name() const override { return "soapy:" + this->dev->getDriverKey(); }
};

//! Names of the SoapySDR modules found at run time (rtlsdr, hackrf, uhd...).
inline std::vector<std::string>
soapy_modules()
{
    static const bool loaded = []()
    {
        SoapySDR::loadModules(); // once: make() would load them, listFindFunctions() does not
        return true;
    }();
    (void)loaded;
    std::vector<std::string> names;
    for (const auto& kv : SoapySDR::Registry::listFindFunctions())
        names.push_back(kv.first);
    return names;
}

} // namespace radio
} // namespace r4dio

#endif // R4DIO_LINK_SOAPYSDR
#endif // R4DIO_RADIO_DRIVER_SOAPY_HPP_
