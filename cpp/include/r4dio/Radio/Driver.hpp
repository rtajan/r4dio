/*!
 * \file
 * \brief Interface between the radio modules and a radio device (SoapySDR, simulator...).
 */
#ifndef R4DIO_RADIO_DRIVER_HPP_
#define R4DIO_RADIO_DRIVER_HPP_

#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>

namespace r4dio
{
namespace radio
{

//! Settings of one direction of a radio; NaN (or an empty antenna) means "leave as it is".
struct Settings
{
    double freq = std::numeric_limits<double>::quiet_NaN();      //!< center frequency, Hz
    double rate = std::numeric_limits<double>::quiet_NaN();      //!< sampling rate, samples/s
    double gain = std::numeric_limits<double>::quiet_NaN();      //!< overall gain, dB
    double bandwidth = std::numeric_limits<double>::quiet_NaN(); //!< analog filter bandwidth, Hz
    std::string antenna;                                         //!< antenna name
    int agc = -1;                                                //!< automatic gain: 0 off, 1 on, -1 as it is

    //! Fields of `o` that are set replace those of this.
    void merge(const Settings& o)
    {
        if (!std::isnan(o.freq)) freq = o.freq;
        if (!std::isnan(o.rate)) rate = o.rate;
        if (!std::isnan(o.gain)) gain = o.gain;
        if (!std::isnan(o.bandwidth)) bandwidth = o.bandwidth;
        if (!o.antenna.empty()) antenna = o.antenna;
        if (o.agc >= 0) agc = o.agc;
    }
};

//! What a reception reports.
struct Rx_status
{
    int32_t overflows = 0; //!< samples lost before this block (overflow events)
    double time = std::numeric_limits<double>::quiet_NaN(); //!< time of the first sample, s (NaN: unknown)
};

/*!
 * \class Driver
 * One stream (reception or transmission) of a radio device, with samples as std::complex<R>.
 * The radio modules call it from the thread that runs their task, and nowhere else.
 */
template<typename R>
class Driver
{
  public:
    virtual ~Driver() = default;

    //! Applies the settings that are set (see Settings).
    virtual void apply(const Settings& s) = 0;
    //! Settings as the device reports them.
    virtual Settings current() const = 0;

    virtual void start() = 0;
    virtual void stop() = 0;

    /*!
     * Receives at most n samples, waiting at most `timeout` seconds: returns how many (0 on
     * timeout). `st` reports the overflows met and the time of the first sample.
     */
    virtual size_t recv(std::complex<R>* buf, size_t n, double timeout, Rx_status& st) = 0;
    //! Sends at most n samples, waiting at most `timeout` seconds: returns how many.
    virtual size_t send(const std::complex<R>* buf, size_t n, double timeout) = 0;

    virtual std::string name() const = 0;
};

} // namespace radio
} // namespace r4dio

#endif // R4DIO_RADIO_DRIVER_HPP_
