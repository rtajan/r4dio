/*!
 * \file
 * \brief Builds a radio driver from a device string "driver=<name>,key=value,...".
 */
#ifndef R4DIO_RADIO_MAKE_DRIVER_HPP_
#define R4DIO_RADIO_MAKE_DRIVER_HPP_

#include <algorithm>
#include <map>
#include <vector>
#include <memory>
#include <sstream>
#include <string>

#include <streampu.hpp>

#include "r4dio/Radio/Driver.hpp"
#include "r4dio/Radio/Driver_sim.hpp"
#include "r4dio/Radio/Driver_soapy.hpp"
#include "r4dio/Radio/Driver_uhd.hpp"

namespace r4dio
{
namespace radio
{

//! Parses "k1=v1,k2=v2" (spaces around keys and values are ignored).
inline std::map<std::string, std::string>
parse_args(const std::string& args)
{
    auto trim = [](std::string s)
    {
        const auto b = s.find_first_not_of(" \t");
        const auto e = s.find_last_not_of(" \t");
        return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
    };
    std::map<std::string, std::string> kv;
    std::stringstream ss(args);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        if (trim(item).empty()) continue;
        const auto eq = item.find('=');
        if (eq == std::string::npos)
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__,
                                               "device argument '" + trim(item) + "' is not of the form key=value.");
        kv[trim(item.substr(0, eq))] = trim(item.substr(eq + 1));
    }
    return kv;
}

//! "k1=v1,k2=v2" from pairs, without the keys `skip`.
inline std::string
join_args(const std::map<std::string, std::string>& kv, const std::vector<std::string>& skip)
{
    std::string out;
    for (const auto& [k, v] : kv)
    {
        if (std::find(skip.begin(), skip.end(), k) != skip.end()) continue;
        out += (out.empty() ? "" : ",") + k + "=" + v;
    }
    return out;
}

//! Drivers of this build: sim, uhd (native, when built with UHD), then the SoapySDR modules.
inline std::vector<std::string>
drivers()
{
    std::vector<std::string> names{ "sim" };
#ifdef R4DIO_LINK_UHD
    names.push_back("uhd");
#endif
#ifdef R4DIO_LINK_SOAPYSDR
    for (const auto& m : soapy_modules())
        if (std::find(names.begin(), names.end(), m) == names.end()) names.push_back(m);
#endif
    return names;
}

/*!
 * Builds the driver of one stream (reception, or transmission when `tx`). The key `driver`
 * chooses it: `sim`; `uhd`, the native UHD driver when R4DIO is built with it; any other
 * name (and `uhd` otherwise) goes to SoapySDR, with all the keys but `channel`.
 */
template<typename R>
std::unique_ptr<Driver<R>>
make_driver(const std::string& args, const bool tx)
{
    auto kv = parse_args(args);
    const std::string drv = kv.count("driver") ? kv["driver"] : "";
    const size_t channel = kv.count("channel") ? std::stoul(kv["channel"]) : 0;
    if (drv == "sim")
    {
        auto get = [&kv](const char* k, const double d) { return kv.count(k) ? std::stod(kv[k]) : d; };
        return std::make_unique<Driver_sim<R>>(get("tone", 0.0), get("noise", 0.0), get("realtime", 0) != 0,
                                               static_cast<size_t>(get("overflow", 0)),
                                               static_cast<uint64_t>(get("seed", 0)), get("fm_dev", 0.0),
                                               get("fm_freq", 1e3));
    }
#ifdef R4DIO_LINK_UHD
    if (drv == "uhd") return std::make_unique<Driver_uhd<R>>(join_args(kv, { "driver", "channel" }), tx, channel);
#endif
#ifdef R4DIO_LINK_SOAPYSDR
    const auto mods = soapy_modules();
    if (std::find(mods.begin(), mods.end(), drv) != mods.end())
        return std::make_unique<Driver_soapy<R>>(join_args(kv, { "channel" }), tx, channel);
#endif
    (void)tx;
    (void)channel;
    std::stringstream message;
    message << "unknown radio driver '" << drv << "' (device '" << args << "'); this build has:";
    for (const auto& d : drivers())
        message << " " << d;
    message << ".";
    throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
}

} // namespace radio
} // namespace r4dio

#endif // R4DIO_RADIO_MAKE_DRIVER_HPP_
