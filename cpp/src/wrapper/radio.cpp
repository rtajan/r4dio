#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "common.hpp"
#include "r4dio/Module/Radio/Radio.hpp"

namespace py = pybind11;
using namespace py::literals;

namespace
{

r4dio::radio::Settings
make_settings(std::optional<double> freq,
              std::optional<double> rate,
              std::optional<double> gain,
              std::optional<double> bandwidth,
              std::optional<std::string> antenna,
              std::optional<bool> agc)
{
    r4dio::radio::Settings s;
    if (freq) s.freq = *freq;
    if (rate) s.rate = *rate;
    if (gain) s.gain = *gain;
    if (bandwidth) s.bandwidth = *bandwidth;
    if (antenna) s.antenna = *antenna;
    if (agc) s.agc = *agc ? 1 : 0;
    return s;
}

template<class M, class C>
void
def_radio(C& c)
{
    c.def(py::init(
            [](size_t n,
               const std::string& device,
               std::optional<double> freq,
               std::optional<double> rate,
               std::optional<double> gain,
               std::optional<double> bandwidth,
               std::optional<std::string> antenna,
               std::optional<bool> agc,
               double timeout,
               uint64_t max_frames)
            {
                return new M(n, device, make_settings(freq, rate, gain, bandwidth, antenna, agc), timeout, max_frames);
            }),
          "n"_a, "device"_a, "freq"_a = py::none(), "rate"_a = py::none(), "gain"_a = py::none(),
          "bandwidth"_a = py::none(), "antenna"_a = py::none(), "agc"_a = py::none(), "timeout"_a = 2.0,
          "max_frames"_a = 0);

    auto prop = [&c](const char* name, auto get, auto set, const char* doc)
    { c.def_property(name, get, set, doc); };
    prop("freq", [](const M& m) { return m.settings().freq; },
         [](M& m, double v) { m.post(make_settings(v, {}, {}, {}, {}, {})); }, "Center frequency, Hz.");
    prop("rate", [](const M& m) { return m.settings().rate; },
         [](M& m, double v) { m.post(make_settings({}, v, {}, {}, {}, {})); }, "Sampling rate, samples/s.");
    prop("gain", [](const M& m) { return m.settings().gain; },
         [](M& m, double v) { m.post(make_settings({}, {}, v, {}, {}, {})); }, "Overall gain, dB.");
    prop("bandwidth", [](const M& m) { return m.settings().bandwidth; },
         [](M& m, double v) { m.post(make_settings({}, {}, {}, v, {}, {})); }, "Analog bandwidth, Hz.");
    prop("antenna", [](const M& m) { return m.settings().antenna; },
         [](M& m, const std::string& v) { m.post(make_settings({}, {}, {}, {}, v, {})); }, "Antenna.");
    prop("agc", [](const M& m) { return m.settings().agc == 1; },
         [](M& m, bool v) { m.post(make_settings({}, {}, {}, {}, {}, v)); }, "Automatic gain control.");
    c.def("stop", &M::stop, "Ends the current frame and makes the module done.")
      .def_property_readonly("n", &M::get_n, "Number of IQ samples per frame.")
      .def_property_readonly("device", &M::get_device)
      .def_property_readonly("driver", &M::get_driver)
      .def_property_readonly("timeout", &M::get_timeout)
      .def_property_readonly("max_frames", &M::get_max_frames)
      .def_property_readonly("n_frames_done", &M::get_n_frames_done);
}

} // namespace

void
r4dio::wrapper::wrap_radio(py::module_& m)
{
    auto variants = [&m]<typename R>()
    {
        using RX = r4dio::Radio_rx<R>;
        py::class_<RX, spu::module::Stateful, spu::tools::Interface_is_done, spu::tools::Interface_reset> rx(
          m, ("Radio_rx_" + dtype_name<R>()).c_str(), "IQ samples received from a radio device.");
        def_radio<RX>(rx);
        rx.def_property_readonly("n_overflows", &RX::get_n_overflows)
          .def_property_readonly("n_received", &RX::get_n_received)
          .def_property_readonly_static("iq_out", [](py::object) { return RX::iq_out; });

        using TX = r4dio::Radio_tx<R>;
        py::class_<TX, spu::module::Stateful, spu::tools::Interface_is_done, spu::tools::Interface_reset> tx(
          m, ("Radio_tx_" + dtype_name<R>()).c_str(), "IQ samples sent to a radio device.");
        def_radio<TX>(tx);
        tx.def_property_readonly("n_sent", &TX::get_n_sent)
          .def_property_readonly_static("iq_in", [](py::object) { return TX::iq_in; });
    };
    m.def(
      "radio_drivers", []() { return r4dio::radio::drivers(); },
      "Names of the radio drivers of this build.");
    variants.template operator()<float>();
    variants.template operator()<double>();
}
