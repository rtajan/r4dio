#include "common.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_cpp, m)
{
    // Registers spu::module::Stateful and the interfaces with pybind11 before the R4DIO classes.
    py::module_::import("streampu");
    // This extension has its own copy of the static StreamPU library: enable the automatic
    // allocation of the socket buffers, as streampu does for its own modules.
    spu::tools::Buffer_allocator::set_task_autoalloc(true);

    m.doc() = "R4DIO modules implemented in C++ (internal: use the factories of the r4dio package).";
    r4dio::wrapper::wrap_operation(m);
    r4dio::wrapper::wrap_filter(m);
    r4dio::wrapper::wrap_io(m);
    r4dio::wrapper::wrap_spectral(m);
    r4dio::wrapper::wrap_mixing(m);
    r4dio::wrapper::wrap_sync(m);
    r4dio::wrapper::wrap_radio(m);
    r4dio::wrapper::wrap_ofdm(m);
    r4dio::wrapper::wrap_channel(m);
    r4dio::wrapper::wrap_receiver(m);
    r4dio::wrapper::wrap_sequence(m);
}
