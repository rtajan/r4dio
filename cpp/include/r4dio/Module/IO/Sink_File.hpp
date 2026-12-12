/*!
 * \file
 * \brief Sink of real or IQ samples written to a raw binary file.
 */
#ifndef R4DIO_SINK_FILE_HPP_
#define R4DIO_SINK_FILE_HPP_

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <streampu.hpp>

#include "r4dio/Kernel/convert.hpp"
#include "r4dio/Module/Block/Block.hpp"

namespace r4dio
{

/*!
 * \class Sink_File
 *
 * Writes the frames to a raw little-endian file of the format `fmt` (two reals per sample
 * in IQ mode, integers rounded and saturated). Task `send` (socket `in`) writes the n
 * samples of each frame; task `send_count` (sockets `in` and `count`) writes only the first
 * `count` samples, e.g. the valid samples given by a Source_File. The file is created, or
 * emptied, at construction and by reset(); it is flushed after each frame.
 *
 * Not replicable: the frames have to be written in order.
 */
template<typename R, bool IQ>
class Sink_File
  : public spu::module::Stateful
  , public spu::tools::Interface_reset
{
    static_assert(std::is_floating_point<R>::value, "R4DIO processes float or double samples.");

  public:
    static constexpr bool iq_in = IQ;

  protected:
    const size_t n;
    const std::string path;
    const Sample_format fmt;
    const size_t bytes_per_sample;
    std::ofstream file;
    std::vector<char> buffer;

  public:
    Sink_File(const size_t n, const std::string& path, const Sample_format fmt)
      : spu::module::Stateful()
      , n(n)
      , path(path)
      , fmt(fmt)
      , bytes_per_sample(kernel::format_size(fmt) * (IQ ? 2 : 1))
      , buffer(n * bytes_per_sample)
    {
        this->set_name("Sink_File");
        this->set_short_name("Sink_File");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be greater than 0.");
        this->reset();

        auto& t1 = this->create_task("send");
        auto s1_in = this->template create_socket_in<R>(t1, "in", n_reals<IQ>(n));
        this->create_codelet(t1,
                             [s1_in](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 auto& snk = static_cast<Sink_File&>(m);
                                 snk._write(tsk[s1_in].template get_dataptr<const R>(), snk.n);
                                 return spu::runtime::status_t::SUCCESS;
                             });

        auto& t2 = this->create_task("send_count");
        auto s2_in = this->template create_socket_in<R>(t2, "in", n_reals<IQ>(n));
        auto s2_count = this->template create_socket_in<uint32_t>(t2, "count", 1);
        this->create_codelet(t2,
                             [s2_in, s2_count](spu::module::Module& m, spu::runtime::Task& tsk, const size_t) -> int
                             {
                                 auto& snk = static_cast<Sink_File&>(m);
                                 const auto c = static_cast<size_t>(*tsk[s2_count].template get_dataptr<const uint32_t>());
                                 snk._write(tsk[s2_in].template get_dataptr<const R>(), std::min(c, snk.n));
                                 return spu::runtime::status_t::SUCCESS;
                             });
        // StreamPU marks the tasks replicable since clone() exists: the order of the frames forbids it
        t1.set_replicability(false);
        t2.set_replicability(false);
    }

    //! Copy: opens the same file again, appending.
    Sink_File(const Sink_File& o)
      : spu::module::Stateful(o)
      , n(o.n)
      , path(o.path)
      , fmt(o.fmt)
      , bytes_per_sample(o.bytes_per_sample)
      , buffer(o.buffer.size())
    {
        this->file.open(this->path, std::ios::out | std::ios::binary | std::ios::app);
    }

    virtual ~Sink_File() = default;

    Sink_File* clone() const override
    {
        auto m = new Sink_File(*this);
        m->deep_copy(*this);
        return m;
    }

    //! Empties the file.
    void reset() override
    {
        // A new stream rather than close() and open(): with libc++, a reopened ofstream loses
        // its buffer and writes byte by byte (about 300 times slower).
        this->file = std::ofstream(this->path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (this->file.fail())
        {
            std::stringstream message;
            message << "cannot open '" << this->path << "' for writing.";
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
        }
    }

    size_t get_n_in() const { return this->n; }
    const std::string& get_path() const { return this->path; }
    Sample_format get_format() const { return this->fmt; }

  protected:
    void _write(const R* in, const size_t n_samples)
    {
        const size_t k = IQ ? 2 : 1;
        kernel::encode<R>(this->fmt, in, this->buffer.data(), k * n_samples);
        this->file.write(this->buffer.data(), static_cast<std::streamsize>(n_samples * this->bytes_per_sample));
        this->file.flush();
        if (this->file.fail())
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, "error while writing the file.");
    }
};

} // namespace r4dio

#endif // R4DIO_SINK_FILE_HPP_
