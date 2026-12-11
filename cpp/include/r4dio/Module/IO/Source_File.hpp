/*!
 * \file
 * \brief Source of real or IQ samples read from a raw binary file.
 */
#ifndef R4DIO_SOURCE_FILE_HPP_
#define R4DIO_SOURCE_FILE_HPP_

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
 * \class Source_File
 *
 * Task `generate`, output sockets `out` (n samples, real or IQ) and `count` (uint32: number
 * of samples read in the frame). The file holds raw little-endian reals of the format
 * `fmt`, two per sample (I, Q) in IQ mode. The last frame is completed with zeros; once
 * the file has been read `repeat` times (0: forever) the source is done. Reading starts
 * `offset` samples after the beginning of the file, also when it starts again.
 *
 * Not replicable: the position in the file links consecutive frames.
 */
template<typename R, bool IQ>
class Source_File
  : public spu::module::Stateful
  , public spu::tools::Interface_is_done
  , public spu::tools::Interface_reset
{
    static_assert(std::is_floating_point<R>::value, "R4DIO processes float or double samples.");

  public:
    static constexpr bool iq_out = IQ;

  protected:
    const size_t n;
    const std::string path;
    const Sample_format fmt;
    const size_t repeat;
    const size_t offset;
    const size_t bytes_per_sample;
    std::ifstream file;
    std::vector<char> buffer;
    size_t n_passes = 0;
    bool done = false;

  public:
    Source_File(const size_t n,
                const std::string& path,
                const Sample_format fmt,
                const size_t repeat = 1,
                const size_t offset = 0)
      : spu::module::Stateful()
      , n(n)
      , path(path)
      , fmt(fmt)
      , repeat(repeat)
      , offset(offset)
      , bytes_per_sample(kernel::format_size(fmt) * (IQ ? 2 : 1))
      , buffer(n * bytes_per_sample)
    {
        this->set_name("Source_File");
        this->set_short_name("Source_File");
        if (n == 0) throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, "'n' has to be greater than 0.");
        this->open();
        this->file.seekg(0, std::ios::end);
        const auto size = static_cast<size_t>(this->file.tellg());
        if (size < (offset + 1) * bytes_per_sample)
        {
            std::stringstream message;
            message << "'" << path << "' holds no sample after the offset (" << size / bytes_per_sample
                    << " samples, 'offset' = " << offset << ").";
            throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
        }
        this->reset();

        auto& t = this->create_task("generate");
        auto s_out = this->template create_socket_out<R>(t, "out", n_reals<IQ>(n));
        auto s_count = this->template create_socket_out<uint32_t>(t, "count", 1);
        this->create_codelet(t,
                             [s_out, s_count](spu::module::Module& m, spu::runtime::Task& tsk, const size_t frame_id) -> int
                             {
                                 static_cast<Source_File&>(m)._generate(tsk[s_out].template get_dataptr<R>(),
                                                                        tsk[s_count].template get_dataptr<uint32_t>(),
                                                                        frame_id);
                                 return spu::runtime::status_t::SUCCESS;
                             });
        // StreamPU marks the task replicable since clone() exists: the position in the file forbids it
        t.set_replicability(false);
    }

    //! Copy: opens the file again, at the same position.
    Source_File(const Source_File& o)
      : spu::module::Stateful(o)
      , n(o.n)
      , path(o.path)
      , fmt(o.fmt)
      , repeat(o.repeat)
      , offset(o.offset)
      , bytes_per_sample(o.bytes_per_sample)
      , buffer(o.buffer.size())
      , n_passes(o.n_passes)
      , done(o.done)
    {
        this->open();
        this->file.seekg(const_cast<std::ifstream&>(o.file).tellg());
    }

    virtual ~Source_File() = default;

    Source_File* clone() const override
    {
        auto m = new Source_File(*this);
        m->deep_copy(*this);
        return m;
    }

    bool is_done() const override { return this->done; }

    void reset() override
    {
        this->file.clear();
        this->file.seekg(static_cast<std::streamoff>(this->offset * this->bytes_per_sample), std::ios::beg);
        this->n_passes = 0;
        this->done = false;
    }

    size_t get_n_out() const { return this->n; }
    const std::string& get_path() const { return this->path; }
    Sample_format get_format() const { return this->fmt; }
    size_t get_repeat() const { return this->repeat; }
    size_t get_offset() const { return this->offset; }

  protected:
    void open()
    {
        this->file.open(this->path, std::ios::in | std::ios::binary);
        if (this->file.fail())
        {
            std::stringstream message;
            message << "cannot open '" << this->path << "' for reading.";
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
        }
    }

    //! End of the file reached: starts again (returns true) or is done (returns false).
    bool end_of_pass()
    {
        this->n_passes++;
        if (this->repeat != 0 && this->n_passes >= this->repeat)
        {
            this->done = true;
            return false;
        }
        this->file.clear();
        this->file.seekg(static_cast<std::streamoff>(this->offset * this->bytes_per_sample), std::ios::beg);
        return true;
    }

    void _generate(R* out, uint32_t* count, const size_t frame_id)
    {
        const size_t k = IQ ? 2 : 1;
        size_t filled = 0;
        while (!this->done && filled < this->n)
        {
            const size_t asked = (this->n - filled) * this->bytes_per_sample;
            this->file.read(this->buffer.data(), static_cast<std::streamsize>(asked));
            const size_t got = static_cast<size_t>(this->file.gcount()) / this->bytes_per_sample;
            if (this->file.bad())
                throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, "error while reading the file.");
            kernel::decode<R>(this->fmt, this->buffer.data(), out + k * filled, k * got);
            filled += got;
            if (got * this->bytes_per_sample < asked && !this->end_of_pass()) break;
        }
        // The file ends exactly with this frame: done now, rather than at the next frame
        if (!this->done && this->file.peek() == std::char_traits<char>::eof()) this->end_of_pass();

        std::fill(out + k * filled, out + k * this->n, R(0));
        *count = static_cast<uint32_t>(filled);
        if (filled == 0 && frame_id == 0) throw spu::tools::processing_aborted(__FILE__, __LINE__, __func__);
    }
};

} // namespace r4dio

#endif // R4DIO_SOURCE_FILE_HPP_
