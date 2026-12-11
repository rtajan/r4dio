/*!
 * \file
 * \brief Conversion between the sample formats of files and the floating-point reals of
 *        the sockets, with scaling of the integer formats to [-1, 1].
 */
#ifndef R4DIO_KERNEL_CONVERT_HPP_
#define R4DIO_KERNEL_CONVERT_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace r4dio
{

//! Type of one real in a file (little-endian). An IQ file stores two of them per sample.
enum class Sample_format
{
    f32, //!< float32
    f64, //!< float64
    i16, //!< int16, scaled by 1/32768
    i8,  //!< int8, scaled by 1/128
    u8,  //!< uint8 with an offset of 127.5, scaled by 1/127.5 (RTL-SDR)
};

namespace kernel
{

inline size_t
format_size(const Sample_format f)
{
    switch (f)
    {
        case Sample_format::f32: return 4;
        case Sample_format::f64: return 8;
        case Sample_format::i16: return 2;
        default: return 1;
    }
}

namespace detail
{
template<typename T>
T
load(const char* p)
{
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template<typename T>
void
store(char* p, const T v)
{
    std::memcpy(p, &v, sizeof(T));
}

template<typename T, typename R>
T
saturate(const R v, const R lo, const R hi)
{
    return static_cast<T>(std::lround(std::min(std::max(v, lo), hi)));
}
} // namespace detail

//! Decodes `n` reals of format `f` from `src` into `dst`.
template<typename R>
void
decode(const Sample_format f, const char* src, R* dst, const size_t n)
{
    using namespace detail;
    switch (f)
    {
        case Sample_format::f32:
            for (size_t i = 0; i < n; i++) dst[i] = static_cast<R>(load<float>(src + 4 * i));
            break;
        case Sample_format::f64:
            for (size_t i = 0; i < n; i++) dst[i] = static_cast<R>(load<double>(src + 8 * i));
            break;
        case Sample_format::i16:
            for (size_t i = 0; i < n; i++) dst[i] = static_cast<R>(load<int16_t>(src + 2 * i)) / R(32768);
            break;
        case Sample_format::i8:
            for (size_t i = 0; i < n; i++) dst[i] = static_cast<R>(load<int8_t>(src + i)) / R(128);
            break;
        case Sample_format::u8:
            for (size_t i = 0; i < n; i++) dst[i] = (static_cast<R>(load<uint8_t>(src + i)) - R(127.5)) / R(127.5);
            break;
    }
}

//! Encodes `n` reals of `src` into the format `f` (integers: rounded and saturated).
template<typename R>
void
encode(const Sample_format f, const R* src, char* dst, const size_t n)
{
    using namespace detail;
    switch (f)
    {
        case Sample_format::f32:
            for (size_t i = 0; i < n; i++) store<float>(dst + 4 * i, static_cast<float>(src[i]));
            break;
        case Sample_format::f64:
            for (size_t i = 0; i < n; i++) store<double>(dst + 8 * i, static_cast<double>(src[i]));
            break;
        case Sample_format::i16:
            for (size_t i = 0; i < n; i++)
                store<int16_t>(dst + 2 * i, saturate<int16_t, R>(src[i] * R(32768), R(-32768), R(32767)));
            break;
        case Sample_format::i8:
            for (size_t i = 0; i < n; i++) store<int8_t>(dst + i, saturate<int8_t, R>(src[i] * R(128), R(-128), R(127)));
            break;
        case Sample_format::u8:
            for (size_t i = 0; i < n; i++)
                store<uint8_t>(dst + i, saturate<uint8_t, R>(src[i] * R(127.5) + R(127.5), R(0), R(255)));
            break;
    }
}

} // namespace kernel
} // namespace r4dio

#endif // R4DIO_KERNEL_CONVERT_HPP_
