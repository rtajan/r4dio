#pragma once

#include <atomic>

namespace r4dio
{
/**
 * A parameter of a module that can be changed while a sequence runs (from Python, another
 * thread): an atomic value that can be copied, so that the module keeps its implicit copy
 * constructor (used by `clone`). Read it once per frame, before the loops of a task.
 */
template<typename T>
class Live_value
{
    std::atomic<T> value;

  public:
    explicit Live_value(const T v)
      : value(v)
    {
    }
    Live_value(const Live_value& o)
      : value(o.load())
    {
    }
    Live_value& operator=(const Live_value& o)
    {
        this->store(o.load());
        return *this;
    }

    T load() const { return this->value.load(std::memory_order_relaxed); }
    void store(const T v) { this->value.store(v, std::memory_order_relaxed); }
};
} // namespace r4dio
