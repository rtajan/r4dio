# Concepts

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

## Real and IQ signals

StreamPU sockets hold arrays of numbers, without a complex type. R4DIO uses the memory
layout of `std::complex` and numpy complex arrays: an **IQ signal** of $N$ samples is a
socket of $2N$ reals, `I0, Q0, I1, Q1, ...`. A **real signal** of $N$ samples is a socket
of $N$ reals. The same socket can be read either way:

```python
--8<-- "real_and_iq.py:modes"
```

Sizes given to R4DIO functions (`n_out` of [`pad`](reference/filters.md#r4dio.filter.pad), for instance)
always count **samples**, not reals.

With numpy, an interleaved array and a complex array are two views of the same memory:
`z = y.numpy[0].view(np.complex64)` reads a `float32` IQ socket as complex numbers, and
`x.view(np.float32)` goes the other way.

## Creating a signal from numpy

[`r4.array`](reference/signals.md#r4dio.signal.array) turns a complex numpy array into an
IQ socket (`complex64` gives `float32`, `complex128` gives `float64`) and a real array into
a real socket; `y.numpy.view(np.complex64)` reads an IQ socket back as complex numbers:

```python
--8<-- "quickstart.py:quickstart"
```

## The real/IQ mode follows the signal

A socket does not know whether it holds a real or an IQ signal; R4DIO knows it in two ways:

- **R4DIO modules** declare whether their output is IQ, so the mode follows the signal
  from module to module;
- a socket that comes **from outside R4DIO** (`spu.array`, a StreamPU source or operator)
  is **marked once** with [`r4.as_iq`](reference/signals.md#r4dio.signal.as_iq) or
  [`r4.as_real`](reference/signals.md#r4dio.signal.as_real). `r4.array` marks its socket
  itself.

```python
--8<-- "marking.py:marking"
```

The argument `iq=` of every function remains, for a one-off use, and the inference works
through a chain of modules:

```python
--8<-- "real_and_iq.py:inference"
```

When the mode cannot be known, R4DIO raises an error instead of guessing: a socket of 64
reals may as well be 64 real samples as 32 IQ samples. A mark or an `iq=` that contradicts
the module producing the socket is an error too.

## Frames and memory

StreamPU processes a signal **frame by frame**. Filters such as [`fir`](reference/filters.md#r4dio.filter.fir)
and [`delay`](reference/filters.md#r4dio.filter.delay) remember the end of the previous frame, so the frames
are processed as one continuous signal:

```python
--8<-- "frames_and_memory.py:frames"
```

`reset()` clears the memory, for instance before processing a new recording:

```python
--8<-- "frames_and_memory.py:reset"
```

A socket may also carry several frames per execution (`n_frames`); R4DIO modules take the
number of frames of their input, and the memory goes from one frame to the next:

```python
--8<-- "frames_and_memory.py:n_frames"
```

## Threads: replicable and non-replicable modules

A StreamPU `Sequence` on several threads, or a pipeline stage on several threads, gives
each thread its own copy (clone) of every module, and each copy processes only some of the
frames. That is right for a module **without memory** (`abs2`, `pad`), which is
**replicable**. It would be wrong for a module **with memory**: each copy would see only
part of the signal. Such modules (`fir`, `delay`, `source_file`, `sink_file`) are **not replicable**, and StreamPU
refuses to put them on several threads.

```python
--8<-- "threads.py:replicable"
```

!!! tip "Rule"
    In a pipeline, put the modules with memory in a stage of one thread, and spread the
    modules without memory on stages of several threads.

The API reference tells, for each function, whether its module is replicable.

## Names

| Python | C++ | Wrapped class |
|--------|-----|---------------|
| `r4.fir(x, h, iq=True)` on `float32` | `r4dio::FIR<float, true>` | `r4dio._cpp.FIR_float32_iq` |

Functions are the public interface. The classes of `r4dio._cpp` are internal: their names
are `<Module>_<float32|float64>_<iq|real>`, their sockets are named `in` and `out`, as in
StreamPU.
