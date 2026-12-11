# Files of samples

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

## Formats

[`source_file`](../reference/io.md#r4dio.io.source_file) and
[`sink_file`](../reference/io.md#r4dio.io.sink_file) read and write raw files, without
header, as recorded by most SDR programs. The format names the type of each real; a `c`
in front means IQ (I then Q for each sample):

| Format | Typical source | Reals of the socket |
|--------|----------------|---------------------|
| `cf32` | GNU Radio, SDR++, numpy `complex64` | as is |
| `cf64` | numpy `complex128` | as is |
| `ci16` | USRP, HackRF tools in 16 bits, SDRangel | $v / 32768$ |
| `ci8` | HackRF (`hackrf_transfer`) | $v / 128$ |
| `cu8` | RTL-SDR (`rtl_sdr`) | $(v - 127.5) / 127.5$ |
| `f32`, `f64`, `i16`, `i8`, `u8` | real signals | same scaling |

Files are little-endian, as on x86 and ARM computers.

## From a file to a file

A source reads `n` samples per frame. The last frame is completed with zeros, and the
socket `count` of the source tells how many samples come from the file; given to the sink,
it writes only those samples. A sequence built with `spu.sequence()` runs until the end of
the file:

```python
--8<-- "files.py:sequence"
```

## In a pipeline

Reading and writing files, like filters with memory, are not replicable: each goes in a
stage of one thread. The pipeline also stops at the end of the file:

```python
--8<-- "files.py:pipeline"
```

## Reading again, looping

- `repeat=n` reads the file `n` times one after the other (`0`: endlessly), for instance to
  test a receiver on a short recording;
- `offset` skips samples at the beginning of the file, at each reading;
- `y.task.module.reset()` starts again from the beginning, and `is_done()` tells whether the
  file has been read.

## SigMF recordings

[SigMF](https://sigmf.org) stores the samples (`<name>.sigmf-data`) with a JSON file that
says what they are (`<name>.sigmf-meta`): the datatype, the sampling rate, the center
frequency, the hardware... [`sink_sigmf`](../reference/sigmf.md#r4dio.sigmf.sink_sigmf)
writes both, [`source_sigmf`](../reference/sigmf.md#r4dio.sigmf.source_sigmf) reads the
samples with the datatype of the metadata, and
[`read_meta`](../reference/sigmf.md#r4dio.sigmf.read_meta) returns the metadata:

```python
--8<-- "files.py:sigmf"
```
