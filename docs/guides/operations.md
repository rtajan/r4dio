# Operations

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

All these operations work sample by sample, without memory: their modules are replicable.
A real signal is seen as complex numbers of null imaginary part, as numpy does.

## Real and IQ

The same socket gives different results read as a real or an IQ signal:

```python
--8<-- "real_and_iq.py:modes"
```

## Parts, magnitude and phase

[`real`](../reference/operations.md#r4dio.operation.real),
[`imag`](../reference/operations.md#r4dio.operation.imag),
[`abs`](../reference/operations.md#r4dio.operation.abs),
[`abs2`](../reference/operations.md#r4dio.operation.abs2) and
[`angle`](../reference/operations.md#r4dio.operation.angle) give real signals;
[`conj`](../reference/operations.md#r4dio.operation.conj) keeps the IQ signal, and
[`to_iq`](../reference/operations.md#r4dio.operation.to_iq) builds one from two real
signals:

```python
--8<-- "complex_ops.py:parts"
```

## Sums, products and quotients

[`add`](../reference/operations.md#r4dio.operation.add),
[`sub`](../reference/operations.md#r4dio.operation.sub),
[`mul`](../reference/operations.md#r4dio.operation.mul),
[`div`](../reference/operations.md#r4dio.operation.div) and
[`mul_conj`](../reference/operations.md#r4dio.operation.mul_conj) take two signals, each
real or IQ (a real signal times an IQ one scales I and Q), or a signal and a Python number,
real or complex.

!!! warning "The operators of pyStreamPU on IQ signals"
    On sockets, `*` and `/` of pyStreamPU multiply and divide **real by real**, and `+`
    adds a real signal to I and Q alike: on IQ signals the results are wrong. Use
    `r4.mul`, `r4.div` and `r4.add`.

`mul_conj` computes $a\,\overline{b}$ in one pass. Applied to a signal and to itself
delayed by one sample, it gives a frequency discriminator:

```python
--8<-- "complex_ops.py:discriminator"
```
