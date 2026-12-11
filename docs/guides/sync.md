# Synchronization

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

A receiver has to find when to sample each symbol (timing) and where each frame starts.
[`gardner`](../reference/sync.md#r4dio.sync.gardner) follows the symbol rate with a loop,
even when the clocks of the transmitter and the receiver differ;
[`detect`](../reference/sync.md#r4dio.sync.detect) finds a known sequence (preamble) and
outputs the frames aligned on it. Both keep a state from one frame to the next.

## A receiver chain

The signal of the example has frames of 200 QPSK symbols, each starting with a preamble
of 32 symbols, shaped by an RRC at 4 samples per symbol; the receiver clock is 0.1 %
faster and the start is unknown.

```python
--8<-- "sync.py:chain"
```

## Variable number of symbols

With a clock drift, a frame of $N$ samples holds a little more or a little less than
$N / s_{ps}$ symbols, while the sockets of StreamPU have a fixed size. The Gardner loop
puts the symbols in a queue and outputs $N / s_{ps}$ of them per frame: when the queue
lacks symbols, the frame is skipped (StreamPU's `processing_aborted`: the next tasks do not
run for it) and the symbols wait for the next frame. The detector skips a frame the same
way when its best score is below `threshold`. Both need one frame per execution
(`n_frames = 1`), because StreamPU skips the whole execution.

The state of the loop is readable while it runs: `period` (estimate of the symbol period,
in samples), `n_skipped`, `queue_size`.

## Carrier recovery

A carrier offset turns the constellation; an unknown phase tilts it.
[`coarse_freq`](../reference/sync.md#r4dio.sync.coarse_freq) removes most of the
frequency with the $M$-th power of an M-PSK signal, without knowing the symbols;
[`pilot_sync`](../reference/sync.md#r4dio.sync.pilot_sync) then uses known symbols at known
places of each aligned frame (here the preamble) to remove the residual frequency and the
phase; [`costas`](../reference/sync.md#r4dio.sync.costas) follows the phase symbol by
symbol when there are no pilots, up to the ambiguity of $2\pi/M$.

The same signal as above, with a carrier offset of 0.2 % of the sampling rate and an
unknown phase:

```python
--8<-- "sync.py:carrier"
```
