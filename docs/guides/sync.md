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

### Large frequency offsets

The score of `detect` falls when the carrier turns the preamble during its length, as soon
as $|\nu| L s_{ps}$ approaches 0.3 turn. Before any carrier correction, a burst received with
a large offset is found with `method="dncc"`: the differential score compares the
products of neighbouring samples, in which the offset is a constant phase, and it does not
depend on $\nu$ at all. It costs $K$ (`n_lags`, $L/4$ by default) times the plain score and
needs about 3 dB more SNR; with $L = 32$ and $\nu = 0.03$, the plain score never finds the
preamble while the differential one finds it 99 % of the time at 0 dB.

### Known symbols spread over the frame

Many bursts carry their known symbols in several fields: a preamble, blocks of pilots, a
postamble. `detect` takes them as a list of `(position, symbols)`, the position in symbols
from the start of the frame. All of them add to the score, which detects better than the
preamble alone, but over a long span a frequency offset turns the phase from one field to
the next, and the plain score, which adds them coherently, loses its peak. Two methods
are made for that:

- `method="chiani"` adds the moduli of the correlations of the fields: the phase of each
  field does not matter any more. It costs no more than the plain score, and only needs
  each field to be short before the offset.
- `method="jda"` (joint data-aided) searches the offset and the frequency together, on a
  grid of `n_nu` frequencies of $[-\nu_{max}, \nu_{max})$: it keeps the coherent gain of all
  the fields, gives the frequency (socket `nu`) and corrects the frames by it; it costs
  `n_nu` times the plain score.

```python
--8<-- "sync.py:fields"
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

### Choice of the pilot estimator

`pilot_sync` has three estimators of the frequency, chosen by `method`; all three reach
the Cramér-Rao bound in their range:

| `method` | Range of $\nu$ (cycles per symbol) | When to choose it |
|----------|-------------------------------------|-------------------|
| `"lr"` (default) | $\lvert\nu\rvert < 2/(L + 2)$ | Small residual offset, after `coarse_freq` |
| `"mm"` | $\lvert\nu\rvert < 1/2$ | Large offset, no coarse step, same cost as LR |
| `"rb"` | $\lvert\nu\rvert < 1/2$ | Large offset, one contiguous block (an FFT per frame) |

With $L = 16$ pilots, an offset of 0.15 is out of the range of LR (0.11) and wraps to a wrong
value, while MM and RB find it. RB on blocks far apart may pick a wrong fringe of its
periodogram at low SNR.

The blind [`coarse_freq`](../reference/sync.md#r4dio.sync.coarse_freq) is the Rife and
Boorstyn estimator applied to $x^M$ instead of the pilots.

### Phase-locked loop

With $M = 1$, `costas` is the phase-locked loop of an unmodulated carrier or of a tone:
its error is the phase of the sample itself. `nu0` starts it at the known frequency of
the tone, and it locks if the tone is within about its bandwidth; it then follows the
drift, and its output is the tone brought to 0 Hz and to the phase 0, so that the mean of
a frame is its amplitude. A narrower `bandwidth` follows more slowly, with less jitter:

```python
--8<-- "pll.py:pll"
```

