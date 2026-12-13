# Binary sequences and scrambling

The examples of this page assume `import numpy as np`, `import streampu as spu` and
`import r4dio as r4`; each one runs as written in the tests.

A linear feedback shift register (LFSR) gives a pseudo-random sequence of bits from a
polynomial and a seed. [`lfsr`](../reference/bitseq.md#r4dio.bitseq.lfsr) is a source of
these bits (a PRBS for a test, a known header), [`gold`](../reference/bitseq.md#r4dio.bitseq.gold)
sums the sequences of two registers (scrambling and spreading codes), and
[`scramble`](../reference/bitseq.md#r4dio.bitseq.scramble) and
[`descramble`](../reference/bitseq.md#r4dio.bitseq.descramble) flip data with them, or
scramble them with a self-synchronizing register. No standard is built in: its polynomials and
seeds are arguments.

## Polynomials and seeds

A register is written as in the standards. Its polynomial is the list of the exponents of its
taps, without the constant term, or the polynomial itself as a string; its seed is its initial
content, a string of bits from the first cell to the last (all ones by default):

| Register | Written in the standard | Polynomial | Seed |
|----------|-------------------------|------------|------|
| DVB-S2, base-band scrambler | $1 + x^{14} + x^{15}$, initial content `100101010000000` | `[15, 14]` or `"1 + x^14 + x^15"` | `"100101010000000"` |
| ITU-T O.150, PRBS9 | $x^9 + x^5 + 1$, all ones | `[9, 5]` or `"x^9 + x^5 + 1"` | `None` |

At each step, the register sums (mod 2) its tapped cells, outputs this bit and shifts it in:
$s[k] = s[k - t_1] \oplus s[k - t_2] \oplus \dots$ for the taps $t_1, t_2, \dots$ The first
bit of the sequence is the first one the register computes.

Some standards draw the register the other way, as a Galois register: its last cell
$c_{m-1}$ is output, goes back to the first cell $c_0$ and, through an exclusive or, into each
cell $c_t$ of a tap. Give it as written with `form="galois"`, its seed from $c_0$ to
$c_{m-1}$; the whitening of Bluetooth Low Energy, for instance:

| Register | Written in the standard | Polynomial | Seed | Form |
|----------|-------------------------|------------|------|------|
| Bluetooth LE, whitening | $x^7 + x^4 + 1$, position 0 at 1, positions 1 to 6 the channel index | `[7, 4]` | `"1" + f"{channel:06b}"` | `"galois"` |

## Scrambling and descrambling

A frame of identical bits has no transition, which a receiver needs to keep its timing, and
a spectrum made of lines. The scrambler adds the bits of a sequence to the data; the
descrambler adds them again, which gives the data back. With `soft=True`, the descrambler
changes the sign of soft values (LLR) instead, so that it can sit between the demodulator and
the decoder:

```python
--8<-- "scrambling.py:scramble"
```

By default the sequence starts again at each frame (`per_frame=True`), as for a scrambler
aligned on the frames of a standard: the bits are then computed once, and the module is
replicable (several threads of a sequence or of a pipeline stage). With `per_frame=False`,
the sequence goes on from frame to frame, and `reset()` starts it again.

## Self-synchronizing scrambler

With `self_sync=True`, the register of the scrambler holds the bits it sends, not a sequence
of its own: $y[k] = x[k] \oplus y[k - t_1] \oplus y[k - t_2] \oplus \dots$ The descrambler
reads the same bits on the line, $x[k] = y[k] \oplus y[k - t_1] \oplus \dots$, so it needs no
synchronization: whatever its seed, only its first $m$ bits are wrong. In exchange, an error
on the line comes out once more for each tap. This is the scrambler of 802.11b, of 64b/66b
($1 + x^{39} + x^{58}$) and of many modems. It processes hard bits:

```python
--8<-- "scrambling.py:self_sync"
```

## Barker codes

[`barker`](../reference/bitseq.md#r4dio.bitseq.barker) gives the Barker code of a length
(2, 3, 4, 5, 7, 11 or 13): $\pm 1$ chips whose autocorrelation has sidelobes of 1 at most.
Each symbol is spread over the chips; the matched filter, the code time-reversed, peaks once per
symbol with the sign of the symbol:

```python
--8<-- "scrambling.py:barker"
```

## Sources

A PRBS, and the pseudo-random sequence of 5G NR: a Gold sequence of two registers of 31 cells.
TS 38.211 gives it as a recurrence on $x(n)$ whose first 31 values are the seeds; here, the
registers hold $x(30), \dots, x(0)$, so that the sequence starts at $x(31)$ and 31 bits fewer
are skipped:

```python
--8<-- "scrambling.py:sources"
```
