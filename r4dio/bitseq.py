r"""Binary sequences of linear feedback shift registers (LFSR): m-sequences, Gold sequences, the
additive scrambler that they drive, and the self-synchronizing scrambler; and the Barker codes.

A register is written as in the standards, with no standard built in:

- its **polynomial** is the list of the exponents of its taps, without the constant term:
  `[15, 14]` for $1 + x^{14} + x^{15}$ (DVB-S2), `[9, 5]` for $x^9 + x^5 + 1$ (PRBS9); or the
  polynomial itself, as a string: `"1 + x^14 + x^15"` (`x**14` too, the terms in any order);
- its **seed** is the initial content of the register, a string of bits from the first cell
  to the last: `"100101010000000"` (DVB-S2). By default, all ones.

At each step, the register computes the sum (mod 2) of its tapped cells, outputs it and shifts
it in:

$$b = r_{t_1} \oplus r_{t_2} \oplus \dots, \qquad (r_1, r_2, \dots, r_m) \leftarrow (b, r_1, \dots, r_{m-1})$$

that is, $s[k] = s[k - t_1] \oplus s[k - t_2] \oplus \dots$: the cell $r_i$ holds the bit
output $i$ steps before (a Fibonacci register).

Some standards draw the other form, a Galois register (`form="galois"`): cells
$c_0, \dots, c_{m-1}$, the last one is output and goes back to $c_0$, and through an exclusive
or into each cell $c_t$ of a tap $t < m$:

$$o = c_{m-1}, \qquad c_t \leftarrow c_{t-1} \oplus o \ (\text{taps}), \qquad c_i \leftarrow c_{i-1} \ (\text{others}), \qquad c_0 \leftarrow o$$

Its seed is then $c_0 \dots c_{m-1}$. Both forms give the same sequences, with the reciprocal
polynomial: R4DIO converts the register, the kernel is the same.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence, Union

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import register

Taps = Union[Sequence[int], str]

_DTYPES = ("int8", "int32", "float32", "float64")


_TERM = re.compile(r"^(?:1|x(?:\s*(?:\^|\*\*)\s*(\d+))?)$")


def _parse(text: str) -> list[int]:
    """Taps of a polynomial written as a string, "1 + x^14 + x^15" (or x**14, in any order)."""
    exps = []
    for term in text.lower().replace(" ", "").split("+"):
        match = _TERM.match(term)
        if not match:
            raise ValueError(f"cannot read the term '{term}' of the polynomial {text!r}: write it as \"1 + x^14 + x^15\".")
        exps.append(0 if term == "1" else int(match.group(1) or 1))
    if 0 not in exps:
        raise ValueError(f"the polynomial of a register has the constant term 1, as in \"1 + x^14 + x^15\", got {text!r}.")
    if len(set(exps)) != len(exps):
        raise ValueError(f"the terms of the polynomial {text!r} are distinct.")
    return [e for e in exps if e]


_FORMS = ("fibonacci", "galois")


def _register(taps: Union[Taps, str], seed: Optional[str], form: str = "fibonacci") -> tuple[int, int]:
    """Polynomial and seed of the C++ kernel (recurrence s[k + m] = sum g_i s[k + i], seed =
    its first m bits) of a register given by its taps (or its polynomial as a string), its
    initial content and its form."""
    if form not in _FORMS:
        raise ValueError(f"the form of a register is 'fibonacci' or 'galois', got {form!r}.")
    if isinstance(taps, str):
        taps = _parse(taps)
    if not isinstance(taps, (list, tuple)) or not all(isinstance(t, int) and not isinstance(t, bool) for t in taps):
        raise ValueError(
            f"a polynomial is the list of the exponents of its taps, such as [15, 14], or a string, such as "
            f"\"1 + x^14 + x^15\", got {taps!r}."
        )
    taps = [int(t) for t in taps]
    if not taps or len(set(taps)) != len(taps) or any(t < 1 for t in taps):
        raise ValueError(f"the exponents of the taps are distinct and at least 1, such as [15, 14], got {taps}.")
    m = max(taps)
    if m > 63:
        raise ValueError(f"the degree of a register has to be at most 63, got {m}.")
    if seed is None:
        r = [1] * m
    else:
        if not isinstance(seed, str) or len(seed) != m or set(seed) - {"0", "1"}:
            raise ValueError(f"the seed is the content of the {m} cells of the register, a string of {m} bits, got {seed!r}.")
        r = [int(c) for c in seed]
    if not any(r):
        raise ValueError("the seed has to hold at least one 1: a register of zeros outputs only zeros.")
    if form == "galois":
        # its m first bits, then the Fibonacci register of the reciprocal polynomial that goes on with them
        c, first = list(r), []
        for _ in range(m):
            o = c[m - 1]
            first.append(o)
            c = [o] + [c[i - 1] ^ (o if i in taps else 0) for i in range(1, m)]
        recip = [m] + [m - t for t in taps if t != m]
        return (1 << m) | sum(1 << (m - t) for t in recip), sum(b << i for i, b in enumerate(first))
    s = r[::-1]  # the bits output before: s[-m] ... s[-1]
    for _ in range(m):
        s.append(sum(s[-t] for t in taps) % 2)
    poly = (1 << m) | sum(1 << (m - t) for t in taps)
    return poly, sum(b << i for i, b in enumerate(s[m:]))


def _spec(polynomial, seed, form: str = "fibonacci") -> tuple[list[int], list[int]]:
    """Kernel polynomials and seeds of one register (taps, seed) or of two (a pair of each)."""
    if isinstance(polynomial, (list, tuple)) and polynomial and all(isinstance(p, (list, tuple, str)) for p in polynomial):
        regs = list(polynomial)
        seeds = [None] * len(regs) if seed is None else list(seed)
        if isinstance(seed, str) or len(seeds) != len(regs):
            raise ValueError(f"give one seed per register: {len(regs)} polynomials, seeds {seed!r}.")
    else:
        regs, seeds = [polynomial], [seed]
    pairs = [_register(t, s, form) for t, s in zip(regs, seeds)]
    return [p for p, _ in pairs], [s for _, s in pairs]


def _source(n, polys, seeds, skip, per_frame, dtype, n_frames) -> spu.Socket:
    if dtype not in _DTYPES:
        raise TypeError(f"the dtype of the bits is one of {', '.join(_DTYPES)}, got {dtype}.")
    if n < 1 or n_frames < 1 or skip < 0:
        raise ValueError("'n' and 'n_frames' have to be positive, 'skip' non-negative.")
    mdl = getattr(_cpp, f"LFSR_source_{dtype}")(int(n), polys, seeds, int(skip), bool(per_frame))
    mdl.n_frames = int(n_frames)
    register(mdl.generate)
    return mdl.generate()


def lfsr(
    n: int,
    polynomial: Taps,
    seed: Optional[str] = None,
    skip: int = 0,
    per_frame: bool = False,
    dtype: str = "int32",
    n_frames: int = 1,
    form: str = "fibonacci",
) -> spu.Socket:
    """Source of the bits of a linear feedback shift register (PRBS, m-sequence).

    $$s[k] = s[k - t_1] \\oplus s[k - t_2] \\oplus \\dots$$

    for the taps $t_1, t_2, \\dots$ of the polynomial. A primitive polynomial of degree $m$
    gives a sequence of period $2^m - 1$ (an m-sequence), with any seed but zeros.

    Args:
        n: number of bits per frame.
        polynomial: the exponents of the taps, as in the standards, without the constant term:
            `[9, 5]` for $x^9 + x^5 + 1$; or the polynomial as a string, `"x^9 + x^5 + 1"`.
            The highest exponent is the length $m \\leq 63$ of the register.
        seed: initial content of the register, a string of $m$ bits from the first cell to
            the last, not all zeros; `None` for all ones.
        skip: number of bits dropped at the start.
        per_frame: `True` to start the sequence again at each frame (the same bits in every
            frame), `False` to go on from frame to frame.
        dtype: `"int8"`, `"int32"`, `"float32"` or `"float64"`; the bits are 0 or 1.
        n_frames: number of frames per execution.
        form: `"fibonacci"` (the register above) or `"galois"`: the register drawn the other
            way (see the [module](../reference/bitseq.md)), its seed from $c_0$ to $c_{m-1}$.

    Returns:
        The output socket of the task `generate`, `n` bits per frame.

    Raises:
        ValueError: `n` or `n_frames` not positive, negative `skip`, taps not distinct, below
            1 or above 63, a string polynomial unreadable or without its constant term 1, seed
            not a string of $m$ bits or all zeros, unknown form.
        TypeError: unknown dtype.

    Notes:
        Module `LFSR_source_<dtype>`, task `generate`, socket `out`. Replicable with
        `per_frame=True` (its bits are computed once); otherwise not, and `reset()` starts
        the sequence again. The first bit is the first one the register computes, from its seed.

    Examples:
        >>> s = r4.lfsr(10, [3, 2])  # x^3 + x^2 + 1, all ones: period 7
        >>> print(s.numpy)
        [[0 0 1 0 1 1 1 0 0 1]]
        >>> print(r4.lfsr(10, "x^3 + x^2 + 1").numpy)  # the same register
        [[0 0 1 0 1 1 1 0 0 1]]
        >>> print(r4.lfsr(10, [3, 1], "111", form="galois").numpy)  # x^3 + x + 1, a Galois register
        [[1 1 0 0 1 0 1 1 1 0]]
    """
    polys, seeds = _spec(polynomial, seed, form)
    return _source(n, polys, seeds, skip, per_frame, dtype, n_frames)


def gold(
    n: int,
    polynomials: tuple[Taps, Taps],
    seeds: Optional[tuple[str, str]] = None,
    skip: int = 0,
    per_frame: bool = False,
    dtype: str = "int32",
    n_frames: int = 1,
    form: str = "fibonacci",
) -> spu.Socket:
    """Source of the bits of a Gold sequence: the sum of the sequences of two registers.

    $$c[k] = s_1[k + K] \\oplus s_2[k + K]$$

    where $s_1$ and $s_2$ are the sequences of [`lfsr`][r4dio.bitseq.lfsr] and $K$ is
    `skip`. With a preferred pair of polynomials, the seeds give a family of sequences of low
    cross-correlation (scrambling and spreading codes, cell or user identities).

    Args:
        n: number of bits per frame.
        polynomials: the two registers, as in [`lfsr`][r4dio.bitseq.lfsr]: such as
            `([5, 2], [5, 4, 3, 2])` or `("1 + x^2 + x^5", "1 + x^2 + x^3 + x^4 + x^5")`.
        seeds: the initial contents of the two registers, strings of bits; `None` for all ones.
        skip: $K$, the number of bits dropped at the start.
        per_frame: `True` to start the sequence again at each frame, `False` to go on.
        dtype: `"int8"`, `"int32"`, `"float32"` or `"float64"`; the bits are 0 or 1.
        n_frames: number of frames per execution.
        form: the form of the two registers, as in [`lfsr`][r4dio.bitseq.lfsr].

    Returns:
        The output socket of the task `generate`, `n` bits per frame.

    Raises:
        ValueError: as [`lfsr`][r4dio.bitseq.lfsr], or not two registers.
        TypeError: unknown dtype.

    Notes:
        Module `LFSR_source_<dtype>`, task `generate`, socket `out`; replicable with
        `per_frame=True`. For instance, the pseudo-random sequence of 5G NR (TS 38.211, 5.2.1),
        whose registers hold $x(30), \\dots, x(0)$ and whose first 31 bits are their seeds, is
        `gold(n, ([31, 28], [31, 30, 29, 28]), ("0" * 30 + "1", f"{c_init:031b}"), skip=1600 - 31)`.

    Examples:
        >>> c = r4.gold(12, ([5, 2], [5, 4, 3, 2]), ("00001", "10011"))  # a preferred pair
        >>> print(c.numpy)
        [[1 0 0 1 1 1 1 0 0 1 1 1]]
    """
    if not (isinstance(polynomials, (list, tuple)) and len(polynomials) == 2
            and all(isinstance(p, (list, tuple, str)) for p in polynomials)):
        raise ValueError(f"a Gold sequence has two registers, such as ([5, 2], [5, 4, 3, 2]), got {polynomials!r}.")
    polys, seeds = _spec(list(polynomials), seeds, form)
    return _source(n, polys, seeds, skip, per_frame, dtype, n_frames)


def _self_scrambler(x, polynomial, seed, skip, soft, per_frame, task) -> spu.Socket:
    if soft:
        raise ValueError("the self-synchronizing scrambler processes hard bits (0 or 1): 'soft' has to be False.")
    if skip:
        raise ValueError("'skip' has no meaning for the self-synchronizing scrambler: its register holds the bits sent.")
    if isinstance(polynomial, (list, tuple)) and polynomial and all(isinstance(p, (list, tuple, str)) for p in polynomial):
        raise ValueError("the self-synchronizing scrambler has one register: give one polynomial, such as [7, 4].")
    _register(polynomial, None)  # checks the taps
    taps = _parse(polynomial) if isinstance(polynomial, str) else [int(t) for t in polynomial]
    m = max(taps)
    if seed is None:
        seed = "1" * m
    if not isinstance(seed, str) or len(seed) != m or set(seed) - {"0", "1"}:
        raise ValueError(f"the seed is the content of the {m} cells of the register, a string of {m} bits, got {seed!r}.")
    n_frames = x.task.module.n_frames
    mdl = getattr(_cpp, f"Self_scrambler_{x.dtype.name}")(
        x.n_elmts // n_frames,
        sum(1 << (t - 1) for t in taps),
        m,
        sum(int(c) << i for i, c in enumerate(seed)),
        bool(per_frame),
        task == "descramble",
    )
    mdl.n_frames = n_frames
    register(getattr(mdl, task))
    return getattr(mdl, task)(x)


def _scrambler(x, polynomial, seed, skip, soft, per_frame, task, self_sync=False, form="fibonacci") -> spu.Socket:
    dtype = x.dtype.name
    if dtype not in _DTYPES:
        raise TypeError(f"the scrambler processes {', '.join(_DTYPES)} sockets, '{x.name}' is {dtype}.")
    if skip < 0:
        raise ValueError(f"'skip' has to be non-negative, got {skip}.")
    if self_sync:
        return _self_scrambler(x, polynomial, seed, skip, soft, per_frame, task)
    polys, seeds = _spec(polynomial, seed, form)
    n_frames = x.task.module.n_frames
    mdl = getattr(_cpp, f"Scrambler_{dtype}")(
        x.n_elmts // n_frames, polys, seeds, int(skip), bool(per_frame), bool(soft), task
    )
    mdl.n_frames = n_frames
    register(getattr(mdl, task))
    return getattr(mdl, task)(x)


def scramble(
    x: spu.Socket,
    polynomial: Union[Taps, Sequence[Taps]],
    seed: Union[None, str, Sequence[str]] = None,
    skip: int = 0,
    soft: bool = False,
    per_frame: bool = True,
    self_sync: bool = False,
    form: str = "fibonacci",
) -> spu.Socket:
    """Additive scrambler: the bits of an LFSR (or Gold) sequence $s$ flip the data.

    $$y[k] = x[k] \\oplus s[k] \\quad \\text{(bits)}, \\qquad y[k] = (1 - 2 s[k])\\, x[k] \\quad \\text{(soft values)}$$

    Scrambling breaks the long runs of identical bits and spreads the spectrum; the receiver
    applies the same operation, [`descramble`][r4dio.bitseq.descramble], with the same
    sequence. The sequence is the one of [`lfsr`][r4dio.bitseq.lfsr], or of
    [`gold`][r4dio.bitseq.gold] when two polynomials and two seeds are given.

    With `self_sync=True`, the scrambler is self-synchronizing (multiplicative): its register
    holds the last bits sent, and

    $$y[k] = x[k] \\oplus y[k - t_1] \\oplus y[k - t_2] \\oplus \\dots$$

    for the taps $t_1, t_2, \\dots$ The descrambler, $x[k] = y[k] \\oplus y[k - t_1] \\oplus \\dots$,
    needs no synchronization: whatever its seed, it outputs the data after $m$ bits (the degree
    of the polynomial), and an error on the line gives one more error per tap. Hard bits only.

    Args:
        x: socket of bits (0 or 1) or, with `soft=True`, of soft values (LLR, $\\pm 1$
            symbols): `int8`, `int32`, `float32` or `float64`, processed value by value.
        polynomial: the taps of the register, such as `[15, 14]` or `"1 + x^14 + x^15"`, or two
            registers for a Gold sequence.
        seed: the initial content of the register (a string of bits), or a pair of them;
            `None` for all ones.
        skip: number of bits of the sequence dropped at the start.
        soft: `False` for bits ($x \\oplus s$), `True` for soft values (sign changed where
            $s = 1$).
        per_frame: `True` to start the sequence again at each frame (a scrambler aligned on the
            frames), `False` to go on from frame to frame. With `self_sync`, `True` loads the
            seed in the register at each frame.
        self_sync: `True` for the self-synchronizing scrambler (one register, bits, no `skip`).
            Its seed is then the bits sent before the first one: the last one first.
        form: the form of the register(s) of the additive scrambler, as in
            [`lfsr`][r4dio.bitseq.lfsr].

    Returns:
        The scrambled socket, same size and dtype.

    Raises:
        ValueError: as [`lfsr`][r4dio.bitseq.lfsr], or negative `skip`; with `self_sync`,
            two registers, `soft=True` or a `skip`.
        TypeError: dtype of `x` other than int8, int32, float32 or float64.

    Notes:
        Module `Scrambler_<dtype>`, task `scramble`, sockets `in` and `out`. Replicable with
        `per_frame=True` (the bits of a frame are computed once); otherwise not, and `reset()`
        starts the sequence again. For instance, the base-band scrambler of DVB-S2 is
        `scramble(x, "1 + x^14 + x^15", "100101010000000")`, and the whitening of Bluetooth
        Low Energy, a Galois register whose cell 0 is 1 and cells 1 to 6 the channel index, is
        `scramble(x, [7, 4], "1" + f"{channel:06b}", form="galois")`. With `self_sync`, module
        `Self_scrambler_<dtype>`, replicable with `per_frame=True`; the scrambler of 802.11b
        (long preamble) is `scramble(x, [7, 4], "1101100", self_sync=True)`.

    Examples:
        >>> x = spu.array(np.zeros(7, dtype=np.int32))
        >>> print(r4.scramble(x, [3, 2]).numpy)  # zeros give the sequence itself
        [[0 0 1 0 1 1 1]]
        >>> print(r4.scramble(x, [3, 2], "100", self_sync=True).numpy)  # y[k] = x[k] ^ y[k-2] ^ y[k-3]
        [[0 1 1 1 0 0 1]]
    """
    return _scrambler(x, polynomial, seed, skip, soft, per_frame, "scramble", self_sync, form)


def descramble(
    x: spu.Socket,
    polynomial: Union[Taps, Sequence[Taps]],
    seed: Union[None, str, Sequence[str]] = None,
    skip: int = 0,
    soft: bool = False,
    per_frame: bool = True,
    self_sync: bool = False,
    form: str = "fibonacci",
) -> spu.Socket:
    """Descrambler: the inverse of [`scramble`][r4dio.bitseq.scramble], with the same sequence.

    An additive scrambler is its own inverse ($x \\oplus s \\oplus s = x$): this is the same
    operation, in a task named `descramble`. With `soft=True`, it descrambles the LLR of the
    demodulator before the decoder. With `self_sync=True`, it inverts the self-synchronizing
    scrambler, $x[k] = y[k] \\oplus y[k - t_1] \\oplus \\dots$: its seed does not have to be the
    one of the scrambler, only its $m$ first bits depend on it.

    Args:
        x: scrambled socket: bits, or soft values with `soft=True`.
        polynomial: the taps of the register, or of two registers for a Gold sequence.
        seed: the initial content of the register, or a pair of them; `None` for all ones.
        skip: number of bits of the sequence dropped at the start.
        soft: `False` for bits, `True` for soft values.
        per_frame: `True` to start the sequence again at each frame, `False` to go on.
        self_sync: `True` for the self-synchronizing descrambler (one register, bits).
        form: the form of the register(s), as in [`lfsr`][r4dio.bitseq.lfsr].

    Returns:
        The descrambled socket, same size and dtype.

    Raises:
        ValueError: as [`lfsr`][r4dio.bitseq.lfsr], or negative `skip`; with `self_sync`,
            two registers, `soft=True` or a `skip`.
        TypeError: dtype of `x` other than int8, int32, float32 or float64.

    Notes:
        Module `Scrambler_<dtype>` (`Self_scrambler_<dtype>` with `self_sync`), task
        `descramble`, sockets `in` and `out`; replicable with `per_frame=True`.

    Examples:
        >>> b = spu.array(np.array([1, 1, 0, 1, 0, 0, 1], dtype=np.int32))
        >>> y = r4.descramble(r4.scramble(b, [3, 2]), [3, 2])
        >>> print(y.numpy)
        [[1 1 0 1 0 0 1]]
        >>> z = r4.scramble(b, [3, 2], "101", self_sync=True)
        >>> print(r4.descramble(z, [3, 2], "000", self_sync=True).numpy)  # another seed: 3 bits differ
        [[0 0 1 1 0 0 1]]
    """
    return _scrambler(x, polynomial, seed, skip, soft, per_frame, "descramble", self_sync, form)


_BARKER = {
    2: [1, -1],
    3: [1, 1, -1],
    4: [1, 1, -1, 1],
    5: [1, 1, 1, -1, 1],
    7: [1, 1, 1, -1, -1, 1, -1],
    11: [1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1],
    13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
}


def barker(n: int) -> np.ndarray:
    """The Barker code of length $n$: $\\pm 1$ chips whose aperiodic autocorrelation has
    sidelobes of magnitude at most 1.

    $$\\left|\\sum_{i=0}^{n-1-k} b[i]\\, b[i+k]\\right| \\leq 1, \\quad 0 < k < n$$

    The codes exist for $n$ = 2, 3, 4, 5, 7, 11 and 13 (for 2 and 4, one of the two codes).
    They spread the symbols of a direct-sequence spread spectrum link (802.11b at 1 and
    2 Mbit/s, length 11) and compress radar pulses. To spread, repeat each symbol over the
    chips; to despread, filter by the time-reversed code (the matched filter): with
    $L$ samples per chip, `r4.fir(x, np.repeat(barker(n)[::-1], L))` peaks once per symbol.

    Args:
        n: the length of the code: 2, 3, 4, 5, 7, 11 or 13.

    Returns:
        A numpy array of $n$ values $\\pm 1$ (`int8`).

    Raises:
        ValueError: no Barker code of this length.

    Notes:
        A plain array, not a task: give it to [`fir`][r4dio.fir] to despread, or repeat it
        with numpy to spread.

    Examples:
        >>> b = r4.bitseq.barker(11)  # the code of 802.11b
        >>> print(b)
        [ 1 -1  1  1 -1  1  1  1 -1 -1 -1]
        >>> print(np.correlate(b, b, "full")[10:])  # n at 0, then sidelobes of 0 or -1
        [11  0 -1  0 -1  0 -1  0 -1  0 -1]
    """
    if n not in _BARKER:
        raise ValueError(f"the Barker codes have a length of 2, 3, 4, 5, 7, 11 or 13, got {n}.")
    return np.array(_BARKER[n], dtype=np.int8)
