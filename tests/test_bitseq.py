"""LFSR and Gold sequences, additive scrambler: against a Python reference of the recurrence and
against the modules they replace (Source_LFSR of qpsk, Scrambler_BB of dvbs2, Scrambler_Gold of
pyaf), ported to Python here line by line."""

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

DTYPES = ["int8", "int32", "float32", "float64"]


def _ref(taps, seed, n, skip=0):
    """The register as the standards describe it: b = sum of the tapped cells, output and shifted
    in; seed = its cells r_1 ... r_m (all ones if None)."""
    m = max(taps)
    r = [1] * m if seed is None else [int(c) for c in seed]
    out = []
    for _ in range(n + skip):
        b = sum(r[t - 1] for t in taps) % 2
        out.append(b)
        r = [b] + r[:-1]
    return np.array(out[skip:])


def _register_of(bits, taps):
    """Seed of the register that outputs `bits`: the m bits before them, by the recurrence run
    backwards, o[k - m] = o[k] + sum of o[k - t] over the other taps."""
    m = max(taps)
    o = {i: int(b) for i, b in enumerate(bits[:m])}
    for k in range(m - 1, -1, -1):
        o[k - m] = (o[k] + sum(o[k - t] for t in taps if t != m)) % 2
    return "".join(str(o[-i]) for i in range(1, m + 1))


def _berlekamp_massey(s):
    """Shortest linear recurrence of the bits s: the taps of its register."""
    s = list(s)
    c, b, L, m = [1], [1], 0, 1
    for n in range(len(s)):
        d = s[n]
        for i in range(1, L + 1):
            d ^= c[i] & s[n - i]
        if d == 0:
            m += 1
            continue
        t = c[:]
        c = c + [0] * (len(b) + m - len(c))
        for i, bi in enumerate(b):
            c[i + m] ^= bi
        if 2 * L <= n:
            L, b, m = n + 1 - L, t, 1
        else:
            m += 1
    # s[n] = sum of c_i s[n - i]: the taps of the register
    return [i for i in range(L, 0, -1) if i < len(c) and c[i]]


# ---------------------------------------------------------------- lfsr, gold


@pytest.mark.parametrize("dtype", DTYPES)
def test_lfsr_matches_the_register(dtype):
    taps, seed = [10, 7], "1011001110"
    y = r4.lfsr(1000, taps, seed, dtype=dtype)
    assert y.dtype.name == dtype
    np.testing.assert_array_equal(y.numpy[0], _ref(taps, seed, 1000))


@pytest.mark.parametrize("taps", [[2, 1], [7, 6], [7, 1], [9, 5], [15, 14], [31, 28], [31, 30, 29, 28], [63, 62]])
def test_lfsr_every_gap_between_taps(taps):
    """The kernel computes m - t bits per step (t: the second highest tap): from 1 to m - 1."""
    np.testing.assert_array_equal(r4.lfsr(300, taps).numpy[0], _ref(taps, None, 300))


def test_m_sequence_period_and_balance():
    """A primitive polynomial of degree m: period 2^m - 1, 2^(m-1) ones per period."""
    m = 9
    y = r4.lfsr(2 * (2**m - 1), [9, 5]).numpy[0]  # PRBS9 of ITU-T O.150
    period = 2**m - 1
    np.testing.assert_array_equal(y[:period], y[period:])
    assert y[:period].sum() == 2 ** (m - 1)
    assert all(not np.array_equal(y[:period], np.roll(y[:period], k)) for k in range(1, 50))


def test_frames_go_on_or_restart():
    taps, seed = [7, 6], "0000011"
    on = r4.lfsr(50, taps, seed, n_frames=3)
    np.testing.assert_array_equal(on.numpy.ravel(), _ref(taps, seed, 150))
    on.task.exec()  # second execution: the next 150 bits
    np.testing.assert_array_equal(on.numpy.ravel(), _ref(taps, seed, 150, skip=150))
    on.task.module.reset()
    on.task.exec()
    np.testing.assert_array_equal(on.numpy.ravel(), _ref(taps, seed, 150))
    again = r4.lfsr(50, taps, seed, per_frame=True, n_frames=3)
    np.testing.assert_array_equal(again.numpy, np.tile(_ref(taps, seed, 50), (3, 1)))


def test_skip():
    np.testing.assert_array_equal(r4.lfsr(40, [5, 3], "10110", skip=13).numpy[0], _ref([5, 3], "10110", 40, skip=13))


def test_gold_is_the_sum_of_two_lfsr():
    p1, p2, s1, s2 = [10, 3], [10, 8, 3, 2], "0000000001", "0001100101"
    y = r4.gold(500, (p1, p2), (s1, s2), skip=21)
    np.testing.assert_array_equal(y.numpy[0], _ref(p1, s1, 500, 21) ^ _ref(p2, s2, 500, 21))
    np.testing.assert_array_equal(r4.gold(50, (p1, p2)).numpy[0], _ref(p1, None, 50) ^ _ref(p2, None, 50))


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (([3, 0],), "at least 1"),
        (([64, 1],), "at most 63"),
        (([3, 1], "000"), "at least one 1"),
        (([3, 1], "0101"), "string of 3 bits"),
        (([3, 1], 5), "string of 3 bits"),
        (([3, 1], "012"), "string of 3 bits"),
        (([3, 1, 1],), "distinct"),
        ((0b1011,), "list of the exponents"),
    ],
)
def test_invalid_polynomial_or_seed(args, match):
    with pytest.raises(ValueError, match=match):
        r4.lfsr(10, *args)


def test_invalid_arguments():
    with pytest.raises(TypeError, match="dtype"):
        r4.lfsr(10, [3, 1], dtype="complex64")
    with pytest.raises(ValueError, match="positive"):
        r4.lfsr(0, [3, 1])
    with pytest.raises(ValueError, match="two registers"):
        r4.gold(10, [3, 1])
    with pytest.raises(ValueError, match="one seed per register"):
        r4.gold(10, ([3, 1], [3, 2]), "101")
    with pytest.raises(TypeError, match="int8, int32"):
        r4.scramble(spu.array(np.zeros(4, dtype=np.uint64)), [3, 1])


def _galois_ref(taps, seed, n):
    """Galois register: c[m-1] is output, goes back to c[0] and into each c[t] of a tap t < m."""
    m = max(taps)
    c = [int(b) for b in seed] if seed else [1] * m
    out = []
    for _ in range(n):
        o = c[m - 1]
        out.append(o)
        c = [o] + [c[i - 1] ^ (o if i in taps else 0) for i in range(1, m)]
    return np.array(out)


@pytest.mark.parametrize(("taps", "seed"), [([7, 4], "1100101"), ([3, 1], None), ([15, 14, 3], "100101010000001"),
                                            ([31, 28], "0" * 30 + "1"), ([63, 62], "1" + "0" * 62)])
def test_lfsr_galois(taps, seed):
    np.testing.assert_array_equal(r4.lfsr(500, taps, seed, form="galois").numpy[0], _galois_ref(taps, seed, 500))


def test_galois_is_the_reciprocal_fibonacci():
    """The same m-sequence, shifted: x^7 + x^4 + 1 drawn as a Galois register, x^7 + x^3 + 1 as a Fibonacci one."""
    g = r4.lfsr(254, [7, 4], "1000000", form="galois").numpy[0]
    f = r4.lfsr(127, [7, 3]).numpy[0]
    assert any(np.array_equal(g[k : k + 127], f) for k in range(127))


def test_ble_whitening_is_a_galois_register():
    """Bluetooth Low Energy (Vol 6, Part B, 3.2): cell 0 at 1, cells 1 to 6 the channel index, MSB first."""
    for ch in (0, 17, 37, 39):
        w = r4.lfsr(127, [7, 4], "1" + f"{ch:06b}", form="galois").numpy[0]
        np.testing.assert_array_equal(w, _galois_ref([7, 4], "1" + f"{ch:06b}", 127))
    x = spu.array(np.zeros(64, dtype=np.int32))
    np.testing.assert_array_equal(r4.scramble(x, [7, 4], "1100101", form="galois").numpy[0], _galois_ref([7, 4], "1100101", 64))
    g = r4.gold(40, ([5, 2], [5, 4, 3, 2]), ("00001", "10011"), form="galois").numpy[0]
    np.testing.assert_array_equal(g, _galois_ref([5, 2], "00001", 40) ^ _galois_ref([5, 4, 3, 2], "10011", 40))


def test_invalid_form():
    with pytest.raises(ValueError, match="'fibonacci' or 'galois'"):
        r4.lfsr(10, [3, 2], form="other")


# ---------------------------------------------------------------- scrambler


@pytest.mark.parametrize("dtype", DTYPES)
def test_scramble_bits(dtype):
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 300).astype(dtype)
    exps, seed = [11, 9], "10110100101"
    y = r4.scramble(spu.array(bits), exps, seed)
    assert y.dtype.name == dtype
    np.testing.assert_array_equal(y.numpy[0], bits.astype(int) ^ _ref(exps, seed, 300))
    z = r4.descramble(y, exps, seed)
    assert z.task.name == "descramble"
    np.testing.assert_array_equal(z.numpy[0], bits)


@pytest.mark.parametrize("dtype", ["int8", "float32", "float64"])
def test_scramble_soft_values(dtype):
    llr = np.linspace(-3, 3, 64).astype(dtype)
    y = r4.scramble(spu.array(llr), [6, 5], "001001", soft=True)
    np.testing.assert_array_equal(y.numpy[0], llr * (1 - 2 * _ref([6, 5], "001001", 64)).astype(dtype))


def test_scramble_gold():
    p, s = ([7, 4], [7, 6, 5, 4]), ("0000001", "0101011")
    bits = np.zeros(100, dtype=np.int32)
    y = r4.scramble(spu.array(bits), p, s, skip=5)
    np.testing.assert_array_equal(y.numpy[0], r4.gold(100, p, s, skip=5).numpy[0])


def test_scramble_frames():
    x = spu.array(np.zeros((3, 20), dtype=np.int32))
    per_frame = r4.scramble(x, [5, 3])
    np.testing.assert_array_equal(per_frame.numpy, np.tile(_ref([5, 3], None, 20), (3, 1)))
    going_on = r4.scramble(x, [5, 3], per_frame=False)
    np.testing.assert_array_equal(going_on.numpy.ravel(), _ref([5, 3], None, 60))


@pytest.mark.parametrize("n_threads", [1, 3])
def test_scrambler_threads(no_auto_exec, n_threads):
    """per_frame: replicable, every thread gives the same frames."""
    d = np.random.default_rng(3).integers(0, 2, 64).astype(np.int32)
    x = spu.array(d)
    fin = spu.finalizer(64, dtype=spu.int32)
    fin.finalize(r4.scramble(x, [7, 6]))
    seq = spu.Sequence(x.task, fin.finalize, n_threads)
    seq.exec_n_times(4)
    for modules in seq.get_modules_per_threads():
        f = next(m for m in modules if m.name == "Finalizer")
        np.testing.assert_array_equal(np.array(f.final_data)[0], d ^ _ref([7, 6], None, 64))


def test_not_replicable_when_going_on():
    y = r4.scramble(spu.array(np.zeros(8, dtype=np.int32)), [3, 1], per_frame=False)
    assert not y.task.replicable
    assert r4.scramble(spu.array(np.zeros(8, dtype=np.int32)), [3, 1]).task.replicable


# ---------------------------------------------------------------- self-synchronizing scrambler


def _self_ref(taps, seed, bits, inverse):
    """y[k] = x[k] ^ y[k - t]... (or x[k] = y[k] ^ y[k - t]...), the register holding the bits on the line."""
    line = [int(c) for c in seed][::-1]  # ..., y[-2], y[-1]
    out = []
    for b in bits:
        f = 0
        for t in taps:
            f ^= line[-t]
        y = int(b) if inverse else int(b) ^ f
        out.append(int(b) ^ f if inverse else y)
        line.append(y)
    return np.array(out)


@pytest.mark.parametrize("dtype", DTYPES)
def test_self_sync_scramble(dtype):
    bits = np.random.default_rng(4).integers(0, 2, 300).astype(dtype)
    y = r4.scramble(spu.array(bits), [7, 4], "1101100", self_sync=True)
    assert y.dtype.name == dtype and y.task.name == "scramble"
    np.testing.assert_array_equal(y.numpy[0], _self_ref([7, 4], "1101100", bits, False))
    z = r4.descramble(y, [7, 4], "1101100", self_sync=True)
    assert z.task.name == "descramble"
    np.testing.assert_array_equal(z.numpy[0], bits)


def test_self_sync_needs_no_synchronization():
    """Any seed: the m first bits only are wrong; an error on the line gives one more error per tap."""
    bits = np.random.default_rng(5).integers(0, 2, 200).astype(np.int32)
    y = r4.scramble(spu.array(bits), "1 + x^18 + x^23", self_sync=True).numpy[0].copy()
    z = r4.descramble(spu.array(y), [23, 18], "0" * 23, self_sync=True).numpy[0]
    np.testing.assert_array_equal(z[23:], bits[23:])
    y[100] ^= 1
    z = r4.descramble(spu.array(y), [23, 18], self_sync=True).numpy[0]
    np.testing.assert_array_equal(np.flatnonzero(z[23:] != bits[23:]) + 23, [100, 118, 123])


def test_self_sync_802_11b_preamble():
    """The 128 ones of the SYNC field and the SFD 0xF3A0 of 802.11b, as they are sent (17.2.4)."""
    sfd = np.unpackbits(np.array([0xA0, 0xF3], np.uint8), bitorder="little")
    x = spu.array(np.r_[np.ones(128), sfd].astype(np.int32))
    y = r4.scramble(x, [7, 4], "1101100", self_sync=True).numpy[0]
    # the bits of the SYNC field, from the scrambler of the standard (1101100 from z^-1 to z^-7)
    assert "".join(map(str, y[-64:])) == "1101011100100011100000001111000100001101001101100000100101001001"


def test_self_sync_frames():
    bits = np.random.default_rng(6).integers(0, 2, (4, 30)).astype(np.int32)
    going_on = r4.scramble(spu.array(bits), [5, 3], self_sync=True, per_frame=False)
    assert not going_on.task.replicable
    np.testing.assert_array_equal(going_on.numpy.ravel(), _self_ref([5, 3], "11111", bits.ravel(), False))
    per_frame = r4.scramble(spu.array(bits), [5, 3], self_sync=True)
    assert per_frame.task.replicable
    np.testing.assert_array_equal(per_frame.numpy, [_self_ref([5, 3], "11111", b, False) for b in bits])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"polynomial": ([5, 2], [5, 4, 3, 2])}, "one register"),
        ({"soft": True}, "hard bits"),
        ({"skip": 3}, "skip"),
        ({"seed": "101"}, "string of 5 bits"),
        ({"polynomial": [0, 5]}, "at least 1"),
    ],
)
def test_self_sync_invalid(kwargs, match):
    args = {"polynomial": [5, 3]} | kwargs
    with pytest.raises(ValueError, match=match):
        r4.scramble(spu.array(np.zeros(10, dtype=np.int32)), self_sync=True, **args)


# ---------------------------------------------------------------- the modules replaced


def _qpsk_source_lfsr(n, seed, polynomial):
    """Source_LFSR of qpsk (a Galois register, shifted to the right)."""
    state, out = seed, []
    for _ in range(n):
        out.append(state & 1)
        fb = state & 1
        state >>= 1
        if fb:
            state ^= polynomial
    return np.array(out)


def test_same_as_qpsk_source_lfsr():
    """The parameters of the qpsk example (a Galois register): the same bits, with the taps of
    its recurrence and the register that comes before its first bits."""
    old = _qpsk_source_lfsr(5000, 0x400007, 0x10400007)
    taps = _berlekamp_massey(old[:400])
    np.testing.assert_array_equal(r4.lfsr(5000, taps, _register_of(old, taps)).numpy[0], old)


def _dvbs2_scrambler_bb(x):
    """Scrambler_BB of dvbs2 (base band, DVB-S2), restarted at each frame."""
    lfsr = [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    out = []
    for xi in x:
        feedback = (lfsr[14] + lfsr[13]) % 2
        lfsr = [lfsr[-1]] + lfsr[:-1]
        lfsr[0] = feedback
        out.append((xi + feedback) % 2)
    return np.array(out)


def test_same_as_dvbs2_scrambler_bb():
    bits = np.random.default_rng(4).integers(0, 2, (2, 600)).astype(np.int32)
    y = r4.scramble(spu.array(bits), [15, 14], "100101010000000")  # as written in EN 302 307
    for f in range(2):
        np.testing.assert_array_equal(y.numpy[f], _dvbs2_scrambler_bb(bits[f]))


def _pyaf_gold_seq31(n, c_init):
    """_Goldseq31 of Scrambler_Gold of pyaf (pseudo-random sequence of 5G NR)."""
    nc = 1600
    x = [0] * (n + nc)
    y = [0] * (n + nc)
    x[0] = 1
    i = 0
    while c_init > 0:
        y[i] = c_init & 1
        c_init >>= 1
        i += 1
    for k in range(n + nc - 31):
        x[k + 31] = (x[k + 3] + x[k]) % 2
        y[k + 31] = (y[k + 3] + y[k + 2] + y[k + 1] + y[k]) % 2
    return np.array([(x[k + nc] + y[k + nc]) % 2 for k in range(n)])


def test_same_as_pyaf_scrambler_gold():
    n, c_init = 864, 0x1234567
    seq = _pyaf_gold_seq31(n, c_init)
    nr = (([31, 28], [31, 30, 29, 28]), ("0" * 30 + "1", f"{c_init:031b}"))  # TS 38.211, 5.2.1
    bits = np.random.default_rng(5).integers(0, 2, n).astype(np.int32)
    np.testing.assert_array_equal(r4.scramble(spu.array(bits), *nr, skip=1600 - 31).numpy[0], (bits + seq) % 2)
    llr = np.random.default_rng(6).standard_normal(n).astype(np.float32)  # _descrambleLLR
    y = r4.descramble(spu.array(llr), *nr, skip=1600 - 31, soft=True)
    np.testing.assert_array_equal(y.numpy[0], llr * (1 - 2 * seq).astype(np.float32))


def test_gold_preferred_pair_cross_correlation():
    """A preferred pair of degree 5: the 33 Gold sequences of the family (the two m-sequences
    and their 31 sums) have periodic cross-correlations in {-1, -9, 7}."""
    p1, p2 = [5, 2], [5, 4, 3, 2]
    m1 = r4.lfsr(31, p1).numpy[0]
    m2 = r4.lfsr(31, p2).numpy[0]
    np.testing.assert_array_equal(r4.gold(31, (p1, p2)).numpy[0], m1 ^ m2)
    family = [m1, m2] + [m1 ^ np.roll(m2, -k) for k in range(31)]
    pm = [1 - 2 * f.astype(int) for f in family]
    values = {int(pm[a] @ np.roll(pm[b], k)) for a in range(len(pm)) for b in range(a + 1, len(pm)) for k in range(31)}
    assert values <= {-1, -9, 7}


@pytest.mark.parametrize(
    ("text", "taps"),
    [
        ("1 + x^14 + x^15", [15, 14]),
        ("x^15+x^14+1", [15, 14]),
        ("X**9 + x**5 + 1", [9, 5]),
        ("1 + x + x^3", [3, 1]),
    ],
)
def test_polynomial_as_a_string(text, taps):
    np.testing.assert_array_equal(r4.lfsr(100, text).numpy, r4.lfsr(100, taps).numpy)


def test_polynomials_as_strings_for_gold_and_scramble():
    g = r4.gold(60, ("1 + x^2 + x^5", "1 + x^2 + x^3 + x^4 + x^5"), ("00001", "10011"))
    np.testing.assert_array_equal(g.numpy, r4.gold(60, ([5, 2], [5, 4, 3, 2]), ("00001", "10011")).numpy)
    x = spu.array(np.zeros(40, dtype=np.int32))
    np.testing.assert_array_equal(r4.scramble(x, "1 + x^14 + x^15", "100101010000000").numpy,
                                  r4.scramble(x, [15, 14], "100101010000000").numpy)
    mixed = r4.scramble(x, ([5, 2], "1 + x^2 + x^3 + x^4 + x^5"), ("00001", "10011"))
    np.testing.assert_array_equal(mixed.numpy[0], g.numpy[0][:40])


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("x^14 + x^15", "constant term"),
        ("1 + x^14 + x^14", "distinct"),
        ("1 + 2x^3", "cannot read"),
        ("1 + y^3", "cannot read"),
    ],
)
def test_invalid_polynomial_string(text, match):
    with pytest.raises(ValueError, match=match):
        r4.lfsr(10, text)


# ---------------------------------------------------------------- Barker codes


@pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 11, 13])
def test_barker_sidelobes(n):
    b = r4.bitseq.barker(n).astype(int)
    assert b.dtype.kind == "i" and set(b) <= {-1, 1} and len(b) == n
    c = np.correlate(b, b, "full")
    assert c[n - 1] == n and np.abs(np.delete(c, n - 1)).max() <= 1


def test_barker_despreading():
    chips = r4.bitseq.barker(13).astype(np.float32)
    symbols = np.array([1, -1, 1, 1, -1], dtype=np.float32)
    rx = r4.fir(r4.as_real(spu.array(np.kron(symbols, chips))), chips[::-1])
    np.testing.assert_array_equal(rx.numpy[0, 12::13], 13 * symbols)


@pytest.mark.parametrize("n", [0, 6, 14])
def test_barker_invalid(n):
    with pytest.raises(ValueError, match="2, 3, 4, 5, 7, 11 or 13"):
        r4.bitseq.barker(n)
