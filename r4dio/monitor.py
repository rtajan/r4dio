"""Monitor of statistics: mean, variance, MSE, extrema, histogram and quantiles of the values
of a socket, accumulated over the frames and merged over the threads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import streampu as spu

from . import _cpp
from ._factory import known_iq, n_frames, register, upstream_ran
from .spectral import _float_dtype


@dataclass
class Summary:
    """Statistics of the values $e = v - \\mathrm{ref}$ seen by a [`Monitor`][r4dio.monitor.Monitor].

    Attributes:
        count: number of values.
        mean: mean of $e$ (the bias, when `ref` is the true value).
        m2: sum of the squared deviations from the mean.
        min: smallest value of $e$.
        max: largest value of $e$.
        hist: counts of the histogram, `bins + 2` of them: below `lo`, the bins, at or above `hi`.
        edges: the `bins + 1` edges of the bins.
    """

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min: float = np.inf
    max: float = -np.inf
    hist: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))
    edges: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def var(self) -> float:
        """Variance of $e$ (over all the values: divided by `count`)."""
        return self.m2 / self.count if self.count else float("nan")

    @property
    def std(self) -> float:
        """Standard deviation of $e$."""
        return float(np.sqrt(self.var))

    @property
    def mse(self) -> float:
        """Mean squared value of $e$: $\\mathrm{var} + \\mathrm{mean}^2$, the MSE when `ref` is the true value."""
        return self.var + self.mean**2 if self.count else float("nan")

    @property
    def rmse(self) -> float:
        """Square root of the MSE."""
        return float(np.sqrt(self.mse))

    def quantile(self, q: Union[float, Sequence[float]]) -> Union[float, np.ndarray]:
        """Quantiles of $e$, from the histogram (linear within a bin).

        The accuracy is the width of a bin; a quantile that falls below `lo` or above `hi`
        is clamped to `min` or `max`.

        Raises:
            ValueError: no histogram (`bins = 0`) or no value.
        """
        if self.hist.size == 0 or self.count == 0:
            raise ValueError("quantiles need a histogram ('bins' and 'range') and at least one value.")
        qs = np.atleast_1d(np.asarray(q, dtype=float))
        c = np.cumsum(self.hist.astype(float))
        res = np.empty(qs.size)
        for i, v in enumerate(qs):
            target = v * self.count
            k = int(np.searchsorted(c, target, side="left"))
            k = min(k, c.size - 1)
            if k == 0:
                res[i] = self.min
            elif k == c.size - 1:
                res[i] = self.max
            else:
                below = c[k - 1]
                frac = (target - below) / self.hist[k] if self.hist[k] else 0.0
                lo, hi = self.edges[k - 1], self.edges[k]
                res[i] = min(max(lo + frac * (hi - lo), self.min), self.max)
        return float(res[0]) if np.ndim(q) == 0 else res

    def merge(self, other: "Summary") -> "Summary":
        """The statistics of both sets of values together (exact; Chan et al. for the variance)."""
        if other.count == 0:
            return self
        if self.count == 0:
            return other
        n = self.count + other.count
        d = other.mean - self.mean
        hist = self.hist + other.hist if self.hist.size else other.hist
        return Summary(
            n,
            self.mean + d * other.count / n,
            self.m2 + other.m2 + d * d * self.count * other.count / n,
            min(self.min, other.min),
            max(self.max, other.max),
            hist,
            self.edges if self.edges.size else other.edges,
        )

    def __str__(self) -> str:
        return (
            f"count={self.count} mean={self.mean:.6g} std={self.std:.6g} mse={self.mse:.6g} "
            f"min={self.min:.6g} max={self.max:.6g}"
        )


class Monitor:
    """A monitor built by [`stats`][r4dio.monitor.stats]: the module of each thread and their merged statistics.

    Attributes:
        task: the task `collect` (the last task of a chain, as a sink).
        module: the C++ module (`Stats_<dtype>`) of the thread that built it.
    """

    def __init__(self, module) -> None:
        self.module = module
        self.task = module.collect
        self._runtime = None

    def attach(self, runtime) -> "Monitor":
        """Merges from now on the copies that the `Sequence` or the `Pipeline` `runtime` runs in its threads."""
        self._runtime = runtime
        return self

    def modules(self) -> list:
        """The copies of the module, one per thread of the attached runtime (the module alone if none)."""
        rt = self._runtime
        if rt is None:
            return [self.module]
        if hasattr(rt, "get_cloned_modules"):  # Sequence
            return list(rt.get_cloned_modules(self.module))
        stages = rt.stages() if callable(rt.stages) else rt.stages
        for stage in stages:  # Pipeline: the stage that holds the module
            try:
                return list(stage.get_cloned_modules(self.module))
            except Exception:  # noqa: BLE001 - not in this stage
                continue
        return [self.module]

    def summary(self) -> Summary:
        """The statistics of all the values collected, all threads merged."""
        out = Summary()
        m0 = self.module
        edges = np.linspace(m0.lo, m0.hi, m0.bins + 1) if m0.bins else np.zeros(0)
        for m in self.modules():
            s = Summary(int(m.count), float(m.mean), float(m.m2), float(m.min), float(m.max),
                        np.asarray(m.hist, dtype=np.uint64), edges)  # fmt: skip
            out = out.merge(s)
        if out.count == 0:
            out.hist, out.edges = np.zeros(m0.bins + 2 if m0.bins else 0, dtype=np.uint64), edges
        return out

    def reset(self) -> None:
        """Forgets the values collected, in every thread."""
        for m in self.modules():
            m.reset()


def stats(
    x: spu.Socket,
    ref: Union[float, spu.Socket] = 0.0,
    bins: int = 0,
    range: Optional[Tuple[float, float]] = None,  # noqa: A002 - as numpy.histogram
) -> Monitor:
    """Accumulates statistics of the values of a socket: mean, variance, MSE, histogram, quantiles.

    For each value $v$ of each frame, $e = v - \\mathrm{ref}$ is accumulated: count, mean,
    variance, min, max and, with `bins` and `range`, a histogram from which quantiles are
    read. With `ref` the true value of an estimate, `mean` is its bias and `mse` its mean
    squared error: the monitor measures an estimator as a BFER monitor measures a decoder.

    Each thread of a `Sequence` or of a `Pipeline` stage accumulates its own share; after
    `attach(runtime)`, `summary()` merges them, exactly (the quantiles are as accurate as
    the width of a bin).

    Args:
        x: socket of real values, `float32` or `float64` (an estimate per frame such as the
            `nu` socket of [`pilot_sync`][r4dio.sync.pilot_sync], or a real signal).
        ref: reference subtracted from each value: a constant, or a socket of the same
            size (the values then go through [`sub`][r4dio.operation.sub] first).
        bins: number of bins of the histogram; 0: no histogram.
        range: `(lo, hi)`, the range of the histogram of $e$; values outside are counted
            below or above.

    Returns:
        The [`Monitor`][r4dio.monitor.Monitor]: `monitor.task` ends a chain,
        `monitor.summary()` gives the [`Summary`][r4dio.monitor.Summary].

    Raises:
        ValueError: an IQ socket (take [`real`][r4dio.operation.real],
            [`abs`][r4dio.operation.abs]... first), `bins` without `range`, or an empty range.

    Notes:
        Module `Stats_<dtype>`, task `collect`, socket `in`, no output. Replicable.
        `reset()` forgets the values. The moments are accumulated in double precision.

    Examples:
        >>> x = r4.array(np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]), n_frames=2)
        >>> mon = r4.stats(x, ref=4.0, bins=8, range=(-4, 4))
        >>> s = mon.summary()
        >>> print(s.count, s.mean, s.var, s.mse, s.min, s.max)
        8 0.5 5.25 5.5 -3.0 4.0
        >>> print(s.hist)  # below -4, 8 bins of width 1, at or above 4 (the value 4.0)
        [0 0 1 1 1 1 1 1 1 1]
        >>> print(s.quantile([0.25, 0.5]))  # within a bin's width of -1.5 and 0.5
        [-1.  1.]
    """
    if known_iq(x):
        raise ValueError(f"the statistics take real values, the socket '{x.name}' holds an IQ signal.")
    if isinstance(ref, spu.Socket):
        from .operation import sub

        x, ref = sub(x, ref, iq_a=False, iq_b=False), 0.0
    if bins < 0 or (bins and range is None):
        raise ValueError("a histogram needs 'bins' > 0 and a 'range' (lo, hi).")
    lo, hi = (0.0, 1.0) if range is None else (float(range[0]), float(range[1]))
    if bins and not hi > lo:
        raise ValueError(f"the range of the histogram is empty: ({lo}, {hi}).")
    mdl = getattr(_cpp, f"Stats_{_float_dtype(x)}")(_n_values(x), float(ref), int(bins), lo, hi)
    mdl.n_frames = n_frames(x)
    register(mdl.collect)
    mdl.collect(x, auto_exec=upstream_ran(x))
    return Monitor(mdl)


def _n_values(x: spu.Socket) -> int:
    return int(np.prod(x.numpy.shape[1:])) if x.numpy.ndim > 1 else int(x.numpy.size)


def crb_frequency(n_pilots: int, snr_db: Union[float, Iterable[float]]) -> Union[float, np.ndarray]:
    """Cramér-Rao bound on the frequency (in cycles per sample) estimated from $L$ known symbols.

    $$\\mathrm{CRB}(\\nu) = \\frac{3}{2\\pi^2 L (L^2 - 1)\\, E_s/N_0}$$

    Args:
        n_pilots: number $L$ of known symbols, one sample per symbol, contiguous.
        snr_db: $E_s/N_0$ in dB, one value or several.

    Returns:
        The bound, in cycles per sample squared.

    Raises:
        ValueError: fewer than 2 symbols.

    Notes:
        For an unbiased estimator and a circular Gaussian noise (Rife and Boorstyn, 1974);
        the phase unknown. With several blocks of pilots the bound is lower: it grows with
        the span of the pilots, not only their number. Compare it with
        `Summary.mse` of a [`stats`][r4dio.monitor.stats] monitor on the `nu` socket.

    Examples:
        >>> print(f"{r4.monitor.crb_frequency(32, 10.0):.3e}")
        4.643e-07
    """
    if n_pilots < 2:
        raise ValueError(f"the bound needs at least 2 known symbols, got {n_pilots}.")
    snr = 10 ** (np.asarray(snr_db, dtype=float) / 10)
    L = n_pilots
    out = 3 / (2 * np.pi**2 * L * (L * L - 1) * snr)
    return float(out) if out.ndim == 0 else out
