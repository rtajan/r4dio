"""Figures of the documentation, measured with R4DIO chains (requires matplotlib).

    .venv/bin/python docs/figures.py      writes docs/assets/*.svg
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streampu as spu  # noqa: E402

import r4dio as r4  # noqa: E402

OUT = Path(__file__).parent / "assets"
SERIES = {"lr": "#257de0", "mm": "#f47230", "rb": "#00b894"}  # categorical order
NAMES = {"lr": "Luise-Reggiannini", "mm": "Mengali-Morelli", "rb": "Rife-Boorstyn"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
    "svg.fonttype": "none",
})  # fmt: skip

rng = np.random.default_rng(0)


def frequency_mse(method, snr, pilots, nu, n):
    with spu.sequence() as seq:
        x = r4.array(pilots)
        y = r4.channel(x, snr=snr, nu=nu, seed=1)
        z = r4.pilot_sync(y, pilots, [0], method=method)
        mon = r4.stats(z.task["nu"], ref=nu)
    seq.exec_n_times(n)
    return mon.summary().mse


def figure_crb():
    L, nu, n = 32, 0.004, 3000
    pilots = np.exp(1j * np.pi / 2 * rng.integers(0, 4, L))
    snrs = np.arange(-4, 21, 2)
    crb = r4.monitor.crb_frequency(L, snrs)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    a.semilogy(snrs, crb, color=MUTED, linestyle="--", linewidth=1.5, label="Cramér-Rao bound")
    for m, c in SERIES.items():
        mse = np.array([frequency_mse(m, s, pilots, nu, n) for s in snrs])
        a.semilogy(snrs, mse, color=c, marker="o", markersize=4, label=NAMES[m])
        b.plot(snrs, mse / crb, color=c, marker="o", markersize=4, label=NAMES[m])
    a.set(xlabel="$E_s/N_0$ (dB)", ylabel="MSE of $\\nu$ (cycles/sample)²", title=f"{L} pilots, $\\nu$ = {nu}")
    b.axhline(1, color=MUTED, linestyle="--", linewidth=1.5)
    b.set(xlabel="$E_s/N_0$ (dB)", ylabel="MSE / CRB", ylim=(0.9, 2.0), title="Distance to the bound (clipped at 2)")
    a.legend(loc="lower left")
    fig.savefig(OUT / "frequency_crb.svg")


def figure_snr():
    sym = np.exp(1j * np.pi / 2 * rng.integers(0, 4, 1000) + 1j * np.pi / 4)
    snrs = np.arange(0, 21, 2)  # below about -2 dB, frames without a measurable signal appear
    rows = []
    for snr in snrs:
        with spu.sequence() as seq:
            x = r4.array(sym)
            e = r4.snr_m2m4(r4.channel(x, snr=snr, seed=2))
            mon = r4.stats(e.task["snr"], ref=float(snr), bins=400, range=(-4, 4))
        seq.exec_n_times(1000)
        s = mon.summary()
        rows.append((s.mean, *s.quantile([0.05, 0.5, 0.95])))
    bias, q05, q50, q95 = np.array(rows).T
    c = SERIES["lr"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    ax.fill_between(snrs, q05, q95, color=c, alpha=0.18, linewidth=0, label="5 % to 95 % of the estimates")
    ax.plot(snrs, q50, color=c, marker="o", markersize=4, label="Median error")
    ax.plot(snrs, bias, color=SERIES["mm"], linestyle="--", linewidth=1.5, label="Bias (mean error)")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set(xlabel="True SNR (dB)", ylabel="Estimated − true SNR (dB)", title="snr_m2m4, QPSK frames of 1000 symbols")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "snr_m2m4.svg")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure_crb()
    figure_snr()
    print("written:", *sorted(p.name for p in OUT.glob("*.svg")))
