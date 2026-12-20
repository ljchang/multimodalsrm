"""Rebuild the illustrations of the page "How GPAlign works, visually".

Requires the package's plots extra. Every curve is synthetic or comes from a
public kernel evaluator. No research data or model fitting is used.
"""

from pathlib import Path
from tempfile import gettempdir

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from multimodalsrm import Gaussian, Response

OUT = Path(__file__).resolve().parents[1] / "docs/assets/figures"
TEAL, ORANGE, PURPLE = "#087e8b", "#bd6329", "#9963a5"
INK, MUTED, RULE = "#263e4b", "#6b7c85", "#9ba9af"
SEQUENTIAL = LinearSegmentedColormap.from_list("teal", ["#ffffff", "#9fd3d8", TEAL, "#04444b"])
DIVERGING = LinearSegmentedColormap.from_list("maps", [ORANGE, "#eceff0", TEAL])
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "lines.linewidth": 2.0,
        "svg.fonttype": "none",
        "svg.hashsalt": "multimodalsrm-gp-align-guide",
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None}, bbox_inches="tight")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(Path(gettempdir()) / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def matern(lag, ell):
    """Unit-variance Matern-3/2 covariance, the latent covariance of the GP model."""
    d = np.sqrt(3) * np.abs(lag) / ell
    return (1 + d) * np.exp(-d)


def matern_spectrum(f, ell):
    """Its spectral density per hertz; it integrates to one over all frequencies."""
    rate = np.sqrt(3) / ell
    return 4 * rate**3 / (rate**2 + (2 * np.pi * f) ** 2) ** 2


def draws(ell, times, normal):
    """Prior draws at ``times`` from standard normal columns."""
    cov = matern(times[:, None] - times[None, :], ell) + 1e-10 * np.eye(len(times))
    return np.linalg.cholesky(cov) @ normal


def transfer(kernel, f):
    """Fourier transform of a response, by quadrature on its support."""
    u = np.linspace(*kernel.support, 6001)
    h = kernel(u)
    return np.trapezoid(h[None, :] * np.exp(-2j * np.pi * f[:, None] * u[None, :]), u, axis=1)


def gaussian_process():
    rng = np.random.default_rng(42)
    t = np.linspace(0, 120, 481)
    normal = rng.standard_normal(len(t))
    scales = [(1.5, ORANGE, "length scale 1.5 s"), (6.0, TEAL, "length scale 6 s")]
    fig = plt.figure(figsize=(8.4, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    top = fig.add_subplot(grid[0, :])
    for offset, (ell, color, name) in zip((2.6, -2.6), scales):
        top.plot(t, draws(ell, t, normal) + offset, color=color)
        top.text(121.5, offset, name, va="center", fontsize=9)
    top.set(
        title="One prior draw at each length scale (same random numbers)",
        xlabel="Time (s)",
        yticks=[],
        xlim=(0, 120),
    )
    top.spines["left"].set_visible(False)

    ax = fig.add_subplot(grid[1, 0])
    lag = np.linspace(0, 20, 401)
    for ell, color, name in scales:
        ax.plot(lag, matern(lag, ell), color=color)
    ax.text(3.6, 0.1, "1.5 s", fontsize=9)
    ax.text(8.6, 0.42, "6 s", fontsize=9)
    ax.set(
        title="Covariance: how alike two moments are",
        xlabel="Time between them (s)",
        ylabel="Covariance",
        ylim=(0, 1.02),
        xlim=(0, 20),
    )

    ax = fig.add_subplot(grid[1, 1])
    f = np.linspace(0, 0.5, 501)
    for ell, color, name in scales:
        ax.semilogy(f, matern_spectrum(f, ell), color=color)
    ax.text(0.33, 0.2, "1.5 s", fontsize=9)
    ax.text(0.2, 0.004, "6 s", fontsize=9)
    ax.set(
        title="Spectrum: variance at each frequency",
        xlabel="Frequency (Hz)",
        ylabel="Variance per Hz",
        xlim=(0, 0.5),
    )
    ax.grid(axis="y", color="#e3e8ea", lw=0.6)
    save(fig, "gp-align-gaussian-process")


def whittle():
    ell, n = 3.0, 64
    t = np.arange(n, dtype=float)
    cov = matern(t[:, None] - t[None, :], ell)
    fourier = np.fft.fft(np.eye(n), norm="ortho")
    rotated = np.abs(fourier @ cov @ fourier.conj().T)
    order = np.argsort(np.fft.fftfreq(n))
    rotated = rotated[np.ix_(order, order)]

    fig = plt.figure(figsize=(8.4, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    panels = [
        (cov, "In time: every pair of samples covaries", "Sample", (0, n - 1, n - 1, 0)),
        (
            rotated,
            "In frequency: almost only the diagonal",
            "Frequency (Hz)",
            (-0.5, 0.5, 0.5, -0.5),
        ),
    ]
    for column, (matrix, title, axis, extent) in enumerate(panels):
        ax = fig.add_subplot(grid[0, column])
        image = ax.imshow(matrix / matrix.max(), cmap=SEQUENTIAL, vmin=0, vmax=1, extent=extent)
        ax.set(title=title, xlabel=axis, ylabel=axis)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    fig.colorbar(image, ax=fig.axes, shrink=0.7, label="Size relative to the largest entry")

    # One long record: its periodogram scatters around the finite-record moment.
    rng = np.random.default_rng(7)
    m = 600
    s = np.arange(m, dtype=float)
    long_cov = matern(s[:, None] - s[None, :], ell)
    series = np.linalg.cholesky(long_cov + 1e-10 * np.eye(m)) @ rng.standard_normal(m)
    f = np.fft.rfftfreq(m)[1:]
    periodogram = np.abs(np.fft.rfft(series, norm="ortho")[1:]) ** 2
    basis = np.exp(-2j * np.pi * np.outer(np.fft.rfftfreq(m)[1:], s)) / np.sqrt(m)
    expected = np.einsum("fi,ij,fj->f", basis, long_cov, basis.conj()).real
    ax = fig.add_subplot(grid[1, :])
    ax.semilogy(f, periodogram, ".", color=RULE, ms=4)
    ax.semilogy(f, matern_spectrum(f, ell), color=ORANGE, ls=(0, (4, 2)), lw=1.6)
    ax.semilogy(f, expected, color=TEAL)
    ax.text(0.02, 3e-4, "dots: one record's squared coefficients", color=MUTED, fontsize=9)
    ax.annotate(
        "expected for this record length\nand sampling (what the model uses)",
        (0.36, expected[np.searchsorted(f, 0.36)]),
        (0.21, 0.6),
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.8},
    )
    ax.annotate(
        "continuous spectrum",
        (0.45, matern_spectrum(0.45, ell)),
        (0.33, 3e-4),
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.8},
    )
    ax.set(
        title="600 samples at 1 s: squared Fourier coefficients against the model",
        xlabel="Frequency (Hz)",
        ylabel="Variance",
        xlim=(0, 0.5),
        ylim=(1e-4, 60),
    )
    ax.grid(axis="y", color="#e3e8ea", lw=0.6)
    save(fig, "gp-align-whittle")


def response_frequency():
    hrf = Response.hrf().kernel
    responses = [
        (Gaussian(width=1.0, lag=2.0), TEAL, "Gaussian, lag 2 s"),
        (hrf, ORANGE, "haemodynamic"),
    ]
    f = np.linspace(0.002, 0.3, 300)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), layout="constrained")
    for kernel, color, name in responses:
        u = np.linspace(-3, 25, 1401)
        axes[0].plot(u, kernel(u), color=color)
        h = transfer(kernel, f)
        gain = np.abs(h) / np.abs(h).max()
        delay = -np.unwrap(np.angle(h)) / (2 * np.pi * f)
        axes[1].plot(f, gain, color=color)
        axes[2].plot(f[gain > 0.02], delay[gain > 0.02], color=color)
    axes[0].axhline(0, color=RULE, lw=0.6, zorder=0)
    axes[0].text(3.3, 0.72, "Gaussian,\nlag 2 s", fontsize=9)
    axes[0].text(8.6, 0.3, "haemodynamic", fontsize=9)
    axes[0].set(title="Response in time", xlabel="Response lag (s)", ylabel="h(u)", xlim=(-3, 25))
    axes[1].text(0.2, 0.52, "Gaussian", fontsize=9)
    axes[1].text(0.075, 0.2, "haemodynamic", fontsize=9)
    axes[1].set(
        title="Gain: what gets through",
        xlabel="Frequency (Hz)",
        ylabel="Relative amplitude",
        xlim=(0, 0.3),
        ylim=(0, 1.05),
    )
    axes[2].text(0.2, 2.35, "Gaussian", fontsize=9)
    axes[2].text(0.12, 5.9, "haemodynamic", fontsize=9)
    axes[2].set(
        title="Delay at each frequency",
        xlabel="Frequency (Hz)",
        ylabel="Phase delay (s)",
        xlim=(0, 0.3),
        ylim=(0, 7.5),
    )
    for ax in axes[1:]:
        ax.grid(axis="y", color="#e3e8ea", lw=0.6)
    save(fig, "gp-align-response-frequency")


def two_clocks():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), layout="constrained")
    ax = axes[0]
    t = np.linspace(0, 20, 2001)
    slow = np.arange(0, 20.01, 2.0)
    ax.plot(t, np.cos(2 * np.pi * 0.40 * t), color=ORANGE, lw=1.4, label="0.40 Hz wave")
    ax.plot(t, np.cos(2 * np.pi * 0.10 * t), color=TEAL, label="0.10 Hz wave")
    ax.plot(slow, np.cos(2 * np.pi * 0.10 * slow), "o", color=INK, ms=6, zorder=3, label="samples")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9)
    ax.set(
        title="Sampled every 2 s, the two waves give the same values",
        xlabel="Time (s)",
        yticks=[],
        xlim=(0, 20),
    )
    ax.spines["left"].set_visible(False)

    ax = axes[1]
    f = np.linspace(0, 0.5, 501)
    folded = np.abs(((f + 0.25) % 0.5) - 0.25)
    ax.plot(f, f, color=ORANGE)
    ax.plot(f, folded, color=TEAL)
    ax.plot([0.10, 0.40], [0.10, 0.10], "o", color=INK, ms=6, zorder=3)
    ax.plot([0.10, 0.40], [0.10, 0.10], color=INK, lw=0.8, ls=(0, (2, 2)))
    ax.text(0.3, 0.43, "1 s clock", fontsize=9, ha="right")
    ax.text(0.33, 0.2, "2 s clock", fontsize=9)
    ax.text(0.17, 0.065, "one alias set", fontsize=9)
    ax.set(
        title="Where each frequency of the signal appears",
        xlabel="Frequency in the signal (Hz)",
        ylabel="Frequency in the samples (Hz)",
        xlim=(0, 0.5),
        ylim=(0, 0.52),
    )
    ax.grid(color="#e3e8ea", lw=0.6)
    save(fig, "gp-align-two-clocks")


def simulate_people(people=3, duration=900.0, seed=11):
    """Independent latents per person, seen directly at 1 s and through the HRF at 2 s."""
    rng = np.random.default_rng(seed)
    hrf = Response.hrf().kernel
    fine = np.arange(0, duration, 0.5)
    u = np.arange(0, 30, 0.5)
    weights = hrf(u) * 0.5
    cov = matern(fine[:, None] - fine[None, :], 3.0) + 1e-10 * np.eye(len(fine))
    root = np.linalg.cholesky(cov)
    out = []
    for _ in range(people):
        z = root @ rng.standard_normal(len(fine))
        filtered = np.convolve(z, weights)[: len(fine)]
        fast = z[::2] + 0.7 * rng.standard_normal(len(fine[::2]))
        slow = filtered[::4] / filtered.std() + 0.7 * rng.standard_normal(len(fine[::4]))
        out.append((fine[::2], fast, fine[::4], slow))
    return out


def cross_correlation(fast, slow, lags):
    """Correlation of the slow series with the fast one ``lag`` samples of 2 s earlier."""
    a = (fast[::2] - fast[::2].mean()) / fast[::2].std()
    b = (slow - slow.mean()) / slow.std()
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return np.array(
        [np.mean(a[max(0, -k) : n - max(0, k)] * b[max(0, k) : n - max(0, -k)]) for k in lags]
    )


def within_person():
    people = simulate_people()
    fig = plt.figure(figsize=(8.4, 5.4), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=[1.25, 1])
    for row, (tf, fast, ts, slow) in enumerate(people):
        ax = fig.add_subplot(grid[row, 0])
        keep_f, keep_s = tf < 150, ts < 150
        ax.plot(tf[keep_f], fast[keep_f] + 2.6, color=TEAL, lw=1.2)
        ax.plot(ts[keep_s], slow[keep_s] - 2.6, color=ORANGE, lw=1.6)
        ax.set(yticks=[], xlim=(0, 150))
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(f"Person {row + 1}", rotation=0, ha="right", va="center")
        if row == 0:
            ax.set_title("Each person has a different hidden time course")
            ax.text(151.5, 2.6, "fast,\n1 s", va="center", fontsize=9)
            ax.text(151.5, -2.6, "slow,\n2 s", va="center", fontsize=9)
        if row < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")

    ax = fig.add_subplot(grid[:, 1])
    lags = np.arange(-8, 13)
    for i, (_, fast, _, _) in enumerate(people):
        for j, (_, _, _, slow) in enumerate(people):
            same = i == j
            ax.plot(
                2 * lags,
                cross_correlation(fast, slow, lags),
                color=TEAL if same else RULE,
                lw=2.0 if same else 1.0,
                zorder=3 if same else 2,
            )
    ax.axvline(5.0, color=INK, lw=0.8, ls=(0, (2, 2)))
    ax.axhline(0, color=RULE, lw=0.6, zorder=0)
    ax.text(5.4, 0.02, "response\npeak, 5 s", fontsize=9, transform=ax.get_xaxis_transform())
    ax.text(11.5, 0.4, "same person", fontsize=9)
    ax.text(-15.5, 0.24, "different people", fontsize=9, color=MUTED)
    ax.set(
        title="Slow series against the fast one",
        xlabel="Slow series later by (s)",
        ylabel="Correlation",
        xlim=(-16, 24),
    )
    save(fig, "gp-align-within-person")


def sharing():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 60, 241)
    normal = rng.standard_normal((len(t), 4))
    courses = draws(4.0, t, normal)
    courses = (courses - courses.mean(0)) / np.abs(courses - courses.mean(0)).max(0)
    maps = rng.standard_normal((4, 6))
    cells = [
        (
            "Time differs, maps differ",
            'latent="idiosyncratic"\ncross_modal_coupling="none"',
            False,
            False,
        ),
        (
            "Time differs, maps repeat",
            'latent="idiosyncratic"\ncross_modal_coupling="across_subject"',
            False,
            True,
        ),
        ("Time shared, maps differ", 'latent="shared"\ncross_modal_coupling="none"', True, False),
        (
            "Time shared, maps repeat",
            'latent="shared"\ncross_modal_coupling="across_subject"',
            True,
            True,
        ),
    ]
    fig = plt.figure(figsize=(8.4, 6.0), layout="constrained")
    outer = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.08)
    for cell, (title, options, same_time, same_maps) in zip(outer, cells):
        inner = cell.subgridspec(3, 2, width_ratios=[2.4, 1], hspace=0.15)
        for person in range(3):
            ax = fig.add_subplot(inner[person, 0])
            ax.plot(t, courses[:, 0 if same_time else person + 1], color=TEAL, lw=1.5)
            ax.set(xticks=[], yticks=[], ylim=(-1.15, 1.15))
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_ylabel(f"P{person + 1}", rotation=0, ha="right", va="center", fontsize=9)
            if person == 0:
                ax.set_title(title, fontsize=11, pad=34)
                ax.text(
                    0,
                    1.08,
                    options,
                    transform=ax.transAxes,
                    fontsize=8,
                    color=MUTED,
                    family="monospace",
                    va="bottom",
                )
            if person == 2:
                ax.set_xlabel("time course", fontsize=9, color=MUTED)
            ax = fig.add_subplot(inner[person, 1])
            row = maps[0 if same_maps else person + 1][None, :]
            ax.imshow(row, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
            ax.set(xticks=[], yticks=[])
            for side in ("top", "right", "left", "bottom"):
                ax.spines[side].set_visible(True)
                ax.spines[side].set_color("#ffffff")
            for edge in np.arange(0.5, 5.5):
                ax.axvline(edge, color="white", lw=2)
            if person == 2:
                ax.set_xlabel("map over features", fontsize=9, color=MUTED)
    save(fig, "gp-align-sharing")


if __name__ == "__main__":
    gaussian_process()
    whittle()
    response_frequency()
    two_clocks()
    within_person()
    sharing()
