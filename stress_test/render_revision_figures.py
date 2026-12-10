#!/usr/bin/env python3
"""Render the revision schematics and diagnostics from the equations and frozen results."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def fonts(tick, label, legend=None):
    """Font sizes chosen so that text prints at 7 pt or more at the included width."""
    return {"xtick.labelsize": tick, "ytick.labelsize": tick, "axes.labelsize": label,
            "axes.titlesize": label, "legend.fontsize": legend or tick,
            "legend.title_fontsize": legend or tick}


def kernel_schematics(main_figs, supplement_figs):
    """Plot the analytic curves and parameter values shown in the manuscript."""
    with plt.rc_context(fonts(8.5, 9.5)):
        _kernel_schematics(main_figs, supplement_figs)


def _kernel_schematics(main_figs, supplement_figs):
    k = np.geomspace(.001, 12., 300)
    r = np.geomspace(.1, 110., 300)
    masses = (.20, .35, .60)
    amplitudes = (.005, .010, .020, .030)
    colors = ("#0072b2", "#d55e00", "#009e73", "#cc79a7")

    def save(fig, ax, xlabel, ylabel, title, destination, loc="best", legend_title=None):
        ax.set_xscale("log")
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.grid(alpha=.20)
        ax.legend(frameon=False, loc=loc, title=legend_title)
        fig.tight_layout()
        fig.savefig(destination, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for mass, color in zip(masses, colors):
        ax.plot(k, 1 + .02 * k**2 / (k**2 + mass**2), label=f"{mass:g}", color=color)
        ax.axvline(mass, color=color, ls="--", lw=.8, alpha=.7)
    save(fig, ax, r"$k\ [h\,\mathrm{Mpc}^{-1}]$", r"$\mu(k,a)$",
         r"$a=1,\ \beta_0=0.02$", main_figs / "si_fig1_mu_k.pdf",
         loc="upper left", legend_title=r"$m_\ast\ [h\,\mathrm{Mpc}^{-1}]$")

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for beta, color in zip(amplitudes, colors):
        ax.plot(k, beta * k**2 / (k**2 + .35**2), label=fr"$\beta_0={beta:g}$", color=color)
    save(fig, ax, r"$k\ [h\,\mathrm{Mpc}^{-1}]$", r"$\Delta\mu(k,a)$",
         r"$a=1,\ m_\ast=0.35\,h\,\mathrm{Mpc}^{-1}$",
         supplement_figs / "si_fig2_deltamu_k_supplement.pdf")

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for mass, color in zip(masses, colors):
        ax.plot(r, 1 + .02 * np.exp(-mass * r), label=f"{mass:g}", color=color)
    save(fig, ax, r"$r\ [h^{-1}\,\mathrm{Mpc}]$", r"$G_\mu/G_{\rm GR}$",
         r"$a=1,\ \beta_0=0.02$", supplement_figs / "si_fig3_green_ratio_supplement.pdf",
         loc="upper right", legend_title=r"$m_\ast\ [h\,\mathrm{Mpc}^{-1}]$")


def schematic(output, it):
    with plt.rc_context(fonts(8, 8.5, 7.5)):
        _schematic(output, it)


def _schematic(output, it):
    z = np.linspace(.5, 2., 251)
    a = 1 / (1 + z)
    ratio = a / .5
    # The neutrino guide reuses the comoving, non-relativistic matter-era
    # limit k_fs proportional to a**0.5 (Lesgourgues & Pastor 2006).
    labels = (
        ("Scala fisica costante", "Guida di free streaming", "Scala fisica variabile")
        if it else ("Constant physical scale", "Free-streaming guide", "Evolving physical scale")
    )
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for guide, style, color, label, formula in (
        (ratio, "-", "#0072B2", labels[0], r"$q \propto a$"),
        (np.sqrt(ratio), "--", "#D55E00", labels[1], r"$k_{\rm fs} \propto a^{1/2}$"),
        (ratio**2, "-.", "#009E73", labels[2], r"$q \propto a^2$"),
    ):
        ax.plot(z, guide, style, color=color, lw=1.65, label=f"{label}, {formula}")
    ax.set(
        xlim=(.5, 2.), ylim=(.4, 2.), xlabel="Redshift $z$",
        ylabel=(r"Numero d'onda normalizzato" if it else "Normalized wavenumber"),
        xticks=[.5, 1., 1.5, 2.],
    )
    ax.axvline(1., lw=.7, color=".6", zorder=0)
    ax.grid(alpha=.20)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def diagnostics(results, output, it):
    with plt.rc_context(fonts(8, 8.5)):
        _diagnostics(results, output, it)


def _diagnostics(results, output, it):
    noise = results["noise_operating_characteristics"]
    drift = results["epsilon_ST2_power"]
    banks = results["finite_bank_convergence"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
    axs[0].plot([r["noise_multiplier"] for r in noise], [r["detection_power"] for r in noise],
                "o-", color="#0f8b7e")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xticks([1, 2, 4], ["1", "2", "4"])
    axs[0].set(
        xlabel="Moltiplicatore del rumore" if it else "Noise multiplier",
        ylabel="Potenza di rivelazione" if it else "Detection power",
    )
    drift_alternatives = [row for row in drift if row["epsilon"] != 0]
    axs[1].scatter(
        [row["epsilon"] for row in drift_alternatives],
        [row["ST2_conditional_power"] for row in drift_alternatives],
        color="#c46a00",
    )
    at_null = next(row for row in drift if row["epsilon"] == 0)
    axs[1].scatter([0], [at_null["ST2_conditional_power"]], marker="D", zorder=3,
                   facecolors="white", edgecolors="#c46a00")
    axs[1].set(
        # Use the lunate epsilon to match LaTeX in the manuscript caption.
        xlabel=r"$ϵ$ in $q\propto a^{1+ϵ}$",
        ylabel="Rigetto ST2 condizionale" if it else "Conditional ST2 rejection",
    )
    axs[2].plot(range(len(banks)), [r["positive_two_scale_ST1_fail"] for r in banks],
                "o-", color="#bd1e24")
    # Two settings share 128/6; the repeated one uses a different causal-history seed.
    first_seed = banks[0]["seed"]
    redraw = "\n(nuova estr.)" if it else "\n(new draw)"
    axs[2].set_xticks(range(len(banks)), [
        f"{r['n_causal']}/{r['n_k_basis']}" + (redraw if r["seed"] != first_seed else "")
        for r in banks])
    axs[2].set(
        xlabel=r"Storie causali / base $\ln k$" if it else r"Causal histories / $\ln k$ basis",
        ylabel="Frazione di rigetto ST1" if it else "ST1 rejection fraction",
    )
    for ax in axs[:2]:
        ax.axhline(results["power_target_for_classified_status"], color="#756bb1", ls="--", lw=1)
    for ax in axs:
        # Pad below zero so the near-zero null marker remains visible.
        ax.set_ylim(-0.035, 1.05)
        ax.grid(alpha=.22)
    fig.savefig(output, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def classification(results, output, it):
    """Stacked raw-outcome fractions of the six controls (Figure 4), as vector output."""
    with plt.rc_context(fonts(8.5, 9)):
        _classification(results, output, it)


def _classification(results, output, it):
    rows = results["classifications"]
    labels = list(rows)
    cats = ["null", "deferred", "ST1/ST2 pass", "ST2 fail", "ST1 fail"]
    colors = ["#6c757d", "#8e7cc3", "#0f8b7e", "#c46a00", "#bd1e24"]
    display = (
        ["sotto la soglia di ingresso", "differito", "superamento grezzo ST1/ST2",
         "rigetto grezzo ST2", "rigetto grezzo ST1"]
        if it else ["below entry cut", "deferred", "ST1/ST2 raw pass", "raw ST2 rejection", "raw ST1 rejection"]
    )
    bottom = np.zeros(len(labels))
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for cat, color, name in zip(cats, colors, display):
        vals = np.array([rows[x]["fractions"].get(cat, 0.) for x in labels])
        if not vals.any():
            continue
        ax.bar(range(len(labels)), vals, bottom=bottom, color=color, label=name)
        bottom += vals
    xlabels = (["GR/nullo", "scala fisica\ncostante", "scala\nevolutiva",
                "transizione\nnon razionale\na scala singola", "due scale\npositive\nrisolte",
                "due scale\npositive\ncompresse"] if it else
               ["GR/null", "constant\nphysical scale", "evolving\nscale",
                "non-rational\none-scale\ntransition", "resolved\npositive\ntwo-scale",
                "compressed\npositive\ntwo-scale"])
    ax.set_xticks(range(len(labels)), xlabels)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=.25)
    ax.set_ylabel("Frazione degli esiti grezzi" if it else "Raw outcome fraction")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.23))
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Read the frozen benchmark JSON directly")
    args = parser.parse_args()
    if args.results is None:
        with ZipFile(ROOT / "reproducibility.zip") as archive:
            frozen = json.loads(archive.read("benchmark_st1_st2_results.json"))
    else:
        frozen = json.loads(args.results.read_text(encoding="utf-8"))
    for name, it in (("main", False), ("ita", True)):
        folder = ROOT / name / "figs"
        supplement = ROOT / ("ita" if it else "supplement") / "figs"
        folder.mkdir(parents=True, exist_ok=True)
        supplement.mkdir(parents=True, exist_ok=True)
        kernel_schematics(folder, supplement)
        schematic(folder / "kturn_drift_test.pdf", it)
        diagnostics(frozen, folder / "st1_st2_operating_diagnostics.pdf", it)
        classification(frozen, folder / "st1_st2_end_to_end_benchmark.pdf", it)
