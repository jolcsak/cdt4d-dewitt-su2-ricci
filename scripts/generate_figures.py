#!/usr/bin/env python3
"""Deterministic Figure Generator for Paper I (Fujikawa-DeWitt Measure) and Paper II (SU(2) & Quantum Ricci).

Reads strictly from `data/campaigns/` and emits byte-identical 300-dpi PDF figures into:
  - papers/paper1_dewitt_measure/figures/
  - papers/paper2_su2_ricci_frontier/figures/
"""

import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cdt4d"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import iv as bessel_iv

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "campaigns"
FIG_DIR_P1 = REPO_ROOT / "papers" / "paper1_dewitt_measure" / "figures"
FIG_DIR_P2 = REPO_ROOT / "papers" / "paper2_su2_ricci_frontier" / "figures"
PDF_METADATA = {"Creator": "matplotlib", "Producer": "matplotlib", "CreationDate": None}


def load_json(name: str) -> dict:
    with open(DATA_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_aps_style(legend_size: float = 6.6):
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.0,
        "axes.labelsize": 8.3,
        "axes.titlesize": 8.6,
        "legend.fontsize": legend_size,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.linewidth": 0.75,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "savefig.dpi": 300,
    })


def save_pdf(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / f"{stem}.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def _get_branch_pts(snap: dict, bid: str):
    if bid == "C_pure":
        return snap["campaigns"]["fss_baseline_v02"]["families"]["C_pure"]["points"]
    if bid == "C_r2":
        return snap["campaigns"]["fss_baseline_v02"]["families"]["C_r2"]["points"]
    if bid == "C_nf15_flat":
        return snap["campaigns"]["fss_baseline_v02"]["families"]["C_nf15"]["points"]
    if bid == "K21_flat":
        return snap["campaigns"]["fss_valley_v01"]["branches"]["K21"]["points"]
    if bid == "K22_flat":
        return snap["campaigns"]["fss_valley_v01"]["branches"]["K22"]["points"]
    if bid == "NF1_flat":
        return snap["campaigns"]["nf_crit_and_fss_v01"]["fss_branches"]["NF1"]["points"]
    if bid == "NF3_flat":
        return snap["campaigns"]["nf_crit_and_fss_v01"]["fss_branches"]["NF3"]["points"]
    if bid == "DW15_cov":
        return snap["campaigns"]["dewitt_fss_v01"]["branches"]["DW15"]["points"]
    if bid == "DW_1plus14_cov":
        return snap["campaigns"]["dewitt_fss_v01"]["branches"]["DW_1plus14"]["points"]
    raise KeyError(bid)


def make_p1_fig1(snap: dict, res: dict):
    setup_aps_style(6.6)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 2.95), dpi=300)

    k0_pts = sorted(snap["campaigns"]["k0_scan_nf15_v01"]["points"], key=lambda p: p["kappa0"])
    xk = [p["kappa0"] for p in k0_pts]
    yk = [p["max_ord_over_N4"][0] for p in k0_pts]
    yek = [p["max_ord_over_N4"][1] for p in k0_pts]
    fk = [p["fluct_ratio"] for p in k0_pts]

    ax0.axhspan(0.0, 0.035, color="#e8f5e9", alpha=0.6, label=r"$C_{\mathrm{dS}}$ target band ($<0.035$)")
    ax0.axhline(0.045, color="#5d6d7e", linestyle="--", linewidth=0.9, label=r"$C_b$ threshold ($0.045$)")
    ax0.errorbar(xk, yk, yerr=yek, color="#6c3483", marker="o", markersize=3.4, linewidth=1.25, capsize=2.0,
                 label=r"Flat $N_f=15$ (guard on)")

    a_pts = sorted(
        [p for p in snap["campaigns"]["diag_v01"]["points"] if p.get("group") == "A_guard"],
        key=lambda p: p["kappa0"],
    )
    ax0.errorbar(
        [p["kappa0"] for p in a_pts],
        [p["max_ord_over_N4"][0] for p in a_pts],
        yerr=[p["max_ord_over_N4"][1] for p in a_pts],
        color="#b03a2e", marker="s", markersize=3.8, linestyle="none", capsize=2.2,
        label=r"Guard removed",
    )

    ax0_t = ax0.twinx()
    ax0_t.plot(xk, fk, color="#1b4f72", linestyle=":", marker="^", markersize=2.8, linewidth=1.0,
               label=r"$\sqrt{\mathrm{Tr}\,C_{tt'}}/N_{41}^{1/2}$")
    ax0_t.set_ylabel(r"Fluctuation $\sqrt{\mathrm{Tr}\,C_{tt'}}/N_{41}^{1/2}$", color="#1b4f72")
    ax0_t.tick_params(axis="y", colors="#1b4f72")
    ax0_t.set_ylim(0.0, 11.8)

    ax0.set_xlim(-26.6, -12.4)
    ax0.set_ylim(0.0, 0.255)
    ax0.set_xlabel(r"Bare coupling $\kappa_0$ ($N_{41}=8000$, flat measure)")
    ax0.set_ylabel(r"Hub fraction $\max(\mathrm{deg})/N_4$")
    ax0.set_title(r"(a) Flat-measure $\kappa_0$ scan ($N_f=15$)")
    ax0.grid(True)
    h0, l0 = ax0.get_legend_handles_labels()
    h0t, l0t = ax0_t.get_legend_handles_labels()
    ax0.legend(h0 + h0t, l0 + l0t, loc="upper left", fontsize=6.1, frameon=True, framealpha=0.95)

    nf_pts = sorted(snap["campaigns"]["nf_crit_and_fss_v01"]["nf_crit_scan"]["points"], key=lambda p: p["n_fields"])
    xnf = [p["n_fields"] for p in nf_pts]
    ynf = [p["max_ord_over_N4"][0] for p in nf_pts]
    yenf = [p["max_ord_over_N4"][1] for p in nf_pts]
    fnf = [p["fluct_ratio"] for p in nf_pts]

    g3 = res["gate3_micro_and_69ensemble_audit"]
    nf_lo = g3["nf_crit_fluct4"]
    nf_hi = g3["nf_crit_ord045"]
    nf_mid = g3["nf_crit_mid"]
    nf_hw = g3["nf_crit_halfwidth"]

    ax1.axvspan(0.0, nf_lo, color="#e8f5e9", alpha=0.55)
    ax1.axvspan(nf_lo, nf_hi, color="#fef5e7", alpha=0.85,
                label=rf"$N_f^{{\mathrm{{crit}}}} = {nf_mid:.1f} \pm {nf_hw:.1f}$")
    ax1.axvline(4.0, color="#1e8449", linestyle="-.", linewidth=1.0, label=r"SM Higgs ($N_f=4$)")

    ax1.errorbar(xnf, ynf, yerr=yenf, color="#17202a", marker="o", markersize=3.6, linewidth=1.3, capsize=2.2,
                 label=r"$\max(\mathrm{deg})/N_4$")
    ax1.axhline(0.045, color="#5d6d7e", linestyle="--", linewidth=0.8)

    ax1_t = ax1.twinx()
    ax1_t.plot(xnf, fnf, color="#b03a2e", marker="D", markersize=3.1, linestyle="-", linewidth=1.15,
               label=r"$\sqrt{\mathrm{Tr}\,C_{tt'}}/N_{41}^{1/2}$")
    ax1_t.axhline(4.0, color="#b03a2e", linestyle=":", linewidth=0.8)
    ax1_t.set_ylabel(r"Fluctuation $\sqrt{\mathrm{Tr}\,C_{tt'}}/N_{41}^{1/2}$", color="#b03a2e")
    ax1_t.tick_params(axis="y", colors="#b03a2e")
    ax1_t.set_ylim(0.5, 9.4)

    ax1.set_xlim(-0.6, 15.6)
    ax1.set_ylim(0.015, 0.068)
    ax1.set_xlabel(r"Scalar multiplicity $N_f$ ($\alpha_{R^2}=0.002,\;\Delta=0.6$)")
    ax1.set_ylabel(r"Hub fraction $\max(\mathrm{deg})/N_4$")
    ax1.set_title(r"(b) Critical threshold $N_f^{\mathrm{crit}} = 7.6 \pm 0.5$")
    ax1.grid(True)
    h1, l1 = ax1.get_legend_handles_labels()
    h1t, l1t = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h1t, l1 + l1t, loc="upper left", fontsize=6.1, frameon=True, framealpha=0.95)

    fig.subplots_adjust(wspace=0.44)
    save_pdf(fig, FIG_DIR_P1, "fig1_flat_measure_threshold")


def make_p1_fig2(res: dict):
    setup_aps_style(6.6)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 3.05), dpi=300)

    dec = res["gate1_benchmarks"]["benchmark_1b_n40_decoupling"]
    m2_pos = [d["m2"] for d in dec if d["m2"] > 0]
    flat_pos = [d["flat_delta_S_15"] for d in dec if d["m2"] > 0]
    dw_pos = [d["dewitt_delta_S_15"] for d in dec if d["m2"] > 0]

    sub_gs = ax0.get_subplotspec()
    ax0.remove()
    gs0 = sub_gs.subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.22)
    ax0_top = fig.add_subplot(gs0[0, 0])
    ax0_bot = fig.add_subplot(gs0[1, 0])

    ax0_top.loglog(m2_pos, dw_pos, color="#1e8449", marker="o", markersize=3.5, linewidth=1.35,
                   label=r"DeWitt $\Delta S_{\mathrm{eff}}$ ($N_f=15$)")
    ref_x = np.array([10.0, 1e4])
    ref_y = 0.45 * (10.0 / ref_x) ** 2
    ax0_top.loglog(ref_x, ref_y, color="#17202a", linestyle="--", linewidth=0.9,
                   label=r"$\propto m_H^{-4}$ asymptote")
    ax0_top.annotate(r"$4.45\times 10^{-7}$", xy=(1e4, 4.452e-7), xytext=(5e2, 4e-5),
                     arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.8),
                     fontsize=6.8, color="#1e8449", fontweight="bold")
    ax0_top.set_ylabel(r"$\Delta S_{\mathrm{DW}} > 0$")
    ax0_top.set_title(r"(a) Exact $N=40$ graph test ($m_H^2 \to 10^4$)")
    ax0_top.grid(True, which="both")
    ax0_top.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.95)
    ax0_top.tick_params(labelbottom=False)

    ax0_bot.semilogx(m2_pos, flat_pos, color="#6c3483", marker="v", markersize=3.5, linewidth=1.35,
                     label=r"Flat $\Delta S_{\mathrm{flat}}$ ($\to -116.6$)")
    ax0_bot.axhline(dec[0]["flat_delta_S_15"], color="#b03a2e", linestyle=":", linewidth=0.9,
                    label=r"Massless flat ($-103.1$)")
    ax0_bot.set_ylim(-121.0, -99.0)
    ax0_bot.set_xlabel(r"Heavy squared mass $m_H^2$")
    ax0_bot.set_ylabel(r"$\Delta S_{\mathrm{flat}} < 0$")
    ax0_bot.grid(True, which="both")
    ax0_bot.legend(loc="center left", fontsize=6.0, frameon=True, framealpha=0.95)

    hb = res["gate3_micro_and_69ensemble_audit"]["dw_bridge_hb_m_phi_k0"]
    g2 = res["gate2_sympy_derivations"]
    xm = [p["m_H"] for p in hb]
    y_phi = [p["mean_phi"] for p in hb]
    y_k0 = [p["kappa0"] for p in hb]
    y_k0_loc = [pt["k0_local_est"] for pt in g2["hb_empirical_vs_local_estimate"]["points"]]
    y_ord = [p["ord_over_N4"] for p in hb]

    ax1.plot(xm, y_k0, color="#1b4f72", marker="s", markersize=4.0, linewidth=1.4,
             label=r"Empirical $\kappa_0(m_H)$")
    ax1.plot(xm, y_k0_loc, color="#17202a", linestyle="--", linewidth=1.0,
             label=r"$1.45 + 7\ln(1+m_H^2/8)$")
    ax1.set_xlim(0.1, 6.4)
    ax1.set_ylim(0.0, 16.5)
    ax1.set_xlabel(r"Heavy mass $m_H$ ($1$ light $+ 14$ heavy)")
    ax1.set_ylabel(r"Bare coupling $\kappa_0(m_H)$", color="#1b4f72")
    ax1.tick_params(axis="y", colors="#1b4f72")
    ax1.set_title(r"(b) 4D CDT $1+14$ heavy-mass decoupling")
    ax1.grid(True)

    ax1_t = ax1.twinx()
    ax1_t.plot(xm, y_phi, color="#1e8449", marker="o", markersize=4.0, linewidth=1.4,
               label=r"Heavy RMS $\langle|\phi|\rangle$")
    ax1_t.plot(xm, [100.0 * o for o in y_ord], color="#b7950b", marker="^", markersize=3.8, linestyle="-.", linewidth=1.2,
               label=r"$100\times \max(\mathrm{deg})/N_4$")
    ax1_t.set_ylabel(r"$\langle|\phi|\rangle$ and $100\times \max(\mathrm{deg})/N_4$", color="#1e8449")
    ax1_t.tick_params(axis="y", colors="#1e8449")
    ax1_t.set_ylim(0.0, 3.8)

    h1, l1 = ax1.get_legend_handles_labels()
    h1t, l1t = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h1t, l1 + l1t, loc="upper left", fontsize=6.0, frameon=True, framealpha=0.95)

    fig.subplots_adjust(wspace=0.44)
    save_pdf(fig, FIG_DIR_P1, "fig2_dewitt_decoupling")


def make_p1_fig3(snap: dict, res: dict):
    setup_aps_style(6.6)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 3.15), dpi=300)

    fss = res["gate3_micro_and_69ensemble_audit"]["fss_9_branches"]
    specs = [
        ("K21_flat", r"Flat $N_f=15$ ($\kappa_0=-21$)", "#b03a2e", "v", "--"),
        ("C_nf15_flat", r"Flat $N_f=15$ ($\kappa_0=-20.06$)", "#6c3483", "v", "-"),
        ("C_pure", r"Pure CDT ($N_f=0$)", "#1b4f72", "^", ":"),
        ("C_r2", r"CDT + $R^2$ ($N_f=0$)", "#4d5656", "D", ":"),
        ("NF1_flat", r"Flat $N_f=1$", "#b7950b", "P", "-."),
        ("NF3_flat", r"Flat $N_f=3$*", "#7e5109", "X", "-."),
        ("DW15_cov", r"DeWitt $N_f=15$ ($m_H=0$)", "#1e8449", "o", "-"),
        ("DW_1plus14_cov", r"DeWitt $1+14$ ($m_H=6$)", "#2874a6", "s", "-"),
    ]
    x_grid = np.linspace(0.0, 0.042, 100)
    for bid, lbl, col, mk, ls in specs:
        pts = _get_branch_pts(snap, bid)
        xs = np.array([1000.0 / p["N4"][0] for p in pts])
        ys = np.array([p["max_ord_over_N4"][0] for p in pts])
        ye = np.array([p["max_ord_over_N4"][1] for p in pts])
        b0 = fss[bid]["b0_wls_1e3_over_N4"]
        b1 = fss[bid]["b1_wls"]
        b0_sq = fss[bid]["b0_wls_sqrtN4"]
        b0_sq_e = fss[bid]["b0_wls_sqrtN4_err"]
        ax0.errorbar(xs, ys, yerr=ye, color=col, marker=mk, markersize=3.5, linestyle="none", capsize=2.0)
        full_lbl = f"{lbl} ($b_0={b0:.3f}$; {b0_sq:+.3f}$\\pm${b0_sq_e:.3f})"
        ax0.plot(x_grid, b0 + b1 * x_grid, color=col, linestyle=ls, linewidth=1.15, label=full_lbl)

    ax0.axhline(0.0, color="#17202a", linewidth=0.7, alpha=0.5)
    ax0.set_xlim(0.0, 0.041)
    ax0.set_ylim(-0.002, 0.095)
    ax0.set_xlabel(r"Inverse 4-volume $10^3 / \langle N_4 \rangle$")
    ax0.set_ylabel(r"Hub fraction $\max(\mathrm{deg})/N_4$")
    ax0.set_title(r"(a) Infinite-volume hub extrapolation ($12\mathrm{k}\to 48\mathrm{k}$)")
    ax0.grid(True)
    ax0.legend(loc="upper left", fontsize=5.3, frameon=True, framealpha=0.95)

    curves = snap["curves"]
    prof_specs = [
        ("V12k_DW_1plus14", 3.53, "#5dade2", ":", 1.0, r"DeWitt $1+14$ $12\mathrm{k}$"),
        ("V24k_DW_1plus14", 3.53, "#2874a6", "--", 1.15, r"DeWitt $1+14$ $24\mathrm{k}$"),
        ("V48k_DW_1plus14", 3.53, "#1b4f72", "-", 1.65, r"DeWitt $1+14$ $48\mathrm{k}$ ($R^2=0.844$)"),
        ("V48k_DW15", 3.11, "#1e8449", "-.", 1.4, r"DeWitt $N_f=15$ $48\mathrm{k}$ ($R^2=0.501$)"),
        ("V80k_C_nf15", 2.05, "#6c3483", ":", 1.2, r"Flat $N_f=15$ $80\mathrm{k}$ ($C_b$, peak $\approx 17$)"),
    ]
    for key, dh, col, ls, lw, lbl in prof_specs:
        c = curves[key]
        v3 = np.asarray(c["v3_mean"], dtype=np.float64)
        n41 = float(c["N41_mean"])
        T = len(v3)
        tc = T // 2
        idx = np.arange(T, dtype=np.float64) - tc
        u = idx / (n41 ** (1.0 / dh))
        vt = (v3 / (n41 ** (1.0 - 1.0 / dh))) / (float(np.sum(v3)) / n41)
        ax1.plot(u, vt, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax1.set_xlim(-1.35, 1.35)
    ax1.set_ylim(0.14, 1.54)
    ax1.set_xlabel(r"Rescaled time $\tilde{\tau} = (\tau - \tau_{\mathrm{peak}}) / N_{41}^{1/d_H}$")
    ax1.set_ylabel(r"Normalized profile $\tilde{V}_3 = V_3 / N_{41}^{1 - 1/d_H}$")
    ax1.set_title(r"(b) Rescaled $S^4$ volume profiles")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=5.1, frameon=True, framealpha=0.95)

    ax_ins = ax1.inset_axes([0.66, 0.56, 0.31, 0.39])
    for key, dh, col, ls, lw, _ in prof_specs[-3:]:
        c = curves[key]
        v3 = np.asarray(c["v3_mean"], dtype=np.float64)
        n41 = float(c["N41_mean"])
        T = len(v3)
        idx = np.arange(T, dtype=np.float64) - (T // 2)
        u = idx / (n41 ** (1.0 / dh))
        vt = (v3 / (n41 ** (1.0 - 1.0 / dh))) / (float(np.sum(v3)) / n41)
        ax_ins.plot(u, vt, color=col, linestyle=ls, linewidth=1.0)
    ax_ins.set_xlim(-0.8, 0.8)
    ax_ins.set_ylim(0.0, 18.0)
    ax_ins.set_title(r"Full scale ($C_b$)", fontsize=6.0, pad=2)
    ax_ins.tick_params(labelsize=5.8)
    ax_ins.grid(True, alpha=0.35)

    fig.subplots_adjust(wspace=0.28)
    save_pdf(fig, FIG_DIR_P1, "fig3_fss_extrapolation_profiles")


def make_p1_fig4(snap: dict, res: dict):
    setup_aps_style(6.6)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 3.05), dpi=300)

    curves = snap["curves"]
    sd_specs = [
        ("V48k_C_pure", "#1b4f72", "-", 1.3, r"Pure CDT $48\mathrm{k}$"),
        ("V48k_C_r2", "#4d5656", "--", 1.2, r"CDT + $R^2$ $48\mathrm{k}$"),
        ("V48k_NF1", "#b7950b", "-.", 1.2, r"Flat $N_f=1$ $48\mathrm{k}$"),
        ("V48k_DW15", "#1e8449", "-", 1.5, r"DeWitt $N_f=15$ ($2.68\to 2.30\to 2.46$)"),
        ("V48k_DW_1plus14", "#2874a6", "-", 1.7, r"DeWitt $1+14$ ($2.70\to 2.54\to 2.80$)"),
        ("V48k_C_nf15", "#6c3483", ":", 1.35, r"Flat $N_f=15$ ($C_b$ overshoot $\approx 4.3$)"),
    ]
    ax0.axhline(4.0, color="#17202a", linestyle="--", linewidth=0.85, label=r"$d_S = 4$")
    ax0.axhline(2.0, color="#808b96", linestyle=":", linewidth=0.8, label=r"$d_S = 2$")

    for key, col, ls, lw, lbl in sd_specs:
        c = curves[key]
        sg = np.asarray(c["sigma"], dtype=np.float64)
        ds = np.asarray(c["ds_mean"], dtype=np.float64)
        m = (sg >= 4) & (ds > 0)
        ax0.plot(sg[m], ds[m], color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax0.set_xlim(4, 505)
    ax0.set_ylim(1.85, 5.80)
    ax0.set_xlabel(r"Diffusion step $\sigma$")
    ax0.set_ylabel(r"Spectral dimension $d_S(\sigma)$")
    ax0.set_title(r"(a) Spectral dimension flow at $N_{41}=48\mathrm{k}$")
    ax0.grid(True)
    ax0.legend(loc="upper center", ncol=2, fontsize=4.9, frameon=True, framealpha=0.95)

    fss = res["gate3_micro_and_69ensemble_audit"]["fss_9_branches"]
    order_keys = [
        ("C_pure", "Pure CDT", "#1b4f72", "^"),
        ("C_r2", r"CDT+$R^2$", "#4d5656", "D"),
        ("NF1_flat", r"Flat $N_f=1$", "#b7950b", "P"),
        ("NF3_flat", r"Flat $N_f=3$*", "#7e5109", "X"),
        ("DW15_cov", r"DeWitt $N_f=15$", "#1e8449", "o"),
        ("DW_1plus14_cov", r"DeWitt $1+14$", "#2874a6", "s"),
        ("C_nf15_flat", r"Flat $N_f=15$", "#6c3483", "v"),
        ("K21_flat", r"Flat $\kappa_0=-21$", "#b03a2e", "v"),
        ("K22_flat", r"Flat $\kappa_0=-22$", "#78281f", "v"),
    ]
    ax1.axvspan(-0.004, 0.015, color="#e8f5e9", alpha=0.5)
    ax1.axhspan(2.8, 4.3, color="#ebf5fb", alpha=0.35)
    ax1.axvline(0.015, color="#5d6d7e", linestyle="--", linewidth=0.8)
    ax1.axhline(4.0, color="#17202a", linestyle="--", linewidth=0.8)

    label_xy = {
        "DW_1plus14_cov": (0.025, 3.82),
        "NF1_flat": (0.025, 3.44),
        "C_pure": (0.036, 3.06),
        "DW15_cov": (0.064, 3.32),
        "C_r2": (0.026, 2.74),
        "NF3_flat": (0.001, 2.30),
        "C_nf15_flat": (0.034, 2.48),
        "K21_flat": (0.070, 2.26),
        "K22_flat": (0.075, 4.44),
    }

    for bid, short_lbl, col, mk in order_keys:
        v = fss[bid]
        b0 = v["b0_wls_1e3_over_N4"]
        b0e = v["b0_wls_err"]
        dh = v["d_H"]
        r2 = v["largest_cos3_stalk_r2"]
        ax1.errorbar([b0], [dh], xerr=[b0e], color=col, marker=mk, markersize=5.0, capsize=2.2, linestyle="none")
        tx, ty = label_xy[bid]
        ax1.annotate(
            f"{short_lbl} ($R^2={r2:.2f}$)",
            xy=(b0, dh),
            xytext=(tx, ty),
            fontsize=5.8,
            color=col,
            fontweight="bold" if bid == "DW_1plus14_cov" else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.75),
        )

    ax1.set_xlim(-0.004, 0.138)
    ax1.set_ylim(1.85, 5.15)
    ax1.set_xlabel(r"Asymptotic intercept $b_0$ ($10^3/\langle N_4\rangle \to 0$)")
    ax1.set_ylabel(r"Hausdorff dimension $d_H$")
    ax1.set_title(r"(b) Nine-branch scaling summary")
    ax1.grid(True)

    fig.subplots_adjust(wspace=0.28)
    save_pdf(fig, FIG_DIR_P1, "fig4_spectral_dim_phase_map")


def make_p2_fig1(l1: dict):
    setup_aps_style(6.3)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 2.95), dpi=300)

    s24 = l1["phase1a_24k_scans"]
    mh_keys = [
        ("V24k_DW15", 0.0),
        ("L1_mH_2_DW_1plus14", 2.0),
        ("L1_mH_4_DW_1plus14", 4.0),
        ("V24k_DW_1plus14", 6.0),
        ("L1_mH_10_DW_1plus14", 10.0),
    ]
    xs_mh = [m for _, m in mh_keys]
    n0_mh = [s24[k]["N0"][0] for k, _ in mh_keys]
    se_mh = [s24[k]["N0"][1] for k, _ in mh_keys]
    ord_mh = [s24[k]["max_ord_over_N4"][0] for k, _ in mh_keys]

    ax0.errorbar(xs_mh, n0_mh, yerr=se_mh, color="#1b4f72", marker="o", linewidth=1.35, markersize=3.8,
                 capsize=2.2, label=r"$\langle N_0 \rangle$ (0.139% $m_H\geq 2$; 0.616% all)")
    ax0.set_xlabel(r"Heavy mass $m_H$ ($\Delta\kappa_0 = +15.38$ for $m_H\geq 2$)")
    ax0.set_ylabel(r"Mean vertex count $\langle N_0 \rangle$", color="#1b4f72")
    ax0.set_ylim(3840, 3960)
    ax0.grid(True)

    ax0_r = ax0.twinx()
    ax0_r.plot(xs_mh, ord_mh, color="#1e8449", marker="s", linestyle="--", linewidth=1.1, markersize=3.3,
               label=r"$\max(\mathrm{deg})/N_4$ ($<0.02$)")
    ax0_r.set_ylabel(r"$\max(\mathrm{deg})/N_4$", color="#1e8449")
    ax0_r.set_ylim(0.0, 0.036)
    ax0.set_title(r"(a) Heavy-mass decoupling & $\alpha_E$ invariance")

    ae_txt = (
        r"$\alpha_E \in \{0.80, 1.00, 1.25\}$:" + "\n"
        + rf"$\langle N_0 \rangle = 3875.4$–$3890.0$ ({l1['phase1a_summary']['alphaE_n0_spread_pct']:.3f}%)" + "\n"
        + r"$d_S^{\mathrm{peak}} = 2.62$–$2.74$"
    )
    ax0.text(0.04, 0.06, ae_txt, transform=ax0.transAxes, fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9f9", edgecolor="#bfc9ca"))

    h0, l0 = ax0.get_legend_handles_labels()
    h1, l1_lbl = ax0_r.get_legend_handles_labels()
    ax0.legend(h0 + h1, l0 + l1_lbl, loc="upper right", fontsize=5.8, frameon=True)

    fss = l1["phase1b_4vol_fss_12k_to_80k"]
    for branch, col, mk, lbl in [
        ("DW15", "#1b4f72", "o", r"DeWitt $N_f=15$ ($b_0=0.00546\pm 0.00133$)"),
        ("DW_1plus14", "#1e8449", "D", r"DeWitt $1+14$ ($b_0=0.00535\pm 0.00054$)"),
    ]:
        pts = fss[branch]["points"]
        invN = [1000.0 / p["N4"][0] for p in pts]
        ord_y = [p["max_ord_over_N4"][0] for p in pts]
        ord_e = [p["max_ord_over_N4"][1] for p in pts]
        ax1.errorbar(invN, ord_y, yerr=ord_e, color=col, marker=mk, markersize=3.8, linewidth=1.3, capsize=2.2, label=lbl)
        xgrid = np.linspace(0.0, max(invN) * 1.08, 60)
        b0 = fss[branch]["b0"]
        b1 = fss[branch]["b1"]
        ax1.plot(xgrid, b0 + b1 * xgrid, color=col, linestyle=":", linewidth=1.0)

    ax1.axhspan(0.0, 0.030, color="#e8f5e9", alpha=0.5)
    ax1.axhline(0.045, color="#b03a2e", linestyle="--", linewidth=0.85, label=r"$C_b$ threshold ($0.045$)")
    ax1.annotate(r"$N_{41}=80\mathrm{k}$ ($N_4 \approx 2.0\times 10^5$)" + "\n" + r"No hub collapse; $+3.1$–$5.6\%$ $N_{32}$ drift",
                 xy=(0.005, 0.0078), xytext=(0.012, 0.0018),
                 arrowprops=dict(arrowstyle="->", color="#17202a", lw=0.8),
                 fontsize=5.9, bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef9e7", edgecolor="#d4ac0d"))
    ax1.set_xlabel(r"$10^3 / \langle N_4 \rangle$ ($N_{41} = 80\mathrm{k} \to 12\mathrm{k}$)")
    ax1.set_ylabel(r"Hub fraction $\max(\mathrm{deg})/N_4$")
    ax1.set_xlim(0.0, 0.040)
    ax1.set_ylim(0.0, 0.052)
    ax1.grid(True)
    ax1.set_title(r"(b) Four-volume scaling ($12\mathrm{k} \to 80\mathrm{k}$)")
    ax1.legend(loc="upper left", fontsize=5.8, frameon=True)

    fig.subplots_adjust(wspace=0.58)
    save_pdf(fig, FIG_DIR_P2, "fig1_decoupling_anisotropy_fss")


def make_p2_fig2(l2a: dict, l2: dict):
    setup_aps_style(6.3)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 2.95), dpi=300)

    qr = l2["level2b_quantum_ricci"]
    palette = [
        ("V24k_C_pure", "#4d5656", "o", r"Pure CDT $24\mathrm{k}$ ($-0.068$)"),
        ("V12k_C_nf15", "#b03a2e", "x", r"Flat $N_f=15$ $12\mathrm{k}$ ($-0.062$)"),
        ("V48k_DW15", "#2874a6", "^", r"DeWitt $N_f=15$ $48\mathrm{k}$ ($-0.066$)"),
        ("V48k_DW_1plus14", "#1e8449", "v", r"DeWitt $1+14$ $48\mathrm{k}$ ($-0.058$)"),
        ("V80k_DW15", "#1b4f72", "s", r"DeWitt $N_f=15$ $80\mathrm{k}$ ($-0.065$)"),
        ("V80k_DW_1plus14", "#145a32", "D", r"DeWitt $1+14$ $80\mathrm{k}$ ($-0.065$)"),
    ]
    for tag, col, mk, lbl in palette:
        if tag in qr:
            d = qr[tag]
            ax0.errorbar(d["deltas"], d["dbar_over_delta_mean"], yerr=d["dbar_over_delta_se"],
                         color=col, marker=mk, markersize=3.2, linewidth=1.1, capsize=1.8, label=lbl)

    ax0.set_xlabel(r"Geodesic sphere radius $\delta$")
    ax0.set_ylabel(r"Normalized distance $\bar{d}(S_p^\delta, S_{p'}^\delta) / \delta$")
    ax0.set_title(r"(a) Quantum Ricci curvature ($K_q > 0$)")
    ax0.grid(True)
    ax0.legend(loc="upper right", frameon=True, fontsize=5.6)

    pt = l2["level2c_parallel_tempering"]
    temps = pt["temperatures"]
    k0s = [t["kappa0"] for t in temps]
    n0s = [t["N0_mean"] for t in temps]
    n0_errs = [t["N0_std"] for t in temps]
    ords = [t["max_ord_over_N4"] for t in temps]

    ax1.errorbar(k0s, n0s, yerr=n0_errs, color="#6c3483", marker="o", linewidth=1.3, markersize=3.6,
                 capsize=2.2, label=r"$\langle N_0 \rangle$ ($25.6$–$31.0\%$ swaps)")
    ax1.set_xlabel(r"Bare coupling $\kappa_0$ (8-replica PT, $N_{41}=6000$)")
    ax1.set_ylabel(r"Mean vertex count $\langle N_0 \rangle$", color="#6c3483")
    ax1.grid(True)

    ax1_r = ax1.twinx()
    ax1_r.plot(k0s, ords, color="#1e8449", marker="D", linestyle="--", linewidth=1.15, markersize=3.3,
               label=r"$\max(\mathrm{deg})/N_4 \leq 0.0303$")
    ax1_r.axhline(0.045, color="#b03a2e", linestyle=":", linewidth=0.85, label=r"$C_b$ threshold")
    ax1_r.set_ylabel(r"$\max(\mathrm{deg})/N_4$", color="#1e8449")
    ax1_r.set_ylim(0.015, 0.050)
    ax1.set_title(r"(b) Parallel tempering & stiffness $\Gamma_{\mathrm{eff}}$")

    g80 = l2a["ensembles"]["V80k_DW_1plus14"]
    gsu2 = l2a["ensembles"]["su2_V24k_b2p2"]
    info = (
        r"Minisuperspace $S_{\mathrm{eff}}[N_3]$:" + "\n"
        + rf"DeWitt $1+14$ $80\mathrm{{k}}$: $\Gamma = {g80['gamma']:.2f}\pm {g80['gamma_se']:.2f}$" + "\n"
        + rf"$\mathrm{{SU(2)}}$ $\beta=2.2$ $24\mathrm{{k}}$: $\Gamma = {gsu2['gamma']:.1f}\pm {gsu2['gamma_se']:.1f}$"
    )
    ax1.text(0.04, 0.06, info, transform=ax1.transAxes, fontsize=5.8,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9f9", edgecolor="#bfc9ca"))

    h0, l0 = ax1.get_legend_handles_labels()
    h1, l1_lbl = ax1_r.get_legend_handles_labels()
    ax1.legend(h0 + h1, l0 + l1_lbl, loc="upper left", frameon=True, fontsize=5.6)

    fig.subplots_adjust(wspace=0.42)
    save_pdf(fig, FIG_DIR_P2, "fig2_qricci_and_pt")


def make_p2_fig3(l2: dict, ref_b: dict):
    setup_aps_style(6.3)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 2.95), dpi=300)

    su2 = l2["level2d_dynamical_su2"]
    c_rows = [r for r in ref_b["gate3_controls_and_high_beta_su2"]["campaign_c_su2_12k_beta_0_to_48"] if r["beta_su2"] > 0.0]
    betas = np.array([r["beta_su2"] for r in c_rows], dtype=np.float64)
    psp = np.array([r["mean_plaq_sp"][0] for r in c_rows], dtype=np.float64)
    psp_e = np.array([r["mean_plaq_sp"][1] for r in c_rows], dtype=np.float64)
    ptl = np.array([r["mean_plaq_tl"][0] for r in c_rows], dtype=np.float64)
    ptl_e = np.array([r["mean_plaq_tl"][1] for r in c_rows], dtype=np.float64)

    bgrid = np.linspace(0.05, 49.0, 200)
    pref = math.sqrt(5.0) / 180.0
    i_sp = bessel_iv(2, 5.5 * pref * bgrid) / bessel_iv(1, 5.5 * pref * bgrid)
    i_tl = bessel_iv(2, 4.5 * pref * bgrid) / bessel_iv(1, 4.5 * pref * bgrid)
    bgrid = np.concatenate(([0.0], bgrid))
    i_sp = np.concatenate(([0.0], i_sp))
    i_tl = np.concatenate(([0.0], i_tl))

    ax0.plot(bgrid, i_sp, color="#2874a6", linestyle="--", linewidth=1.0,
             label=r"1-plaq. $I_2/I_1$ ($k_{\mathrm{sp}}=5.5$)")
    ax0.plot(bgrid, i_tl, color="#b7950b", linestyle=":", linewidth=1.0,
             label=r"1-plaq. $I_2/I_1$ ($k_{\mathrm{tl}}=4.5$)")
    ax0.errorbar(betas, psp, yerr=psp_e, color="#1b4f72", marker="o", markersize=4.0, linewidth=1.15,
                 capsize=2.0, label=r"Spatial ($12\mathrm{k}$, $\beta \leq 48$)")
    ax0.errorbar(betas, ptl, yerr=ptl_e, color="#7e5109", marker="s", markersize=3.7, linewidth=1.1,
                 capsize=2.0, label=r"Timelike ($12\mathrm{k}$, $\beta \leq 48$)")
    ax0.errorbar([2.2], [su2["su2_V24k_b2p2"]["mean_plaq_sp"][0]], yerr=[su2["su2_V24k_b2p2"]["mean_plaq_sp"][1]],
                 color="#1e8449", marker="*", markersize=6.8, linestyle="none", label=r"Spatial ($24\mathrm{k},\;\beta=2.2$)")

    c2_rows = ref_b["gate3_controls_and_high_beta_su2"]["campaign_c2_b24_kappa0_retuning"]
    c2_175 = c2_rows[1]
    ax0.errorbar([24.0], [c2_175["mean_plaq_sp"][0]], yerr=[c2_175["mean_plaq_sp"][1]],
                 color="#c0392b", marker="P", markersize=5.8, linestyle="none",
                 label=r"Retuned $\kappa_0=17.5$ ($\beta=24$)")

    ax0.annotate("Cooperative\nenhancement\n($1.5$–$2.0{\\times}$)", xy=(24.0, 0.7358), xytext=(13.5, 0.80),
                 arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.8),
                 fontsize=5.6, bbox=dict(boxstyle="round,pad=0.22", facecolor="#ebf5fb", edgecolor="#85c1e9"))

    ax0.set_xlabel(r"Bare gauge coupling $\beta_{\mathrm{SU(2)}}$")
    ax0.set_ylabel(r"Mean plaquette $\langle \frac{1}{2}\mathrm{ReTr}\,U_p \rangle$")
    ax0.set_title(r"(a) $\mathrm{SU}(2)$ crossover vs. single-plaq. Bessel")
    ax0.set_xlim(0.0, 50.0)
    ax0.set_ylim(-0.02, 1.02)
    ax0.grid(True)
    ax0.legend(loc="lower right", frameon=True, fontsize=5.3)

    all_rows = ref_b["gate3_controls_and_high_beta_su2"]["campaign_c_su2_12k_beta_0_to_48"]
    b_all = np.array([r["beta_su2"] for r in all_rows], dtype=np.float64)
    ord_all = np.array([r["max_ord_over_N4"][0] for r in all_rows], dtype=np.float64)
    ord_err = np.array([r["max_ord_over_N4"][1] for r in all_rows], dtype=np.float64)
    n32_all = np.array([r["N32_over_N41"][0] for r in all_rows], dtype=np.float64)
    n32_err = np.array([r["N32_over_N41"][1] for r in all_rows], dtype=np.float64)

    ax1.errorbar(b_all, ord_all, yerr=ord_err, color="#1e8449", marker="D", linewidth=1.25, markersize=3.8,
                 capsize=2.0, label=r"$12\mathrm{k}$ $\max(\mathrm{deg})/N_4$")
    ax1.errorbar([2.2], [su2["su2_V24k_b2p2"]["max_ord_over_N4"][0]], yerr=[su2["su2_V24k_b2p2"]["max_ord_over_N4"][1]],
                 color="#145a32", marker="*", markersize=7.0, linestyle="none",
                 label=rf"$24\mathrm{{k}}$ ($\beta=2.2$): ${su2['su2_V24k_b2p2']['max_ord_over_N4'][0]:.4f}$")
    ax1.axhline(0.045, color="#b03a2e", linestyle="--", linewidth=0.85, label=r"$C_b$ threshold ($0.045$)")
    ax1.set_xlabel(r"Bare gauge coupling $\beta_{\mathrm{SU(2)}}$ (fixed $\kappa_0=15.10$)")
    ax1.set_ylabel(r"Hub fraction $\max(\mathrm{deg})/N_4$", color="#1e8449")
    ax1.set_xlim(-1.5, 50.0)
    ax1.set_ylim(0.008, 0.052)
    ax1.grid(True)

    ax1_r = ax1.twinx()
    ax1_r.errorbar(b_all, n32_all, yerr=n32_err, color="#6c3483", marker="^", linestyle="-.", linewidth=1.15,
                   markersize=3.8, capsize=2.0, label=r"Simplex ratio $N_{32}/N_{41}$")
    ax1_r.errorbar([24.0], [c2_175["N32_over_N41"][0]], yerr=[c2_175["N32_over_N41"][1]],
                   color="#c0392b", marker="P", markersize=6.0, linestyle="none",
                   label=rf"Retuned $\kappa_0=17.5$: $N_{{32}}/N_{{41}}={c2_175['N32_over_N41'][0]:.2f}$")
    ax1_r.annotate(r"$\kappa_0=17.5$ restores $C_{\mathrm{dS}}$", xy=(24.0, c2_175["N32_over_N41"][0]),
                   xytext=(25.5, 1.24),
                   arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8),
                   fontsize=5.4, bbox=dict(boxstyle="round,pad=0.20", facecolor="#fdedec", edgecolor="#e6b0aa"))
    ax1_r.set_ylabel(r"Simplex ratio $N_{32}/N_{41}$", color="#6c3483")
    ax1_r.set_ylim(1.1, 3.2)
    ax1.set_title(r"(b) $C_{\mathrm{dS}}$, gauge back-reaction & retuning")

    h0, l0 = ax1.get_legend_handles_labels()
    h1, l1_lbl = ax1_r.get_legend_handles_labels()
    ax1.legend(h0 + h1, l0 + l1_lbl, loc="upper left", frameon=True, fontsize=5.3)

    fig.subplots_adjust(wspace=0.58)
    save_pdf(fig, FIG_DIR_P2, "fig3_dynamical_su2_cdt")


def make_p2_fig4(l3: dict):
    setup_aps_style(6.3)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.15, 2.95), dpi=300)

    dw = l3["level3a_determinant_wall"]
    vkeys = ["n150", "n250", "n400"]
    n4_m = [dw[k]["N4_mean"] for k in vkeys]
    var_p = [dw[k]["reweight_dS_var_projected"] for k in vkeys]
    ess_p = [100.0 * dw[k]["kish_ess_fraction_projected"] for k in vkeys]

    ax0.plot(n4_m, var_p, color="#b03a2e", marker="o", linewidth=1.35, markersize=4.2,
             label=r"$\mathrm{Var}_{\mathrm{proj}}(\Delta S_{\det})$")
    ax0.set_xlabel(r"Mean 4-volume $\langle N_4 \rangle$ ($32$ configs each)")
    ax0.set_ylabel(r"Projected variance $\mathrm{Var}_{\mathrm{proj}}(\Delta S_{\det})$", color="#b03a2e")
    ax0.grid(True)

    ax0_r = ax0.twinx()
    ax0_r.plot(n4_m, ess_p, color="#1b4f72", marker="s", linestyle="--", linewidth=1.2, markersize=4.0,
               label="Projected Kish ESS (%)")
    ax0_r.set_ylabel("Projected Kish ESS (%)", color="#1b4f72")
    ax0_r.set_ylim(0.0, 30.0)
    ax0.set_title(r"(a) Exact $\ln\det(D_{\mathrm{KD}}^2+m^2)$ reweighting")

    su2_cx = l3["level3a_real_complexes"]["su2_V12k_b2p2_gauge_twisted"]
    kd_txt = (
        r"$12\mathrm{k}$ $D_{\mathrm{KD}}$ & $\mathrm{SU}(2)$ spectrum:" + "\n"
        + r"Betti $[1,1,0,1,1]$, $\chi=0$" + "\n"
        + rf"Untwisted $\lambda_1(\Delta_0) = {l3['level3a_real_complexes']['V12k_DW_1plus14_C_dS']['spectral_gaps_p0_to_p4'][0]:.4f}$" + "\n"
        + rf"$\mathrm{{SU}}(2)$ twisted gap $= {su2_cx['su2_mass_gap_lift']:.4f}$"
    )
    ax0.text(0.04, 0.40, kd_txt, transform=ax0.transAxes, fontsize=5.8,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9f9", edgecolor="#bfc9ca"))

    h0, l0 = ax0.get_legend_handles_labels()
    h1, l1_lbl = ax0_r.get_legend_handles_labels()
    ax0.legend(h0 + h1, l0 + l1_lbl, loc="upper left", frameon=True, fontsize=5.7)

    ww = l3["level3b_wick_sign_wall"]
    for vtag, col, mk, lbl in [
        ("n500", "#5d6d7e", "^", r"$N_{41}=500$ ($N_4=739$)"),
        ("n1000", "#1b4f72", "o", r"$N_{41}=1000$ ($N_4=1144$)"),
        ("n2000", "#1e8449", "s", r"$N_{41}=2000$ ($N_4=2165$)"),
        ("n4000", "#6c3483", "D", r"$N_{41}=4000$ ($N_4=4153$)"),
    ]:
        rows = ww[vtag]["wick_path"]
        phis = [r["phi_rad"] / math.pi for r in rows]
        gaps = [r["sign_wall_gap_proj_per_N4"] for r in rows]
        ax1.plot(phis, gaps, color=col, marker=mk, linewidth=1.2, markersize=3.6, label=lbl)

    ax1.set_xlabel(r"Wick rotation angle $\phi / \pi$ ($\alpha = e^{+i\phi}$)")
    ax1.set_ylabel(r"Sign-wall density $\Delta f_{\mathrm{proj}} / N_4$")
    ax1.set_title(r"(b) Complex Wick continuation sign wall")
    ax1.set_ylim(-0.001, 0.047)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, fontsize=5.7)

    th80 = l3["level3b_minisuperspace_thimbles"]["DW_1plus14_80k_gamma"]
    drift_val = th80["thimble_flows"][0]["max_Im_Phi_drift"]
    m_exp = int(math.floor(math.log10(drift_val)))
    m_man = drift_val / (10.0 ** m_exp)
    th_txt = (
        r"Super-Hubble thimble ($\Gamma=5.77$):" + "\n"
        + rf"$N_s = {th80['saddles'][0]['N_real']:.3f} {th80['saddles'][0]['N_imag']:+.3f}i$" + "\n"
        + rf"$\max|\Delta\mathrm{{Im}}\,\Phi| = {m_man:.1f}\times 10^{{{m_exp}}}$"
    )
    ax1.text(0.49, 0.035, th_txt, transform=ax1.transAxes, fontsize=5.6,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef9e7", edgecolor="#d4ac0d"))

    fig.subplots_adjust(wspace=0.56)
    save_pdf(fig, FIG_DIR_P2, "fig4_kahler_dirac_wick_thimble")


def main():
    snap = load_json("paper1_ensembles_snapshot.json")
    res = load_json("paper1_summary.json")
    l1 = load_json("paper2_decoupling_anisotropy.json")
    l2a = load_json("paper2_minisuperspace.json")
    l2 = load_json("paper2_su2_qricci_pt.json")
    l3 = load_json("paper2_frontier_diagnostics.json")
    ref_b = load_json("paper2_referee_benchmarks.json")

    make_p1_fig1(snap, res)
    make_p1_fig2(res)
    make_p1_fig3(snap, res)
    make_p1_fig4(snap, res)

    make_p2_fig1(l1)
    make_p2_fig2(l2a, l2)
    make_p2_fig3(l2, ref_b)
    make_p2_fig4(l3)
    print("Generated 8 deterministic PDF figures (4 Paper I + 4 Paper II).")


if __name__ == "__main__":
    main()
