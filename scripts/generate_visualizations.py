#!/usr/bin/env python3
"""
Deterministic 3D & Interactive Visualization Generator for 4D CDT Campaigns.

Reads audited campaign JSON summaries in data/campaigns/ and writes:
  1. docs/assets/cdt4d_hero_showcase.png      (2200x1240 dark-observatory 4-panel showcase)
  2. docs/assets/cdt4d_spacetime_orbit.gif    (960x500 rotating side-by-side 3D orbit)
  3. docs/index.html                          (self-contained offline/GitHub Pages 3D explorer)

Zero external CDNs, zero hardcoded machine paths, deterministic under SOURCE_DATE_EPOCH=0.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cdt4d_viz"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import iv as bessel_iv


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "campaigns"
DOCS_DIR = ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"

BG_DARK = "#060A14"
PANEL_BG = "#0B1120"
GRID_COL = "#1E293B"
TEXT_MAIN = "#E2E8F0"
TEXT_DIM = "#94A3B8"
CYAN = "#22D3EE"
TEAL = "#2DD4BF"
AMBER = "#F59E0B"
CORAL = "#FB7185"
VIOLET = "#A78BFA"
EMERALD = "#34D399"


def load_campaigns() -> tuple[dict, dict, dict]:
    p1 = json.loads((DATA_DIR / "paper1_ensembles_snapshot.json").read_text(encoding="utf-8"))
    p2 = json.loads((DATA_DIR / "paper2_su2_qricci_pt.json").read_text(encoding="utf-8"))
    ref = json.loads((DATA_DIR / "paper2_referee_benchmarks.json").read_text(encoding="utf-8"))
    return p1, p2, ref


def build_revolved_mesh(
    profile: np.ndarray,
    n_phi: int = 32,
    t_scale: float = 1.0,
    x_offset: float = 0.0,
    twist_per_slice: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a revolved 3D foliated surface (radius ~ v3^{1/3}) with helical triangulation.
    Returns vertices (N_t, n_phi, 3), centered t coordinates, and radial array r(t).
    """
    n_t = len(profile)
    # Periodic wrapping by appending the first slice to close the loop smoothly in visuals
    prof_closed = np.concatenate([profile, profile[:1]])
    r = np.power(np.maximum(prof_closed, 1.0), 1.0 / 3.0)
    t_coords = np.linspace(-t_scale, t_scale, n_t + 1)

    verts = np.zeros((n_t + 1, n_phi + 1, 3), dtype=np.float64)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi + 1)
    for i in range(n_t + 1):
        twist = (i % n_t) * twist_per_slice
        ang = phis + twist
        verts[i, :, 0] = r[i] * np.cos(ang) + x_offset
        verts[i, :, 1] = r[i] * np.sin(ang)
        verts[i, :, 2] = t_coords[i]
    return verts, t_coords, r


def draw_3d_foliation_matplotlib(
    ax: Axes3D,
    profile: np.ndarray,
    fit_profile: np.ndarray | None,
    cmap_name: str,
    title: str,
    subtitle: str,
    n_phi: int = 28,
    elev: float = 20.0,
    azim: float = -48.0,
    highlight_collapse: bool = False,
) -> None:
    """Render a crisp 3D triangulated foliation hourglass/droplet in mplot3d."""
    verts, _, r = build_revolved_mesh(profile, n_phi=n_phi, t_scale=11.0, twist_per_slice=0.12)
    r_max = float(np.max(r))
    r_norm = np.clip((r - np.min(r)) / max(r_max - float(np.min(r)), 1e-9), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]

    polys = []
    face_cols = []
    edge_cols = []
    n_t = verts.shape[0] - 1
    for i in range(n_t):
        c_val = 0.5 * (r_norm[i] + r_norm[i + 1])
        rgba = list(cmap(0.15 + 0.80 * c_val))
        rgba[3] = 0.78 if not highlight_collapse else (0.86 if c_val > 0.45 else 0.36)
        ec = (0.65, 0.92, 1.0, 0.24) if not highlight_collapse else (1.0, 0.65, 0.72, 0.26)
        for j in range(n_phi):
            v00 = verts[i, j]
            v10 = verts[i + 1, j]
            v11 = verts[i + 1, j + 1]
            v01 = verts[i, j + 1]
            # Split each quad along diagonal to show honest simplicial structure
            polys.append([v00, v10, v11])
            face_cols.append(rgba)
            edge_cols.append(ec)
            polys.append([v00, v11, v01])
            face_cols.append(rgba)
            edge_cols.append(ec)

    coll = Poly3DCollection(polys, facecolors=face_cols, edgecolors=edge_cols, linewidths=0.35)
    ax.add_collection3d(coll)

    if fit_profile is not None:
        f_verts, _, _ = build_revolved_mesh(fit_profile, n_phi=20, t_scale=11.0, twist_per_slice=0.0)
        step_t = max(1, (f_verts.shape[0] - 1) // 14)
        for i in range(0, f_verts.shape[0], step_t):
            ring = f_verts[i]
            ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color=AMBER, lw=1.05, alpha=0.80)

    lim = max(r_max * 1.12, 9.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-11.5, 11.5)
    ax.set_box_aspect((1.0, 1.0, 1.18))
    ax.view_init(elev=elev, azim=azim)
    ax.set_facecolor(PANEL_BG)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.04, 0.07, 0.14, 0.85))
        pane.set_edgecolor("#1E293B")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([-10, 0, 10])
    ax.set_zticklabels(["t=0", "t=T/2", "t=T"], color=TEXT_DIM, fontsize=8.5)
    ax.zaxis._axinfo["tick"]["color"] = TEXT_DIM
    ax.set_title(title, color=TEXT_MAIN, fontsize=12.5, fontweight="bold", pad=10)
    ax.text2D(0.5, 0.94, subtitle, transform=ax.transAxes, ha="center", va="top", color=TEXT_DIM, fontsize=9.2)


def bessel_ref(beta: np.ndarray, weight: float) -> np.ndarray:
    arg = weight * beta
    res = np.zeros_like(beta, dtype=np.float64)
    pos = arg > 1e-12
    res[pos] = bessel_iv(2, arg[pos]) / bessel_iv(1, arg[pos])
    return res


def generate_hero_png(p1: dict, p2: dict, ref: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": TEXT_MAIN,
        "xtick.color": TEXT_DIM,
        "ytick.color": TEXT_DIM,
        "text.color": TEXT_MAIN,
    })

    fig = plt.figure(figsize=(22.0, 12.4), dpi=100, facecolor=BG_DARK)
    gs = fig.add_gridspec(2, 2, left=0.045, right=0.97, top=0.89, bottom=0.07, wspace=0.16, hspace=0.24)

    # Panel A: 3D Covariant de Sitter Droplet (V48k_DW_1plus14)
    c_cov = p1["curves"]["V48k_DW_1plus14"]
    v3_cov = np.array(c_cov["v3_mean"], dtype=np.float64)
    fit_cov = np.array(c_cov["s4_cos3_fit"], dtype=np.float64)
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    draw_3d_foliation_matplotlib(
        ax1,
        v3_cov,
        fit_cov,
        cmap_name="winter",
        title="A. Covariant Fujikawa-DeWitt 1+14 Droplet (N41 = 48k)",
        subtitle="Foliated S1 x S3 radius r(t) ~ <V3>^(1/3) + amber cos^3 S4 fit rings",
        elev=19.0,
        azim=-42.0,
        highlight_collapse=False,
    )
    ax1.text2D(
        0.04, 0.05,
        f"max<V3> = {np.max(v3_cov):.1f}  |  ds(400) = {c_cov['ds_mean'][-1]:.3f}  |  hubs suppressed",
        transform=ax1.transAxes,
        color=TEAL, fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#081426", edgecolor="#134E4A", alpha=0.92),
    )

    # Panel B: 3D Flat-Measure Cb Bifurcation Collapse (V48k_C_nf15)
    c_flat = p1["curves"]["V48k_C_nf15"]
    v3_flat = np.array(c_flat["v3_mean"], dtype=np.float64)
    fit_flat = np.array(c_flat["s4_cos3_fit"], dtype=np.float64)
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    draw_3d_foliation_matplotlib(
        ax2,
        v3_flat,
        fit_flat,
        cmap_name="magma",
        title="B. Flat-Measure Nf = 15 Singular Collapse (N41 = 48k)",
        subtitle="Uncorrected vertex measure triggers singular-hub spike (<V3>_max = 1688.9)",
        elev=19.0,
        azim=-42.0,
        highlight_collapse=True,
    )
    ax2.text2D(
        0.04, 0.05,
        f"max<V3> = {np.max(v3_flat):.1f} (2.63x spike)  |  ds(UV peak) = {max(c_flat['ds_mean']):.2f} -> IR {c_flat['ds_mean'][-1]:.2f}",
        transform=ax2.transAxes,
        color=CORAL, fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1F0B14", edgecolor="#881337", alpha=0.92),
    )

    # Panel C: Quantum Ricci Curvature (Klitgaard-Loll) across 5 ensembles
    ax3 = fig.add_subplot(gs[1, 0], facecolor=PANEL_BG)
    q_palette = [
        ("V24k_C_pure", "Pure C (N41=24k)", "#38BDF8", "o"),
        ("V48k_DW15", "DeWitt Nf=15 (N41=48k)", TEAL, "s"),
        ("V48k_DW_1plus14", "DeWitt 1+14 (N41=48k)", EMERALD, "^"),
        ("V80k_DW15", "DeWitt Nf=15 (N41=80k)", AMBER, "D"),
        ("V80k_DW_1plus14", "DeWitt 1+14 (N41=80k)", VIOLET, "v"),
    ]
    q_dict = p2["level2b_quantum_ricci"]
    for key, label, col, marker in q_palette:
        ent = q_dict[key]
        deltas = np.array(ent["deltas"], dtype=np.float64)
        vals = np.array(ent["dbar_over_delta_mean"], dtype=np.float64)
        errs = np.array(ent["dbar_over_delta_se"], dtype=np.float64)
        slope = np.polyfit(deltas[1:], vals[1:], 1)[0]
        ax3.errorbar(
            deltas, vals, yerr=errs, fmt=marker + "-", color=col, lw=2.0, ms=5.5,
            capsize=3.0, alpha=0.94, label=f"{label}  (slope[2..8] {slope:+.4f})",
        )
    ax3.set_title("C. Klitgaard-Loll Quantum Ricci Curvature dbar(delta)/delta", color=TEXT_MAIN, fontsize=12.5, fontweight="bold", pad=10)
    ax3.set_xlabel("Geodesic Dual-Lattice Radius delta", fontsize=10.5)
    ax3.set_ylabel("Normalized Sphere Separation dbar(delta) / delta", fontsize=10.5)
    ax3.set_xlim(0.7, 8.3)
    ax3.set_ylim(1.24, 2.04)
    ax3.grid(True, color=GRID_COL, lw=0.7, alpha=0.75)
    ax3.legend(loc="upper right", fontsize=8.7, facecolor="#080E1C", edgecolor="#334155", labelcolor=TEXT_MAIN)
    ax3.text(
        0.03, 0.08,
        "Uniform negative slopes across all 24k-80k ensembles => positive effective Quantum Ricci curvature (Kq > 0)",
        transform=ax3.transAxes, color="#BAE6FD", fontsize=8.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#081426", edgecolor="#0369A1", alpha=0.92),
    )

    # Panel D: Dynamical SU(2) Regge-Wilson Plaquettes vs. Bessel Benchmark + Retuning
    ax4 = fig.add_subplot(gs[1, 1], facecolor=PANEL_BG)
    camp_c = [r for r in ref["gate3_controls_and_high_beta_su2"]["campaign_c_su2_12k_beta_0_to_48"] if r["beta_su2"] > 0.0]
    betas = np.array([r["beta_su2"] for r in camp_c], dtype=np.float64)
    sp_m = np.array([r["mean_plaq_sp"][0] for r in camp_c], dtype=np.float64)
    sp_e = np.array([r["mean_plaq_sp"][1] for r in camp_c], dtype=np.float64)
    tl_m = np.array([r["mean_plaq_tl"][0] for r in camp_c], dtype=np.float64)
    tl_e = np.array([r["mean_plaq_tl"][1] for r in camp_c], dtype=np.float64)

    pref = math.sqrt(5.0) / 180.0
    b_dense = np.linspace(0.8, 50.0, 250)
    ax4.plot(b_dense, bessel_ref(b_dense, 5.5 * pref), "--", color=CYAN, alpha=0.55, lw=1.6, label="Single-plaquette Bessel sp (I2/I1)")
    ax4.plot(b_dense, bessel_ref(b_dense, 4.5 * pref), ":", color=AMBER, alpha=0.65, lw=1.6, label="Single-plaquette Bessel tl (I2/I1)")

    ax4.errorbar(betas, sp_m, yerr=sp_e, fmt="o-", color=CYAN, lw=2.3, ms=6.5, capsize=3.5, label="Dynamical SU(2) spatial <1/2 Tr W_p> (k0=15.1)")
    ax4.errorbar(betas, tl_m, yerr=tl_e, fmt="s-", color=AMBER, lw=2.3, ms=6.0, capsize=3.5, label="Dynamical SU(2) timelike <1/2 Tr W_p> (k0=15.1)")

    # Stationary retuned point at beta=24.0, kappa0=17.5
    retune = [r for r in ref["gate3_controls_and_high_beta_su2"]["campaign_c2_b24_kappa0_retuning"] if abs(r["kappa0"] - 17.5) < 1e-6][0]
    ax4.scatter([24.0], [retune["mean_plaq_sp"][0]], s=130, marker="*", color=EMERALD, zorder=6,
                label=f"Stationary C_dS retuned (b=24, k0=17.5: {retune['coop_ratio_sp']:.2f}x Bessel)")

    ax4.annotate(
        "1.99x cooperative\nordering (b=24)",
        xy=(24.0, sp_m[betas == 24.0][0]), xytext=(14.5, 0.80),
        color=CYAN, fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.1),
    )
    ax4.set_title("D. Dynamical SU(2) Regge-Wilson Links vs. Exact Bessel I2/I1", color=TEXT_MAIN, fontsize=12.5, fontweight="bold", pad=10)
    ax4.set_xlabel("Gauge Coupling beta_SU(2)", fontsize=10.5)
    ax4.set_ylabel("Mean Plaquette Trace <1/2 Tr W_p>", fontsize=10.5)
    ax4.set_xlim(0.0, 50.5)
    ax4.set_ylim(-0.02, 1.02)
    ax4.grid(True, color=GRID_COL, lw=0.7, alpha=0.75)
    ax4.legend(loc="lower right", fontsize=8.3, facecolor="#080E1C", edgecolor="#334155", labelcolor=TEXT_MAIN)

    fig.suptitle(
        "Four-Dimensional Causal Dynamical Triangulations: DeWitt Measure, Bifurcation Suppression & SU(2) Quantum Ricci",
        color="#F8FAFC", fontsize=17.5, fontweight="bold", y=0.962,
    )
    fig.text(
        0.5, 0.922,
        "Audited Monte Carlo ensembles on S1 x S3  |  data/campaigns/paper1_ensembles_snapshot.json, paper2_su2_qricci_pt.json, paper2_referee_benchmarks.json",
        ha="center", color=TEXT_DIM, fontsize=10.5,
    )
    fig.text(
        0.5, 0.018,
        "Deterministic snapshot regenerated cleanly by scripts/generate_visualizations.py under SOURCE_DATE_EPOCH=0",
        ha="center", color="#64748B", fontsize=9.0,
    )

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = ASSETS_DIR / "cdt4d_hero_showcase.png"
    fig.savefig(out_png, dpi=100, facecolor=BG_DARK)
    plt.close(fig)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        path = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _project_and_rasterize_mesh(
    draw: ImageDraw.ImageDraw,
    verts: np.ndarray,
    r_norm: np.ndarray,
    fit_verts: np.ndarray | None,
    yaw: float,
    pitch: float,
    cx: float,
    cy: float,
    scale: float,
    palette_mode: str,
    pulse_slice: float,
) -> None:
    """Fast Painter's-algorithm 3D triangular foliation renderer for deterministic GIF frames."""
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cpit, spit = math.cos(pitch), math.sin(pitch)

    def rot(v: np.ndarray) -> np.ndarray:
        x = v[..., 0]
        y = v[..., 1]
        z = v[..., 2]
        x1 = x * cyaw - y * syaw
        y1 = x * syaw + y * cyaw
        z1 = z
        y2 = y1 * cpit - z1 * spit
        z2 = y1 * spit + z1 * cpit
        return np.stack([x1, y2, z2], axis=-1)

    rv = rot(verts)
    n_t = rv.shape[0] - 1
    n_phi = rv.shape[1] - 1
    light = np.array([0.45, -0.55, 0.70])
    light = light / np.linalg.norm(light)

    tris = []
    for i in range(n_t):
        # Spectral walker pulse boost when diffusion wave passes slice i
        dist_p = min(abs(i - pulse_slice), n_t - abs(i - pulse_slice))
        pulse = math.exp(-0.18 * dist_p * dist_p)
        rn = 0.5 * (r_norm[i] + r_norm[i + 1])

        if palette_mode == "collapse":
            base_r = 110 + 145 * (rn ** 0.7)
            base_g = 35 + 115 * (rn ** 1.6) + 55 * pulse
            base_b = 95 + 110 * (1.0 - rn) + 60 * pulse
        else:
            base_r = 18 + 75 * rn + 85 * pulse
            base_g = 115 + 125 * rn + 45 * pulse
            base_b = 175 + 75 * (1.0 - 0.3 * rn)

        for j in range(n_phi):
            p00, p10, p11, p01 = rv[i, j], rv[i + 1, j], rv[i + 1, j + 1], rv[i, j + 1]
            for a, b, c in ((p00, p10, p11), (p00, p11, p01)):
                depth = float((a[1] + b[1] + c[1]) / 3.0)
                nvec = np.cross(b - a, c - a)
                nlen = float(np.linalg.norm(nvec))
                if nlen < 1e-12:
                    continue
                nvec /= nlen
                shade = 0.38 + 0.62 * abs(float(np.dot(nvec, light)))
                col = (
                    int(max(12, min(255, base_r * shade))),
                    int(max(12, min(255, base_g * shade))),
                    int(max(12, min(255, base_b * shade))),
                )
                edge = (
                    int(max(24, min(255, col[0] * 0.68 + 45))),
                    int(max(24, min(255, col[1] * 0.68 + 55))),
                    int(max(24, min(255, col[2] * 0.68 + 65))),
                )
                pts2 = []
                for p in (a, b, c):
                    persp = 36.0 / (36.0 + p[1])
                    sx = cx + p[0] * scale * persp
                    sy = cy - p[2] * scale * persp
                    pts2.append((sx, sy))
                tris.append((depth, pts2, col, edge))

    # Draw back-to-front (largest depth y in camera frame first)
    tris.sort(key=lambda item: -item[0])
    for _, pts2, col, edge in tris:
        draw.polygon(pts2, fill=col, outline=edge)

    if fit_verts is not None:
        frv = rot(fit_verts)
        step = max(1, (frv.shape[0] - 1) // 10)
        for i in range(0, frv.shape[0], step):
            ring_pts = []
            for j in range(frv.shape[1]):
                p = frv[i, j]
                persp = 36.0 / (36.0 + p[1])
                ring_pts.append((cx + p[0] * scale * persp, cy - p[2] * scale * persp))
            draw.line(ring_pts, fill=(245, 158, 11), width=2)

    # Front-hemisphere longitudinal meridian ribs to emphasize 3D rotation
    for j in range(0, n_phi, max(1, n_phi // 4)):
        mer_pts = []
        for i in range(rv.shape[0]):
            p = rv[i, j]
            if p[1] <= 0.35 * np.max(np.abs(rv[..., 0])):
                persp = 36.0 / (36.0 + p[1])
                mer_pts.append((cx + p[0] * scale * persp, cy - p[2] * scale * persp))
            else:
                if len(mer_pts) >= 2:
                    draw.line(mer_pts, fill=(226, 232, 240), width=1)
                mer_pts = []
        if len(mer_pts) >= 2:
            draw.line(mer_pts, fill=(226, 232, 240), width=1)


def generate_orbit_gif(p1: dict) -> None:
    W, H = 900, 468
    SS = 2  # 2x supersampling -> crisp antialiased 900x468 GIF
    n_frames = 36

    c_flat = p1["curves"]["V48k_C_nf15"]
    c_cov = p1["curves"]["V48k_DW_1plus14"]
    v3_flat = np.array(c_flat["v3_mean"], dtype=np.float64)
    fit_flat = np.array(c_flat["s4_cos3_fit"], dtype=np.float64)
    v3_cov = np.array(c_cov["v3_mean"], dtype=np.float64)
    fit_cov = np.array(c_cov["s4_cos3_fit"], dtype=np.float64)

    verts_flat, _, r_flat = build_revolved_mesh(v3_flat, n_phi=16, t_scale=8.0, twist_per_slice=0.14)
    f_flat, _, _ = build_revolved_mesh(fit_flat, n_phi=18, t_scale=8.0, twist_per_slice=0.0)
    rn_flat = (r_flat - np.min(r_flat)) / max(np.max(r_flat) - np.min(r_flat), 1e-9)

    verts_cov, _, r_cov = build_revolved_mesh(v3_cov, n_phi=16, t_scale=8.0, twist_per_slice=0.14)
    f_cov, _, _ = build_revolved_mesh(fit_cov, n_phi=18, t_scale=8.0, twist_per_slice=0.0)
    rn_cov = (r_cov - np.min(r_cov)) / max(np.max(r_cov) - np.min(r_cov), 1e-9)

    font_title = _load_font(19 * SS, bold=True)
    font_sub = _load_font(12 * SS, bold=False)
    font_badge = _load_font(12 * SS, bold=True)
    font_small = _load_font(11 * SS, bold=False)

    frames = []
    for k in range(n_frames):
        img = Image.new("RGB", (W * SS, H * SS), (6, 10, 20))
        draw = ImageDraw.Draw(img)
        yaw = 2.0 * math.pi * k / n_frames
        pitch = 0.34 + 0.14 * math.sin(yaw)
        pulse_slice = (k / n_frames) * (len(v3_cov) - 1)

        # Panel cards
        draw.rounded_rectangle([18 * SS, 56 * SS, 441 * SS, 418 * SS], radius=12 * SS, fill=(11, 17, 32), outline=(30, 41, 59), width=2)
        draw.rounded_rectangle([459 * SS, 56 * SS, 882 * SS, 418 * SS], radius=12 * SS, fill=(11, 17, 32), outline=(30, 41, 59), width=2)

        _project_and_rasterize_mesh(
            draw, verts_flat, rn_flat, f_flat, yaw=yaw, pitch=pitch,
            cx=230 * SS, cy=240 * SS, scale=12.6 * SS, palette_mode="collapse", pulse_slice=pulse_slice,
        )
        _project_and_rasterize_mesh(
            draw, verts_cov, rn_cov, f_cov, yaw=yaw, pitch=pitch,
            cx=670 * SS, cy=240 * SS, scale=14.8 * SS, palette_mode="covariant", pulse_slice=pulse_slice,
        )

        # Top banner & panel headers
        draw.text((22 * SS, 12 * SS), "4D CDT Geometry: Flat-Measure Cb Collapse vs. Covariant Fujikawa-DeWitt", fill=(248, 250, 252), font=font_title)
        draw.text((22 * SS, 37 * SS), "Real N41 = 48k foliated spatial-volume profiles r(t) ~ <V3(t)>^(1/3) with amber cos^3 S4 reference rings", fill=(148, 163, 184), font=font_sub)

        draw.text((34 * SS, 68 * SS), "Flat Vertex Measure (Nf = 15): Cb Hub Spike", fill=(251, 113, 133), font=font_badge)
        draw.text((34 * SS, 394 * SS), f"max<V3> = {np.max(v3_flat):.1f}  |  ds(400) = {c_flat['ds_mean'][-1]:.2f}", fill=(253, 164, 175), font=font_small)

        draw.text((475 * SS, 68 * SS), "Covariant DeWitt 1+14: Restored de Sitter", fill=(45, 212, 191), font=font_badge)
        draw.text((475 * SS, 394 * SS), f"max<V3> = {np.max(v3_cov):.1f}  |  ds(400) = {c_cov['ds_mean'][-1]:.2f}", fill=(153, 246, 228), font=font_small)

        # Bottom orbit progress / telemetry strip
        bar_x0, bar_x1, bar_y = 22 * SS, 878 * SS, 434 * SS
        draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 9 * SS], radius=4 * SS, fill=(15, 23, 42), outline=(51, 65, 85), width=1)
        prog_w = int((bar_x1 - bar_x0) * (k + 1) / n_frames)
        draw.rounded_rectangle([bar_x0, bar_y, bar_x0 + prog_w, bar_y + 9 * SS], radius=4 * SS, fill=(34, 211, 238))
        draw.text((22 * SS, 448 * SS), f"Orbit Azimuth: {int(round(360.0 * k / n_frames)):03d} deg   |   Data: paper1_ensembles_snapshot.json (V48k_C_nf15 & V48k_DW_1plus14)", fill=(100, 116, 139), font=font_small)

        frames.append(img.resize((W, H), Image.Resampling.LANCZOS).quantize(colors=64, method=Image.Quantize.FASTOCTREE))

    out_gif = ASSETS_DIR / "cdt4d_spacetime_orbit.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )


def build_compact_explorer_payload(p1: dict, p2: dict, ref: dict) -> dict:
    """Extract compact audited arrays for embedding into docs/index.html (zero CDN)."""
    ensembles = {}
    meta_specs = [
        ("V48k_DW_1plus14", "Covariant DeWitt 1+14 (48k)", "Restored Phase C_dS (m_H=6.0, k0=15.1)", "covariant"),
        ("V48k_DW15", "Covariant DeWitt Nf=15 (48k)", "Degenerate heavy scalars suppressed (m_H=6.0)", "covariant"),
        ("V48k_C_pure", "Pure Gravity Phase C (48k)", "Benchmark AJL de Sitter baseline (Nf=0)", "pure"),
        ("V48k_C_nf15", "Flat Measure Nf=15 Collapse (48k)", "Bifurcation C_b hub spike (max V3 = 1688.9)", "collapse"),
        ("V80k_C_nf15", "Flat Measure Nf=15 Collapse (80k)", "Large-volume C_b spike (max V3 = 2761.0)", "collapse"),
    ]
    for key, label, desc, kind in meta_specs:
        c = p1["curves"][key]
        sig = c["sigma"]
        ds = c["ds_mean"]
        # Downsample ds(sigma) cleanly to ~40 log-spaced points for crisp offline plots
        idx = sorted(set(int(round(i)) for i in np.geomspace(1, len(sig), 40) - 1))
        ensembles[key] = {
            "label": label,
            "desc": desc,
            "kind": kind,
            "N41": round(c["N41_mean"], 1),
            "N4": round(c["N4_mean"], 1),
            "v3": [round(x, 2) for x in c["v3_mean"]],
            "fit": [round(x, 2) for x in c["s4_cos3_fit"]],
            "sigma": [int(sig[i]) for i in idx],
            "ds": [round(ds[i], 4) for i in idx],
            "ds_ir": round(ds[-1], 3),
            "ds_max": round(max(ds), 3),
        }

    qricci = {}
    for key in ("V24k_C_pure", "V48k_DW15", "V48k_DW_1plus14", "V80k_DW15", "V80k_DW_1plus14"):
        ent = p2["level2b_quantum_ricci"][key]
        deltas = ent["deltas"]
        means = ent["dbar_over_delta_mean"]
        ses = ent["dbar_over_delta_se"]
        slope = float(np.polyfit(deltas[1:], means[1:], 1)[0])
        qricci[key] = {
            "deltas": deltas,
            "mean": [round(x, 4) for x in means],
            "se": [round(x, 4) for x in ses],
            "slope": round(slope, 4),
        }

    su2_pts = []
    pref = math.sqrt(5.0) / 180.0
    for r in ref["gate3_controls_and_high_beta_su2"]["campaign_c_su2_12k_beta_0_to_48"]:
        if r["beta_su2"] <= 0.0:
            continue
        b = float(r["beta_su2"])
        su2_pts.append({
            "beta": b,
            "kappa0": r["kappa0"],
            "regime": r["regime"],
            "plaq_sp": round(r["mean_plaq_sp"][0], 4),
            "plaq_tl": round(r["mean_plaq_tl"][0], 4),
            "bessel_sp": round(float(bessel_iv(2, 5.5 * pref * b) / bessel_iv(1, 5.5 * pref * b)), 4),
            "bessel_tl": round(float(bessel_iv(2, 4.5 * pref * b) / bessel_iv(1, 4.5 * pref * b)), 4),
            "coop_sp": round(r["coop_ratio_sp"], 3),
            "ds150": round(r["ds_at_sigma150"], 3),
            "n32_n41": round(r["N32_over_N41"][0], 4),
        })
    retuned = [r for r in ref["gate3_controls_and_high_beta_su2"]["campaign_c2_b24_kappa0_retuning"] if abs(r["kappa0"] - 17.5) < 1e-6][0]
    su2_pts.append({
        "beta": 24.0,
        "kappa0": 17.5,
        "regime": "C_dS_restored (retuned k0=17.5)",
        "plaq_sp": round(retuned["mean_plaq_sp"][0], 4),
        "plaq_tl": round(retuned["mean_plaq_tl"][0], 4),
        "bessel_sp": round(float(bessel_iv(2, 5.5 * pref * 24.0) / bessel_iv(1, 5.5 * pref * 24.0)), 4),
        "bessel_tl": round(float(bessel_iv(2, 4.5 * pref * 24.0) / bessel_iv(1, 4.5 * pref * 24.0)), 4),
        "coop_sp": round(retuned["coop_ratio_sp"], 3),
        "ds150": round(retuned["ds_at_sigma150"], 3),
        "n32_n41": round(retuned["N32_over_N41"][0], 4),
    })

    return {"ensembles": ensembles, "qricci": qricci, "su2": su2_pts}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>4D CDT Interactive 3D Spacetime & SU(2) Ricci Explorer</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #060a14;
    --panel: #0b1120;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #22d3ee;
    --teal: #2dd4bf;
    --amber: #f59e0b;
    --coral: #fb7185;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  .wrap { max-width: 1380px; margin: 0 auto; padding: 18px 20px 32px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px;
    border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px;
  }
  h1 { font-size: 1.28rem; margin: 0; letter-spacing: -0.01em; color: #f8fafc; }
  .sub { font-size: 0.85rem; color: var(--muted); }
  .badge {
    font-size: 0.76rem; padding: 4px 10px; border-radius: 999px;
    background: #0f172a; border: 1px solid #334155; color: var(--cyan);
  }
  .grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px; display: flex; flex-direction: column; gap: 10px;
  }
  .card-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
  .card-title { font-size: 0.95rem; font-weight: 700; color: #f1f5f9; }
  canvas {
    width: 100%; display: block; border-radius: 8px;
    background: #050811; border: 1px solid #172033;
  }
  #view3d { height: 470px; cursor: grab; touch-action: none; }
  #view3d:active { cursor: grabbing; }
  #view2d { height: 265px; }
  .controls {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 10px; padding: 10px 12px; background: #080d1a; border: 1px solid #172033; border-radius: 10px;
  }
  .ctrl label { display: block; font-size: 0.76rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  select, input[type="range"] { width: 100%; accent-color: var(--cyan); }
  select {
    background: #0f172a; color: var(--text); border: 1px solid #334155;
    border-radius: 6px; padding: 6px 8px; font-size: 0.83rem;
  }
  .toggles { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 0.8rem; color: var(--text); }
  .toggles label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
  .stats { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .stat { background: #080d1a; border: 1px solid #172033; border-radius: 8px; padding: 9px 11px; }
  .stat .k { font-size: 0.73rem; color: var(--muted); }
  .stat .v { font-size: 1.04rem; font-weight: 700; color: #f8fafc; margin-top: 2px; }
  .tabs { display: flex; gap: 8px; }
  .tab {
    background: #0f172a; color: var(--muted); border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px; font-size: 0.78rem; cursor: pointer; font-weight: 600;
  }
  .tab.active { background: #164e63; color: #ecfeff; border-color: var(--cyan); }
  footer { margin-top: 14px; font-size: 0.78rem; color: #64748b; text-align: center; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>4D CDT Interactive Explorer — Fujikawa-DeWitt Measure, Bifurcation Collapse &amp; SU(2) Ricci</h1>
      <div class="sub">100% real audited campaign telemetry embedded from <code>data/campaigns/paper1_*.json</code> and <code>paper2_*.json</code></div>
    </div>
    <span class="badge">Drag to Orbit &bull; Scroll to Zoom &bull; Zero CDN</span>
  </header>

  <div class="controls" style="margin-bottom: 14px;">
    <div class="ctrl">
      <label for="ensembleSel">3D Spacetime Ensemble</label>
      <select id="ensembleSel"></select>
    </div>
    <div class="ctrl">
      <label for="su2Sel">Dynamical SU(2) Gauge Operating Point (<span id="su2ValLabel">beta=24.0</span>)</label>
      <input id="su2Sel" type="range" min="0" max="6" step="1" value="4" />
    </div>
    <div class="ctrl">
      <label>Geometry Overlay &amp; Render Mode</label>
      <div class="toggles">
        <label><input type="checkbox" id="chkSplit" checked /> Split Compare (Flat Collapse vs Covariant)</label>
        <label><input type="checkbox" id="chkFit" checked /> cos&sup3; S4 Fit</label>
        <label><input type="checkbox" id="chkWire" checked /> Simplicial Edges</label>
        <label><input type="checkbox" id="chkSpin" checked /> Auto-Orbit</label>
      </div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-head">
        <span class="card-title" id="title3d">3D Foliated S1 x S3 Spacetime Profile r(t) ~ &lt;V3(t)&gt;^(1/3)</span>
        <span class="sub" id="desc3d"></span>
      </div>
      <canvas id="view3d"></canvas>
    </div>

    <div class="card">
      <div class="card-head">
        <span class="card-title">Live Campaign Telemetry &amp; Observables</span>
        <div class="tabs">
          <button class="tab active" data-plot="qricci">Quantum Ricci</button>
          <button class="tab" data-plot="ds">Spectral d_s(sigma)</button>
          <button class="tab" data-plot="su2">SU(2) Bessel</button>
        </div>
      </div>

      <div class="stats" id="statsGrid"></div>
      <canvas id="view2d"></canvas>
      <div class="sub" id="plotNote"></div>
    </div>
  </div>

  <footer>
    Generated deterministically by <code>scripts/generate_visualizations.py</code> from audited C++20/GPU campaign JSONs.
  </footer>
</div>

<script>
const PAYLOAD = __PAYLOAD_JSON__;

const ensKeys = Object.keys(PAYLOAD.ensembles);
const ensSel = document.getElementById("ensembleSel");
ensKeys.forEach((k) => {
  const opt = document.createElement("option");
  opt.value = k;
  opt.textContent = PAYLOAD.ensembles[k].label;
  ensSel.appendChild(opt);
});
ensSel.value = "V48k_DW_1plus14";

const su2Sel = document.getElementById("su2Sel");
su2Sel.max = String(PAYLOAD.su2.length - 1);
su2Sel.value = "4";

const chkSplit = document.getElementById("chkSplit");
const chkFit = document.getElementById("chkFit");
const chkWire = document.getElementById("chkWire");
const chkSpin = document.getElementById("chkSpin");
const c3 = document.getElementById("view3d");
const c2 = document.getElementById("view2d");
const ctx3 = c3.getContext("2d");
const ctx2 = c2.getContext("2d");

let yaw = -0.72, pitch = 0.34, zoom = 1.0, activePlot = "qricci", pulse = 0.0;
let dragging = false, lastX = 0, lastY = 0;

c3.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener("pointerup", () => { dragging = false; });
window.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitch = Math.max(-1.15, Math.min(1.15, pitch + (e.clientY - lastY) * 0.007));
  lastX = e.clientX; lastY = e.clientY;
});
c3.addEventListener("wheel", (e) => {
  e.preventDefault();
  zoom = Math.max(0.55, Math.min(2.1, zoom * (e.deltaY > 0 ? 0.93 : 1.08)));
}, { passive: false });

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activePlot = btn.dataset.plot;
    draw2D();
  });
});
[ensSel, su2Sel, chkSplit, chkFit, chkWire].forEach((el) => el.addEventListener("input", () => { updateTelemetry(); draw2D(); }));

function fitCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  return { w, h, dpr };
}

function updateTelemetry() {
  const e = PAYLOAD.ensembles[ensSel.value];
  const s = PAYLOAD.su2[Number(su2Sel.value)];
  document.getElementById("su2ValLabel").textContent = `beta=${s.beta} (k0=${s.kappa0})`;
  document.getElementById("desc3d").textContent = chkSplit.checked
    ? "Left: Flat Nf=15 Cb Collapse (V48k_C_nf15)  |  Right: Covariant DeWitt 1+14 (V48k_DW_1plus14)"
    : e.desc;

  const stats = [
    ["Spatial-Slice Volume <N41> / <N4>", `${e.N41.toLocaleString()} / ${e.N4.toLocaleString()}`],
    ["Peak <V3> / Spectral d_s(IR)", `${Math.max(...e.v3).toFixed(1)}  |  d_s = ${e.ds_ir.toFixed(3)}`],
    [`SU(2) beta=${s.beta} Plaquette (sp / tl)`, `${s.plaq_sp.toFixed(4)} / ${s.plaq_tl.toFixed(4)}`],
    ["Coop. Bessel Enhancement & Regime", `${s.coop_sp.toFixed(2)}x  |  ${s.regime}`],
  ];
  document.getElementById("statsGrid").innerHTML = stats.map(
    ([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`
  ).join("");
}

function buildMesh(v3Arr, cx, scale, xOff) {
  const nT = v3Arr.length, nPhi = 22;
  const closed = [...v3Arr, v3Arr[0]];
  const rArr = closed.map((v) => Math.cbrt(Math.max(v, 1.0)));
  const rMin = Math.min(...rArr), rMax = Math.max(...rArr);
  const verts = [];
  for (let i = 0; i <= nT; i++) {
    const t = -8.4 + (16.8 * i) / nT;
    const twist = (i % nT) * 0.14;
    const ring = [];
    for (let j = 0; j <= nPhi; j++) {
      const a = (2 * Math.PI * j) / nPhi + twist;
      ring.push([rArr[i] * Math.cos(a) + xOff, rArr[i] * Math.sin(a), t]);
    }
    verts.push(ring);
  }
  return { verts, rArr, rMin, rMax, cx, scale };
}

function drawMesh(ctx, mesh, fitArr, cy, mode, coopBoost, pulseIdx) {
  const { verts, rArr, rMin, rMax, cx, scale } = mesh;
  const nT = verts.length - 1, nPhi = verts[0].length - 1;
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cpit = Math.cos(pitch), spit = Math.sin(pitch);

  const rot = (p) => {
    const x1 = p[0] * cyaw - p[1] * syaw;
    const y1 = p[0] * syaw + p[1] * cyaw;
    const y2 = y1 * cpit - p[2] * spit;
    const z2 = y1 * spit + p[2] * cpit;
    return [x1, y2, z2];
  };

  const tris = [];
  for (let i = 0; i < nT; i++) {
    const rn = (0.5 * (rArr[i] + rArr[i + 1]) - rMin) / Math.max(rMax - rMin, 1e-6);
    const dPulse = Math.min(Math.abs(i - pulseIdx), nT - Math.abs(i - pulseIdx));
    const pGlow = Math.exp(-0.2 * dPulse * dPulse);
    let br, bg, bb;
    if (mode === "collapse") {
      br = 120 + 135 * Math.pow(rn, 0.7); bg = 35 + 115 * Math.pow(rn, 1.5) + 55 * pGlow; bb = 95 + 110 * (1 - rn) + 55 * pGlow;
    } else {
      br = 16 + 70 * rn + 95 * coopBoost * rn + 75 * pGlow;
      bg = 115 + 120 * rn + 40 * pGlow;
      bb = 185 + 70 * (1 - 0.3 * rn) - 45 * coopBoost * rn;
    }
    for (let j = 0; j < nPhi; j++) {
      const a = rot(verts[i][j]), b = rot(verts[i + 1][j]), c = rot(verts[i + 1][j + 1]), d = rot(verts[i][j + 1]);
      for (const [p1, p2, p3] of [[a, b, c], [a, c, d]]) {
        const ux = p2[0]-p1[0], uy = p2[1]-p1[1], uz = p2[2]-p1[2];
        const vx = p3[0]-p1[0], vy = p3[1]-p1[1], vz = p3[2]-p1[2];
        const nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
        const nL = Math.hypot(nx, ny, nz) || 1;
        const shade = 0.38 + 0.62 * Math.abs((0.45*nx - 0.55*ny + 0.70*nz) / nL);
        const depth = (p1[1] + p2[1] + p3[1]) / 3;
        const pts = [p1, p2, p3].map((p) => {
          const persp = 36 / (36 + p[1]);
          return [cx + p[0] * scale * persp, cy - p[2] * scale * persp];
        });
        tris.push([depth, pts, `rgb(${Math.round(br*shade)},${Math.round(bg*shade)},${Math.round(bb*shade)})`]);
      }
    }
  }
  tris.sort((u, v) => v[0] - u[0]);
  const showWire = chkWire.checked;
  for (const [, pts, col] of tris) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); ctx.lineTo(pts[2][0], pts[2][1]); ctx.closePath();
    ctx.fillStyle = col; ctx.fill();
    if (showWire) { ctx.strokeStyle = "rgba(148,163,184,0.18)"; ctx.lineWidth = 0.6; ctx.stroke(); }
  }
  if (chkFit.checked && fitArr) {
    const fm = buildMesh(fitArr, cx, scale, 0);
    ctx.strokeStyle = "rgba(245,158,11,0.85)"; ctx.lineWidth = 1.6;
    const step = Math.max(1, Math.floor((fm.verts.length - 1) / 10));
    for (let i = 0; i < fm.verts.length; i += step) {
      ctx.beginPath();
      fm.verts[i].forEach((pt, idx) => {
        const p = rot(pt); const persp = 36 / (36 + p[1]);
        const sx = cx + p[0] * scale * persp, sy = cy - p[2] * scale * persp;
        if (idx === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }
  }
}

function draw3D() {
  const { w, h, dpr } = fitCanvas(c3);
  ctx3.save(); ctx3.scale(dpr, dpr);
  ctx3.fillStyle = "#050811"; ctx3.fillRect(0, 0, w, h);

  const s = PAYLOAD.su2[Number(su2Sel.value)];
  const coopBoost = Math.max(0, Math.min(1, (s.coop_sp - 1.0) / 1.0));
  const cy = h * 0.52;

  if (chkSplit.checked) {
    const eL = PAYLOAD.ensembles["V48k_C_nf15"];
    const eR = PAYLOAD.ensembles["V48k_DW_1plus14"];
    const sc = Math.min(w, h) * 0.032 * zoom;
    drawMesh(ctx3, buildMesh(eL.v3, w * 0.26, sc * 0.85, 0), eL.fit, cy, "collapse", 0, pulse % eL.v3.length);
    drawMesh(ctx3, buildMesh(eR.v3, w * 0.74, sc, 0), eR.fit, cy, "covariant", coopBoost, pulse % eR.v3.length);
    ctx3.font = "600 12px sans-serif";
    ctx3.fillStyle = "#fb7185"; ctx3.fillText("Flat Measure Nf=15 (Cb Spike: 1688.9)", 16, 24);
    ctx3.fillStyle = "#2dd4bf"; ctx3.fillText("Covariant DeWitt 1+14 (de Sitter: 642.6)", w * 0.52, 24);
    ctx3.strokeStyle = "#1e293b"; ctx3.beginPath(); ctx3.moveTo(w * 0.5, 14); ctx3.lineTo(w * 0.5, h - 14); ctx3.stroke();
  } else {
    const e = PAYLOAD.ensembles[ensSel.value];
    const sc = Math.min(w, h) * 0.038 * zoom * (e.kind === "collapse" ? 0.78 : 1.0);
    drawMesh(ctx3, buildMesh(e.v3, w * 0.5, sc, 0), e.fit, cy, e.kind, coopBoost, pulse % e.v3.length);
  }
  ctx3.restore();
}

function draw2D() {
  const { w, h, dpr } = fitCanvas(c2);
  ctx2.save(); ctx2.scale(dpr, dpr);
  ctx2.fillStyle = "#050811"; ctx2.fillRect(0, 0, w, h);
  const pad = { l: 48, r: 16, t: 18, b: 30 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  const mapX = (x, x0, x1) => pad.l + ((x - x0) / (x1 - x0)) * pw;
  const mapY = (y, y0, y1) => pad.t + ph - ((y - y0) / (y1 - y0)) * ph;

  // Grid
  ctx2.strokeStyle = "#172033"; ctx2.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const yy = pad.t + (ph * i) / 4;
    ctx2.beginPath(); ctx2.moveTo(pad.l, yy); ctx2.lineTo(w - pad.r, yy); ctx2.stroke();
  }

  ctx2.font = "11px sans-serif"; ctx2.fillStyle = "#94a3b8";
  if (activePlot === "qricci") {
    const cols = { V24k_C_pure: "#38bdf8", V48k_DW15: "#2dd4bf", V48k_DW_1plus14: "#34d399", V80k_DW15: "#f59e0b", V80k_DW_1plus14: "#a78bfa" };
    Object.entries(PAYLOAD.qricci).forEach(([k, q], idx) => {
      ctx2.strokeStyle = cols[k]; ctx2.lineWidth = 2; ctx2.beginPath();
      q.deltas.forEach((d, j) => {
        const x = mapX(d, 0.8, 8.2), y = mapY(q.mean[j], 1.25, 2.02);
        if (j === 0) ctx2.moveTo(x, y); else ctx2.lineTo(x, y);
      });
      ctx2.stroke();
      ctx2.fillStyle = cols[k]; ctx2.fillText(`${k} (${q.slope})`, w - 210, 26 + idx * 14);
    });
    ctx2.fillStyle = "#94a3b8"; ctx2.fillText("delta (geodesic step)", w * 0.45, h - 8);
    ctx2.fillText("2.0", 14, pad.t + 8); ctx2.fillText("1.25", 10, pad.t + ph);
    document.getElementById("plotNote").textContent = "Klitgaard-Loll Quantum Ricci dbar/delta: negative slopes[2..8] (-0.063 to -0.069) match positive S4-like curvature.";
  } else if (activePlot === "ds") {
    const e = PAYLOAD.ensembles[ensSel.value];
    const sMax = Math.max(...e.sigma);
    ctx2.strokeStyle = e.kind === "collapse" ? "#fb7185" : "#22d3ee"; ctx2.lineWidth = 2.4; ctx2.beginPath();
    e.sigma.forEach((sg, j) => {
      const x = mapX(sg, 0, sMax), y = mapY(e.ds[j], 1.0, 4.8);
      if (j === 0) ctx2.moveTo(x, y); else ctx2.lineTo(x, y);
    });
    ctx2.stroke();
    ctx2.fillStyle = "#94a3b8"; ctx2.fillText("Diffusion time sigma", w * 0.45, h - 8);
    ctx2.fillText("4.8", 16, pad.t + 8); ctx2.fillText("1.0", 16, pad.t + ph);
    document.getElementById("plotNote").textContent = `Spectral dimension flow d_s(sigma) for ${e.label}: UV peak ${e.ds_max}, IR asymptote ${e.ds_ir}.`;
  } else {
    const sActive = PAYLOAD.su2[Number(su2Sel.value)];
    const pts = PAYLOAD.su2.slice(0, 6);
    [[ "bessel_sp", "#22d3ee", true ], [ "plaq_sp", "#22d3ee", false ], [ "plaq_tl", "#f59e0b", false ]].forEach(([key, col, dash]) => {
      ctx2.save(); if (dash) ctx2.setLineDash([5, 4]);
      ctx2.strokeStyle = col; ctx2.lineWidth = 2; ctx2.beginPath();
      pts.forEach((p, j) => {
        const x = mapX(p.beta, 0, 50), y = mapY(p[key], 0.0, 1.0);
        if (j === 0) ctx2.moveTo(x, y); else ctx2.lineTo(x, y);
      });
      ctx2.stroke(); ctx2.restore();
    });
    const ax = mapX(sActive.beta, 0, 50), ay = mapY(sActive.plaq_sp, 0.0, 1.0);
    ctx2.fillStyle = "#34d399"; ctx2.beginPath(); ctx2.arc(ax, ay, 5.5, 0, Math.PI * 2); ctx2.fill();
    ctx2.fillStyle = "#94a3b8"; ctx2.fillText("beta_SU(2)", w * 0.45, h - 8);
    ctx2.fillText("1.0", 16, pad.t + 8); ctx2.fillText("0.0", 16, pad.t + ph);
    document.getElementById("plotNote").textContent = `Dashed: single-plaquette Bessel I2/I1; solid: dynamical SU(2) sp (cyan) & tl (amber). Green dot = selected operating point.`;
  }
  ctx2.restore();
}

function tick() {
  if (chkSpin.checked && !dragging) yaw += 0.008;
  pulse += 0.14;
  draw3D();
  requestAnimationFrame(tick);
}

window.addEventListener("resize", () => { draw3D(); draw2D(); });
updateTelemetry();
draw2D();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def generate_html_explorer(p1: dict, p2: dict, ref: dict) -> None:
    payload = build_compact_explorer_payload(p1, p2, ref)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, separators=(",", ":")))
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    p1, p2, ref = load_campaigns()
    generate_hero_png(p1, p2, ref)
    generate_orbit_gif(p1)
    generate_html_explorer(p1, p2, ref)
    print(f"Generated: {ASSETS_DIR / 'cdt4d_hero_showcase.png'}")
    print(f"Generated: {ASSETS_DIR / 'cdt4d_spacetime_orbit.gif'}")
    print(f"Generated: {DOCS_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
