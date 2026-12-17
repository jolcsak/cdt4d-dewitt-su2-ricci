#!/usr/bin/env python3
"""Verification Suite III: Minisuperspace Hessian, SU(2) Regge-Wilson Links, and Quantum Ricci.

Checks:
  1. SymPy exact discrete minisuperspace kinetic Hessian + synthetic AJL MCMC recovery (< 3% error).
  2. SymPy equilateral SU(2) Regge-Wilson hinge stiffness w_h = V_h / A_h^2 = sqrt(5)/180 and SciPy
     Bessel ratio I_2(2)/I_1(2) benchmark against the C++20 single-plaquette Monte Carlo.
  3. Compiled C++20 engine (`./build/cdt4d_engine --mode bench-su2-ricci`):
     - Quantum Ricci flat Z^4 vs positive-curvature S^2 drop
     - Dynamical SU(2) gauge invariance, sweep/move differential dS == full_action, manifold & resume
     - Parallel Tempering identity-replica swap sanity check
  4. Live small-volume (N41 = 800, 2-replica) Parallel Tempering vs single-kappa0 consistency test.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import warnings

warnings.filterwarnings(
    "ignore",
    message="bitcount function is deprecated",
    category=DeprecationWarning,
    module=r"mpmath\.",
)
import numpy as np
from scipy.special import iv as bessel_iv
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_CDT = REPO_ROOT / "build" / "cdt4d_engine"
OUT_JSON = REPO_ROOT / "data" / "verify_su2_ricci.json"


def derive_kinetic_hessian_and_hinge_sympy() -> dict:
    x, y = sp.symbols("x y", positive=True)
    K = (y - x) ** 2 / (x + y)
    d2K_dx2 = sp.simplify(sp.diff(K, x, 2))
    d2K_dy2 = sp.simplify(sp.diff(K, y, 2))
    d2K_dxdy = sp.simplify(sp.diff(sp.diff(K, x), y))
    assert sp.simplify(d2K_dx2 - 8 * y**2 / (x + y) ** 3) == 0
    assert sp.simplify(d2K_dy2 - 8 * x**2 / (x + y) ** 3) == 0
    assert sp.simplify(d2K_dxdy + 8 * x * y / (x + y) ** 3) == 0

    # Equilateral simplicial Regge-Wilson hinge geometric weight per simplex: (V4/10) / A^2
    V4_eq = sp.sqrt(5) / 96
    A_eq = sp.sqrt(3) / 4
    w_hinge_simplex = sp.simplify((V4_eq / 10) / (A_eq**2))
    assert sp.simplify(w_hinge_simplex - sp.sqrt(5) / 180) == 0
    return {
        "d2K_dx2": "8*y^2/(x+y)^3",
        "d2K_dy2": "8*x^2/(x+y)^3",
        "d2K_dxdy": "-8*x*y/(x+y)^3",
        "su2_hinge_weight_per_simplex": str(w_hinge_simplex),
    }


def _build_kinetic_hessian(v_mean: np.ndarray, periodic: bool = True) -> np.ndarray:
    T = len(v_mean)
    H = np.zeros((T, T), dtype=np.float64)
    n_links = T if periodic else (T - 1)
    for t in range(n_links):
        tp = (t + 1) % T
        x = max(1.0, float(v_mean[t]))
        y = max(1.0, float(v_mean[tp]))
        den = (x + y) ** 3
        hxx = 8.0 * y * y / den
        hyy = 8.0 * x * x / den
        hxy = -8.0 * x * y / den
        H[t, t] += hxx
        H[tp, tp] += hyy
        H[t, tp] += hxy
        H[tp, t] += hxy
    return H


def _extract_effective_gamma(samples_3d: np.ndarray, bulk_frac: float = 0.25) -> dict:
    M, R, T = samples_3d.shape
    flat = samples_3d.reshape(M * R, T)
    v_mean = np.mean(flat, axis=0)
    v_max, v_min = float(np.max(v_mean)), float(np.min(v_mean))
    peak_idx = int(np.argmax(v_mean))
    thresh = max(v_min + bulk_frac * (v_max - v_min), 12.0)
    idx_bulk = np.where(v_mean >= thresh)[0]
    rel = ((idx_bulk - peak_idx + T // 2) % T) - (T // 2)
    idx_bulk = idx_bulk[np.argsort(rel)]

    cen = flat - v_mean[None, :]
    C_all = np.einsum("ni,nj->ij", cen, cen) / max(1, len(flat) - 1)
    evals, evecs = np.linalg.eigh(C_all)
    s_cut = max(1e-12 * float(np.max(evals)), 1e-12)
    inv_s = np.where(evals > s_cut, 1.0 / np.maximum(evals, s_cut), 0.0)
    P_all = np.einsum("ik,k,jk->ij", evecs, inv_s, evecs)
    P_sub = P_all[np.ix_(idx_bulk, idx_bulk)]
    H_sub = _build_kinetic_hessian(v_mean, periodic=True)[np.ix_(idx_bulk, idx_bulk)]

    nn_P, nn_H, far_P = [], [], []
    k = len(idx_bulk)
    for a in range(k):
        for b in range(a + 1, k):
            d_ring = abs(int(idx_bulk[a]) - int(idx_bulk[b]))
            d_ring = min(d_ring, T - d_ring)
            if d_ring == 1:
                nn_P.append(P_sub[a, b])
                nn_H.append(H_sub[a, b])
            elif d_ring >= 2:
                far_P.append(P_sub[a, b])

    nn_P = np.asarray(nn_P, dtype=np.float64)
    nn_H = np.asarray(nn_H, dtype=np.float64)
    far_P = np.asarray(far_P, dtype=np.float64)
    c_far = float(np.median(far_P))
    P_nn_corr = nn_P - c_far
    denom = float(np.einsum("i,i->", nn_H, nn_H))
    inv_gamma = float(np.einsum("i,i->", nn_H, P_nn_corr) / denom)
    gamma = 1.0 / inv_gamma
    tridiag_leakage = float(np.mean(np.abs(far_P - c_far))) / max(1e-15, float(np.mean(np.abs(P_nn_corr))))
    return {"gamma": gamma, "tridiag_leakage": tridiag_leakage, "n_bulk_slices": int(k)}


def run_synthetic_ajl_benchmark(seed: int = 20261206) -> dict:
    rng = np.random.default_rng(seed)
    T = 40
    n41_target = 24000.0
    eps_vol = 0.0002
    gamma_true = 28.0
    t_idx = np.arange(T, dtype=np.float64)
    arg = np.abs(t_idx - T / 2.0) / (0.28 * T)
    prof0 = np.where(arg < 0.5 * math.pi, np.cos(arg) ** 3, 0.0)
    prof0 = 20.0 + (n41_target - 20.0 * T) * prof0 / np.sum(prof0)

    R, n_therm, n_meas = 16, 1200, 2500
    step_sigma, step_pair = 18.0, 45.0
    chains = np.tile(prof0[None, :], (R, 1))
    samples = np.zeros((n_meas, R, T), dtype=np.float64)

    def pair_cost(vl, vm, vr, pref):
        return (1.0 / gamma_true) * (((vm - vl) ** 2) / (vm + vl) + ((vr - vm) ** 2) / (vr + vm)) - 0.25 * np.cbrt(vm) + 5e-5 * ((vm - pref) ** 2)

    for sw in range(n_therm + n_meas * 3):
        for t in range(T):
            tm, tp = (t - 1) % T, (t + 1) % T
            old_v = chains[:, t].copy()
            cand_v = old_v + rng.normal(0.0, step_sigma, size=R)
            valid = cand_v > 5.0
            cs = np.where(valid, cand_v, old_v)
            vl, vr = chains[:, tm], chains[:, tp]
            old_sum = np.sum(chains, axis=1)
            new_sum = old_sum + (cs - old_v)
            ds = pair_cost(vl, cs, vr, prof0[t]) - pair_cost(vl, old_v, vr, prof0[t]) + eps_vol * ((new_sum - n41_target) ** 2 - (old_sum - n41_target) ** 2)
            acc = valid & ((ds <= 0.0) | (rng.random(size=R) < np.exp(-np.minimum(50.0, ds))))
            chains[:, t] = np.where(acc, cs, old_v)
        for t1 in range(1, T - 1):
            t2 = (t1 + 1) % T
            if t2 == 0:
                continue
            tm, tp = (t1 - 1) % T, (t2 + 1) % T
            dv = rng.normal(0.0, step_pair, size=R)
            o1, o2 = chains[:, t1].copy(), chains[:, t2].copy()
            c1, c2 = o1 + dv, o2 - dv
            valid = (c1 > 5.0) & (c2 > 5.0)
            c1s, c2s = np.where(valid, c1, o1), np.where(valid, c2, o2)
            v0, v3 = chains[:, tm], chains[:, tp]
            old_s = (1.0 / gamma_true) * (((o1 - v0) ** 2) / (o1 + v0) + ((o2 - o1) ** 2) / (o2 + o1) + ((v3 - o2) ** 2) / (v3 + o2)) - 0.25 * (np.cbrt(o1) + np.cbrt(o2)) + 5e-5 * ((o1 - prof0[t1]) ** 2 + (o2 - prof0[t2]) ** 2)
            new_s = (1.0 / gamma_true) * (((c1s - v0) ** 2) / (c1s + v0) + ((c2s - c1s) ** 2) / (c2s + c1s) + ((v3 - c2s) ** 2) / (v3 + c2s)) - 0.25 * (np.cbrt(c1s) + np.cbrt(c2s)) + 5e-5 * ((c1s - prof0[t1]) ** 2 + (c2s - prof0[t2]) ** 2)
            ds = new_s - old_s
            acc = valid & ((ds <= 0.0) | (rng.random(size=R) < np.exp(-np.minimum(50.0, ds))))
            chains[:, t1] = np.where(acc, c1s, o1)
            chains[:, t2] = np.where(acc, c2s, o2)
        if sw >= n_therm and (sw - n_therm) % 3 == 0:
            samples[(sw - n_therm) // 3] = chains

    rec = _extract_effective_gamma(samples)
    rel_err = abs(rec["gamma"] - gamma_true) / gamma_true
    assert rel_err < 0.03, f"Synthetic AJL recovery error {rel_err:.4f} >= 0.03"
    assert rec["tridiag_leakage"] < 0.08
    return {"gamma_true": gamma_true, "gamma_recovered": rec["gamma"], "rel_err": rel_err, "tridiag_leakage": rec["tridiag_leakage"]}


def run_cpp_su2_ricci_and_pt() -> tuple[dict, float, dict]:
    assert BIN_CDT.is_file(), f"Missing binary: {BIN_CDT}; run `make build` first."
    res = subprocess.run([str(BIN_CDT), "--mode", "bench-su2-ricci"], capture_output=True, text=True, check=True)
    b2 = json.loads(res.stdout)

    exact_scipy = float(bessel_iv(2, 2.0) / bessel_iv(1, 2.0))
    assert abs(b2["su2_single_plaq_exact_bessel"] - exact_scipy) < 1e-11
    mc_scipy_err = abs(b2["su2_single_plaq_mc"] - exact_scipy) / exact_scipy
    assert mc_scipy_err < 0.015
    assert b2["su2_gauge_inv_err"] < 1e-13
    assert b2["su2_sweep_dS_err"] < 5e-11
    assert b2["su2_move_dS_err"] < 1e-11
    assert b2["su2_manifold_ok"] == 1
    assert b2["su2_resume_err"] < 1e-11
    assert b2["pt_identity_acc"] == 1.0

    s2_qr = b2["qricci_s2_pos_dbar_over_delta"]
    assert s2_qr[-1] < s2_qr[1] - 0.10

    with tempfile.TemporaryDirectory(prefix="cdt4d_pt_bench_") as td:
        pt_dir = os.path.join(td, "pt")
        s0_dir = os.path.join(td, "s0")
        s1_dir = os.path.join(td, "s1")
        common = [
            "--slices", "8", "--target-n41", "800", "--delta", "0.6",
            "--n-fields", "0", "--guard", "0",
            "--therm-sweeps", "2000", "--total-sweeps", "12000",
            "--meas-every", "25", "--snap-every", "12000", "--sd-every", "12000",
            "--ckpt-every", "12000", "--seed", "7711",
        ]
        subprocess.run([str(BIN_CDT), "--mode", "prod", "--run-id", "pt_b", "--pt-kappa0-list", "2.15,2.30", "--kappa4", "0.31", "--pt-every", "5", "--replicas", "2", "--threads", "2", "--out-dir", pt_dir] + common, check=True, capture_output=True)
        with open(os.path.join(pt_dir, "status.json"), "r", encoding="utf-8") as fst:
            pt_st = json.load(fst)
        k4_0, k4_1 = float(pt_st["pt_kappa4"][0]), float(pt_st["pt_kappa4"][1])
        swap_acc_bench = float(pt_st["pt_swap_acc"][0])
        assert swap_acc_bench > 0.10

        subprocess.run([str(BIN_CDT), "--mode", "prod", "--run-id", "s0_b", "--kappa0", "2.15", "--kappa4", f"{k4_0:.10g}", "--adapt-k4", "0", "--replicas", "2", "--threads", "2", "--out-dir", s0_dir] + common, check=True, capture_output=True)
        subprocess.run([str(BIN_CDT), "--mode", "prod", "--run-id", "s1_b", "--kappa0", "2.30", "--kappa4", f"{k4_1:.10g}", "--adapt-k4", "0", "--replicas", "2", "--threads", "2", "--out-dir", s1_dir] + common, check=True, capture_output=True)

        def mean_n0_pt(hfile, col):
            vals = []
            with open(hfile, "r", encoding="utf-8") as fh:
                for ln in fh:
                    rec = json.loads(ln)
                    if rec.get("phase") == "production":
                        vals.append(rec["rep_N0"][col])
            return float(np.mean(vals))

        def mean_n0_ind(hfile):
            vals = []
            with open(hfile, "r", encoding="utf-8") as fh:
                for ln in fh:
                    rec = json.loads(ln)
                    if rec.get("phase") == "production":
                        vals.append(rec["N0"])
            return float(np.mean(vals))

        pt0 = mean_n0_pt(os.path.join(pt_dir, "history.jsonl"), 0)
        pt1 = mean_n0_pt(os.path.join(pt_dir, "history.jsonl"), 1)
        s0_m = mean_n0_ind(os.path.join(s0_dir, "history.jsonl"))
        s1_m = mean_n0_ind(os.path.join(s1_dir, "history.jsonl"))
        rel0, rel1 = abs(pt0 - s0_m) / s0_m, abs(pt1 - s1_m) / s1_m
        assert rel0 < 0.05 and rel1 < 0.05, f"PT vs single-kappa0 mismatch: {rel0:.4f}, {rel1:.4f}"
        pt_live = {
            "pt_swap_acc": swap_acc_bench,
            "frozen_k4": [k4_0, k4_1],
            "pt_k2p15_N0": pt0, "single_k2p15_N0": s0_m, "rel_diff_0": rel0,
            "pt_k2p30_N0": pt1, "single_k2p30_N0": s1_m, "rel_diff_1": rel1,
        }

    return b2, exact_scipy, pt_live


def main():
    sym = derive_kinetic_hessian_and_hinge_sympy()
    ajl = run_synthetic_ajl_benchmark()
    b2, exact_scipy, pt_live = run_cpp_su2_ricci_and_pt()
    payload = {
        "status": "PASS",
        "sympy": sym,
        "synthetic_ajl_benchmark": ajl,
        "scipy_bessel_ratio_exact": exact_scipy,
        "cpp_bench_su2_ricci": b2,
        "pt_vs_single_live_bench": pt_live,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    out = dict(payload)
    out["report_sha256_16"] = digest
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"PASS su2_ricci report_sha256_16={digest}")


if __name__ == "__main__":
    main()
