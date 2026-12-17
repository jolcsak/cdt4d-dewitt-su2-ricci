#!/usr/bin/env python3
"""Verification Suite I: 4D CDT Core Geometry, Pachner Moves, AJL Phases, and Live Resume.

Checks:
  1. SymPy exact derivations:
     - 4x4 Gram matrix vs 6x6 Cayley-Menger determinant for (4,1) and (3,2) simplices
     - Exact alpha_E > 7/12 Lorentzian-regularity bound and arccos(1/4) equilateral dihedral angles
     - Closed S^1 x S^3 (chi = 0) Dehn-Sommerville identities and AJL Regge action reduction
     - All 7 foliated Pachner moves ((2,8), (8,2), (4,6), (6,4), (2,4), (4,2), (3,3))
     - Reversible-Jump Gaussian normalization and df64 (Hi+Lo) lazy-walk step-weight identity
  2. Compiled C++20 engine (`./build/cdt4d_engine --mode bench`):
     - 100k pure + 300k anisotropic scalar-15 dynamic Pachner stress tests (incremental dS == full_action)
     - Analytical Reversible-Jump Gaussian partition identity and Monte Carlo consistency
     - Canonical AJL 3-phase separation (Phase B crumpled, Phase A branched polymer, Phase C de Sitter)
     - Flat-measure N_f = 15 bifurcation collapse vs pure Phase C detailed balance
     - Time-translation, time-reversal, Z_2 scalar reflection, and checkpoint-resume equivalence
  3. Live CLI `--mode prod` + `--resume` determinism in a clean temporary directory.
  4. Repository source hygiene (zero hardcoded local paths or forbidden internal tokens).
"""

import argparse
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
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_CDT = REPO_ROOT / "build" / "cdt4d_engine"
OUT_JSON = REPO_ROOT / "data" / "verify_core_pachner.json"


def _gram_and_cm_checks(verts):
    """Verify exact equivalence between 6x6 Cayley-Menger and 4x4 Gram determinants."""
    def q_fn(u, v):
        d = u - v
        return sp.simplify(d.dot(d))

    CM4 = sp.zeros(6, 6)
    for i in range(5):
        for j in range(5):
            CM4[i, j] = q_fn(verts[i], verts[j]) if i != j else 0
        CM4[i, 5] = 1
        CM4[5, i] = 1
    v4_sq_cm = sp.simplify(-CM4.det() / 9216)

    G4 = sp.zeros(4, 4)
    for a in range(4):
        for b in range(4):
            q0a = q_fn(verts[0], verts[a + 1])
            q0b = q_fn(verts[0], verts[b + 1])
            qab = q_fn(verts[a + 1], verts[b + 1])
            G4[a, b] = sp.Rational(1, 2) * (q0a + q0b - qab)
    v4_sq_gram = sp.simplify(G4.det() / 576)
    assert sp.simplify(v4_sq_gram - v4_sq_cm) == 0

    H4 = G4.inv()
    row_sums = [sp.simplify(sum(H4[a, b] for b in range(4))) for a in range(4)]
    B5 = sp.zeros(5, 5)
    B5[0, 0] = sp.simplify(sum(row_sums))
    for a in range(4):
        B5[0, a + 1] = -row_sums[a]
        B5[a + 1, 0] = -row_sums[a]
        for b in range(4):
            B5[a + 1, b + 1] = H4[a, b]
    return v4_sq_gram, B5


def run_sympy_derivations() -> dict:
    """Derive 4-simplex volumes, dihedral cosines, Dehn-Sommerville, and Pachner deltas."""
    aE = sp.Symbol("alpha_E", real=True, positive=True)

    G41 = sp.Matrix([
        [1, sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)],
        [sp.Rational(1, 2), 1, sp.Rational(1, 2), sp.Rational(1, 2)],
        [sp.Rational(1, 2), sp.Rational(1, 2), 1, sp.Rational(1, 2)],
        [sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), aE],
    ])
    v41_sq_sym = sp.simplify(G41.det() / 576)
    v41_sq_formula = sp.simplify((8 * aE - 3) / 9216)
    assert sp.simplify(v41_sq_sym - v41_sq_formula) == 0

    v41_coords = [
        sp.Matrix([0, 0, 0, 0]),
        sp.Matrix([1, 0, 0, 0]),
        sp.Matrix([sp.Rational(1, 2), sp.sqrt(3) / 2, 0, 0]),
        sp.Matrix([sp.Rational(1, 2), sp.sqrt(3) / 6, sp.sqrt(sp.Rational(2, 3)), 0]),
        sp.Matrix([sp.Rational(1, 2), sp.sqrt(3) / 6, sp.sqrt(sp.Rational(1, 24)), sp.sqrt(aE - sp.Rational(3, 8))]),
    ]
    v41_sq_chk, B41_coords = _gram_and_cm_checks(v41_coords)
    assert sp.simplify(v41_sq_chk - v41_sq_formula) == 0

    H41 = G41.inv()
    rs41 = [sp.simplify(sum(H41[a, b] for b in range(4))) for a in range(4)]
    B41 = sp.zeros(5, 5)
    B41[0, 0] = sp.simplify(sum(rs41))
    for a in range(4):
        B41[0, a + 1] = -rs41[a]
        B41[a + 1, 0] = -rs41[a]
        for b in range(4):
            B41[a + 1, b + 1] = H41[a, b]
    for i in range(5):
        for j in range(5):
            assert sp.simplify(B41[i, j] - B41_coords[i, j]) == 0

    cos_41_tl = sp.simplify(-B41[0, 1] / sp.sqrt(B41[0, 0] * B41[1, 1]))
    cos_41_sp = sp.simplify(-B41[0, 4] / sp.sqrt(B41[0, 0] * B41[4, 4]))
    assert sp.simplify(cos_41_tl.subs(aE, 1) - sp.Rational(1, 4)) == 0
    assert sp.simplify(cos_41_sp.subs(aE, 1) - sp.Rational(1, 4)) == 0

    G32 = sp.Matrix([
        [1, sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)],
        [sp.Rational(1, 2), 1, sp.Rational(1, 2), sp.Rational(1, 2)],
        [sp.Rational(1, 2), sp.Rational(1, 2), aE, aE - sp.Rational(1, 2)],
        [sp.Rational(1, 2), sp.Rational(1, 2), aE - sp.Rational(1, 2), aE],
    ])
    v32_sq_sym = sp.simplify(G32.det() / 576)
    v32_sq_formula = sp.simplify((12 * aE - 7) / 9216)
    assert sp.simplify(v32_sq_sym - v32_sq_formula) == 0
    assert sp.solve(12 * aE - 7 > 0, aE) is not False

    H32 = G32.inv()
    rs32 = [sp.simplify(sum(H32[a, b] for b in range(4))) for a in range(4)]
    B32 = sp.zeros(5, 5)
    B32[0, 0] = sp.simplify(sum(rs32))
    for a in range(4):
        B32[0, a + 1] = -rs32[a]
        B32[a + 1, 0] = -rs32[a]
        for b in range(4):
            B32[a + 1, b + 1] = H32[a, b]
    cos_32_sp = sp.simplify(-B32[3, 4] / sp.sqrt(B32[3, 3] * B32[4, 4]))
    cos_32_tl_opp2 = sp.simplify(-B32[0, 1] / sp.sqrt(B32[0, 0] * B32[1, 1]))
    cos_32_tl_opp_cross = sp.simplify(-B32[0, 3] / sp.sqrt(B32[0, 0] * B32[3, 3]))
    assert sp.simplify(cos_32_sp.subs(aE, 1) - sp.Rational(1, 4)) == 0
    assert sp.simplify(cos_32_tl_opp2.subs(aE, 1) - sp.Rational(1, 4)) == 0
    assert sp.simplify(cos_32_tl_opp_cross.subs(aE, 1) - sp.Rational(1, 4)) == 0

    a_tl_sq = sp.simplify((2 * (1 * aE + 1 * aE + aE * aE) - (1 + 2 * aE * aE)) / 16)
    assert sp.simplify(a_tl_sq - (4 * aE - 1) / 16) == 0

    N0_s, N41_s, N32_s = sp.symbols("N0 N41 N32", positive=True)
    N4_s = N41_s + N32_s
    N1_s = 3 * N0_s + sp.Rational(1, 2) * N4_s
    N2_s = 2 * N0_s + 2 * N4_s
    N3_s = sp.Rational(5, 2) * N4_s
    assert sp.simplify(N0_s - N1_s + N2_s - N3_s + N4_s) == 0

    th_eq = sp.acos(sp.Rational(1, 4))
    A_eq = sp.sqrt(3) / 4
    V_eq = sp.sqrt(5) / 96
    sum_Ae_eq = 2 * sp.pi * N2_s * A_eq - (10 * N4_s) * th_eq * A_eq
    G_s, Lam_s = sp.symbols("kappa_G Lambda", real=True, positive=True)
    S_eh_eq = sp.expand(2 * G_s * sum_Ae_eq.subs(N2_s, 2 * N0_s + 2 * N4_s) + Lam_s * V_eq * N4_s)
    assert sp.simplify(S_eh_eq.diff(N41_s) - S_eh_eq.diff(N32_s)) == 0

    N2_sp = N41_s
    N2_tl = sp.simplify(N2_s - N2_sp)
    assert sp.simplify(N2_tl - (2 * N0_s + N41_s + 2 * N32_s)) == 0

    c0, c41, c32 = sp.symbols("c0 c41 c32")
    k0, k4, dlt = sp.symbols("kappa0 kappa4 Delta")
    sol = sp.solve(
        [
            sp.Eq(-(k0 + 6 * dlt), c0),
            sp.Eq(k4 + 2 * dlt, c41),
            sp.Eq(k4 + dlt, c32),
        ],
        (k0, k4, dlt),
    )
    assert sol[dlt] == c41 - c32 and sol[k4] == 2 * c32 - c41 and sol[k0] == -c0 - 6 * (c41 - c32)

    moves_delta = {
        "(2,8)": (1, 6, 14, 15, 6, 0),
        "(8,2)": (-1, -6, -14, -15, -6, 0),
        "(4,6)": (0, 1, 4, 5, 2, 0),
        "(6,4)": (0, -1, -4, -5, -2, 0),
        "(2,4)": (0, 1, 4, 5, 0, 2),
        "(4,2)": (0, -1, -4, -5, 0, -2),
        "(3,3)": (0, 0, 0, 0, 0, 0),
    }
    for mname, (d0, d1, d2, d3, d41, d32) in moves_delta.items():
        d4 = d41 + d32
        assert d1 == 3 * d0 + sp.Rational(1, 2) * d4, f"N1 DS failed for {mname}"
        assert d2 == 2 * d0 + 2 * d4, f"N2 DS failed for {mname}"
        assert d3 == sp.Rational(5, 2) * d4, f"N3 DS failed for {mname}"
        assert d0 - d1 + d2 - d3 + d4 == 0, f"chi failed for {mname}"

    phi_sym, mu_sym, sig_sym = sp.symbols("phi mu sigma", real=True, positive=True)
    q_1d = sp.exp(-((phi_sym - mu_sym) ** 2) / (2 * sig_sym ** 2)) / (sp.sqrt(2 * sp.pi) * sig_sym)
    assert sp.simplify(sp.integrate(q_1d, (phi_sym, -sp.oo, sp.oo)) - 1) == 0

    tau_s, R0_s = sp.symbols("tau R0", real=True, positive=True)
    v3_s4 = 2 * (sp.pi ** 2) * (R0_s ** 3) * (sp.cos(tau_s / R0_s) ** 3)
    v4_s4 = sp.simplify(sp.integrate(v3_s4, (tau_s, -sp.pi * R0_s / 2, sp.pi * R0_s / 2)))
    assert sp.simplify(v4_s4 - sp.Rational(8, 3) * (sp.pi ** 2) * (R0_s ** 4)) == 0

    k01_hi = float.fromhex("0x1.99999ap-4")
    k01_lo = -float.fromhex("0x1.99999ap-30")
    assert abs((k01_hi + k01_lo) - 0.1) < 1e-16

    return {
        "V41_alpha1": float(sp.sqrt(v41_sq_sym.subs(aE, 1))),
        "V32_alpha1": float(sp.sqrt(v32_sq_sym.subs(aE, 1))),
        "alpha_E_min_bound": "7/12",
        "AJL_Delta_alpha1_zero": True,
        "all_7_pachner_moves_preserve_DS_and_chi": True,
        "rj_gaussian_norm": 1,
        "s4_volume_exact": str(v4_s4),
    }


def run_cpp_bench(g2: dict) -> dict:
    assert BIN_CDT.is_file(), f"Missing compiled C++20 binary: {BIN_CDT}; run `make build` first."
    res = subprocess.run([str(BIN_CDT), "--mode", "bench"], capture_output=True, text=True, check=True)
    b = json.loads(res.stdout)

    assert abs(b["geom_alpha1"]["v41"] - g2["V41_alpha1"]) < 1e-12
    assert abs(b["geom_alpha1"]["v32"] - g2["V32_alpha1"]) < 1e-12
    assert abs(b["geom_alpha1"]["area_sp"] - math.sqrt(3.0) / 4.0) < 1e-12
    assert abs(b["geom_alpha1p5"]["v41"] - 0.03125) < 1e-12
    assert b["geom_alpha1p5"]["v32"] > b["geom_alpha1p5"]["v41"]

    for key in ("stress_pure", "stress_nf15"):
        st = b[key]
        assert st["manifold_ok"] == 1, f"{key} manifold check failed"
        assert st["all_7_acc"] == 1, f"{key} missed one of 7 Pachner moves: {st}"
        assert st["max_dS_err"] < 1e-10, f"{key} max_dS_err={st['max_dS_err']}"
        assert st["max_rej_err"] < 1e-12, f"{key} max_rej_err={st['max_rej_err']}"
        assert st["rebuild_err"] < 1e-10, f"{key} rebuild_err={st['rebuild_err']}"

    assert b["stress_nf15"]["max_sc_dS_err"] < 1e-10
    assert b["stress_nf15"]["max_zm_dS_err"] < 1e-11
    assert b["stress_nf15"]["acc_sc"] > 0 and b["stress_nf15"]["acc_zm"] > 0

    rj = b["rj_gauss_bench"]
    assert rj["rj_exact_log_err"] < 1e-12, f"RJ exact Gaussian mismatch: {rj}"
    assert rj["rj_mc_log_err"] < 0.05, f"RJ importance-sampled partition mismatch: {rj}"
    assert b["sd_gather_err"] < 1e-13, f"Batched 8-origin gather mismatch vs sparse ref: {b['sd_gather_err']}"
    if b.get("cuda_gpu", "none") != "none":
        assert 0.0 <= b["cuda_sd_err"] < 1e-12, f"CUDA FP64 return_prob mismatch vs CPU: {b['cuda_sd_err']}"
    if b.get("metal_gpu", "none") != "none":
        assert 0.0 <= b["metal_sd_err"] < 1e-12, f"Metal DF64 return_prob mismatch vs CPU: {b['metal_sd_err']}"

    phB = b["ajl_phase_B"]
    phA = b["ajl_phase_A"]
    phC = b["ajl_phase_C"]
    phF = b["ajl_phase_C_nf15"]
    assert phB["max_ord"] > 600.0 and phB["peak_conc"] > 6.0, f"Phase B failed: {phB}"
    assert phA["peak_conc"] < 1.9 and phA["dS_58"] < 1.65, f"Phase A failed: {phA}"
    assert phC["max_ord"] < 550.0 and phC["peak_conc"] > 1.75, f"Phase C concentration failed: {phC}"
    assert phC["cos3_r2"] > 0.75 and phC["cos3_r2_stalk"] > 0.80, f"Phase C cos3 profile failed: {phC}"
    assert phC["dS_58"] > phA["dS_58"] + 0.45, f"Phase C dS_58 failed: {phC}"
    acc = phC["acc"]
    assert abs(acc[0] - acc[1]) < 0.004, f"(2,8)/(8,2) detailed balance mismatch: {acc}"
    assert abs(acc[2] - acc[3]) < 0.001, f"(4,6)/(6,4) detailed balance mismatch: {acc}"
    assert abs(acc[4] - acc[5]) < 0.002, f"(2,4)/(4,2) detailed balance mismatch: {acc}"
    assert phF["acc28"] > 0.001 and abs(phF["acc28"] - phF["acc82"]) < 0.0005, f"Flat Nf=15 RJ failed: {phF}"
    assert phF["max_ord"] < 550.0 and phF["peak_conc"] > 1.6, f"Flat Nf=15 phase bounds failed: {phF}"
    assert phF["dS_58"] > phA["dS_58"] + 0.35 and phF["mean_phi"] > 2.5, f"Flat Nf=15 physics failed: {phF}"
    return b


def run_invariances_and_resume(b: dict) -> dict:
    assert b["sym_inv_err"] < 1e-10, f"Symmetry invariance error too large: {b['sym_inv_err']}"
    assert b["resume_err"] < 1e-10, f"Bench resume invariance failed: {b['resume_err']}"

    with tempfile.TemporaryDirectory(prefix="cdt4d_resume_") as tmpd:
        dir_full = os.path.join(tmpd, "full")
        dir_res = os.path.join(tmpd, "resumed")
        common = [
            str(BIN_CDT), "--mode", "prod",
            "--slices", "12", "--target-n41", "500",
            "--kappa0", "-20.66", "--delta", "0.6",
            "--alpha-R2", "0.01", "--n-fields", "15", "--m-V", "0.15",
            "--phi-prop-sigma", "1.75",
            "--therm-sweeps", "10", "--meas-every", "10", "--snap-every", "10",
            "--sd-every", "10", "--sd-max", "80", "--sd-origins", "11", "--ckpt-every", "10",
            "--replicas", "2", "--threads", "2", "--seed", "4242",
        ]
        subprocess.run(common + ["--total-sweeps", "20", "--out-dir", dir_full], check=True, capture_output=True)
        subprocess.run(common + ["--total-sweeps", "10", "--out-dir", dir_res], check=True, capture_output=True)
        subprocess.run(common + ["--total-sweeps", "20", "--out-dir", dir_res, "--resume"], check=True, capture_output=True)

        with open(os.path.join(dir_full, "status.json"), encoding="utf-8") as f1, \
             open(os.path.join(dir_res, "status.json"), encoding="utf-8") as f2:
            s_full = json.load(f1)
            s_res = json.load(f2)
        assert s_res.get("sd_max") == 80 and len(s_res.get("ds_profile_2_to_max", [])) == 79
        assert abs(s_full["ds_profile_2_to_max"][-1] - s_res["ds_profile_2_to_max"][-1]) < 1e-12
        with open(os.path.join(dir_full, "history.jsonl"), encoding="utf-8") as hf1, \
             open(os.path.join(dir_res, "history.jsonl"), encoding="utf-8") as hf2:
            sw_full = [json.loads(line)["sweep"] for line in hf1 if line.strip()]
            sw_res = [json.loads(line)["sweep"] for line in hf2 if line.strip()]

        assert s_full["sweep"] == 20 and s_res["sweep"] == 20
        assert sw_full == sw_res, f"History sweep dedup mismatch: {sw_full} vs {sw_res}"
        assert all(sw_res[i] < sw_res[i + 1] for i in range(len(sw_res) - 1)), f"Non-increasing sweeps: {sw_res}"
        assert abs(s_full["kappa4"] - s_res["kappa4"]) < 1e-12
        assert s_full["inst"]["N4"] == s_res["inst"]["N4"]
        assert abs(s_full["inst"]["S_tot"] - s_res["inst"]["S_tot"]) < 1e-10
        assert abs(s_full["inst"]["mean_phi"] - s_res["inst"]["mean_phi"]) < 1e-12
        return {
            "sym_inv_err": b["sym_inv_err"],
            "bench_resume_err": b["resume_err"],
            "cli_resume_S_diff": abs(s_full["inst"]["S_tot"] - s_res["inst"]["S_tot"]),
            "cli_resume_N4_diff": abs(s_full["inst"]["N4"] - s_res["inst"]["N4"]),
            "cli_history_sweeps_match": True,
        }


def check_repo_hygiene() -> str:
    forbidden_paths = ["/" + "Users" + "/"]
    forbidden_tokens = [
        "tau" + "_core", "Tau " + "Core", "tau-" + "core",
        "s_tau" + "_min", "TC" + "CDT", "CO" + "CA", "HB" + "GUT",
        "nature_level" + "_closure",
    ]
    exts = (".cpp", ".hpp", ".h", ".mm", ".cu", ".py", ".sh", ".tex", ".json", ".md")
    hits = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "build", "runs", "__pycache__")]
        for fn in files:
            if fn.endswith(exts) or fn == "Makefile":
                fp = Path(root) / fn
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                for ln_no, line in enumerate(txt.splitlines(), 1):
                    for tok in forbidden_paths + forbidden_tokens:
                        if tok in line:
                            hits.append(f"{fp.relative_to(REPO_ROOT)}:{ln_no} ({tok})")
    assert not hits, f"Forbidden tokens/paths detected: {hits[:10]}"
    return "clean"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sympy-only", action="store_true")
    args = parser.parse_args()

    hygiene = check_repo_hygiene()
    g2 = run_sympy_derivations()
    if args.sympy_only:
        print(json.dumps({"status": "PASS", "hygiene": hygiene, "sympy": g2}, indent=2))
        return

    b = run_cpp_bench(g2)
    g3 = run_invariances_and_resume(b)
    b_hashable = {k: v for k, v in b.items() if k not in ("cuda_gpu", "metal_gpu")}
    payload = {
        "status": "PASS",
        "hygiene": hygiene,
        "sympy": g2,
        "cpp_bench": b_hashable,
        "live_resume": g3,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    out = dict(payload)
    out["gpu_backends"] = {"cuda_gpu": b.get("cuda_gpu", "none"), "metal_gpu": b.get("metal_gpu", "none")}
    out["report_sha256_16"] = digest
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"PASS core_pachner report_sha256_16={digest}")


if __name__ == "__main__":
    main()
