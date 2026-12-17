#!/usr/bin/env python3
"""Verification Suite II: Covariant Fujikawa-DeWitt Measure & Heavy-Scalar Decoupling.

Checks:
  1. SymPy exact derivations:
     - Equilateral (2,8) stiffness-to-dual-volume identity: K_kin(v) / v_dual(v) = 8
     - Exact off-equilateral ratio: k_ratio(alpha_E) = 20 * (3*alpha_E - 1) / (8*alpha_E - 3)
     - Fujikawa-DeWitt Gaussian partition identity cancelling the -N_f/2 * ln(v_dual) measure term
  2. N = 40 regular-vs-hub matrix-determinant benchmark of Appelquist-Carazzone decoupling:
     - Flat measure retains an O(1) hub bias as m_H^2 -> 10^4
     - Covariant Fujikawa-DeWitt measure suppresses the hub bias below 1e-3 (O(m_H^-4))
  3. Compiled C++20 engine (`./build/cdt4d_engine --mode bench-dewitt`):
     - 150k anisotropic DeWitt + hierarchical scalar stress test
     - Exact Reversible-Jump DeWitt Gaussian partition identity & Monte Carlo check
     - Symmetry, checkpoint-resume, and heavy-sector thermal equipartition
"""

import hashlib
import json
from pathlib import Path
import subprocess
import warnings

warnings.filterwarnings(
    "ignore",
    message="bitcount function is deprecated",
    category=DeprecationWarning,
    module=r"mpmath\.",
)
import numpy as np
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_CDT = REPO_ROOT / "build" / "cdt4d_engine"
OUT_JSON = REPO_ROOT / "data" / "verify_dewitt_decoupling.json"


def run_sympy_and_decoupling_checks() -> dict:
    aE = sp.Symbol("alpha_E", positive=True, real=True)
    G41 = sp.Matrix([
        [1, sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)],
        [sp.Rational(1, 2), 1, sp.Rational(1, 2), sp.Rational(1, 2)],
        [sp.Rational(1, 2), sp.Rational(1, 2), 1, sp.Rational(1, 2)],
        [sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), aE],
    ])
    det41 = sp.factor(G41.det())
    assert sp.simplify(det41 - (8 * aE - 3) / 16) == 0
    v41 = sp.sqrt(det41) / 24
    assert sp.simplify(v41.subs(aE, 1) - sp.sqrt(5) / 96) == 0

    H41 = sp.simplify(G41.inv())
    s0 = sp.simplify(sum(H41[0, j] for j in range(4)))
    s3 = sp.simplify(sum(H41[3, j] for j in range(4)))
    assert sp.simplify(s0 + H41[0, 1]) == 0
    assert sp.simplify(s3 + H41[0, 3]) == 0

    w_sp = sp.simplify(v41 * s0)
    w_tl = sp.simplify(v41 * s3)
    k_ratio_expr = sp.simplify((24 * w_sp + 8 * w_tl) / (sp.Rational(8, 5) * v41))
    k_ratio_closed = sp.Rational(20, 1) * (3 * aE - 1) / (8 * aE - 3)
    assert sp.simplify(k_ratio_expr - k_ratio_closed) == 0
    assert sp.simplify(k_ratio_expr.subs(aE, 1) - 8) == 0

    # Covariant 1D Fujikawa-DeWitt Gaussian integral at equilateral alpha_E = 1
    phi_s, K_s, v_s, m_s = sp.symbols("phi K v_dual m_H", positive=True, real=True)
    Z_1d = sp.sqrt(v_s) * sp.integrate(
        sp.exp(-sp.Rational(1, 2) * (K_s + v_s * m_s**2) * phi_s**2),
        (phi_s, -sp.oo, sp.oo),
    )
    Z_1d_sub = sp.simplify(Z_1d.subs(K_s, 8 * v_s))
    Z_1d_target = sp.sqrt(2 * sp.pi / (8 + m_s**2))
    assert sp.simplify(Z_1d_sub - Z_1d_target) == 0

    k_fn = sp.lambdify(aE, k_ratio_expr, "math")
    k_vals = {str(x): float(k_fn(x)) for x in (0.80, 1.00, 1.25)}

    # N = 40 regular vs hub graph Appelquist-Carazzone decoupling check
    N = 40
    A_reg = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for step in range(1, 6):
            j = (i + step) % N
            A_reg[i, j] = A_reg[j, i] = 1.0

    A_hub = np.zeros((N, N), dtype=np.float64)
    for j in range(1, N):
        A_hub[0, j] = A_hub[j, 0] = 4.0
    for i in range(1, N):
        j = 1 + (i % (N - 1))
        A_hub[i, j] += 44.0 / (N - 1)
        A_hub[j, i] += 44.0 / (N - 1)

    def graph_log_dets(A: np.ndarray, m2: float) -> tuple[float, float]:
        deg = np.sum(A, axis=1)
        v = deg / 8.0
        sqv = np.sqrt(v)
        L = np.diag(deg) - A
        M_flat = L + m2 * np.diag(v)
        M_cov = M_flat / (sqv[:, None] * sqv[None, :])
        if m2 == 0.0:
            ev_flat = np.sort(np.linalg.eigvalsh(M_flat))[1:]
            ev_cov = np.sort(np.linalg.eigvalsh(M_cov))[1:]
        else:
            ev_flat = np.linalg.eigvalsh(M_flat)
            ev_cov = np.linalg.eigvalsh(M_cov)
        return 0.5 * float(np.sum(np.log(ev_flat))), 0.5 * float(np.sum(np.log(ev_cov)))

    decoupling_table = {}
    for m2 in (0.0, 1.0, 10.0, 100.0, 10000.0):
        f_reg, c_reg = graph_log_dets(A_reg, m2)
        f_hub, c_hub = graph_log_dets(A_hub, m2)
        decoupling_table[str(int(m2))] = {
            "flat_deltaS_hub_minus_reg_15": 15.0 * (f_hub - f_reg),
            "dewitt_deltaS_hub_minus_reg_15": 15.0 * (c_hub - c_reg),
        }

    assert decoupling_table["0"]["flat_deltaS_hub_minus_reg_15"] < -90.0
    assert decoupling_table["0"]["dewitt_deltaS_hub_minus_reg_15"] > 5.0
    assert abs(decoupling_table["10000"]["flat_deltaS_hub_minus_reg_15"]) > 100.0
    assert abs(decoupling_table["10000"]["dewitt_deltaS_hub_minus_reg_15"]) < 1e-3

    return {
        "k_kin_over_v_dual_alpha1": 8,
        "k_ratio_formula": str(k_ratio_expr),
        "k_ratio_values": k_vals,
        "z_1d_dewitt_verified": True,
        "decoupling_graph_n40": decoupling_table,
    }


def run_cpp_dewitt_bench() -> dict:
    assert BIN_CDT.is_file(), f"Missing binary: {BIN_CDT}; run `make build` first."
    res = subprocess.run([str(BIN_CDT), "--mode", "bench-dewitt"], capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    st = data["stress_dewitt"]
    assert st["manifold_ok"] == 1
    assert st["all_7_acc"] == 1
    assert st["max_dS_err"] < 1e-10
    assert st["max_rej_err"] < 1e-12
    assert st["rebuild_err"] < 1e-10
    assert st["max_sc_dS_err"] < 1e-10
    assert st["max_zm_dS_err"] < 1e-10
    assert st["acc_sc"] > 0 and st["acc_zm"] > 0

    rj = data["rj_dewitt_bench"]
    assert rj["rj_dewitt_exact_err"] < 1e-12
    assert rj["rj_dewitt_mc_err"] < 0.08

    assert data["sym_inv_err"] < 1e-10
    assert data["resume_err"] < 1e-10
    assert 0.85 <= data["heavy_equipart_ratio"] <= 1.15
    return data


def main():
    sympy_res = run_sympy_and_decoupling_checks()
    cpp_res = run_cpp_dewitt_bench()
    payload = {
        "status": "PASS",
        "sympy_and_decoupling": sympy_res,
        "cpp_bench_dewitt": cpp_res,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    out = dict(payload)
    out["report_sha256_16"] = digest
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"PASS dewitt_decoupling report_sha256_16={digest}")


if __name__ == "__main__":
    main()
