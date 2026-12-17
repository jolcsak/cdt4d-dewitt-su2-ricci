# Four-Dimensional Causal Dynamical Triangulations: Fujikawa–DeWitt Scalar Measure, Dynamical SU(2) Gauge Links, and Quantum Ricci Curvature

[![CI](https://github.com/jolcsak/cdt4d-dewitt-su2-ricci/actions/workflows/verify.yml/badge.svg)](https://github.com/jolcsak/cdt4d-dewitt-su2-ricci/actions/workflows/verify.yml)

Standalone C++20/Metal/CUDA engine, `SymPy`/`SciPy` analytical checks, deterministic figure & 3D visualizer, and two companion manuscripts studying covariant matter quantization and gauge/curvature observables in four-dimensional Causal Dynamical Triangulations (4D CDT) on $S^1 \times S^3$.

> **[Launch Interactive 3D Spacetime & SU(2) Explorer (GitHub Pages)](https://jolcsak.github.io/cdt4d-dewitt-su2-ricci/)**

![4D CDT Hero Showcase: Fujikawa–DeWitt Droplet vs. Cb Collapse, Quantum Ricci & Dynamical SU(2)](docs/assets/cdt4d_hero_showcase.png)

<p align="center">
  <img src="docs/assets/cdt4d_spacetime_orbit.gif" alt="Rotating 3D S1 x S3 foliation comparison: Flat-Measure Cb Collapse vs. Covariant Fujikawa–DeWitt" width="840" />
</p>

## Quick Start (Builds and Verifies From Scratch in ~85 s)

```bash
pip install -r requirements.txt
make verify    # builds C++20 engine (-O3 -std=c++20 -Werror) and runs all 3 verification suites
make figures   # regenerates all 8 deterministic PDF figures into papers/*/figures/
make visuals   # regenerates dark-theme 3D showcase PNG, rotating 3D orbit GIF, and docs/index.html
make papers    # compiles both manuscripts (requires pdflatex)
```

Optional GPU backends for spectral-dimension random walks:

- Apple Silicon Metal (`DF64`): `make build-metal`
- NVIDIA CUDA (`FP64`): `make build-cuda`

---

## Reproducibility Tiers: Live CI Verification vs. Archived Production Campaigns

Because the full multi-replica $N_{41} = 12{,}000\text{--}80{,}000$ ($N_4 \approx 2.04 \times 10^5$) Monte Carlo campaigns in the two papers require hours per ensemble on dedicated GPU/multi-core hardware, this repository separates **immediately runnable from-scratch verification** from **archived large-volume campaign summaries**:

### Tier 1 — Live From-Scratch C++20 & Symbolic Verification (`make verify`, ~85 s)

Every item below compiles from `engine/` and executes live on CPU during `make verify` (and in GitHub Actions on Ubuntu Linux `g++`):

| Suite Script | What It Verifies Live | Output JSON & SHA-256 Prefix |
| :--- | :--- | :--- |
| [verify_cdt4d_core_and_pachner.py](scripts/verify_cdt4d_core_and_pachner.py) | `SymPy` $(4,1)/(3,2)$ Gram volumes & dihedral angles, $\alpha_E > 7/12$, $\chi=0$ Dehn–Sommerville identities, all 7 Pachner move deltas; live C++20 `--mode bench`: $100\mathrm{k}$ pure + $300\mathrm{k}$ $N_f=15$ stress ($\max|\Delta S_{\mathrm{inc}}-\Delta S_{\mathrm{full}}| \le 2.28\times 10^{-12}$), Reversible-Jump Gaussian identity ($7.11\times 10^{-15}$), AJL Phases $B$/$A$/$C$ separation & detailed balance, time-reversal/$Z_2$ symmetry ($9.09\times 10^{-13}$), and live `--mode prod --resume` CLI trajectory agreement (`cli_resume_S_diff = 0.0`, identical `N4` and sweep history). | [verify_core_pachner.json](data/verify_core_pachner.json) (`de4ac4295487f6a0`) |
| [verify_dewitt_measure_and_decoupling.py](scripts/verify_dewitt_measure_and_decoupling.py) | `SymPy` equilateral stiffness identity $K_{\mathrm{kin}}(v)/v_{\mathrm{dual}}(v) = 8$, exact off-equilateral formula $k_{\mathrm{ratio}}(\alpha_E) = 20(3\alpha_E-1)/(8\alpha_E-3)$, DeWitt Gaussian cancellation, $N=40$ hub-vs-regular matrix-determinant test ($\Delta S_{\mathrm{DW}} = 4.45\times 10^{-7}$ vs. $\Delta S_{\mathrm{flat}} = -116.57$ at $m_H^2=10^4$); live C++20 `--mode bench-dewitt`: $150\mathrm{k}$ anisotropic DeWitt stress ($\max|\Delta S_{\mathrm{inc}}-\Delta S_{\mathrm{full}}| = 1.83\times 10^{-12}$), DeWitt RJ identity ($1.58\times 10^{-14}$), and heavy-sector thermal equipartition ($1.0025$). | [verify_dewitt_decoupling.json](data/verify_dewitt_decoupling.json) (`c50407f956c4d3e7`) |
| [verify_su2_and_quantum_ricci.py](scripts/verify_su2_and_quantum_ricci.py) | `SymPy` minisuperspace kinetic Hessian + synthetic AJL MCMC $\Gamma_{\mathrm{true}}=28.0$ recovery ($28.30$, $1.06\%$ error), equilateral $\mathrm{SU}(2)$ Regge–Wilson hinge weight $\sqrt{5}/180$, `SciPy` Bessel ratio $I_2(2)/I_1(2) = 0.433127426722$; live C++20 `--mode bench-su2-ricci`: $\mathbb{Z}^4$ flat vs. $S^2$ positive Quantum Ricci drop, dynamical $\mathrm{SU}(2)$ gauge invariance (`0`), sweep/move $\Delta S$ ($\le 5.42\times 10^{-12}$), resume (`0`), plus live $N_{41}=800$ 2-replica parallel-tempering vs. single-$\kappa_0$ consistency ($49.2\%$ swaps, $\le 3.7\%$ $\langle N_0 \rangle$ agreement). | [verify_su2_ricci.json](data/verify_su2_ricci.json) (`d8859dc609ee4199`) |

*(Note: `report_sha256_16` hashes above are reproducible across consecutive runs on macOS `clang++`; `libm` transcendental rounding in `std::exp`/`std::log` can introduce $\sim 10^{-15}$ ULP differences on Linux `g++` while preserving all numerical assertions and deterministic `make figures` PDFs.)*

### Tier 2 — Archived Multi-Hour Campaign Summaries (`data/campaigns/`) & Reproduction Commands

The repository bundles the audited campaign JSON summaries backing all figures and tables in both companion manuscripts (`data/campaigns/paper1_*.json`, `data/campaigns/paper2_*.json`). Any ensemble can be reproduced from scratch with `./build/cdt4d_engine --mode prod`, for example:

- **Covariant Fujikawa–DeWitt $1+14$ de Sitter ensemble ($N_{41}=24{,}000$, $m_H=6.0$, $\kappa_0=15.10$):**
  ```bash
  ./build/cdt4d_engine --mode prod --run-id dw_1plus14_24k --slices 40 --target-n41 24000 \
    --kappa0 15.10 --delta 0.6 --alpha-R2 0.002 --n-fields 15 --m-V 0.15 --n-light 1 \
    --m-heavy 6.0 --dewitt-measure 1 --guard 0 --step-phi 1.2 --phi-prop-sigma 1.75 \
    --therm-sweeps 16000 --total-sweeps 32000 --meas-every 100 --snap-every 500 \
    --sd-every 500 --sd-max 400 --sd-origins 48 --ckpt-every 4000 --replicas 4 --threads 4 \
    --out-dir runs/dw_1plus14_24k
  ```
- **Dynamical $\mathrm{SU}(2)$ Regge–Wilson links at weak-coupling retuning ($N_{41}=24{,}000$, $\beta_{\mathrm{SU(2)}}=24.0$, $\kappa_0=17.50$):**
  ```bash
  ./build/cdt4d_engine --mode prod --run-id su2_b24_k17p5_24k --slices 40 --target-n41 24000 \
    --kappa0 17.50 --delta 0.6 --alpha-E 1.0 --alpha-R2 0.002 --n-fields 15 --m-V 0.15 \
    --n-light 1 --m-heavy 6.0 --dewitt-measure 1 --guard 0 --beta-su2 24.0 --su2-sweeps 1 \
    --su2-step 0.45 --step-phi 1.2 --phi-prop-sigma 1.75 --therm-sweeps 10000 --total-sweeps 22000 \
    --meas-every 100 --snap-every 2000 --sd-every 2000 --sd-max 250 --sd-origins 24 \
    --ckpt-every 4000 --replicas 4 --threads 4 --out-dir runs/su2_b24_k17p5_24k
  ```
- **Quantum Ricci curvature measurement on any saved checkpoint (`checkpoint.bin`):**
  ```bash
  ./build/cdt4d_engine --mode qricci --ckpt runs/dw_1plus14_24k/checkpoint.bin \
    --delta-max 8 --qricci-pairs 48 --threads 8 --out runs/qricci_24k.json
  ```

---

## Companion Manuscripts

Compiled PDFs for both companion papers are attached to GitHub Releases (`v1.1.0`).

1. **Paper I — Covariant Scalar Measure & $C_b$ Collapse Suppression:** [papers/paper1_dewitt_measure/main.tex](papers/paper1_dewitt_measure/main.tex)
   - *Summary:* Shows that the flat vertex measure $\prod_v d^{N_f}\phi_v$ triggers bifurcation collapse above $N_f^{\mathrm{crit}} = 7.6 \pm 0.5$ via a non-linear $+\frac{N_f}{2}\sum_v\ln v_{\mathrm{dual}}(v)$ term and violates heavy-mass decoupling; restoring $\prod_v v_{\mathrm{dual}}(v)^{N_f/2} d^{N_f}\phi_v$ yields $K_{\mathrm{kin}}/v_{\mathrm{dual}} = 8$ at $\alpha_E=1$, restores $\mathcal{O}(m_H^{-4})$ decoupling, and eliminates hub condensation up to $N_{41} = 80{,}000$ ($N_4 \approx 2.04 \times 10^5$, $\max(\mathrm{deg})/N_4 \propto N_4^{-\alpha}$ with $\alpha = 0.522\text{--}0.545$).
2. **Paper II — Dynamical $\mathrm{SU}(2)$, Quantum Ricci, and Algorithmic Frontiers:** [papers/paper2_su2_ricci_frontier/main.tex](papers/paper2_su2_ricci_frontier/main.tex)
   - *Summary:* Benchmarks continuous heavy-mass decoupling ($0.139\%$ across $m_H \in \{2,4,6,10\}$) and $\alpha_E \in \{0.80, 1.00, 1.25\}$ invariance ($0.374\%$), extracts Hartle–Hawking stiffness ($\Gamma_{N_3} = 5.775 \pm 0.450$ at $80\mathrm{k}$), measures uniformly negative Klitgaard–Loll Quantum Ricci slopes ($-0.0583$ to $-0.0679$, $K_q > 0$), tracks dynamical $\mathrm{SU}(2)$ links up to $\beta_{\mathrm{SU(2)}}=48.0$ (with stationary $24\mathrm{k}$ retuning at $\beta=24.0, \kappa_0=17.50$), and quantifies Kähler–Dirac reweighting collapse and upper-half-plane Wick sign walls ($\Delta f_{\mathrm{proj}}/N_4 \approx 0.0338$).

---

## Repository Structure

```text
engine/
  cdt4d_common.hpp       # 4x4 Gram Cholesky simplex geometry, flat hash maps, xoshiro256**, SU(2)/SU(3) algebra
  cdt4d_manifold.hpp     # 7 foliated Pachner moves, R^2 + DeWitt scalar + gauge + fermion kernels, checkpoints
  cdt4d_engine.cpp       # CLI driver (bench, bench-dewitt, bench-su2-ricci, bench-u1, qricci, prod)
  cdt4d_metal.{hpp,mm}   # Optional Apple Silicon Metal DF64 batched return-probability backend
  cdt4d_cuda.{hpp,cu}    # Optional NVIDIA CUDA FP64 batched return-probability backend
scripts/
  verify_cdt4d_core_and_pachner.py
  verify_dewitt_measure_and_decoupling.py
  verify_su2_and_quantum_ricci.py
  generate_figures.py    # Deterministic 300-dpi PDF figure generator for Paper I and Paper II
  generate_visualizations.py  # 3D showcase PNG, rotating orbit GIF, and offline HTML5 explorer in docs/
docs/
  index.html             # Self-contained GitHub Pages 3D Spacetime & SU(2) explorer (zero CDN)
  assets/                # Deterministic 3D showcase PNG and side-by-side orbit GIF
data/
  verify_*.json          # Live outputs from `make verify`
  campaigns/             # Archived large-volume (8k--80k) campaign summaries backing Paper I and II
papers/
  paper1_dewitt_measure/main.tex
  paper2_su2_ricci_frontier/main.tex
```

*(In addition to the scalar, Fujikawa–DeWitt, $\mathrm{SU}(2)$, and Quantum Ricci features analyzed in Papers I–II, `engine/` also contains optional compact $\mathrm{U}(1)$, $\mathrm{SU}(3)$, electroweak Higgs, and pseudofermion HMC extensions exposed via `--mode bench-u1`, `--beta-u1`, `--beta-su3`, `--higgs-on`, and `--fermion-on`.)*

---

## Scope and Limitations

1. All simulations operate in Euclideanized $S^1 \times S^3$ triangulations; real-time Lorentzian Cauchy evolution and full continuum $N_4 \to \infty$ limits lie outside this work.
2. At $N_{41} = 80{,}000$ ($34\mathrm{k}\text{--}58\mathrm{k}$ sweeps, $N_4 \approx 2.04 \times 10^5$), integrated autocorrelation times $\tau_{\mathrm{int}}(N_4) = 29.02$ (covariant $N_f=15$) and $10.95$ (covariant $1+14$) show block-window saturation ($4/4$ and $1/4$ replicas) alongside broad drifting spatial profiles.
3. Dynamical $\mathrm{SU}(2)$ weak-coupling runs at $\beta_{\mathrm{SU(2)}} = 48.0$ retain $+5.19\%$ to $+16.96\%$ non-stationary $N_{32}$ drifts; stationary weak-coupling $\kappa_0$ tuning and multi-volume FSS at $\beta \ge 48$ remain open.
4. Kähler–Dirac determinant reweighting collapses below $N_4 \sim 700$ ($22.8\% \to 9.6\%$ Kish ESS) and Wick sign-wall scaling is measured directly up to $N_{41} = 4{,}000$.
5. All numerical consistency checks (`make verify`) verify discretization identities, detailed balance, and statistical estimators within finite tolerances; they are numerical evidence rather than formal analytical proofs of a continuum fixed point.

## License

- Source code and scripts (`engine/`, `scripts/`, `Makefile`): **MIT License** ([LICENSE](LICENSE)).
- Manuscripts, figures, and datasets (`papers/`, `data/`): **CC BY 4.0** ([LICENSE-DOCS](LICENSE-DOCS)).
