// 4D Causal Dynamical Triangulations (CDT) + Dynamic Pachner Moves Header
// Exact 4D simplicial manifold maintenance, all 7 ergodic Pachner moves,
// Starobinsky R^2 + Reversible-Jump scalar-N coupling, and exact observables.
//
// Euclideanized 4D CDT on S^1 x S^3 topology.

#pragma once

#include "cdt4d_common.hpp"
#ifdef CDT4D_CUDA
#include "cdt4d_cuda.hpp"
#endif
#ifdef CDT4D_METAL
#include "cdt4d_metal.hpp"
#endif

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

namespace cdt4d {

namespace fs = std::filesystem;

// Conventions (Stage A / Gate 2 & 4):
//   - Scalar R^2 curvature action: S_R2 = alpha_R2 * sum_h (A_h * eps_h)^2 / V_h = (alpha_R2 / 4) * int sqrt(g) R^2 d^4x,
//     since the Regge scalar curvature at hinge h is R_h = 2 * A_h * eps_h / V_h (so measure_observables reports mean_R2 with factor 4).
//   - Flat-measure Reversible-Jump scalar-N: Z = int prod_v d^{N_f} phi_v exp(-S). Each (2,8) insertion brings an exact Gaussian
//     partition factor (2*pi / K_new)^{N_f / 2} (where K_new = 32*w_eq = 2*sqrt(5)/15 at alpha_E=1), generating an effective shift
//     Delta kappa0^{(N_f)} = +(N_f/2) * ln(2*pi / K_new) ~ +1.524 * N_f; bare kappa0 must be lowered accordingly to stay in Phase C.
//   - Covariant Fujikawa-DeWitt measure (when dewitt_measure = true):
//       D_g phi = prod_v (v_dual(v))^{N_f / 2} d^{N_f} phi_v  <=>  S_DeWitt = -(N_f / 2) * sum_v ln(v_dual(v)).
//     With hierarchical heavy quadratic mass on components k in [n_light, n_fields):
//       S_heavy = sum_v v_dual(v) * (1/2) * m_heavy^2 * sum_{k=n_light}^{N_f-1} phi_{v,k}^2,
//     at alpha_E = 1 the exact (2,8) Gaussian shift is Delta kappa0^{(DW)} = (1/2) sum_k ln(2*pi / (8 + m_k^2)),
//     preserving exact Applequist-Carazzone decoupling as m_heavy -> inf.
struct CDTParams {
    std::string run_id = "cdt4d_run";
    int slices = 32;
    int target_n41 = 8000;
    double kappa0 = 2.2;
    double kappa4 = 1.15;
    double delta = 0.6;
    double eps_vol = 0.0002;
    double alpha_E = 1.0;
    double alpha_R2 = 0.0;
    int n_fields = 0;
    double m_V = 0.5;
    int n_light = -1;            // < 0 means all n_fields are light (legacy compatible)
    double m_heavy = 0.0;        // quadratic mass on components k in [n_light, n_fields)
    bool dewitt_measure = false; // covariant Fujikawa-DeWitt measure: S_DW = -(N_f/2) sum_v ln(v_dual)
    bool guard = true;
    int zm_moves = 4;
    double step_phi = 0.35;
    double phi_prop_sigma = 1.6;
    int therm_sweeps = 600;
    int total_sweeps = 2400;
    int meas_every = 10;
    int snap_every = 50;
    int sd_every = 50;
    int sd_max = 60;
    int sd_origins = 24;
    int ckpt_every = 400;
    int replicas = 4;
    int threads = 8;
    bool use_gpu = true;
    bool adapt_k4 = true;
    uint64_t seed = 20261205ULL;
    double beta_su2 = 0.0;       // dynamical SU(2) Regge-Wilson gauge coupling (>0 enables links)
    int su2_sweeps = 1;
    double su2_step = 0.45;
    double beta_u1 = 0.0;        // dynamical compact U(1) Regge-Wilson gauge coupling (>0 enables links)
    int u1_sweeps = 1;
    double u1_step = 0.55;
    double beta_su3 = 0.0;       // dynamical SU(3)_c Regge-Wilson gauge coupling (>0 enables links)
    int su3_sweeps = 1;
    double su3_step = 0.35;
    bool higgs_on = false;       // gauged SU(2)_L x U(1)_Y electroweak Higgs doublet
    double higgs_kappa = 1.0;
    double higgs_m2 = -0.25;
    double higgs_lambda = 0.25;
    double higgs_step = 0.45;
    double higgs_prop_sigma = 0.85;
    double c2_cmc = 0.0;         // discrete ADM/CMC slice-expansion theta^2 coupling
    bool use_heatbath = false;   // exact U(1)/SU(2)/SU(3) heat-bath + overrelaxation sweeps
    bool hb_rjmcmc = false;      // staple-centered RJMCMC link birth/death proposals
    bool fermion_on = false;           // unquenched dynamical Dirac-Kahler fermions coupled to SU(3) + Pachner geometry
    double fermion_mass = 0.35;        // bare Dirac-Kahler fermion mass m_f (>0)
    int fermion_nf = 1;                // reduced 0-form DK pseudofermions K_pf in {0, 1, 2} (det(B^dag B + m_f^2 I)^{K_pf})
    int fermion_hmc_steps = 10;        // Omelyan 2MN HMC integration steps per SU(3) trajectory
    double fermion_hmc_tau = 0.45;     // total HMC trajectory length tau
    int fermion_pachner_block = 32;    // vertex-preserving Pachner moves per delayed-acceptance block
    int fermion_vp_blocks = 8;         // number of vertex-preserving delayed-acceptance blocks per sweep
    int fermion_rjmcmc_28 = 16;        // (2,8)/(8,2) delayed-acceptance RJMCMC attempts per sweep
    double fermion_cg_tol = 1e-11;     // Jacobi-CG relative residual tolerance for DK linear solve
    bool fermion_include_zm = false;   // include exact zero-mode m_f^{3*K_pf*(N_e - N_0)} factor for full (0+1) DK det
    bool keep_cli_kappa4 = false;      // override checkpoint kappa4 with CLI --kappa4 when resuming a controlled run
};

struct VertexRec {
    bool alive = false;
    int slice = 0;
    int active_pos = -1;
    int any_simp = -1;
    double v_dual = 0.0;
    double v_pot = 0.0;
    alignas(32) double phi[16]{};
    HiggsDoublet higgs{};
};

struct Simp4 {
    bool alive = false;
    int slab = 0;
    int n_lo = 0;  // 4:(4,1), 3:(3,2), 2:(2,3), 1:(1,4)
    int v[5]{};    // v[0..n_lo-1] on slab (sorted), v[n_lo..4] on (slab+1)%T (sorted)
    int nb[5]{};   // neighbor opposite v[f]
    int pos_all = -1;
    int pos_41 = -1;
};

struct EdgeInfo {
    int count = 0;
    double fem_w = 0.0;
    SU2Quat u = SU2Quat::identity();
    double u1_theta = 0.0;
    SU3Mat u3 = SU3Mat::identity();
};

struct NewEdgeLink {
    EdgeKey k{};
    SU2Quat u{};
    double u1_theta = 0.0;
    SU3Mat u3{};
};

struct HingeInfo {
    int count = 0;
    double th_sum = 0.0;
    double vh = 0.0;
    bool is_sp = false;
};

struct MoveStats {
    long long att[7]{}; // 0:(2,8), 1:(8,2), 2:(4,6), 3:(6,4), 4:(2,4), 5:(4,2), 6:(3,3)
    long long acc[7]{};
    long long att_sc = 0, acc_sc = 0, guard_rej = 0;
};

struct CDT4DManifold {
    int T = 0;
    CDTGeomConst geom{};
    Xoshiro256 rng{};

    int N0 = 0, N41 = 0, N32 = 0, N4 = 0;
    std::vector<int> n3_sp_slice;

    std::vector<VertexRec> verts;
    std::vector<int> free_verts;
    std::vector<int> active_verts;

    std::vector<Simp4> simps;
    std::vector<int> free_simps;
    std::vector<int> active_all;
    std::vector<int> active_41;

    FlatHashMap<EdgeKey, EdgeInfo> edge_map;
    FlatHashMap<TriKey, HingeInfo> tri_map;
    FlatHashMap<TetKey, int> tet_map;

    struct NbrW { int nb; double w; };
    std::vector<int> sc_deg, sc_off, sc_cur;
    std::vector<NbrW> sc_csr;

    MoveStats stats{};
    long long att_su2 = 0, acc_su2 = 0;
    long long att_u1 = 0, acc_u1 = 0;
    long long att_su3 = 0, acc_su3 = 0;
    long long att_higgs = 0, acc_higgs = 0;
    long long att_hmc = 0, acc_hmc = 0;
    double sum_hmc_exp_mdH = 0.0, sum_hmc_cg_iters = 0.0;
    long long cnt_hmc_diag = 0;
    long long att_f_vp = 0, acc_f_vp = 0;
    long long att_f_rj28 = 0, acc_f_rj28 = 0;
    double last_ferm_pbp = 0.0, last_hmc_dH = 0.0;
    std::vector<double> pf_re[2], pf_im[2];

    static inline bool any_gauge_on(const CDTParams& prm) {
        return prm.beta_su2 > 0.0 || prm.beta_u1 > 0.0 || prm.beta_su3 > 0.0;
    }

    static inline bool any_matter_on(const CDTParams& prm) {
        return prm.n_fields > 0 || prm.higgs_on;
    }

    static inline int dewitt_dof(const CDTParams& prm) {
        return prm.n_fields + (prm.higgs_on ? 4 : 0);
    }

    static inline double higgs_pot_density(const HiggsDoublet& h, const CDTParams& prm) {
        const double n2 = h.norm2();
        return 0.5 * prm.higgs_m2 * n2 + 0.25 * prm.higgs_lambda * n2 * n2;
    }

    static inline double cmc_bond_energy(int n_lo, int n_hi, double c2_cmc) {
        if (c2_cmc == 0.0) return 0.0;
        const double sum = static_cast<double>(n_lo + n_hi);
        if (sum <= 0.0) return 0.0;
        const double diff = static_cast<double>(n_hi - n_lo);
        return c2_cmc * (2.0 * diff * diff / sum);
    }

    // ---------------- Helper accessors ----------------
    static constexpr int SP4_EDGE_A[6] = {0, 0, 0, 1, 1, 2};
    static constexpr int SP4_EDGE_B[6] = {1, 2, 3, 2, 3, 3};

    static TetKey face_key_of(const Simp4& s, int omit_f) {
        int fv[4]{};
        int q = 0;
        for (int i = 0; i < 5; ++i) {
            if (i != omit_f) fv[q++] = s.v[i];
        }
        return TetKey::make(fv[0], fv[1], fv[2], fv[3]);
    }

    static TriKey hinge_key_of(const Simp4& s, int pair_p) {
        const int a = PAIR_A[pair_p], b = PAIR_B[pair_p];
        int hv[3]{};
        int q = 0;
        for (int i = 0; i < 5; ++i) {
            if (i != a && i != b) hv[q++] = s.v[i];
        }
        return TriKey::make(hv[0], hv[1], hv[2]);
    }

    int find_local_vertex(int s_id, int vid) const {
        const Simp4& s = simps[s_id];
        for (int i = 0; i < 5; ++i) {
            if (s.v[i] == vid) return i;
        }
        return -1;
    }

    int find_face_idx(int s_id, const TetKey& fk) const {
        const Simp4& s = simps[s_id];
        for (int f = 0; f < 5; ++f) {
            if (face_key_of(s, f) == fk) return f;
        }
        return -1;
    }

    int next_vert_id_peek() const {
        return free_verts.empty() ? static_cast<int>(verts.size()) : free_verts.back();
    }

    double phi_norm_of(const double* phi, int nF) const {
        if (nF <= 0) return 0.0;
        double s = 0.0;
        for (int k = 0; k < nF; ++k) s += phi[k] * phi[k];
        return std::sqrt(s);
    }

    static int effective_n_light(const CDTParams& prm) {
        if (prm.n_fields <= 0) return 0;
        if (prm.n_light < 0 || prm.n_light > prm.n_fields) return prm.n_fields;
        return prm.n_light;
    }

    static bool has_scalar_pot(const CDTParams& prm) {
        if (prm.n_fields <= 0) return false;
        const int nl = effective_n_light(prm);
        return (prm.m_V > 0.0 && nl > 0) || (prm.m_heavy > 0.0 && nl < prm.n_fields);
    }

    double vertex_pot_density(const double* phi, const CDTParams& prm) const {
        if (prm.n_fields <= 0) return 0.0;
        const int nl = effective_n_light(prm);
        double vp = 0.0;
        if (prm.m_V > 0.0 && nl > 0) {
            vp += v_starobinsky(phi_norm_of(phi, nl), prm.m_V);
        }
        if (prm.m_heavy > 0.0 && nl < prm.n_fields) {
            double h2 = 0.0;
            for (int k = nl; k < prm.n_fields; ++k) h2 += phi[k] * phi[k];
            vp += 0.5 * prm.m_heavy * prm.m_heavy * h2;
        }
        return vp;
    }

    double heavy_shrink_factor(const CDTParams& prm) const {
        if (prm.m_heavy <= 0.0) return 1.0;
        const double k_ratio = (24.0 * geom.sgeom[4].fem_w[0] + 8.0 * geom.sgeom[4].fem_w[3])
                             / (1.6 * geom.sgeom[4].v4);
        return k_ratio / (k_ratio + prm.m_heavy * prm.m_heavy);
    }

    struct SimpSpec {
        int slab = 0;
        int n_lo = 0;
        int v[5]{};
    };

    SimpSpec make_spec(int slab, const int raw_v[5], int extra_new_vid = -1, int extra_new_slice = -1) const {
        SimpSpec sp{};
        sp.slab = slab;
        int lo[5]{}, hi[5]{};
        int nl = 0, nh = 0;
        for (int i = 0; i < 5; ++i) {
            const int vid = raw_v[i];
            const int sl = (vid == extra_new_vid) ? extra_new_slice : verts[vid].slice;
            if (sl == slab) lo[nl++] = vid;
            else hi[nh++] = vid;
        }
        std::sort(lo, lo + nl);
        std::sort(hi, hi + nh);
        sp.n_lo = nl;
        for (int i = 0; i < nl; ++i) sp.v[i] = lo[i];
        for (int i = 0; i < nh; ++i) sp.v[nl + i] = hi[i];
        return sp;
    }

    // ---------------- Low-level allocation & manifold insertion ----------------
    int alloc_vert(int slice) {
        int id = -1;
        if (!free_verts.empty()) {
            id = free_verts.back();
            free_verts.pop_back();
        } else {
            id = static_cast<int>(verts.size());
            verts.emplace_back();
        }
        VertexRec& vr = verts[id];
        vr.alive = true;
        vr.slice = slice;
        vr.active_pos = static_cast<int>(active_verts.size());
        vr.any_simp = -1;
        vr.v_dual = 0.0;
        vr.v_pot = 0.0;
        std::memset(vr.phi, 0, sizeof(vr.phi));
        vr.higgs = HiggsDoublet{};
        active_verts.push_back(id);
        N0++;
        return id;
    }

    void free_vert(int id) {
        VertexRec& vr = verts[id];
        const int pos = vr.active_pos;
        const int last = active_verts.back();
        active_verts[pos] = last;
        verts[last].active_pos = pos;
        active_verts.pop_back();
        vr.alive = false;
        vr.active_pos = -1;
        vr.any_simp = -1;
        free_verts.push_back(id);
        N0--;
    }

    int alloc_simp(const SimpSpec& sp) {
        int id = -1;
        if (!free_simps.empty()) {
            id = free_simps.back();
            free_simps.pop_back();
        } else {
            id = static_cast<int>(simps.size());
            simps.emplace_back();
        }
        Simp4& s = simps[id];
        s.alive = true;
        s.slab = sp.slab;
        s.n_lo = sp.n_lo;
        for (int i = 0; i < 5; ++i) {
            s.v[i] = sp.v[i];
            s.nb[i] = -1;
            verts[sp.v[i]].any_simp = id;
        }
        s.pos_all = static_cast<int>(active_all.size());
        active_all.push_back(id);
        if (s.n_lo == 4) {
            s.pos_41 = static_cast<int>(active_41.size());
            active_41.push_back(id);
            n3_sp_slice[s.slab]++;
        } else {
            s.pos_41 = -1;
        }
        if (s.n_lo == 4 || s.n_lo == 1) N41++;
        else N32++;
        N4++;

        const SimplexGeomData& gd = geom.sgeom[s.n_lo];
        const double dv = 0.2 * gd.v4;
        for (int i = 0; i < 5; ++i) verts[s.v[i]].v_dual += dv;
        for (int f = 0; f < 5; ++f) tet_map.get_or_insert(face_key_of(s, f)) += 1;
        for (int p = 0; p < 10; ++p) {
            const EdgeKey ek = EdgeKey::make(s.v[PAIR_A[p]], s.v[PAIR_B[p]]);
            EdgeInfo& ei = edge_map.get_or_insert(ek);
            ei.count += 1;
            ei.fem_w += gd.fem_w[p];

            const TriKey hk = hinge_key_of(s, p);
            HingeInfo& hi = tri_map.get_or_insert(hk);
            if (hi.count == 0) {
                hi.is_sp = (verts[hk.v[0]].slice == verts[hk.v[1]].slice && verts[hk.v[1]].slice == verts[hk.v[2]].slice);
            }
            hi.count += 1;
            hi.th_sum += gd.theta[p];
            hi.vh += 0.1 * gd.v4;
        }
        return id;
    }

    void free_simp(int id) {
        Simp4& s = simps[id];
        const SimplexGeomData& gd = geom.sgeom[s.n_lo];
        const double dv = 0.2 * gd.v4;
        for (int i = 0; i < 5; ++i) verts[s.v[i]].v_dual -= dv;
        for (int f = 0; f < 5; ++f) {
            const TetKey fk = face_key_of(s, f);
            int* cnt = tet_map.find(fk);
            if (--(*cnt) <= 0) tet_map.erase_val(cnt);
        }
        for (int p = 0; p < 10; ++p) {
            const EdgeKey ek = EdgeKey::make(s.v[PAIR_A[p]], s.v[PAIR_B[p]]);
            EdgeInfo* ei = edge_map.find(ek);
            ei->count -= 1;
            ei->fem_w -= gd.fem_w[p];
            if (ei->count <= 0) edge_map.erase_val(ei);

            const TriKey hk = hinge_key_of(s, p);
            HingeInfo* hi = tri_map.find(hk);
            hi->count -= 1;
            hi->th_sum -= gd.theta[p];
            hi->vh -= 0.1 * gd.v4;
            if (hi->count <= 0) tri_map.erase_val(hi);
        }

        const int pa = s.pos_all;
        const int last_all = active_all.back();
        active_all[pa] = last_all;
        simps[last_all].pos_all = pa;
        active_all.pop_back();

        if (s.pos_41 >= 0) {
            const int p4 = s.pos_41;
            const int last_41 = active_41.back();
            active_41[p4] = last_41;
            simps[last_41].pos_41 = p4;
            active_41.pop_back();
            n3_sp_slice[s.slab]--;
        }
        if (s.n_lo == 4 || s.n_lo == 1) N41--;
        else N32--;
        N4--;

        s.alive = false;
        s.pos_all = -1;
        s.pos_41 = -1;
        free_simps.push_back(id);
    }

    // ---------------- Initialization: Minimal d_sigma5 x S^1 ----------------
    void init_minimal_s3xs1(int slices, const CDTParams& prm, uint64_t r_seed) {
        T = slices;
        geom.init(prm.alpha_E);
        rng.seed(r_seed);
        N0 = N41 = N32 = N4 = 0;
        n3_sp_slice.assign(T, 0);
        verts.clear();
        free_verts.clear();
        active_verts.clear();
        simps.clear();
        free_simps.clear();
        active_all.clear();
        active_41.clear();
        edge_map.clear(8192);
        tri_map.clear(32768);
        tet_map.clear(32768);
        stats = MoveStats{};
        att_su2 = acc_su2 = 0;
        att_u1 = acc_u1 = 0;
        att_su3 = acc_su3 = 0;
        att_higgs = acc_higgs = 0;

        const double h_vev = (prm.higgs_on && prm.higgs_m2 < 0.0 && prm.higgs_lambda > 0.0)
                                 ? std::sqrt(-prm.higgs_m2 / prm.higgs_lambda)
                                 : 0.35;
        std::vector<int> vid(5 * T);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 5; ++k) {
                int id = alloc_vert(t);
                vid[t * 5 + k] = id;
                if (prm.n_fields > 0) {
                    const int nl = effective_n_light(prm);
                    if (nl > 0) {
                        verts[id].phi[0] = 0.8 + rng.next_sym(0.15);
                        for (int f = 1; f < nl; ++f) verts[id].phi[f] = rng.next_sym(0.05);
                    }
                    const double h_amp = 0.05 * std::sqrt(heavy_shrink_factor(prm));
                    for (int f = nl; f < prm.n_fields; ++f) verts[id].phi[f] = rng.next_sym(h_amp);
                    verts[id].v_pot = has_scalar_pot(prm) ? vertex_pot_density(verts[id].phi, prm) : 0.0;
                }
                if (prm.higgs_on) {
                    verts[id].higgs.c[0] = h_vev + rng.next_sym(0.1);
                    verts[id].higgs.c[1] = rng.next_sym(0.1);
                    verts[id].higgs.c[2] = rng.next_sym(0.1);
                    verts[id].higgs.c[3] = rng.next_sym(0.1);
                }
            }
        }

        // Base S^3 = d_sigma5 has 5 tetrahedra (omitting skip = 0..4 from {0..4}).
        for (int t = 0; t < T; ++t) {
            const int tp = (t + 1) % T;
            for (int skip = 0; skip < 5; ++skip) {
                int tet[4]{};
                int q = 0;
                for (int k = 0; k < 5; ++k) if (k != skip) tet[q++] = k;
                for (int m = 0; m < 4; ++m) {
                    int rv[5]{};
                    int p = 0;
                    for (int a = 0; a <= m; ++a) rv[p++] = vid[t * 5 + tet[a]];
                    for (int a = m; a < 4; ++a) rv[p++] = vid[tp * 5 + tet[a]];
                    alloc_simp(make_spec(t, rv));
                }
            }
        }
        rebuild_neighbors();
    }

    void rebuild_neighbors() {
        FlatHashMap<TetKey, std::pair<int, int>> fpair;
        fpair.clear(std::max<size_t>(1024, static_cast<size_t>(N4) * 6));
        for (int s_id : active_all) {
            Simp4& s = simps[s_id];
            for (int f = 0; f < 5; ++f) {
                s.nb[f] = -1;
                const TetKey fk = face_key_of(s, f);
                auto* ptr = fpair.find(fk);
                if (!ptr) {
                    fpair.get_or_insert(fk) = {s_id, f};
                } else {
                    const int o_id = ptr->first;
                    const int o_f = ptr->second;
                    s.nb[f] = o_id;
                    simps[o_id].nb[o_f] = s_id;
                    fpair.erase(fk);
                }
            }
        }
    }

    SU2Quat get_oriented_link(int a, int b, const NewEdgeLink* new_links, int n_new_links) const {
        const EdgeKey ek = EdgeKey::make(a, b);
        for (int i = 0; i < n_new_links; ++i) {
            if (new_links[i].k == ek) return (a < b) ? new_links[i].u : new_links[i].u.conj();
        }
        const EdgeInfo* ei = edge_map.find(ek);
        if (!ei) return SU2Quat::identity();
        return (a < b) ? ei->u : ei->u.conj();
    }

    static inline double wrap_pi(double x) {
        return std::remainder(x, 2.0 * PI);
    }

    double get_oriented_u1_link(int a, int b, const NewEdgeLink* new_links, int n_new_links) const {
        const EdgeKey ek = EdgeKey::make(a, b);
        for (int i = 0; i < n_new_links; ++i) {
            if (new_links[i].k == ek) return (a < b) ? new_links[i].u1_theta : -new_links[i].u1_theta;
        }
        const EdgeInfo* ei = edge_map.find(ek);
        if (!ei) return 0.0;
        return (a < b) ? ei->u1_theta : -ei->u1_theta;
    }

    SU3Mat get_oriented_su3_link(int a, int b, const NewEdgeLink* new_links, int n_new_links) const {
        const EdgeKey ek = EdgeKey::make(a, b);
        for (int i = 0; i < n_new_links; ++i) {
            if (new_links[i].k == ek) return (a < b) ? new_links[i].u3 : new_links[i].u3.dagger();
        }
        const EdgeInfo* ei = edge_map.find(ek);
        if (!ei) return SU3Mat::identity();
        return (a < b) ? ei->u3 : ei->u3.dagger();
    }

    void propose_new_edge_links(const SimpSpec new_specs[], int n_new, const CDTParams& prm,
                                NewEdgeLink out_links[16], int& n_out) {
        n_out = 0;
        if (!any_gauge_on(prm)) return;
        for (int j = 0; j < n_new; ++j) {
            const SimpSpec& sp = new_specs[j];
            for (int p = 0; p < 10; ++p) {
                const EdgeKey ek = EdgeKey::make(sp.v[PAIR_A[p]], sp.v[PAIR_B[p]]);
                if (edge_map.find(ek) != nullptr) continue;
                bool dup = false;
                for (int q = 0; q < n_out; ++q) {
                    if (out_links[q].k == ek) { dup = true; break; }
                }
                if (!dup && n_out < 16) {
                    out_links[n_out++] = NewEdgeLink{
                        ek,
                        (prm.beta_su2 > 0.0) ? SU2Quat::random_haar(rng) : SU2Quat::identity(),
                        (prm.beta_u1 > 0.0) ? rng.next_sym(PI) : 0.0,
                        (prm.beta_su3 > 0.0) ? SU3Mat::random_haar(rng) : SU3Mat::identity()
                    };
                }
            }
        }
    }

    // Staple-centered RJMCMC helpers for reversible link birth/death across (2,8)/(8,2), (4,6)/(6,4), (2,4)/(4,2).
    // Uses canonical sorted changed edges e_chg[0..K-1] and purely local patch_specs so forward & reverse staples match bit-for-bit.
    static constexpr double R_SU3_BALL = 2.0;

    double eval_or_propose_patch_links_hb(const SimpSpec patch_specs[], int n_patch,
                                          const EdgeKey e_chg[], int n_chg,
                                          const CDTParams& prm, bool is_propose,
                                          NewEdgeLink* out_links, int v_add, int v_add_slice,
                                          const HiggsDoublet* higgs_add, bool& reject_oob) {
        reject_oob = false;
        double log_q = 0.0;
        if (n_chg == 0 || !any_gauge_on(prm)) return 0.0;

        auto in_future_chg = [&](const EdgeKey& ek, int k_cur) -> bool {
            for (int q = k_cur; q < n_chg; ++q) {
                if (e_chg[q] == ek) return true;
            }
            return false;
        };
        auto eff_slice = [&](int vid) -> int {
            if (v_add >= 0 && vid == v_add) return v_add_slice;
            return verts[vid].slice;
        };
        auto get_higgs_v = [&](int vid) -> const HiggsDoublet& {
            return (v_add >= 0 && vid == v_add && higgs_add != nullptr) ? *higgs_add : verts[vid].higgs;
        };
        auto cur_su2 = [&](int a, int b, int n_cur_out) -> SU2Quat {
            if (is_propose) return get_oriented_link(a, b, out_links, n_cur_out);
            const EdgeInfo* ei = edge_map.find(EdgeKey::make(a, b));
            return ei ? ((a < b) ? ei->u : ei->u.conj()) : SU2Quat::identity();
        };
        auto cur_u1 = [&](int a, int b, int n_cur_out) -> double {
            if (is_propose) return get_oriented_u1_link(a, b, out_links, n_cur_out);
            const EdgeInfo* ei = edge_map.find(EdgeKey::make(a, b));
            return ei ? ((a < b) ? ei->u1_theta : -ei->u1_theta) : 0.0;
        };
        auto cur_su3 = [&](int a, int b, int n_cur_out) -> SU3Mat {
            if (is_propose) return get_oriented_su3_link(a, b, out_links, n_cur_out);
            const EdgeInfo* ei = edge_map.find(EdgeKey::make(a, b));
            return ei ? ((a < b) ? ei->u3 : ei->u3.dagger()) : SU3Mat::identity();
        };

        for (int k = 0; k < n_chg; ++k) {
            const EdgeKey& ek = e_chg[k];
            const int ea = ek.v[0], eb = ek.v[1];

            // Accumulate distinct triangles containing ek in patch_specs whose other 2 edges do NOT lie in e_chg[k+1..n_chg-1]
            struct TriSt { TriKey hk{}; bool is_sp = false; double vh = 0.0; };
            TriSt tst[24]{};
            int n_tr = 0;
            double fem_w_e = 0.0;
            for (int j = 0; j < n_patch; ++j) {
                const SimpSpec& sp = patch_specs[j];
                const SimplexGeomData& gd = geom.sgeom[sp.n_lo];
                for (int p = 0; p < 10; ++p) {
                    if (EdgeKey::make(sp.v[PAIR_A[p]], sp.v[PAIR_B[p]]) == ek) fem_w_e += gd.fem_w[p];
                }
                bool has_ea = false, has_eb = false;
                for (int m = 0; m < 5; ++m) {
                    if (sp.v[m] == ea) has_ea = true;
                    if (sp.v[m] == eb) has_eb = true;
                }
                if (!has_ea || !has_eb) continue;
                for (int m = 0; m < 5; ++m) {
                    const int vc = sp.v[m];
                    if (vc == ea || vc == eb) continue;
                    const EdgeKey e1 = EdgeKey::make(ea, vc);
                    const EdgeKey e2 = EdgeKey::make(eb, vc);
                    if (in_future_chg(e1, k + 1) || in_future_chg(e2, k + 1)) continue;
                    const TriKey hk = TriKey::make(ea, eb, vc);
                    bool found = false;
                    for (int q = 0; q < n_tr; ++q) {
                        if (tst[q].hk == hk) { tst[q].vh += 0.1 * gd.v4; found = true; break; }
                    }
                    if (!found && n_tr < 24) {
                        const bool isp = (eff_slice(hk.v[0]) == eff_slice(hk.v[1]) && eff_slice(hk.v[1]) == eff_slice(hk.v[2]));
                        tst[n_tr++] = TriSt{hk, isp, 0.1 * gd.v4};
                    }
                }
            }

            SU2Quat u2_link = SU2Quat::identity();
            double u1_link = 0.0;
            SU3Mat u3_link = SU3Mat::identity();
            if (!is_propose) {
                const EdgeInfo* ei = edge_map.find(ek);
                if (ei) {
                    u2_link = ei->u;
                    u1_link = ei->u1_theta;
                    u3_link = ei->u3;
                }
            }

            // 1. SU(2) marginal heat-bath conditional on gauge triangles only (triangular w.r.t. U(1) + Higgs)
            if (prm.beta_su2 > 0.0) {
                SU2Quat W2{{0.0, 0.0, 0.0, 0.0}};
                for (int q = 0; q < n_tr; ++q) {
                    const TriKey& hk = tst[q].hk;
                    const double area = tst[q].is_sp ? geom.area_sp : geom.area_tl;
                    const double w = prm.beta_su2 * tst[q].vh / (area * area);
                    SU2Quat st;
                    if (hk.v[0] == ea && hk.v[1] == eb) { // (ab): U_{ac} U_{bc}^dag
                        st = cur_su2(hk.v[0], hk.v[2], k).mul(cur_su2(hk.v[1], hk.v[2], k).conj());
                    } else if (hk.v[1] == ea && hk.v[2] == eb) { // (bc): U_{ab}^dag U_{ac}
                        st = cur_su2(hk.v[0], hk.v[1], k).conj().mul(cur_su2(hk.v[0], hk.v[2], k));
                    } else { // (ac): U_{ab} U_{bc}
                        st = cur_su2(hk.v[0], hk.v[1], k).mul(cur_su2(hk.v[1], hk.v[2], k));
                    }
                    for (int c = 0; c < 4; ++c) W2.q[c] += w * st.q[c];
                }
                const double kap2 = std::sqrt(W2.q[0] * W2.q[0] + W2.q[1] * W2.q[1] + W2.q[2] * W2.q[2] + W2.q[3] * W2.q[3]);
                if (kap2 > 1e-12) {
                    const SU2Quat v0{{W2.q[0] / kap2, W2.q[1] / kap2, W2.q[2] / kap2, W2.q[3] / kap2}};
                    if (is_propose) u2_link = SU2Quat::sample_heatbath(kap2, rng).mul(v0);
                    log_q += kap2 * u2_link.mul(v0.conj()).re_tr_half() - log_bessel_2i1_over_x(kap2);
                } else {
                    if (is_propose) u2_link = SU2Quat::random_haar(rng);
                }
            }

            // 2. U(1) conditional on gauge triangles + Higgs link coupling (with u2_link already determined!)
            if (prm.beta_u1 > 0.0) {
                double x_st = 0.0, y_st = 0.0;
                for (int q = 0; q < n_tr; ++q) {
                    const TriKey& hk = tst[q].hk;
                    const double area = tst[q].is_sp ? geom.area_sp : geom.area_tl;
                    const double w = prm.beta_u1 * tst[q].vh / (area * area);
                    double phi_st = 0.0;
                    if (hk.v[0] == ea && hk.v[1] == eb) {
                        phi_st = cur_u1(hk.v[0], hk.v[2], k) - cur_u1(hk.v[1], hk.v[2], k);
                    } else if (hk.v[1] == ea && hk.v[2] == eb) {
                        phi_st = cur_u1(hk.v[0], hk.v[2], k) - cur_u1(hk.v[0], hk.v[1], k);
                    } else {
                        phi_st = cur_u1(hk.v[0], hk.v[1], k) + cur_u1(hk.v[1], hk.v[2], k);
                    }
                    x_st += w * std::cos(phi_st);
                    y_st += w * std::sin(phi_st);
                }
                if (prm.higgs_on && fem_w_e != 0.0) {
                    const SU2Quat u2e = (prm.beta_su2 > 0.0) ? u2_link : SU2Quat::identity();
                    const HiggsDoublet& ha = get_higgs_v(ea);
                    const HiggsDoublet vb = get_higgs_v(eb).apply_ew(u2e, 0.0);
                    const double re_hv = (ha.c[0] * vb.c[0] + ha.c[1] * vb.c[1]) + (ha.c[2] * vb.c[2] + ha.c[3] * vb.c[3]);
                    const double im_hv = (ha.c[0] * vb.c[1] - ha.c[1] * vb.c[0]) + (ha.c[2] * vb.c[3] - ha.c[3] * vb.c[2]);
                    const double hw = 2.0 * prm.higgs_kappa * fem_w_e;
                    x_st += hw * re_hv;
                    y_st -= hw * im_hv;
                }
                const double kap1 = std::hypot(x_st, y_st);
                if (kap1 > 1e-12) {
                    const double mu1 = std::atan2(y_st, x_st);
                    if (is_propose) u1_link = sample_von_mises(kap1, mu1, rng);
                    log_q += kap1 * std::cos(u1_link - mu1) - log_bessel_i0(kap1);
                } else {
                    if (is_propose) u1_link = rng.next_sym(PI);
                }
            }

            // 3. SU(3) polar-centered 8D truncated ball (when sum_w3 > 1e-12) or exact Haar (when sum_w3 <= 1e-12)
            if (prm.beta_su3 > 0.0) {
                double wre[9]{}, wim[9]{};
                double wsum = 0.0;
                for (int q = 0; q < n_tr; ++q) {
                    const TriKey& hk = tst[q].hk;
                    const double area = tst[q].is_sp ? geom.area_sp : geom.area_tl;
                    const double w = (prm.beta_su3 / 3.0) * tst[q].vh / (area * area);
                    wsum += w;
                    SU3Mat st;
                    if (hk.v[0] == ea && hk.v[1] == eb) {
                        st = cur_su3(hk.v[0], hk.v[2], k).mul(cur_su3(hk.v[1], hk.v[2], k).dagger());
                    } else if (hk.v[1] == ea && hk.v[2] == eb) {
                        st = cur_su3(hk.v[0], hk.v[1], k).dagger().mul(cur_su3(hk.v[0], hk.v[2], k));
                    } else {
                        st = cur_su3(hk.v[0], hk.v[1], k).mul(cur_su3(hk.v[1], hk.v[2], k));
                    }
                    for (int m = 0; m < 9; ++m) { wre[m] += w * st.re[m]; wim[m] += w * st.im[m]; }
                }
                if (wsum > 1e-12) {
                    double lq3 = 0.0;
                    if (is_propose) {
                        u3_link = SU3Mat::sample_polar_ball(wre, wim, R_SU3_BALL, rng, lq3);
                    } else {
                        if (!SU3Mat::eval_polar_ball_logq(u3_link, wre, wim, R_SU3_BALL, lq3)) {
                            reject_oob = true;
                            return 0.0;
                        }
                    }
                    log_q += lq3;
                } else {
                    if (is_propose) u3_link = SU3Mat::random_haar(rng);
                }
            }

            if (is_propose) {
                out_links[k] = NewEdgeLink{ek, u2_link, u1_link, u3_link};
            }
        }
        return log_q;
    }

    void propose_new_edge_links_hb(const SimpSpec new_specs[], int n_new, const CDTParams& prm,
                                   NewEdgeLink out_links[16], int& n_out, double& log_q_out,
                                   int v_add = -1, int v_add_slice = -1, const HiggsDoublet* higgs_add = nullptr) {
        n_out = 0;
        log_q_out = 0.0;
        if (!any_gauge_on(prm)) return;
        EdgeKey e_chg[16]{};
        for (int j = 0; j < n_new; ++j) {
            const SimpSpec& sp = new_specs[j];
            for (int p = 0; p < 10; ++p) {
                const EdgeKey ek = EdgeKey::make(sp.v[PAIR_A[p]], sp.v[PAIR_B[p]]);
                if (edge_map.find(ek) != nullptr) continue;
                bool dup = false;
                for (int q = 0; q < n_out; ++q) if (e_chg[q] == ek) { dup = true; break; }
                if (!dup && n_out < 16) e_chg[n_out++] = ek;
            }
        }
        if (n_out == 0) return;
        std::sort(e_chg, e_chg + n_out, [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        bool oob = false;
        log_q_out = eval_or_propose_patch_links_hb(new_specs, n_new, e_chg, n_out, prm, true,
                                                   out_links, v_add, v_add_slice, higgs_add, oob);
    }

    double eval_del_edge_links_hb(const int old_s[], int n_old, const EdgeKey e_del[], int n_del,
                                  const CDTParams& prm, bool& reject_oob) {
        reject_oob = false;
        if (n_del == 0 || !any_gauge_on(prm)) return 0.0;
        SimpSpec old_specs[16]{};
        for (int i = 0; i < n_old; ++i) {
            const Simp4& s = simps[old_s[i]];
            old_specs[i].slab = s.slab;
            old_specs[i].n_lo = s.n_lo;
            for (int m = 0; m < 5; ++m) old_specs[i].v[m] = s.v[m];
        }
        EdgeKey e_sorted[16]{};
        for (int k = 0; k < n_del; ++k) e_sorted[k] = e_del[k];
        std::sort(e_sorted, e_sorted + n_del, [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        return eval_or_propose_patch_links_hb(old_specs, n_old, e_sorted, n_del, prm, false,
                                              nullptr, -1, -1, nullptr, reject_oob);
    }

    // ---------------- Stack-Only Exact Delta-S Evaluation & Atomic Patch Replace ----------------
    // Works BEFORE modifying any global manifold state, guaranteeing 0.0 rollback drift on reject.
    double eval_move_dS(const int old_s[], int n_old,
                        const SimpSpec new_specs[], int n_new,
                        const CDTParams& prm,
                        int v_add = -1, const double* phi_add = nullptr,
                        int v_del = -1,
                        const NewEdgeLink* new_links = nullptr, int n_new_links = 0,
                        const HiggsDoublet* higgs_add = nullptr) const {
        int dN0 = (v_add >= 0 ? 1 : 0) - (v_del >= 0 ? 1 : 0);
        int dN41 = 0, dN32 = 0;
        for (int i = 0; i < n_old; ++i) {
            const int nl = simps[old_s[i]].n_lo;
            if (nl == 4 || nl == 1) dN41--;
            else dN32--;
        }
        for (int j = 0; j < n_new; ++j) {
            const int nl = new_specs[j].n_lo;
            if (nl == 4 || nl == 1) dN41++;
            else dN32++;
        }

        const double target = static_cast<double>(prm.target_n41);
        const double old_dev = static_cast<double>(N41) - target;
        const double new_dev = static_cast<double>(N41 + dN41) - target;

        double dS = -(prm.kappa0 + 6.0 * prm.delta) * dN0
                  + (prm.kappa4 + 2.0 * prm.delta) * dN41
                  + (prm.kappa4 + prm.delta) * dN32
                  + prm.eps_vol * (new_dev * new_dev - old_dev * old_dev);

        if (prm.c2_cmc != 0.0 && T > 0) {
            int ch_t[4]{}, ch_dn[4]{}, n_ch = 0;
            auto add_ch = [&](int t, int d) {
                for (int k = 0; k < n_ch; ++k) if (ch_t[k] == t) { ch_dn[k] += d; return; }
                ch_t[n_ch] = t; ch_dn[n_ch] = d; ++n_ch;
            };
            for (int i = 0; i < n_old; ++i) if (simps[old_s[i]].n_lo == 4) add_ch(simps[old_s[i]].slab, -1);
            for (int j = 0; j < n_new; ++j) if (new_specs[j].n_lo == 4) add_ch(new_specs[j].slab, +1);
            int bonds[8]{}, n_b = 0;
            auto add_bond = [&](int b) {
                for (int k = 0; k < n_b; ++k) if (bonds[k] == b) return;
                bonds[n_b++] = b;
            };
            for (int k = 0; k < n_ch; ++k) {
                if (ch_dn[k] == 0) continue;
                const int t = ch_t[k];
                add_bond(t);
                add_bond((t - 1 + T) % T);
            }
            auto get_dn = [&](int t) -> int {
                for (int k = 0; k < n_ch; ++k) if (ch_t[k] == t) return ch_dn[k];
                return 0;
            };
            for (int k = 0; k < n_b; ++k) {
                const int b = bonds[k];
                const int bn = (b + 1) % T;
                const int o0 = n3_sp_slice[b], o1 = n3_sp_slice[bn];
                const int n0 = o0 + get_dn(b), n1 = o1 + get_dn(bn);
                dS += cmc_bond_energy(n0, n1, prm.c2_cmc) - cmc_bond_energy(o0, o1, prm.c2_cmc);
            }
        }

        if (prm.alpha_R2 != 0.0 || any_gauge_on(prm)) {
            struct TriDelta {
                TriKey k{};
                bool is_sp = false;
                int d_cnt = 0;
                double d_th = 0.0;
                double d_vh = 0.0;
            };
            TriDelta td[128]{};
            int16_t ht[256];
            std::memset(ht, -1, sizeof(ht));
            int n_td = 0;
            auto accum_tri = [&](const TriKey& k, bool is_sp, int dc, double dt, double dv) {
                uint32_t h = (static_cast<uint32_t>(k.v[0]) * 2654435761u)
                           ^ (static_cast<uint32_t>(k.v[1]) * 2246822519u)
                           ^ (static_cast<uint32_t>(k.v[2]) * 3266489917u);
                size_t slot = static_cast<size_t>((h ^ (h >> 16)) & 255u);
                while (ht[slot] >= 0) {
                    const int q = ht[slot];
                    if (td[q].k == k) {
                        td[q].d_cnt += dc;
                        td[q].d_th += dt;
                        td[q].d_vh += dv;
                        return;
                    }
                    slot = (slot + 1u) & 255u;
                }
                ht[slot] = static_cast<int16_t>(n_td);
                td[n_td++] = TriDelta{k, is_sp, dc, dt, dv};
            };
            auto slice_of = [&](int vid) -> int {
                if (vid == v_add) return simps[old_s[0]].slab;
                return verts[vid].slice;
            };
            for (int i = 0; i < n_old; ++i) {
                const Simp4& s = simps[old_s[i]];
                const SimplexGeomData& gd = geom.sgeom[s.n_lo];
                for (int p = 0; p < 10; ++p) {
                    const TriKey hk = hinge_key_of(s, p);
                    const bool isp = (verts[hk.v[0]].slice == verts[hk.v[1]].slice && verts[hk.v[1]].slice == verts[hk.v[2]].slice);
                    accum_tri(hk, isp, -1, -gd.theta[p], -0.1 * gd.v4);
                }
            }
            for (int j = 0; j < n_new; ++j) {
                const SimpSpec& sp = new_specs[j];
                const SimplexGeomData& gd = geom.sgeom[sp.n_lo];
                for (int p = 0; p < 10; ++p) {
                    const int a = PAIR_A[p], b = PAIR_B[p];
                    int hv[3]{}, qi = 0;
                    for (int m = 0; m < 5; ++m) if (m != a && m != b) hv[qi++] = sp.v[m];
                    const TriKey hk = TriKey::make(hv[0], hv[1], hv[2]);
                    const bool isp = (slice_of(hv[0]) == slice_of(hv[1]) && slice_of(hv[1]) == slice_of(hv[2]));
                    accum_tri(hk, isp, +1, +gd.theta[p], +0.1 * gd.v4);
                }
            }
            double s_r2_old = 0.0, s_r2_new = 0.0;
            double s_ym_old = 0.0, s_ym_new = 0.0;
            for (int q = 0; q < n_td; ++q) {
                if (td[q].d_cnt == 0 && td[q].d_th == 0.0 && td[q].d_vh == 0.0) continue;
                const HingeInfo* hi = tri_map.find(td[q].k);
                const int old_cnt = hi ? hi->count : 0;
                const double old_th = hi ? hi->th_sum : 0.0;
                const double old_vh = hi ? hi->vh : 0.0;
                const int new_cnt = old_cnt + td[q].d_cnt;
                const double new_th = old_th + td[q].d_th;
                const double new_vh = old_vh + td[q].d_vh;
                const double area = td[q].is_sp ? geom.area_sp : geom.area_tl;
                if (prm.alpha_R2 != 0.0) {
                    if (old_cnt > 0) {
                        const double ae = area * (2.0 * PI - old_th);
                        s_r2_old += prm.alpha_R2 * (ae * ae) / old_vh;
                    }
                    if (new_cnt > 0) {
                        const double ae = area * (2.0 * PI - new_th);
                        s_r2_new += prm.alpha_R2 * (ae * ae) / new_vh;
                    }
                }
                if (prm.beta_su2 > 0.0) {
                    const TriKey& hk = td[q].k;
                    const SU2Quat u01 = get_oriented_link(hk.v[0], hk.v[1], new_links, n_new_links);
                    const SU2Quat u12 = get_oriented_link(hk.v[1], hk.v[2], new_links, n_new_links);
                    const SU2Quat u02 = get_oriented_link(hk.v[0], hk.v[2], new_links, n_new_links);
                    const double one_m_p = 1.0 - u01.mul(u12).mul(u02.conj()).re_tr_half();
                    const double w_coeff = prm.beta_su2 * one_m_p / (area * area);
                    if (old_cnt > 0) s_ym_old += w_coeff * old_vh;
                    if (new_cnt > 0) s_ym_new += w_coeff * new_vh;
                }
                if (prm.beta_u1 > 0.0) {
                    const TriKey& hk = td[q].k;
                    const double t01 = get_oriented_u1_link(hk.v[0], hk.v[1], new_links, n_new_links);
                    const double t12 = get_oriented_u1_link(hk.v[1], hk.v[2], new_links, n_new_links);
                    const double t02 = get_oriented_u1_link(hk.v[0], hk.v[2], new_links, n_new_links);
                    const double one_m_c = 1.0 - std::cos(t01 + t12 - t02);
                    const double w_u1 = prm.beta_u1 * one_m_c / (area * area);
                    if (old_cnt > 0) s_ym_old += w_u1 * old_vh;
                    if (new_cnt > 0) s_ym_new += w_u1 * new_vh;
                }
                if (prm.beta_su3 > 0.0) {
                    const TriKey& hk = td[q].k;
                    const SU3Mat u01 = get_oriented_su3_link(hk.v[0], hk.v[1], new_links, n_new_links);
                    const SU3Mat u12 = get_oriented_su3_link(hk.v[1], hk.v[2], new_links, n_new_links);
                    const SU3Mat u02 = get_oriented_su3_link(hk.v[0], hk.v[2], new_links, n_new_links);
                    const double one_m_p3 = 1.0 - u01.mul(u12).mul(u02.dagger()).re_tr_third();
                    const double w_su3 = prm.beta_su3 * one_m_p3 / (area * area);
                    if (old_cnt > 0) s_ym_old += w_su3 * old_vh;
                    if (new_cnt > 0) s_ym_new += w_su3 * new_vh;
                }
            }
            dS += (s_r2_new - s_r2_old) + (s_ym_new - s_ym_old);
        }

        if (any_matter_on(prm)) {
            struct EdgeDelta { EdgeKey k{}; double dw = 0.0; };
            EdgeDelta ed[96]{};
            int16_t he[128];
            std::memset(he, -1, sizeof(he));
            int n_ed = 0;
            auto accum_edge = [&](const EdgeKey& k, double dw) {
                uint32_t h = (static_cast<uint32_t>(k.v[0]) * 2654435761u)
                           ^ (static_cast<uint32_t>(k.v[1]) * 2246822519u);
                size_t slot = static_cast<size_t>((h ^ (h >> 16)) & 127u);
                while (he[slot] >= 0) {
                    const int q = he[slot];
                    if (ed[q].k == k) { ed[q].dw += dw; return; }
                    slot = (slot + 1u) & 127u;
                }
                he[slot] = static_cast<int16_t>(n_ed);
                ed[n_ed++] = EdgeDelta{k, dw};
            };

            struct VertDelta { int v = -1; double dv = 0.0; };
            VertDelta vd[16]{};
            int n_vd = 0;
            auto accum_vert = [&](int v, double dv) {
                for (int q = 0; q < n_vd; ++q) {
                    if (vd[q].v == v) { vd[q].dv += dv; return; }
                }
                vd[n_vd++] = VertDelta{v, dv};
            };

            for (int i = 0; i < n_old; ++i) {
                const Simp4& s = simps[old_s[i]];
                const SimplexGeomData& gd = geom.sgeom[s.n_lo];
                for (int p = 0; p < 10; ++p) {
                    accum_edge(EdgeKey::make(s.v[PAIR_A[p]], s.v[PAIR_B[p]]), -gd.fem_w[p]);
                }
                for (int m = 0; m < 5; ++m) accum_vert(s.v[m], -0.2 * gd.v4);
            }
            for (int j = 0; j < n_new; ++j) {
                const SimpSpec& sp = new_specs[j];
                const SimplexGeomData& gd = geom.sgeom[sp.n_lo];
                for (int p = 0; p < 10; ++p) {
                    accum_edge(EdgeKey::make(sp.v[PAIR_A[p]], sp.v[PAIR_B[p]]), +gd.fem_w[p]);
                }
                for (int m = 0; m < 5; ++m) accum_vert(sp.v[m], +0.2 * gd.v4);
            }

            double dS_kin = 0.0;
            double dS_pot = 0.0;
            if (prm.n_fields > 0) {
                auto get_phi = [&](int vid) -> const double* {
                    return (vid == v_add && phi_add != nullptr) ? phi_add : verts[vid].phi;
                };
                for (int q = 0; q < n_ed; ++q) {
                    if (ed[q].dw == 0.0) continue;
                    const double* pu = get_phi(ed[q].k.v[0]);
                    const double* pv = get_phi(ed[q].k.v[1]);
                    double d2 = 0.0;
                    for (int k = 0; k < prm.n_fields; ++k) {
                        const double df = pu[k] - pv[k];
                        d2 += df * df;
                    }
                    dS_kin += 0.5 * ed[q].dw * d2;
                }
                if (has_scalar_pot(prm)) {
                    for (int q = 0; q < n_vd; ++q) {
                        if (vd[q].dv == 0.0) continue;
                        const double vp = (vd[q].v == v_add && phi_add != nullptr)
                                        ? vertex_pot_density(phi_add, prm)
                                        : verts[vd[q].v].v_pot;
                        dS_pot += vd[q].dv * vp;
                    }
                }
            }
            if (prm.higgs_on) {
                auto get_higgs = [&](int vid) -> const HiggsDoublet& {
                    return (vid == v_add && higgs_add != nullptr) ? *higgs_add : verts[vid].higgs;
                };
                for (int q = 0; q < n_ed; ++q) {
                    if (ed[q].dw == 0.0) continue;
                    const int lo = ed[q].k.v[0], hi = ed[q].k.v[1];
                    const SU2Quat u2 = (prm.beta_su2 > 0.0) ? get_oriented_link(lo, hi, new_links, n_new_links) : SU2Quat::identity();
                    const double u1 = (prm.beta_u1 > 0.0) ? get_oriented_u1_link(lo, hi, new_links, n_new_links) : 0.0;
                    const HiggsDoublet& ha = get_higgs(lo);
                    const HiggsDoublet hb_tr = get_higgs(hi).apply_ew(u2, u1);
                    double dh2 = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        const double dc = ha.c[c] - hb_tr.c[c];
                        dh2 += dc * dc;
                    }
                    dS_kin += prm.higgs_kappa * ed[q].dw * dh2;
                }
                for (int q = 0; q < n_vd; ++q) {
                    if (vd[q].dv == 0.0) continue;
                    dS_pot += vd[q].dv * higgs_pot_density(get_higgs(vd[q].v), prm);
                }
            }
            double dS_dw = 0.0;
            if (prm.dewitt_measure) {
                const double half_nf = 0.5 * static_cast<double>(dewitt_dof(prm));
                for (int q = 0; q < n_vd; ++q) {
                    if (vd[q].dv == 0.0) continue;
                    const int vid = vd[q].v;
                    const double v_old = (vid == v_add) ? 0.0 : verts[vid].v_dual;
                    const double v_new = (vid == v_del) ? 0.0 : (v_old + vd[q].dv);
                    if (v_old > 0.0) dS_dw += half_nf * std::log(v_old);
                    if (v_new > 0.0) dS_dw -= half_nf * std::log(v_new);
                }
            }
            dS += dS_kin + dS_pot + dS_dw;
        }
        return dS;
    }

    // Executes topological replacement + re-gluing of all external and internal 3-faces.
    void replace_patch(const int old_s[], int n_old,
                       const SimpSpec new_specs[], int n_new,
                       const CDTParams& prm,
                       int add_slice = -1, const double* add_phi = nullptr,
                       int del_vid = -1,
                       const NewEdgeLink* new_links = nullptr, int n_new_links = 0,
                       const HiggsDoublet* add_higgs = nullptr) {
        NewEdgeLink kept[24]{};
        int n_kept = 0;
        if (any_gauge_on(prm)) {
            for (int j = 0; j < n_new; ++j) {
                const SimpSpec& sp = new_specs[j];
                for (int p = 0; p < 10; ++p) {
                    const EdgeKey ek = EdgeKey::make(sp.v[PAIR_A[p]], sp.v[PAIR_B[p]]);
                    const EdgeInfo* ei = edge_map.find(ek);
                    if (!ei) continue;
                    bool dup = false;
                    for (int q = 0; q < n_kept; ++q) {
                        if (kept[q].k == ek) { dup = true; break; }
                    }
                    if (!dup && n_kept < 24) kept[n_kept++] = NewEdgeLink{ek, ei->u, ei->u1_theta, ei->u3};
                }
            }
        }
        struct ExtGlue {
            TetKey fk{};
            int ext_s = -1;
            int ext_f = -1;
        };
        ExtGlue exts[48]{};
        int n_ext = 0;
        auto in_old = [&](int sid) {
            for (int i = 0; i < n_old; ++i) if (old_s[i] == sid) return true;
            return false;
        };
        for (int i = 0; i < n_old; ++i) {
            const int sid = old_s[i];
            const Simp4& s = simps[sid];
            for (int f = 0; f < 5; ++f) {
                const int nbid = s.nb[f];
                if (!in_old(nbid)) {
                    const TetKey fk = face_key_of(s, f);
                    exts[n_ext++] = ExtGlue{fk, nbid, find_face_idx(nbid, fk)};
                }
            }
        }

        for (int i = 0; i < n_old; ++i) free_simp(old_s[i]);
        if (del_vid >= 0) free_vert(del_vid);
        if (add_slice >= 0) {
            int nv = alloc_vert(add_slice);
            if (prm.n_fields > 0 && add_phi != nullptr) {
                for (int k = 0; k < prm.n_fields; ++k) verts[nv].phi[k] = add_phi[k];
                verts[nv].v_pot = has_scalar_pot(prm) ? vertex_pot_density(add_phi, prm) : 0.0;
            }
            if (prm.higgs_on && add_higgs != nullptr) {
                verts[nv].higgs = *add_higgs;
            }
        }

        int new_s[16]{};
        for (int j = 0; j < n_new; ++j) new_s[j] = alloc_simp(new_specs[j]);

        struct OpenFace { TetKey fk{}; int s_id; int f; };
        OpenFace open[48]{};
        int n_open = 0;
        for (int j = 0; j < n_new; ++j) {
            const int sid = new_s[j];
            for (int f = 0; f < 5; ++f) {
                const TetKey fk = face_key_of(simps[sid], f);
                bool glued = false;
                for (int g = 0; g < n_ext; ++g) {
                    if (exts[g].ext_s >= 0 && exts[g].fk == fk) {
                        simps[sid].nb[f] = exts[g].ext_s;
                        simps[exts[g].ext_s].nb[exts[g].ext_f] = sid;
                        exts[g].ext_s = -1;
                        glued = true;
                        break;
                    }
                }
                if (!glued) {
                    bool matched_int = false;
                    for (int o = 0; o < n_open; ++o) {
                        if (open[o].s_id >= 0 && open[o].fk == fk) {
                            simps[sid].nb[f] = open[o].s_id;
                            simps[open[o].s_id].nb[open[o].f] = sid;
                            open[o].s_id = -1;
                            matched_int = true;
                            break;
                        }
                    }
                    if (!matched_int) open[n_open++] = OpenFace{fk, sid, f};
                }
            }
        }
        if (any_gauge_on(prm)) {
            for (int q = 0; q < n_kept; ++q) {
                EdgeInfo* ei = edge_map.find(kept[q].k);
                if (ei) {
                    ei->u = kept[q].u;
                    ei->u1_theta = kept[q].u1_theta;
                    ei->u3 = kept[q].u3;
                }
            }
            for (int q = 0; q < n_new_links; ++q) {
                EdgeInfo* ei = edge_map.find(new_links[q].k);
                if (ei) {
                    ei->u = new_links[q].u;
                    ei->u1_theta = new_links[q].u1_theta;
                    ei->u3 = new_links[q].u3;
                }
            }
        }
    }

    // ---------------- All 7 Ergodic 4D CDT Pachner Moves ----------------
    // 1. (2,8): insert vertex inside spatial tet T = {a,b,c,d}
    bool attempt_28(const CDTParams& prm, bool force_accept = false, double* out_dS = nullptr, int* out_v_add = nullptr) {
        stats.att[0]++;
        if (active_41.empty()) return false;
        const int sp = active_41[rng.next_bound(static_cast<uint32_t>(active_41.size()))];
        const int sm = simps[sp].nb[4];
        const int t = simps[sp].slab;
        const int p_plus = simps[sp].v[4];
        const int p_minus = simps[sm].v[0];
        const int tet[4] = {simps[sp].v[0], simps[sp].v[1], simps[sp].v[2], simps[sp].v[3]};
        const int v_new = next_vert_id_peek();

        double phi_new[15]{};
        HiggsDoublet higgs_new{};
        double log_q = 0.0;
        if (prm.n_fields > 0 && !force_accept) {
            const int nl = effective_n_light(prm);
            const double sh = heavy_shrink_factor(prm);
            const double sq_sh = std::sqrt(sh);
            double n2 = 0.0;
            for (int k = 0; k < prm.n_fields; ++k) {
                const double avg6 = (verts[tet[0]].phi[k] + verts[tet[1]].phi[k] + verts[tet[2]].phi[k]
                                   + verts[tet[3]].phi[k] + verts[p_plus].phi[k] + verts[p_minus].phi[k]) / 6.0;
                const double mu = (k < nl) ? avg6 : (avg6 * sh);
                const double sig = (k < nl) ? prm.phi_prop_sigma : (prm.phi_prop_sigma * sq_sh);
                const double dz = sig * rng.next_normal();
                const double val = mu + dz;
                phi_new[k] = val;
                n2 += val * val;
                log_q += -0.5 * std::log(2.0 * PI * sig * sig) - 0.5 * (dz * dz) / (sig * sig);
            }
            const double nm = std::sqrt(n2);
            if (prm.guard && nm > PHI_SUBPLAQ_MAX) {
                stats.guard_rej++;
                return false;
            }
            if (nm > 30.0) return false;
        }
        if (prm.higgs_on && !force_accept) {
            const double sig_h = prm.higgs_prop_sigma;
            for (int c = 0; c < 4; ++c) {
                const double dz = sig_h * rng.next_normal();
                higgs_new.c[c] = dz;
                log_q += -0.5 * std::log(2.0 * PI * sig_h * sig_h) - 0.5 * (dz * dz) / (sig_h * sig_h);
            }
            if (higgs_new.norm2() > 900.0) return false;
        }

        const int old_s[2] = {sp, sm};
        SimpSpec new_specs[8]{};
        const int tm = (t - 1 + T) % T;
        for (int skip = 0; skip < 4; ++skip) {
            int sub3[3]{}, q = 0;
            for (int m = 0; m < 4; ++m) if (m != skip) sub3[q++] = tet[m];
            const int rvp[5] = {sub3[0], sub3[1], sub3[2], v_new, p_plus};
            const int rvm[5] = {p_minus, sub3[0], sub3[1], sub3[2], v_new};
            new_specs[skip] = make_spec(t, rvp, v_new, t);
            new_specs[4 + skip] = make_spec(tm, rvm, v_new, t);
        }

        NewEdgeLink new_links[16]{};
        int n_new_links = 0;
        if (any_gauge_on(prm)) {
            if (prm.hb_rjmcmc && !force_accept) {
                double log_q_link = 0.0;
                propose_new_edge_links_hb(new_specs, 8, prm, new_links, n_new_links, log_q_link,
                                          v_new, t, (prm.higgs_on ? &higgs_new : nullptr));
                log_q += log_q_link;
            } else {
                propose_new_edge_links(new_specs, 8, prm, new_links, n_new_links);
            }
        }
        const double dS = eval_move_dS(old_s, 2, new_specs, 8, prm, v_new,
                                       (prm.n_fields > 0 ? phi_new : nullptr), -1,
                                       new_links, n_new_links,
                                       (prm.higgs_on ? &higgs_new : nullptr));
        if (out_dS) *out_dS = dS;
        const double prop_ratio = (0.5 * static_cast<double>(N41)) / static_cast<double>(N0 + 1);
        const double log_acc = std::log(prop_ratio) - log_q - dS;
        if (!force_accept && log_acc < 0.0 && rng.next_uniform01() >= std::exp(log_acc)) return false;

        replace_patch(old_s, 2, new_specs, 8, prm, t,
                      (prm.n_fields > 0 ? phi_new : nullptr), -1,
                      new_links, n_new_links,
                      (prm.higgs_on ? &higgs_new : nullptr));
        if (out_v_add) *out_v_add = v_new;
        stats.acc[0]++;
        return true;
    }

    // 2. (8,2): delete vertex of coordination 8 (4 (4,1) + 4 (1,4))
    bool attempt_82(const CDTParams& prm, double* out_dS = nullptr, int* out_v_del = nullptr) {
        stats.att[1]++;
        if (active_verts.empty()) return false;
        const int v_del = active_verts[rng.next_bound(static_cast<uint32_t>(active_verts.size()))];
        const int t = verts[v_del].slice;
        if (n3_sp_slice[t] <= 5) return false;

        int star[10]{};
        int n_star = 0;
        star[n_star++] = verts[v_del].any_simp;
        for (int head = 0; head < n_star; ++head) {
            const int sid = star[head];
            const Simp4& s = simps[sid];
            for (int f = 0; f < 5; ++f) {
                if (s.v[f] == v_del) continue;
                const int nb_id = s.nb[f];
                bool seen = false;
                for (int q = 0; q < n_star; ++q) if (star[q] == nb_id) { seen = true; break; }
                if (!seen) {
                    if (n_star >= 8) return false;
                    star[n_star++] = nb_id;
                }
            }
        }
        if (n_star != 8) return false;

        const int tm = (t - 1 + T) % T;
        int p_plus = -1, p_minus = -1;
        int n4p = 0, n1m = 0;
        int tet[4]{}, n_tet = 0;
        for (int i = 0; i < 8; ++i) {
            const Simp4& s = simps[star[i]];
            if (s.slab == t && s.n_lo == 4) {
                n4p++;
                if (p_plus < 0) p_plus = s.v[4];
                else if (s.v[4] != p_plus) return false;
                for (int j = 0; j < 4; ++j) {
                    const int w = s.v[j];
                    if (w == v_del) continue;
                    bool has = false;
                    for (int k = 0; k < n_tet; ++k) if (tet[k] == w) { has = true; break; }
                    if (!has) {
                        if (n_tet >= 4) return false;
                        tet[n_tet++] = w;
                    }
                }
            } else if (s.slab == tm && s.n_lo == 1) {
                n1m++;
                if (p_minus < 0) p_minus = s.v[0];
                else if (s.v[0] != p_minus) return false;
            } else {
                return false;
            }
        }
        if (n4p != 4 || n1m != 4 || n_tet != 4) return false;
        if (tet_map.find(TetKey::make(tet[0], tet[1], tet[2], tet[3]))) return false;

        double log_q = 0.0;
        if (prm.n_fields > 0) {
            const int nl = effective_n_light(prm);
            const double sh = heavy_shrink_factor(prm);
            const double sq_sh = std::sqrt(sh);
            for (int k = 0; k < prm.n_fields; ++k) {
                const double avg6 = (verts[tet[0]].phi[k] + verts[tet[1]].phi[k] + verts[tet[2]].phi[k]
                                   + verts[tet[3]].phi[k] + verts[p_plus].phi[k] + verts[p_minus].phi[k]) / 6.0;
                const double mu = (k < nl) ? avg6 : (avg6 * sh);
                const double sig = (k < nl) ? prm.phi_prop_sigma : (prm.phi_prop_sigma * sq_sh);
                const double dz = verts[v_del].phi[k] - mu;
                log_q += -0.5 * std::log(2.0 * PI * sig * sig) - 0.5 * (dz * dz) / (sig * sig);
            }
        }
        if (prm.higgs_on) {
            const double sig_h = prm.higgs_prop_sigma;
            for (int c = 0; c < 4; ++c) {
                const double dz = verts[v_del].higgs.c[c];
                log_q += -0.5 * std::log(2.0 * PI * sig_h * sig_h) - 0.5 * (dz * dz) / (sig_h * sig_h);
            }
        }

        const int rvp[5] = {tet[0], tet[1], tet[2], tet[3], p_plus};
        const int rvm[5] = {p_minus, tet[0], tet[1], tet[2], tet[3]};
        const SimpSpec new_specs[2] = {make_spec(t, rvp), make_spec(tm, rvm)};

        if (any_gauge_on(prm) && prm.hb_rjmcmc) {
            const EdgeKey e_del[6] = {
                EdgeKey::make(v_del, tet[0]), EdgeKey::make(v_del, tet[1]),
                EdgeKey::make(v_del, tet[2]), EdgeKey::make(v_del, tet[3]),
                EdgeKey::make(v_del, p_plus), EdgeKey::make(v_del, p_minus)
            };
            bool reject_oob = false;
            log_q += eval_del_edge_links_hb(star, 8, e_del, 6, prm, reject_oob);
            if (reject_oob) return false;
        }

        const double dS = eval_move_dS(star, 8, new_specs, 2, prm, -1, nullptr, v_del);
        if (out_dS) *out_dS = dS;
        const double prop_ratio = static_cast<double>(N0) / (0.5 * static_cast<double>(N41 - 6));
        const double log_acc = std::log(prop_ratio) + log_q - dS;
        if (log_acc < 0.0 && rng.next_uniform01() >= std::exp(log_acc)) return false;

        replace_patch(star, 8, new_specs, 2, prm, -1, nullptr, v_del);
        if (out_v_del) *out_v_del = v_del;
        stats.acc[1]++;
        return true;
    }

    // 3. (4,6): split shared spatial triangle {a,b,c} between two (4,1)/(1,4) diamonds by inserting spatial edge (d,e)
    bool attempt_46(const CDTParams& prm, bool force_accept = false, double* out_dS = nullptr) {
        stats.att[2]++;
        if (active_41.empty()) return false;
        const int s1p = active_41[rng.next_bound(static_cast<uint32_t>(active_41.size()))];
        const int f = static_cast<int>(rng.next_bound(4));
        const int s2p = simps[s1p].nb[f];
        if (simps[s2p].n_lo != 4) return false; // requires s2p also (4,1) sharing p_plus on same slab

        const int t = simps[s1p].slab;
        const int tm = (t - 1 + T) % T;
        const int p_plus = simps[s1p].v[4];
        const int s1m = simps[s1p].nb[4];
        const int s2m = simps[s2p].nb[4];
        const int p_minus = simps[s1m].v[0];
        if (simps[s2m].v[0] != p_minus) return false;

        const int d = simps[s1p].v[f];
        int abc[3]{}, q = 0;
        for (int i = 0; i < 4; ++i) if (i != f) abc[q++] = simps[s1p].v[i];
        int e = -1;
        for (int i = 0; i < 4; ++i) {
            const int w = simps[s2p].v[i];
            if (w != abc[0] && w != abc[1] && w != abc[2]) { e = w; break; }
        }
        if (e < 0 || d == e) return false;
        if (edge_map.find(EdgeKey::make(d, e))) return false;

        const int old_s[4] = {s1p, s2p, s1m, s2m};
        SimpSpec new_specs[6]{};
        static constexpr int pairs3[3][2] = {{0, 1}, {1, 2}, {2, 0}};
        for (int k = 0; k < 3; ++k) {
            const int x = abc[pairs3[k][0]], y = abc[pairs3[k][1]];
            const int rvp[5] = {x, y, d, e, p_plus};
            const int rvm[5] = {p_minus, x, y, d, e};
            new_specs[k] = make_spec(t, rvp);
            new_specs[3 + k] = make_spec(tm, rvm);
        }

        NewEdgeLink new_links[16]{};
        int n_new_links = 0;
        double log_q_link = 0.0;
        if (any_gauge_on(prm)) {
            if (prm.hb_rjmcmc && !force_accept) {
                propose_new_edge_links_hb(new_specs, 6, prm, new_links, n_new_links, log_q_link);
            } else {
                propose_new_edge_links(new_specs, 6, prm, new_links, n_new_links);
            }
        }
        const double dS = eval_move_dS(old_s, 4, new_specs, 6, prm, -1, nullptr, -1, new_links, n_new_links);
        if (out_dS) *out_dS = dS;
        const double log_acc = std::log(static_cast<double>(N41) / static_cast<double>(N41 + 2)) - log_q_link - dS;
        if (!force_accept && log_acc < 0.0 && rng.next_uniform01() >= std::exp(log_acc)) return false;

        replace_patch(old_s, 4, new_specs, 6, prm, -1, nullptr, -1, new_links, n_new_links);
        stats.acc[2]++;
        return true;
    }

    // 4. (6,4): inverse of (4,6) removing spatial edge (d,e) of total incidence 6
    bool attempt_64(const CDTParams& prm, double* out_dS = nullptr) {
        stats.att[3]++;
        if (active_41.empty()) return false;
        const int t1p = active_41[rng.next_bound(static_cast<uint32_t>(active_41.size()))];
        const int ep = static_cast<int>(rng.next_bound(6));
        const int d = simps[t1p].v[SP4_EDGE_A[ep]];
        const int e = simps[t1p].v[SP4_EDGE_B[ep]];

        const EdgeInfo* ei = edge_map.find(EdgeKey::make(d, e));
        if (!ei || ei->count != 6) return false;

        // Gather the 3 (4,1) simplices sharing (d,e) around p_plus
        const int t = simps[t1p].slab;
        const int tm = (t - 1 + T) % T;
        const int p_plus = simps[t1p].v[4];
        int off[2]{}, n_off = 0;
        for (int i = 0; i < 4; ++i) {
            const int w = simps[t1p].v[i];
            if (w != d && w != e) off[n_off++] = w;
        }
        const int t2p = simps[t1p].nb[find_local_vertex(t1p, off[0])];
        const int t3p = simps[t1p].nb[find_local_vertex(t1p, off[1])];
        if (t2p == t1p || t3p == t1p || t2p == t3p) return false;
        if (simps[t2p].n_lo != 4 || simps[t3p].n_lo != 4) return false;
        if (simps[t2p].slab != t || simps[t3p].slab != t) return false;
        if (simps[t2p].v[4] != p_plus || simps[t3p].v[4] != p_plus) return false;

        // Collect the 3 distinct vertices {a,b,c} opposite (d,e) across t1p,t2p,t3p
        int abc[4]{}, n_abc = 0;
        const int ps[3] = {t1p, t2p, t3p};
        for (int j = 0; j < 3; ++j) {
            bool has_d = false, has_e = false;
            for (int i = 0; i < 4; ++i) {
                const int w = simps[ps[j]].v[i];
                if (w == d) has_d = true;
                else if (w == e) has_e = true;
                else {
                    bool seen = false;
                    for (int k = 0; k < n_abc; ++k) if (abc[k] == w) { seen = true; break; }
                    if (!seen) {
                        if (n_abc >= 3) return false;
                        abc[n_abc++] = w;
                    }
                }
            }
            if (!has_d || !has_e) return false;
        }
        if (n_abc != 3) return false;

        const int t1m = simps[t1p].nb[4];
        const int t2m = simps[t2p].nb[4];
        const int t3m = simps[t3p].nb[4];
        const int p_minus = simps[t1m].v[0];
        if (simps[t2m].v[0] != p_minus || simps[t3m].v[0] != p_minus) return false;
        if (simps[t1m].slab != tm || simps[t2m].slab != tm || simps[t3m].slab != tm) return false;
        if (tri_map.find(TriKey::make(abc[0], abc[1], abc[2]))) return false;

        const int old_s[6] = {t1p, t2p, t3p, t1m, t2m, t3m};
        const int rvp1[5] = {abc[0], abc[1], abc[2], d, p_plus};
        const int rvp2[5] = {abc[0], abc[1], abc[2], e, p_plus};
        const int rvm1[5] = {p_minus, abc[0], abc[1], abc[2], d};
        const int rvm2[5] = {p_minus, abc[0], abc[1], abc[2], e};
        const SimpSpec new_specs[4] = {
            make_spec(t, rvp1), make_spec(t, rvp2),
            make_spec(tm, rvm1), make_spec(tm, rvm2)
        };

        double log_q_link = 0.0;
        if (any_gauge_on(prm) && prm.hb_rjmcmc) {
            const EdgeKey e_del[1] = {EdgeKey::make(d, e)};
            bool reject_oob = false;
            log_q_link = eval_del_edge_links_hb(old_s, 6, e_del, 1, prm, reject_oob);
            if (reject_oob) return false;
        }
        const double dS = eval_move_dS(old_s, 6, new_specs, 4, prm);
        if (out_dS) *out_dS = dS;
        const double log_acc = std::log(static_cast<double>(N41) / static_cast<double>(N41 - 2)) + log_q_link - dS;
        if (log_acc < 0.0 && rng.next_uniform01() >= std::exp(log_acc)) return false;

        replace_patch(old_s, 6, new_specs, 4, prm);
        stats.acc[3]++;
        return true;
    }

    // 5. (2,4): Bistellar 2->4 move across a non-spatial 3-face within same slab (+2 N32)
    bool attempt_24(const CDTParams& prm, bool force_accept = false, double* out_dS = nullptr) {
        stats.att[4]++;
        if (active_all.empty()) return false;
        const int s1 = active_all[rng.next_bound(static_cast<uint32_t>(active_all.size()))];
        const int f = static_cast<int>(rng.next_bound(5));
        const int s2 = simps[s1].nb[f];
        if (simps[s1].slab != simps[s2].slab) return false;

        const int u = simps[s1].v[f];
        int F[4]{}, q = 0;
        for (int i = 0; i < 5; ++i) if (i != f) F[q++] = simps[s1].v[i];
        int w = -1;
        for (int i = 0; i < 5; ++i) {
            const int x = simps[s2].v[i];
            if (x != F[0] && x != F[1] && x != F[2] && x != F[3]) { w = x; break; }
        }
        if (w < 0 || verts[u].slice == verts[w].slice) return false;
        if (edge_map.find(EdgeKey::make(u, w))) return false;

        const int slab = simps[s1].slab;
        const int old_s[2] = {s1, s2};
        SimpSpec new_specs[4]{};
        for (int skip = 0; skip < 4; ++skip) {
            int sub[5]{}, qi = 0;
            for (int m = 0; m < 4; ++m) if (m != skip) sub[qi++] = F[m];
            sub[3] = u;
            sub[4] = w;
            new_specs[skip] = make_spec(slab, sub);
        }

        NewEdgeLink new_links[16]{};
        int n_new_links = 0;
        double log_q_link = 0.0;
        if (any_gauge_on(prm)) {
            if (prm.hb_rjmcmc && !force_accept) {
                propose_new_edge_links_hb(new_specs, 4, prm, new_links, n_new_links, log_q_link);
            } else {
                propose_new_edge_links(new_specs, 4, prm, new_links, n_new_links);
            }
        }
        const double dS = eval_move_dS(old_s, 2, new_specs, 4, prm, -1, nullptr, -1, new_links, n_new_links);
        if (out_dS) *out_dS = dS;
        const double log_acc = std::log(static_cast<double>(N4) / static_cast<double>(N4 + 2)) - log_q_link - dS;
        if (!force_accept && log_acc < 0.0 && rng.next_uniform01() >= std::exp(log_acc)) return false;

        replace_patch(old_s, 2, new_specs, 4, prm, -1, nullptr, -1, new_links, n_new_links);
        stats.acc[4]++;
        return true;
    }

    // 6. (4,2): Inverse of (2,4) removing timelike edge (u,w) of incidence 4 (-2 N32)
    bool attempt_42(const CDTParams& prm, double* out_dS = nullptr) {
        stats.att[5]++;
        if (active_all.empty()) return false;
        const int tau1 = active_all[rng.next_bound(static_cast<uint32_t>(active_all.size()))];
        const int p = static_cast<int>(rng.next_bound(10));
        const int u = simps[tau1].v[PAIR_A[p]];
        const int w = simps[tau1].v[PAIR_B[p]];
        if (verts[u].slice == verts[w].slice) return false;

        const EdgeInfo* ei = edge_map.find(EdgeKey::make(u, w));
        if (!ei || ei->count != 4) return false;

        const int slab = simps[tau1].slab;
        int ring[5]{}, n_ring = 0;
        ring[n_ring++] = tau1;
        for (int head = 0; head < n_ring; ++head) {
            const Simp4& s = simps[ring[head]];
            for (int f = 0; f < 5; ++f) {
                if (s.v[f] == u || s.v[f] == w) continue;
                const int nb_id = s.nb[f];
                if (simps[nb_id].slab != slab) return false;
                bool seen = false;
                for (int q = 0; q < n_ring; ++q) if (ring[q] == nb_id) { seen = true; break; }
                if (!seen) {
                    if (n_ring >= 4) return false;
                    ring[n_ring++] = nb_id;
                }
            }
        }
        if (n_ring != 4) return false;

        int F[5]{}, n_F = 0;
        for (int i = 0; i < 4; ++i) {
            const Simp4& s = simps[ring[i]];
            for (int m = 0; m < 5; ++m) {
                const int x = s.v[m];
                if (x == u || x == w) continue;
                bool seen = false;
                for (int k = 0; k < n_F; ++k) if (F[k] == x) { seen = true; break; }
                if (!seen) {
                    if (n_F >= 4) return false;
                    F[n_F++] = x;
                }
            }
        }
        if (n_F != 4) return false;
        int f_lo = 0;
        for (int k = 0; k < 4; ++k) if (verts[F[k]].slice == slab) f_lo++;
        if (f_lo <= 0 || f_lo >= 4) return false; // F must be non-spatial (1,3)/(2,2)/(3,1)
        if (tet_map.find(TetKey::make(F[0], F[1], F[2], F[3]))) return false;

        const int rv1[5] = {F[0], F[1], F[2], F[3], u};
        const int rv2[5] = {F[0], F[1], F[2], F[3], w};
        const SimpSpec new_specs[2] = {make_spec(slab, rv1), make_spec(slab, rv2)};

        double log_q_link = 0.0;
        if (any_gauge_on(prm) && prm.hb_rjmcmc) {
            const EdgeKey e_del[1] = {EdgeKey::make(u, w)};
            bool reject_oob = false;
            log_q_link = eval_del_edge_links_hb(ring, 4, e_del, 1, prm, reject_oob);
            if (reject_oob) return false;
        }
        const double dS = eval_move_dS(ring, 4, new_specs, 2, prm);
        if (out_dS) *out_dS = dS;
        const double log_acc = std::log(static_cast<double>(N4) / static_cast<double>(N4 - 2)) + log_q_link - dS;
        if (log_acc < 0.0 && rng.next_uniform01() >= std::exp(log_acc)) return false;

        replace_patch(ring, 4, new_specs, 2, prm);
        stats.acc[5]++;
        return true;
    }

    // 7. (3,3): Self-inverse bistellar 3->3 flip around a timelike triangle h of valence 3
    bool attempt_33(const CDTParams& prm, double* out_dS = nullptr) {
        stats.att[6]++;
        if (active_all.empty()) return false;
        const int s1 = active_all[rng.next_bound(static_cast<uint32_t>(active_all.size()))];
        const int p = static_cast<int>(rng.next_bound(10));
        const int va = simps[s1].v[PAIR_A[p]];
        const int vb = simps[s1].v[PAIR_B[p]];
        const TriKey hk = hinge_key_of(simps[s1], p);
        const int slab = simps[s1].slab;

        int h_lo = 0;
        for (int m = 0; m < 3; ++m) if (verts[hk.v[m]].slice == slab) h_lo++;
        if (h_lo <= 0 || h_lo >= 3) return false; // h must be timelike (1,2) or (2,1)

        const HingeInfo* hi = tri_map.find(hk);
        if (!hi || hi->count != 3) return false;

        const int s2 = simps[s1].nb[PAIR_A[p]];
        const int s3 = simps[s1].nb[PAIR_B[p]];
        if (s2 == s1 || s3 == s1 || s2 == s3) return false;
        if (simps[s2].slab != slab || simps[s3].slab != slab) return false;

        int vc = -1;
        for (int m = 0; m < 5; ++m) {
            const int x = simps[s2].v[m];
            if (x != hk.v[0] && x != hk.v[1] && x != hk.v[2] && x != va && x != vb) { vc = x; break; }
        }
        if (vc < 0) return false;
        bool s3_ok = false;
        for (int m = 0; m < 5; ++m) if (simps[s3].v[m] == vc) { s3_ok = true; break; }
        if (!s3_ok) return false;

        const int L[3] = {va, vb, vc};
        int L_lo = 0;
        for (int m = 0; m < 3; ++m) if (verts[L[m]].slice == slab) L_lo++;
        if (L_lo <= 0 || L_lo >= 3) return false; // prevents generating (5,0) or (0,5)
        if (tri_map.find(TriKey::make(L[0], L[1], L[2]))) return false;

        const int old_s[3] = {s1, s2, s3};
        static constexpr int hpairs[3][2] = {{0, 1}, {1, 2}, {2, 0}};
        SimpSpec new_specs[3]{};
        for (int k = 0; k < 3; ++k) {
            const int rv[5] = {L[0], L[1], L[2], hk.v[hpairs[k][0]], hk.v[hpairs[k][1]]};
            new_specs[k] = make_spec(slab, rv);
        }

        const double dS = eval_move_dS(old_s, 3, new_specs, 3, prm);
        if (out_dS) *out_dS = dS;
        if (dS > 0.0 && rng.next_uniform01() >= std::exp(-dS)) return false;

        replace_patch(old_s, 3, new_specs, 3, prm);
        stats.acc[6]++;
        return true;
    }

    // Grow minimal manifold cleanly to target_n41 before thermalization
    void grow_to_target(const CDTParams& prm) {
        int guard_iters = 0;
        while (N41 < prm.target_n41 && guard_iters < prm.target_n41 * 40) {
            guard_iters++;
            const uint32_t r = rng.next_bound(10);
            if (r < 4) attempt_28(prm, true);
            else if (r < 7) attempt_46(prm, true);
            else attempt_24(prm, true);
        }
    }

    // ---------------- Scalar Field Sweeps (when n_fields > 0) ----------------
    void sweep_scalars(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.n_fields <= 0) return;
        const int n_v_slots = static_cast<int>(verts.size());
        sc_deg.assign(n_v_slots, 0);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) {
            sc_deg[ek.v[0]]++;
            sc_deg[ek.v[1]]++;
        });
        sc_off.assign(n_v_slots + 1, 0);
        for (int i = 0; i < n_v_slots; ++i) sc_off[i + 1] = sc_off[i] + sc_deg[i];
        sc_csr.resize(sc_off[n_v_slots]);
        sc_cur = sc_off;
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
            sc_csr[sc_cur[ek.v[0]]++] = NbrW{ek.v[1], ei.fem_w};
            sc_csr[sc_cur[ek.v[1]]++] = NbrW{ek.v[0], ei.fem_w};
        });

        const int nl = effective_n_light(prm);
        const bool use_pot = has_scalar_pot(prm);
        const double amp_base = prm.step_phi / std::sqrt(static_cast<double>(prm.n_fields));
        const double amp_heavy = amp_base * std::sqrt(heavy_shrink_factor(prm));
        alignas(32) double cand[16]{};
        alignas(32) double bk[16]{};
        for (int v : active_verts) {
            stats.att_sc++;
            VertexRec& vr = verts[v];
            double new_n2 = 0.0;
            for (int k = 0; k < prm.n_fields; ++k) {
                const double ak = (k < nl) ? amp_base : amp_heavy;
                const double nk = vr.phi[k] + rng.next_sym(ak);
                cand[k] = nk;
                new_n2 += nk * nk;
            }
            const double new_n = std::sqrt(new_n2);
            if (prm.guard && new_n > PHI_SUBPLAQ_MAX) {
                stats.guard_rej++;
                continue;
            }
            if (new_n > 30.0) continue;

            double w_sum = 0.0;
            std::memset(bk, 0, sizeof(bk));
            for (int idx = sc_off[v]; idx < sc_off[v + 1]; ++idx) {
                const int u = sc_csr[idx].nb;
                const double w = sc_csr[idx].w;
                w_sum += w;
                const double* pu = verts[u].phi;
                for (int k = 0; k < prm.n_fields; ++k) bk[k] += w * pu[k];
            }
            double dS = 0.0;
            for (int k = 0; k < prm.n_fields; ++k) {
                const double df = cand[k] - vr.phi[k];
                dS += df * (0.5 * w_sum * (cand[k] + vr.phi[k]) - bk[k]);
            }
            double vp_new = 0.0;
            if (use_pot) {
                vp_new = vertex_pot_density(cand, prm);
                dS += vr.v_dual * (vp_new - vr.v_pot);
            }
            if (dS <= 0.0 || rng.next_uniform01() < std::exp(-dS)) {
                for (int k = 0; k < prm.n_fields; ++k) vr.phi[k] = cand[k];
                if (use_pot) vr.v_pot = vp_new;
                if (out_dS_total) *out_dS_total += dS;
                stats.acc_sc++;
            }
        }
    }

    int sweep_scalar_zeromode(const CDTParams& prm, std::vector<double>& scr_vpot, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.n_fields <= 0 || prm.zm_moves <= 0) return 0;
        int acc = 0;
        const int nl = effective_n_light(prm);
        const bool use_pot = has_scalar_pot(prm);
        if (scr_vpot.size() < verts.size()) scr_vpot.resize(verts.size());
        if (nl > 0) {
            const double inv_sqN = 1.0 / std::sqrt(static_cast<double>(nl));
            double cand_v[15]{};
            for (int m = 0; m < prm.zm_moves; ++m) {
                const double scale = (m % 2 == 0) ? 0.35 : 1.50;
                const double amp = scale * inv_sqN;
                double delta[15]{};
                for (int k = 0; k < nl; ++k) delta[k] = rng.next_sym(amp);
                double dS = 0.0;
                bool ok = true;
                for (int v : active_verts) {
                    const VertexRec& vr = verts[v];
                    double new_n2 = 0.0;
                    for (int k = 0; k < prm.n_fields; ++k) {
                        cand_v[k] = vr.phi[k] + delta[k];
                        new_n2 += cand_v[k] * cand_v[k];
                    }
                    const double new_n = std::sqrt(new_n2);
                    if (prm.guard && new_n > PHI_SUBPLAQ_MAX) { stats.guard_rej++; ok = false; break; }
                    if (new_n > 30.0) { ok = false; break; }
                    if (use_pot) {
                        const double vpn = vertex_pot_density(cand_v, prm);
                        scr_vpot[v] = vpn;
                        dS += vr.v_dual * (vpn - vr.v_pot);
                    }
                }
                if (ok && (dS <= 0.0 || rng.next_uniform01() < std::exp(-dS))) {
                    for (int v : active_verts) {
                        for (int k = 0; k < nl; ++k) verts[v].phi[k] += delta[k];
                        if (use_pot) verts[v].v_pot = scr_vpot[v];
                    }
                    if (out_dS_total) *out_dS_total += dS;
                    acc++;
                }
            }
        }
        if (rng.next_uniform01() < 0.5) {
            for (int v : active_verts) {
                for (int k = 0; k < prm.n_fields; ++k) verts[v].phi[k] = -verts[v].phi[k];
            }
            acc++;
        }
        return acc;
    }

    void sweep_su2_links(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.beta_su2 <= 0.0) return;

        const size_t n_e = edge_map.size();
        if (n_e == 0) return;
        std::vector<EdgeKey> e_keys;
        e_keys.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) {
            e_keys.push_back(ek);
        });
        // Canonical sort ensures 100% hash-table-order independence across checkpoint save/load
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        std::vector<EdgeInfo*> e_ptrs(n_e, nullptr);
        FlatHashMap<EdgeKey, int> e_idx;
        e_idx.clear(std::max<size_t>(1024, n_e * 4));
        for (size_t i = 0; i < n_e; ++i) {
            e_idx.get_or_insert(e_keys[i]) = static_cast<int>(i);
            e_ptrs[i] = edge_map.find(e_keys[i]);
        }

        struct IncTri {
            int e1 = 0, e2 = 0; // remaining 2 edges in canonical {a,b,c} order
            uint8_t role = 0;   // 0:(ab), 1:(bc), 2:(ac)
            double w = 0.0;     // beta_su2 * vh / area^2
        };
        std::vector<int> deg(n_e, 0);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo&) {
            const int* i01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* i12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* i02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (i01 && i12 && i02) {
                deg[*i01]++; deg[*i12]++; deg[*i02]++;
            }
        });
        std::vector<int> off(n_e + 1, 0);
        for (size_t i = 0; i < n_e; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<IncTri> csr(off[n_e]);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (!p01 || !p12 || !p02) return;
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double w = prm.beta_su2 * hi.vh / (area * area);
            csr[cur[*p01]++] = IncTri{*p12, *p02, 0, w};
            csr[cur[*p12]++] = IncTri{*p01, *p02, 1, w};
            csr[cur[*p02]++] = IncTri{*p01, *p12, 2, w};
        });

        for (size_t e = 0; e < n_e; ++e) {
            att_su2++;
            SU2Quat staple{{0.0, 0.0, 0.0, 0.0}};
            for (int q = off[e]; q < off[e + 1]; ++q) {
                const IncTri& it = csr[q];
                const SU2Quat& ua = e_ptrs[it.e1]->u;
                const SU2Quat& ub = e_ptrs[it.e2]->u;
                SU2Quat st;
                if (it.role == 0) st = ub.mul(ua.conj());          // (ab): U_{ac} U_{bc}^dag
                else if (it.role == 1) st = ua.conj().mul(ub);     // (bc): U_{ab}^dag U_{ac}
                else st = ua.mul(ub);                              // (ac): U_{ab} U_{bc}
                for (int m = 0; m < 4; ++m) staple.q[m] += it.w * st.q[m];
            }
            const SU2Quat u_old = e_ptrs[e]->u;
            if (prm.higgs_on) {
                const EdgeKey& ek = e_keys[e];
                const double u1_th = (prm.beta_u1 > 0.0) ? e_ptrs[e]->u1_theta : 0.0;
                const HiggsDoublet& ha = verts[ek.v[0]].higgs;
                const HiggsDoublet hp = verts[ek.v[1]].higgs.apply_ew(SU2Quat::identity(), u1_th);
                const double z0r = ha.c[0], z0i = ha.c[1], z1r = ha.c[2], z1i = ha.c[3];
                const double w0r = hp.c[0], w0i = hp.c[1], w1r = hp.c[2], w1i = hp.c[3];
                const double s0 = (z0r * w0r + z0i * w0i) + (z1r * w1r + z1i * w1i);
                const double s1 = -(z0r * w1i - z0i * w1r + z1r * w0i - z1i * w0r);
                const double s2 = (z0r * w1r + z0i * w1i) - (z1r * w0r + z1i * w0i);
                const double s3 = -(z0r * w0i - z0i * w0r - (z1r * w1i - z1i * w1r));
                const double hw = 2.0 * prm.higgs_kappa * e_ptrs[e]->fem_w;
                staple.q[0] += hw * s0;
                staple.q[1] += hw * s1;
                staple.q[2] += hw * s2;
                staple.q[3] += hw * s3;
            }
            const SU2Quat u_new = SU2Quat::random_sym_step(rng, prm.su2_step).mul(u_old);
            double dot_old = 0.0, dot_new = 0.0;
            for (int m = 0; m < 4; ++m) {
                dot_old += u_old.q[m] * staple.q[m];
                dot_new += u_new.q[m] * staple.q[m];
            }
            // S = const - dot(U, staple) => dS = -(dot_new - dot_old)
            const double dS = -(dot_new - dot_old);
            if (dS <= 0.0 || rng.next_uniform01() < std::exp(-dS)) {
                e_ptrs[e]->u = u_new;
                if (out_dS_total) *out_dS_total += dS;
                acc_su2++;
            }
        }
    }

    void sweep_u1_links(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.beta_u1 <= 0.0) return;

        const size_t n_e = edge_map.size();
        if (n_e == 0) return;
        std::vector<EdgeKey> e_keys;
        e_keys.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) {
            e_keys.push_back(ek);
        });
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        std::vector<EdgeInfo*> e_ptrs(n_e, nullptr);
        FlatHashMap<EdgeKey, int> e_idx;
        e_idx.clear(std::max<size_t>(1024, n_e * 4));
        for (size_t i = 0; i < n_e; ++i) {
            e_idx.get_or_insert(e_keys[i]) = static_cast<int>(i);
            e_ptrs[i] = edge_map.find(e_keys[i]);
        }

        struct IncTri {
            int e1 = 0, e2 = 0;
            uint8_t role = 0;
            double w = 0.0;
        };
        std::vector<int> deg(n_e, 0);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo&) {
            const int* i01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* i12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* i02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (i01 && i12 && i02) {
                deg[*i01]++; deg[*i12]++; deg[*i02]++;
            }
        });
        std::vector<int> off(n_e + 1, 0);
        for (size_t i = 0; i < n_e; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<IncTri> csr(off[n_e]);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (!p01 || !p12 || !p02) return;
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double w = prm.beta_u1 * hi.vh / (area * area);
            csr[cur[*p01]++] = IncTri{*p12, *p02, 0, w}; // e1=(bc), e2=(ac)
            csr[cur[*p12]++] = IncTri{*p01, *p02, 1, w}; // e1=(ab), e2=(ac)
            csr[cur[*p02]++] = IncTri{*p01, *p12, 2, w}; // e1=(ab), e2=(bc)
        });

        for (size_t e = 0; e < n_e; ++e) {
            att_u1++;
            double x_st = 0.0, y_st = 0.0;
            for (int q = off[e]; q < off[e + 1]; ++q) {
                const IncTri& it = csr[q];
                const double ta = e_ptrs[it.e1]->u1_theta;
                const double tb = e_ptrs[it.e2]->u1_theta;
                const double phi_st = (it.role < 2) ? (tb - ta) : (ta + tb);
                x_st += it.w * std::cos(phi_st);
                y_st += it.w * std::sin(phi_st);
            }
            const double t_old = e_ptrs[e]->u1_theta;
            const double t_new = wrap_pi(t_old + rng.next_sym(prm.u1_step));
            double a_h = 0.0, b_h = 0.0;
            if (prm.higgs_on) {
                const EdgeKey& ek = e_keys[e];
                const SU2Quat u2 = (prm.beta_su2 > 0.0) ? e_ptrs[e]->u : SU2Quat::identity();
                const HiggsDoublet& ha = verts[ek.v[0]].higgs;
                const HiggsDoublet vb = verts[ek.v[1]].higgs.apply_ew(u2, 0.0);
                const double re_hv = (ha.c[0] * vb.c[0] + ha.c[1] * vb.c[1])
                                   + (ha.c[2] * vb.c[2] + ha.c[3] * vb.c[3]);
                const double im_hv = (ha.c[0] * vb.c[1] - ha.c[1] * vb.c[0])
                                   + (ha.c[2] * vb.c[3] - ha.c[3] * vb.c[2]);
                const double hw = 2.0 * prm.higgs_kappa * e_ptrs[e]->fem_w;
                a_h = hw * re_hv;
                b_h = -hw * im_hv;
            }
            const double dot_old = (x_st * std::cos(t_old) + y_st * std::sin(t_old))
                                 + (a_h * std::cos(t_old) + b_h * std::sin(t_old));
            const double dot_new = (x_st * std::cos(t_new) + y_st * std::sin(t_new))
                                 + (a_h * std::cos(t_new) + b_h * std::sin(t_new));
            const double dS = -(dot_new - dot_old);
            if (dS <= 0.0 || rng.next_uniform01() < std::exp(-dS)) {
                e_ptrs[e]->u1_theta = t_new;
                if (out_dS_total) *out_dS_total += dS;
                acc_u1++;
            }
        }
    }

    void sweep_su3_links(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.beta_su3 <= 0.0) return;

        const size_t n_e = edge_map.size();
        if (n_e == 0) return;
        std::vector<EdgeKey> e_keys;
        e_keys.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) { e_keys.push_back(ek); });
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        std::vector<EdgeInfo*> e_ptrs(n_e, nullptr);
        FlatHashMap<EdgeKey, int> e_idx;
        e_idx.clear(std::max<size_t>(1024, n_e * 4));
        for (size_t i = 0; i < n_e; ++i) {
            e_idx.get_or_insert(e_keys[i]) = static_cast<int>(i);
            e_ptrs[i] = edge_map.find(e_keys[i]);
        }

        struct IncTri {
            int e1 = 0, e2 = 0;
            uint8_t role = 0;
            double w = 0.0; // (beta_su3 / 3) * vh / area^2
        };
        std::vector<int> deg(n_e, 0);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo&) {
            const int* i01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* i12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* i02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (i01 && i12 && i02) { deg[*i01]++; deg[*i12]++; deg[*i02]++; }
        });
        std::vector<int> off(n_e + 1, 0);
        for (size_t i = 0; i < n_e; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<IncTri> csr(off[n_e]);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (!p01 || !p12 || !p02) return;
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double w = (prm.beta_su3 / 3.0) * hi.vh / (area * area);
            csr[cur[*p01]++] = IncTri{*p12, *p02, 0, w};
            csr[cur[*p12]++] = IncTri{*p01, *p02, 1, w};
            csr[cur[*p02]++] = IncTri{*p01, *p12, 2, w};
        });

        for (size_t e = 0; e < n_e; ++e) {
            double wre[9]{}, wim[9]{};
            for (int q = off[e]; q < off[e + 1]; ++q) {
                const IncTri& it = csr[q];
                const SU3Mat& ua = e_ptrs[it.e1]->u3;
                const SU3Mat& ub = e_ptrs[it.e2]->u3;
                SU3Mat st;
                if (it.role == 0) st = ub.mul(ua.dagger());
                else if (it.role == 1) st = ua.dagger().mul(ub);
                else st = ua.mul(ub);
                for (int k = 0; k < 9; ++k) {
                    wre[k] += it.w * st.re[k];
                    wim[k] += it.w * st.im[k];
                }
            }
            SU3Mat u_cur = e_ptrs[e]->u3;
            for (int sub = 0; sub < 3; ++sub) {
                att_su3++;
                SU3Mat u_cand = SU3Mat::random_sym_step(rng, sub, prm.su3_step).mul(u_cur);
                u_cand.project_su3();
                double dot_old = 0.0, dot_new = 0.0;
                for (int k = 0; k < 9; ++k) {
                    dot_old += u_cur.re[k] * wre[k] + u_cur.im[k] * wim[k];
                    dot_new += u_cand.re[k] * wre[k] + u_cand.im[k] * wim[k];
                }
                const double dS = -(dot_new - dot_old);
                if (dS <= 0.0 || rng.next_uniform01() < std::exp(-dS)) {
                    u_cur = u_cand;
                    if (out_dS_total) *out_dS_total += dS;
                    acc_su3++;
                }
            }
            e_ptrs[e]->u3 = u_cur;
        }
    }

    // Exact Kennedy-Pendleton heat-bath + microcanonical overrelaxation for SU(2) links (+ optional EW Higgs staple).
    void sweep_su2_heatbath_or(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.beta_su2 <= 0.0) return;
        const size_t n_e = edge_map.size();
        if (n_e == 0) return;
        std::vector<EdgeKey> e_keys; e_keys.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) { e_keys.push_back(ek); });
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        std::vector<EdgeInfo*> e_ptrs(n_e, nullptr);
        FlatHashMap<EdgeKey, int> e_idx; e_idx.clear(std::max<size_t>(1024, n_e * 4));
        for (size_t i = 0; i < n_e; ++i) {
            e_idx.get_or_insert(e_keys[i]) = static_cast<int>(i);
            e_ptrs[i] = edge_map.find(e_keys[i]);
        }
        struct IncTri { int e1 = 0, e2 = 0; uint8_t role = 0; double w = 0.0; };
        std::vector<int> deg(n_e, 0);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo&) {
            const int* i01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* i12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* i02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (i01 && i12 && i02) { deg[*i01]++; deg[*i12]++; deg[*i02]++; }
        });
        std::vector<int> off(n_e + 1, 0);
        for (size_t i = 0; i < n_e; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<IncTri> csr(off[n_e]);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (!p01 || !p12 || !p02) return;
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double w = prm.beta_su2 * hi.vh / (area * area);
            csr[cur[*p01]++] = IncTri{*p12, *p02, 0, w};
            csr[cur[*p12]++] = IncTri{*p01, *p02, 1, w};
            csr[cur[*p02]++] = IncTri{*p01, *p12, 2, w};
        });

        for (size_t e = 0; e < n_e; ++e) {
            att_su2++;
            SU2Quat staple{{0.0, 0.0, 0.0, 0.0}};
            for (int q = off[e]; q < off[e + 1]; ++q) {
                const IncTri& it = csr[q];
                const SU2Quat& ua = e_ptrs[it.e1]->u;
                const SU2Quat& ub = e_ptrs[it.e2]->u;
                SU2Quat st = (it.role == 0) ? ub.mul(ua.conj()) : ((it.role == 1) ? ua.conj().mul(ub) : ua.mul(ub));
                for (int m = 0; m < 4; ++m) staple.q[m] += it.w * st.q[m];
            }
            if (prm.higgs_on) {
                const EdgeKey& ek = e_keys[e];
                const double u1_th = (prm.beta_u1 > 0.0) ? e_ptrs[e]->u1_theta : 0.0;
                const HiggsDoublet& ha = verts[ek.v[0]].higgs;
                const HiggsDoublet hp = verts[ek.v[1]].higgs.apply_ew(SU2Quat::identity(), u1_th);
                const double z0r = ha.c[0], z0i = ha.c[1], z1r = ha.c[2], z1i = ha.c[3];
                const double w0r = hp.c[0], w0i = hp.c[1], w1r = hp.c[2], w1i = hp.c[3];
                const double hw = 2.0 * prm.higgs_kappa * e_ptrs[e]->fem_w;
                staple.q[0] += hw * ((z0r * w0r + z0i * w0i) + (z1r * w1r + z1i * w1i));
                staple.q[1] += -hw * (z0r * w1i - z0i * w1r + z1r * w0i - z1i * w0r);
                staple.q[2] += hw * ((z0r * w1r + z0i * w1i) - (z1r * w0r + z1i * w0i));
                staple.q[3] += -hw * (z0r * w0i - z0i * w0r - (z1r * w1i - z1i * w1r));
            }
            const SU2Quat u_old = e_ptrs[e]->u;
            const double kap = std::sqrt(staple.q[0] * staple.q[0] + staple.q[1] * staple.q[1]
                                       + staple.q[2] * staple.q[2] + staple.q[3] * staple.q[3]);
            SU2Quat u_new;
            if (kap > 1e-12) {
                const SU2Quat v0{{staple.q[0] / kap, staple.q[1] / kap, staple.q[2] / kap, staple.q[3] / kap}};
                const SU2Quat u_hb = SU2Quat::sample_heatbath(kap, rng).mul(v0);
                u_new = v0.mul(u_hb.conj()).mul(v0); // exact microcanonical overrelaxation step
                u_new.normalize();
            } else {
                u_new = SU2Quat::random_haar(rng);
            }
            double dot_old = 0.0, dot_new = 0.0;
            for (int m = 0; m < 4; ++m) { dot_old += u_old.q[m] * staple.q[m]; dot_new += u_new.q[m] * staple.q[m]; }
            e_ptrs[e]->u = u_new;
            if (out_dS_total) *out_dS_total += -(dot_new - dot_old);
            acc_su2++;
        }
    }

    // Exact Best-Fisher von Mises heat-bath + overrelaxation for compact U(1) links.
    void sweep_u1_heatbath_or(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.beta_u1 <= 0.0) return;
        const size_t n_e = edge_map.size();
        if (n_e == 0) return;
        std::vector<EdgeKey> e_keys; e_keys.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) { e_keys.push_back(ek); });
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        std::vector<EdgeInfo*> e_ptrs(n_e, nullptr);
        FlatHashMap<EdgeKey, int> e_idx; e_idx.clear(std::max<size_t>(1024, n_e * 4));
        for (size_t i = 0; i < n_e; ++i) {
            e_idx.get_or_insert(e_keys[i]) = static_cast<int>(i);
            e_ptrs[i] = edge_map.find(e_keys[i]);
        }
        struct IncTri { int e1 = 0, e2 = 0; uint8_t role = 0; double w = 0.0; };
        std::vector<int> deg(n_e, 0);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo&) {
            const int* i01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* i12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* i02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (i01 && i12 && i02) { deg[*i01]++; deg[*i12]++; deg[*i02]++; }
        });
        std::vector<int> off(n_e + 1, 0);
        for (size_t i = 0; i < n_e; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<IncTri> csr(off[n_e]);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (!p01 || !p12 || !p02) return;
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double w = prm.beta_u1 * hi.vh / (area * area);
            csr[cur[*p01]++] = IncTri{*p12, *p02, 0, w};
            csr[cur[*p12]++] = IncTri{*p01, *p02, 1, w};
            csr[cur[*p02]++] = IncTri{*p01, *p12, 2, w};
        });

        for (size_t e = 0; e < n_e; ++e) {
            att_u1++;
            double x_st = 0.0, y_st = 0.0;
            for (int q = off[e]; q < off[e + 1]; ++q) {
                const IncTri& it = csr[q];
                const double ta = e_ptrs[it.e1]->u1_theta, tb = e_ptrs[it.e2]->u1_theta;
                const double phi_st = (it.role < 2) ? (tb - ta) : (ta + tb);
                x_st += it.w * std::cos(phi_st);
                y_st += it.w * std::sin(phi_st);
            }
            if (prm.higgs_on) {
                const EdgeKey& ek = e_keys[e];
                const SU2Quat u2 = (prm.beta_su2 > 0.0) ? e_ptrs[e]->u : SU2Quat::identity();
                const HiggsDoublet& ha = verts[ek.v[0]].higgs;
                const HiggsDoublet vb = verts[ek.v[1]].higgs.apply_ew(u2, 0.0);
                const double re_hv = (ha.c[0] * vb.c[0] + ha.c[1] * vb.c[1]) + (ha.c[2] * vb.c[2] + ha.c[3] * vb.c[3]);
                const double im_hv = (ha.c[0] * vb.c[1] - ha.c[1] * vb.c[0]) + (ha.c[2] * vb.c[3] - ha.c[3] * vb.c[2]);
                const double hw = 2.0 * prm.higgs_kappa * e_ptrs[e]->fem_w;
                x_st += hw * re_hv;
                y_st -= hw * im_hv;
            }
            const double t_old = e_ptrs[e]->u1_theta;
            const double kap = std::hypot(x_st, y_st);
            double t_new;
            if (kap > 1e-12) {
                const double mu = std::atan2(y_st, x_st);
                const double t_hb = sample_von_mises(kap, mu, rng);
                t_new = wrap_pi(2.0 * mu - t_hb);
            } else {
                t_new = rng.next_sym(PI);
            }
            const double dot_old = x_st * std::cos(t_old) + y_st * std::sin(t_old);
            const double dot_new = x_st * std::cos(t_new) + y_st * std::sin(t_new);
            e_ptrs[e]->u1_theta = t_new;
            if (out_dS_total) *out_dS_total += -(dot_new - dot_old);
            acc_u1++;
        }
    }

    // Exact Cabibbo-Marinari 3-subgroup Kennedy-Pendleton heat-bath + overrelaxation for SU(3)_c links.
    void sweep_su3_heatbath_or(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (prm.beta_su3 <= 0.0) return;
        const size_t n_e = edge_map.size();
        if (n_e == 0) return;
        std::vector<EdgeKey> e_keys; e_keys.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) { e_keys.push_back(ek); });
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        std::vector<EdgeInfo*> e_ptrs(n_e, nullptr);
        FlatHashMap<EdgeKey, int> e_idx; e_idx.clear(std::max<size_t>(1024, n_e * 4));
        for (size_t i = 0; i < n_e; ++i) {
            e_idx.get_or_insert(e_keys[i]) = static_cast<int>(i);
            e_ptrs[i] = edge_map.find(e_keys[i]);
        }
        struct IncTri { int e1 = 0, e2 = 0; uint8_t role = 0; double w = 0.0; };
        std::vector<int> deg(n_e, 0);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo&) {
            const int* i01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* i12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* i02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (i01 && i12 && i02) { deg[*i01]++; deg[*i12]++; deg[*i02]++; }
        });
        std::vector<int> off(n_e + 1, 0);
        for (size_t i = 0; i < n_e; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<IncTri> csr(off[n_e]);
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
            const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
            const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
            if (!p01 || !p12 || !p02) return;
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double w = (prm.beta_su3 / 3.0) * hi.vh / (area * area);
            csr[cur[*p01]++] = IncTri{*p12, *p02, 0, w};
            csr[cur[*p12]++] = IncTri{*p01, *p02, 1, w};
            csr[cur[*p02]++] = IncTri{*p01, *p12, 2, w};
        });

        for (size_t e = 0; e < n_e; ++e) {
            SU3Mat W{};
            std::memset(W.re, 0, sizeof(W.re));
            std::memset(W.im, 0, sizeof(W.im));
            for (int q = off[e]; q < off[e + 1]; ++q) {
                const IncTri& it = csr[q];
                const SU3Mat& ua = e_ptrs[it.e1]->u3;
                const SU3Mat& ub = e_ptrs[it.e2]->u3;
                SU3Mat st = (it.role == 0) ? ub.mul(ua.dagger()) : ((it.role == 1) ? ua.dagger().mul(ub) : ua.mul(ub));
                for (int k = 0; k < 9; ++k) { W.re[k] += it.w * st.re[k]; W.im[k] += it.w * st.im[k]; }
            }
            const SU3Mat Wdag = W.dagger();
            SU3Mat u_cur = e_ptrs[e]->u3;
            double dot_old = 0.0;
            for (int k = 0; k < 9; ++k) dot_old += u_cur.re[k] * W.re[k] + u_cur.im[k] * W.im[k];

            for (int sub = 0; sub < 3; ++sub) {
                att_su3++;
                const SU3Mat X = u_cur.mul(Wdag);
                const int i = (sub == 2) ? 1 : 0;
                const int j = (sub == 0) ? 1 : 2;
                const double k0 = X.re[i * 3 + i] + X.re[j * 3 + j];
                const double k1 = -(X.im[j * 3 + i] + X.im[i * 3 + j]);
                const double k2 = X.re[j * 3 + i] - X.re[i * 3 + j];
                const double k3 = -(X.im[i * 3 + i] - X.im[j * 3 + j]);
                const double kn = std::sqrt(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                if (kn > 1e-12) {
                    const SU2Quat qv{{k0 / kn, k1 / kn, k2 / kn, k3 / kn}};
                    const SU2Quat q_hb = SU2Quat::sample_heatbath(kn, rng).mul(qv);
                    const SU2Quat q_or = qv.mul(q_hb.conj()).mul(qv);
                    u_cur = SU3Mat::embed_su2(sub, q_or).mul(u_cur);
                } else {
                    u_cur = SU3Mat::embed_su2(sub, SU2Quat::random_haar(rng)).mul(u_cur);
                }
                u_cur.project_su3();
                acc_su3++;
            }
            double dot_new = 0.0;
            for (int k = 0; k < 9; ++k) dot_new += u_cur.re[k] * W.re[k] + u_cur.im[k] * W.im[k];
            e_ptrs[e]->u3 = u_cur;
            if (out_dS_total) *out_dS_total += -(dot_new - dot_old);
        }
    }

    void sweep_higgs(const CDTParams& prm, double* out_dS_total = nullptr) {
        if (out_dS_total) *out_dS_total = 0.0;
        if (!prm.higgs_on) return;
        const int n_v_slots = static_cast<int>(verts.size());
        struct HEdge { int nb; double w; SU2Quat u; double u1; };
        std::vector<int> deg(n_v_slots, 0);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) {
            deg[ek.v[0]]++; deg[ek.v[1]]++;
        });
        std::vector<int> off(n_v_slots + 1, 0);
        for (int i = 0; i < n_v_slots; ++i) off[i + 1] = off[i] + deg[i];
        std::vector<int> cur = off;
        std::vector<HEdge> csr(off[n_v_slots]);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
            csr[cur[ek.v[0]]++] = HEdge{ek.v[1], ei.fem_w, ei.u, ei.u1_theta};
            csr[cur[ek.v[1]]++] = HEdge{ek.v[0], ei.fem_w, ei.u.conj(), -ei.u1_theta};
        });

        for (int v : active_verts) {
            att_higgs++;
            VertexRec& vr = verts[v];
            HiggsDoublet cand = vr.higgs;
            for (int c = 0; c < 4; ++c) cand.c[c] += rng.next_sym(prm.higgs_step);
            if (cand.norm2() > 900.0) continue;

            double w_sum = 0.0;
            HiggsDoublet b_sum{};
            for (int idx = off[v]; idx < off[v + 1]; ++idx) {
                const HEdge& he = csr[idx];
                w_sum += he.w;
                const SU2Quat u2 = (prm.beta_su2 > 0.0) ? he.u : SU2Quat::identity();
                const double u1 = (prm.beta_u1 > 0.0) ? he.u1 : 0.0;
                const HiggsDoublet ut = verts[he.nb].higgs.apply_ew(u2, u1);
                for (int c = 0; c < 4; ++c) b_sum.c[c] += he.w * ut.c[c];
            }
            const double d_n2 = cand.norm2() - vr.higgs.norm2();
            const double d_in = HiggsDoublet::re_inner(cand, b_sum) - HiggsDoublet::re_inner(vr.higgs, b_sum);
            double dS = prm.higgs_kappa * (w_sum * d_n2 - 2.0 * d_in);
            dS += vr.v_dual * (higgs_pot_density(cand, prm) - higgs_pot_density(vr.higgs, prm));
            if (dS <= 0.0 || rng.next_uniform01() < std::exp(-dS)) {
                vr.higgs = cand;
                if (out_dS_total) *out_dS_total += dS;
                acc_higgs++;
            }
        }
    }

    // ---------------- Unquenched Dynamical Dirac-Kahler (0+1 cochain) HMC + Delayed-Acceptance Pachner ----------------
    // Operator A[T, U] = B^dag B + m_f^2 I_{3 N0} on C^{3 N0}, with (B psi)_e = sqrt(w_e) (U_e psi_v - psi_u) for e=(u < v).
    // Note Tr(T_a T_b) = 0.5 delta_{ab} matching SU3Mat::expm_gellmann.
    struct DKCache {
        struct HalfEdge { int nb = 0, eidx = 0; int8_t dir = 1; double w = 0.0; };
        struct EdgeRef { int u_raw = 0, v_raw = 0, du = 0, dv = 0; double w = 0.0; EdgeKey ek{}; EdgeInfo* ptr = nullptr; };
        struct TriSU3 { int e01 = 0, e12 = 0, e02 = 0; double w3 = 0.0; };
        int n0_act = 0;
        double m2 = 0.0;
        std::vector<int> v_to_dense;
        std::vector<double> diag;
        std::vector<int> off;
        std::vector<HalfEdge> csr;
        std::vector<EdgeRef> edges;
        std::vector<TriSU3> tris;

        void apply_A(const std::vector<SU3Mat>& u3_vec, const double* xr, const double* xi,
                     double* yr, double* yi) const {
            for (int du = 0; du < n0_act; ++du) {
                const double dval = diag[du];
                double y0r = dval * xr[3 * du],     y0i = dval * xi[3 * du];
                double y1r = dval * xr[3 * du + 1], y1i = dval * xi[3 * du + 1];
                double y2r = dval * xr[3 * du + 2], y2i = dval * xi[3 * du + 2];
                for (int q = off[du]; q < off[du + 1]; ++q) {
                    const HalfEdge& he = csr[q];
                    const SU3Mat& u = u3_vec[he.eidx];
                    const double* xnb_r = &xr[3 * he.nb];
                    const double* xnb_i = &xi[3 * he.nb];
                    const double w = he.w;
                    if (he.dir > 0) {
                        for (int r = 0; r < 3; ++r) {
                            double sr = 0.0, si = 0.0;
                            for (int c = 0; c < 3; ++c) {
                                sr += u.re[r * 3 + c] * xnb_r[c] - u.im[r * 3 + c] * xnb_i[c];
                                si += u.re[r * 3 + c] * xnb_i[c] + u.im[r * 3 + c] * xnb_r[c];
                            }
                            if (r == 0) { y0r -= w * sr; y0i -= w * si; }
                            else if (r == 1) { y1r -= w * sr; y1i -= w * si; }
                            else { y2r -= w * sr; y2i -= w * si; }
                        }
                    } else {
                        for (int r = 0; r < 3; ++r) {
                            double sr = 0.0, si = 0.0;
                            for (int c = 0; c < 3; ++c) {
                                // u^dag_{rc} = conj(u_{cr}) = u.re[c*3+r] - i*u.im[c*3+r]
                                sr += u.re[c * 3 + r] * xnb_r[c] + u.im[c * 3 + r] * xnb_i[c];
                                si += u.re[c * 3 + r] * xnb_i[c] - u.im[c * 3 + r] * xnb_r[c];
                            }
                            if (r == 0) { y0r -= w * sr; y0i -= w * si; }
                            else if (r == 1) { y1r -= w * sr; y1i -= w * si; }
                            else { y2r -= w * sr; y2i -= w * si; }
                        }
                    }
                }
                yr[3 * du] = y0r;     yi[3 * du] = y0i;
                yr[3 * du + 1] = y1r; yi[3 * du + 1] = y1i;
                yr[3 * du + 2] = y2r; yi[3 * du + 2] = y2i;
            }
        }

        void solve_cg(const std::vector<SU3Mat>& u3_vec, const double* br, const double* bi,
                      double* xr, double* xi, double tol, double& out_spf, int& out_iters) const {
            const int n = 3 * n0_act;
            out_spf = 0.0;
            out_iters = 0;
            if (n == 0) return;
            std::vector<double> rr(n), ri(n), zr(n), zi(n), pr(n), pi(n), apr(n), api(n);
            double b2 = 0.0;
            for (int i = 0; i < n; ++i) {
                xr[i] = 0.0; xi[i] = 0.0;
                rr[i] = br[i]; ri[i] = bi[i];
                b2 += br[i] * br[i] + bi[i] * bi[i];
            }
            if (b2 < 1e-32) return;
            const double stop_r2 = tol * tol * b2;
            double rz = 0.0;
            for (int du = 0; du < n0_act; ++du) {
                const double inv_d = 1.0 / diag[du];
                for (int c = 0; c < 3; ++c) {
                    const int i = 3 * du + c;
                    zr[i] = inv_d * rr[i];
                    zi[i] = inv_d * ri[i];
                    pr[i] = zr[i];
                    pi[i] = zi[i];
                    rz += rr[i] * zr[i] + ri[i] * zi[i];
                }
            }
            const int max_it = std::max(500, 4 * n0_act);
            for (int it = 1; it <= max_it; ++it) {
                out_iters = it;
                apply_A(u3_vec, pr.data(), pi.data(), apr.data(), api.data());
                double pap = 0.0;
                for (int i = 0; i < n; ++i) pap += pr[i] * apr[i] + pi[i] * api[i];
                if (pap <= 1e-34) break;
                const double alpha = rz / pap;
                double r2 = 0.0;
                for (int i = 0; i < n; ++i) {
                    xr[i] += alpha * pr[i];
                    xi[i] += alpha * pi[i];
                    rr[i] -= alpha * apr[i];
                    ri[i] -= alpha * api[i];
                    r2 += rr[i] * rr[i] + ri[i] * ri[i];
                }
                if (r2 <= stop_r2) break;
                double rz_new = 0.0;
                for (int du = 0; du < n0_act; ++du) {
                    const double inv_d = 1.0 / diag[du];
                    for (int c = 0; c < 3; ++c) {
                        const int i = 3 * du + c;
                        zr[i] = inv_d * rr[i];
                        zi[i] = inv_d * ri[i];
                        rz_new += rr[i] * zr[i] + ri[i] * zi[i];
                    }
                }
                const double beta = rz_new / rz;
                for (int i = 0; i < n; ++i) {
                    pr[i] = zr[i] + beta * pr[i];
                    pi[i] = zi[i] + beta * pi[i];
                }
                rz = rz_new;
            }
            double spf = 0.0;
            for (int i = 0; i < n; ++i) spf += br[i] * xr[i] + bi[i] * xi[i];
            out_spf = spf;
        }
    };

    void build_dk_cache(const CDTParams& prm, DKCache& dk, std::vector<SU3Mat>& out_u3, bool include_tris) {
        dk.n0_act = static_cast<int>(active_verts.size());
        dk.m2 = prm.fermion_mass * prm.fermion_mass;
        dk.v_to_dense.assign(verts.size(), -1);
        for (int du = 0; du < dk.n0_act; ++du) dk.v_to_dense[active_verts[du]] = du;
        dk.diag.assign(dk.n0_act, dk.m2);

        const size_t n_e = edge_map.size();
        dk.edges.clear();
        dk.edges.reserve(n_e);
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) {
            const int du = dk.v_to_dense[ek.v[0]];
            const int dv = dk.v_to_dense[ek.v[1]];
            if (du >= 0 && dv >= 0) {
                EdgeInfo* ptr = edge_map.find(ek);
                dk.edges.push_back(DKCache::EdgeRef{ek.v[0], ek.v[1], du, dv, std::abs(ptr->fem_w), ek, ptr});
            }
        });
        std::sort(dk.edges.begin(), dk.edges.end(), [](const DKCache::EdgeRef& a, const DKCache::EdgeRef& b) {
            return (a.u_raw != b.u_raw) ? (a.u_raw < b.u_raw) : (a.v_raw < b.v_raw);
        });
        out_u3.resize(dk.edges.size());
        std::vector<int> deg(dk.n0_act, 0);
        for (size_t e = 0; e < dk.edges.size(); ++e) {
            const auto& er = dk.edges[e];
            out_u3[e] = er.ptr->u3;
            dk.diag[er.du] += er.w;
            dk.diag[er.dv] += er.w;
            deg[er.du]++;
            deg[er.dv]++;
        }
        dk.off.assign(dk.n0_act + 1, 0);
        for (int i = 0; i < dk.n0_act; ++i) dk.off[i + 1] = dk.off[i] + deg[i];
        std::vector<int> cur = dk.off;
        dk.csr.resize(dk.off[dk.n0_act]);
        for (size_t e = 0; e < dk.edges.size(); ++e) {
            const auto& er = dk.edges[e];
            dk.csr[cur[er.du]++] = DKCache::HalfEdge{er.dv, static_cast<int>(e), +1, er.w};
            dk.csr[cur[er.dv]++] = DKCache::HalfEdge{er.du, static_cast<int>(e), -1, er.w};
        }
        dk.tris.clear();
        if (include_tris && prm.beta_su3 > 0.0) {
            FlatHashMap<EdgeKey, int> e_idx;
            e_idx.clear(std::max<size_t>(1024, dk.edges.size() * 4));
            for (size_t e = 0; e < dk.edges.size(); ++e) e_idx.get_or_insert(dk.edges[e].ek) = static_cast<int>(e);
            dk.tris.reserve(tri_map.size());
            tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
                const int* p01 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[1]));
                const int* p12 = e_idx.find(EdgeKey::make(hk.v[1], hk.v[2]));
                const int* p02 = e_idx.find(EdgeKey::make(hk.v[0], hk.v[2]));
                if (!p01 || !p12 || !p02) return;
                const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
                dk.tris.push_back(DKCache::TriSU3{*p01, *p12, *p02, (prm.beta_su3 / 3.0) * hi.vh / (area * area)});
            });
        }
    }

    static inline void su3_im_tr_Ta_G(const SU3Mat& g, double out_im[8]) {
        // Computes Im Tr(T^a G) for orthonormal Gell-Mann generators Tr(T^a T^b) = 0.5 delta_{ab}.
        static constexpr double inv_s3 = 0.57735026918962576451; // 1/sqrt(3)
        out_im[0] = 0.5 * (g.im[1] + g.im[3]);
        out_im[1] = 0.5 * (g.re[1] - g.re[3]);
        out_im[2] = 0.5 * (g.im[0] - g.im[4]);
        out_im[3] = 0.5 * (g.im[2] + g.im[6]);
        out_im[4] = 0.5 * (g.re[2] - g.re[6]);
        out_im[5] = 0.5 * (g.im[5] + g.im[7]);
        out_im[6] = 0.5 * (g.re[5] - g.re[7]);
        out_im[7] = 0.5 * inv_s3 * (g.im[0] + g.im[4] - 2.0 * g.im[8]);
    }

    void ensure_pf_size(const CDTParams& prm) {
        const int nf = std::clamp(prm.fermion_nf, 0, 2);
        const size_t need = 3 * verts.size();
        for (int r = 0; r < nf; ++r) {
            if (pf_re[r].size() < need) {
                pf_re[r].resize(need, 0.0);
                pf_im[r].resize(need, 0.0);
            }
        }
    }

    void refresh_pseudofermions(const CDTParams& prm) {
        const int nf = std::clamp(prm.fermion_nf, 0, 2);
        if (nf <= 0) return;
        const size_t sz = 3 * verts.size();
        constexpr double inv_sqrt2 = 0.70710678118654752440;
        const double mf = prm.fermion_mass;
        std::vector<EdgeKey> e_keys;
        e_keys.reserve(edge_map.size());
        edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo&) { e_keys.push_back(ek); });
        std::sort(e_keys.begin(), e_keys.end(), [](const EdgeKey& a, const EdgeKey& b) {
            return (a.v[0] != b.v[0]) ? (a.v[0] < b.v[0]) : (a.v[1] < b.v[1]);
        });
        for (int r = 0; r < nf; ++r) {
            pf_re[r].assign(sz, 0.0);
            pf_im[r].assign(sz, 0.0);
            for (int v : active_verts) {
                for (int c = 0; c < 3; ++c) {
                    pf_re[r][3 * v + c] = mf * inv_sqrt2 * rng.next_normal();
                    pf_im[r][3 * v + c] = mf * inv_sqrt2 * rng.next_normal();
                }
            }
            for (const EdgeKey& ek : e_keys) {
                const EdgeInfo* ei = edge_map.find(ek);
                if (!ei) continue;
                const double sqw = std::sqrt(std::abs(ei->fem_w));
                const SU3Mat& u = ei->u3;
                double e1r[3], e1i[3];
                for (int c = 0; c < 3; ++c) {
                    e1r[c] = sqw * inv_sqrt2 * rng.next_normal();
                    e1i[c] = sqw * inv_sqrt2 * rng.next_normal();
                }
                const int u_id = ek.v[0], v_id = ek.v[1];
                for (int c = 0; c < 3; ++c) {
                    pf_re[r][3 * u_id + c] -= e1r[c];
                    pf_im[r][3 * u_id + c] -= e1i[c];
                    // + (U^dag * eta1)_c = sum_a conj(U_{ac}) * eta1_a
                    double ur = 0.0, ui = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        ur += u.re[a * 3 + c] * e1r[a] + u.im[a * 3 + c] * e1i[a];
                        ui += u.re[a * 3 + c] * e1i[a] - u.im[a * 3 + c] * e1r[a];
                    }
                    pf_re[r][3 * v_id + c] += ur;
                    pf_im[r][3 * v_id + c] += ui;
                }
            }
        }
    }

    double eval_spf_from_pf(const CDTParams& prm, double* out_zm_s = nullptr, int* out_iters = nullptr) {
        const int nf = std::clamp(prm.fermion_nf, 0, 2);
        if (out_zm_s) {
            if (prm.fermion_include_zm && nf > 0) {
                const long long d_ne = static_cast<long long>(edge_map.size()) - static_cast<long long>(N0);
                *out_zm_s = -3.0 * static_cast<double>(nf) * static_cast<double>(d_ne) * std::log(prm.fermion_mass);
            } else {
                *out_zm_s = 0.0;
            }
        }
        if (out_iters) *out_iters = 0;
        if (nf <= 0) return 0.0;
        DKCache dk;
        std::vector<SU3Mat> u3_vec;
        build_dk_cache(prm, dk, u3_vec, false);
        std::vector<double> br(3 * dk.n0_act), bi(3 * dk.n0_act), xr(3 * dk.n0_act), xi(3 * dk.n0_act);
        double spf_tot = 0.0;
        int it_tot = 0;
        for (int r = 0; r < nf; ++r) {
            for (int du = 0; du < dk.n0_act; ++du) {
                const int rv = active_verts[du];
                for (int c = 0; c < 3; ++c) {
                    br[3 * du + c] = pf_re[r][3 * rv + c];
                    bi[3 * du + c] = pf_im[r][3 * rv + c];
                }
            }
            double spf_r = 0.0;
            int it_r = 0;
            dk.solve_cg(u3_vec, br.data(), bi.data(), xr.data(), xi.data(), prm.fermion_cg_tol, spf_r, it_r);
            spf_tot += spf_r;
            it_tot += it_r;
        }
        if (out_iters) *out_iters = it_tot;
        return spf_tot;
    }

    double compute_hmc_pot_and_forces(const CDTParams& prm, const DKCache& dk, const std::vector<SU3Mat>& u3_vec,
                                      const std::vector<std::vector<double>>& dense_br,
                                      const std::vector<std::vector<double>>& dense_bi,
                                      std::vector<double>* out_forces, int* out_cg_iters = nullptr) const {
        const int nf = static_cast<int>(dense_br.size());
        const size_t ne = dk.edges.size();
        std::vector<std::vector<double>> chi_r(nf), chi_i(nf);
        double pot = 0.0;
        int it_sum = 0;

        for (int r = 0; r < nf; ++r) {
            chi_r[r].resize(3 * dk.n0_act);
            chi_i[r].resize(3 * dk.n0_act);
            double spf_r = 0.0;
            int it_r = 0;
            dk.solve_cg(u3_vec, dense_br[r].data(), dense_bi[r].data(), chi_r[r].data(), chi_i[r].data(),
                        prm.fermion_cg_tol, spf_r, it_r);
            pot += spf_r;
            it_sum += it_r;
        }
        if (out_cg_iters) *out_cg_iters += it_sum;

        std::vector<SU3Mat> w_staples;
        if (out_forces) w_staples.assign(ne, SU3Mat{});
        if (out_forces) {
            for (auto& ws : w_staples) {
                std::memset(ws.re, 0, sizeof(ws.re));
                std::memset(ws.im, 0, sizeof(ws.im));
            }
        }
        for (const auto& t : dk.tris) {
            const SU3Mat& u01 = u3_vec[t.e01];
            const SU3Mat& u12 = u3_vec[t.e12];
            const SU3Mat& u02 = u3_vec[t.e02];
            const double retr = u01.mul(u12).mul(u02.dagger()).re_tr_third();
            pot += 3.0 * t.w3 * (1.0 - retr);
            if (out_forces) {
                const SU3Mat st0 = u02.mul(u12.dagger());
                const SU3Mat st1 = u01.dagger().mul(u02);
                const SU3Mat st2 = u01.mul(u12);
                for (int k = 0; k < 9; ++k) {
                    w_staples[t.e01].re[k] += t.w3 * st0.re[k]; w_staples[t.e01].im[k] += t.w3 * st0.im[k];
                    w_staples[t.e12].re[k] += t.w3 * st1.re[k]; w_staples[t.e12].im[k] += t.w3 * st1.im[k];
                    w_staples[t.e02].re[k] += t.w3 * st2.re[k]; w_staples[t.e02].im[k] += t.w3 * st2.im[k];
                }
            }
        }
        if (out_forces) {
            out_forces->assign(8 * ne, 0.0);
            for (size_t e = 0; e < ne; ++e) {
                const SU3Mat& u = u3_vec[e];
                SU3Mat g = u.mul(w_staples[e].dagger());
                const double w2 = 2.0 * dk.edges[e].w;
                const int du = dk.edges[e].du, dv = dk.edges[e].dv;
                for (int rf = 0; rf < nf; ++rf) {
                    const double* cr = chi_r[rf].data();
                    const double* ci = chi_i[rf].data();
                    double ucv_r[3], ucv_i[3];
                    for (int a = 0; a < 3; ++a) {
                        double sr = 0.0, si = 0.0;
                        for (int b = 0; b < 3; ++b) {
                            sr += u.re[a * 3 + b] * cr[3 * dv + b] - u.im[a * 3 + b] * ci[3 * dv + b];
                            si += u.re[a * 3 + b] * ci[3 * dv + b] + u.im[a * 3 + b] * cr[3 * dv + b];
                        }
                        ucv_r[a] = sr; ucv_i[a] = si;
                    }
                    for (int a = 0; a < 3; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            const double cur = cr[3 * du + b], cui = ci[3 * du + b];
                            // g -= 2 * w * (U chi_v) * (chi_u^dag)
                            g.re[a * 3 + b] -= w2 * (ucv_r[a] * cur + ucv_i[a] * cui);
                            g.im[a * 3 + b] -= w2 * (ucv_i[a] * cur - ucv_r[a] * cui);
                        }
                    }
                }
                double dS_deps[8]{};
                su3_im_tr_Ta_G(g, dS_deps);
                for (int a = 0; a < 8; ++a) (*out_forces)[8 * e + a] = -dS_deps[a];
            }
        }
        return pot;
    }

    double check_dk_hmc_force_fd(const CDTParams& prm, double eps = 1e-6) {
        DKCache dk;
        std::vector<SU3Mat> u3_vec;
        build_dk_cache(prm, dk, u3_vec, true);
        const int nf = std::clamp(prm.fermion_nf, 0, 2);
        std::vector<std::vector<double>> br(nf, std::vector<double>(3 * dk.n0_act, 0.0));
        std::vector<std::vector<double>> bi(nf, std::vector<double>(3 * dk.n0_act, 0.0));
        for (int r = 0; r < nf; ++r) {
            for (int du = 0; du < dk.n0_act; ++du) {
                const int rv = active_verts[du];
                for (int c = 0; c < 3; ++c) {
                    br[r][3 * du + c] = pf_re[r][3 * rv + c];
                    bi[r][3 * du + c] = pf_im[r][3 * rv + c];
                }
            }
        }
        std::vector<double> F;
        compute_hmc_pot_and_forces(prm, dk, u3_vec, br, bi, &F);
        double max_err = 0.0;
        const size_t n_chk = std::min<size_t>(dk.edges.size(), 12);
        for (size_t e = 0; e < n_chk; ++e) {
            const SU3Mat u0 = u3_vec[e];
            for (int a = 0; a < 8; ++a) {
                double xi_p[8]{}, xi_m[8]{};
                xi_p[a] = +eps; xi_m[a] = -eps;
                u3_vec[e] = SU3Mat::expm_gellmann(xi_p).mul(u0);
                const double sp = compute_hmc_pot_and_forces(prm, dk, u3_vec, br, bi, nullptr);
                u3_vec[e] = SU3Mat::expm_gellmann(xi_m).mul(u0);
                const double sm = compute_hmc_pot_and_forces(prm, dk, u3_vec, br, bi, nullptr);
                u3_vec[e] = u0;
                const double fd_f = -(sp - sm) / (2.0 * eps);
                max_err = std::max(max_err, std::abs(F[8 * e + a] - fd_f));
            }
        }
        return max_err;
    }

    bool sweep_su3_fermion_hmc(const CDTParams& prm, bool refresh_pf = false, bool force_accept = false,
                               double* out_dH = nullptr, double* out_rev_err = nullptr) {
        if (prm.beta_su3 <= 0.0 || edge_map.size() == 0) return true;
        if (refresh_pf) refresh_pseudofermions(prm);
        DKCache dk;
        std::vector<SU3Mat> u3_init;
        build_dk_cache(prm, dk, u3_init, true);
        const int nf = std::clamp(prm.fermion_nf, 0, 2);
        std::vector<std::vector<double>> br(nf, std::vector<double>(3 * dk.n0_act, 0.0));
        std::vector<std::vector<double>> bi(nf, std::vector<double>(3 * dk.n0_act, 0.0));
        for (int r = 0; r < nf; ++r) {
            for (int du = 0; du < dk.n0_act; ++du) {
                const int rv = active_verts[du];
                for (int c = 0; c < 3; ++c) {
                    br[r][3 * du + c] = pf_re[r][3 * rv + c];
                    bi[r][3 * du + c] = pf_im[r][3 * rv + c];
                }
            }
        }

        const size_t ne = dk.edges.size();
        std::vector<double> P(8 * ne, 0.0);
        double kin0 = 0.0;
        for (size_t i = 0; i < 8 * ne; ++i) {
            const double pv = rng.next_normal();
            P[i] = pv;
            kin0 += 0.5 * pv * pv;
        }
        const std::vector<double> P_init = P;
        std::vector<SU3Mat> u3_cur = u3_init;
        std::vector<double> F;
        int cg_iters = 0;
        const double pot0 = compute_hmc_pot_and_forces(prm, dk, u3_cur, br, bi, &F, &cg_iters);
        const double H0 = kin0 + pot0;

        // Omelyan 2MN symplectic integrator (lambda = 0.1931833275037836)
        constexpr double om_lam = 0.1931833275037836;
        const int n_st = std::max(1, prm.fermion_hmc_steps);
        const double dt = prm.fermion_hmc_tau / static_cast<double>(n_st);
        auto integrate = [&](std::vector<SU3Mat>& U, std::vector<double>& Mom, std::vector<double>& Force) {
            for (size_t i = 0; i < 8 * ne; ++i) Mom[i] += om_lam * dt * Force[i];
            for (int st = 0; st < n_st; ++st) {
                for (size_t e = 0; e < ne; ++e) {
                    double xi[8];
                    for (int a = 0; a < 8; ++a) xi[a] = 0.5 * dt * Mom[8 * e + a];
                    U[e] = SU3Mat::expm_gellmann(xi).mul(U[e]);
                }
                compute_hmc_pot_and_forces(prm, dk, U, br, bi, &Force, &cg_iters);
                for (size_t i = 0; i < 8 * ne; ++i) Mom[i] += (1.0 - 2.0 * om_lam) * dt * Force[i];
                for (size_t e = 0; e < ne; ++e) {
                    double xi[8];
                    for (int a = 0; a < 8; ++a) xi[a] = 0.5 * dt * Mom[8 * e + a];
                    U[e] = SU3Mat::expm_gellmann(xi).mul(U[e]);
                }
                compute_hmc_pot_and_forces(prm, dk, U, br, bi, &Force, &cg_iters);
                const double kick = (st == n_st - 1) ? om_lam : (2.0 * om_lam);
                for (size_t i = 0; i < 8 * ne; ++i) Mom[i] += kick * dt * Force[i];
            }
        };

        integrate(u3_cur, P, F);
        double kin1 = 0.0;
        for (size_t i = 0; i < 8 * ne; ++i) kin1 += 0.5 * P[i] * P[i];
        const double pot1 = compute_hmc_pot_and_forces(prm, dk, u3_cur, br, bi, nullptr, &cg_iters);
        const double dH = (kin1 + pot1) - H0;
        if (out_dH) *out_dH = dH;

        if (out_rev_err) {
            std::vector<SU3Mat> u_rev = u3_cur;
            std::vector<double> P_rev(8 * ne), F_rev;
            for (size_t i = 0; i < 8 * ne; ++i) P_rev[i] = -P[i];
            compute_hmc_pot_and_forces(prm, dk, u_rev, br, bi, &F_rev);
            integrate(u_rev, P_rev, F_rev);
            double r_err = 0.0;
            for (size_t e = 0; e < ne; ++e) {
                for (int k = 0; k < 9; ++k) {
                    r_err = std::max(r_err, std::abs(u_rev[e].re[k] - u3_init[e].re[k]));
                    r_err = std::max(r_err, std::abs(u_rev[e].im[k] - u3_init[e].im[k]));
                }
            }
            for (size_t i = 0; i < 8 * ne; ++i) r_err = std::max(r_err, std::abs(-P_rev[i] - P_init[i]));
            *out_rev_err = r_err;
        }

        att_hmc++;
        cnt_hmc_diag++;
        last_hmc_dH = dH;
        sum_hmc_exp_mdH += std::exp(-std::clamp(dH, -50.0, 50.0));
        sum_hmc_cg_iters += static_cast<double>(cg_iters) / static_cast<double>(std::max(1, 2 * n_st + 2));

        const bool acc = force_accept || (dH <= 0.0) || (rng.next_uniform01() < std::exp(-dH));
        if (acc) {
            acc_hmc++;
            for (size_t e = 0; e < ne; ++e) dk.edges[e].ptr->u3 = u3_cur[e];
        }
        return acc;
    }

    double measure_fermion_pbp_hutchinson(const CDTParams& prm, int n_probes = 8) {
        DKCache dk;
        std::vector<SU3Mat> u3_vec;
        build_dk_cache(prm, dk, u3_vec, false);
        if (dk.n0_act == 0) return 0.0;
        const int n = 3 * dk.n0_act;
        constexpr double inv_sqrt2 = 0.70710678118654752440;
        std::vector<double> zr(n), zi(n), xr(n), xi(n);
        double tr_sum = 0.0;
        for (int p = 0; p < n_probes; ++p) {
            for (int i = 0; i < n; ++i) {
                zr[i] = (rng.next_uniform01() < 0.5 ? -inv_sqrt2 : inv_sqrt2);
                zi[i] = (rng.next_uniform01() < 0.5 ? -inv_sqrt2 : inv_sqrt2);
            }
            double dot_r = 0.0;
            int it = 0;
            dk.solve_cg(u3_vec, zr.data(), zi.data(), xr.data(), xi.data(), prm.fermion_cg_tol, dot_r, it);
            tr_sum += dot_r;
        }
        last_ferm_pbp = prm.fermion_mass * (tr_sum / (static_cast<double>(n_probes) * static_cast<double>(n)));
        return last_ferm_pbp;
    }

    void sweep_pachner_fermion_coupled(const CDTParams& prm, std::vector<double>& scr_vpot) {
        refresh_pseudofermions(prm);
        for (int s = 0; s < std::max(1, prm.su3_sweeps); ++s) {
            sweep_su3_fermion_hmc(prm, false);
        }
        if (prm.n_fields > 0) {
            sweep_scalars(prm);
            sweep_scalar_zeromode(prm, scr_vpot);
        }
        if (prm.higgs_on) sweep_higgs(prm);
        if (prm.beta_su2 > 0.0) {
            for (int s = 0; s < prm.su2_sweeps; ++s) {
                if (prm.use_heatbath) sweep_su2_heatbath_or(prm);
                else sweep_su2_links(prm);
            }
        }
        if (prm.beta_u1 > 0.0) {
            for (int s = 0; s < prm.u1_sweeps; ++s) {
                if (prm.use_heatbath) sweep_u1_heatbath_or(prm);
                else sweep_u1_links(prm);
            }
        }

        // Refresh pseudofermions cleanly before coupled dynamical-geometry sweeps.
        refresh_pseudofermions(prm);
        double cur_zm = 0.0;
        double cur_spf = eval_spf_from_pf(prm, &cur_zm);
        const int nf = std::clamp(prm.fermion_nf, 0, 2);
        const double sigma2 = prm.fermion_mass * prm.fermion_mass
                            + 24.0 * geom.sgeom[4].fem_w[0] + 8.0 * geom.sgeom[4].fem_w[3];
        constexpr double inv_sqrt2 = 0.70710678118654752440;
        const double sig_comp = std::sqrt(sigma2) * inv_sqrt2;

        CDT4DManifold snap;
        // 1. Vertex-preserving delayed-acceptance Pachner blocks (i.i.d. self-adjoint uniform selection over {46,64,24,42,33})
        const int n_vp = std::max(0, prm.fermion_vp_blocks);
        const int blk_sz = std::max(1, prm.fermion_pachner_block);
        for (int b = 0; b < n_vp; ++b) {
            snap = *this;
            bool any_acc = false;
            for (int mstep = 0; mstep < blk_sz; ++mstep) {
                const uint32_t m = rng.next_bound(10);
                bool a = false;
                if (m < 2) a = attempt_46(prm);
                else if (m < 4) a = attempt_64(prm);
                else if (m < 6) a = attempt_24(prm);
                else if (m < 8) a = attempt_42(prm);
                else a = attempt_33(prm);
                if (a) any_acc = true;
            }
            if (!any_acc) {
                att_f_vp++;
                acc_f_vp++;
                continue;
            }
            if (nf <= 0) {
                att_f_vp++;
                acc_f_vp++;
                continue;
            }
            double new_zm = 0.0;
            const double new_spf = eval_spf_from_pf(prm, &new_zm);
            const double dS_eff = (new_spf - cur_spf) + (new_zm - cur_zm);
            if (dS_eff <= 0.0 || rng.next_uniform01() < std::exp(-dS_eff)) {
                cur_spf = new_spf;
                cur_zm = new_zm;
                att_f_vp++;
                acc_f_vp++;
            } else {
                const Xoshiro256 keep_rng = rng;
                const long long sv_a = att_f_vp + 1, sv_k = acc_f_vp;
                *this = snap;
                rng = keep_rng;
                att_f_vp = sv_a;
                acc_f_vp = sv_k;
            }
        }

        // 2. Vertex-changing (2,8)/(8,2) delayed-acceptance RJMCMC with exact constant Gaussian density cancellation
        const int n_rj = std::max(0, prm.fermion_rjmcmc_28);
        for (int rj = 0; rj < n_rj; ++rj) {
            const uint32_t mv = rng.next_bound(2);
            snap = *this;
            if (mv == 0) {
                int v_add = -1;
                if (!attempt_28(prm, false, nullptr, &v_add)) continue;
                if (nf <= 0) {
                    att_f_rj28++;
                    acc_f_rj28++;
                    continue;
                }
                ensure_pf_size(prm);
                double norm2 = 0.0;
                for (int rf = 0; rf < nf; ++rf) {
                    for (int c = 0; c < 3; ++c) {
                        const double vr = sig_comp * rng.next_normal();
                        const double vi = sig_comp * rng.next_normal();
                        pf_re[rf][3 * v_add + c] = vr;
                        pf_im[rf][3 * v_add + c] = vi;
                        norm2 += vr * vr + vi * vi;
                    }
                }
                double new_zm = 0.0;
                const double new_spf = eval_spf_from_pf(prm, &new_zm);
                const double log_a2 = 3.0 * static_cast<double>(nf) * std::log(sigma2)
                                    - (new_spf - cur_spf) - (new_zm - cur_zm) + norm2 / sigma2;
                if (log_a2 >= 0.0 || rng.next_uniform01() < std::exp(log_a2)) {
                    cur_spf = new_spf;
                    cur_zm = new_zm;
                    att_f_rj28++;
                    acc_f_rj28++;
                } else {
                    const Xoshiro256 keep_rng = rng;
                    const long long sv_a = att_f_rj28 + 1, sv_k = acc_f_rj28;
                    *this = snap;
                    rng = keep_rng;
                    att_f_rj28 = sv_a;
                    acc_f_rj28 = sv_k;
                }
            } else {
                int v_del = -1;
                if (!attempt_82(prm, nullptr, &v_del)) continue;
                if (nf <= 0) {
                    att_f_rj28++;
                    acc_f_rj28++;
                    continue;
                }
                double norm2 = 0.0;
                for (int rf = 0; rf < nf; ++rf) {
                    for (int c = 0; c < 3; ++c) {
                        const double vr = pf_re[rf][3 * v_del + c];
                        const double vi = pf_im[rf][3 * v_del + c];
                        norm2 += vr * vr + vi * vi;
                    }
                }
                double new_zm = 0.0;
                const double new_spf = eval_spf_from_pf(prm, &new_zm);
                const double log_a2 = -3.0 * static_cast<double>(nf) * std::log(sigma2)
                                    - (new_spf - cur_spf) - (new_zm - cur_zm) - norm2 / sigma2;
                if (log_a2 >= 0.0 || rng.next_uniform01() < std::exp(log_a2)) {
                    for (int rf = 0; rf < nf; ++rf) {
                        for (int c = 0; c < 3; ++c) {
                            pf_re[rf][3 * v_del + c] = 0.0;
                            pf_im[rf][3 * v_del + c] = 0.0;
                        }
                    }
                    cur_spf = new_spf;
                    cur_zm = new_zm;
                    att_f_rj28++;
                    acc_f_rj28++;
                } else {
                    const Xoshiro256 keep_rng = rng;
                    const long long sv_a = att_f_rj28 + 1, sv_k = acc_f_rj28;
                    *this = snap;
                    rng = keep_rng;
                    att_f_rj28 = sv_a;
                    acc_f_rj28 = sv_k;
                }
            }
        }
        measure_fermion_pbp_hutchinson(prm, 4);
    }

    // One full Monte Carlo sweep: N4 attempted topology Pachner moves + scalar/Higgs + SU(3)/SU(2)/U(1) gauge sweeps
    void sweep(const CDTParams& prm, std::vector<double>& scr_vpot) {
        if (prm.fermion_on) {
            sweep_pachner_fermion_coupled(prm, scr_vpot);
            return;
        }
        const int n_steps = std::max(100, N4);
        for (int step = 0; step < n_steps; ++step) {
            const uint32_t m = rng.next_bound(14);
            if (m < 2) attempt_28(prm);
            else if (m < 4) attempt_82(prm);
            else if (m < 6) attempt_46(prm);
            else if (m < 8) attempt_64(prm);
            else if (m < 10) attempt_24(prm);
            else if (m < 12) attempt_42(prm);
            else attempt_33(prm);
        }
        if (prm.n_fields > 0) {
            sweep_scalars(prm);
            sweep_scalar_zeromode(prm, scr_vpot);
        }
        if (prm.higgs_on) sweep_higgs(prm);
        if (prm.beta_su2 > 0.0) {
            for (int s = 0; s < prm.su2_sweeps; ++s) {
                if (prm.use_heatbath) sweep_su2_heatbath_or(prm);
                else sweep_su2_links(prm);
            }
        }
        if (prm.beta_u1 > 0.0) {
            for (int s = 0; s < prm.u1_sweeps; ++s) {
                if (prm.use_heatbath) sweep_u1_heatbath_or(prm);
                else sweep_u1_links(prm);
            }
        }
        if (prm.beta_su3 > 0.0) {
            for (int s = 0; s < prm.su3_sweeps; ++s) {
                if (prm.use_heatbath) sweep_su3_heatbath_or(prm);
                else sweep_su3_links(prm);
            }
        }
    }

    // ---------------- Verification & Exact Action ----------------
    bool verify_manifold() const {
        if (static_cast<int>(active_verts.size()) != N0) return false;
        if (static_cast<int>(active_all.size()) != N4) return false;
        if (N41 + N32 != N4) return false;
        if (N0 - static_cast<int>(edge_map.size()) + static_cast<int>(tri_map.size()) - (5 * N4) / 2 + N4 != 0) return false;

        int sum_sp = 0;
        for (int t = 0; t < T; ++t) {
            if (n3_sp_slice[t] < 5) return false;
            sum_sp += n3_sp_slice[t];
        }
        if (2 * sum_sp != N41) return false;
        if (static_cast<int>(active_41.size()) != N41 / 2) return false;

        for (int v : active_verts) {
            const VertexRec& vr = verts[v];
            if (!vr.alive || vr.any_simp < 0 || !simps[vr.any_simp].alive) return false;
            if (find_local_vertex(vr.any_simp, v) < 0) return false;
        }
        for (int sid : active_all) {
            const Simp4& s = simps[sid];
            if (!s.alive || s.n_lo < 1 || s.n_lo > 4) return false;
            for (int f = 0; f < 5; ++f) {
                for (int g = f + 1; g < 5; ++g) if (s.v[f] == s.v[g]) return false;
                const int nb_id = s.nb[f];
                if (nb_id < 0 || !simps[nb_id].alive || nb_id == sid) return false;
                const TetKey fk = face_key_of(s, f);
                const int rf = find_face_idx(nb_id, fk);
                if (rf < 0 || simps[nb_id].nb[rf] != sid) return false;
            }
        }
        return true;
    }

    double full_action(const CDTParams& prm) const {
        const double dev = static_cast<double>(N41 - prm.target_n41);
        double S = -(prm.kappa0 + 6.0 * prm.delta) * N0
                 + prm.kappa4 * (N41 + N32)
                 + prm.delta * (2.0 * N41 + N32)
                 + prm.eps_vol * dev * dev;
        if (prm.c2_cmc != 0.0 && T > 0) {
            for (int t = 0; t < T; ++t) {
                S += cmc_bond_energy(n3_sp_slice[t], n3_sp_slice[(t + 1) % T], prm.c2_cmc);
            }
        }
        if (prm.alpha_R2 != 0.0) {
            tri_map.for_each([&](const TriKey&, const HingeInfo& hi) {
                const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
                const double ae = area * (2.0 * PI - hi.th_sum);
                S += prm.alpha_R2 * (ae * ae) / hi.vh;
            });
        }
        if (prm.n_fields > 0) {
            edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                double d2 = 0.0;
                for (int k = 0; k < prm.n_fields; ++k) {
                    const double df = verts[ek.v[0]].phi[k] - verts[ek.v[1]].phi[k];
                    d2 += df * df;
                }
                S += 0.5 * ei.fem_w * d2;
            });
            if (has_scalar_pot(prm)) {
                for (int v : active_verts) {
                    S += verts[v].v_dual * vertex_pot_density(verts[v].phi, prm);
                }
            }
        }
        if (prm.higgs_on) {
            edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                const SU2Quat u2 = (prm.beta_su2 > 0.0) ? ei.u : SU2Quat::identity();
                const double u1 = (prm.beta_u1 > 0.0) ? ei.u1_theta : 0.0;
                const HiggsDoublet& ha = verts[ek.v[0]].higgs;
                const HiggsDoublet hb_tr = verts[ek.v[1]].higgs.apply_ew(u2, u1);
                double dh2 = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const double dc = ha.c[c] - hb_tr.c[c];
                    dh2 += dc * dc;
                }
                S += prm.higgs_kappa * ei.fem_w * dh2;
            });
            for (int v : active_verts) {
                S += verts[v].v_dual * higgs_pot_density(verts[v].higgs, prm);
            }
        }
        if (any_matter_on(prm) && prm.dewitt_measure) {
            const double half_nf = 0.5 * static_cast<double>(dewitt_dof(prm));
            for (int v : active_verts) {
                S -= half_nf * std::log(verts[v].v_dual);
            }
        }
        if (prm.beta_su2 > 0.0) {
            tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
                const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
                const EdgeInfo* e01 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[1]));
                const EdgeInfo* e12 = edge_map.find(EdgeKey::make(hk.v[1], hk.v[2]));
                const EdgeInfo* e02 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[2]));
                if (e01 && e12 && e02) {
                    const double retr = e01->u.mul(e12->u).mul(e02->u.conj()).re_tr_half();
                    S += prm.beta_su2 * (hi.vh / (area * area)) * (1.0 - retr);
                }
            });
        }
        if (prm.beta_u1 > 0.0) {
            tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
                const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
                const EdgeInfo* e01 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[1]));
                const EdgeInfo* e12 = edge_map.find(EdgeKey::make(hk.v[1], hk.v[2]));
                const EdgeInfo* e02 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[2]));
                if (e01 && e12 && e02) {
                    const double th = e01->u1_theta + e12->u1_theta - e02->u1_theta;
                    S += prm.beta_u1 * (hi.vh / (area * area)) * (1.0 - std::cos(th));
                }
            });
        }
        if (prm.beta_su3 > 0.0) {
            tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
                const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
                const EdgeInfo* e01 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[1]));
                const EdgeInfo* e12 = edge_map.find(EdgeKey::make(hk.v[1], hk.v[2]));
                const EdgeInfo* e02 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[2]));
                if (e01 && e12 && e02) {
                    const double retr = e01->u3.mul(e12->u3).mul(e02->u3.dagger()).re_tr_third();
                    S += prm.beta_su3 * (hi.vh / (area * area)) * (1.0 - retr);
                }
            });
        }
        return S;
    }

    // ---------------- Observables: CoM-Aligned Volume, Curvature, Max Order, d_S(sigma) ----------------
    std::vector<int> aligned_v3_profile(int* out_shift = nullptr) const {
        // Minimize periodic second moment sum_{d} d^2 * V3((t_c + d) % T) so blob peak is centered at T/2
        int best_tc = 0;
        double best_mom = 1e30;
        const int half = T / 2;
        for (int tc = 0; tc < T; ++tc) {
            double mom = 0.0;
            for (int d = -half; d < T - half; ++d) {
                const int idx = (tc + d + T) % T;
                mom += static_cast<double>(d * d) * static_cast<double>(n3_sp_slice[idx]);
            }
            if (mom < best_mom) {
                best_mom = mom;
                best_tc = tc;
            }
        }
        if (out_shift) *out_shift = best_tc;
        std::vector<int> out(T, 0);
        for (int i = 0; i < T; ++i) {
            const int d = i - half;
            out[i] = n3_sp_slice[(best_tc + d + T) % T];
        }
        return out;
    }

    struct Observables {
        int N0 = 0, N41 = 0, N32 = 0, N4 = 0, N1 = 0, N2 = 0;
        int max_vert_order = 0;
        double v_tot = 0.0, mean_R = 0.0, mean_R2 = 0.0, S_tot = 0.0;
        double mean_phi = 0.0, mag_phi = 0.0, plateau_frac = 0.0;
        double mean_plaq_sp = 1.0, mean_plaq_tl = 1.0;
        double u1_plaq_sp = 1.0, u1_plaq_tl = 1.0, u1_plaq_all = 1.0, u1_monopole_dens = 0.0;
        double su3_plaq_sp = 1.0, su3_plaq_tl = 1.0, su3_plaq_all = 1.0;
        double higgs_norm2 = 0.0, higgs_norm4 = 0.0, higgs_link_corr = 0.0;
        double cmc_theta2_mean = 0.0;
        std::vector<int> v3_raw, v3_aligned;
    };

    double u1_wrapped_plaq(int a, int b, int c) const {
        // Canonical orientation for ascending vertex triple (a < b < c)
        if (a > b) std::swap(a, b);
        if (b > c) std::swap(b, c);
        if (a > b) std::swap(a, b);
        const EdgeInfo* e01 = edge_map.find(EdgeKey{a, b});
        const EdgeInfo* e12 = edge_map.find(EdgeKey{b, c});
        const EdgeInfo* e02 = edge_map.find(EdgeKey{a, c});
        const double t01 = e01 ? e01->u1_theta : 0.0;
        const double t12 = e12 ? e12->u1_theta : 0.0;
        const double t02 = e02 ? e02->u1_theta : 0.0;
        return wrap_pi(t01 + t12 - t02);
    }

    Observables measure_observables(const CDTParams& prm) const {
        Observables ob{};
        ob.N0 = N0; ob.N41 = N41; ob.N32 = N32; ob.N4 = N4;
        ob.N1 = static_cast<int>(edge_map.size());
        ob.N2 = static_cast<int>(tri_map.size());
        ob.v_tot = static_cast<double>(N41) * geom.sgeom[4].v4 + static_cast<double>(N32) * geom.sgeom[3].v4;
        ob.v3_raw = n3_sp_slice;
        ob.v3_aligned = aligned_v3_profile();
        ob.S_tot = full_action(prm);

        double int_R = 0.0, int_R2 = 0.0;
        double sp_sum = 0.0, tl_sum = 0.0;
        double u1_sp_sum = 0.0, u1_tl_sum = 0.0;
        double su3_sp_sum = 0.0, su3_tl_sum = 0.0;
        long long n_sp_t = 0, n_tl_t = 0;
        tri_map.for_each([&](const TriKey& hk, const HingeInfo& hi) {
            const double area = hi.is_sp ? geom.area_sp : geom.area_tl;
            const double ae = area * (2.0 * PI - hi.th_sum);
            int_R += 2.0 * ae;
            int_R2 += 4.0 * (ae * ae) / hi.vh;
            if (any_gauge_on(prm)) {
                const EdgeInfo* e01 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[1]));
                const EdgeInfo* e12 = edge_map.find(EdgeKey::make(hk.v[1], hk.v[2]));
                const EdgeInfo* e02 = edge_map.find(EdgeKey::make(hk.v[0], hk.v[2]));
                if (e01 && e12 && e02) {
                    if (prm.beta_su2 > 0.0) {
                        const double p = e01->u.mul(e12->u).mul(e02->u.conj()).re_tr_half();
                        if (hi.is_sp) sp_sum += p;
                        else tl_sum += p;
                    }
                    if (prm.beta_u1 > 0.0) {
                        const double c = std::cos(e01->u1_theta + e12->u1_theta - e02->u1_theta);
                        if (hi.is_sp) u1_sp_sum += c;
                        else u1_tl_sum += c;
                    }
                    if (prm.beta_su3 > 0.0) {
                        const double p3 = e01->u3.mul(e12->u3).mul(e02->u3.dagger()).re_tr_third();
                        if (hi.is_sp) su3_sp_sum += p3;
                        else su3_tl_sum += p3;
                    }
                    if (hi.is_sp) n_sp_t++;
                    else n_tl_t++;
                }
            }
        });
        ob.mean_R = int_R / ob.v_tot;
        ob.mean_R2 = int_R2 / ob.v_tot;
        if (prm.beta_su2 > 0.0) {
            ob.mean_plaq_sp = (n_sp_t > 0) ? (sp_sum / static_cast<double>(n_sp_t)) : 1.0;
            ob.mean_plaq_tl = (n_tl_t > 0) ? (tl_sum / static_cast<double>(n_tl_t)) : 1.0;
        }
        if (prm.beta_su3 > 0.0) {
            const long long n_all_t = n_sp_t + n_tl_t;
            ob.su3_plaq_sp = (n_sp_t > 0) ? (su3_sp_sum / static_cast<double>(n_sp_t)) : 1.0;
            ob.su3_plaq_tl = (n_tl_t > 0) ? (su3_tl_sum / static_cast<double>(n_tl_t)) : 1.0;
            ob.su3_plaq_all = (n_all_t > 0) ? ((su3_sp_sum + su3_tl_sum) / static_cast<double>(n_all_t)) : 1.0;
        }
        if (prm.beta_u1 > 0.0) {
            const long long n_all_t = n_sp_t + n_tl_t;
            ob.u1_plaq_sp = (n_sp_t > 0) ? (u1_sp_sum / static_cast<double>(n_sp_t)) : 1.0;
            ob.u1_plaq_tl = (n_tl_t > 0) ? (u1_tl_sum / static_cast<double>(n_tl_t)) : 1.0;
            ob.u1_plaq_all = (n_all_t > 0) ? ((u1_sp_sum + u1_tl_sum) / static_cast<double>(n_all_t)) : 1.0;

            long long mon_abs_sum = 0, tet_cnt = 0;
            for (int sid : active_all) {
                const Simp4& s = simps[sid];
                for (int f = 0; f < 5; ++f) {
                    if (sid >= s.nb[f]) continue; // visit each interior tetrahedron exactly once
                    const TetKey fk = face_key_of(s, f);
                    const double phi = u1_wrapped_plaq(fk.v[1], fk.v[2], fk.v[3])
                                     - u1_wrapped_plaq(fk.v[0], fk.v[2], fk.v[3])
                                     + u1_wrapped_plaq(fk.v[0], fk.v[1], fk.v[3])
                                     - u1_wrapped_plaq(fk.v[0], fk.v[1], fk.v[2]);
                    const long long mf = std::llround(phi / (2.0 * PI));
                    mon_abs_sum += (mf >= 0) ? mf : -mf;
                    tet_cnt++;
                }
            }
            ob.u1_monopole_dens = (tet_cnt > 0) ? (static_cast<double>(mon_abs_sum) / static_cast<double>(tet_cnt)) : 0.0;
        }

        int max_ord = 0;
        for (int sid : active_all) (void)sid;
        // Compute max vertex 4-simplex coordination cleanly via verts[v].v_dual or exact vertex degree on active_all
        std::vector<int> v_ord(verts.size(), 0);
        for (int sid : active_all) {
            for (int m = 0; m < 5; ++m) v_ord[simps[sid].v[m]]++;
        }
        for (int v : active_verts) max_ord = std::max(max_ord, v_ord[v]);
        ob.max_vert_order = max_ord;

        if (prm.n_fields > 0) {
            double sp = 0.0, plat = 0.0;
            double bar_k[15]{};
            for (int v : active_verts) {
                const double* p = verts[v].phi;
                const double nm = phi_norm_of(p, prm.n_fields);
                sp += nm;
                if (nm > 2.5) plat += 1.0;
                for (int k = 0; k < prm.n_fields; ++k) bar_k[k] += p[k];
            }
            ob.mean_phi = sp / N0;
            ob.plateau_frac = plat / N0;
            double b2 = 0.0;
            for (int k = 0; k < prm.n_fields; ++k) {
                const double mk = bar_k[k] / N0;
                b2 += mk * mk;
            }
            ob.mag_phi = std::sqrt(b2);
        }
        if (prm.higgs_on) {
            double h2_s = 0.0, h4_s = 0.0, corr_s = 0.0;
            for (int v : active_verts) {
                const double h2 = verts[v].higgs.norm2();
                h2_s += h2;
                h4_s += h2 * h2;
            }
            ob.higgs_norm2 = (N0 > 0) ? (h2_s / N0) : 0.0;
            ob.higgs_norm4 = (N0 > 0) ? (h4_s / N0) : 0.0;
            edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                const SU2Quat u2 = (prm.beta_su2 > 0.0) ? ei.u : SU2Quat::identity();
                const double u1 = (prm.beta_u1 > 0.0) ? ei.u1_theta : 0.0;
                corr_s += HiggsDoublet::re_inner(verts[ek.v[0]].higgs, verts[ek.v[1]].higgs.apply_ew(u2, u1));
            });
            ob.higgs_link_corr = (ob.N1 > 0) ? (corr_s / ob.N1) : 0.0;
        }
        if (T > 0) {
            double t2_s = 0.0;
            for (int t = 0; t < T; ++t) {
                const double a0 = static_cast<double>(n3_sp_slice[t]);
                const double a1 = static_cast<double>(n3_sp_slice[(t + 1) % T]);
                const double avg = 0.5 * (a0 + a1);
                if (avg > 0.0) {
                    const double th = (a1 - a0) / avg;
                    t2_s += th * th;
                }
            }
            ob.cmc_theta2_mean = t2_s / static_cast<double>(T);
        }
        return ob;
    }

    // Lazy dual-graph diffusion spectral dimension: 8-origin batched SIMD-friendly gather kernel + optional CUDA FP64 offload + sparse reference
    std::vector<double> measure_return_prob_batched_on_cpu(int sigma_max, const std::vector<int>& origins) const {
        std::vector<double> pret(sigma_max + 1, 0.0);
        if (active_all.empty() || origins.empty()) return pret;
        const int sz = static_cast<int>(simps.size());
        const int K = static_cast<int>(origins.size());
        struct alignas(32) Prob8 { double p[8]{}; };
        std::vector<Prob8> p0(sz), p1(sz);
        for (int base = 0; base < K; base += 8) {
            const int cnt = std::min(8, K - base);
            for (int u : active_all) p0[u] = Prob8{};
            for (int j = 0; j < cnt; ++j) p0[origins[base + j]].p[j] = 1.0;
            pret[0] += static_cast<double>(cnt) / static_cast<double>(K);
            for (int sig = 1; sig <= sigma_max; ++sig) {
                for (int u : active_all) {
                    const Simp4& s = simps[u];
                    const Prob8& c = p0[u];
                    const Prob8& a0 = p0[s.nb[0]];
                    const Prob8& a1 = p0[s.nb[1]];
                    const Prob8& a2 = p0[s.nb[2]];
                    const Prob8& a3 = p0[s.nb[3]];
                    const Prob8& a4 = p0[s.nb[4]];
                    Prob8& out = p1[u];
                    for (int j = 0; j < 8; ++j) {
                        out.p[j] = 0.5 * c.p[j] + 0.1 * (a0.p[j] + a1.p[j] + a2.p[j] + a3.p[j] + a4.p[j]);
                    }
                }
                p0.swap(p1);
                double sum_sig = 0.0;
                for (int j = 0; j < cnt; ++j) sum_sig += p0[origins[base + j]].p[j];
                pret[sig] += sum_sig / static_cast<double>(K);
            }
        }
        return pret;
    }

    std::vector<double> measure_return_prob_batched_on(int sigma_max, const std::vector<int>& origins, bool allow_gpu = true) const {
#if defined(CDT4D_CUDA) || defined(CDT4D_METAL)
        if (allow_gpu && static_cast<int>(active_all.size()) >= 64 && !origins.empty() && sigma_max > 0) {
            const int n4 = static_cast<int>(active_all.size());
            const int sz = static_cast<int>(simps.size());
            std::vector<int32_t> old_to_new(sz, -1);
            for (int i = 0; i < n4; ++i) {
                old_to_new[active_all[i]] = i;
            }
            std::vector<int32_t> nb5(static_cast<size_t>(n4) * 5ULL);
            bool valid_compact = true;
            for (int i = 0; i < n4; ++i) {
                const Simp4& s = simps[active_all[i]];
                const size_t off = static_cast<size_t>(i) * 5ULL;
                for (int f = 0; f < 5; ++f) {
                    const int nb_raw = s.nb[f];
                    const int32_t mapped = (nb_raw >= 0 && nb_raw < sz) ? old_to_new[nb_raw] : -1;
                    if (mapped < 0) {
                        valid_compact = false;
                        break;
                    }
                    nb5[off + f] = mapped;
                }
                if (!valid_compact) break;
            }
            std::vector<int32_t> orig_compact(origins.size());
            if (valid_compact) {
                for (size_t k = 0; k < origins.size(); ++k) {
                    const int o = origins[k];
                    const int32_t mapped = (o >= 0 && o < sz) ? old_to_new[o] : -1;
                    if (mapped < 0) {
                        valid_compact = false;
                        break;
                    }
                    orig_compact[k] = mapped;
                }
            }
            if (valid_compact) {
                std::vector<double> pret(sigma_max + 1, 0.0);
                bool ok = false;
#ifdef CDT4D_CUDA
                ok = cdt4d_cuda_return_prob(
                    n4, nb5.data(), sigma_max, orig_compact.data(),
                    static_cast<int>(orig_compact.size()), pret.data());
#elif defined(CDT4D_METAL)
                ok = cdt4d_metal_return_prob(
                    n4, nb5.data(), sigma_max, orig_compact.data(),
                    static_cast<int>(orig_compact.size()), pret.data());
#endif
                if (ok) {
                    return pret;
                }
            }
        }
#else
        (void)allow_gpu;
#endif
        return measure_return_prob_batched_on_cpu(sigma_max, origins);
    }

    std::vector<double> measure_return_prob_sparse_ref(int sigma_max, const std::vector<int>& origins) const {
        std::vector<double> pret(sigma_max + 1, 0.0);
        if (active_all.empty() || origins.empty()) return pret;
        const int sz = static_cast<int>(simps.size());
        const int K = static_cast<int>(origins.size());
        std::vector<double> p0(sz, 0.0), p1(sz, 0.0);
        std::vector<int> touched, next_t;
        for (int ori = 0; ori < K; ++ori) {
            const int s0 = origins[ori];
            p0[s0] = 1.0;
            touched.clear();
            touched.push_back(s0);
            pret[0] += 1.0 / K;
            for (int sig = 1; sig <= sigma_max; ++sig) {
                next_t.clear();
                for (int u : touched) {
                    const double stay = 0.5 * p0[u];
                    if (p1[u] == 0.0) next_t.push_back(u);
                    p1[u] += stay;
                    const double share = 0.1 * p0[u];
                    for (int f = 0; f < 5; ++f) {
                        const int w = simps[u].nb[f];
                        if (p1[w] == 0.0) next_t.push_back(w);
                        p1[w] += share;
                    }
                    p0[u] = 0.0;
                }
                touched.swap(next_t);
                pret[sig] += p1[s0] / K;
                for (int w : touched) {
                    p0[w] = p1[w];
                    p1[w] = 0.0;
                }
            }
            for (int w : touched) p0[w] = 0.0;
        }
        return pret;
    }

    std::vector<double> measure_return_prob(int sigma_max = 60, int n_origins = 24, bool allow_gpu = true) {
        if (active_all.empty()) return std::vector<double>(sigma_max + 1, 0.0);
        const int K = std::min(n_origins, N4);
        std::vector<int> origins(K);
        for (int i = 0; i < K; ++i) {
            origins[i] = active_all[rng.next_bound(static_cast<uint32_t>(active_all.size()))];
        }
        return measure_return_prob_batched_on(sigma_max, origins, allow_gpu);
    }

    // Level 2B: Klitgaard-Loll (2018) Quantum Ricci Curvature on dual 4-simplex graph.
    // Generic BFS helper on any adjacency CSR/fixed-degree graph: computes mean normalized sphere distance
    // d_bar(S_p^delta, S_{p'}^delta) / delta for delta in [1..delta_max].
    static void compute_quantum_ricci_on_graph(int n_nodes, const std::vector<int>& row_off,
                                               const std::vector<int>& adj, int delta_max,
                                               int n_pairs, int max_sphere_sample, int n_threads,
                                               uint64_t seed,
                                               std::vector<double>& out_ratio_mean,
                                               std::vector<double>& out_ratio_se) {
        out_ratio_mean.assign(delta_max + 1, 0.0);
        out_ratio_se.assign(delta_max + 1, 0.0);
        if (n_nodes <= 0 || n_pairs <= 0 || delta_max <= 0) return;

        std::vector<std::vector<double>> per_pair(n_pairs, std::vector<double>(delta_max + 1, -1.0));
        const int nw = std::max(1, std::min(n_threads, n_pairs));
        std::vector<std::thread> pool;
        for (int w = 0; w < nw; ++w) {
            pool.emplace_back([&, w]() {
                std::vector<int> dist(n_nodes, -1), dist2(n_nodes, -1), queue;
                queue.reserve(n_nodes);
                std::vector<std::vector<int>> shells(delta_max + 1);
                std::vector<int> sp2;
                std::vector<int> touched;
                touched.reserve(4096);
                Xoshiro256 lrng;
                lrng.seed(seed + static_cast<uint64_t>(w) * 0x9E3779B97F4A7C15ULL);

                for (int pi = w; pi < n_pairs; pi += nw) {
                    lrng.seed(seed + static_cast<uint64_t>(pi + 1) * 0xBF58476D1CE4E5B9ULL);
                    const int p0 = static_cast<int>(lrng.next_bound(static_cast<uint32_t>(n_nodes)));

                    // Bounded BFS from p0 up to delta_max to collect S_{p0}^delta
                    for (int d = 0; d <= delta_max; ++d) shells[d].clear();
                    queue.clear();
                    dist[p0] = 0;
                    queue.push_back(p0);
                    touched.clear();
                    touched.push_back(p0);
                    for (size_t head = 0; head < queue.size(); ++head) {
                        const int u = queue[head];
                        const int du = dist[u];
                        if (du >= delta_max) continue;
                        for (int idx = row_off[u]; idx < row_off[u + 1]; ++idx) {
                            const int v = adj[idx];
                            if (dist[v] < 0) {
                                dist[v] = du + 1;
                                shells[du + 1].push_back(v);
                                queue.push_back(v);
                                touched.push_back(v);
                            }
                        }
                    }
                    for (int tnode : touched) dist[tnode] = -1;

                    for (int delta = 1; delta <= delta_max; ++delta) {
                        const auto& s1 = shells[delta];
                        if (s1.empty()) continue;
                        const int p_prime = s1[lrng.next_bound(static_cast<uint32_t>(s1.size()))];

                        // Bounded BFS from p_prime up to delta -> collect S_{p'}^delta
                        sp2.clear();
                        queue.clear();
                        dist[p_prime] = 0;
                        queue.push_back(p_prime);
                        touched.clear();
                        touched.push_back(p_prime);
                        for (size_t head = 0; head < queue.size(); ++head) {
                            const int u = queue[head];
                            const int du = dist[u];
                            if (du >= delta) continue;
                            for (int idx = row_off[u]; idx < row_off[u + 1]; ++idx) {
                                const int v = adj[idx];
                                if (dist[v] < 0) {
                                    dist[v] = du + 1;
                                    if (du + 1 == delta) sp2.push_back(v);
                                    queue.push_back(v);
                                    touched.push_back(v);
                                }
                            }
                        }
                        for (int tnode : touched) dist[tnode] = -1;
                        if (sp2.empty()) continue;

                        const int m1 = std::min(max_sphere_sample, static_cast<int>(s1.size()));
                        double dist_sum = 0.0;
                        long long pair_cnt = 0;
                        const int max_bfs = 3 * delta + 1;
                        for (int i = 0; i < m1; ++i) {
                            const int sx = (m1 == static_cast<int>(s1.size()))
                                         ? s1[i]
                                         : s1[lrng.next_bound(static_cast<uint32_t>(s1.size()))];
                            queue.clear();
                            dist2[sx] = 0;
                            queue.push_back(sx);
                            touched.clear();
                            touched.push_back(sx);
                            for (size_t head = 0; head < queue.size(); ++head) {
                                const int u = queue[head];
                                const int du = dist2[u];
                                if (du >= max_bfs) continue;
                                for (int idx = row_off[u]; idx < row_off[u + 1]; ++idx) {
                                    const int v = adj[idx];
                                    if (dist2[v] < 0) {
                                        dist2[v] = du + 1;
                                        queue.push_back(v);
                                        touched.push_back(v);
                                    }
                                }
                            }
                            for (int y : sp2) {
                                const int dxy = dist2[y];
                                if (dxy >= 0) {
                                    dist_sum += static_cast<double>(dxy);
                                    pair_cnt++;
                                }
                            }
                            for (int tnode : touched) dist2[tnode] = -1;
                        }
                        if (pair_cnt > 0) {
                            per_pair[pi][delta] = (dist_sum / static_cast<double>(pair_cnt)) / static_cast<double>(delta);
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        for (int delta = 1; delta <= delta_max; ++delta) {
            std::vector<double> vals;
            vals.reserve(n_pairs);
            for (int pi = 0; pi < n_pairs; ++pi) {
                if (per_pair[pi][delta] >= 0.0) vals.push_back(per_pair[pi][delta]);
            }
            if (vals.empty()) continue;
            double m = 0.0;
            for (double v : vals) m += v;
            m /= static_cast<double>(vals.size());
            out_ratio_mean[delta] = m;
            if (vals.size() >= 2) {
                double ss = 0.0;
                for (double v : vals) ss += (v - m) * (v - m);
                out_ratio_se[delta] = std::sqrt(ss / (static_cast<double>(vals.size()) * (vals.size() - 1)));
            }
        }
    }

    void measure_quantum_ricci(int delta_max, int n_pairs, int n_threads,
                               std::vector<double>& out_mean, std::vector<double>& out_se,
                               uint64_t seed = 20261206ULL) const {
        if (active_all.empty()) {
            out_mean.assign(delta_max + 1, 0.0);
            out_se.assign(delta_max + 1, 0.0);
            return;
        }
        const int sz = static_cast<int>(simps.size());
        std::vector<int> old_to_new(sz, -1);
        const int n4 = static_cast<int>(active_all.size());
        for (int i = 0; i < n4; ++i) old_to_new[active_all[i]] = i;
        std::vector<int> row_off(n4 + 1, 0), adj(n4 * 5, 0);
        for (int i = 0; i < n4; ++i) {
            row_off[i] = i * 5;
            const Simp4& s = simps[active_all[i]];
            for (int f = 0; f < 5; ++f) adj[i * 5 + f] = old_to_new[s.nb[f]];
        }
        row_off[n4] = n4 * 5;
        compute_quantum_ricci_on_graph(n4, row_off, adj, delta_max, n_pairs, 128, n_threads, seed, out_mean, out_se);
    }

    // Recompute edge_map, tri_map, tet_map, v_dual, v_pot, active lists from active simps & verts (used on checkpoint load)
    void rebuild_all_caches_after_load(const CDTParams& prm, bool preserve_order = false) {
        geom.init(prm.alpha_E);
        if (!preserve_order) {
            active_verts.clear();
            free_verts.clear();
        }
        N0 = 0;
        if (preserve_order) {
            for (auto& vr : verts) { vr.active_pos = -1; vr.v_dual = 0.0; vr.v_pot = 0.0; }
            for (int idx = 0; idx < static_cast<int>(active_verts.size()); ++idx) {
                const int v = active_verts[idx];
                verts[v].active_pos = idx;
                verts[v].v_pot = has_scalar_pot(prm)
                               ? vertex_pot_density(verts[v].phi, prm)
                               : 0.0;
                N0++;
            }
        } else {
            for (int v = 0; v < static_cast<int>(verts.size()); ++v) {
                if (verts[v].alive) {
                    verts[v].active_pos = static_cast<int>(active_verts.size());
                    verts[v].v_dual = 0.0;
                    verts[v].v_pot = has_scalar_pot(prm)
                                   ? vertex_pot_density(verts[v].phi, prm)
                                   : 0.0;
                    active_verts.push_back(v);
                    N0++;
                } else {
                    verts[v].active_pos = -1;
                    free_verts.push_back(v);
                }
            }
            active_all.clear();
            active_41.clear();
            free_simps.clear();
        }
        n3_sp_slice.assign(T, 0);
        N41 = N32 = N4 = 0;
        edge_map.clear(std::max<size_t>(2048, verts.size() * 8));
        tri_map.clear(std::max<size_t>(4096, simps.size() * 4));
        tet_map.clear(std::max<size_t>(4096, simps.size() * 4));

        if (preserve_order) {
            for (auto& s : simps) { s.pos_all = -1; s.pos_41 = -1; }
            for (int idx = 0; idx < static_cast<int>(active_all.size()); ++idx) simps[active_all[idx]].pos_all = idx;
            for (int idx = 0; idx < static_cast<int>(active_41.size()); ++idx) simps[active_41[idx]].pos_41 = idx;
            for (int sid : active_all) {
                Simp4& s = simps[sid];
                if (s.n_lo == 4) n3_sp_slice[s.slab]++;
                if (s.n_lo == 4 || s.n_lo == 1) N41++; else N32++;
                N4++;
                const SimplexGeomData& gd = geom.sgeom[s.n_lo];
                for (int m = 0; m < 5; ++m) verts[s.v[m]].v_dual += 0.2 * gd.v4;
                for (int f = 0; f < 5; ++f) tet_map.get_or_insert(face_key_of(s, f)) += 1;
                for (int p = 0; p < 10; ++p) {
                    const EdgeKey ek = EdgeKey::make(s.v[PAIR_A[p]], s.v[PAIR_B[p]]);
                    EdgeInfo& ei = edge_map.get_or_insert(ek);
                    ei.count += 1; ei.fem_w += gd.fem_w[p];
                    const TriKey hk = hinge_key_of(s, p);
                    HingeInfo& hi = tri_map.get_or_insert(hk);
                    if (hi.count == 0) {
                        hi.is_sp = (verts[hk.v[0]].slice == verts[hk.v[1]].slice && verts[hk.v[1]].slice == verts[hk.v[2]].slice);
                    }
                    hi.count += 1; hi.th_sum += gd.theta[p]; hi.vh += 0.1 * gd.v4;
                }
            }
            return;
        }

        for (int sid = 0; sid < static_cast<int>(simps.size()); ++sid) {
            Simp4& s = simps[sid];
            if (!s.alive) {
                s.pos_all = -1; s.pos_41 = -1;
                free_simps.push_back(sid);
                continue;
            }
            s.pos_all = static_cast<int>(active_all.size());
            active_all.push_back(sid);
            if (s.n_lo == 4) {
                s.pos_41 = static_cast<int>(active_41.size());
                active_41.push_back(sid);
                n3_sp_slice[s.slab]++;
            } else {
                s.pos_41 = -1;
            }
            if (s.n_lo == 4 || s.n_lo == 1) N41++; else N32++;
            N4++;
            for (int m = 0; m < 5; ++m) verts[s.v[m]].any_simp = sid;
            const SimplexGeomData& gd = geom.sgeom[s.n_lo];
            for (int m = 0; m < 5; ++m) verts[s.v[m]].v_dual += 0.2 * gd.v4;
            for (int f = 0; f < 5; ++f) tet_map.get_or_insert(face_key_of(s, f)) += 1;
            for (int p = 0; p < 10; ++p) {
                const EdgeKey ek = EdgeKey::make(s.v[PAIR_A[p]], s.v[PAIR_B[p]]);
                EdgeInfo& ei = edge_map.get_or_insert(ek);
                ei.count += 1; ei.fem_w += gd.fem_w[p];
                const TriKey hk = hinge_key_of(s, p);
                HingeInfo& hi = tri_map.get_or_insert(hk);
                if (hi.count == 0) {
                    hi.is_sp = (verts[hk.v[0]].slice == verts[hk.v[1]].slice && verts[hk.v[1]].slice == verts[hk.v[2]].slice);
                }
                hi.count += 1; hi.th_sum += gd.theta[p]; hi.vh += 0.1 * gd.v4;
            }
        }
    }
};

// ---------------- Binary Checkpoint & Atomic Telemetry Helpers ----------------
inline void write_file_atomic(const fs::path& p, const std::string& content) {
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
}

template <typename T>
inline void write_vec_json(std::ostringstream& os, const std::vector<T>& v, size_t start = 0) {
    os << "[";
    for (size_t i = start; i < v.size(); ++i) {
        if (i > start) os << ",";
        os << v[i];
    }
    os << "]";
}

struct CdtCkptHeader {
    char magic[8] = {'C','D','T','4','D','0','2','\0'};
    int32_t current_sweep = 0, meas_blocks = 0, snap_count = 0;
    int32_t T = 0, replicas = 0, n_fields = 0;
    double kappa4 = 0.0;
};

template <typename Vec>
inline void write_vec_bin(std::ofstream& ofs, const Vec& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) ofs.write(reinterpret_cast<const char*>(v.data()), sizeof(typename Vec::value_type) * n);
}

template <typename Vec>
inline void read_vec_bin(std::ifstream& ifs, Vec& v) {
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    v.resize(n);
    if (n > 0) ifs.read(reinterpret_cast<char*>(v.data()), sizeof(typename Vec::value_type) * n);
}

inline bool inspect_cdt_ckpt_header(const fs::path& path, CdtCkptHeader& out_hdr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read(reinterpret_cast<char*>(&out_hdr), sizeof(out_hdr));
    if (!ifs.good()) return false;
    return (std::memcmp(out_hdr.magic, "CDT4D02", 8) == 0
         || std::memcmp(out_hdr.magic, "CDT4D03", 8) == 0
         || std::memcmp(out_hdr.magic, "CDT4D04", 8) == 0
         || std::memcmp(out_hdr.magic, "CDT4D05", 8) == 0);
}

inline bool save_cdt_checkpoint(const fs::path& path, int cur_sw, int mblk, int scnt,
                                const CDTParams& prm, const std::vector<CDT4DManifold>& reps,
                                const std::vector<double>& pret_sum, int pret_cnt,
                                const std::vector<double>& v3_al_sum) {
    fs::path tmp = path; tmp += ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    CdtCkptHeader hdr;
    const bool has_su2 = (prm.beta_su2 > 0.0);
    const bool has_u1 = (prm.beta_u1 > 0.0);
    const bool has_su3 = (prm.beta_su3 > 0.0);
    const bool is_v5 = has_su3 || prm.higgs_on;
    if (is_v5) {
        static constexpr char m5[8] = {'C','D','T','4','D','0','5','\0'};
        std::memcpy(hdr.magic, m5, 8);
    } else if (has_u1) {
        static constexpr char m4[8] = {'C','D','T','4','D','0','4','\0'};
        std::memcpy(hdr.magic, m4, 8);
    } else if (has_su2) {
        static constexpr char m3[8] = {'C','D','T','4','D','0','3','\0'};
        std::memcpy(hdr.magic, m3, 8);
    }
    hdr.current_sweep = cur_sw; hdr.meas_blocks = mblk; hdr.snap_count = scnt;
    hdr.T = prm.slices; hdr.replicas = static_cast<int32_t>(reps.size());
    hdr.n_fields = prm.n_fields; hdr.kappa4 = prm.kappa4;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    const uint32_t v5_flags = (has_su2 ? 1u : 0u) | (has_u1 ? 2u : 0u) | (has_su3 ? 4u : 0u)
                            | (prm.higgs_on ? 8u : 0u);
    if (is_v5) ofs.write(reinterpret_cast<const char*>(&v5_flags), sizeof(v5_flags));
    ofs.write(reinterpret_cast<const char*>(&pret_cnt), sizeof(pret_cnt));
    uint32_t psz = static_cast<uint32_t>(pret_sum.size());
    ofs.write(reinterpret_cast<const char*>(&psz), sizeof(psz));
    ofs.write(reinterpret_cast<const char*>(pret_sum.data()), sizeof(double) * psz);
    uint32_t vsz = static_cast<uint32_t>(v3_al_sum.size());
    ofs.write(reinterpret_cast<const char*>(&vsz), sizeof(vsz));
    ofs.write(reinterpret_cast<const char*>(v3_al_sum.data()), sizeof(double) * vsz);

    for (const auto& r : reps) {
        ofs.write(reinterpret_cast<const char*>(r.rng.s), sizeof(r.rng.s));
        ofs.write(reinterpret_cast<const char*>(&r.stats), sizeof(r.stats));
        uint32_t nv = static_cast<uint32_t>(r.verts.size());
        uint32_t ns = static_cast<uint32_t>(r.simps.size());
        ofs.write(reinterpret_cast<const char*>(&nv), sizeof(nv));
        ofs.write(reinterpret_cast<const char*>(&ns), sizeof(ns));
        for (const auto& vr : r.verts) {
            uint8_t al = vr.alive ? 1 : 0;
            ofs.write(reinterpret_cast<const char*>(&al), sizeof(al));
            ofs.write(reinterpret_cast<const char*>(&vr.slice), sizeof(vr.slice));
            ofs.write(reinterpret_cast<const char*>(&vr.any_simp), sizeof(vr.any_simp));
            if (prm.n_fields > 0) ofs.write(reinterpret_cast<const char*>(vr.phi), sizeof(double) * prm.n_fields);
            if (is_v5) {
                if (prm.higgs_on) ofs.write(reinterpret_cast<const char*>(&vr.higgs), sizeof(vr.higgs));
            }
        }
        for (const auto& s : r.simps) {
            uint8_t al = s.alive ? 1 : 0;
            ofs.write(reinterpret_cast<const char*>(&al), sizeof(al));
            ofs.write(reinterpret_cast<const char*>(&s.slab), sizeof(s.slab));
            ofs.write(reinterpret_cast<const char*>(&s.n_lo), sizeof(s.n_lo));
            ofs.write(reinterpret_cast<const char*>(s.v), sizeof(s.v));
            ofs.write(reinterpret_cast<const char*>(s.nb), sizeof(s.nb));
        }
        write_vec_bin(ofs, r.active_verts);
        write_vec_bin(ofs, r.free_verts);
        write_vec_bin(ofs, r.active_all);
        write_vec_bin(ofs, r.active_41);
        write_vec_bin(ofs, r.free_simps);
        if (is_v5) {
            if (has_su2 || has_u1 || has_su3) {
                uint32_t nl = static_cast<uint32_t>(r.edge_map.size());
                ofs.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
                r.edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                    ofs.write(reinterpret_cast<const char*>(&ek), sizeof(ek));
                    if (has_su2) ofs.write(reinterpret_cast<const char*>(&ei.u), sizeof(ei.u));
                    if (has_u1) ofs.write(reinterpret_cast<const char*>(&ei.u1_theta), sizeof(ei.u1_theta));
                    if (has_su3) ofs.write(reinterpret_cast<const char*>(&ei.u3), sizeof(ei.u3));
                });
            }
        } else if (has_u1) {
            uint32_t nl = static_cast<uint32_t>(r.edge_map.size());
            ofs.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
            r.edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                ofs.write(reinterpret_cast<const char*>(&ek), sizeof(ek));
                ofs.write(reinterpret_cast<const char*>(&ei.u), sizeof(ei.u));
                ofs.write(reinterpret_cast<const char*>(&ei.u1_theta), sizeof(ei.u1_theta));
            });
        } else if (has_su2) {
            uint32_t nl = static_cast<uint32_t>(r.edge_map.size());
            ofs.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
            r.edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                ofs.write(reinterpret_cast<const char*>(&ek), sizeof(ek));
                ofs.write(reinterpret_cast<const char*>(&ei.u), sizeof(ei.u));
            });
        }
    }
    if (!ofs.good()) return false;
    ofs.close();
    std::error_code ec;
    fs::rename(tmp, path, ec);
    return !ec;
}

inline bool load_cdt_checkpoint(const fs::path& path, int& cur_sw, int& mblk, int& scnt,
                                CDTParams& prm, std::vector<CDT4DManifold>& reps,
                                std::vector<double>& pret_sum, int& pret_cnt,
                                std::vector<double>& v3_al_sum) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    CdtCkptHeader hdr;
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const bool is_v2 = (std::memcmp(hdr.magic, "CDT4D02", 8) == 0);
    const bool is_v3 = (std::memcmp(hdr.magic, "CDT4D03", 8) == 0);
    const bool is_v4 = (std::memcmp(hdr.magic, "CDT4D04", 8) == 0);
    const bool is_v5 = (std::memcmp(hdr.magic, "CDT4D05", 8) == 0);
    if ((!is_v2 && !is_v3 && !is_v4 && !is_v5) || hdr.T != prm.slices
        || hdr.replicas < static_cast<int32_t>(reps.size()) || hdr.n_fields != prm.n_fields) {
        return false;
    }
    uint32_t v5_flags = 0;
    if (is_v5) {
        ifs.read(reinterpret_cast<char*>(&v5_flags), sizeof(v5_flags));
        prm.higgs_on = ((v5_flags & 8u) != 0);
        if ((v5_flags & 1u) != 0 && prm.beta_su2 <= 0.0) prm.beta_su2 = 1.0;
        if ((v5_flags & 2u) != 0 && prm.beta_u1 <= 0.0) prm.beta_u1 = 1.0;
        if ((v5_flags & 4u) != 0 && prm.beta_su3 <= 0.0) prm.beta_su3 = 1.0;
    }
    cur_sw = hdr.current_sweep; mblk = hdr.meas_blocks; scnt = hdr.snap_count;
    prm.kappa4 = hdr.kappa4;
    ifs.read(reinterpret_cast<char*>(&pret_cnt), sizeof(pret_cnt));
    uint32_t psz = 0;
    ifs.read(reinterpret_cast<char*>(&psz), sizeof(psz));
    pret_sum.resize(psz);
    ifs.read(reinterpret_cast<char*>(pret_sum.data()), sizeof(double) * psz);
    uint32_t vsz = 0;
    ifs.read(reinterpret_cast<char*>(&vsz), sizeof(vsz));
    v3_al_sum.resize(vsz);
    ifs.read(reinterpret_cast<char*>(v3_al_sum.data()), sizeof(double) * vsz);

    for (auto& r : reps) {
        r.T = prm.slices;
        ifs.read(reinterpret_cast<char*>(r.rng.s), sizeof(r.rng.s));
        ifs.read(reinterpret_cast<char*>(&r.stats), sizeof(r.stats));
        uint32_t nv = 0, ns = 0;
        ifs.read(reinterpret_cast<char*>(&nv), sizeof(nv));
        ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
        r.verts.assign(nv, VertexRec{});
        for (uint32_t i = 0; i < nv; ++i) {
            uint8_t al = 0;
            ifs.read(reinterpret_cast<char*>(&al), sizeof(al));
            r.verts[i].alive = (al != 0);
            ifs.read(reinterpret_cast<char*>(&r.verts[i].slice), sizeof(r.verts[i].slice));
            ifs.read(reinterpret_cast<char*>(&r.verts[i].any_simp), sizeof(r.verts[i].any_simp));
            if (prm.n_fields > 0) {
                ifs.read(reinterpret_cast<char*>(r.verts[i].phi), sizeof(double) * prm.n_fields);
                if (r.verts[i].alive && r.has_scalar_pot(prm)) {
                    r.verts[i].v_pot = r.vertex_pot_density(r.verts[i].phi, prm);
                }
            }
            if (is_v5) {
                if ((v5_flags & 8u) != 0) ifs.read(reinterpret_cast<char*>(&r.verts[i].higgs), sizeof(r.verts[i].higgs));
            }
        }
        r.simps.assign(ns, Simp4{});
        for (uint32_t i = 0; i < ns; ++i) {
            uint8_t al = 0;
            ifs.read(reinterpret_cast<char*>(&al), sizeof(al));
            r.simps[i].alive = (al != 0);
            ifs.read(reinterpret_cast<char*>(&r.simps[i].slab), sizeof(r.simps[i].slab));
            ifs.read(reinterpret_cast<char*>(&r.simps[i].n_lo), sizeof(r.simps[i].n_lo));
            ifs.read(reinterpret_cast<char*>(r.simps[i].v), sizeof(r.simps[i].v));
            ifs.read(reinterpret_cast<char*>(r.simps[i].nb), sizeof(r.simps[i].nb));
        }
        read_vec_bin(ifs, r.active_verts);
        read_vec_bin(ifs, r.free_verts);
        read_vec_bin(ifs, r.active_all);
        read_vec_bin(ifs, r.active_41);
        read_vec_bin(ifs, r.free_simps);
        r.rebuild_all_caches_after_load(prm, true);
        if (is_v5) {
            if ((v5_flags & (1u | 2u | 4u)) != 0) {
                uint32_t nl = 0;
                ifs.read(reinterpret_cast<char*>(&nl), sizeof(nl));
                for (uint32_t i = 0; i < nl; ++i) {
                    EdgeKey ek{};
                    SU2Quat u = SU2Quat::identity();
                    double th = 0.0;
                    SU3Mat u3 = SU3Mat::identity();
                    ifs.read(reinterpret_cast<char*>(&ek), sizeof(ek));
                    if ((v5_flags & 1u) != 0) ifs.read(reinterpret_cast<char*>(&u), sizeof(u));
                    if ((v5_flags & 2u) != 0) ifs.read(reinterpret_cast<char*>(&th), sizeof(th));
                    if ((v5_flags & 4u) != 0) ifs.read(reinterpret_cast<char*>(&u3), sizeof(u3));
                    EdgeInfo* ei = r.edge_map.find(ek);
                    if (ei) {
                        ei->u = u;
                        ei->u1_theta = th;
                        ei->u3 = u3;
                    }
                }
            }
        } else if (is_v4) {
            uint32_t nl = 0;
            ifs.read(reinterpret_cast<char*>(&nl), sizeof(nl));
            for (uint32_t i = 0; i < nl; ++i) {
                EdgeKey ek{};
                SU2Quat u{};
                double th = 0.0;
                ifs.read(reinterpret_cast<char*>(&ek), sizeof(ek));
                ifs.read(reinterpret_cast<char*>(&u), sizeof(u));
                ifs.read(reinterpret_cast<char*>(&th), sizeof(th));
                EdgeInfo* ei = r.edge_map.find(ek);
                if (ei) {
                    ei->u = u;
                    ei->u1_theta = th;
                }
            }
        } else if (is_v3) {
            uint32_t nl = 0;
            ifs.read(reinterpret_cast<char*>(&nl), sizeof(nl));
            for (uint32_t i = 0; i < nl; ++i) {
                EdgeKey ek{};
                SU2Quat u{};
                ifs.read(reinterpret_cast<char*>(&ek), sizeof(ek));
                ifs.read(reinterpret_cast<char*>(&u), sizeof(u));
                EdgeInfo* ei = r.edge_map.find(ek);
                if (ei) ei->u = u;
            }
        }
    }
    return ifs.good();
}

} // namespace cdt4d
