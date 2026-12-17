// 4D Causal Dynamical Triangulations (CDT) Topology-Changing Production Engine
// Supports all 7 ergodic Pachner moves + optional Starobinsky R^2 + Reversible-Jump scalar-15

#include "cdt4d_manifold.hpp"

#include <atomic>
#include <csignal>
#include <limits>
#include <thread>
#include <tuple>

namespace fs = std::filesystem;
using namespace cdt4d;

namespace {

std::atomic<bool> g_stop_cdt{false};
void on_sig_cdt(int /*s*/) { g_stop_cdt.store(true, std::memory_order_relaxed); }

std::string json_escape_str(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (unsigned char c : in) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c >= 0x20) out += static_cast<char>(c);
    }
    return out;
}

std::string extract_json_str_field(const std::string& txt, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const size_t kpos = txt.find(needle);
    if (kpos == std::string::npos) return "";
    const size_t cpos = txt.find(':', kpos + needle.size());
    if (cpos == std::string::npos) return "";
    const size_t q1 = txt.find('"', cpos + 1);
    if (q1 == std::string::npos) return "";
    std::string val;
    for (size_t i = q1 + 1; i < txt.size(); ++i) {
        if (txt[i] == '\\' && i + 1 < txt.size()) {
            val += txt[++i];
        } else if (txt[i] == '"') {
            return val;
        } else {
            val += txt[i];
        }
    }
    return "";
}

bool poll_control_file(const fs::path& ctrl_path, std::string& cmd_out, std::string& reason_out) {
    cmd_out.clear();
    reason_out.clear();
    std::error_code ec;
    if (!fs::exists(ctrl_path, ec)) return false;
    std::string content;
    {
        std::ifstream ifs(ctrl_path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        content = ss.str();
    }
    fs::remove(ctrl_path, ec);
    cmd_out = extract_json_str_field(content, "command");
    reason_out = extract_json_str_field(content, "reason");
    return !cmd_out.empty();
}

struct PhaseStats {
    double n0 = 0.0, n41 = 0.0, n32 = 0.0, mean_r2 = 0.0, mean_phi = 0.0;
    double max_ord = 0.0, peak_v3 = 0.0, stalk_min = 0.0, peak_conc = 0.0;
    double cos3_r2 = 0.0, cos3_r2_stalk = 0.0, dS_58 = 0.0, kappa4_tuned = 0.0;
    std::vector<double> v3_aligned_mean;
    double acc_rates[7]{};
};

// Best-fit Euclidean S^4 profile A * cos^3((t - t0) / R0)
double fit_s4_cos3_r2_impl(const std::vector<double>& prof_in, bool subtract_stalk) {
    const int T = static_cast<int>(prof_in.size());
    if (T < 6) return 0.0;
    std::vector<double> prof = prof_in;
    if (subtract_stalk) {
        double pmin = 1e30;
        for (double v : prof) pmin = std::min(pmin, v);
        for (double& v : prof) v = std::max(0.0, v - pmin);
    }
    double pmax = 0.0;
    for (double v : prof) pmax = std::max(pmax, v);
    if (pmax <= 0.0) return 0.0;
    const double t0 = static_cast<double>(T / 2);
    double best_r2 = -1.0;
    for (int ir = 15; ir <= 120; ++ir) {
        const double R0 = 0.1 * T * (ir / 15.0);
        double num = 0.0, den = 0.0;
        std::vector<double> yhat(T, 0.0);
        for (int t = 0; t < T; ++t) {
            double dt = std::abs(t - t0);
            if (dt > 0.5 * T) dt = T - dt;
            const double arg = dt / R0;
            const double c = (arg < 0.5 * PI) ? std::cos(arg) : 0.0;
            const double basis = c * c * c;
            yhat[t] = basis;
            num += basis * prof[t];
            den += basis * basis;
        }
        if (den <= 1e-12) continue;
        const double A = num / den;
        double mean_y = 0.0;
        for (double v : prof) mean_y += v / T;
        double ss_res = 0.0, ss_tot = 0.0;
        for (int t = 0; t < T; ++t) {
            const double res = prof[t] - A * yhat[t];
            const double tot = prof[t] - mean_y;
            ss_res += res * res;
            ss_tot += tot * tot;
        }
        const double r2 = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : 0.0;
        best_r2 = std::max(best_r2, r2);
    }
    return best_r2;
}

double fit_s4_cos3_r2(const std::vector<double>& prof) { return fit_s4_cos3_r2_impl(prof, false); }
double fit_s4_cos3_r2_stalk(const std::vector<double>& prof) { return fit_s4_cos3_r2_impl(prof, true); }

PhaseStats run_quick_phase(int slices, int target_n41, double kappa0, double delta,
                           int n_therm, int n_prod, uint64_t sd,
                           double alpha_R2 = 0.0, int n_fields = 0, double m_V = 0.5) {
    CDTParams p;
    p.slices = slices;
    p.target_n41 = target_n41;
    p.kappa0 = kappa0;
    p.delta = delta;
    p.kappa4 = 1.0;
    p.eps_vol = 0.0002;
    p.alpha_E = 1.0;
    p.alpha_R2 = alpha_R2;
    p.n_fields = n_fields;
    p.m_V = m_V;
    p.phi_prop_sigma = 1.75;

    CDT4DManifold m;
    m.init_minimal_s3xs1(slices, p, sd);
    m.grow_to_target(p);
    std::vector<double> scr_vp(std::max<size_t>(1024, m.verts.size() * 2), 0.0);

    const int adapt_end = n_therm / 2;
    for (int sw = 1; sw <= n_therm; ++sw) {
        m.sweep(p, scr_vp);
        if (sw <= adapt_end && (sw % 10 == 0)) {
            const double err = static_cast<double>(m.N41 - p.target_n41) / static_cast<double>(p.target_n41);
            p.kappa4 += std::clamp(0.22 * err, -0.08, 0.08);
        }
    }
    m.stats = MoveStats{};

    PhaseStats ps{};
    ps.kappa4_tuned = p.kappa4;
    ps.v3_aligned_mean.assign(slices, 0.0);
    int n_meas = 0;
    for (int sw = 1; sw <= n_prod; ++sw) {
        m.sweep(p, scr_vp);
        if (sw % 5 == 0) {
            auto ob = m.measure_observables(p);
            ps.n0 += ob.N0;
            ps.n41 += ob.N41;
            ps.n32 += ob.N32;
            ps.mean_r2 += ob.mean_R2;
            ps.mean_phi += ob.mean_phi;
            ps.max_ord += ob.max_vert_order;
            for (int t = 0; t < slices; ++t) ps.v3_aligned_mean[t] += ob.v3_aligned[t];
            n_meas++;
        }
    }
    ps.n0 /= n_meas; ps.n41 /= n_meas; ps.n32 /= n_meas;
    ps.mean_r2 /= n_meas; ps.mean_phi /= n_meas; ps.max_ord /= n_meas;
    double mean_v3 = 0.0, mn_v3 = 1e30, mx_v3 = 0.0;
    for (int t = 0; t < slices; ++t) {
        ps.v3_aligned_mean[t] /= n_meas;
        mean_v3 += ps.v3_aligned_mean[t] / slices;
        mn_v3 = std::min(mn_v3, ps.v3_aligned_mean[t]);
        mx_v3 = std::max(mx_v3, ps.v3_aligned_mean[t]);
    }
    ps.peak_v3 = mx_v3;
    ps.stalk_min = mn_v3;
    ps.peak_conc = (mean_v3 > 0.0) ? (mx_v3 / mean_v3) : 0.0;
    ps.cos3_r2 = fit_s4_cos3_r2(ps.v3_aligned_mean);
    ps.cos3_r2_stalk = fit_s4_cos3_r2_stalk(ps.v3_aligned_mean);
    auto pret = m.measure_return_prob(60, 120);
    if (pret.size() >= 61 && pret[50] > 0.0 && pret[58] > 0.0) {
        ps.dS_58 = -2.0 * (std::log(pret[58]) - std::log(pret[50])) / (std::log(58.0) - std::log(50.0));
    }
    for (int k = 0; k < 7; ++k) {
        ps.acc_rates[k] = (m.stats.att[k] > 0) ? static_cast<double>(m.stats.acc[k]) / m.stats.att[k] : 0.0;
    }
    return ps;
}

int run_benchmarks() {
    // 1. Exact geometry constants at alpha_E = 1.0 and 1.5
    CDTGeomConst gc1, gc15;
    gc1.init(1.0);
    gc15.init(1.5);

    // 2. Stress test (100k pure / 300k scalar-15) at anisotropic geometry (alpha_E=1.25)
    auto run_stress = [&](double alpha_R2, int nF) {
        CDTParams p;
        p.slices = 12; p.target_n41 = 600;
        p.kappa0 = (nF > 0) ? -11.5 : 2.2;
        p.delta = 0.6; p.kappa4 = 1.0; p.eps_vol = 0.0002;
        p.alpha_E = 1.25; p.alpha_R2 = alpha_R2; p.n_fields = nF; p.m_V = 0.15;
        p.phi_prop_sigma = 1.6;
        CDT4DManifold m;
        m.init_minimal_s3xs1(p.slices, p, 987654321ULL + static_cast<uint64_t>(nF));
        m.grow_to_target(p);
        std::vector<double> scr_vp(4096, 0.0);
        for (int sw = 1; sw <= 800; ++sw) {
            m.sweep(p, scr_vp);
            if (sw <= 500 && (sw % 10 == 0)) {
                const double err = static_cast<double>(m.N41 - p.target_n41) / static_cast<double>(p.target_n41);
                p.kappa4 += std::clamp(0.22 * err, -0.08, 0.08);
            }
        }
        m.stats = MoveStats{};

        double max_dS_err = 0.0, max_rej_err = 0.0, max_sc_dS_err = 0.0, max_zm_dS_err = 0.0;
        long long acc_zm_cnt = 0;
        bool manifold_ok = m.verify_manifold();
        const int n_steps = (nF > 0) ? 300000 : 100000;

        for (int step = 0; step < n_steps; ++step) {
            const uint32_t kind = m.rng.next_bound(14);
            double dS_inc = 0.0;
            const double s_before = m.full_action(p);
            bool acc = false;
            if (kind < 2) acc = m.attempt_28(p, false, &dS_inc);
            else if (kind < 4) acc = m.attempt_82(p, &dS_inc);
            else if (kind < 6) acc = m.attempt_46(p, false, &dS_inc);
            else if (kind < 8) acc = m.attempt_64(p, &dS_inc);
            else if (kind < 10) acc = m.attempt_24(p, false, &dS_inc);
            else if (kind < 12) acc = m.attempt_42(p, &dS_inc);
            else acc = m.attempt_33(p, &dS_inc);

            const double s_after = m.full_action(p);
            if (acc) {
                max_dS_err = std::max(max_dS_err, std::abs(dS_inc - (s_after - s_before)));
            } else {
                max_rej_err = std::max(max_rej_err, std::abs(s_after - s_before));
            }
            if ((step % 5000 == 0) && !m.verify_manifold()) manifold_ok = false;
            if (nF > 0 && (step % 2500 == 0)) {
                double sc_dS = 0.0, zm_dS = 0.0;
                const double s0 = m.full_action(p);
                m.sweep_scalars(p, &sc_dS);
                const double s1 = m.full_action(p);
                max_sc_dS_err = std::max(max_sc_dS_err, std::abs(sc_dS - (s1 - s0)));
                acc_zm_cnt += m.sweep_scalar_zeromode(p, scr_vp, &zm_dS);
                const double s2 = m.full_action(p);
                max_zm_dS_err = std::max(max_zm_dS_err, std::abs(zm_dS - (s2 - s1)));
            }
        }
        if (!m.verify_manifold()) manifold_ok = false;

        // Cache rebuild round-trip exactness
        const int n0_b = m.N0, n41_b = m.N41, n32_b = m.N32;
        const size_t n1_b = m.edge_map.size(), n2_b = m.tri_map.size();
        const double s_before_rebuild = m.full_action(p);
        m.rebuild_all_caches_after_load(p);
        const double rebuild_err = std::abs(m.full_action(p) - s_before_rebuild)
                                 + std::abs(n0_b - m.N0) + std::abs(n41_b - m.N41) + std::abs(n32_b - m.N32)
                                 + std::abs(static_cast<int>(n1_b) - static_cast<int>(m.edge_map.size()))
                                 + std::abs(static_cast<int>(n2_b) - static_cast<int>(m.tri_map.size()));
        int all_7_acc = 1;
        for (int k = 0; k < 7; ++k) if (m.stats.acc[k] <= 0) all_7_acc = 0;
        return std::make_tuple(manifold_ok ? 1 : 0, all_7_acc, max_dS_err, max_rej_err, rebuild_err,
                               max_sc_dS_err, max_zm_dS_err, m.stats.acc_sc, acc_zm_cnt, m);
    };

    auto st_pure = run_stress(0.0, 0);
    auto st_nf15 = run_stress(0.02, 15);

    // 2b. Exact Reversible-Jump Gaussian partition identity benchmark (alpha_E=1, N_f=15, m_V=0)
    double rj_exact_log_err = 0.0, rj_mc_log_err = 0.0;
    {
        CDTParams p_g, p_s;
        p_g.slices = 6; p_g.target_n41 = 200; p_g.kappa0 = 2.2; p_g.delta = 0.6; p_g.kappa4 = 0.3;
        p_g.alpha_E = 1.0; p_g.alpha_R2 = 0.0; p_g.n_fields = 0; p_g.m_V = 0.0; p_g.guard = false;
        p_s = p_g; p_s.n_fields = 15;
        CDT4DManifold m_s;
        m_s.init_minimal_s3xs1(p_s.slices, p_s, 77777ULL);
        m_s.grow_to_target(p_s);
        for (int v : m_s.active_verts) for (int k = 0; k < 15; ++k) m_s.verts[v].phi[k] = 0.0;

        const int sp = m_s.active_41[0];
        const int sm = m_s.simps[sp].nb[4];
        const int t = m_s.simps[sp].slab;
        const int tm = (t - 1 + m_s.T) % m_s.T;
        const int p_plus = m_s.simps[sp].v[4];
        const int p_minus = m_s.simps[sm].v[0];
        const int tet[4] = {m_s.simps[sp].v[0], m_s.simps[sp].v[1], m_s.simps[sp].v[2], m_s.simps[sp].v[3]};
        const int v_new = m_s.next_vert_id_peek();
        const int old_s[2] = {sp, sm};
        CDT4DManifold::SimpSpec new_specs[8]{};
        for (int skip = 0; skip < 4; ++skip) {
            int sub3[3]{}, q = 0;
            for (int mm = 0; mm < 4; ++mm) if (mm != skip) sub3[q++] = tet[mm];
            const int rvp[5] = {sub3[0], sub3[1], sub3[2], v_new, p_plus};
            const int rvm[5] = {p_minus, sub3[0], sub3[1], sub3[2], v_new};
            new_specs[skip] = m_s.make_spec(t, rvp, v_new, t);
            new_specs[4 + skip] = m_s.make_spec(tm, rvm, v_new, t);
        }
        const double dS_grav = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_g, v_new, nullptr, -1);
        const double K_new = 32.0 * gc1.sgeom[4].fem_w[0]; // 2*sqrt(5)/15 at alpha_E=1
        const double logZ_exact = 7.5 * std::log(2.0 * PI / K_new);
        const double sig_exact = 1.0 / std::sqrt(K_new);
        const double lnorm_ex = -7.5 * std::log(2.0 * PI * sig_exact * sig_exact);
        Xoshiro256 rjrng;
        rjrng.seed(888888ULL);
        for (int it = 0; it < 200; ++it) {
            double phi_c[15]{}, n2 = 0.0;
            for (int k = 0; k < 15; ++k) { phi_c[k] = sig_exact * rjrng.next_normal(); n2 += phi_c[k] * phi_c[k]; }
            const double dS_sc = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_s, v_new, phi_c, -1) - dS_grav;
            const double log_q = lnorm_ex - 0.5 * n2 / (sig_exact * sig_exact);
            rj_exact_log_err = std::max(rj_exact_log_err, std::abs((-log_q - dS_sc) - logZ_exact));
        }
        const double sig_mc = 1.6;
        const double lnorm_mc = -7.5 * std::log(2.0 * PI * sig_mc * sig_mc);
        constexpr int N_MC = 10000;
        std::vector<double> ws(N_MC, 0.0);
        double w_max = -1e30;
        for (int it = 0; it < N_MC; ++it) {
            double phi_c[15]{}, n2 = 0.0;
            for (int k = 0; k < 15; ++k) { phi_c[k] = sig_mc * rjrng.next_normal(); n2 += phi_c[k] * phi_c[k]; }
            const double dS_sc = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_s, v_new, phi_c, -1) - dS_grav;
            const double log_q = lnorm_mc - 0.5 * n2 / (sig_mc * sig_mc);
            ws[it] = -log_q - dS_sc;
            w_max = std::max(w_max, ws[it]);
        }
        double sum_exp = 0.0;
        for (double w : ws) sum_exp += std::exp(w - w_max);
        const double logZ_mc = w_max + std::log(sum_exp / N_MC);
        rj_mc_log_err = std::abs(logZ_mc - logZ_exact);
    }

    // 3. Time-translation, time-reversal, Z2 scalar reflection, and checkpoint-resume checks
    CDTParams pck;
    pck.slices = 10; pck.target_n41 = 400; pck.kappa0 = 2.2; pck.delta = 0.6; pck.kappa4 = 1.0;
    pck.alpha_R2 = 0.02; pck.n_fields = 15; pck.m_V = 0.8;
    pck.phi_prop_sigma = 1.0;
    CDT4DManifold m_sym;
    m_sym.init_minimal_s3xs1(pck.slices, pck, 55555ULL);
    m_sym.grow_to_target(pck);
    const double s_orig = m_sym.full_action(pck);
    for (int v : m_sym.active_verts) m_sym.verts[v].slice = (m_sym.verts[v].slice + 3) % m_sym.T;
    for (int sid : m_sym.active_all) m_sym.simps[sid].slab = (m_sym.simps[sid].slab + 3) % m_sym.T;
    m_sym.rebuild_all_caches_after_load(pck);
    const double s_shift = m_sym.full_action(pck);
    // Exact time-reversal: slice s -> T-1-s, slab b -> (T-2-b+T)%T, n_lo -> 5-n_lo, reverse (v, nb) pairs
    for (int v : m_sym.active_verts) m_sym.verts[v].slice = (m_sym.T - 1 - m_sym.verts[v].slice + m_sym.T) % m_sym.T;
    for (int sid : m_sym.active_all) {
        Simp4& s = m_sym.simps[sid];
        s.slab = (m_sym.T - 2 - s.slab + m_sym.T) % m_sym.T;
        s.n_lo = 5 - s.n_lo;
        std::pair<int,int> p_all[5];
        for (int i = 0; i < 5; ++i) p_all[i] = {s.v[4 - i], s.nb[4 - i]};
        std::sort(p_all, p_all + s.n_lo, [](const auto& a, const auto& b){ return a.first < b.first; });
        std::sort(p_all + s.n_lo, p_all + 5, [](const auto& a, const auto& b){ return a.first < b.first; });
        for (int i = 0; i < 5; ++i) { s.v[i] = p_all[i].first; s.nb[i] = p_all[i].second; }
    }
    m_sym.rebuild_all_caches_after_load(pck);
    const double s_trev = m_sym.full_action(pck);
    for (int v : m_sym.active_verts) {
        for (int k = 0; k < pck.n_fields; ++k) m_sym.verts[v].phi[k] = -m_sym.verts[v].phi[k];
    }
    const double s_z2 = m_sym.full_action(pck);
    const double sym_inv_err = std::max({std::abs(s_shift - s_orig), std::abs(s_trev - s_orig), std::abs(s_z2 - s_orig)});

    // Bit-identical checkpoint save/load resume
    std::vector<CDT4DManifold> rA(2), rB(2);
    rA[0].init_minimal_s3xs1(pck.slices, pck, 7001ULL); rA[1].init_minimal_s3xs1(pck.slices, pck, 7002ULL);
    rA[0].grow_to_target(pck); rA[1].grow_to_target(pck);
    std::vector<double> scr_ck(4096, 0.0);
    for (int sw = 0; sw < 15; ++sw) { rA[0].sweep(pck, scr_ck); rA[1].sweep(pck, scr_ck); }
    std::vector<double> ps(61, 0.0), v3a(pck.slices, 0.0);
    int pcnt = 0, csw = 15, mblk = 3, scnt = 1;
    fs::path tmp_ck = fs::temp_directory_path() / "cdt4d_bench_ckpt.bin";
    save_cdt_checkpoint(tmp_ck, csw, mblk, scnt, pck, rA, ps, pcnt, v3a);
    int csw2 = 0, mblk2 = 0, scnt2 = 0;
    load_cdt_checkpoint(tmp_ck, csw2, mblk2, scnt2, pck, rB, ps, pcnt, v3a);
    std::error_code ec;
    fs::remove(tmp_ck, ec);
    for (int sw = 0; sw < 20; ++sw) {
        rA[0].sweep(pck, scr_ck); rA[1].sweep(pck, scr_ck);
        rB[0].sweep(pck, scr_ck); rB[1].sweep(pck, scr_ck);
    }
    const double resume_err = std::abs(rA[0].full_action(pck) - rB[0].full_action(pck))
                            + std::abs(rA[1].full_action(pck) - rB[1].full_action(pck))
                            + std::abs(rA[0].N4 - rB[0].N4) + std::abs(rA[1].N0 - rB[1].N0);

    // 3b. Batched 8-origin gather spectral dimension vs sparse scatter reference (11 origins -> tests full + partial batch)
    double sd_gather_err = 0.0;
    double cuda_sd_err = -1.0;
    std::string cuda_gpu_name = "none";
    double metal_sd_err = -1.0;
    std::string metal_gpu_name = "none";
    {
        std::vector<int> origins_11;
        for (int i = 0; i < 11 && i < static_cast<int>(m_sym.active_all.size()); ++i) {
            origins_11.push_back(m_sym.active_all[(i * 73) % m_sym.active_all.size()]);
        }
        auto pb = m_sym.measure_return_prob_batched_on_cpu(80, origins_11);
        auto ps_ref = m_sym.measure_return_prob_sparse_ref(80, origins_11);
        for (size_t s = 0; s < pb.size(); ++s) {
            sd_gather_err = std::max(sd_gather_err, std::abs(pb[s] - ps_ref[s]));
        }
#ifdef CDT4D_CUDA
        if (cdt4d_cuda_available(&cuda_gpu_name)) {
            std::vector<int> origins_20;
            for (int i = 0; i < 20 && i < static_cast<int>(m_sym.active_all.size()); ++i) {
                origins_20.push_back(m_sym.active_all[(i * 41) % m_sym.active_all.size()]);
            }
            auto pg1 = m_sym.measure_return_prob_batched_on(80, origins_11, true);
            auto pc1 = m_sym.measure_return_prob_batched_on_cpu(80, origins_11);
            auto pg2 = m_sym.measure_return_prob_batched_on(80, origins_20, true);
            auto pc2 = m_sym.measure_return_prob_batched_on_cpu(80, origins_20);
            cuda_sd_err = 0.0;
            for (size_t s = 0; s < pc1.size(); ++s) cuda_sd_err = std::max(cuda_sd_err, std::abs(pg1[s] - pc1[s]));
            for (size_t s = 0; s < pc2.size(); ++s) cuda_sd_err = std::max(cuda_sd_err, std::abs(pg2[s] - pc2[s]));
        }
#endif
#ifdef CDT4D_METAL
        if (cdt4d_metal_available(&metal_gpu_name)) {
            std::vector<int> origins_20;
            for (int i = 0; i < 20 && i < static_cast<int>(m_sym.active_all.size()); ++i) {
                origins_20.push_back(m_sym.active_all[(i * 41) % m_sym.active_all.size()]);
            }
            auto pg1 = m_sym.measure_return_prob_batched_on(60, origins_11, true);
            auto pc1 = m_sym.measure_return_prob_batched_on_cpu(60, origins_11);
            cdt4d_metal_shutdown(); // Verify shutdown + clean re-initialization across pause/resume
            auto pg2 = m_sym.measure_return_prob_batched_on(120, origins_20, true);
            auto pc2 = m_sym.measure_return_prob_batched_on_cpu(120, origins_20);
            metal_sd_err = 0.0;
            for (size_t s = 0; s < pc1.size(); ++s) metal_sd_err = std::max(metal_sd_err, std::abs(pg1[s] - pc1[s]));
            for (size_t s = 0; s < pc2.size(); ++s) metal_sd_err = std::max(metal_sd_err, std::abs(pg2[s] - pc2[s]));
        }
#endif
    }

    // 4. Canonical AJL 3-Phase Benchmark + scalar-15 on 4 threads (T=24)
    const double K_new_eq = 32.0 * gc1.sgeom[4].fem_w[0];
    const double k0_nf15 = 2.2 - 7.5 * std::log(2.0 * PI / K_new_eq);
    PhaseStats phB, phA, phC, phC_nf15;
    {
        std::thread t0([&](){ phB = run_quick_phase(24, 2400, 1.5, -0.2, 10000, 14000, 1001ULL); });
        std::thread t1([&](){ phA = run_quick_phase(24, 2400, 5.0,  0.6, 10000, 14000, 1002ULL); });
        std::thread t2([&](){ phC = run_quick_phase(24, 2400, 2.2,  0.6, 14000, 18000, 1003ULL); });
        std::thread t3([&](){ phC_nf15 = run_quick_phase(24, 2000, k0_nf15, 0.6, 10000, 14000, 1004ULL, 0.01, 15, 0.15); });
        t0.join(); t1.join(); t2.join(); t3.join();
    }
#ifdef CDT4D_CUDA
    cdt4d_cuda_shutdown();
#endif
#ifdef CDT4D_METAL
    cdt4d_metal_shutdown();
#endif

    std::cout << std::setprecision(15) << "{\n"
              << "  \"geom_alpha1\": {\"v41\": " << gc1.sgeom[4].v4 << ", \"v32\": " << gc1.sgeom[3].v4
              << ", \"area_sp\": " << gc1.area_sp << ", \"area_tl\": " << gc1.area_tl << "},\n"
              << "  \"geom_alpha1p5\": {\"v41\": " << gc15.sgeom[4].v4 << ", \"v32\": " << gc15.sgeom[3].v4
              << ", \"area_tl\": " << gc15.area_tl << "},\n"
              << "  \"stress_pure\": {\"manifold_ok\": " << std::get<0>(st_pure) << ", \"all_7_acc\": " << std::get<1>(st_pure)
              << ", \"max_dS_err\": " << std::get<2>(st_pure) << ", \"max_rej_err\": " << std::get<3>(st_pure)
              << ", \"rebuild_err\": " << std::get<4>(st_pure) << "},\n"
              << "  \"stress_nf15\": {\"manifold_ok\": " << std::get<0>(st_nf15) << ", \"all_7_acc\": " << std::get<1>(st_nf15)
              << ", \"max_dS_err\": " << std::get<2>(st_nf15) << ", \"max_rej_err\": " << std::get<3>(st_nf15)
              << ", \"rebuild_err\": " << std::get<4>(st_nf15)
              << ", \"max_sc_dS_err\": " << std::get<5>(st_nf15) << ", \"max_zm_dS_err\": " << std::get<6>(st_nf15)
              << ", \"acc_sc\": " << std::get<7>(st_nf15) << ", \"acc_zm\": " << std::get<8>(st_nf15)
              << ", \"acc_cnt\": [" << std::get<9>(st_nf15).stats.acc[0] << "," << std::get<9>(st_nf15).stats.acc[1] << "," << std::get<9>(st_nf15).stats.acc[2] << "," << std::get<9>(st_nf15).stats.acc[3] << "," << std::get<9>(st_nf15).stats.acc[4] << "," << std::get<9>(st_nf15).stats.acc[5] << "," << std::get<9>(st_nf15).stats.acc[6] << "]},\n"
              << "  \"rj_gauss_bench\": {\"rj_exact_log_err\": " << rj_exact_log_err << ", \"rj_mc_log_err\": " << rj_mc_log_err << "},\n"
              << "  \"sd_gather_err\": " << sd_gather_err << ",\n"
              << "  \"cuda_gpu\": \"" << cuda_gpu_name << "\", \"cuda_sd_err\": " << cuda_sd_err << ",\n"
              << "  \"metal_gpu\": \"" << json_escape_str(metal_gpu_name) << "\", \"metal_sd_err\": " << metal_sd_err << ",\n"
              << "  \"sym_inv_err\": " << sym_inv_err << ",\n"
              << "  \"resume_err\": " << resume_err << ",\n"
              << "  \"ajl_phase_B\": {\"max_ord\": " << phB.max_ord << ", \"peak_conc\": " << phB.peak_conc << ", \"stalk_min\": " << phB.stalk_min << ", \"cos3_r2\": " << phB.cos3_r2 << ", \"dS_58\": " << phB.dS_58 << ", \"kappa4\": " << phB.kappa4_tuned << "},\n"
              << "  \"ajl_phase_A\": {\"max_ord\": " << phA.max_ord << ", \"peak_conc\": " << phA.peak_conc << ", \"cos3_r2\": " << phA.cos3_r2 << ", \"stalk_min\": " << phA.stalk_min << ", \"dS_58\": " << phA.dS_58 << ", \"kappa4\": " << phA.kappa4_tuned << "},\n"
              << "  \"ajl_phase_C\": {\"max_ord\": " << phC.max_ord << ", \"peak_conc\": " << phC.peak_conc << ", \"cos3_r2\": " << phC.cos3_r2 << ", \"cos3_r2_stalk\": " << phC.cos3_r2_stalk << ", \"stalk_min\": " << phC.stalk_min << ", \"dS_58\": " << phC.dS_58 << ", \"n32_over_n41\": " << (phC.n32 / phC.n41) << ", \"kappa4\": " << phC.kappa4_tuned
              << ", \"acc\": [" << phC.acc_rates[0] << "," << phC.acc_rates[1] << "," << phC.acc_rates[2] << "," << phC.acc_rates[3] << "," << phC.acc_rates[4] << "," << phC.acc_rates[5] << "," << phC.acc_rates[6] << "]},\n"
              << "  \"ajl_phase_C_nf15\": {\"cos3_r2\": " << phC_nf15.cos3_r2 << ", \"cos3_r2_stalk\": " << phC_nf15.cos3_r2_stalk << ", \"peak_conc\": " << phC_nf15.peak_conc << ", \"max_ord\": " << phC_nf15.max_ord << ", \"dS_58\": " << phC_nf15.dS_58 << ", \"acc28\": " << phC_nf15.acc_rates[0] << ", \"acc82\": " << phC_nf15.acc_rates[1] << ", \"mean_phi\": " << phC_nf15.mean_phi << ", \"kappa4\": " << phC_nf15.kappa4_tuned << "}\n"
              << "}\n";
    return 0;
}

int run_benchmarks_dewitt() {
    CDTGeomConst gc1;
    gc1.init(1.0);

    // 1. Dynamic stress test with DeWitt measure + hierarchical mass (n_light=1, m_heavy=3.0, guard=false)
    CDTParams p;
    p.slices = 12; p.target_n41 = 600;
    p.kappa0 = 9.0; p.delta = 0.6; p.kappa4 = 0.2; p.eps_vol = 0.0002;
    p.alpha_E = 1.25; p.alpha_R2 = 0.005; p.n_fields = 15; p.m_V = 0.15;
    p.n_light = 1; p.m_heavy = 3.0; p.dewitt_measure = true; p.guard = false;
    p.step_phi = 1.4; p.phi_prop_sigma = 1.6;
    CDT4DManifold m;
    m.init_minimal_s3xs1(p.slices, p, 987654329ULL);
    m.grow_to_target(p);
    std::vector<double> scr_vp(4096, 0.0);
    for (int sw = 1; sw <= 600; ++sw) {
        m.sweep(p, scr_vp);
        if (sw <= 350 && (sw % 10 == 0)) {
            const double err = static_cast<double>(m.N41 - p.target_n41) / static_cast<double>(p.target_n41);
            p.kappa4 += std::clamp(0.22 * err, -0.08, 0.08);
        }
    }
    m.stats = MoveStats{};

    double max_dS_err = 0.0, max_rej_err = 0.0, max_sc_dS_err = 0.0, max_zm_dS_err = 0.0;
    long long acc_zm_cnt = 0;
    bool manifold_ok = m.verify_manifold();
    constexpr int n_steps = 150000;
    for (int step = 0; step < n_steps; ++step) {
        const uint32_t kind = m.rng.next_bound(14);
        double dS_inc = 0.0;
        const double s_before = m.full_action(p);
        bool acc = false;
        if (kind < 2) acc = m.attempt_28(p, false, &dS_inc);
        else if (kind < 4) acc = m.attempt_82(p, &dS_inc);
        else if (kind < 6) acc = m.attempt_46(p, false, &dS_inc);
        else if (kind < 8) acc = m.attempt_64(p, &dS_inc);
        else if (kind < 10) acc = m.attempt_24(p, false, &dS_inc);
        else if (kind < 12) acc = m.attempt_42(p, &dS_inc);
        else acc = m.attempt_33(p, &dS_inc);

        const double s_after = m.full_action(p);
        if (acc) max_dS_err = std::max(max_dS_err, std::abs(dS_inc - (s_after - s_before)));
        else max_rej_err = std::max(max_rej_err, std::abs(s_after - s_before));
        if ((step % 5000 == 0) && !m.verify_manifold()) manifold_ok = false;
        if (step % 2000 == 0) {
            double sc_dS = 0.0, zm_dS = 0.0;
            const double s0 = m.full_action(p);
            m.sweep_scalars(p, &sc_dS);
            const double s1 = m.full_action(p);
            max_sc_dS_err = std::max(max_sc_dS_err, std::abs(sc_dS - (s1 - s0)));
            acc_zm_cnt += m.sweep_scalar_zeromode(p, scr_vp, &zm_dS);
            const double s2 = m.full_action(p);
            max_zm_dS_err = std::max(max_zm_dS_err, std::abs(zm_dS - (s2 - s1)));
        }
    }
    if (!m.verify_manifold()) manifold_ok = false;

    const int n0_b = m.N0, n41_b = m.N41, n32_b = m.N32;
    const size_t n1_b = m.edge_map.size(), n2_b = m.tri_map.size();
    const double s_before_rebuild = m.full_action(p);
    m.rebuild_all_caches_after_load(p);
    const double rebuild_err = std::abs(m.full_action(p) - s_before_rebuild)
                             + std::abs(n0_b - m.N0) + std::abs(n41_b - m.N41) + std::abs(n32_b - m.N32)
                             + std::abs(static_cast<int>(n1_b) - static_cast<int>(m.edge_map.size()))
                             + std::abs(static_cast<int>(n2_b) - static_cast<int>(m.tri_map.size()));
    int all_7_acc = 1;
    for (int k = 0; k < 7; ++k) if (m.stats.acc[k] <= 0) all_7_acc = 0;

    // 2. Exact Reversible-Jump DeWitt + Heavy-Mass Gaussian partition identity at alpha_E=1, m_V=0
    double rj_dw_exact_err = 0.0, rj_dw_mc_err = 0.0;
    {
        CDTParams p_g, p_dw;
        p_g.slices = 6; p_g.target_n41 = 200; p_g.kappa0 = 2.2; p_g.delta = 0.6; p_g.kappa4 = 0.3;
        p_g.alpha_E = 1.0; p_g.alpha_R2 = 0.0; p_g.n_fields = 0; p_g.m_V = 0.0; p_g.guard = false;
        p_dw = p_g; p_dw.n_fields = 15; p_dw.n_light = 1; p_dw.m_heavy = 3.0; p_dw.dewitt_measure = true;
        CDT4DManifold m_s;
        m_s.init_minimal_s3xs1(p_dw.slices, p_dw, 77779ULL);
        m_s.grow_to_target(p_dw);
        for (int v : m_s.active_verts) for (int k = 0; k < 15; ++k) m_s.verts[v].phi[k] = 0.0;

        const int sp = m_s.active_41[0];
        const int sm = m_s.simps[sp].nb[4];
        const int t = m_s.simps[sp].slab;
        const int tm = (t - 1 + m_s.T) % m_s.T;
        const int p_plus = m_s.simps[sp].v[4];
        const int p_minus = m_s.simps[sm].v[0];
        const int tet[4] = {m_s.simps[sp].v[0], m_s.simps[sp].v[1], m_s.simps[sp].v[2], m_s.simps[sp].v[3]};
        const int v_new = m_s.next_vert_id_peek();
        const int old_s[2] = {sp, sm};
        CDT4DManifold::SimpSpec new_specs[8]{};
        for (int skip = 0; skip < 4; ++skip) {
            int sub3[3]{}, q = 0;
            for (int mm = 0; mm < 4; ++mm) if (mm != skip) sub3[q++] = tet[mm];
            const int rvp[5] = {sub3[0], sub3[1], sub3[2], v_new, p_plus};
            const int rvm[5] = {p_minus, sub3[0], sub3[1], sub3[2], v_new};
            new_specs[skip] = m_s.make_spec(t, rvp, v_new, t);
            new_specs[4 + skip] = m_s.make_spec(tm, rvm, v_new, t);
        }
        const double dS_grav = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_g, v_new, nullptr, -1);
        const double K_new = 32.0 * gc1.sgeom[4].fem_w[0];
        const double v_dual_new = 1.6 * gc1.sgeom[4].v4;
        const double mH2 = p_dw.m_heavy * p_dw.m_heavy;
        const double zero_phi[15]{};
        const double dS_dw_all0 = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_dw, v_new, zero_phi, -1) - dS_grav;
        const double dS_dw_boundary = dS_dw_all0 - (-0.5 * 15.0 * std::log(v_dual_new));
        // Conditional RJ integral of exp(-dS_sc) given boundary geometry:
        // exp(-dS_dw_boundary) * (2*pi/8)^{1/2} * (2*pi/(8 + m_H^2))^{14/2}
        const double logZ_exact = -dS_dw_boundary
                                + 0.5 * 1.0 * std::log(2.0 * PI / 8.0)
                                + 0.5 * 14.0 * std::log(2.0 * PI / (8.0 + mH2));

        const double sig_l = 1.0 / std::sqrt(K_new);
        const double sig_h = 1.0 / std::sqrt(K_new + v_dual_new * mH2);
        Xoshiro256 rjrng;
        rjrng.seed(888889ULL);
        for (int it = 0; it < 200; ++it) {
            double phi_c[15]{}, log_q = 0.0;
            for (int k = 0; k < 15; ++k) {
                const double s = (k < 1) ? sig_l : sig_h;
                const double z = s * rjrng.next_normal();
                phi_c[k] = z;
                log_q += -0.5 * std::log(2.0 * PI * s * s) - 0.5 * (z * z) / (s * s);
            }
            const double dS_sc = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_dw, v_new, phi_c, -1) - dS_grav;
            rj_dw_exact_err = std::max(rj_dw_exact_err, std::abs((-log_q - dS_sc) - logZ_exact));
        }

        const double sh = m_s.heavy_shrink_factor(p_dw);
        const double sig_mc_l = 1.6, sig_mc_h = 1.6 * std::sqrt(sh);
        constexpr int N_MC = 20000;
        std::vector<double> ws(N_MC, 0.0);
        double w_max = -1e30;
        for (int it = 0; it < N_MC; ++it) {
            double phi_c[15]{}, log_q = 0.0;
            for (int k = 0; k < 15; ++k) {
                const double s = (k < 1) ? sig_mc_l : sig_mc_h;
                const double z = s * rjrng.next_normal();
                phi_c[k] = z;
                log_q += -0.5 * std::log(2.0 * PI * s * s) - 0.5 * (z * z) / (s * s);
            }
            const double dS_sc = m_s.eval_move_dS(old_s, 2, new_specs, 8, p_dw, v_new, phi_c, -1) - dS_grav;
            ws[it] = -log_q - dS_sc;
            w_max = std::max(w_max, ws[it]);
        }
        double sum_exp = 0.0;
        for (double w : ws) sum_exp += std::exp(w - w_max);
        const double logZ_mc = w_max + std::log(sum_exp / N_MC);
        rj_dw_mc_err = std::abs(logZ_mc - logZ_exact);
    }

    // 3. Symmetry invariance + checkpoint resume under DeWitt + heavy mass
    CDTParams pck;
    pck.slices = 10; pck.target_n41 = 400; pck.kappa0 = 9.0; pck.delta = 0.6; pck.kappa4 = 1.0;
    pck.alpha_R2 = 0.02; pck.n_fields = 15; pck.m_V = 0.8;
    pck.n_light = 1; pck.m_heavy = 3.0; pck.dewitt_measure = true; pck.guard = false;
    pck.phi_prop_sigma = 1.0;
    CDT4DManifold m_sym;
    m_sym.init_minimal_s3xs1(pck.slices, pck, 55559ULL);
    m_sym.grow_to_target(pck);
    const double s_orig = m_sym.full_action(pck);
    for (int v : m_sym.active_verts) m_sym.verts[v].slice = (m_sym.verts[v].slice + 3) % m_sym.T;
    for (int sid : m_sym.active_all) m_sym.simps[sid].slab = (m_sym.simps[sid].slab + 3) % m_sym.T;
    m_sym.rebuild_all_caches_after_load(pck);
    const double s_shift = m_sym.full_action(pck);
    for (int v : m_sym.active_verts) m_sym.verts[v].slice = (m_sym.T - 1 - m_sym.verts[v].slice + m_sym.T) % m_sym.T;
    for (int sid : m_sym.active_all) {
        Simp4& s = m_sym.simps[sid];
        s.slab = (m_sym.T - 2 - s.slab + m_sym.T) % m_sym.T;
        s.n_lo = 5 - s.n_lo;
        std::pair<int,int> p_all[5];
        for (int i = 0; i < 5; ++i) p_all[i] = {s.v[4 - i], s.nb[4 - i]};
        std::sort(p_all, p_all + s.n_lo, [](const auto& a, const auto& b){ return a.first < b.first; });
        std::sort(p_all + s.n_lo, p_all + 5, [](const auto& a, const auto& b){ return a.first < b.first; });
        for (int i = 0; i < 5; ++i) { s.v[i] = p_all[i].first; s.nb[i] = p_all[i].second; }
    }
    m_sym.rebuild_all_caches_after_load(pck);
    const double s_trev = m_sym.full_action(pck);
    for (int v : m_sym.active_verts) {
        for (int k = 0; k < pck.n_fields; ++k) m_sym.verts[v].phi[k] = -m_sym.verts[v].phi[k];
    }
    const double s_z2 = m_sym.full_action(pck);
    const double sym_inv_err = std::max({std::abs(s_shift - s_orig), std::abs(s_trev - s_orig), std::abs(s_z2 - s_orig)});

    std::vector<CDT4DManifold> rA(2), rB(2);
    rA[0].init_minimal_s3xs1(pck.slices, pck, 7011ULL); rA[1].init_minimal_s3xs1(pck.slices, pck, 7012ULL);
    rA[0].grow_to_target(pck); rA[1].grow_to_target(pck);
    std::vector<double> scr_ck(4096, 0.0);
    for (int sw = 0; sw < 15; ++sw) { rA[0].sweep(pck, scr_ck); rA[1].sweep(pck, scr_ck); }
    std::vector<double> ps(61, 0.0), v3a(pck.slices, 0.0);
    int pcnt = 0, csw = 15, mblk = 3, scnt = 1;
    fs::path tmp_ck = fs::temp_directory_path() / "cdt4d_bench_dewitt_ckpt.bin";
    save_cdt_checkpoint(tmp_ck, csw, mblk, scnt, pck, rA, ps, pcnt, v3a);
    int csw2 = 0, mblk2 = 0, scnt2 = 0;
    load_cdt_checkpoint(tmp_ck, csw2, mblk2, scnt2, pck, rB, ps, pcnt, v3a);
    std::error_code ec;
    fs::remove(tmp_ck, ec);
    for (int sw = 0; sw < 20; ++sw) {
        rA[0].sweep(pck, scr_ck); rA[1].sweep(pck, scr_ck);
        rB[0].sweep(pck, scr_ck); rB[1].sweep(pck, scr_ck);
    }
    const double resume_err = std::abs(rA[0].full_action(pck) - rB[0].full_action(pck))
                            + std::abs(rA[1].full_action(pck) - rB[1].full_action(pck))
                            + std::abs(rA[0].N4 - rB[0].N4) + std::abs(rA[1].N0 - rB[1].N0);

    // 4. Heavy-sector MC equipartition check: <S_heavy_kin + S_heavy_mass> / (0.5 * 14 * N0) -> 1.0
    double heavy_equipart_ratio = 0.0;
    {
        CDTParams peq;
        peq.slices = 10; peq.target_n41 = 400; peq.kappa0 = 11.0; peq.delta = 0.6; peq.kappa4 = 0.2;
        peq.alpha_R2 = 0.002; peq.n_fields = 15; peq.m_V = 0.15;
        peq.n_light = 1; peq.m_heavy = 4.0; peq.dewitt_measure = true; peq.guard = false;
        peq.step_phi = 1.6; peq.phi_prop_sigma = 1.75;
        CDT4DManifold meq;
        meq.init_minimal_s3xs1(peq.slices, peq, 424242ULL);
        meq.grow_to_target(peq);
        std::vector<double> screq(4096, 0.0);
        for (int sw = 1; sw <= 400; ++sw) {
            meq.sweep(peq, screq);
            if (sw <= 200 && (sw % 10 == 0)) {
                const double err = static_cast<double>(meq.N41 - peq.target_n41) / static_cast<double>(peq.target_n41);
                peq.kappa4 += std::clamp(0.22 * err, -0.08, 0.08);
            }
        }
        double ratio_sum = 0.0;
        constexpr int n_eq_meas = 300;
        for (int sw = 0; sw < n_eq_meas; ++sw) {
            meq.sweep_scalars(peq);
            double s_h = 0.0;
            meq.edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
                double d2 = 0.0;
                for (int k = 1; k < 15; ++k) {
                    const double df = meq.verts[ek.v[0]].phi[k] - meq.verts[ek.v[1]].phi[k];
                    d2 += df * df;
                }
                s_h += 0.5 * ei.fem_w * d2;
            });
            for (int v : meq.active_verts) {
                double h2 = 0.0;
                for (int k = 1; k < 15; ++k) h2 += meq.verts[v].phi[k] * meq.verts[v].phi[k];
                s_h += meq.verts[v].v_dual * 0.5 * peq.m_heavy * peq.m_heavy * h2;
            }
            ratio_sum += s_h / (0.5 * 14.0 * static_cast<double>(meq.N0));
        }
        heavy_equipart_ratio = ratio_sum / n_eq_meas;
    }

    std::cout << std::setprecision(12)
              << "{\n"
              << "  \"stress_dewitt\": {\"manifold_ok\": " << (manifold_ok ? 1 : 0) << ", \"all_7_acc\": " << all_7_acc
              << ", \"max_dS_err\": " << max_dS_err << ", \"max_rej_err\": " << max_rej_err
              << ", \"rebuild_err\": " << rebuild_err << ", \"max_sc_dS_err\": " << max_sc_dS_err
              << ", \"max_zm_dS_err\": " << max_zm_dS_err << ", \"acc_sc\": " << m.stats.acc_sc << ", \"acc_zm\": " << acc_zm_cnt
              << ", \"acc_cnt\": [" << m.stats.acc[0] << "," << m.stats.acc[1] << "," << m.stats.acc[2] << "," << m.stats.acc[3] << "," << m.stats.acc[4] << "," << m.stats.acc[5] << "," << m.stats.acc[6] << "]},\n"
              << "  \"rj_dewitt_bench\": {\"rj_dewitt_exact_err\": " << rj_dw_exact_err << ", \"rj_dewitt_mc_err\": " << rj_dw_mc_err << "},\n"
              << "  \"sym_inv_err\": " << sym_inv_err << ",\n"
              << "  \"resume_err\": " << resume_err << ",\n"
              << "  \"heavy_equipart_ratio\": " << heavy_equipart_ratio << "\n"
              << "}\n";
    return 0;
}

double bessel_i_series(int nu, double x) {
    // 25-term power series for modified Bessel function I_nu(x): sum_{m=0}^25 ((x/2)^{2m+nu}) / (m! * (m+nu)!)
    const double half_x = 0.5 * x;
    double term = 1.0;
    for (int k = 1; k <= nu; ++k) term *= half_x / static_cast<double>(k);
    double sum = term;
    const double hx2 = half_x * half_x;
    for (int m = 1; m <= 30; ++m) {
        term *= hx2 / (static_cast<double>(m) * static_cast<double>(m + nu));
        sum += term;
        if (term < 1e-16 * std::abs(sum)) break;
    }
    return sum;
}

int run_benchmarks_su2_ricci() {
    // 1. Quantum Ricci Benchmark: Flat periodic Z^4 (14^4 nodes) vs Positive-Curvature S^2 geodesic mesh (2562 vertices)
    std::vector<double> z4_mean, z4_se, sph_mean, sph_se;
    {
        const int L = 14;
        const int N = L * L * L * L;
        std::vector<int> row_off(N + 1, 0), adj(N * 8, 0);
        auto idx4 = [&](int x, int y, int z, int w) {
            return (((((x + L) % L) * L + ((y + L) % L)) * L + ((z + L) % L)) * L + ((w + L) % L));
        };
        for (int x = 0; x < L; ++x)
            for (int y = 0; y < L; ++y)
                for (int z = 0; z < L; ++z)
                    for (int w = 0; w < L; ++w) {
                        const int u = idx4(x, y, z, w);
                        row_off[u] = u * 8;
                        adj[u * 8 + 0] = idx4(x + 1, y, z, w);
                        adj[u * 8 + 1] = idx4(x - 1, y, z, w);
                        adj[u * 8 + 2] = idx4(x, y + 1, z, w);
                        adj[u * 8 + 3] = idx4(x, y - 1, z, w);
                        adj[u * 8 + 4] = idx4(x, y, z + 1, w);
                        adj[u * 8 + 5] = idx4(x, y, z - 1, w);
                        adj[u * 8 + 6] = idx4(x, y, z, w + 1);
                        adj[u * 8 + 7] = idx4(x, y, z, w - 1);
                    }
        row_off[N] = N * 8;
        CDT4DManifold::compute_quantum_ricci_on_graph(N, row_off, adj, 6, 16, 48, 4, 1111ULL, z4_mean, z4_se);
    }
    {
        // Build positive-curvature S^2 geodesic mesh (4-subdivided icosahedron, 2562 vertices)
        const double t_gold = 0.5 * (1.0 + std::sqrt(5.0));
        struct Pt3 { double x, y, z; };
        std::vector<Pt3> pts = {
            {-1, t_gold, 0}, {1, t_gold, 0}, {-1, -t_gold, 0}, {1, -t_gold, 0},
            {0, -1, t_gold}, {0, 1, t_gold}, {0, -1, -t_gold}, {0, 1, -t_gold},
            {t_gold, 0, -1}, {t_gold, 0, 1}, {-t_gold, 0, -1}, {-t_gold, 0, 1}
        };
        for (auto& p : pts) {
            const double inv = 1.0 / std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            p.x *= inv; p.y *= inv; p.z *= inv;
        }
        std::vector<std::array<int, 3>> tris = {
            {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
            {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
            {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
            {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}
        };
        for (int sub = 0; sub < 3; ++sub) {
            FlatHashMap<EdgeKey, int> mid_map;
            mid_map.clear(std::max<size_t>(1024, tris.size() * 4));
            auto get_mid = [&](int a, int b) {
                const EdgeKey ek = EdgeKey::make(a, b);
                const int* found = mid_map.find(ek);
                if (found) return *found;
                Pt3 m{0.5*(pts[a].x+pts[b].x), 0.5*(pts[a].y+pts[b].y), 0.5*(pts[a].z+pts[b].z)};
                const double inv = 1.0 / std::sqrt(m.x*m.x + m.y*m.y + m.z*m.z);
                m.x *= inv; m.y *= inv; m.z *= inv;
                const int id = static_cast<int>(pts.size());
                pts.push_back(m);
                mid_map.get_or_insert(ek) = id;
                return id;
            };
            std::vector<std::array<int, 3>> next_tris;
            next_tris.reserve(tris.size() * 4);
            for (const auto& f : tris) {
                const int a = get_mid(f[0], f[1]), b = get_mid(f[1], f[2]), c = get_mid(f[2], f[0]);
                next_tris.push_back({f[0], a, c});
                next_tris.push_back({f[1], b, a});
                next_tris.push_back({f[2], c, b});
                next_tris.push_back({a, b, c});
            }
            tris.swap(next_tris);
        }
        const int N = static_cast<int>(pts.size());
        std::vector<std::vector<int>> nbrs(N);
        for (const auto& f : tris) {
            for (int k = 0; k < 3; ++k) {
                const int u = f[k], v = f[(k + 1) % 3];
                if (std::find(nbrs[u].begin(), nbrs[u].end(), v) == nbrs[u].end()) nbrs[u].push_back(v);
                if (std::find(nbrs[v].begin(), nbrs[v].end(), u) == nbrs[v].end()) nbrs[v].push_back(u);
            }
        }
        std::vector<int> row_off(N + 1, 0), adj;
        for (int i = 0; i < N; ++i) {
            row_off[i + 1] = row_off[i] + static_cast<int>(nbrs[i].size());
            adj.insert(adj.end(), nbrs[i].begin(), nbrs[i].end());
        }
        CDT4DManifold::compute_quantum_ricci_on_graph(N, row_off, adj, 6, 40, 128, 4, 2222ULL, sph_mean, sph_se);
    }

    // 2. Dynamical SU(2) Gate 1-3 Benchmarks:
    // (a) Single-plaquette SU(2) exact Bessel I_2(beta)/I_1(beta) benchmark
    double su2_single_plaq_mc = 0.0, su2_single_plaq_exact = 0.0;
    {
        const double b_eff = 2.0;
        // Single SU(2) Wilson loop U = U1 U2 U3^dag is distributed as P(U) ~ exp(b_eff * ReTrHalf(U)),
        // whose expectation value is exact ratio I_2(b_eff) / I_1(b_eff).
        su2_single_plaq_exact = bessel_i_series(2, b_eff) / bessel_i_series(1, b_eff);
        Xoshiro256 lrng;
        lrng.seed(3333ULL);
        SU2Quat u1 = SU2Quat::identity(), u2 = SU2Quat::identity(), u3 = SU2Quat::identity();
        double psum = 0.0;
        const int n_therm = 5000, n_meas = 80000;
        for (int it = 0; it < n_therm + n_meas; ++it) {
            // Update u1 against staple u3 * u2^dag -> action term -b_eff * dot(u1, u3 * u2^dag)
            auto step_link = [&](SU2Quat& u, const SU2Quat& st) {
                const SU2Quat cand = SU2Quat::random_sym_step(lrng, 0.7).mul(u);
                double d_old = 0.0, d_new = 0.0;
                for (int m = 0; m < 4; ++m) { d_old += u.q[m] * st.q[m]; d_new += cand.q[m] * st.q[m]; }
                const double dS = -b_eff * (d_new - d_old);
                if (dS <= 0.0 || lrng.next_uniform01() < std::exp(-dS)) u = cand;
            };
            step_link(u1, u3.mul(u2.conj()));
            step_link(u2, u1.conj().mul(u3));
            step_link(u3, u1.mul(u2));
            if (it >= n_therm) psum += u1.mul(u2).mul(u3.conj()).re_tr_half();
        }
        su2_single_plaq_mc = psum / static_cast<double>(n_meas);
    }

    // (b) Full 4D CDT + DeWitt + R^2 + SU(2) differential incremental dS vs full_action, gauge invariance, and CDT4D03 resume
    double su2_gauge_inv_err = 0.0, su2_move_dS_err = 0.0, su2_sweep_dS_err = 0.0, su2_resume_err = 0.0;
    int su2_manifold_ok = 1;
    {
        CDTParams p;
        p.slices = 8; p.target_n41 = 350; p.kappa0 = 14.0; p.delta = 0.6; p.kappa4 = 0.4;
        p.alpha_R2 = 0.002; p.n_fields = 15; p.m_V = 0.15; p.n_light = 1; p.m_heavy = 4.0;
        p.dewitt_measure = true; p.guard = false; p.beta_su2 = 2.2; p.su2_sweeps = 1; p.su2_step = 0.45;
        CDT4DManifold m;
        m.init_minimal_s3xs1(p.slices, p, 4444ULL);
        m.grow_to_target(p);
        for (int sw = 0; sw < 25; ++sw) {
            std::vector<double> scr(2048, 0.0);
            m.sweep(p, scr);
        }
        // Gauge invariance: randomize g_v in SU(2) at every active vertex, transform U_{uv} -> g_u U_{uv} g_v^dag
        const double S_before_gt = m.full_action(p);
        std::vector<SU2Quat> gv(m.verts.size(), SU2Quat::identity());
        Xoshiro256 grng; grng.seed(5555ULL);
        for (int v : m.active_verts) gv[v] = SU2Quat::random_haar(grng);
        m.edge_map.for_each_mut([&](const EdgeKey& ek, EdgeInfo& ei) {
            ei.u = gv[ek.v[0]].mul(ei.u).mul(gv[ek.v[1]].conj());
        });
        su2_gauge_inv_err = std::abs(m.full_action(p) - S_before_gt);

        // Sweep SU(2) links differential check
        for (int it = 0; it < 5; ++it) {
            const double s1 = m.full_action(p);
            double ds_su2 = 0.0;
            m.sweep_su2_links(p, &ds_su2);
            const double s2 = m.full_action(p);
            su2_sweep_dS_err = std::max(su2_sweep_dS_err, std::abs(ds_su2 - (s2 - s1)));
        }

        // Incremental Pachner move eval_move_dS vs full_action over 1500 mixed attempts
        Xoshiro256 mrng; mrng.seed(6666ULL);
        for (int step = 0; step < 1500; ++step) {
            const double s1 = m.full_action(p);
            double mdS = 0.0;
            bool acc = false;
            const uint32_t mv = mrng.next_bound(7);
            if (mv == 0) acc = m.attempt_28(p, false, &mdS);
            else if (mv == 1) acc = m.attempt_82(p, &mdS);
            else if (mv == 2) acc = m.attempt_46(p, false, &mdS);
            else if (mv == 3) acc = m.attempt_64(p, &mdS);
            else if (mv == 4) acc = m.attempt_24(p, false, &mdS);
            else if (mv == 5) acc = m.attempt_42(p, &mdS);
            else acc = m.attempt_33(p, &mdS);
            const double s2 = m.full_action(p);
            if (acc) su2_move_dS_err = std::max(su2_move_dS_err, std::abs(mdS - (s2 - s1)));
        }
        if (!m.verify_manifold()) su2_manifold_ok = 0;

        // CDT4D03 binary checkpoint save/load exact trajectory equivalence
        std::vector<CDT4DManifold> rA(2), rB(2);
        rA[0].init_minimal_s3xs1(p.slices, p, 7001ULL); rA[1].init_minimal_s3xs1(p.slices, p, 7002ULL);
        rA[0].grow_to_target(p); rA[1].grow_to_target(p);
        std::vector<double> scr(4096, 0.0), ps(61, 0.0), v3a(p.slices, 0.0);
        for (int sw = 0; sw < 15; ++sw) { rA[0].sweep(p, scr); rA[1].sweep(p, scr); }
        fs::path tmp_ck = fs::temp_directory_path() / "cdt4d_bench_l2_su2_ckpt.bin";
        save_cdt_checkpoint(tmp_ck, 15, 2, 1, p, rA, ps, 0, v3a);
        int cs2 = 0, mb2 = 0, sc2 = 0, pc2 = 0;
        load_cdt_checkpoint(tmp_ck, cs2, mb2, sc2, p, rB, ps, pc2, v3a);
        std::error_code ec; fs::remove(tmp_ck, ec);
        for (int sw = 0; sw < 15; ++sw) {
            rA[0].sweep(p, scr); rA[1].sweep(p, scr);
            rB[0].sweep(p, scr); rB[1].sweep(p, scr);
        }
        su2_resume_err = std::abs(rA[0].full_action(p) - rB[0].full_action(p))
                       + std::abs(rA[1].full_action(p) - rB[1].full_action(p))
                       + std::abs(rA[0].N4 - rB[0].N4) + std::abs(rA[1].N0 - rB[1].N0);
    }

    // 3. Parallel Tempering exact identity-swap acceptance benchmark
    double pt_identity_acc = 0.0;
    {
        CDTParams ppt;
        ppt.slices = 6; ppt.target_n41 = 200; ppt.kappa0 = 2.2; ppt.delta = 0.6; ppt.kappa4 = 0.35;
        ppt.n_fields = 0; ppt.guard = false; ppt.replicas = 4;
        std::vector<CDT4DManifold> pr(4);
        for (int r = 0; r < 4; ++r) {
            pr[r].init_minimal_s3xs1(ppt.slices, ppt, 8100ULL + r);
            pr[r].grow_to_target(ppt);
        }
        Xoshiro256 ptrng; ptrng.seed(8888ULL);
        int att = 0, acc = 0;
        for (int it = 0; it < 20; ++it) {
            for (int r = 0; r < 3; ++r) {
                const double dk0 = 0.0, dk4 = 0.0;
                const double dS_sw = -dk0 * (pr[r + 1].N0 - pr[r].N0) + dk4 * (pr[r + 1].N4 - pr[r].N4);
                att++;
                if (dS_sw <= 0.0 || ptrng.next_uniform01() < std::exp(-dS_sw)) {
                    std::swap(pr[r], pr[r + 1]);
                    acc++;
                }
            }
        }
        pt_identity_acc = static_cast<double>(acc) / static_cast<double>(att);
    }

    std::ostringstream os;
    os << std::setprecision(12)
       << "{\n"
       << "  \"qricci_z4_flat_dbar_over_delta\": "; write_vec_json(os, z4_mean, 1);
    os << ",\n  \"qricci_s2_pos_dbar_over_delta\": "; write_vec_json(os, sph_mean, 1);
    os << ",\n  \"su2_single_plaq_exact_bessel\": " << su2_single_plaq_exact
       << ",\n  \"su2_single_plaq_mc\": " << su2_single_plaq_mc
       << ",\n  \"su2_single_plaq_rel_err\": " << std::abs(su2_single_plaq_mc - su2_single_plaq_exact) / std::max(1e-12, su2_single_plaq_exact)
       << ",\n  \"su2_gauge_inv_err\": " << su2_gauge_inv_err
       << ",\n  \"su2_sweep_dS_err\": " << su2_sweep_dS_err
       << ",\n  \"su2_move_dS_err\": " << su2_move_dS_err
       << ",\n  \"su2_manifold_ok\": " << su2_manifold_ok
       << ",\n  \"su2_resume_err\": " << su2_resume_err
       << ",\n  \"pt_identity_acc\": " << pt_identity_acc
       << "\n}\n";
    std::cout << os.str();
    return 0;
}

int run_benchmarks_u1() {
    // 1. Single-plaquette compact U(1) exact Bessel I_1(beta)/I_0(beta) benchmark
    double u1_single_plaq_mc = 0.0, u1_single_plaq_exact = 0.0;
    {
        const double b_eff = 2.0;
        u1_single_plaq_exact = bessel_i_series(1, b_eff) / bessel_i_series(0, b_eff);
        Xoshiro256 lrng;
        lrng.seed(9333ULL);
        double t1 = 0.0, t2 = 0.0, t3 = 0.0;
        double psum = 0.0;
        const int n_therm = 5000, n_meas = 100000;
        for (int it = 0; it < n_therm + n_meas; ++it) {
            auto step_u1 = [&](double& th, double phi_st) {
                const double cand = CDT4DManifold::wrap_pi(th + lrng.next_sym(1.0));
                const double dS = -b_eff * (std::cos(cand - phi_st) - std::cos(th - phi_st));
                if (dS <= 0.0 || lrng.next_uniform01() < std::exp(-dS)) th = cand;
            };
            step_u1(t1, t3 - t2);
            step_u1(t2, t3 - t1);
            step_u1(t3, t1 + t2);
            if (it >= n_therm) psum += std::cos(t1 + t2 - t3);
        }
        u1_single_plaq_mc = psum / static_cast<double>(n_meas);
    }

    // 2. Full 4D CDT + DeWitt + R^2 + compact U(1): gauge invariance, monopoles, Bianchi identity, dS, CDT4D04 resume
    double u1_gauge_inv_err = 0.0, u1_mon_gauge_err = 0.0;
    double u1_mon_int_err = 0.0;
    long long u1_mon_div_err = 0, u1_tet_count_err = 0;
    double u1_move_dS_err = 0.0, u1_sweep_dS_err = 0.0, u1_resume_err = 0.0;
    int u1_manifold_ok = 1;
    {
        CDTParams p;
        p.slices = 8; p.target_n41 = 350; p.kappa0 = 14.0; p.delta = 0.6; p.kappa4 = 0.4;
        p.alpha_R2 = 0.002; p.n_fields = 15; p.m_V = 0.15; p.n_light = 1; p.m_heavy = 4.0;
        p.dewitt_measure = true; p.guard = false;
        p.beta_u1 = 2.2; p.u1_sweeps = 1; p.u1_step = 0.90;
        CDT4DManifold m;
        m.init_minimal_s3xs1(p.slices, p, 9444ULL);
        m.grow_to_target(p);
        for (int sw = 0; sw < 25; ++sw) {
            std::vector<double> scr(2048, 0.0);
            m.sweep(p, scr);
        }

        // Exact DeGrand-Toussaint integer quantization & 4-simplex discrete Bianchi/Gauss conservation
        auto check_monopoles = [&](const CDT4DManifold& mf) {
            long long tet_cnt = 0;
            for (int sid : mf.active_all) {
                const Simp4& s = mf.simps[sid];
                int sv[5] = {s.v[0], s.v[1], s.v[2], s.v[3], s.v[4]};
                std::sort(sv, sv + 5);
                double simp_div = 0.0;
                for (int k = 0; k < 5; ++k) {
                    int fv[4]{}, qi = 0;
                    for (int j = 0; j < 5; ++j) if (j != k) fv[qi++] = sv[j];
                    const double phi = mf.u1_wrapped_plaq(fv[1], fv[2], fv[3])
                                     - mf.u1_wrapped_plaq(fv[0], fv[2], fv[3])
                                     + mf.u1_wrapped_plaq(fv[0], fv[1], fv[3])
                                     - mf.u1_wrapped_plaq(fv[0], fv[1], fv[2]);
                    const double qm = phi / (2.0 * PI);
                    const long long m_int = std::llround(qm);
                    u1_mon_int_err = std::max(u1_mon_int_err, std::abs(qm - static_cast<double>(m_int)));
                    const double sgn = (k % 2 == 0) ? 1.0 : -1.0;
                    simp_div += sgn * static_cast<double>(m_int);
                    if (sid < s.nb[k]) tet_cnt++;
                }
                u1_mon_div_err += std::llround(std::abs(simp_div));
            }
            const long long expected_tet = (5LL * static_cast<long long>(mf.N4)) / 2LL;
            u1_tet_count_err += std::abs(tet_cnt - expected_tet);
        };
        check_monopoles(m);

        // Local U(1) gauge transformation: theta_{uv} -> wrap_pi(theta_{uv} + chi_u - chi_v)
        const double S_before_gt = m.full_action(p);
        const double mon_before_gt = m.measure_observables(p).u1_monopole_dens;
        std::vector<double> chi(m.verts.size(), 0.0);
        Xoshiro256 grng; grng.seed(9555ULL);
        for (int v : m.active_verts) chi[v] = grng.next_sym(PI);
        m.edge_map.for_each_mut([&](const EdgeKey& ek, EdgeInfo& ei) {
            ei.u1_theta = CDT4DManifold::wrap_pi(ei.u1_theta + chi[ek.v[0]] - chi[ek.v[1]]);
        });
        u1_gauge_inv_err = std::abs(m.full_action(p) - S_before_gt);
        u1_mon_gauge_err = std::abs(m.measure_observables(p).u1_monopole_dens - mon_before_gt);
        check_monopoles(m);

        // Sweep U(1) links differential check
        for (int it = 0; it < 5; ++it) {
            const double s1 = m.full_action(p);
            double ds_u1 = 0.0;
            m.sweep_u1_links(p, &ds_u1);
            const double s2 = m.full_action(p);
            u1_sweep_dS_err = std::max(u1_sweep_dS_err, std::abs(ds_u1 - (s2 - s1)));
        }

        // Incremental Pachner move eval_move_dS vs full_action over 1500 mixed attempts
        Xoshiro256 mrng; mrng.seed(9666ULL);
        for (int step = 0; step < 1500; ++step) {
            const double s1 = m.full_action(p);
            double mdS = 0.0;
            bool acc = false;
            const uint32_t mv = mrng.next_bound(7);
            if (mv == 0) acc = m.attempt_28(p, false, &mdS);
            else if (mv == 1) acc = m.attempt_82(p, &mdS);
            else if (mv == 2) acc = m.attempt_46(p, false, &mdS);
            else if (mv == 3) acc = m.attempt_64(p, &mdS);
            else if (mv == 4) acc = m.attempt_24(p, false, &mdS);
            else if (mv == 5) acc = m.attempt_42(p, &mdS);
            else acc = m.attempt_33(p, &mdS);
            const double s2 = m.full_action(p);
            if (acc) u1_move_dS_err = std::max(u1_move_dS_err, std::abs(mdS - (s2 - s1)));
        }
        check_monopoles(m);
        if (!m.verify_manifold()) u1_manifold_ok = 0;

        // CDT4D04 binary checkpoint save/load exact trajectory equivalence
        std::vector<CDT4DManifold> rA(2), rB(2);
        rA[0].init_minimal_s3xs1(p.slices, p, 9701ULL); rA[1].init_minimal_s3xs1(p.slices, p, 9702ULL);
        rA[0].grow_to_target(p); rA[1].grow_to_target(p);
        std::vector<double> scr(4096, 0.0), ps(61, 0.0), v3a(p.slices, 0.0);
        for (int sw = 0; sw < 15; ++sw) { rA[0].sweep(p, scr); rA[1].sweep(p, scr); }
        fs::path tmp_ck = fs::temp_directory_path() / "cdt4d_bench_u1_ckpt.bin";
        save_cdt_checkpoint(tmp_ck, 15, 2, 1, p, rA, ps, 0, v3a);
        int cs2 = 0, mb2 = 0, sc2 = 0, pc2 = 0;
        load_cdt_checkpoint(tmp_ck, cs2, mb2, sc2, p, rB, ps, pc2, v3a);
        std::error_code ec; fs::remove(tmp_ck, ec);
        for (int sw = 0; sw < 15; ++sw) {
            rA[0].sweep(p, scr); rA[1].sweep(p, scr);
            rB[0].sweep(p, scr); rB[1].sweep(p, scr);
        }
        u1_resume_err = std::abs(rA[0].full_action(p) - rB[0].full_action(p))
                      + std::abs(rA[1].full_action(p) - rB[1].full_action(p))
                      + std::abs(rA[0].N4 - rB[0].N4) + std::abs(rA[1].N0 - rB[1].N0);
    }

    // 3. Simultaneous U(1) x SU(2) Electroweak check (action differential, sweeps, CDT4D04 resume)
    double ew_move_dS_err = 0.0, ew_sweep_dS_err = 0.0, ew_resume_err = 0.0;
    {
        CDTParams pew;
        pew.slices = 8; pew.target_n41 = 350; pew.kappa0 = 15.5; pew.delta = 0.6; pew.kappa4 = 0.4;
        pew.alpha_R2 = 0.002; pew.n_fields = 15; pew.m_V = 0.15; pew.n_light = 1; pew.m_heavy = 4.0;
        pew.dewitt_measure = true; pew.guard = false;
        pew.beta_su2 = 4.0; pew.su2_sweeps = 1; pew.su2_step = 0.35;
        pew.beta_u1 = 15.0; pew.u1_sweeps = 1; pew.u1_step = 0.55;
        CDT4DManifold mew;
        mew.init_minimal_s3xs1(pew.slices, pew, 9801ULL);
        mew.grow_to_target(pew);
        std::vector<double> scr(2048, 0.0);
        for (int sw = 0; sw < 15; ++sw) mew.sweep(pew, scr);
        for (int it = 0; it < 4; ++it) {
            const double s1 = mew.full_action(pew);
            double dsu2 = 0.0, du1 = 0.0;
            mew.sweep_su2_links(pew, &dsu2);
            mew.sweep_u1_links(pew, &du1);
            const double s2 = mew.full_action(pew);
            ew_sweep_dS_err = std::max(ew_sweep_dS_err, std::abs((dsu2 + du1) - (s2 - s1)));
        }
        Xoshiro256 mrng; mrng.seed(9802ULL);
        for (int step = 0; step < 1000; ++step) {
            const double s1 = mew.full_action(pew);
            double mdS = 0.0;
            bool acc = false;
            const uint32_t mv = mrng.next_bound(7);
            if (mv == 0) acc = mew.attempt_28(pew, false, &mdS);
            else if (mv == 1) acc = mew.attempt_82(pew, &mdS);
            else if (mv == 2) acc = mew.attempt_46(pew, false, &mdS);
            else if (mv == 3) acc = mew.attempt_64(pew, &mdS);
            else if (mv == 4) acc = mew.attempt_24(pew, false, &mdS);
            else if (mv == 5) acc = mew.attempt_42(pew, &mdS);
            else acc = mew.attempt_33(pew, &mdS);
            const double s2 = mew.full_action(pew);
            if (acc) ew_move_dS_err = std::max(ew_move_dS_err, std::abs(mdS - (s2 - s1)));
        }
        std::vector<CDT4DManifold> eA(2), eB(2);
        eA[0].init_minimal_s3xs1(pew.slices, pew, 9811ULL); eA[1].init_minimal_s3xs1(pew.slices, pew, 9812ULL);
        eA[0].grow_to_target(pew); eA[1].grow_to_target(pew);
        std::vector<double> ps(61, 0.0), v3a(pew.slices, 0.0);
        for (int sw = 0; sw < 10; ++sw) { eA[0].sweep(pew, scr); eA[1].sweep(pew, scr); }
        fs::path tmp_ck = fs::temp_directory_path() / "cdt4d_bench_ew_ckpt.bin";
        save_cdt_checkpoint(tmp_ck, 10, 1, 1, pew, eA, ps, 0, v3a);
        int cs2 = 0, mb2 = 0, sc2 = 0, pc2 = 0;
        load_cdt_checkpoint(tmp_ck, cs2, mb2, sc2, pew, eB, ps, pc2, v3a);
        std::error_code ec; fs::remove(tmp_ck, ec);
        for (int sw = 0; sw < 10; ++sw) {
            eA[0].sweep(pew, scr); eA[1].sweep(pew, scr);
            eB[0].sweep(pew, scr); eB[1].sweep(pew, scr);
        }
        ew_resume_err = std::abs(eA[0].full_action(pew) - eB[0].full_action(pew))
                      + std::abs(eA[1].full_action(pew) - eB[1].full_action(pew));
    }

    std::ostringstream os;
    os << std::setprecision(12)
       << "{\n"
       << "  \"u1_single_plaq_exact_bessel\": " << u1_single_plaq_exact
       << ",\n  \"u1_single_plaq_mc\": " << u1_single_plaq_mc
       << ",\n  \"u1_single_plaq_rel_err\": " << std::abs(u1_single_plaq_mc - u1_single_plaq_exact) / std::max(1e-12, u1_single_plaq_exact)
       << ",\n  \"u1_gauge_inv_err\": " << u1_gauge_inv_err
       << ",\n  \"u1_mon_gauge_err\": " << u1_mon_gauge_err
       << ",\n  \"u1_mon_int_err\": " << u1_mon_int_err
       << ",\n  \"u1_mon_div_err\": " << u1_mon_div_err
       << ",\n  \"u1_tet_count_err\": " << u1_tet_count_err
       << ",\n  \"u1_sweep_dS_err\": " << u1_sweep_dS_err
       << ",\n  \"u1_move_dS_err\": " << u1_move_dS_err
       << ",\n  \"u1_manifold_ok\": " << u1_manifold_ok
       << ",\n  \"u1_resume_err\": " << u1_resume_err
       << ",\n  \"ew_sweep_dS_err\": " << ew_sweep_dS_err
       << ",\n  \"ew_move_dS_err\": " << ew_move_dS_err
       << ",\n  \"ew_resume_err\": " << ew_resume_err
       << "\n}\n";
    std::cout << os.str();
    return 0;
}

int run_qricci_mode(const fs::path& ckpt_path, const fs::path& out_path, int delta_max, int n_pairs, int n_threads) {
    CdtCkptHeader hdr{};
    if (!inspect_cdt_ckpt_header(ckpt_path, hdr)) {
        std::cerr << "Failed to read checkpoint header: " << ckpt_path << "\n";
        return 1;
    }
    CDTParams prm;
    prm.slices = hdr.T;
    prm.replicas = hdr.replicas;
    prm.n_fields = hdr.n_fields;
    prm.kappa4 = hdr.kappa4;
    if (std::memcmp(hdr.magic, "CDT4D03", 8) == 0) prm.beta_su2 = 1.0;
    if (std::memcmp(hdr.magic, "CDT4D04", 8) == 0) { prm.beta_su2 = 1.0; prm.beta_u1 = 1.0; }
    std::vector<CDT4DManifold> reps(prm.replicas);
    int csw = 0, mblk = 0, scnt = 0, pcnt = 0;
    std::vector<double> ps, v3a;
    if (!load_cdt_checkpoint(ckpt_path, csw, mblk, scnt, prm, reps, ps, pcnt, v3a)) {
        std::cerr << "Failed to load checkpoint: " << ckpt_path << "\n";
        return 1;
    }
    std::vector<std::vector<double>> rep_means(prm.replicas);
    for (int r = 0; r < prm.replicas; ++r) {
        std::vector<double> mvec, svec;
        reps[r].measure_quantum_ricci(delta_max, n_pairs, n_threads, mvec, svec, 9001ULL + r);
        rep_means[r] = std::move(mvec);
    }
    std::vector<double> mean_d(delta_max + 1, 0.0), se_d(delta_max + 1, 0.0);
    for (int d = 1; d <= delta_max; ++d) {
        double sm = 0.0;
        for (int r = 0; r < prm.replicas; ++r) sm += rep_means[r][d];
        mean_d[d] = sm / prm.replicas;
        if (prm.replicas >= 2) {
            double ss = 0.0;
            for (int r = 0; r < prm.replicas; ++r) ss += (rep_means[r][d] - mean_d[d]) * (rep_means[r][d] - mean_d[d]);
            se_d[d] = std::sqrt(ss / (static_cast<double>(prm.replicas) * (prm.replicas - 1)));
        }
    }
    std::ostringstream os;
    os << std::setprecision(10) << "{\n"
       << "  \"ckpt\": \"" << json_escape_str(ckpt_path.filename().string()) << "\",\n"
       << "  \"sweep\": " << csw << ", \"slices\": " << prm.slices << ", \"replicas\": " << prm.replicas << ",\n"
       << "  \"N4_rep0\": " << reps[0].N4 << ", \"N0_rep0\": " << reps[0].N0 << ",\n"
       << "  \"delta_max\": " << delta_max << ", \"n_pairs_per_rep\": " << n_pairs << ",\n"
       << "  \"dbar_over_delta_mean\": "; write_vec_json(os, mean_d, 1);
    os << ",\n  \"dbar_over_delta_se\": "; write_vec_json(os, se_d, 1);
    os << "\n}\n";
    if (!out_path.empty()) write_file_atomic(out_path, os.str());
    std::cout << os.str();
    return 0;
}

int run_export_complex_mode(const fs::path& ckpt_path, const fs::path& out_path) {
    CdtCkptHeader hdr{};
    if (!inspect_cdt_ckpt_header(ckpt_path, hdr)) {
        std::cerr << "Failed to inspect checkpoint: " << ckpt_path << "\n";
        return 1;
    }
    CDTParams prm;
    prm.slices = hdr.T;
    prm.replicas = hdr.replicas;
    prm.n_fields = hdr.n_fields;
    prm.kappa4 = hdr.kappa4;
    if (std::memcmp(hdr.magic, "CDT4D03", 8) == 0) prm.beta_su2 = 1.0;
    if (std::memcmp(hdr.magic, "CDT4D04", 8) == 0) { prm.beta_su2 = 1.0; prm.beta_u1 = 1.0; }
    std::vector<CDT4DManifold> reps(prm.replicas);
    int csw = 0, mblk = 0, scnt = 0, pcnt = 0;
    std::vector<double> ps, v3a;
    if (!load_cdt_checkpoint(ckpt_path, csw, mblk, scnt, prm, reps, ps, pcnt, v3a)) {
        std::cerr << "Failed to load checkpoint: " << ckpt_path << "\n";
        return 1;
    }
    const CDT4DManifold& m = reps[0];
    std::vector<int> v_remap(m.verts.size(), -1);
    for (int idx = 0; idx < static_cast<int>(m.active_verts.size()); ++idx) {
        v_remap[m.active_verts[idx]] = idx;
    }
    struct HingeComb {
        int is_sp = 0;
        int m41_tlpair = 0, m41_sppair = 0;
        int m32_hi_tl = 0, m32_lo_sp = 0, m32_cross = 0;
    };
    FlatHashMap<TriKey, HingeComb> hcomb;
    hcomb.clear(std::max<size_t>(4096, m.tri_map.size() * 2));
    for (int sid : m.active_all) {
        const Simp4& s = m.simps[sid];
        for (int p = 0; p < 10; ++p) {
            const TriKey hk = CDT4DManifold::hinge_key_of(s, p);
            HingeComb& hc = hcomb.get_or_insert(hk);
            hc.is_sp = (m.verts[hk.v[0]].slice == m.verts[hk.v[1]].slice && m.verts[hk.v[1]].slice == m.verts[hk.v[2]].slice) ? 1 : 0;
            const int a = PAIR_A[p], b = PAIR_B[p];
            const bool a_lo = (a < s.n_lo), b_lo = (b < s.n_lo);
            if (s.n_lo == 4 || s.n_lo == 1) {
                if (a_lo == b_lo) hc.m41_sppair++;
                else hc.m41_tlpair++;
            } else {
                if (a_lo != b_lo) {
                    hc.m32_cross++;
                } else {
                    const bool on_maj = (s.n_lo == 3) ? a_lo : !a_lo;
                    if (on_maj) hc.m32_lo_sp++;
                    else hc.m32_hi_tl++;
                }
            }
        }
    }

    std::ostringstream os;
    os << std::setprecision(12) << "{\n"
       << "  \"sweep\": " << csw << ", \"slices\": " << prm.slices << ",\n"
       << "  \"N0\": " << m.N0 << ", \"N41\": " << m.N41 << ", \"N32\": " << m.N32 << ", \"N4\": " << m.N4 << ",\n"
       << "  \"simplices\": [";
    for (size_t i = 0; i < m.active_all.size(); ++i) {
        if (i > 0) os << ",";
        const Simp4& s = m.simps[m.active_all[i]];
        os << "[" << v_remap[s.v[0]] << "," << v_remap[s.v[1]] << "," << v_remap[s.v[2]] << "," << v_remap[s.v[3]] << "," << v_remap[s.v[4]] << "]";
    }
    os << "],\n  \"hinges\": [";
    bool first_h = true;
    hcomb.for_each([&](const TriKey&, const HingeComb& hc) {
        if (!first_h) os << ",";
        first_h = false;
        os << "[" << hc.is_sp << "," << hc.m41_tlpair << "," << hc.m41_sppair << ","
           << hc.m32_hi_tl << "," << hc.m32_lo_sp << "," << hc.m32_cross << "]";
    });
    os << "],\n  \"su2_edges\": [";
    if (prm.beta_su2 > 0.0) {
        bool first_e = true;
        m.edge_map.for_each([&](const EdgeKey& ek, const EdgeInfo& ei) {
            if (!first_e) os << ",";
            first_e = false;
            os << "[" << v_remap[ek.v[0]] << "," << v_remap[ek.v[1]] << ","
               << ei.u.q[0] << "," << ei.u.q[1] << "," << ei.u.q[2] << "," << ei.u.q[3] << "]";
        });
    }
    os << "]\n}\n";
    if (!out_path.empty()) write_file_atomic(out_path, os.str());
    return 0;
}

int run_production(CDTParams prm, const fs::path& out_dir, bool resume,
                   const std::vector<double>& pt_kappa0 = {}, int pt_every = 10, bool reset_sweep = false) {
    const bool use_pt = !pt_kappa0.empty();
    if (use_pt && static_cast<int>(pt_kappa0.size()) != prm.replicas) {
        std::cerr << "Parallel tempering kappa0 list length (" << pt_kappa0.size()
                  << ") must equal --replicas (" << prm.replicas << ")\n";
        return 1;
    }
    std::signal(SIGINT, on_sig_cdt);
    std::signal(SIGTERM, on_sig_cdt);
    fs::create_directories(out_dir / "snapshots");

    std::vector<CDT4DManifold> reps(prm.replicas);
    int current_sweep = 0, meas_blocks = 0, snap_count = 0, pret_count = 0;
    std::vector<double> pret_sum(prm.sd_max + 1, 0.0), v3_al_sum(prm.slices, 0.0);
    fs::path ckpt_path = out_dir / "checkpoint.bin";
    bool resumed_ok = false;
    const double cli_k4 = prm.kappa4;
    if (resume && fs::exists(ckpt_path)) {
        resumed_ok = load_cdt_checkpoint(ckpt_path, current_sweep, meas_blocks, snap_count, prm, reps, pret_sum, pret_count, v3_al_sum);
        if (resumed_ok && prm.keep_cli_kappa4) prm.kappa4 = cli_k4;
        if (resumed_ok && reset_sweep) {
            current_sweep = 0;
            meas_blocks = 0;
            snap_count = 0;
            pret_count = 0;
            std::fill(pret_sum.begin(), pret_sum.end(), 0.0);
            std::fill(v3_al_sum.begin(), v3_al_sum.end(), 0.0);
            for (auto& r : reps) {
                r.att_hmc = r.acc_hmc = r.cnt_hmc_diag = 0;
                r.sum_hmc_exp_mdH = r.sum_hmc_cg_iters = 0.0;
                r.att_f_vp = r.acc_f_vp = r.att_f_rj28 = r.acc_f_rj28 = 0;
                r.stats = MoveStats{};
            }
        }
        if (resumed_ok && static_cast<int>(pret_sum.size()) != prm.sd_max + 1) {
            pret_sum.assign(prm.sd_max + 1, 0.0);
            pret_count = 0;
        }
    }
    if (!resumed_ok) {
        const int n_init_workers = std::min(prm.threads, prm.replicas);
        std::vector<std::thread> pool;
        for (int w = 0; w < n_init_workers; ++w) {
            pool.emplace_back([&, w]() {
                for (int r = w; r < prm.replicas; r += n_init_workers) {
                    reps[r].init_minimal_s3xs1(prm.slices, prm, prm.seed + static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL);
                    reps[r].grow_to_target(prm);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    {
        std::string backend_tag = "CPU-C++20";
#ifdef CDT4D_CUDA
        std::string gpu_dev;
        if (prm.use_gpu && cdt4d_cuda_available(&gpu_dev)) {
            backend_tag = "CPU+CUDA-FP64 (" + gpu_dev + ")";
        }
#elif defined(CDT4D_METAL)
        std::string gpu_dev;
        if (prm.use_gpu && cdt4d_metal_available(&gpu_dev)) {
            backend_tag = "CPU+Metal-DF64 (" + gpu_dev + ")";
        }
#endif
        std::ostringstream ms;
        ms << std::setprecision(10)
           << "{\n  \"run_id\": \"" << prm.run_id << "\",\n"
           << "  \"backend\": \"" << json_escape_str(backend_tag) << "\",\n"
           << "  \"epistemic_note\": \"Euclideanized 4D CDT topology-changing Pachner simulation; S^4 volume profiles and spectral dimensions are non-perturbative lattice observables, not physical late-time cosmology.\",\n"
           << "  \"slices\": " << prm.slices << ", \"target_n41\": " << prm.target_n41 << ",\n"
           << "  \"kappa0\": " << prm.kappa0 << ", \"delta\": " << prm.delta << ", \"eps_vol\": " << prm.eps_vol << ",\n"
           << "  \"alpha_E\": " << prm.alpha_E << ", \"alpha_R2\": " << prm.alpha_R2 << ", \"n_fields\": " << prm.n_fields << ", \"m_V\": " << prm.m_V << ",\n"
           << "  \"n_light\": " << prm.n_light << ", \"m_heavy\": " << prm.m_heavy << ", \"dewitt_measure\": " << (prm.dewitt_measure ? "true" : "false") << ", \"guard\": " << (prm.guard ? 1 : 0) << ",\n"
           << "  \"beta_su2\": " << prm.beta_su2 << ", \"su2_sweeps\": " << prm.su2_sweeps
           << ", \"beta_u1\": " << prm.beta_u1 << ", \"u1_sweeps\": " << prm.u1_sweeps
           << ", \"beta_su3\": " << prm.beta_su3 << ", \"su3_sweeps\": " << prm.su3_sweeps
           << ", \"higgs_on\": " << (prm.higgs_on ? "true" : "false")
           << ", \"higgs_kappa\": " << prm.higgs_kappa << ", \"higgs_m2\": " << prm.higgs_m2 << ", \"higgs_lambda\": " << prm.higgs_lambda
           << ", \"c2_cmc\": " << prm.c2_cmc
           << ", \"use_heatbath\": " << (prm.use_heatbath ? "true" : "false")
           << ", \"hb_rjmcmc\": " << (prm.hb_rjmcmc ? "true" : "false")
           << ", \"fermion_on\": " << (prm.fermion_on ? "true" : "false")
           << ", \"fermion_mass\": " << prm.fermion_mass
           << ", \"fermion_nf\": " << prm.fermion_nf
           << ", \"fermion_hmc_steps\": " << prm.fermion_hmc_steps
           << ", \"fermion_hmc_tau\": " << prm.fermion_hmc_tau
           << ", \"fermion_pachner_block\": " << prm.fermion_pachner_block
           << ", \"fermion_vp_blocks\": " << prm.fermion_vp_blocks
           << ", \"fermion_rjmcmc_28\": " << prm.fermion_rjmcmc_28
           << ", \"use_pt\": " << (use_pt ? "true" : "false") << ",\n"
           << "  \"replicas\": " << prm.replicas << ", \"therm_sweeps\": " << prm.therm_sweeps << ", \"total_sweeps\": " << prm.total_sweeps << "\n}\n";
        write_file_atomic(out_dir / "meta.json", ms.str());
    }
    if (!resumed_ok || reset_sweep) {
        std::ofstream trunc_h(out_dir / "history.jsonl", std::ios::trunc);
    } else if (fs::exists(out_dir / "history.jsonl")) {
        std::ifstream h_in(out_dir / "history.jsonl");
        std::ostringstream h_keep;
        std::string line;
        while (std::getline(h_in, line)) {
            const size_t pos = line.find("\"sweep\":");
            if (pos != std::string::npos) {
                try {
                    const int sw = std::stoi(line.substr(pos + 8));
                    if (sw <= current_sweep) h_keep << line << "\n";
                } catch (...) {}
            }
        }
        write_file_atomic(out_dir / "history.jsonl", h_keep.str());
    }

    auto t_start = std::chrono::steady_clock::now();
    const int adapt_end = prm.adapt_k4 ? (prm.therm_sweeps / 2) : 0;
    const fs::path ctrl_path = out_dir / "control.json";
    std::string cur_pause_reason;

    std::vector<double> pt_k0 = use_pt ? pt_kappa0 : std::vector<double>(prm.replicas, prm.kappa0);
    std::vector<double> pt_k4(prm.replicas, prm.kappa4);
    bool pt_k4_smoothed = false;
    std::vector<int> pt_walker(prm.replicas), walker_end(prm.replicas, 0);
    for (int r = 0; r < prm.replicas; ++r) pt_walker[r] = r;
    if (prm.replicas >= 2) {
        walker_end[0] = -1;
        walker_end[prm.replicas - 1] = +1;
    }
    std::vector<long long> pt_att(std::max(1, prm.replicas - 1), 0), pt_acc(std::max(1, prm.replicas - 1), 0);
    long long pt_half_trips = 0;
    Xoshiro256 pt_rng;
    pt_rng.seed(prm.seed ^ 0xA5A5A5A55A5A5A5AULL);

    auto emit_block = [&](bool do_snap, bool do_ds, bool append_hist, const std::string& state, const std::string& pause_reason = "") {
        std::vector<CDT4DManifold::Observables> obs(prm.replicas);
        double m_n0 = 0, m_n41 = 0, m_n32 = 0, m_n4 = 0, m_r = 0, m_r2 = 0, m_s = 0, m_mo = 0, m_ph = 0, m_mg = 0, m_pl = 0, m_psp = 0, m_ptl = 0;
        double m_u1sp = 0, m_u1tl = 0, m_u1all = 0, m_u1mon = 0;
        double m_s3sp = 0, m_s3tl = 0, m_s3all = 0, m_h2 = 0, m_h4 = 0, m_hcorr = 0;
        double m_cmc = 0;
        std::vector<double> r_n0(prm.replicas), r_n41(prm.replicas), r_n32(prm.replicas), r_r2(prm.replicas), r_ph(prm.replicas), r_mo(prm.replicas), r_s(prm.replicas), r_psp(prm.replicas), r_ptl(prm.replicas);
        std::vector<double> r_u1sp(prm.replicas), r_u1tl(prm.replicas), r_u1all(prm.replicas), r_u1mon(prm.replicas);
        std::vector<double> r_s3sp(prm.replicas), r_s3tl(prm.replicas), r_s3all(prm.replicas), r_h2(prm.replicas), r_hcorr(prm.replicas), r_cmc(prm.replicas);
        std::vector<double> v3_ens_al(prm.slices, 0.0);
        for (int r = 0; r < prm.replicas; ++r) {
            CDTParams p_r = prm;
            p_r.kappa0 = pt_k0[r];
            p_r.kappa4 = pt_k4[r];
            obs[r] = reps[r].measure_observables(p_r);
            m_n0 += obs[r].N0; m_n41 += obs[r].N41; m_n32 += obs[r].N32; m_n4 += obs[r].N4;
            m_r += obs[r].mean_R; m_r2 += obs[r].mean_R2; m_s += obs[r].S_tot; m_mo += obs[r].max_vert_order;
            m_ph += obs[r].mean_phi; m_mg += obs[r].mag_phi; m_pl += obs[r].plateau_frac;
            m_psp += obs[r].mean_plaq_sp; m_ptl += obs[r].mean_plaq_tl;
            m_u1sp += obs[r].u1_plaq_sp; m_u1tl += obs[r].u1_plaq_tl;
            m_u1all += obs[r].u1_plaq_all; m_u1mon += obs[r].u1_monopole_dens;
            m_s3sp += obs[r].su3_plaq_sp; m_s3tl += obs[r].su3_plaq_tl; m_s3all += obs[r].su3_plaq_all;
            m_h2 += obs[r].higgs_norm2; m_h4 += obs[r].higgs_norm4; m_hcorr += obs[r].higgs_link_corr;
            m_cmc += obs[r].cmc_theta2_mean;
            r_n0[r] = obs[r].N0; r_n41[r] = obs[r].N41; r_n32[r] = obs[r].N32;
            r_r2[r] = obs[r].mean_R2; r_ph[r] = obs[r].mean_phi; r_mo[r] = obs[r].max_vert_order; r_s[r] = obs[r].S_tot;
            r_psp[r] = obs[r].mean_plaq_sp; r_ptl[r] = obs[r].mean_plaq_tl;
            r_u1sp[r] = obs[r].u1_plaq_sp; r_u1tl[r] = obs[r].u1_plaq_tl;
            r_u1all[r] = obs[r].u1_plaq_all; r_u1mon[r] = obs[r].u1_monopole_dens;
            r_s3sp[r] = obs[r].su3_plaq_sp; r_s3tl[r] = obs[r].su3_plaq_tl; r_s3all[r] = obs[r].su3_plaq_all;
            r_h2[r] = obs[r].higgs_norm2; r_hcorr[r] = obs[r].higgs_link_corr;
            for (int t = 0; t < prm.slices; ++t) v3_ens_al[t] += obs[r].v3_aligned[t];
        }
        const double invR = 1.0 / prm.replicas;
        m_n0 *= invR; m_n41 *= invR; m_n32 *= invR; m_n4 *= invR;
        m_r *= invR; m_r2 *= invR; m_s *= invR; m_mo *= invR; m_ph *= invR; m_mg *= invR; m_pl *= invR;
        m_psp *= invR; m_ptl *= invR;
        m_u1sp *= invR; m_u1tl *= invR; m_u1all *= invR; m_u1mon *= invR;
        m_s3sp *= invR; m_s3tl *= invR; m_s3all *= invR;
        m_h2 *= invR; m_h4 *= invR; m_hcorr *= invR;
        m_cmc *= invR;
        for (int t = 0; t < prm.slices; ++t) v3_ens_al[t] *= invR;

        if (current_sweep > prm.therm_sweeps && append_hist) {
            meas_blocks++;
            for (int t = 0; t < prm.slices; ++t) v3_al_sum[t] += v3_ens_al[t];
        }

        if (do_ds) {
            std::vector<std::vector<double>> rep_pr(prm.replicas);
            int nw = std::min(prm.threads, prm.replicas);
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) {
                pool.emplace_back([&, w]() {
                    for (int r = w; r < prm.replicas; r += nw) rep_pr[r] = reps[r].measure_return_prob(prm.sd_max, prm.sd_origins, prm.use_gpu);
                });
            }
            for (auto& th : pool) th.join();
            if (current_sweep > prm.therm_sweeps) {
                if (pret_count == 0) std::fill(pret_sum.begin(), pret_sum.end(), 0.0);
                for (int sig = 1; sig <= prm.sd_max; ++sig) {
                    double s = 0.0;
                    for (int r = 0; r < prm.replicas; ++r) s += rep_pr[r][sig];
                    pret_sum[sig] += s * invR;
                }
                pret_count++;
            } else if (pret_count == 0) {
                for (int sig = 1; sig <= prm.sd_max; ++sig) {
                    double s = 0.0;
                    for (int r = 0; r < prm.replicas; ++r) s += rep_pr[r][sig];
                    pret_sum[sig] = s * invR;
                }
            }
        }

        std::vector<double> pret_mean(prm.sd_max + 1, 0.0), ds_prof(prm.sd_max + 1, 0.0);
        const double pd = (pret_count > 0) ? static_cast<double>(pret_count) : 1.0;
        if (pret_sum.size() > 1 && pret_sum[1] > 0.0) {
            for (int s = 1; s <= prm.sd_max; ++s) pret_mean[s] = pret_sum[s] / pd;
            for (int s = 2; s <= prm.sd_max; ++s) {
                if (pret_mean[s - 1] > 0.0 && pret_mean[s] > 0.0) {
                    const double dl = std::log(static_cast<double>(s)) - std::log(static_cast<double>(s - 1));
                    ds_prof[s] = -2.0 * (std::log(pret_mean[s]) - std::log(pret_mean[s - 1])) / dl;
                }
            }
        }
        std::vector<double> ds_60(ds_prof.begin(), ds_prof.begin() + std::min<size_t>(ds_prof.size(), 61));
        std::vector<double> pr_60(pret_mean.begin(), pret_mean.begin() + std::min<size_t>(pret_mean.size(), 61));

        if (do_snap) {
            snap_count++;
            char fn[64];
            std::snprintf(fn, sizeof(fn), "snap_%06d.json", snap_count);
            std::ostringstream ss;
            ss << std::setprecision(10) << "{\n"
               << "  \"snap_index\": " << snap_count << ", \"sweep\": " << current_sweep << ", \"sd_max\": " << prm.sd_max << ",\n"
               << "  \"N0\": " << m_n0 << ", \"N41\": " << m_n41 << ", \"N32\": " << m_n32 << ", \"N4\": " << m_n4 << ",\n"
               << "  \"mean_R\": " << m_r << ", \"mean_R2\": " << m_r2 << ", \"max_vert_order\": " << m_mo << ",\n"
               << "  \"mean_phi\": " << m_ph << ", \"mag_phi\": " << m_mg << ", \"plateau_frac\": " << m_pl << ",\n"
               << "  \"kappa4\": " << prm.kappa4 << ",\n"
               << "  \"v3_raw_r0\": "; write_vec_json(ss, obs[0].v3_raw);
            ss << ",\n  \"v3_aligned_r0\": "; write_vec_json(ss, obs[0].v3_aligned);
            ss << ",\n  \"v3_aligned_ens\": "; write_vec_json(ss, v3_ens_al);
            ss << ",\n  \"ds_profile_2_to_60\": "; write_vec_json(ss, ds_60, 2);
            ss << ",\n  \"ds_profile_2_to_max\": "; write_vec_json(ss, ds_prof, 2);
            ss << "\n}\n";
            write_file_atomic(out_dir / "snapshots" / fn, ss.str());
        }

        if (append_hist) {
            std::ostringstream hs;
            hs << std::setprecision(9)
               << "{\"sweep\":" << current_sweep
               << ",\"phase\":\"" << (current_sweep <= adapt_end ? "therm_adapt" : (current_sweep <= prm.therm_sweeps ? "therm_fixed" : "production")) << "\""
               << ",\"N0\":" << m_n0 << ",\"N41\":" << m_n41 << ",\"N32\":" << m_n32 << ",\"N4\":" << m_n4
               << ",\"mean_R\":" << m_r << ",\"mean_R2\":" << m_r2 << ",\"max_vert_order\":" << m_mo
               << ",\"mean_phi\":" << m_ph << ",\"mag_phi\":" << m_mg << ",\"S_tot\":" << m_s
               << ",\"kappa4\":" << prm.kappa4
               << ",\"rep_N0\":"; write_vec_json(hs, r_n0);
            hs << ",\"rep_N41\":"; write_vec_json(hs, r_n41);
            hs << ",\"rep_N32\":"; write_vec_json(hs, r_n32);
            hs << ",\"rep_R2\":"; write_vec_json(hs, r_r2);
            hs << ",\"rep_phi\":"; write_vec_json(hs, r_ph);
            hs << ",\"rep_max_ord\":"; write_vec_json(hs, r_mo);
            hs << ",\"rep_S_tot\":"; write_vec_json(hs, r_s);
            if (prm.beta_su2 > 0.0) {
                hs << ",\"mean_plaq_sp\":" << m_psp << ",\"mean_plaq_tl\":" << m_ptl
                   << ",\"rep_plaq_sp\":"; write_vec_json(hs, r_psp);
                hs << ",\"rep_plaq_tl\":"; write_vec_json(hs, r_ptl);
            }
            if (prm.beta_u1 > 0.0) {
                hs << ",\"u1_plaq_sp\":" << m_u1sp << ",\"u1_plaq_tl\":" << m_u1tl
                   << ",\"u1_plaq_all\":" << m_u1all << ",\"u1_monopole_dens\":" << m_u1mon
                   << ",\"rep_u1_psp\":"; write_vec_json(hs, r_u1sp);
                hs << ",\"rep_u1_ptl\":"; write_vec_json(hs, r_u1tl);
                hs << ",\"rep_u1_pall\":"; write_vec_json(hs, r_u1all);
                hs << ",\"rep_u1_mon\":"; write_vec_json(hs, r_u1mon);
            }
            hs << ",\"cmc_theta2_mean\":" << m_cmc << ",\"rep_cmc_theta2\":"; write_vec_json(hs, r_cmc);
            if (prm.beta_su3 > 0.0) {
                hs << ",\"su3_plaq_sp\":" << m_s3sp << ",\"su3_plaq_tl\":" << m_s3tl << ",\"su3_plaq_all\":" << m_s3all
                   << ",\"rep_su3_psp\":"; write_vec_json(hs, r_s3sp);
                hs << ",\"rep_su3_ptl\":"; write_vec_json(hs, r_s3tl);
                hs << ",\"rep_su3_pall\":"; write_vec_json(hs, r_s3all);
            }
            if (prm.higgs_on) {
                hs << ",\"higgs_norm2\":" << m_h2 << ",\"higgs_norm4\":" << m_h4 << ",\"higgs_link_corr\":" << m_hcorr
                   << ",\"rep_h2\":"; write_vec_json(hs, r_h2);
                hs << ",\"rep_hcorr\":"; write_vec_json(hs, r_hcorr);
            }
            if (prm.fermion_on) {
                double m_pbp = 0.0, m_hacc = 0.0, m_hexp = 0.0, m_vp = 0.0, m_rj = 0.0, m_cg = 0.0;
                for (int r = 0; r < prm.replicas; ++r) {
                    m_pbp += reps[r].last_ferm_pbp;
                    m_hacc += (reps[r].att_hmc > 0) ? (static_cast<double>(reps[r].acc_hmc) / reps[r].att_hmc) : 0.0;
                    m_hexp += (reps[r].cnt_hmc_diag > 0) ? (reps[r].sum_hmc_exp_mdH / reps[r].cnt_hmc_diag) : 1.0;
                    m_cg += (reps[r].cnt_hmc_diag > 0) ? (reps[r].sum_hmc_cg_iters / reps[r].cnt_hmc_diag) : 0.0;
                    m_vp += (reps[r].att_f_vp > 0) ? (static_cast<double>(reps[r].acc_f_vp) / reps[r].att_f_vp) : 0.0;
                    m_rj += (reps[r].att_f_rj28 > 0) ? (static_cast<double>(reps[r].acc_f_rj28) / reps[r].att_f_rj28) : 0.0;
                }
                hs << ",\"ferm_pbp\":" << (m_pbp * invR)
                   << ",\"ferm_hmc_acc\":" << (m_hacc * invR)
                   << ",\"ferm_exp_mdH\":" << (m_hexp * invR)
                   << ",\"ferm_cg_iters\":" << (m_cg * invR)
                   << ",\"ferm_vp_acc\":" << (m_vp * invR)
                   << ",\"ferm_rj28_acc\":" << (m_rj * invR);
            }
            if (use_pt) {
                hs << ",\"rep_walkers\":"; write_vec_json(hs, pt_walker);
            }
            hs << ",\"v3_aligned_ens\":"; write_vec_json(hs, v3_ens_al);
            hs << ",\"rep_v3_aligned\":[";
            for (int r = 0; r < prm.replicas; ++r) {
                if (r > 0) hs << ",";
                write_vec_json(hs, obs[r].v3_aligned);
            }
            hs << "]}\n";
            std::ofstream hfs(out_dir / "history.jsonl", std::ios::app);
            hfs << hs.str();
        }

        std::vector<double> v3_prod_mean(prm.slices, 0.0);
        const double bd = (meas_blocks > 0) ? static_cast<double>(meas_blocks) : 1.0;
        for (int t = 0; t < prm.slices; ++t) {
            v3_prod_mean[t] = (meas_blocks > 0) ? (v3_al_sum[t] / bd) : v3_ens_al[t];
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::ostringstream st;
        st << std::setprecision(10) << "{\n"
           << "  \"state\": \"" << state << "\", \"pause_reason\": \"" << json_escape_str(pause_reason) << "\",\n"
           << "  \"sweep\": " << current_sweep << ", \"total_sweeps\": " << prm.total_sweeps << ",\n"
           << "  \"therm_sweeps\": " << prm.therm_sweeps << ", \"meas_blocks\": " << meas_blocks << ", \"snap_count\": " << snap_count << ",\n"
           << "  \"kappa4\": " << prm.kappa4 << ", \"elapsed_sec\": " << el << ",\n"
           << "  \"inst\": {\"N0\": " << m_n0 << ", \"N41\": " << m_n41 << ", \"N32\": " << m_n32 << ", \"N4\": " << m_n4
           << ", \"mean_R\": " << m_r << ", \"mean_R2\": " << m_r2 << ", \"max_vert_order\": " << m_mo
           << ", \"mean_phi\": " << m_ph << ", \"mag_phi\": " << m_mg << ", \"plateau_frac\": " << m_pl
           << ", \"cmc_theta2_mean\": " << m_cmc << ", \"S_tot\": " << m_s << "},\n";
        std::vector<double> pt_swap_acc;
        if (use_pt && prm.replicas >= 2) {
            pt_swap_acc.resize(prm.replicas - 1, 0.0);
            for (int i = 0; i < prm.replicas - 1; ++i) {
                pt_swap_acc[i] = (pt_att[i] > 0) ? (static_cast<double>(pt_acc[i]) / static_cast<double>(pt_att[i])) : 0.0;
            }
        }
        st << "  \"sd_max\": " << prm.sd_max << ", \"v3_aligned_prod_mean\": "; write_vec_json(st, v3_prod_mean);
        if (prm.beta_su2 > 0.0) {
            st << ",\n  \"su2_obs\": {\"beta_su2\": " << prm.beta_su2 << ", \"mean_plaq_sp\": " << m_psp << ", \"mean_plaq_tl\": " << m_ptl << "}";
        }
        if (prm.beta_u1 > 0.0) {
            st << ",\n  \"u1_obs\": {\"beta_u1\": " << prm.beta_u1 << ", \"u1_plaq_sp\": " << m_u1sp
               << ", \"u1_plaq_tl\": " << m_u1tl << ", \"u1_plaq_all\": " << m_u1all
               << ", \"u1_monopole_dens\": " << m_u1mon << "}";
        }
        if (prm.beta_su3 > 0.0) {
            st << ",\n  \"su3_obs\": {\"beta_su3\": " << prm.beta_su3 << ", \"su3_plaq_sp\": " << m_s3sp
               << ", \"su3_plaq_tl\": " << m_s3tl << ", \"su3_plaq_all\": " << m_s3all << "}";
        }
        if (prm.higgs_on) {
            st << ",\n  \"higgs_obs\": {\"kappa\": " << prm.higgs_kappa << ", \"m2\": " << prm.higgs_m2
               << ", \"lambda\": " << prm.higgs_lambda << ", \"higgs_norm2\": " << m_h2
               << ", \"higgs_norm4\": " << m_h4 << ", \"higgs_link_corr\": " << m_hcorr << "}";
        }
        if (prm.fermion_on) {
            double m_pbp = 0.0, m_hacc = 0.0, m_hexp = 0.0, m_vp = 0.0, m_rj = 0.0, m_cg = 0.0;
            for (int r = 0; r < prm.replicas; ++r) {
                m_pbp += reps[r].last_ferm_pbp;
                m_hacc += (reps[r].att_hmc > 0) ? (static_cast<double>(reps[r].acc_hmc) / reps[r].att_hmc) : 0.0;
                m_hexp += (reps[r].cnt_hmc_diag > 0) ? (reps[r].sum_hmc_exp_mdH / reps[r].cnt_hmc_diag) : 1.0;
                m_cg += (reps[r].cnt_hmc_diag > 0) ? (reps[r].sum_hmc_cg_iters / reps[r].cnt_hmc_diag) : 0.0;
                m_vp += (reps[r].att_f_vp > 0) ? (static_cast<double>(reps[r].acc_f_vp) / reps[r].att_f_vp) : 0.0;
                m_rj += (reps[r].att_f_rj28 > 0) ? (static_cast<double>(reps[r].acc_f_rj28) / reps[r].att_f_rj28) : 0.0;
            }
            st << ",\n  \"ferm_obs\": {\"fermion_mass\": " << prm.fermion_mass << ", \"fermion_nf\": " << prm.fermion_nf
               << ", \"ferm_pbp\": " << (m_pbp * invR)
               << ", \"ferm_hmc_acc\": " << (m_hacc * invR)
               << ", \"ferm_exp_mdH\": " << (m_hexp * invR)
               << ", \"ferm_cg_iters\": " << (m_cg * invR)
               << ", \"ferm_vp_acc\": " << (m_vp * invR)
               << ", \"ferm_rj28_acc\": " << (m_rj * invR) << "}";
        }
        if (use_pt) {
            st << ",\n  \"pt_kappa0\": "; write_vec_json(st, pt_k0);
            st << ",\n  \"pt_kappa4\": "; write_vec_json(st, pt_k4);
            st << ",\n  \"pt_swap_acc\": "; write_vec_json(st, pt_swap_acc);
            st << ",\n  \"pt_round_trips\": " << (pt_half_trips / 2);
        }
        st << ",\n  \"ds_profile_2_to_60\": "; write_vec_json(st, ds_60, 2);
        st << ",\n  \"pret_mean_1_to_60\": "; write_vec_json(st, pr_60, 1);
        st << ",\n  \"ds_profile_2_to_max\": "; write_vec_json(st, ds_prof, 2);
        st << ",\n  \"pret_mean_1_to_max\": "; write_vec_json(st, pret_mean, 1);
        st << "\n}\n";
        write_file_atomic(out_dir / "status.json", st.str());
    };

    if (!resumed_ok) emit_block(true, true, true, "running");

    while (!g_stop_cdt.load(std::memory_order_relaxed) && current_sweep < prm.total_sweeps) {
        const int next_meas_step = prm.meas_every - (current_sweep % prm.meas_every);
        int rem = std::min(next_meas_step, prm.total_sweeps - current_sweep);
        const int nw = std::min(prm.threads, prm.replicas);
        while (rem > 0 && !g_stop_cdt.load(std::memory_order_relaxed)) {
            int sub = (current_sweep < adapt_end)
                    ? std::min(10, std::min(rem, adapt_end - current_sweep))
                    : rem;
            if (use_pt && current_sweep >= adapt_end) {
                const int next_pt = pt_every - (current_sweep % pt_every);
                sub = std::min(sub, next_pt);
            }
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) {
                pool.emplace_back([&, w, sub]() {
                    std::vector<double> loc_scr(4096, 0.0);
                    for (int r = w; r < prm.replicas; r += nw) {
                        CDTParams p_r = prm;
                        p_r.kappa0 = pt_k0[r];
                        p_r.kappa4 = pt_k4[r];
                        for (int s = 0; s < sub; ++s) reps[r].sweep(p_r, loc_scr);
                    }
                });
            }
            for (auto& th : pool) th.join();
            current_sweep += sub;
            rem -= sub;

            if (current_sweep <= adapt_end) {
                if (use_pt) {
                    for (int r = 0; r < prm.replicas; ++r) {
                        const double err = (static_cast<double>(reps[r].N41) - prm.target_n41) / static_cast<double>(prm.target_n41);
                        pt_k4[r] += std::clamp(0.22 * err, -0.10, 0.10);
                    }
                    if (current_sweep == adapt_end && prm.replicas >= 2 && prm.adapt_k4 && !pt_k4_smoothed && pt_every < 100000) {
                        double mk0 = 0.0, mk4 = 0.0;
                        for (int r = 0; r < prm.replicas; ++r) {
                            mk0 += pt_k0[r];
                            mk4 += pt_k4[r];
                        }
                        mk0 /= prm.replicas;
                        mk4 /= prm.replicas;
                        double sxx = 0.0, sxy = 0.0;
                        for (int r = 0; r < prm.replicas; ++r) {
                            const double dx = pt_k0[r] - mk0;
                            sxx += dx * dx;
                            sxy += dx * (pt_k4[r] - mk4);
                        }
                        if (sxx > 1e-12) {
                            const double slope = sxy / sxx;
                            const double intercept = mk4 - slope * mk0;
                            for (int r = 0; r < prm.replicas; ++r) {
                                pt_k4[r] = intercept + slope * pt_k0[r];
                            }
                        }
                        pt_k4_smoothed = true;
                    }
                } else {
                    double mn41 = 0.0;
                    for (int r = 0; r < prm.replicas; ++r) mn41 += reps[r].N41;
                    mn41 /= prm.replicas;
                    const double err = (mn41 - prm.target_n41) / static_cast<double>(prm.target_n41);
                    prm.kappa4 += std::clamp(0.22 * err, -0.10, 0.10);
                    for (int r = 0; r < prm.replicas; ++r) pt_k4[r] = prm.kappa4;
                }
            } else if (use_pt && prm.replicas >= 2 && (current_sweep % pt_every == 0)) {
                const int parity = (current_sweep / pt_every) % 2;
                for (int r = parity; r + 1 < prm.replicas; r += 2) {
                    pt_att[r]++;
                    const double dk0 = pt_k0[r] - pt_k0[r + 1];
                    const double dk4 = pt_k4[r] - pt_k4[r + 1];
                    // S = -kappa0 * N0 + kappa4 * N4 + shared -> dS_swap = -dk0*(N0_b - N0_a) + dk4*(N4_b - N4_a)
                    const double dS_swap = -dk0 * static_cast<double>(reps[r + 1].N0 - reps[r].N0)
                                         + dk4 * static_cast<double>(reps[r + 1].N4 - reps[r].N4);
                    if (dS_swap <= 0.0 || pt_rng.next_uniform01() < std::exp(-dS_swap)) {
                        std::swap(reps[r], reps[r + 1]);
                        std::swap(pt_walker[r], pt_walker[r + 1]);
                        pt_acc[r]++;
                        const int w_lo = pt_walker[r];
                        const int w_hi = pt_walker[r + 1];
                        if (r == 0 && walker_end[w_lo] == +1) { pt_half_trips++; walker_end[w_lo] = -1; }
                        else if (r == 0 && walker_end[w_lo] == 0) { walker_end[w_lo] = -1; }
                        if (r + 1 == prm.replicas - 1 && walker_end[w_hi] == -1) { pt_half_trips++; walker_end[w_hi] = +1; }
                        else if (r + 1 == prm.replicas - 1 && walker_end[w_hi] == 0) { walker_end[w_hi] = +1; }
                    }
                }
            }
        }

        const bool do_snap = (current_sweep % prm.snap_every == 0) || (current_sweep == prm.total_sweeps);
        const bool do_ds = (current_sweep == prm.total_sweeps)
                        || ((current_sweep % prm.sd_every == 0) && (current_sweep > prm.therm_sweeps || current_sweep == prm.sd_every));
        emit_block(do_snap, do_ds, true, "running");

        if (current_sweep % prm.ckpt_every == 0) {
            save_cdt_checkpoint(ckpt_path, current_sweep, meas_blocks, snap_count, prm, reps, pret_sum, pret_count, v3_al_sum);
        }

        std::string ctrl_cmd, ctrl_reason;
        if (poll_control_file(ctrl_path, ctrl_cmd, ctrl_reason)) {
            if (ctrl_cmd == "snapshot") {
                emit_block(true, false, false, "running");
                save_cdt_checkpoint(ckpt_path, current_sweep, meas_blocks, snap_count, prm, reps, pret_sum, pret_count, v3_al_sum);
            } else if (ctrl_cmd == "stop") {
                g_stop_cdt.store(true, std::memory_order_relaxed);
            } else if (ctrl_cmd == "pause") {
                cur_pause_reason = ctrl_reason.empty() ? "manual_pause" : ctrl_reason;
                emit_block(true, false, false, "paused", cur_pause_reason);
                save_cdt_checkpoint(ckpt_path, current_sweep, meas_blocks, snap_count, prm, reps, pret_sum, pret_count, v3_al_sum);
#ifdef CDT4D_CUDA
                cdt4d_cuda_shutdown(); // Free GPU VRAM & drop clocks/temp during thermal/manual pause
#endif
#ifdef CDT4D_METAL
                cdt4d_metal_shutdown(); // Release Metal GPU buffers & command queue during pause
#endif
                while (!g_stop_cdt.load(std::memory_order_relaxed)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    std::string pcmd, preason;
                    if (poll_control_file(ctrl_path, pcmd, preason)) {
                        if (pcmd == "resume") {
                            cur_pause_reason.clear();
                            emit_block(false, false, false, "running");
                            break;
                        } else if (pcmd == "stop") {
                            g_stop_cdt.store(true, std::memory_order_relaxed);
                            break;
                        } else if (pcmd == "snapshot") {
                            emit_block(true, false, false, "paused", cur_pause_reason);
                            save_cdt_checkpoint(ckpt_path, current_sweep, meas_blocks, snap_count, prm, reps, pret_sum, pret_count, v3_al_sum);
                        }
                    }
                }
            }
        }
    }

    const std::string fstate = g_stop_cdt.load(std::memory_order_relaxed) ? "stopped" : "completed";
    emit_block(false, false, false, fstate);
    save_cdt_checkpoint(ckpt_path, current_sweep, meas_blocks, snap_count, prm, reps, pret_sum, pret_count, v3_al_sum);
#ifdef CDT4D_CUDA
    cdt4d_cuda_shutdown();
#endif
#ifdef CDT4D_METAL
    cdt4d_metal_shutdown();
#endif
    std::cout << "CDT4D finished (" << fstate << ") at sweep " << current_sweep << ", snapshots=" << snap_count << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode = "bench";
    fs::path out_dir = "runs/cdt4d_default";
    fs::path ckpt_in, out_file;
    bool resume = false, reset_sweep = false;
    int delta_max = 10, qricci_pairs = 60, pt_every = 10;
    std::vector<double> pt_kappa0_list;
    CDTParams prm;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--mode") mode = next_s();
        else if (arg == "--out-dir") out_dir = next_s();
        else if (arg == "--ckpt") ckpt_in = next_s();
        else if (arg == "--out") out_file = next_s();
        else if (arg == "--run-id") prm.run_id = next_s();
        else if (arg == "--slices") prm.slices = std::max(3, std::stoi(next_s()));
        else if (arg == "--target-n41") prm.target_n41 = std::max(100, std::stoi(next_s()));
        else if (arg == "--kappa0") prm.kappa0 = std::stod(next_s());
        else if (arg == "--kappa4") prm.kappa4 = std::stod(next_s());
        else if (arg == "--delta") prm.delta = std::stod(next_s());
        else if (arg == "--eps-vol") prm.eps_vol = std::stod(next_s());
        else if (arg == "--alpha-E") prm.alpha_E = std::stod(next_s());
        else if (arg == "--alpha-R2") prm.alpha_R2 = std::stod(next_s());
        else if (arg == "--n-fields") prm.n_fields = std::clamp(std::stoi(next_s()), 0, 15);
        else if (arg == "--m-V") prm.m_V = std::stod(next_s());
        else if (arg == "--n-light") prm.n_light = std::stoi(next_s());
        else if (arg == "--m-heavy") prm.m_heavy = std::max(0.0, std::stod(next_s()));
        else if (arg == "--dewitt-measure") prm.dewitt_measure = (std::stoi(next_s()) != 0);
        else if (arg == "--guard") prm.guard = (std::stoi(next_s()) != 0);
        else if (arg == "--zm-moves") prm.zm_moves = std::max(0, std::stoi(next_s()));
        else if (arg == "--step-phi") prm.step_phi = std::stod(next_s());
        else if (arg == "--phi-prop-sigma") prm.phi_prop_sigma = std::stod(next_s());
        else if (arg == "--beta-su2") prm.beta_su2 = std::max(0.0, std::stod(next_s()));
        else if (arg == "--su2-sweeps") prm.su2_sweeps = std::max(0, std::stoi(next_s()));
        else if (arg == "--su2-step") prm.su2_step = std::stod(next_s());
        else if (arg == "--beta-u1") prm.beta_u1 = std::max(0.0, std::stod(next_s()));
        else if (arg == "--u1-sweeps") prm.u1_sweeps = std::max(0, std::stoi(next_s()));
        else if (arg == "--u1-step") prm.u1_step = std::stod(next_s());
        else if (arg == "--beta-su3") prm.beta_su3 = std::max(0.0, std::stod(next_s()));
        else if (arg == "--su3-sweeps") prm.su3_sweeps = std::max(0, std::stoi(next_s()));
        else if (arg == "--su3-step") prm.su3_step = std::stod(next_s());
        else if (arg == "--higgs-on") prm.higgs_on = (std::stoi(next_s()) != 0);
        else if (arg == "--higgs-kappa") prm.higgs_kappa = std::stod(next_s());
        else if (arg == "--higgs-m2") prm.higgs_m2 = std::stod(next_s());
        else if (arg == "--higgs-lambda") prm.higgs_lambda = std::stod(next_s());
        else if (arg == "--higgs-step") prm.higgs_step = std::stod(next_s());
        else if (arg == "--higgs-prop-sigma") prm.higgs_prop_sigma = std::stod(next_s());
        else if (arg == "--c2-cmc") prm.c2_cmc = std::stod(next_s());
        else if (arg == "--use-heatbath") prm.use_heatbath = (std::stoi(next_s()) != 0);
        else if (arg == "--hb-rjmcmc") prm.hb_rjmcmc = (std::stoi(next_s()) != 0);
        else if (arg == "--fermion-on") prm.fermion_on = (std::stoi(next_s()) != 0);
        else if (arg == "--fermion-mass") prm.fermion_mass = std::max(1e-4, std::stod(next_s()));
        else if (arg == "--fermion-nf") prm.fermion_nf = std::clamp(std::stoi(next_s()), 0, 2);
        else if (arg == "--fermion-hmc-steps") prm.fermion_hmc_steps = std::max(1, std::stoi(next_s()));
        else if (arg == "--fermion-hmc-tau") prm.fermion_hmc_tau = std::stod(next_s());
        else if (arg == "--fermion-pachner-block") prm.fermion_pachner_block = std::max(1, std::stoi(next_s()));
        else if (arg == "--fermion-vp-blocks") prm.fermion_vp_blocks = std::max(0, std::stoi(next_s()));
        else if (arg == "--fermion-rjmcmc-28") prm.fermion_rjmcmc_28 = std::max(0, std::stoi(next_s()));
        else if (arg == "--fermion-cg-tol") prm.fermion_cg_tol = std::stod(next_s());
        else if (arg == "--fermion-include-zm") prm.fermion_include_zm = (std::stoi(next_s()) != 0);
        else if (arg == "--keep-cli-kappa4") prm.keep_cli_kappa4 = (std::stoi(next_s()) != 0);
        else if (arg == "--reset-sweep") reset_sweep = (std::stoi(next_s()) != 0);
        else if (arg == "--pt-every") pt_every = std::max(1, std::stoi(next_s()));
        else if (arg == "--pt-kappa0-list") {
            std::stringstream ss(next_s());
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) pt_kappa0_list.push_back(std::stod(tok));
            }
        }
        else if (arg == "--delta-max") delta_max = std::max(2, std::stoi(next_s()));
        else if (arg == "--qricci-pairs") qricci_pairs = std::max(4, std::stoi(next_s()));
        else if (arg == "--therm-sweeps") prm.therm_sweeps = std::stoi(next_s());
        else if (arg == "--total-sweeps") prm.total_sweeps = std::stoi(next_s());
        else if (arg == "--meas-every") prm.meas_every = std::max(1, std::stoi(next_s()));
        else if (arg == "--snap-every") prm.snap_every = std::max(1, std::stoi(next_s()));
        else if (arg == "--sd-every") prm.sd_every = std::max(1, std::stoi(next_s()));
        else if (arg == "--sd-max") prm.sd_max = std::max(10, std::stoi(next_s()));
        else if (arg == "--sd-origins") prm.sd_origins = std::max(1, std::stoi(next_s()));
        else if (arg == "--ckpt-every") prm.ckpt_every = std::max(1, std::stoi(next_s()));
        else if (arg == "--replicas") prm.replicas = std::max(1, std::stoi(next_s()));
        else if (arg == "--threads") prm.threads = std::max(1, std::stoi(next_s()));
        else if (arg == "--seed") prm.seed = std::stoull(next_s());
        else if (arg == "--resume") resume = true;
        else if (arg == "--adapt-k4") prm.adapt_k4 = (std::stoi(next_s()) != 0);
        else if (arg == "--no-gpu") prm.use_gpu = false;
    }

    if (mode == "bench") return run_benchmarks();
    if (mode == "bench-dewitt") return run_benchmarks_dewitt();
    if (mode == "bench-su2-ricci") return run_benchmarks_su2_ricci();
    if (mode == "bench-u1") return run_benchmarks_u1();
    if (mode == "qricci") return run_qricci_mode(ckpt_in, out_file, delta_max, qricci_pairs, prm.threads);
    if (mode == "export-complex") return run_export_complex_mode(ckpt_in, out_file);
    if (mode == "prod") return run_production(prm, out_dir, resume, pt_kappa0_list, pt_every, reset_sweep);
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
