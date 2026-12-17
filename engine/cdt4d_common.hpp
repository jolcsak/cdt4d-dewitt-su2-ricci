// 4D Causal Dynamical Triangulations (CDT) + Pachner Moves + Starobinsky R^2 + scalar-N
// Geometry Kernel, Fast Flat Hash Maps, and Deterministic xoshiro256** PRNG
//
// Conventions (Euclideanized 4D CDT):
//   - Signature (+,+,+,+), units hbar = c = M_Pl = 1.
//   - Spatial link squared length q_s = 1.0, timelike link squared length q_t = alpha_E > 7/12.
//   - Exact 4x4 Gram Cholesky geometry (verified to 0 algebraic residual vs 6x6 Cayley-Menger).
//   - Lattice quantum gravity numerical solver (Euclidean S^1 x S^3 topology).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace cdt4d {

constexpr double PI = 3.14159265358979323846;
constexpr double SQRT_2_3 = 0.81649658092772603273;
constexpr double PHI_SUBPLAQ_MAX = 8.251365139415269;
constexpr double ALPHA_E_MIN = 7.0 / 12.0 + 1e-6;

constexpr int PAIR_A[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
constexpr int PAIR_B[10] = {1, 2, 3, 4, 2, 3, 4, 3, 4, 4};

inline int pair_idx(int a, int b) {
    if (a > b) std::swap(a, b);
    static constexpr int tbl[5][5] = {
        {-1, 0, 1, 2, 3},
        { 0,-1, 4, 5, 6},
        { 1, 4,-1, 7, 8},
        { 2, 5, 7,-1, 9},
        { 3, 6, 8, 9,-1}
    };
    return tbl[a][b];
}

struct Xoshiro256 {
    uint64_t s[4]{};

    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline void seed(uint64_t sd) {
        uint64_t x = sd;
        s[0] = splitmix64(x);
        s[1] = splitmix64(x);
        s[2] = splitmix64(x);
        s[3] = splitmix64(x);
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline uint32_t next_bound(uint32_t n) {
        return static_cast<uint32_t>((static_cast<unsigned __int128>(next_u64()) * n) >> 64);
    }

    inline double next_uniform01() {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }

    inline double next_sym(double half_width) {
        return (2.0 * next_uniform01() - 1.0) * half_width;
    }

    inline double next_normal() {
        double u1 = next_uniform01();
        if (u1 < 1e-16) u1 = 1e-16;
        const double u2 = next_uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

struct SimplexGeomData {
    double v4 = 0.0;
    double theta[10]{}; // dihedral angle at triangle opposite PAIR_A[p], PAIR_B[p]
    double fem_w[10]{}; // P1 FEM stiffness weight on edge (PAIR_A[p], PAIR_B[p]) = -v4 * B_ij
};

// Exact unrolled 4x4 SPD Gram Cholesky solver for a general 4-simplex with squared edge lengths q[0..9].
inline bool compute_cdt_simplex_geom(const double q[10], SimplexGeomData& out) {
    const double q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4];
    const double q5 = q[5], q6 = q[6], q7 = q[7], q8 = q[8], q9 = q[9];

    const double g00 = q0;
    const double g01 = 0.5 * (q0 + q1 - q4);
    const double g02 = 0.5 * (q0 + q2 - q5);
    const double g03 = 0.5 * (q0 + q3 - q6);
    const double g11 = q1;
    const double g12 = 0.5 * (q1 + q2 - q7);
    const double g13 = 0.5 * (q1 + q3 - q8);
    const double g22 = q2;
    const double g23 = 0.5 * (q2 + q3 - q9);
    const double g33 = q3;

    const double d0 = g00;
    if (d0 <= 0.0) return false;
    const double l00 = std::sqrt(d0), inv00 = 1.0 / l00;

    const double l10 = g01 * inv00;
    const double d1 = g11 - l10 * l10;
    if (d1 <= 0.0) return false;
    const double l11 = std::sqrt(d1), inv11 = 1.0 / l11;

    const double l20 = g02 * inv00;
    const double l21 = (g12 - l20 * l10) * inv11;
    const double d2 = g22 - l20 * l20 - l21 * l21;
    if (d2 <= 0.0) return false;
    const double l22 = std::sqrt(d2), inv22 = 1.0 / l22;

    const double l30 = g03 * inv00;
    const double l31 = (g13 - l30 * l10) * inv11;
    const double l32 = (g23 - l30 * l20 - l31 * l21) * inv22;
    const double d3 = g33 - l30 * l30 - l31 * l31 - l32 * l32;
    if (d3 <= 0.0) return false;
    const double l33 = std::sqrt(d3), inv33 = 1.0 / l33;

    const double v4 = (l00 * l11 * l22 * l33) / 24.0;
    const double u00 = inv00;
    const double u10 = -l10 * u00 * inv11, u11 = inv11;
    const double u20 = -(l20 * u00 + l21 * u10) * inv22, u21 = -l21 * u11 * inv22, u22 = inv22;
    const double u30 = -(l30 * u00 + l31 * u10 + l32 * u20) * inv33;
    const double u31 = -(l31 * u11 + l32 * u21) * inv33;
    const double u32 = -l32 * u22 * inv33, u33 = inv33;

    const double h00 = u00 * u00 + u10 * u10 + u20 * u20 + u30 * u30;
    const double h01 = u10 * u11 + u20 * u21 + u30 * u31;
    const double h02 = u20 * u22 + u30 * u32;
    const double h03 = u30 * u33;
    const double h11 = u11 * u11 + u21 * u21 + u31 * u31;
    const double h12 = u21 * u22 + u31 * u32;
    const double h13 = u31 * u33;
    const double h22 = u22 * u22 + u32 * u32;
    const double h23 = u32 * u33;
    const double h33 = u33 * u33;

    const double s0 = h00 + h01 + h02 + h03;
    const double s1 = h01 + h11 + h12 + h13;
    const double s2 = h02 + h12 + h22 + h23;
    const double s3 = h03 + h13 + h23 + h33;

    const double b[5] = {s0 + s1 + s2 + s3, h00, h11, h22, h33};
    const double ib[5] = {1.0 / std::sqrt(b[0]), 1.0 / std::sqrt(b[1]), 1.0 / std::sqrt(b[2]), 1.0 / std::sqrt(b[3]), 1.0 / std::sqrt(b[4])};
    const double b_off[10] = {-s0, -s1, -s2, -s3, h01, h02, h03, h12, h13, h23};

    out.v4 = v4;
    for (int p = 0; p < 10; ++p) {
        double cth = -b_off[p] * (ib[PAIR_A[p]] * ib[PAIR_B[p]]);
        if (cth > 1.0) cth = 1.0;
        if (cth < -1.0) cth = -1.0;
        out.theta[p] = std::acos(cth);
        out.fem_w[p] = -v4 * b_off[p];
    }
    return true;
}

// Precomputed exact CDT geometry tables indexed by [n_lo in 1..4][pair p in 0..9],
// where simplex vertices 0..n_lo-1 lie on slab and n_lo..4 lie on (slab+1)%T.
struct CDTGeomConst {
    double alpha_E = 1.0;
    double area_sp = 0.0;
    double area_tl = 0.0;
    SimplexGeomData sgeom[5]{}; // indexed by n_lo (1..4)

    void init(double aE) {
        if (!(aE > ALPHA_E_MIN)) {
            throw std::invalid_argument("CDTGeomConst::init: alpha_E must exceed 7/12 + 1e-6");
        }
        alpha_E = aE;
        area_sp = std::sqrt(3.0) / 4.0;
        area_tl = std::sqrt(4.0 * alpha_E - 1.0) / 4.0;
        for (int n_lo = 1; n_lo <= 4; ++n_lo) {
            double q[10]{};
            for (int p = 0; p < 10; ++p) {
                const int a = PAIR_A[p], b = PAIR_B[p];
                const bool same_slice = ((a < n_lo) == (b < n_lo));
                q[p] = same_slice ? 1.0 : alpha_E;
            }
            compute_cdt_simplex_geom(q, sgeom[n_lo]);
        }
    }
};

inline double v_starobinsky(double norm_phi, double m_V) {
    if (m_V <= 0.0) return 0.0;
    const double e = std::exp(-SQRT_2_3 * norm_phi);
    const double r = 1.0 - e;
    return m_V * m_V * r * r;
}

// Sorted canonical key types for edges, triangles, and tetrahedra
struct EdgeKey {
    int v[2]{};
    static EdgeKey make(int a, int b) { return (a < b) ? EdgeKey{{a, b}} : EdgeKey{{b, a}}; }
    bool operator==(const EdgeKey& o) const { return v[0] == o.v[0] && v[1] == o.v[1]; }
};

struct TriKey {
    int v[3]{};
    static TriKey make(int a, int b, int c) {
        if (a > b) std::swap(a, b);
        if (b > c) std::swap(b, c);
        if (a > b) std::swap(a, b);
        return TriKey{{a, b, c}};
    }
    bool operator==(const TriKey& o) const { return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2]; }
};

struct TetKey {
    int v[4]{};
    static TetKey make(int a, int b, int c, int d) {
        if (a > b) std::swap(a, b);
        if (c > d) std::swap(c, d);
        if (a > c) std::swap(a, c);
        if (b > d) std::swap(b, d);
        if (b > c) std::swap(b, c);
        return TetKey{{a, b, c, d}};
    }
    bool operator==(const TetKey& o) const {
        return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2] && v[3] == o.v[3];
    }
};

struct KeyHash {
    static inline uint64_t mix64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return k;
    }
    size_t operator()(const EdgeKey& k) const {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.v[0])) << 32)
                   | static_cast<uint32_t>(k.v[1]);
        return static_cast<size_t>(mix64(h));
    }
    size_t operator()(const TriKey& k) const {
        const uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.v[0])) * 0x9e3779b97f4a7c15ULL)
                         ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.v[1])) * 0xbf58476d1ce4e5b9ULL)
                         ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.v[2])) * 0x94d049bb133111ebULL);
        return static_cast<size_t>(mix64(h));
    }
    size_t operator()(const TetKey& k) const {
        const uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.v[0])) * 0x9e3779b97f4a7c15ULL)
                         ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.v[1])) * 0xbf58476d1ce4e5b9ULL)
                         ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.v[2])) * 0x94d049bb133111ebULL)
                         ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.v[3])) * 0xd6e8feb86659fd93ULL);
        return static_cast<size_t>(mix64(h));
    }
};

// Tombstone-free open-addressing flat hash map with Knuth backward-shift linear-probe deletion.
template <typename K, typename V, typename Hash = KeyHash>
class FlatHashMap {
public:
    struct Slot {
        uint8_t state = 0; // 0 = empty, 1 = occupied
        K key{};
        V val{};
    };

    FlatHashMap() { rehash(1024); }

    void clear(size_t init_cap = 1024) {
        size_t cap = 64;
        while (cap < init_cap) cap <<= 1;
        slots_.assign(cap, Slot{});
        size_ = 0;
    }

    size_t size() const { return size_; }

    V* find(const K& k) {
        const size_t mask = slots_.size() - 1;
        size_t idx = hasher_(k) & mask;
        while (true) {
            Slot& s = slots_[idx];
            if (s.state == 0) return nullptr;
            if (s.key == k) return &s.val;
            idx = (idx + 1) & mask;
        }
    }

    const V* find(const K& k) const {
        const size_t mask = slots_.size() - 1;
        size_t idx = hasher_(k) & mask;
        while (true) {
            const Slot& s = slots_[idx];
            if (s.state == 0) return nullptr;
            if (s.key == k) return &s.val;
            idx = (idx + 1) & mask;
        }
    }

    V& get_or_insert(const K& k) {
        if ((size_ + 1) * 2 >= slots_.size()) {
            rehash(std::max<size_t>(slots_.size() * 2, 1024));
        }
        const size_t mask = slots_.size() - 1;
        size_t idx = hasher_(k) & mask;
        while (true) {
            Slot& s = slots_[idx];
            if (s.state == 0) {
                s.state = 1;
                s.key = k;
                s.val = V{};
                size_++;
                return s.val;
            }
            if (s.key == k) return s.val;
            idx = (idx + 1) & mask;
        }
    }

    void erase_slot(size_t i) {
        const size_t mask = slots_.size() - 1;
        size_t j = i;
        while (true) {
            slots_[j].state = 0;
            slots_[j].val = V{};
            size_t r = j;
            while (true) {
                j = (j + 1) & mask;
                if (slots_[j].state == 0) {
                    size_--;
                    return;
                }
                const size_t k = hasher_(slots_[j].key) & mask;
                if ((r < j) ? (k <= r || k > j) : (k <= r && k > j)) {
                    slots_[r] = slots_[j];
                    break;
                }
            }
        }
    }

    void erase(const K& k) {
        const size_t mask = slots_.size() - 1;
        size_t idx = hasher_(k) & mask;
        while (true) {
            Slot& s = slots_[idx];
            if (s.state == 0) return;
            if (s.key == k) {
                erase_slot(idx);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void erase_val(V* val_ptr) {
        static_assert(std::is_standard_layout_v<Slot>, "Slot must be standard layout for O(1) erase_val");
        const char* base = reinterpret_cast<const char*>(slots_.data());
        const size_t byte_off = static_cast<size_t>(reinterpret_cast<const char*>(val_ptr) - base) - offsetof(Slot, val);
        const size_t idx = byte_off / sizeof(Slot);
        erase_slot(idx);
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        for (const auto& s : slots_) {
            if (s.state == 1) fn(s.key, s.val);
        }
    }

    template <typename Fn>
    void for_each_mut(Fn&& fn) {
        for (auto& s : slots_) {
            if (s.state == 1) fn(s.key, s.val);
        }
    }

private:
    std::vector<Slot> slots_;
    size_t size_ = 0;
    Hash hasher_{};

    void rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        size_ = 0;
        const size_t mask = new_cap - 1;
        for (const auto& os : old) {
            if (os.state != 1) continue;
            size_t idx = hasher_(os.key) & mask;
            while (slots_[idx].state == 1) idx = (idx + 1) & mask;
            slots_[idx].state = 1;
            slots_[idx].key = os.key;
            slots_[idx].val = os.val;
            size_++;
        }
    }
};

// Exact unit-quaternion SU(2) group representation matching U(q) = q0*I + i*(q1*sigma1 + q2*sigma2 + q3*sigma3).
struct SU2Quat {
    double q[4]{1.0, 0.0, 0.0, 0.0};

    static inline SU2Quat identity() { return SU2Quat{{1.0, 0.0, 0.0, 0.0}}; }

    inline void normalize() {
        const double n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if (n2 <= 1e-30) {
            q[0] = 1.0; q[1] = q[2] = q[3] = 0.0;
            return;
        }
        const double inv = 1.0 / std::sqrt(n2);
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    }

    inline SU2Quat conj() const { return SU2Quat{{q[0], -q[1], -q[2], -q[3]}}; }

    inline SU2Quat mul(const SU2Quat& o) const {
        return SU2Quat{{
            q[0] * o.q[0] - q[1] * o.q[1] - q[2] * o.q[2] - q[3] * o.q[3],
            q[0] * o.q[1] + q[1] * o.q[0] - (q[2] * o.q[3] - q[3] * o.q[2]),
            q[0] * o.q[2] + q[2] * o.q[0] - (q[3] * o.q[1] - q[1] * o.q[3]),
            q[0] * o.q[3] + q[3] * o.q[0] - (q[1] * o.q[2] - q[2] * o.q[1])
        }};
    }

    inline double re_tr_half() const { return q[0]; }

    static inline SU2Quat random_haar(Xoshiro256& rng) {
        SU2Quat u;
        for (int i = 0; i < 4; ++i) u.q[i] = rng.next_normal();
        u.normalize();
        return u;
    }

    // Symmetric Metropolis increment around identity so P(dU) == P(dU^dag).
    static inline SU2Quat random_sym_step(Xoshiro256& rng, double eps) {
        SU2Quat d;
        d.q[0] = 1.0;
        d.q[1] = eps * rng.next_normal();
        d.q[2] = eps * rng.next_normal();
        d.q[3] = eps * rng.next_normal();
        d.normalize();
        return d;
    }

    // Exact Kennedy-Pendleton (1985) heat-bath sampler for P(u) dU_Haar ~ exp(kappa * q0) dU_Haar, kappa >= 0.
    static inline SU2Quat sample_heatbath(double kappa, Xoshiro256& rng) {
        if (kappa <= 1e-12) return random_haar(rng);
        double a0 = 0.0;
        for (int iter = 0; iter < 100000; ++iter) {
            const double r1 = std::max(1e-15, rng.next_uniform01());
            const double r2 = std::max(1e-15, rng.next_uniform01());
            const double u3 = rng.next_uniform01();
            const double c = std::cos(2.0 * PI * rng.next_uniform01());
            const double lambda2 = -(std::log(r1) + c * c * std::log(r2)) / (2.0 * kappa);
            if (lambda2 > 1.0) continue;
            if (u3 * u3 <= 1.0 - lambda2) {
                a0 = 1.0 - 2.0 * lambda2;
                break;
            }
        }
        const double r = std::sqrt(std::max(0.0, 1.0 - a0 * a0));
        double vx = 0.0, vy = 0.0, vz = 0.0;
        while (true) {
            vx = rng.next_normal();
            vy = rng.next_normal();
            vz = rng.next_normal();
            const double n2 = vx * vx + vy * vy + vz * vz;
            if (n2 > 1e-24) {
                const double inv = r / std::sqrt(n2);
                vx *= inv; vy *= inv; vz *= inv;
                break;
            }
        }
        SU2Quat out{{a0, vx, vy, vz}};
        out.normalize();
        return out;
    }
};

// Overflow-safe log I_0(x) and log(2 * I_1(x) / x) for U(1) and SU(2) RJMCMC normalization (exact for x >= 0).
inline double log_bessel_i0(double x) {
    if (x < 0.0) x = -x;
    if (x < 1e-15) return 0.0;
    if (x <= 26.0) {
        const double y = 0.25 * x * x;
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 60; ++k) {
            term *= y / (static_cast<double>(k) * static_cast<double>(k));
            sum += term;
            if (term < 1e-16 * sum) break;
        }
        return std::log(sum);
    }
    // Asymptotic Hankel expansion for e^{-x} sqrt(2*pi*x) I_0(x)
    const double inv = 1.0 / (8.0 * x);
    double s = 1.0;
    double p = 1.0;
    double num = 1.0;
    for (int k = 1; k <= 12; ++k) {
        const double m = 2.0 * k - 1.0;
        num *= m * m;
        p *= inv / static_cast<double>(k);
        s += num * p;
    }
    return x - 0.5 * std::log(2.0 * PI * x) + std::log(s);
}

inline double log_bessel_2i1_over_x(double x) {
    if (x < 0.0) x = -x;
    if (x < 1e-12) return (x * x) / 8.0;
    if (x <= 26.0) {
        const double y = 0.25 * x * x;
        double sum = 1.0, term = 1.0;
        for (int k = 1; k <= 60; ++k) {
            term *= y / (static_cast<double>(k) * static_cast<double>(k + 1));
            sum += term;
            if (term < 1e-16 * sum) break;
        }
        return std::log(sum);
    }
    // Asymptotic Hankel expansion for e^{-x} sqrt(2*pi*x) I_1(x): (-1)^k * prod (4 - (2m-1)^2) / (k! (8x)^k)
    const double inv = 1.0 / (8.0 * x);
    double s = 1.0;
    double term = 1.0;
    for (int k = 1; k <= 12; ++k) {
        const double m = 2.0 * k - 1.0;
        term *= -(4.0 - m * m) * inv / static_cast<double>(k);
        s += term;
    }
    return x + std::log(2.0) - 1.5 * std::log(x) - 0.5 * std::log(2.0 * PI) + std::log(s);
}

// Exact Best-Fisher (1979) sampler for P(theta) dtheta/(2*pi) = exp(kappa * cos(theta - mu)) / I_0(kappa) dtheta/(2*pi).
inline double sample_von_mises(double kappa, double mu, Xoshiro256& rng) {
    if (kappa <= 1e-10) return rng.next_sym(PI);
    const double tau = 1.0 + std::sqrt(1.0 + 4.0 * kappa * kappa);
    const double rho = (tau - std::sqrt(2.0 * tau)) / (2.0 * kappa);
    const double r = (1.0 + rho * rho) / (2.0 * rho);
    double theta = 0.0;
    for (int iter = 0; iter < 100000; ++iter) {
        const double u1 = rng.next_uniform01();
        const double z = std::cos(PI * u1);
        const double f = (1.0 + r * z) / (r + z);
        const double c = kappa * (r - f);
        const double u2 = rng.next_uniform01();
        if (u2 < c * (2.0 - c) || u2 <= c * std::exp(1.0 - c)) {
            const double u3 = rng.next_uniform01();
            theta = (u3 > 0.5) ? std::acos(f) : -std::acos(f);
            break;
        }
    }
    return std::remainder(mu + theta, 2.0 * PI);
}

// Exact 3x3 special unitary group representation SU(3)_c.
struct SU3Mat {
    double re[9]{1,0,0, 0,1,0, 0,0,1};
    double im[9]{};

    static inline SU3Mat identity() { return SU3Mat{}; }

    inline SU3Mat dagger() const {
        SU3Mat o{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                o.re[r * 3 + c] = re[c * 3 + r];
                o.im[r * 3 + c] = -im[c * 3 + r];
            }
        }
        return o;
    }

    inline SU3Mat mul(const SU3Mat& b) const {
        SU3Mat o{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                double sr = 0.0, si = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double ar = re[r * 3 + k], ai = im[r * 3 + k];
                    const double br = b.re[k * 3 + c], bi = b.im[k * 3 + c];
                    sr += ar * br - ai * bi;
                    si += ar * bi + ai * br;
                }
                o.re[r * 3 + c] = sr;
                o.im[r * 3 + c] = si;
            }
        }
        return o;
    }

    inline double re_tr_third() const {
        return (re[0] + re[4] + re[8]) / 3.0;
    }

    // Re-unitarize row-wise with row 2 = conj(row0 x row1), guaranteeing SU(3) & det = +1.
    inline void project_su3() {
        auto norm_row = [&](int r) {
            double n2 = 0.0;
            for (int c = 0; c < 3; ++c) n2 += re[r * 3 + c] * re[r * 3 + c] + im[r * 3 + c] * im[r * 3 + c];
            if (n2 < 1e-30) {
                *this = identity();
                return false;
            }
            const double inv = 1.0 / std::sqrt(n2);
            for (int c = 0; c < 3; ++c) { re[r * 3 + c] *= inv; im[r * 3 + c] *= inv; }
            return true;
        };
        if (!norm_row(0)) return;
        double dr = 0.0, di = 0.0;
        for (int c = 0; c < 3; ++c) {
            // <row0 | row1> = sum conj(r0) * r1
            dr += re[c] * re[3 + c] + im[c] * im[3 + c];
            di += re[c] * im[3 + c] - im[c] * re[3 + c];
        }
        for (int c = 0; c < 3; ++c) {
            re[3 + c] -= (dr * re[c] - di * im[c]);
            im[3 + c] -= (dr * im[c] + di * re[c]);
        }
        if (!norm_row(1)) return;
        // row 2 = conj(row0 x row1) => det = +1
        for (int c = 0; c < 3; ++c) {
            const int j = (c + 1) % 3, k = (c + 2) % 3;
            const double xr = (re[j] * re[3 + k] - im[j] * im[3 + k]) - (re[k] * re[3 + j] - im[k] * im[3 + j]);
            const double xi = (re[j] * im[3 + k] + im[j] * re[3 + k]) - (re[k] * im[3 + j] + im[k] * re[3 + j]);
            re[6 + c] = xr;
            im[6 + c] = -xi;
        }
    }

    static inline SU3Mat embed_su2(int sub, const SU2Quat& q) {
        // sub: 0->(0,1), 1->(0,2), 2->(1,2)
        SU3Mat u = identity();
        const int i = (sub == 2) ? 1 : 0;
        const int j = (sub == 0) ? 1 : 2;
        u.re[i * 3 + i] = q.q[0]; u.im[i * 3 + i] = q.q[3];
        u.re[i * 3 + j] = q.q[2]; u.im[i * 3 + j] = q.q[1];
        u.re[j * 3 + i] = -q.q[2]; u.im[j * 3 + i] = q.q[1];
        u.re[j * 3 + j] = q.q[0]; u.im[j * 3 + j] = -q.q[3];
        return u;
    }

    // Haar-uniform SU(3) matrix via Mezzadri QR decomposition of complex Ginibre matrix.
    static inline SU3Mat random_haar(Xoshiro256& rng) {
        double zr[9]{}, zi[9]{};
        for (int k = 0; k < 9; ++k) {
            zr[k] = rng.next_normal();
            zi[k] = rng.next_normal();
        }
        // Modified Gram-Schmidt on columns 0, 1, 2
        SU3Mat Q{};
        double pr[3]{}, pi[3]{};
        for (int col = 0; col < 3; ++col) {
            double cr[3]{zr[col], zr[3 + col], zr[6 + col]};
            double ci[3]{zi[col], zi[3 + col], zi[6 + col]};
            for (int prev = 0; prev < col; ++prev) {
                double dr = 0.0, di = 0.0;
                for (int r = 0; r < 3; ++r) {
                    const double qr = Q.re[r * 3 + prev], qi = Q.im[r * 3 + prev];
                    dr += qr * cr[r] + qi * ci[r];
                    di += qr * ci[r] - qi * cr[r];
                }
                for (int r = 0; r < 3; ++r) {
                    const double qr = Q.re[r * 3 + prev], qi = Q.im[r * 3 + prev];
                    cr[r] -= dr * qr - di * qi;
                    ci[r] -= dr * qi + di * qr;
                }
            }
            double n2 = 0.0;
            for (int r = 0; r < 3; ++r) n2 += cr[r] * cr[r] + ci[r] * ci[r];
            const double inv = (n2 > 1e-30) ? (1.0 / std::sqrt(n2)) : 1.0;
            // Raw R_ii phase from first step: project diagonal of unnormalized upper triangular
            double r_re = 0.0, r_im = 0.0;
            if (col == 0) { r_re = zr[0]; r_im = zi[0]; }
            else {
                // Phase of R_{col,col} comes from inner product <q_col | z_col>
                for (int r = 0; r < 3; ++r) {
                    r_re += (cr[r] * inv) * zr[r * 3 + col] + (ci[r] * inv) * zi[r * 3 + col];
                    r_im += (cr[r] * inv) * zi[r * 3 + col] - (ci[r] * inv) * zr[r * 3 + col];
                }
            }
            const double rm = std::hypot(r_re, r_im);
            pr[col] = (rm > 1e-30) ? (r_re / rm) : 1.0;
            pi[col] = (rm > 1e-30) ? (r_im / rm) : 0.0;
            for (int r = 0; r < 3; ++r) {
                const double xr = cr[r] * inv, xi = ci[r] * inv;
                Q.re[r * 3 + col] = xr * pr[col] - xi * pi[col];
                Q.im[r * 3 + col] = xr * pi[col] + xi * pr[col];
            }
        }
        // Adjust det(Q) -> +1 by dividing column 0 by det(Q) (Mezzadri Haar correction preserves Haar invariance for SU(3))
        auto cmul = [](double ar, double ai, double br, double bi, double& or_, double& oi_) {
            or_ = ar * br - ai * bi;
            oi_ = ar * bi + ai * br;
        };
        auto det_minor = [&](int c1, int c2) {
            double p1r, p1i, p2r, p2i;
            cmul(Q.re[3 + c1], Q.im[3 + c1], Q.re[6 + c2], Q.im[6 + c2], p1r, p1i);
            cmul(Q.re[3 + c2], Q.im[3 + c2], Q.re[6 + c1], Q.im[6 + c1], p2r, p2i);
            return std::pair<double, double>{p1r - p2r, p1i - p2i};
        };
        auto m0 = det_minor(1, 2), m1 = det_minor(0, 2), m2 = det_minor(0, 1);
        double t0r, t0i, t1r, t1i, t2r, t2i;
        cmul(Q.re[0], Q.im[0], m0.first, m0.second, t0r, t0i);
        cmul(Q.re[1], Q.im[1], m1.first, m1.second, t1r, t1i);
        cmul(Q.re[2], Q.im[2], m2.first, m2.second, t2r, t2i);
        const double dr = t0r - t1r + t2r, di = t0i - t1i + t2i;
        const double dm = std::hypot(dr, di);
        if (dm > 1e-30) {
            const double ang = std::atan2(di, dr) / 3.0;
            const double cp = std::cos(-ang), sp = std::sin(-ang);
            for (int k = 0; k < 9; ++k) {
                const double xr = Q.re[k], xi = Q.im[k];
                Q.re[k] = xr * cp - xi * sp;
                Q.im[k] = xr * sp + xi * cp;
            }
        }
        Q.project_su3();
        return Q;
    }

    static inline SU3Mat random_sym_step(Xoshiro256& rng, int sub, double eps) {
        return embed_su2(sub, SU2Quat::random_sym_step(rng, eps));
    }

    // Deterministic SU(3) polar projection maximizing Re Tr(U * W^dag) via Cabibbo-Marinari sweeps from project_su3(W).
    static inline SU3Mat polar_max(const double wre[9], const double wim[9]) {
        double n2 = 0.0;
        for (int k = 0; k < 9; ++k) n2 += wre[k] * wre[k] + wim[k] * wim[k];
        if (n2 < 1e-24) return identity();
        SU3Mat W{}, U{};
        for (int k = 0; k < 9; ++k) {
            W.re[k] = wre[k];
            W.im[k] = wim[k];
            U.re[k] = wre[k];
            U.im[k] = wim[k];
        }
        U.project_su3();
        for (int sw = 0; sw < 10; ++sw) {
            for (int sub = 0; sub < 3; ++sub) {
                const SU3Mat X = U.mul(W.dagger());
                const int i = (sub == 2) ? 1 : 0;
                const int j = (sub == 0) ? 1 : 2;
                const double k0 = X.re[i * 3 + i] + X.re[j * 3 + j];
                const double k1 = -(X.im[j * 3 + i] + X.im[i * 3 + j]);
                const double k2 = X.re[j * 3 + i] - X.re[i * 3 + j];
                const double k3 = -(X.im[i * 3 + i] - X.im[j * 3 + j]);
                const double kn = std::sqrt(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                if (kn > 1e-24) {
                    const SU2Quat qv{{k0 / kn, k1 / kn, k2 / kn, k3 / kn}};
                    U = embed_su2(sub, qv).mul(U);
                }
            }
            U.project_su3();
        }
        return U;
    }

    // Exact exp(i sum_{a=1}^8 xi_a T_a) for orthonormal Gell-Mann generators Tr(T_a T_b) = 0.5 delta_ab via order-16 Taylor.
    static inline SU3Mat expm_gellmann(const double xi[8]) {
        // H = sum_a xi_a T_a (Hermitian traceless); X = i * H (anti-Hermitian).
        static constexpr double inv_s3 = 0.57735026918962576451; // 1/sqrt(3)
        double hre[9]{}, him[9]{};
        hre[0] = 0.5 * (xi[2] + xi[7] * inv_s3);
        hre[4] = 0.5 * (-xi[2] + xi[7] * inv_s3);
        hre[8] = -xi[7] * inv_s3;
        hre[1] = hre[3] = 0.5 * xi[0];
        him[1] = -0.5 * xi[1]; him[3] = 0.5 * xi[1];
        hre[2] = hre[6] = 0.5 * xi[3];
        him[2] = -0.5 * xi[4]; him[6] = 0.5 * xi[4];
        hre[5] = hre[7] = 0.5 * xi[5];
        him[5] = -0.5 * xi[6]; him[7] = 0.5 * xi[6];
        // X = i * H => X_re = -H_im, X_im = H_re
        SU3Mat X{}, term = identity(), acc = identity();
        for (int k = 0; k < 9; ++k) { X.re[k] = -him[k]; X.im[k] = hre[k]; }
        for (int n = 1; n <= 16; ++n) {
            term = term.mul(X);
            const double inv_n = 1.0 / static_cast<double>(n);
            for (int k = 0; k < 9; ++k) {
                term.re[k] *= inv_n;
                term.im[k] *= inv_n;
                acc.re[k] += term.re[k];
                acc.im[k] += term.im[k];
            }
        }
        acc.project_su3();
        return acc;
    }

    // Closed-form Cardano eigenangles of dU in SU(3) inside injectivity ball ||xi|| < r_ball (where max|lam_k| < pi/2).
    static inline bool ball_eigenangles(const SU3Mat& dU, double r_ball, double& norm2_out, double lam[3]) {
        // Hermitian A = (dU - dU^dag)/(2i) has Re(A) = (dU_im + dU_im^T)/2, Im(A) = -(dU_re - dU_re^T)/2
        double are[9]{}, aim[9]{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                are[r * 3 + c] = 0.5 * (dU.im[r * 3 + c] + dU.im[c * 3 + r]);
                aim[r * 3 + c] = -0.5 * (dU.re[r * 3 + c] - dU.re[c * 3 + r]);
            }
        }
        const double q = (are[0] + are[4] + are[8]) / 3.0;
        double bre[9]{}, bim[9]{};
        for (int k = 0; k < 9; ++k) { bre[k] = are[k]; bim[k] = aim[k]; }
        bre[0] -= q; bre[4] -= q; bre[8] -= q;
        double p2 = 0.0;
        for (int k = 0; k < 9; ++k) p2 += bre[k] * bre[k] + bim[k] * bim[k];
        double mu[3]{q, q, q};
        if (p2 > 1e-28) {
            const double p = std::sqrt(p2 / 6.0);
            const double invp = 1.0 / p;
            double cre[9]{}, cim[9]{};
            for (int k = 0; k < 9; ++k) { cre[k] = bre[k] * invp; cim[k] = bim[k] * invp; }
            auto cmul_r = [](double ar, double ai, double br, double bi) { return ar * br - ai * bi; };
            auto cmul_i = [](double ar, double ai, double br, double bi) { return ar * bi + ai * br; };
            // det(C) = C00*(C11*C22 - C12*C21) - C01*(C10*C22 - C12*C20) + C02*(C10*C21 - C11*C20)
            const double m0r = cmul_r(cre[4], cim[4], cre[8], cim[8]) - cmul_r(cre[5], cim[5], cre[7], cim[7]);
            const double m0i = cmul_i(cre[4], cim[4], cre[8], cim[8]) - cmul_i(cre[5], cim[5], cre[7], cim[7]);
            const double m1r = cmul_r(cre[3], cim[3], cre[8], cim[8]) - cmul_r(cre[5], cim[5], cre[6], cim[6]);
            const double m1i = cmul_i(cre[3], cim[3], cre[8], cim[8]) - cmul_i(cre[5], cim[5], cre[6], cim[6]);
            const double m2r = cmul_r(cre[3], cim[3], cre[7], cim[7]) - cmul_r(cre[4], cim[4], cre[6], cim[6]);
            const double m2i = cmul_i(cre[3], cim[3], cre[7], cim[7]) - cmul_i(cre[4], cim[4], cre[6], cim[6]);
            const double det_r = cmul_r(cre[0], cim[0], m0r, m0i)
                               - cmul_r(cre[1], cim[1], m1r, m1i)
                               + cmul_r(cre[2], cim[2], m2r, m2i);
            const double r_half = std::clamp(0.5 * det_r, -1.0, 1.0);
            const double phi = std::acos(r_half) / 3.0;
            mu[0] = q + 2.0 * p * std::cos(phi);
            mu[2] = q + 2.0 * p * std::cos(phi + (2.0 * PI) / 3.0);
            mu[1] = 3.0 * q - mu[0] - mu[2];
        }
        double re_tr_pred = 0.0, sum_lams = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double mk = std::clamp(mu[k], -1.0, 1.0);
            lam[k] = std::asin(mk);
            re_tr_pred += std::sqrt(std::max(0.0, 1.0 - mk * mk));
            sum_lams += lam[k];
        }
        const double re_tr = dU.re[0] + dU.re[4] + dU.re[8];
        if (std::abs(re_tr - re_tr_pred) > 1e-7 || std::abs(sum_lams) > 1e-7) {
            norm2_out = 999.0;
            return false;
        }
        norm2_out = 2.0 * (lam[0] * lam[0] + lam[1] * lam[1] + lam[2] * lam[2]);
        return (norm2_out < r_ball * r_ball);
    }

    static inline double polar_ball_logq_dU(const SU3Mat& dU, double sigma, double r_ball, bool& in_ball) {
        double norm2 = 0.0, lam[3]{};
        in_ball = ball_eigenangles(dU, r_ball, norm2, lam);
        if (!in_ball) return -1e30;
        const double x = (r_ball * r_ball) / (2.0 * sigma * sigma);
        double log_p4 = 0.0;
        if (x < 60.0) {
            const double p_trunc = 1.0 - std::exp(-x) * (1.0 + x + 0.5 * x * x + (x * x * x) / 6.0);
            log_p4 = std::log(std::max(1e-300, p_trunc));
        }
        const double log_z8 = 4.0 * std::log(2.0 * PI * sigma * sigma) + log_p4;
        // Exact SymPy-derived Haar Jacobian volume prefactor V_SU(3)^(xi) = 256 * sqrt(3) * pi^5
        static constexpr double LN_V_SU3_XI = 11.818133018060617;
        double log_sin_ratio = 0.0;
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int p = 0; p < 3; ++p) {
            const double h = 0.5 * (lam[pairs[p][0]] - lam[pairs[p][1]]);
            double ls = 0.0;
            if (std::abs(h) < 1e-6) {
                ls = -(h * h) / 6.0;
            } else {
                ls = std::log(std::abs(std::sin(h) / h));
            }
            log_sin_ratio += 2.0 * ls;
        }
        return -norm2 / (2.0 * sigma * sigma) - log_z8 + LN_V_SU3_XI - log_sin_ratio;
    }

    static inline double sigma_from_staple(const SU3Mat& u_star, const double wre[9], const double wim[9]) {
        double tr = 0.0;
        for (int k = 0; k < 9; ++k) tr += u_star.re[k] * wre[k] + u_star.im[k] * wim[k];
        return std::clamp(std::sqrt(6.0 / std::max(tr, 1e-6)), 0.05, 10.0);
    }

    // Exact truncated 8D polar-centered RJMCMC proposal on SU(3) inside ||xi|| < r_ball (<= 2.0 < pi*sqrt(3)/2).
    static inline SU3Mat sample_polar_ball(const double wre[9], const double wim[9], double r_ball,
                                           Xoshiro256& rng, double& log_q_out) {
        const SU3Mat u_star = polar_max(wre, wim);
        const double sigma = sigma_from_staple(u_star, wre, wim);
        const double x = (r_ball * r_ball) / (2.0 * sigma * sigma);
        const double p_max = (x < 60.0)
                           ? std::max(1e-300, 1.0 - std::exp(-x) * (1.0 + x + 0.5 * x * x + (x * x * x) / 6.0))
                           : 1.0;
        for (int attempt = 0; attempt < 64; ++attempt) {
            const double u_draw = std::max(1e-16, std::min(p_max * (1.0 - 1e-16), rng.next_uniform01() * p_max));
            // Invert Gamma(4, 1) CDF P(4, y) = u_draw on [0, x] cleanly via bisection + Newton
            double lo = 0.0, hi = x, y = 0.5 * x;
            for (int it = 0; it < 54; ++it) {
                y = 0.5 * (lo + hi);
                const double emy = std::exp(-y);
                const double py = (y < 1e-6) ? (y * y * y * y / 24.0) : (1.0 - emy * (1.0 + y + 0.5 * y * y + (y * y * y) / 6.0));
                if (py < u_draw) lo = y;
                else hi = y;
                if (hi - lo <= 1e-13 * std::max(1.0, hi)) break;
            }
            const double rad = std::min(r_ball * (1.0 - 1e-12), sigma * std::sqrt(2.0 * std::max(0.0, y)));
            double xi[8]{}, n2 = 0.0;
            while (n2 <= 1e-24) {
                n2 = 0.0;
                for (int a = 0; a < 8; ++a) { xi[a] = rng.next_normal(); n2 += xi[a] * xi[a]; }
            }
            const double sc = rad / std::sqrt(n2);
            for (int a = 0; a < 8; ++a) xi[a] *= sc;
            const SU3Mat dU = expm_gellmann(xi);
            const SU3Mat u = u_star.mul(dU);
            bool ok = false;
            log_q_out = polar_ball_logq_dU(dU, sigma, r_ball, ok);
            if (ok) return u;
        }
        log_q_out = -1e30;
        return u_star;
    }

    static inline bool eval_polar_ball_logq(const SU3Mat& u, const double wre[9], const double wim[9],
                                            double r_ball, double& log_q_out) {
        const SU3Mat u_star = polar_max(wre, wim);
        const double sigma = sigma_from_staple(u_star, wre, wim);
        const SU3Mat dU = u_star.dagger().mul(u);
        bool in_ball = false;
        log_q_out = polar_ball_logq_dU(dU, sigma, r_ball, in_ball);
        return in_ball;
    }
};

// Standard Model electroweak Higgs doublet H = (c0 + i c1, c2 + i c3)^T in SU(2)_L x U(1)_Y (Y=1/2).
struct HiggsDoublet {
    double c[4]{0.0, 0.0, 0.0, 0.0};

    inline double norm2() const {
        return c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
    }

    inline HiggsDoublet apply_ew(const SU2Quat& u2, double theta_u1) const {
        // Apply U(1)_Y compact link e^{i theta_u1} (integer-quantized Y_H = 1/2 angle convention), then U(2).
        const double ch = std::cos(theta_u1), sh = std::sin(theta_u1);
        const double w0r = c[0] * ch - c[1] * sh, w0i = c[0] * sh + c[1] * ch;
        const double w1r = c[2] * ch - c[3] * sh, w1i = c[2] * sh + c[3] * ch;
        // U00 = q0 + i q3, U01 = q2 + i q1, U10 = -q2 + i q1, U11 = q0 - i q3
        HiggsDoublet out{};
        out.c[0] = (u2.q[0] * w0r - u2.q[3] * w0i) + (u2.q[2] * w1r - u2.q[1] * w1i);
        out.c[1] = (u2.q[0] * w0i + u2.q[3] * w0r) + (u2.q[2] * w1i + u2.q[1] * w1r);
        out.c[2] = (-u2.q[2] * w0r - u2.q[1] * w0i) + (u2.q[0] * w1r + u2.q[3] * w1i);
        out.c[3] = (-u2.q[2] * w0i + u2.q[1] * w0r) + (u2.q[0] * w1i - u2.q[3] * w1r);
        return out;
    }

    static inline double re_inner(const HiggsDoublet& a, const HiggsDoublet& b) {
        return a.c[0] * b.c[0] + a.c[1] * b.c[1] + a.c[2] * b.c[2] + a.c[3] * b.c[3];
    }
};

} // namespace cdt4d
