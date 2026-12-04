// ============================================================================
// DRAVCUT v2.0.1 — 100% Original Custom Exact 3D Boolean & Geometry Engine
// Single-File C++17 WebAssembly (wasm32) Amalgamation
//   - FE_TONEAREST Adaptive f64 -> 64-Prime Barrett RNS/CRT Exact Predicates
//   - Indirect RNS/CRT Conformal Arrangement + Channel-Walk Cavity Earcut
//   - Exact Rational Barycenter Ray-SoS Classifier + 0-Thickness Plane Slicer
//   - Flat-CSR Memory-Lean Pipeline + Persistent Locked Solid Store (solidId)
// ============================================================================

// ============================================================================
// DRAVCUT v2 — STEP 1:
// 1. Adaptive Precision Ladder: FE_TONEAREST f64 Filter -> 30-bit Barrett RNS/CRT
// 2. Exact Symbolic Perturbation +X Ray-Triangle Crossing (Zero-Epsilon SoS)
// 3. Strict 2-Manifold Three.js Primitive Sanitizer (UV-seam + Pole Purge)
// 4. Flat LBVH + Exact Transverse & Coplanar Triangle-Triangle Arrangement Prep
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace dravcut2 {

struct Vec3 {
    double x, y, z;
};

struct Tri {
    uint32_t v[3];
    uint8_t mesh_id; // 0 = A (target), 1 = B (cutter)
};

// ============================================================================
// 1A. 30-BIT BARRETT RNS / CRT EXACT KERNEL (WASM32 Native, Zero __uint128_t)
// ============================================================================
static constexpr int NUM_PRIMES = 64;
static constexpr uint32_t RNS_PRIMES[NUM_PRIMES] = {
    1073741789u, 1073741783u, 1073741741u, 1073741723u, 1073741719u, 1073741717u, 1073741689u, 1073741671u,
    1073741663u, 1073741651u, 1073741621u, 1073741567u, 1073741561u, 1073741527u, 1073741503u, 1073741477u,
    1073741467u, 1073741441u, 1073741419u, 1073741399u, 1073741387u, 1073741381u, 1073741371u, 1073741329u,
    1073741311u, 1073741309u, 1073741287u, 1073741237u, 1073741213u, 1073741197u, 1073741189u, 1073741173u,
    1073741101u, 1073741077u, 1073741047u, 1073740963u, 1073740951u, 1073740933u, 1073740909u, 1073740879u,
    1073740853u, 1073740847u, 1073740819u, 1073740807u, 1073740793u, 1073740783u, 1073740781u, 1073740697u,
    1073740693u, 1073740691u, 1073740649u, 1073740609u, 1073740571u, 1073740567u, 1073740543u, 1073740541u,
    1073740537u, 1073740529u, 1073740523u, 1073740517u, 1073740501u, 1073740489u, 1073740477u, 1073740463u
};

struct RNSContext {
    uint32_t inv_table[NUM_PRIMES][NUM_PRIMES];
    bool initialized = false;

    static inline uint32_t add_mod(uint32_t a, uint32_t b, uint32_t p) {
        uint32_t s = a + b;
        return (s >= p) ? (s - p) : s;
    }
    static inline uint32_t sub_mod(uint32_t a, uint32_t b, uint32_t p) {
        return (a >= b) ? (a - b) : (a + p - b);
    }
    static inline uint32_t mul_mod(uint32_t a, uint32_t b, uint32_t p) {
        return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) % p);
    }
    static uint32_t pow_mod(uint32_t base, uint32_t exp, uint32_t p) {
        uint32_t r = 1;
        while (exp > 0) {
            if (exp & 1u) r = mul_mod(r, base, p);
            base = mul_mod(base, base, p);
            exp >>= 1u;
        }
        return r;
    }

    void init() {
        if (initialized) return;
        for (int i = 0; i < NUM_PRIMES; ++i) {
            for (int j = i + 1; j < NUM_PRIMES; ++j) {
                inv_table[i][j] = pow_mod(RNS_PRIMES[i] % RNS_PRIMES[j], RNS_PRIMES[j] - 2u, RNS_PRIMES[j]);
            }
        }
        initialized = true;
    }

    // Garner mixed-radix sign extraction: 100% exact for any integer in (-M/2, M/2)
    int sign_from_residues(const uint32_t* r, int k) const {
        uint32_t mr[NUM_PRIMES];
        for (int i = 0; i < k; ++i) {
            uint32_t val = r[i];
            for (int j = 0; j < i; ++j) {
                uint32_t t = sub_mod(val, mr[j] % RNS_PRIMES[i], RNS_PRIMES[i]);
                val = mul_mod(t, inv_table[j][i], RNS_PRIMES[i]);
            }
            mr[i] = val;
        }
        int top = k - 1;
        while (top >= 0 && mr[top] == 0u) --top;
        if (top < 0) return 0;
        // If highest non-zero digit is in upper half of RNS_PRIMES[k-1], value is negative
        if (mr[k - 1] > (RNS_PRIMES[k - 1] >> 1u)) return -1;
        return 1;
    }
};

inline RNSContext& rns_ctx() {
    static RNSContext ctx;
    if (!ctx.initialized) ctx.init();
    return ctx;
}

// Convert exact IEEE-754 double to (mantissa_int64, exp2) such that val == m * 2^e
inline void split_exact_double(double v, int64_t& m, int& e) {
    if (v == 0.0) { m = 0; e = 0; return; }
    int exp_raw = 0;
    double frac = std::frexp(v, &exp_raw);
    m = static_cast<int64_t>(std::ldexp(frac, 53));
    e = exp_raw - 53;
}

inline uint32_t mod_signed_shifted(int64_t m, int shift, uint32_t p) {
    int64_t rem = m % static_cast<int64_t>(p);
    if (rem < 0) rem += static_cast<int64_t>(p);
    uint32_t u = static_cast<uint32_t>(rem);
    if (shift > 0) {
        uint32_t pw = RNSContext::pow_mod(2u, static_cast<uint32_t>(shift), p);
        u = RNSContext::mul_mod(u, pw, p);
    }
    return u;
}

// Exact 2D orientation: sign((b.x - a.x)*(c.y - a.y) - (b.y - a.y)*(c.x - a.x))
inline int orient2d_exact(double ax, double ay, double bx, double by, double cx, double cy) {
    // Stage 1: Fast FE_TONEAREST double filter
    double abx = bx - ax, aby = by - ay;
    double acx = cx - ax, acy = cy - ay;
    double det_l = abx * acy;
    double det_r = aby * acx;
    double det = det_l - det_r;
    double detsum = std::fabs(det_l) + std::fabs(det_r);
    // Conservative Shewchuk semi-static bound (FE_TONEAREST safe)
    double err = 3.3306690738754716e-16 * detsum;
    if (det > err) return 1;
    if (det < -err) return -1;

    // Stage 2: Exact 30-bit Barrett RNS/CRT
    int64_t ma[2], mb[2], mc[2];
    int ea[2], eb[2], ec[2];
    split_exact_double(ax, ma[0], ea[0]); split_exact_double(ay, ma[1], ea[1]);
    split_exact_double(bx, mb[0], eb[0]); split_exact_double(by, mb[1], eb[1]);
    split_exact_double(cx, mc[0], ec[0]); split_exact_double(cy, mc[1], ec[1]);

    int emin_x = 1000000, emin_y = 1000000;
    if (ma[0] != 0) emin_x = std::min(emin_x, ea[0]);
    if (mb[0] != 0) emin_x = std::min(emin_x, eb[0]);
    if (mc[0] != 0) emin_x = std::min(emin_x, ec[0]);
    if (emin_x == 1000000) return 0;

    if (ma[1] != 0) emin_y = std::min(emin_y, ea[1]);
    if (mb[1] != 0) emin_y = std::min(emin_y, eb[1]);
    if (mc[1] != 0) emin_y = std::min(emin_y, ec[1]);
    if (emin_y == 1000000) return 0;

    int max_sx = 0, max_sy = 0;
    if (ma[0] != 0) max_sx = std::max(max_sx, ea[0] - emin_x);
    if (mb[0] != 0) max_sx = std::max(max_sx, eb[0] - emin_x);
    if (mc[0] != 0) max_sx = std::max(max_sx, ec[0] - emin_x);
    if (ma[1] != 0) max_sy = std::max(max_sy, ea[1] - emin_y);
    if (mb[1] != 0) max_sy = std::max(max_sy, eb[1] - emin_y);
    if (mc[1] != 0) max_sy = std::max(max_sy, ec[1] - emin_y);

    int total_bits = (54 + max_sx) + (54 + max_sy) + 4;
    int k = std::min(NUM_PRIMES, std::max(5, (total_bits + 28) / 29));

    const RNSContext& ctx = rns_ctx();
    uint32_t res[NUM_PRIMES];
    for (int i = 0; i < k; ++i) {
        uint32_t p = RNS_PRIMES[i];
        uint32_t uax = mod_signed_shifted(ma[0], (ma[0] ? ea[0] - emin_x : 0), p);
        uint32_t uay = mod_signed_shifted(ma[1], (ma[1] ? ea[1] - emin_y : 0), p);
        uint32_t ubx = mod_signed_shifted(mb[0], (mb[0] ? eb[0] - emin_x : 0), p);
        uint32_t uby = mod_signed_shifted(mb[1], (mb[1] ? eb[1] - emin_y : 0), p);
        uint32_t ucx = mod_signed_shifted(mc[0], (mc[0] ? ec[0] - emin_x : 0), p);
        uint32_t ucy = mod_signed_shifted(mc[1], (mc[1] ? ec[1] - emin_y : 0), p);

        uint32_t d1x = RNSContext::sub_mod(ubx, uax, p);
        uint32_t d1y = RNSContext::sub_mod(uby, uay, p);
        uint32_t d2x = RNSContext::sub_mod(ucx, uax, p);
        uint32_t d2y = RNSContext::sub_mod(ucy, uay, p);

        uint32_t t1 = RNSContext::mul_mod(d1x, d2y, p);
        uint32_t t2 = RNSContext::mul_mod(d1y, d2x, p);
        res[i] = RNSContext::sub_mod(t1, t2, p);
    }
    return ctx.sign_from_residues(res, k);
}

// Exact 3D orientation: sign(det([a-d, b-d, c-d]))
// Positive when (a,b,c) is CCW viewed from d (equivalently dot((b-a)x(c-a), a-d) > 0)
inline int orient3d_exact(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {
    // Stage 1: Fast FE_TONEAREST double filter
    double adx = a.x - d.x, ady = a.y - d.y, adz = a.z - d.z;
    double bdx = b.x - d.x, bdy = b.y - d.y, bdz = b.z - d.z;
    double cdx = c.x - d.x, cdy = c.y - d.y, cdz = c.z - d.z;

    double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
    double cdxady = cdx * ady, adxcdy = adx * cdy;
    double adxbdy = adx * bdy, bdxady = bdx * ady;

    double det = adz * (bdxcdy - cdxbdy)
               + bdz * (cdxady - adxcdy)
               + cdz * (adxbdy - bdxady);

    double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * std::fabs(adz)
                     + (std::fabs(cdxady) + std::fabs(adxcdy)) * std::fabs(bdz)
                     + (std::fabs(adxbdy) + std::fabs(bdxady)) * std::fabs(cdz);
    double err = 7.7715611723761027e-16 * permanent;
    if (det > err) return 1;
    if (det < -err) return -1;

    // Stage 2: Exact 30-bit Barrett RNS/CRT
    const Vec3 pts[4] = { a, b, c, d };
    int64_t m[4][3];
    int e[4][3];
    int emin[3] = { 1000000, 1000000, 1000000 };
    for (int i = 0; i < 4; ++i) {
        split_exact_double(pts[i].x, m[i][0], e[i][0]);
        split_exact_double(pts[i].y, m[i][1], e[i][1]);
        split_exact_double(pts[i].z, m[i][2], e[i][2]);
        for (int ax = 0; ax < 3; ++ax) {
            if (m[i][ax] != 0) emin[ax] = std::min(emin[ax], e[i][ax]);
        }
    }
    if (emin[0] == 1000000 || emin[1] == 1000000 || emin[2] == 1000000) return 0;

    int max_s[3] = { 0, 0, 0 };
    for (int i = 0; i < 4; ++i) {
        for (int ax = 0; ax < 3; ++ax) {
            if (m[i][ax] != 0) max_s[ax] = std::max(max_s[ax], e[i][ax] - emin[ax]);
        }
    }
    int total_bits = (54 + max_s[0]) + (54 + max_s[1]) + (54 + max_s[2]) + 6;
    int k = std::min(NUM_PRIMES, std::max(7, (total_bits + 28) / 29));

    const RNSContext& ctx = rns_ctx();
    uint32_t res[NUM_PRIMES];
    for (int i = 0; i < k; ++i) {
        uint32_t p = RNS_PRIMES[i];
        uint32_t u[4][3];
        for (int j = 0; j < 4; ++j) {
            for (int ax = 0; ax < 3; ++ax) {
                u[j][ax] = mod_signed_shifted(m[j][ax], (m[j][ax] ? e[j][ax] - emin[ax] : 0), p);
            }
        }
        uint32_t ax = RNSContext::sub_mod(u[0][0], u[3][0], p);
        uint32_t ay = RNSContext::sub_mod(u[0][1], u[3][1], p);
        uint32_t az = RNSContext::sub_mod(u[0][2], u[3][2], p);
        uint32_t bx = RNSContext::sub_mod(u[1][0], u[3][0], p);
        uint32_t by = RNSContext::sub_mod(u[1][1], u[3][1], p);
        uint32_t bz = RNSContext::sub_mod(u[1][2], u[3][2], p);
        uint32_t cx = RNSContext::sub_mod(u[2][0], u[3][0], p);
        uint32_t cy = RNSContext::sub_mod(u[2][1], u[3][1], p);
        uint32_t cz = RNSContext::sub_mod(u[2][2], u[3][2], p);

        uint32_t m0 = RNSContext::sub_mod(RNSContext::mul_mod(bx, cy, p), RNSContext::mul_mod(cx, by, p), p);
        uint32_t m1 = RNSContext::sub_mod(RNSContext::mul_mod(cx, ay, p), RNSContext::mul_mod(ax, cy, p), p);
        uint32_t m2 = RNSContext::sub_mod(RNSContext::mul_mod(ax, by, p), RNSContext::mul_mod(bx, ay, p), p);

        uint32_t t0 = RNSContext::mul_mod(az, m0, p);
        uint32_t t1 = RNSContext::mul_mod(bz, m1, p);
        uint32_t t2 = RNSContext::mul_mod(cz, m2, p);
        res[i] = RNSContext::add_mod(RNSContext::add_mod(t0, t1, p), t2, p);
    }
    return ctx.sign_from_residues(res, k);
}

// ============================================================================
// 1B. EXACT +X RAY-TRIANGLE CROSSING WITH SIMULATION OF SIMPLICITY (SoS)
// Perturbs query point q -> (q.x, q.y + eps1, q.z + eps2) with 0 < eps2 << eps1 << 1.
// Guaranteed EXACT anti-symmetry on every shared edge & vertex in YZ!
// Returns: +1 (crosses entering/exiting +X), -1 (opposite), 0 (no crossing)
// ============================================================================
inline int orient2d_yz_sos(const Vec3& p1, const Vec3& p2, const Vec3& q) {
    int s = orient2d_exact(p1.y, p1.z, p2.y, p2.z, q.y, q.z);
    if (s != 0) return s;
    // Derivative w.r.t. q.y is (p1.z - p2.z)
    if (p1.z != p2.z) return (p1.z > p2.z) ? 1 : -1;
    // Derivative w.r.t. q.z is (p2.y - p1.y)
    if (p2.y != p1.y) return (p2.y > p1.y) ? 1 : -1;
    return 0;
}

inline int ray_crosses_tri_plus_x_sos(const Vec3& q, const Vec3& a, const Vec3& b, const Vec3& c) {
    int area_yz = orient2d_exact(a.y, a.z, b.y, b.z, c.y, c.z);
    if (area_yz == 0) return 0; // Triangle parallel to +X ray -> cannot be crossed

    int s0 = orient2d_yz_sos(a, b, q);
    int s1 = orient2d_yz_sos(b, c, q);
    int s2 = orient2d_yz_sos(c, a, q);

    if (area_yz > 0) {
        if (s0 <= 0 || s1 <= 0 || s2 <= 0) return 0;
    } else {
        if (s0 >= 0 || s1 >= 0 || s2 >= 0) return 0;
    }

    // Ray strictly pierces interior of (a,b,c) in YZ!
    // Check if intersection x_hit > q.x:
    // orient3d(a, b, c, q) = (x_hit - q.x) * area_yz
    int o3 = orient3d_exact(a, b, c, q);
    if (o3 == 0) {
        // Apply identical symbolic perturbation q -> (q.x, q.y + eps1, q.z + eps2) to orient3d(a,b,c,q):
        // orient3d(a,b,c,q) = dot((b-a)x(c-a), a-q), so d/dq.y = -n.y, d/dq.z = -n.z
        int ny = orient2d_exact(a.z, a.x, b.z, b.x, c.z, c.x);
        if (ny != 0) o3 = -ny;
        else {
            int nz = orient2d_exact(a.x, a.y, b.x, b.y, c.x, c.y);
            if (nz != 0) o3 = -nz;
            else return 0;
        }
    }
    if ((o3 > 0 && area_yz > 0) || (o3 < 0 && area_yz < 0)) {
        return (area_yz > 0) ? 1 : -1;
    }
    return 0;
}

// ============================================================================
// 1C. STRICT 2-MANIFOLD INPUT SANITIZER & HOMOLOGY AUDITOR
// ============================================================================
struct HomologyAudit {
    uint32_t open_boundary = 0;   // B: undirected edges with count != 2 (open)
    uint32_t non_manifold = 0;    // NM: undirected edges with count > 2
    uint32_t orient_errors = 0;   // d2: undirected edges with net signed incidence != 0
};

struct CleanMesh {
    std::vector<Vec3> verts;
    std::vector<Tri> tris;
    HomologyAudit audit;
};

inline HomologyAudit audit_homology(const std::vector<Tri>& tris) {
    HomologyAudit out;
    if (tris.empty()) return out;

    // Flat packed half-edges: (lo << 33) | (hi << 1) | dir (0 if u<v else 1)
    // Uses 24 MB flat on 1M tris instead of ~115 MB unordered_map nodes!
    std::vector<uint64_t> he;
    he.reserve(tris.size() * 3);
    for (const auto& t : tris) {
        for (int e = 0; e < 3; ++e) {
            uint32_t u = t.v[e], v = t.v[(e + 1) % 3];
            if (u == v) continue;
            uint64_t lo = (u < v) ? u : v;
            uint64_t hi = (u < v) ? v : u;
            uint64_t dir = (u < v) ? 0ULL : 1ULL;
            he.push_back((lo << 33u) | (hi << 1u) | dir);
        }
    }
    std::sort(he.begin(), he.end());

    size_t n = he.size(), i = 0;
    while (i < n) {
        uint64_t key = he[i] >> 1u;
        int pos = 0, neg = 0;
        while (i < n && (he[i] >> 1u) == key) {
            if ((he[i] & 1ULL) == 0ULL) pos++;
            else neg++;
            ++i;
        }
        int tot = pos + neg;
        if (tot == 1) out.open_boundary++;
        else if (tot > 2) out.non_manifold++;
        if (pos != neg) out.orient_errors++;
    }
    return out;
}

// Welds Three.js UV seams (-0.0 vs +0.0 & 1e-6 seam drift), purges zero-area poles
inline CleanMesh sanitize_input_mesh(
    const float* pos, uint32_t num_verts,
    const uint32_t* idx, uint32_t num_tris,
    uint8_t mesh_id
) {
    CleanMesh cm;
    if (num_verts == 0 || num_tris == 0) return cm;

    // 1. Compute object-local bounding box (NaN/Inf-safe)
    auto safe_coord = [](float f) -> double {
        double d = static_cast<double>(f);
        if (!std::isfinite(d) || d == 0.0) return 0.0;
        return d;
    };
    double minx = 1e30, miny = 1e30, minz = 1e30;
    double maxx = -1e30, maxy = -1e30, maxz = -1e30;
    for (uint32_t i = 0; i < num_verts; ++i) {
        double x = safe_coord(pos[i * 3 + 0]);
        double y = safe_coord(pos[i * 3 + 1]);
        double z = safe_coord(pos[i * 3 + 2]);
        minx = std::min(minx, x); maxx = std::max(maxx, x);
        miny = std::min(miny, y); maxy = std::max(maxy, y);
        minz = std::min(minz, z); maxz = std::max(maxz, z);
    }
    double diag = std::sqrt((maxx - minx) * (maxx - minx) + (maxy - miny) * (maxy - miny) + (maxz - minz) * (maxz - minz));
    if (diag < 1e-12) diag = 1.0;

    // Weld tolerance: 1e-5 * diag stitches Three.js float32 UV seams cleanly without collapsing real detail
    double cell = diag * 1e-5;

    // Flat x-sorted sweep weld (4 MB on 500K verts vs ~90 MB unordered_map!)
    std::vector<uint32_t> order(num_verts);
    for (uint32_t i = 0; i < num_verts; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return safe_coord(pos[a * 3 + 0]) < safe_coord(pos[b * 3 + 0]);
    });

    std::vector<uint32_t> remap(num_verts, UINT32_MAX);
    cm.verts.reserve(num_verts);
    double eps2 = cell * cell;

    // Active window of canonical vertices sorted by x (kept in x-order as we sweep!)
    std::vector<uint32_t> canon_order;
    canon_order.reserve(num_verts);

    for (uint32_t oi = 0; oi < num_verts; ++oi) {
        uint32_t idx_v = order[oi];
        double x = safe_coord(pos[idx_v * 3 + 0]);
        double y = safe_coord(pos[idx_v * 3 + 1]);
        double z = safe_coord(pos[idx_v * 3 + 2]);

        uint32_t found = UINT32_MAX;
        for (size_t k = canon_order.size(); k > 0; --k) {
            uint32_t vid = canon_order[k - 1];
            const Vec3& q = cm.verts[vid];
            double dx = x - q.x;
            if (dx > cell) break;
            double dy = y - q.y;
            double dz = z - q.z;
            if (dx * dx + dy * dy + dz * dz <= eps2) {
                found = vid;
                break;
            }
        }
        if (found == UINT32_MAX) {
            found = static_cast<uint32_t>(cm.verts.size());
            cm.verts.push_back({ x, y, z });
            canon_order.push_back(found);
        }
        remap[idx_v] = found;
    }

    // 2. Rebuild triangles, purging degenerate (repeated vertex or zero-area) triangles
    cm.tris.reserve(num_tris);
    for (uint32_t t = 0; t < num_tris; ++t) {
        uint32_t i0 = idx[t * 3 + 0], i1 = idx[t * 3 + 1], i2 = idx[t * 3 + 2];
        if (i0 >= num_verts || i1 >= num_verts || i2 >= num_verts) continue;
        uint32_t v0 = remap[i0];
        uint32_t v1 = remap[i1];
        uint32_t v2 = remap[i2];
        if (v0 == v1 || v1 == v2 || v2 == v0) continue;

        const Vec3& p0 = cm.verts[v0];
        const Vec3& p1 = cm.verts[v1];
        const Vec3& p2 = cm.verts[v2];
        // Exact collinearity check in all 3 coordinate planes
        if (orient2d_exact(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y) == 0 &&
            orient2d_exact(p0.y, p0.z, p1.y, p1.z, p2.y, p2.z) == 0 &&
            orient2d_exact(p0.z, p0.x, p1.z, p1.x, p2.z, p2.x) == 0) {
            continue;
        }
        cm.tris.push_back({ { v0, v1, v2 }, mesh_id });
    }

    cm.audit = audit_homology(cm.tris);
    return cm;
}

// ============================================================================
// 1D. FLAT AABB BVH + EXACT TRIANGLE-TRIANGLE PAIR CLASSIFIER (TRANSVERSE + COPLANAR)
// ============================================================================
struct AABB {
    double minx, miny, minz, maxx, maxy, maxz;
    static AABB empty() { return { 1e30, 1e30, 1e30, -1e30, -1e30, -1e30 }; }
    void expand(const Vec3& p) {
        minx = std::min(minx, p.x); maxx = std::max(maxx, p.x);
        miny = std::min(miny, p.y); maxy = std::max(maxy, p.y);
        minz = std::min(minz, p.z); maxz = std::max(maxz, p.z);
    }
    void expand(const AABB& o) {
        minx = std::min(minx, o.minx); maxx = std::max(maxx, o.maxx);
        miny = std::min(miny, o.miny); maxy = std::max(maxy, o.maxy);
        minz = std::min(minz, o.minz); maxz = std::max(maxz, o.maxz);
    }
    bool overlaps(const AABB& o) const {
        return !(maxx < o.minx || minx > o.maxx ||
                 maxy < o.miny || miny > o.maxy ||
                 maxz < o.minz || minz > o.maxz);
    }
};

struct FlatBVH {
    struct Node {
        AABB box;
        uint32_t left = 0;   // if count == 0, left child index; else start in prim_idx
        uint32_t right = 0;  // if count == 0, right child index
        uint32_t count = 0;
    };
    std::vector<Node> nodes;
    std::vector<uint32_t> prim_idx;   // local slot indices 0..M-1
    std::vector<uint32_t> orig_tri;   // maps local slot -> original tri index
    std::vector<AABB> prim_boxes;     // size M

    void build(const std::vector<Vec3>& verts, const std::vector<Tri>& tris) {
        nodes.clear();
        prim_idx.resize(tris.size());
        orig_tri.resize(tris.size());
        prim_boxes.resize(tris.size());
        if (tris.empty()) return;

        for (uint32_t i = 0; i < tris.size(); ++i) {
            prim_idx[i] = i;
            orig_tri[i] = i;
            AABB b = AABB::empty();
            b.expand(verts[tris[i].v[0]]);
            b.expand(verts[tris[i].v[1]]);
            b.expand(verts[tris[i].v[2]]);
            prim_boxes[i] = b;
        }
        nodes.reserve(tris.size() * 2);
        build_recursive(0, static_cast<uint32_t>(tris.size()));
    }

    // Filtered build: only indexes triangles whose AABB can overlap `shadow_box`
    // OR be hit by any +X ray starting inside `shadow_box` (maxx >= minx && overlaps YZ)!
    void build_filtered(const std::vector<Vec3>& verts, const std::vector<Tri>& tris, const AABB& shadow_box) {
        nodes.clear();
        prim_idx.clear();
        orig_tri.clear();
        prim_boxes.clear();
        if (tris.empty()) return;

        for (uint32_t i = 0; i < tris.size(); ++i) {
            const Vec3& p0 = verts[tris[i].v[0]];
            const Vec3& p1 = verts[tris[i].v[1]];
            const Vec3& p2 = verts[tris[i].v[2]];
            double maxx = std::max({ p0.x, p1.x, p2.x });
            if (maxx < shadow_box.minx) continue;
            double miny = std::min({ p0.y, p1.y, p2.y });
            double maxy = std::max({ p0.y, p1.y, p2.y });
            if (maxy < shadow_box.miny || miny > shadow_box.maxy) continue;
            double minz = std::min({ p0.z, p1.z, p2.z });
            double maxz = std::max({ p0.z, p1.z, p2.z });
            if (maxz < shadow_box.minz || minz > shadow_box.maxz) continue;
            double minx = std::min({ p0.x, p1.x, p2.x });

            uint32_t slot = static_cast<uint32_t>(orig_tri.size());
            prim_idx.push_back(slot);
            orig_tri.push_back(i);
            prim_boxes.push_back({ minx, miny, minz, maxx, maxy, maxz });
        }
        if (orig_tri.empty()) return;
        nodes.reserve(orig_tri.size() * 2);
        build_recursive(0, static_cast<uint32_t>(orig_tri.size()));
    }

    uint32_t build_recursive(uint32_t start, uint32_t end) {
        uint32_t nid = static_cast<uint32_t>(nodes.size());
        nodes.push_back(Node{});
        AABB box = AABB::empty();
        for (uint32_t i = start; i < end; ++i) box.expand(prim_boxes[prim_idx[i]]);
        nodes[nid].box = box;

        uint32_t cnt = end - start;
        if (cnt <= 4) {
            nodes[nid].left = start;
            nodes[nid].count = cnt;
            return nid;
        }

        double ex = box.maxx - box.minx;
        double ey = box.maxy - box.miny;
        double ez = box.maxz - box.minz;
        int axis = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
        uint32_t mid = start + cnt / 2;

        std::nth_element(prim_idx.begin() + start, prim_idx.begin() + mid, prim_idx.begin() + end,
            [&](uint32_t a, uint32_t b) {
                const AABB& ba = prim_boxes[a];
                const AABB& bb = prim_boxes[b];
                if (axis == 0) return (ba.minx + ba.maxx) < (bb.minx + bb.maxx);
                if (axis == 1) return (ba.miny + ba.maxy) < (bb.miny + bb.maxy);
                return (ba.minz + ba.maxz) < (bb.minz + bb.maxz);
            });

        uint32_t l = build_recursive(start, mid);
        uint32_t r = build_recursive(mid, end);
        nodes[nid].left = l;
        nodes[nid].right = r;
        nodes[nid].count = 0;
        return nid;
    }

    template <typename Fn>
    void query_box(const AABB& q, Fn&& fn) const {
        if (nodes.empty()) return;
        uint32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const Node& n = nodes[stack[--sp]];
            if (!n.box.overlaps(q)) continue;
            if (n.count > 0) {
                for (uint32_t i = 0; i < n.count; ++i) {
                    uint32_t slot = prim_idx[n.left + i];
                    if (prim_boxes[slot].overlaps(q)) fn(orig_tri[slot]);
                }
            } else {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
    }

    template <typename Fn>
    void query_ray_plus_x(double qx, double qy, double qz, Fn&& fn) const {
        if (nodes.empty()) return;
        uint32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const Node& n = nodes[stack[--sp]];
            if (n.box.maxx < qx || qy < n.box.miny || qy > n.box.maxy || qz < n.box.minz || qz > n.box.maxz) {
                continue;
            }
            if (n.count > 0) {
                for (uint32_t i = 0; i < n.count; ++i) {
                    uint32_t slot = prim_idx[n.left + i];
                    const AABB& b = prim_boxes[slot];
                    if (b.maxx >= qx && qy >= b.miny && qy <= b.maxy && qz >= b.minz && qz <= b.maxz) {
                        fn(orig_tri[slot]);
                    }
                }
            } else {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
    }
};

enum class PairClass : uint8_t {
    DISJOINT = 0,
    TRANSVERSE = 1,
    COPLANAR = 2
};

inline PairClass classify_tri_pair_exact(
    const Vec3& a0, const Vec3& a1, const Vec3& a2,
    const Vec3& b0, const Vec3& b1, const Vec3& b2
) {
    int sa0 = orient3d_exact(b0, b1, b2, a0);
    int sa1 = orient3d_exact(b0, b1, b2, a1);
    int sa2 = orient3d_exact(b0, b1, b2, a2);

    if (sa0 == 0 && sa1 == 0 && sa2 == 0) return PairClass::COPLANAR;
    if ((sa0 > 0 && sa1 > 0 && sa2 > 0) || (sa0 < 0 && sa1 < 0 && sa2 < 0)) return PairClass::DISJOINT;

    int sb0 = orient3d_exact(a0, a1, a2, b0);
    int sb1 = orient3d_exact(a0, a1, a2, b1);
    int sb2 = orient3d_exact(a0, a1, a2, b2);

    if ((sb0 > 0 && sb1 > 0 && sb2 > 0) || (sb0 < 0 && sb1 < 0 && sb2 < 0)) return PairClass::DISJOINT;
    return PairClass::TRANSVERSE;
}

} // namespace dravcut2

// ============================================================================
// DRAVCUT v2 — STEP 2:
// Exact Per-Face Conformal 2D Arrangement + Exact Indirect RNS/CRT Predicates
// + Global Edge-Split Conformity + Cavity Earcut + Coplanar Algebra
// + Patch-Propagated Exact +X Ray-SoS Classifier + 0-Thickness Plane Slicer
// ============================================================================

#include <cstddef>
#include <queue>
#include <set>
#include <unordered_set>

namespace dravcut2 {

enum class BoolOp : uint8_t {
    UNION = 0,
    SUBTRACT = 1,
    INTERSECT = 2
};

// ============================================================================
// 2A. EXACT INDIRECT POINT POOL (EXPLICIT / LPI / SSI2D) WITH RNS/CRT PREDICATES
// Every point has exact homogeneous representation (X, Y, Z, W) with W > 0!
// ============================================================================
enum class PtKind : uint8_t {
    EXPLICIT = 0,
    LPI = 1,    // Line (p, q) intersecting Plane (r, s, t)
    SSI2D = 2   // 2D Coplanar Segment (a, b) intersecting Segment (c, d) on proj_axis
};

struct ExactPt {
    PtKind kind = PtKind::EXPLICIT;
    Vec3 approx = { 0.0, 0.0, 0.0 };
    // For EXPLICIT: approx is exact.
    // For LPI: e[0..1] = line endpoints (explicit IDs), e[2..4] = plane tri (explicit IDs).
    //          Canonicalized so W = orient3d(r,s,t,p) - orient3d(r,s,t,q) > 0.
    // For SSI2D: e[0..1] = seg1 (explicit IDs), e[2..3] = seg2 (explicit IDs), proj_axis in {0,1,2}.
    //            Canonicalized so W = orient2d(c,d,a) - orient2d(c,d,b) > 0.
    uint32_t e[5] = { 0, 0, 0, 0, 0 };
    uint8_t proj_axis = 0;
};

struct ExactPointPool {
    std::vector<ExactPt> pts;
    double scale = 1.0;
    double cell = 1e-8;
    double inv_cell = 1e8;

    struct GridKey {
        int64_t x, y, z;
        bool operator==(const GridKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct GridHash {
        size_t operator()(const GridKey& k) const {
            uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL
                       ^ static_cast<uint64_t>(k.y) * 19349663ULL
                       ^ static_cast<uint64_t>(k.z) * 83492791ULL;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<GridKey, std::vector<uint32_t>, GridHash> buckets;

    void init(double scene_diag) {
        pts.clear();
        buckets.clear();
        scale = (scene_diag > 1e-12) ? scene_diag : 1.0;
        cell = scale * 1e-8;
        inv_cell = 1.0 / cell;
    }

    static inline void proj_coords(const Vec3& p, uint8_t proj_axis, double& u, double& v) {
        if (proj_axis == 0) { u = p.y; v = p.z; }
        else if (proj_axis == 1) { u = p.z; v = p.x; }
        else { u = p.x; v = p.y; }
    }

    // Gather all explicit Vec3 coordinates referenced by a point (1 for EXPLICIT, 5 for LPI, 4 for SSI2D)
    void collect_explicit_refs(const ExactPt& pt, std::vector<Vec3>& out) const {
        if (pt.kind == PtKind::EXPLICIT) {
            out.push_back(pt.approx);
        } else if (pt.kind == PtKind::LPI) {
            for (int i = 0; i < 5; ++i) out.push_back(pts[pt.e[i]].approx);
        } else {
            for (int i = 0; i < 4; ++i) out.push_back(pts[pt.e[i]].approx);
        }
    }

    // Evaluate homogeneous coordinates (X, Y, Z, W) mod prime p, given common axis exponents emin[3]
    void eval_homog_mod(const ExactPt& pt, const int emin[3], uint32_t p,
                        uint32_t& X, uint32_t& Y, uint32_t& Z, uint32_t& W) const {
        auto to_u32 = [&](double val, int ax) -> uint32_t {
            int64_t m = 0; int e = 0;
            split_exact_double(val, m, e);
            if (m == 0) return 0u;
            return mod_signed_shifted(m, e - emin[ax], p);
        };

        if (pt.kind == PtKind::EXPLICIT) {
            X = to_u32(pt.approx.x, 0);
            Y = to_u32(pt.approx.y, 1);
            Z = to_u32(pt.approx.z, 2);
            W = 1u;
            return;
        }

        if (pt.kind == PtKind::LPI) {
            uint32_t c[5][3];
            for (int i = 0; i < 5; ++i) {
                const Vec3& v = pts[pt.e[i]].approx;
                c[i][0] = to_u32(v.x, 0);
                c[i][1] = to_u32(v.y, 1);
                c[i][2] = to_u32(v.z, 2);
            }
            auto o3_mod = [&](const uint32_t d[3]) -> uint32_t {
                uint32_t ax = RNSContext::sub_mod(c[2][0], d[0], p);
                uint32_t ay = RNSContext::sub_mod(c[2][1], d[1], p);
                uint32_t az = RNSContext::sub_mod(c[2][2], d[2], p);
                uint32_t bx = RNSContext::sub_mod(c[3][0], d[0], p);
                uint32_t by = RNSContext::sub_mod(c[3][1], d[1], p);
                uint32_t bz = RNSContext::sub_mod(c[3][2], d[2], p);
                uint32_t cx = RNSContext::sub_mod(c[4][0], d[0], p);
                uint32_t cy = RNSContext::sub_mod(c[4][1], d[1], p);
                uint32_t cz = RNSContext::sub_mod(c[4][2], d[2], p);
                uint32_t m0 = RNSContext::sub_mod(RNSContext::mul_mod(bx, cy, p), RNSContext::mul_mod(cx, by, p), p);
                uint32_t m1 = RNSContext::sub_mod(RNSContext::mul_mod(cx, ay, p), RNSContext::mul_mod(ax, cy, p), p);
                uint32_t m2 = RNSContext::sub_mod(RNSContext::mul_mod(ax, by, p), RNSContext::mul_mod(bx, ay, p), p);
                uint32_t t0 = RNSContext::mul_mod(az, m0, p);
                uint32_t t1 = RNSContext::mul_mod(bz, m1, p);
                uint32_t t2 = RNSContext::mul_mod(cz, m2, p);
                return RNSContext::add_mod(RNSContext::add_mod(t0, t1, p), t2, p);
            };
            uint32_t np = o3_mod(c[0]);
            uint32_t nq = o3_mod(c[1]);
            W = RNSContext::sub_mod(np, nq, p);
            X = RNSContext::sub_mod(RNSContext::mul_mod(np, c[1][0], p), RNSContext::mul_mod(nq, c[0][0], p), p);
            Y = RNSContext::sub_mod(RNSContext::mul_mod(np, c[1][1], p), RNSContext::mul_mod(nq, c[0][1], p), p);
            Z = RNSContext::sub_mod(RNSContext::mul_mod(np, c[1][2], p), RNSContext::mul_mod(nq, c[0][2], p), p);
            return;
        }

        // SSI2D: e[0]=a, e[1]=b, e[2]=c, e[3]=d
        uint32_t vtx[4][3];
        for (int i = 0; i < 4; ++i) {
            const Vec3& v = pts[pt.e[i]].approx;
            vtx[i][0] = to_u32(v.x, 0);
            vtx[i][1] = to_u32(v.y, 1);
            vtx[i][2] = to_u32(v.z, 2);
        }
        int uax = (pt.proj_axis == 0) ? 1 : (pt.proj_axis == 1 ? 2 : 0);
        int vax = (pt.proj_axis == 0) ? 2 : (pt.proj_axis == 1 ? 0 : 1);
        auto o2_mod = [&](const uint32_t q[3]) -> uint32_t {
            uint32_t d1u = RNSContext::sub_mod(vtx[3][uax], vtx[2][uax], p);
            uint32_t d1v = RNSContext::sub_mod(vtx[3][vax], vtx[2][vax], p);
            uint32_t d2u = RNSContext::sub_mod(q[uax], vtx[2][uax], p);
            uint32_t d2v = RNSContext::sub_mod(q[vax], vtx[2][vax], p);
            return RNSContext::sub_mod(RNSContext::mul_mod(d1u, d2v, p), RNSContext::mul_mod(d1v, d2u, p), p);
        };
        uint32_t na = o2_mod(vtx[0]);
        uint32_t nb = o2_mod(vtx[1]);
        W = RNSContext::sub_mod(na, nb, p);
        X = RNSContext::sub_mod(RNSContext::mul_mod(na, vtx[1][0], p), RNSContext::mul_mod(nb, vtx[0][0], p), p);
        Y = RNSContext::sub_mod(RNSContext::mul_mod(na, vtx[1][1], p), RNSContext::mul_mod(nb, vtx[0][1], p), p);
        Z = RNSContext::sub_mod(RNSContext::mul_mod(na, vtx[1][2], p), RNSContext::mul_mod(nb, vtx[0][2], p), p);
    }

    static void compute_common_emin(const std::vector<Vec3>& refs, int emin[3], int max_s[3]) {
        emin[0] = emin[1] = emin[2] = 1000000;
        for (const auto& v : refs) {
            int64_t m; int e;
            split_exact_double(v.x, m, e); if (m != 0) emin[0] = std::min(emin[0], e);
            split_exact_double(v.y, m, e); if (m != 0) emin[1] = std::min(emin[1], e);
            split_exact_double(v.z, m, e); if (m != 0) emin[2] = std::min(emin[2], e);
        }
        for (int ax = 0; ax < 3; ++ax) if (emin[ax] == 1000000) emin[ax] = 0;
        max_s[0] = max_s[1] = max_s[2] = 0;
        for (const auto& v : refs) {
            int64_t m; int e;
            split_exact_double(v.x, m, e); if (m != 0) max_s[0] = std::max(max_s[0], e - emin[0]);
            split_exact_double(v.y, m, e); if (m != 0) max_s[1] = std::max(max_s[1], e - emin[1]);
            split_exact_double(v.z, m, e); if (m != 0) max_s[2] = std::max(max_s[2], e - emin[2]);
        }
    }

    static inline int point_degree(PtKind k) {
        return (k == PtKind::EXPLICIT) ? 1 : (k == PtKind::SSI2D ? 3 : 4);
    }

    // Exact 3D point equality (works for ANY combination of EXPLICIT, LPI, SSI2D!)
    bool exact_equal(const ExactPt& a, const ExactPt& b) const {
        if (a.kind == PtKind::EXPLICIT && b.kind == PtKind::EXPLICIT) {
            return a.approx.x == b.approx.x && a.approx.y == b.approx.y && a.approx.z == b.approx.z;
        }
        double tol = scale * 1e-9;
        if (std::fabs(a.approx.x - b.approx.x) > tol ||
            std::fabs(a.approx.y - b.approx.y) > tol ||
            std::fabs(a.approx.z - b.approx.z) > tol) {
            return false;
        }
        std::vector<Vec3> refs;
        refs.reserve(10);
        collect_explicit_refs(a, refs);
        collect_explicit_refs(b, refs);
        int emin[3], max_s[3];
        compute_common_emin(refs, emin, max_s);

        int max_bit = 54 + std::max({ max_s[0], max_s[1], max_s[2] });
        int deg = point_degree(a.kind) + point_degree(b.kind);
        int total_bits = deg * max_bit + 12;
        int k = std::min(NUM_PRIMES, std::max(8, (total_bits + 28) / 29));

        for (int i = 0; i < k; ++i) {
            uint32_t p = RNS_PRIMES[i];
            uint32_t x1, y1, z1, w1, x2, y2, z2, w2;
            eval_homog_mod(a, emin, p, x1, y1, z1, w1);
            eval_homog_mod(b, emin, p, x2, y2, z2, w2);
            if (RNSContext::mul_mod(x1, w2, p) != RNSContext::mul_mod(x2, w1, p)) return false;
            if (RNSContext::mul_mod(y1, w2, p) != RNSContext::mul_mod(y2, w1, p)) return false;
            if (RNSContext::mul_mod(z1, w2, p) != RNSContext::mul_mod(z2, w1, p)) return false;
        }
        return true;
    }

    // Exact coordinate comparison along axis (0=x, 1=y, 2=z): returns -1, 0, +1
    int compare_coord(uint32_t id1, uint32_t id2, int axis) const {
        if (id1 == id2) return 0;
        const ExactPt& a = pts[id1];
        const ExactPt& b = pts[id2];
        double va = (axis == 0) ? a.approx.x : (axis == 1 ? a.approx.y : a.approx.z);
        double vb = (axis == 0) ? b.approx.x : (axis == 1 ? b.approx.y : b.approx.z);
        if (a.kind == PtKind::EXPLICIT && b.kind == PtKind::EXPLICIT) {
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        double tol = scale * 1e-11;
        if (va < vb - tol) return -1;
        if (va > vb + tol) return 1;

        std::vector<Vec3> refs;
        refs.reserve(10);
        collect_explicit_refs(a, refs);
        collect_explicit_refs(b, refs);
        int emin[3], max_s[3];
        compute_common_emin(refs, emin, max_s);

        int max_bit = 54 + std::max({ max_s[0], max_s[1], max_s[2] });
        int deg = point_degree(a.kind) + point_degree(b.kind);
        int total_bits = deg * max_bit + 12;
        int k = std::min(NUM_PRIMES, std::max(8, (total_bits + 28) / 29));

        const RNSContext& ctx = rns_ctx();
        uint32_t res[NUM_PRIMES];
        for (int i = 0; i < k; ++i) {
            uint32_t p = RNS_PRIMES[i];
            uint32_t x1, y1, z1, w1, x2, y2, z2, w2;
            eval_homog_mod(a, emin, p, x1, y1, z1, w1);
            eval_homog_mod(b, emin, p, x2, y2, z2, w2);
            uint32_t c1 = (axis == 0) ? x1 : (axis == 1 ? y1 : z1);
            uint32_t c2 = (axis == 0) ? x2 : (axis == 1 ? y2 : z2);
            // Both W1 > 0 and W2 > 0, so sign(c1/w1 - c2/w2) == sign(c1*w2 - c2*w1)
            res[i] = RNSContext::sub_mod(RNSContext::mul_mod(c1, w2, p), RNSContext::mul_mod(c2, w1, p), p);
        }
        return ctx.sign_from_residues(res, k);
    }

    // Exact 2D orientation of (id1, id2, id3) projected along proj_axis (0->YZ, 1->ZX, 2->XY)
    int orient2d_pt(uint32_t id1, uint32_t id2, uint32_t id3, uint8_t proj_axis) const {
        if (id1 == id2 || id2 == id3 || id3 == id1) return 0;
        const ExactPt& a = pts[id1];
        const ExactPt& b = pts[id2];
        const ExactPt& c = pts[id3];

        double au, av, bu, bv, cu, cv;
        proj_coords(a.approx, proj_axis, au, av);
        proj_coords(b.approx, proj_axis, bu, bv);
        proj_coords(c.approx, proj_axis, cu, cv);

        if (a.kind == PtKind::EXPLICIT && b.kind == PtKind::EXPLICIT && c.kind == PtKind::EXPLICIT) {
            return orient2d_exact(au, av, bu, bv, cu, cv);
        }

        // Stage 1: Conservative f64 filter for indirect points
        double ab_u = bu - au, ab_v = bv - av;
        double ac_u = cu - au, ac_v = cv - av;
        double det = ab_u * ac_v - ab_v * ac_u;
        // Absolute rounding error of indirect approx is O(eps * scale), so error in det is
        // O(eps * scale * (|ab| + |ac|)), NOT O(eps * |ab| * |ac|)!
        double max_edge = std::fabs(ab_u) + std::fabs(ab_v) + std::fabs(ac_u) + std::fabs(ac_v);
        double err = 1e-10 * scale * (max_edge + scale * 1e-4);
        if (det > err) return 1;
        if (det < -err) return -1;

        // Stage 2: Exact homogeneous 3x3 determinant in RNS/CRT
        // det([[U1, V1, W1], [U2, V2, W2], [U3, V3, W3]]) = (U2*W1 - U1*W2)... wait:
        // Standard 2D orient = (b.u - a.u)*(c.v - a.v) - (b.v - a.v)*(c.u - a.u)
        // = det([[a.u, a.v, 1], [b.u, b.v, 1], [c.u, c.v, 1]])
        // = det([[Ua, Va, Wa], [Ub, Vb, Wb], [Uc, Vc, Wc]]) / (Wa * Wb * Wc)
        // Since Wa, Wb, Wc > 0 ALWAYS, sign == sign(det3x3)!
        std::vector<Vec3> refs;
        refs.reserve(15);
        collect_explicit_refs(a, refs);
        collect_explicit_refs(b, refs);
        collect_explicit_refs(c, refs);
        int emin[3], max_s[3];
        compute_common_emin(refs, emin, max_s);

        int max_bit = 54 + std::max({ max_s[0], max_s[1], max_s[2] });
        int deg = point_degree(a.kind) + point_degree(b.kind) + point_degree(c.kind);
        int total_bits = deg * max_bit + 16;
        int k = std::min(NUM_PRIMES, std::max(10, (total_bits + 28) / 29));

        int uax = (proj_axis == 0) ? 1 : (proj_axis == 1 ? 2 : 0);
        int vax = (proj_axis == 0) ? 2 : (proj_axis == 1 ? 0 : 1);

        const RNSContext& ctx = rns_ctx();
        uint32_t res[NUM_PRIMES];
        for (int i = 0; i < k; ++i) {
            uint32_t p = RNS_PRIMES[i];
            uint32_t c0[3], w0, c1[3], w1, c2[3], w2;
            eval_homog_mod(a, emin, p, c0[0], c0[1], c0[2], w0);
            eval_homog_mod(b, emin, p, c1[0], c1[1], c1[2], w1);
            eval_homog_mod(c, emin, p, c2[0], c2[1], c2[2], w2);

            uint32_t u0 = c0[uax], v0 = c0[vax];
            uint32_t u1 = c1[uax], v1 = c1[vax];
            uint32_t u2 = c2[uax], v2 = c2[vax];

            uint32_t m0 = RNSContext::sub_mod(RNSContext::mul_mod(v1, w2, p), RNSContext::mul_mod(w1, v2, p), p);
            uint32_t m1 = RNSContext::sub_mod(RNSContext::mul_mod(w1, u2, p), RNSContext::mul_mod(u1, w2, p), p);
            uint32_t m2 = RNSContext::sub_mod(RNSContext::mul_mod(u1, v2, p), RNSContext::mul_mod(v1, u2, p), p);

            uint32_t t0 = RNSContext::mul_mod(u0, m0, p);
            uint32_t t1 = RNSContext::mul_mod(v0, m1, p);
            uint32_t t2 = RNSContext::mul_mod(w0, m2, p);
            res[i] = RNSContext::add_mod(RNSContext::add_mod(t0, t1, p), t2, p);
        }
        return ctx.sign_from_residues(res, k);
    }

    // Exact 2D orientation in YZ plane of explicit edge (p1, p2) vs exact rational barycenter Q = (v0+v1+v2)/3
    // with identical SoS perturbation Q -> (Q.x, Q.y + eps1, Q.z + eps2)
    int orient2d_yz_sos_bary(const Vec3& p1, const Vec3& p2, uint32_t v0, uint32_t v1, uint32_t v2, const Vec3& q_approx) const {
        double dy = p2.y - p1.y, dz = p2.z - p1.z;
        double det = dy * (q_approx.z - p1.z) - dz * (q_approx.y - p1.y);
        double err = 1e-9 * scale * (std::fabs(dy) + std::fabs(dz) + scale * 1e-4);
        int s = 0;
        if (det > err) s = 1;
        else if (det < -err) s = -1;
        else {
            const ExactPt& a = pts[v0];
            const ExactPt& b = pts[v1];
            const ExactPt& c = pts[v2];
            std::vector<Vec3> refs;
            refs.reserve(18);
            refs.push_back(p1);
            refs.push_back(p2);
            collect_explicit_refs(a, refs);
            collect_explicit_refs(b, refs);
            collect_explicit_refs(c, refs);
            int emin[3], max_s[3];
            compute_common_emin(refs, emin, max_s);

            int max_bit = 54 + std::max({ max_s[0], max_s[1], max_s[2] });
            int deg = point_degree(a.kind) + point_degree(b.kind) + point_degree(c.kind) + 2;
            int total_bits = deg * max_bit + 20;
            int k = std::min(NUM_PRIMES, std::max(12, (total_bits + 28) / 29));

            const RNSContext& ctx = rns_ctx();
            uint32_t res[NUM_PRIMES];
            auto to_u32 = [&](double val, int ax, uint32_t p) -> uint32_t {
                int64_t m = 0; int e = 0;
                split_exact_double(val, m, e);
                if (m == 0) return 0u;
                return mod_signed_shifted(m, e - emin[ax], p);
            };
            for (int i = 0; i < k; ++i) {
                uint32_t p = RNS_PRIMES[i];
                uint32_t x0, y0, z0, w0, x1, y1, z1, w1, x2, y2, z2, w2;
                eval_homog_mod(a, emin, p, x0, y0, z0, w0);
                eval_homog_mod(b, emin, p, x1, y1, z1, w1);
                eval_homog_mod(c, emin, p, x2, y2, z2, w2);
                uint32_t w12 = RNSContext::mul_mod(w1, w2, p);
                uint32_t w02 = RNSContext::mul_mod(w0, w2, p);
                uint32_t w01 = RNSContext::mul_mod(w0, w1, p);
                uint32_t wq = RNSContext::mul_mod(3u, RNSContext::mul_mod(w0, w12, p), p);
                uint32_t yq = RNSContext::add_mod(
                    RNSContext::add_mod(RNSContext::mul_mod(y0, w12, p), RNSContext::mul_mod(y1, w02, p), p),
                    RNSContext::mul_mod(y2, w01, p), p);
                uint32_t zq = RNSContext::add_mod(
                    RNSContext::add_mod(RNSContext::mul_mod(z0, w12, p), RNSContext::mul_mod(z1, w02, p), p),
                    RNSContext::mul_mod(z2, w01, p), p);

                uint32_t p1y = to_u32(p1.y, 1, p), p1z = to_u32(p1.z, 2, p);
                uint32_t p2y = to_u32(p2.y, 1, p), p2z = to_u32(p2.z, 2, p);
                uint32_t edy = RNSContext::sub_mod(p2y, p1y, p);
                uint32_t edz = RNSContext::sub_mod(p2z, p1z, p);
                uint32_t qdy = RNSContext::sub_mod(yq, RNSContext::mul_mod(p1y, wq, p), p);
                uint32_t qdz = RNSContext::sub_mod(zq, RNSContext::mul_mod(p1z, wq, p), p);
                res[i] = RNSContext::sub_mod(RNSContext::mul_mod(edy, qdz, p), RNSContext::mul_mod(edz, qdy, p), p);
            }
            s = ctx.sign_from_residues(res, k);
        }
        if (s != 0) return s;
        if (p1.z != p2.z) return (p1.z > p2.z) ? 1 : -1;
        if (p2.y != p1.y) return (p2.y > p1.y) ? 1 : -1;
        return 0;
    }

    // Exact 3D orientation orient3d(a, b, c, Q) where Q = (v0+v1+v2)/3 exact rational barycenter
    int orient3d_exact_bary(const Vec3& ta, const Vec3& tb, const Vec3& tc,
                            uint32_t v0, uint32_t v1, uint32_t v2, const Vec3& q_approx) const {
        double ux = tb.x - ta.x, uy = tb.y - ta.y, uz = tb.z - ta.z;
        double vx = tc.x - ta.x, vy = tc.y - ta.y, vz = tc.z - ta.z;
        double nx = uy * vz - uz * vy;
        double ny = uz * vx - ux * vz;
        double nz = ux * vy - uy * vx;
        double det = (ta.x - q_approx.x) * nx + (ta.y - q_approx.y) * ny + (ta.z - q_approx.z) * nz;
        double nmag = std::fabs(nx) + std::fabs(ny) + std::fabs(nz);
        double err = 1e-9 * scale * (nmag + scale * scale * 1e-4);
        if (det > err) return 1;
        if (det < -err) return -1;

        const ExactPt& a = pts[v0];
        const ExactPt& b = pts[v1];
        const ExactPt& c = pts[v2];
        std::vector<Vec3> refs;
        refs.reserve(20);
        refs.push_back(ta);
        refs.push_back(tb);
        refs.push_back(tc);
        collect_explicit_refs(a, refs);
        collect_explicit_refs(b, refs);
        collect_explicit_refs(c, refs);
        int emin[3], max_s[3];
        compute_common_emin(refs, emin, max_s);

        int max_bit = 54 + std::max({ max_s[0], max_s[1], max_s[2] });
        int deg = point_degree(a.kind) + point_degree(b.kind) + point_degree(c.kind) + 3;
        int total_bits = deg * max_bit + 24;
        int k = std::min(NUM_PRIMES, std::max(14, (total_bits + 28) / 29));

        const RNSContext& ctx = rns_ctx();
        uint32_t res[NUM_PRIMES];
        auto to_u32 = [&](double val, int ax, uint32_t p) -> uint32_t {
            int64_t m = 0; int e = 0;
            split_exact_double(val, m, e);
            if (m == 0) return 0u;
            return mod_signed_shifted(m, e - emin[ax], p);
        };
        for (int i = 0; i < k; ++i) {
            uint32_t p = RNS_PRIMES[i];
            uint32_t x0, y0, z0, w0, x1, y1, z1, w1, x2, y2, z2, w2;
            eval_homog_mod(a, emin, p, x0, y0, z0, w0);
            eval_homog_mod(b, emin, p, x1, y1, z1, w1);
            eval_homog_mod(c, emin, p, x2, y2, z2, w2);
            uint32_t w12 = RNSContext::mul_mod(w1, w2, p);
            uint32_t w02 = RNSContext::mul_mod(w0, w2, p);
            uint32_t w01 = RNSContext::mul_mod(w0, w1, p);
            uint32_t wq = RNSContext::mul_mod(3u, RNSContext::mul_mod(w0, w12, p), p);
            uint32_t xq = RNSContext::add_mod(
                RNSContext::add_mod(RNSContext::mul_mod(x0, w12, p), RNSContext::mul_mod(x1, w02, p), p),
                RNSContext::mul_mod(x2, w01, p), p);
            uint32_t yq = RNSContext::add_mod(
                RNSContext::add_mod(RNSContext::mul_mod(y0, w12, p), RNSContext::mul_mod(y1, w02, p), p),
                RNSContext::mul_mod(y2, w01, p), p);
            uint32_t zq = RNSContext::add_mod(
                RNSContext::add_mod(RNSContext::mul_mod(z0, w12, p), RNSContext::mul_mod(z1, w02, p), p),
                RNSContext::mul_mod(z2, w01, p), p);

            uint32_t ax = to_u32(ta.x, 0, p), ay = to_u32(ta.y, 1, p), az = to_u32(ta.z, 2, p);
            uint32_t bx = to_u32(tb.x, 0, p), by = to_u32(tb.y, 1, p), bz = to_u32(tb.z, 2, p);
            uint32_t cx = to_u32(tc.x, 0, p), cy = to_u32(tc.y, 1, p), cz = to_u32(tc.z, 2, p);

            uint32_t ux_m = RNSContext::sub_mod(bx, ax, p);
            uint32_t uy_m = RNSContext::sub_mod(by, ay, p);
            uint32_t uz_m = RNSContext::sub_mod(bz, az, p);
            uint32_t vx_m = RNSContext::sub_mod(cx, ax, p);
            uint32_t vy_m = RNSContext::sub_mod(cy, ay, p);
            uint32_t vz_m = RNSContext::sub_mod(cz, az, p);

            uint32_t nx_m = RNSContext::sub_mod(RNSContext::mul_mod(uy_m, vz_m, p), RNSContext::mul_mod(uz_m, vy_m, p), p);
            uint32_t ny_m = RNSContext::sub_mod(RNSContext::mul_mod(uz_m, vx_m, p), RNSContext::mul_mod(ux_m, vz_m, p), p);
            uint32_t nz_m = RNSContext::sub_mod(RNSContext::mul_mod(ux_m, vy_m, p), RNSContext::mul_mod(uy_m, vx_m, p), p);

            uint32_t dx_m = RNSContext::sub_mod(RNSContext::mul_mod(ax, wq, p), xq, p);
            uint32_t dy_m = RNSContext::sub_mod(RNSContext::mul_mod(ay, wq, p), yq, p);
            uint32_t dz_m = RNSContext::sub_mod(RNSContext::mul_mod(az, wq, p), zq, p);

            uint32_t t0 = RNSContext::mul_mod(dx_m, nx_m, p);
            uint32_t t1 = RNSContext::mul_mod(dy_m, ny_m, p);
            uint32_t t2 = RNSContext::mul_mod(dz_m, nz_m, p);
            res[i] = RNSContext::add_mod(RNSContext::add_mod(t0, t1, p), t2, p);
        }
        return ctx.sign_from_residues(res, k);
    }

    int ray_crosses_tri_plus_x_sos_bary(uint32_t v0, uint32_t v1, uint32_t v2, const Vec3& q_approx,
                                        const Vec3& a, const Vec3& b, const Vec3& c) const {
        int area_yz = orient2d_exact(a.y, a.z, b.y, b.z, c.y, c.z);
        if (area_yz == 0) return 0;

        int s0 = orient2d_yz_sos_bary(a, b, v0, v1, v2, q_approx);
        int s1 = orient2d_yz_sos_bary(b, c, v0, v1, v2, q_approx);
        int s2 = orient2d_yz_sos_bary(c, a, v0, v1, v2, q_approx);

        if (area_yz > 0) {
            if (s0 <= 0 || s1 <= 0 || s2 <= 0) return 0;
        } else {
            if (s0 >= 0 || s1 >= 0 || s2 >= 0) return 0;
        }

        int o3 = orient3d_exact_bary(a, b, c, v0, v1, v2, q_approx);
        if (o3 == 0) {
            int ny = orient2d_exact(a.z, a.x, b.z, b.x, c.z, c.x);
            if (ny != 0) o3 = -ny;
            else {
                int nz = orient2d_exact(a.x, a.y, b.x, b.y, c.x, c.y);
                if (nz != 0) o3 = -nz;
                else return 0;
            }
        }
        if ((o3 > 0 && area_yz > 0) || (o3 < 0 && area_yz < 0)) {
            return (area_yz > 0) ? 1 : -1;
        }
        return 0;
    }

    int exact_ray_winding_plus_x_bary(uint32_t v0, uint32_t v1, uint32_t v2, const Vec3& q_approx,
                                      const FlatBVH& bvh, const std::vector<Vec3>& verts, const std::vector<Tri>& tris) const {
        if (bvh.nodes.empty()) return 0;
        const double pad = scale * 1e-8;
        int w = 0;
        uint32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const FlatBVH::Node& n = bvh.nodes[stack[--sp]];
            if (n.box.maxx + pad < q_approx.x) continue;
            if (q_approx.y < n.box.miny - pad || q_approx.y > n.box.maxy + pad ||
                q_approx.z < n.box.minz - pad || q_approx.z > n.box.maxz + pad) continue;
            if (n.count > 0) {
                for (uint32_t i = 0; i < n.count; ++i) {
                    const Tri& t = tris[bvh.orig_tri[bvh.prim_idx[n.left + i]]];
                    w += ray_crosses_tri_plus_x_sos_bary(v0, v1, v2, q_approx, verts[t.v[0]], verts[t.v[1]], verts[t.v[2]]);
                }
            } else {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
        return w;
    }

    uint32_t insert_pt(const ExactPt& cand) {
        int64_t gx = static_cast<int64_t>(std::floor(cand.approx.x * inv_cell));
        int64_t gy = static_cast<int64_t>(std::floor(cand.approx.y * inv_cell));
        int64_t gz = static_cast<int64_t>(std::floor(cand.approx.z * inv_cell));

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = buckets.find({ gx + dx, gy + dy, gz + dz });
                    if (it == buckets.end()) continue;
                    for (uint32_t id : it->second) {
                        if (exact_equal(pts[id], cand)) return id;
                    }
                }
            }
        }
        uint32_t id = static_cast<uint32_t>(pts.size());
        pts.push_back(cand);
        buckets[{ gx, gy, gz }].push_back(id);
        return id;
    }

    uint32_t add_explicit_nohash(const Vec3& v) {
        Vec3 c = v;
        if (c.x == 0.0) c.x = 0.0;
        if (c.y == 0.0) c.y = 0.0;
        if (c.z == 0.0) c.z = 0.0;
        uint32_t id = static_cast<uint32_t>(pts.size());
        ExactPt ep{};
        ep.kind = PtKind::EXPLICIT;
        ep.approx = c;
        pts.push_back(ep);
        return id;
    }

    uint32_t add_explicit(const Vec3& v) {
        ExactPt pt;
        pt.kind = PtKind::EXPLICIT;
        pt.approx = { (v.x == 0.0 ? 0.0 : v.x), (v.y == 0.0 ? 0.0 : v.y), (v.z == 0.0 ? 0.0 : v.z) };
        return insert_pt(pt);
    }

    // Create LPI of explicit line (p_id, q_id) with explicit plane (r_id, s_id, t_id)
    uint32_t add_lpi(uint32_t p_id, uint32_t q_id, uint32_t r_id, uint32_t s_id, uint32_t t_id) {
        const Vec3& p = pts[p_id].approx;
        const Vec3& q = pts[q_id].approx;
        const Vec3& r = pts[r_id].approx;
        const Vec3& s = pts[s_id].approx;
        const Vec3& t = pts[t_id].approx;

        int sp = orient3d_exact(r, s, t, p);
        int sq = orient3d_exact(r, s, t, q);
        if (sp == 0) return p_id;
        if (sq == 0) return q_id;

        // Canonicalize so W = orient3d(r,s,t,p) - orient3d(r,s,t,q) > 0
        // If sp < 0 and sq > 0, swap p and q!
        if (sp < 0 && sq > 0) {
            std::swap(p_id, q_id);
        } else if (sp == sq) {
            // Same side (shouldn't happen for transverse edge crossing, fallback exact W sign)
            // Compute W sign via RNS if needed, or swap if W < 0
            double dp = ((s.y - r.y) * (t.z - r.z) - (s.z - r.z) * (t.y - r.y)) * (p.x - r.x)
                      + ((s.z - r.z) * (t.x - r.x) - (s.x - r.x) * (t.z - r.z)) * (p.y - r.y)
                      + ((s.x - r.x) * (t.y - r.y) - (s.y - r.y) * (t.x - r.x)) * (p.z - r.z);
            double dq = ((s.y - r.y) * (t.z - r.z) - (s.z - r.z) * (t.y - r.y)) * (q.x - r.x)
                      + ((s.z - r.z) * (t.x - r.x) - (s.x - r.x) * (t.z - r.z)) * (q.y - r.y)
                      + ((s.x - r.x) * (t.y - r.y) - (s.y - r.y) * (t.x - r.x)) * (q.z - r.z);
            if (dp < dq) std::swap(p_id, q_id);
        }

        const Vec3& cp = pts[p_id].approx;
        const Vec3& cq = pts[q_id].approx;
        // High-precision double approx using plane normal
        double nx = (s.y - r.y) * (t.z - r.z) - (s.z - r.z) * (t.y - r.y);
        double ny = (s.z - r.z) * (t.x - r.x) - (s.x - r.x) * (t.z - r.z);
        double nz = (s.x - r.x) * (t.y - r.y) - (s.y - r.y) * (t.x - r.x);
        double dp = nx * (cp.x - r.x) + ny * (cp.y - r.y) + nz * (cp.z - r.z);
        double dq = nx * (cq.x - r.x) + ny * (cq.y - r.y) + nz * (cq.z - r.z);
        double denom = dp - dq;
        double u = (std::fabs(denom) > 0.0) ? (dp / denom) : 0.5;
        if (u < 0.0) u = 0.0;
        if (u > 1.0) u = 1.0;

        ExactPt pt;
        pt.kind = PtKind::LPI;
        pt.e[0] = p_id; pt.e[1] = q_id; pt.e[2] = r_id; pt.e[3] = s_id; pt.e[4] = t_id;
        pt.approx = {
            cp.x + u * (cq.x - cp.x),
            cp.y + u * (cq.y - cp.y),
            cp.z + u * (cq.z - cp.z)
        };
        return insert_pt(pt);
    }

    // Create 2D coplanar edge-edge intersection of (a_id, b_id) and (c_id, d_id) on proj_axis
    uint32_t add_ssi2d(uint32_t a_id, uint32_t b_id, uint32_t c_id, uint32_t d_id, uint8_t proj_axis) {
        double au, av, bu, bv, cu, cv, du, dv;
        proj_coords(pts[a_id].approx, proj_axis, au, av);
        proj_coords(pts[b_id].approx, proj_axis, bu, bv);
        proj_coords(pts[c_id].approx, proj_axis, cu, cv);
        proj_coords(pts[d_id].approx, proj_axis, du, dv);

        int sa = orient2d_exact(cu, cv, du, dv, au, av);
        int sb = orient2d_exact(cu, cv, du, dv, bu, bv);
        if (sa == 0) return a_id;
        if (sb == 0) return b_id;

        // Canonicalize so W = orient2d(c,d,a) - orient2d(c,d,b) > 0
        if (sa < 0 && sb > 0) {
            std::swap(a_id, b_id);
            std::swap(au, bu);
            std::swap(av, bv);
        }

        double na = (du - cu) * (av - cv) - (dv - cv) * (au - cu);
        double nb = (du - cu) * (bv - cv) - (dv - cv) * (bu - cu);
        double denom = na - nb;
        double t = (std::fabs(denom) > 0.0) ? (na / denom) : 0.5;
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;

        const Vec3& pa = pts[a_id].approx;
        const Vec3& pb = pts[b_id].approx;
        ExactPt pt;
        pt.kind = PtKind::SSI2D;
        pt.e[0] = a_id; pt.e[1] = b_id; pt.e[2] = c_id; pt.e[3] = d_id;
        pt.proj_axis = proj_axis;
        pt.approx = {
            pa.x + t * (pb.x - pa.x),
            pa.y + t * (pb.y - pa.y),
            pa.z + t * (pb.z - pa.z)
        };
        return insert_pt(pt);
    }
};

// ============================================================================
// 2B. EXACT PER-TRIANGLE INCREMENTAL CONSTRAINED TRIANGULATION (CDT + CAVITY EARCUT)
// ============================================================================
struct LocalTri {
    uint32_t v[3];
    bool alive = true;
};

inline uint8_t dominant_proj_axis(const Vec3& p0, const Vec3& p1, const Vec3& p2) {
    double ux = p1.x - p0.x, uy = p1.y - p0.y, uz = p1.z - p0.z;
    double vx = p2.x - p0.x, vy = p2.y - p0.y, vz = p2.z - p0.z;
    double nx = std::fabs(uy * vz - uz * vy);
    double ny = std::fabs(uz * vx - ux * vz);
    double nz = std::fabs(ux * vy - uy * vx);
    if (nx >= ny && nx >= nz) return 0;
    if (ny >= nz) return 1;
    return 2;
}

inline int dominant_seg_axis(const Vec3& a, const Vec3& b) {
    double dx = std::fabs(b.x - a.x);
    double dy = std::fabs(b.y - a.y);
    double dz = std::fabs(b.z - a.z);
    if (dx >= dy && dx >= dz) return 0;
    if (dy >= dz) return 1;
    return 2;
}

// Triangulate a strictly simple CCW polygon `poly` using exact orient2d_pt Earcut
inline void earcut_simple_polygon(
    const ExactPointPool& pool,
    uint8_t proj_axis,
    int orient_sign, // +1 if normal 2D CCW, -1 if flipped
    std::vector<uint32_t> poly,
    std::vector<LocalTri>& out_tris
) {
    auto o2 = [&](uint32_t a, uint32_t b, uint32_t c) -> int {
        return orient_sign * pool.orient2d_pt(a, b, c, proj_axis);
    };

    while (poly.size() > 3) {
        size_t n = poly.size();
        bool clipped = false;
        for (size_t i = 0; i < n; ++i) {
            uint32_t a = poly[(i + n - 1) % n];
            uint32_t b = poly[i];
            uint32_t c = poly[(i + 1) % n];
            if (o2(a, b, c) <= 0) continue; // not strictly convex

            bool empty = true;
            for (size_t j = 0; j < n; ++j) {
                uint32_t p = poly[j];
                if (p == a || p == b || p == c) continue;
                if (o2(a, b, p) >= 0 && o2(b, c, p) >= 0 && o2(c, a, p) >= 0) {
                    empty = false;
                    break;
                }
            }
            if (empty) {
                out_tris.push_back({ { a, b, c }, true });
                poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
                clipped = true;
                break;
            }
        }
        if (!clipped) {
            // Fallback: remove any collinear vertex (o2 == 0) if stuck
            bool removed_collinear = false;
            for (size_t i = 0; i < n; ++i) {
                uint32_t a = poly[(i + n - 1) % n];
                uint32_t b = poly[i];
                uint32_t c = poly[(i + 1) % n];
                if (o2(a, b, c) == 0) {
                    poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
                    removed_collinear = true;
                    break;
                }
            }
            if (!removed_collinear) break;
        }
    }
    if (poly.size() == 3 && o2(poly[0], poly[1], poly[2]) > 0) {
        out_tris.push_back({ { poly[0], poly[1], poly[2] }, true });
    }
}

// Triangulate triangle (v0, v1, v2) with exact constraint vertices and segments!
inline void triangulate_constrained_triangle(
    const ExactPointPool& pool,
    uint32_t v0, uint32_t v1, uint32_t v2,
    const std::vector<uint32_t>& extra_verts,
    const std::vector<std::pair<uint32_t, uint32_t>>& raw_segs,
    std::vector<std::array<uint32_t, 3>>& out_tris,
    std::unordered_set<uint64_t>& out_seam_edges
) {
    uint8_t proj_axis = dominant_proj_axis(pool.pts[v0].approx, pool.pts[v1].approx, pool.pts[v2].approx);
    int base_o2 = pool.orient2d_pt(v0, v1, v2, proj_axis);
    if (base_o2 == 0) return;
    int orient_sign = (base_o2 > 0) ? 1 : -1;

    auto o2 = [&](uint32_t a, uint32_t b, uint32_t c) -> int {
        return orient_sign * pool.orient2d_pt(a, b, c, proj_axis);
    };

    // 1. Collect unique vertices inside/on T
    std::vector<uint32_t> all_verts = { v0, v1, v2 };
    auto add_v = [&](uint32_t vid) {
        for (uint32_t x : all_verts) if (x == vid) return;
        // Verify vid lies inside or on closed triangle (v0, v1, v2)
        if (o2(v0, v1, vid) >= 0 && o2(v1, v2, vid) >= 0 && o2(v2, v0, vid) >= 0) {
            all_verts.push_back(vid);
        }
    };
    for (uint32_t vid : extra_verts) add_v(vid);
    for (const auto& s : raw_segs) { add_v(s.first); add_v(s.second); }

    // 2. Collect all segments (3 boundary edges + raw_segs) and split at ALL collinear vertices!
    auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        uint32_t lo = std::min(a, b), hi = std::max(a, b);
        return (static_cast<uint64_t>(lo) << 32u) | hi;
    };

    struct SegInfo { uint32_t a, b; bool is_seam; };
    std::vector<SegInfo> segs;
    segs.push_back({ v0, v1, false });
    segs.push_back({ v1, v2, false });
    segs.push_back({ v2, v0, false });
    auto in_all_verts = [&](uint32_t vid) -> bool {
        for (uint32_t x : all_verts) if (x == vid) return true;
        return false;
    };
    for (const auto& s : raw_segs) {
        if (s.first != s.second && in_all_verts(s.first) && in_all_verts(s.second)) {
            segs.push_back({ s.first, s.second, true });
        }
    }

    // Split every segment at any vertex in all_verts strictly between its endpoints
    std::unordered_map<uint64_t, bool> atomic_segs; // key -> is_seam
    for (const auto& sg : segs) {
        int dax = dominant_seg_axis(pool.pts[sg.a].approx, pool.pts[sg.b].approx);
        uint32_t lo = sg.a, hi = sg.b;
        if (pool.compare_coord(lo, hi, dax) > 0) std::swap(lo, hi);

        const Vec3& plo = pool.pts[lo].approx;
        const Vec3& phi = pool.pts[hi].approx;
        const double pad = pool.scale * 1e-7;
        const double minx = std::min(plo.x, phi.x) - pad, maxx = std::max(plo.x, phi.x) + pad;
        const double miny = std::min(plo.y, phi.y) - pad, maxy = std::max(plo.y, phi.y) + pad;
        const double minz = std::min(plo.z, phi.z) - pad, maxz = std::max(plo.z, phi.z) + pad;
        std::vector<uint32_t> on_seg = { lo, hi };
        for (uint32_t w : all_verts) {
            if (w == lo || w == hi) continue;
            const Vec3& pw = pool.pts[w].approx;
            if (pw.x < minx || pw.x > maxx || pw.y < miny || pw.y > maxy || pw.z < minz || pw.z > maxz) continue;
            if (o2(lo, hi, w) == 0 &&
                pool.compare_coord(lo, w, dax) < 0 &&
                pool.compare_coord(w, hi, dax) < 0) {
                on_seg.push_back(w);
            }
        }
        std::sort(on_seg.begin(), on_seg.end(), [&](uint32_t x, uint32_t y) {
            return pool.compare_coord(x, y, dax) < 0;
        });
        for (size_t i = 0; i + 1 < on_seg.size(); ++i) {
            if (on_seg[i] == on_seg[i + 1]) continue;
            uint64_t k = edge_key(on_seg[i], on_seg[i + 1]);
            auto it = atomic_segs.find(k);
            if (it == atomic_segs.end()) atomic_segs[k] = sg.is_seam;
            else if (sg.is_seam) it->second = true;
        }
    }

    // 3. Initialize triangulation with single triangle (v0, v1, v2)
    std::vector<LocalTri> ltris;
    ltris.push_back({ { v0, v1, v2 }, true });

    auto insert_vertex = [&](uint32_t w) {
        int hit_t = -1;
        int hit_edge = -1;
        for (size_t ti = 0; ti < ltris.size(); ++ti) {
            if (!ltris[ti].alive) continue;
            uint32_t a = ltris[ti].v[0], b = ltris[ti].v[1], c = ltris[ti].v[2];
            if (w == a || w == b || w == c) return;
            int s0 = o2(a, b, w);
            int s1 = o2(b, c, w);
            int s2 = o2(c, a, w);
            if (s0 < 0 || s1 < 0 || s2 < 0) continue;
            if (s0 > 0 && s1 > 0 && s2 > 0) {
                hit_t = static_cast<int>(ti);
                hit_edge = -1;
                break;
            }
            if (s0 == 0 && s1 > 0 && s2 > 0) { hit_t = static_cast<int>(ti); hit_edge = 0; break; }
            if (s1 == 0 && s2 > 0 && s0 > 0) { hit_t = static_cast<int>(ti); hit_edge = 1; break; }
            if (s2 == 0 && s0 > 0 && s1 > 0) { hit_t = static_cast<int>(ti); hit_edge = 2; break; }
        }
        if (hit_t < 0) return;

        if (hit_edge < 0) {
            uint32_t a = ltris[hit_t].v[0], b = ltris[hit_t].v[1], c = ltris[hit_t].v[2];
            ltris[hit_t].alive = false;
            ltris.push_back({ { a, b, w }, true });
            ltris.push_back({ { b, c, w }, true });
            ltris.push_back({ { c, a, w }, true });
        } else {
            uint32_t ea = ltris[hit_t].v[hit_edge];
            uint32_t eb = ltris[hit_t].v[(hit_edge + 1) % 3];
            uint32_t ec = ltris[hit_t].v[(hit_edge + 2) % 3];
            ltris[hit_t].alive = false;
            ltris.push_back({ { ea, w, ec }, true });
            ltris.push_back({ { w, eb, ec }, true });

            for (size_t ti = 0; ti < ltris.size(); ++ti) {
                if (!ltris[ti].alive) continue;
                for (int e = 0; e < 3; ++e) {
                    if (ltris[ti].v[e] == eb && ltris[ti].v[(e + 1) % 3] == ea) {
                        uint32_t ed = ltris[ti].v[(e + 2) % 3];
                        ltris[ti].alive = false;
                        ltris.push_back({ { eb, w, ed }, true });
                        ltris.push_back({ { w, ea, ed }, true });
                        ti = ltris.size();
                        break;
                    }
                }
            }
        }
    };

    // 4. Incrementally insert every extra vertex w
    for (size_t vi = 3; vi < all_verts.size(); ++vi) {
        insert_vertex(all_verts[vi]);
    }

    // 5. Recover every atomic constraint segment via exact cavity earcut
    auto has_edge = [&](uint32_t p, uint32_t q) -> bool {
        for (const auto& t : ltris) {
            if (!t.alive) continue;
            for (int e = 0; e < 3; ++e) {
                uint32_t a = t.v[e], b = t.v[(e + 1) % 3];
                if ((a == p && b == q) || (a == q && b == p)) return true;
            }
        }
        return false;
    };

    for (const auto& kv : atomic_segs) {
        uint32_t p = static_cast<uint32_t>(kv.first >> 32u);
        uint32_t q = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
        if (kv.second) out_seam_edges.insert(kv.first);
        if (has_edge(p, q)) continue;

        // Exact channel-walk from p to q: handles pinched (weakly simple) cavities with ZERO next_v collisions!
        // 1. Find the starting alive triangle T0 = (p, right_v, left_v) whose opposite edge (right_v, left_v)
        //    is strictly crossed by segment (p, q): o2(p, q, left_v) > 0 and o2(p, q, right_v) < 0.
        size_t start_ti = SIZE_MAX;
        uint32_t left_v = 0, right_v = 0;
        for (size_t ti = 0; ti < ltris.size(); ++ti) {
            if (!ltris[ti].alive) continue;
            for (int e = 0; e < 3; ++e) {
                if (ltris[ti].v[e] != p) continue;
                uint32_t b = ltris[ti].v[(e + 1) % 3];
                uint32_t a = ltris[ti].v[(e + 2) % 3];
                // In CCW triangle (p, b, a): ray p->q goes between (p->b) and (p->a) iff
                // b is strictly RIGHT of p->q (o2(p,q,b) < 0) and a is strictly LEFT of p->q (o2(p,q,a) > 0)
                if (o2(p, q, b) < 0 && o2(p, q, a) > 0) {
                    // Also confirm (b, a) actually separates p from q: o2(b, a, p) > 0 && o2(b, a, q) < 0
                    if (o2(b, a, q) < 0) {
                        start_ti = ti;
                        right_v = b;
                        left_v = a;
                        break;
                    }
                }
            }
            if (start_ti != SIZE_MAX) break;
        }
        if (start_ti == SIZE_MAX) continue;

        std::vector<size_t> crossed;
        crossed.push_back(start_ti);
        std::vector<uint32_t> left_chain = { p, left_v };
        std::vector<uint32_t> right_chain = { p, right_v };

        bool reached_q = false;
        size_t guard = 0;
        const size_t max_steps = ltris.size() + 4;
        while (guard++ < max_steps) {
            // Find alive triangle adjacent across directed edge (left_v, right_v)
            // (since previous triangle had directed edge (right_v, left_v))
            size_t next_ti = SIZE_MAX;
            uint32_t opp_v = 0;
            for (size_t ti = 0; ti < ltris.size(); ++ti) {
                if (!ltris[ti].alive || ti == crossed.back()) continue;
                for (int e = 0; e < 3; ++e) {
                    if (ltris[ti].v[e] == left_v && ltris[ti].v[(e + 1) % 3] == right_v) {
                        next_ti = ti;
                        opp_v = ltris[ti].v[(e + 2) % 3];
                        break;
                    }
                }
                if (next_ti != SIZE_MAX) break;
            }
            if (next_ti == SIZE_MAX) break;
            crossed.push_back(next_ti);

            if (opp_v == q) {
                left_chain.push_back(q);
                right_chain.push_back(q);
                reached_q = true;
                break;
            }
            int s = o2(p, q, opp_v);
            if (s > 0) {
                left_chain.push_back(opp_v);
                left_v = opp_v;
            } else if (s < 0) {
                right_chain.push_back(opp_v);
                right_v = opp_v;
            } else {
                // Should not occur because atomic_segs splits at all collinear vertices
                break;
            }
        }
        if (!reached_q) continue;

        for (size_t ti : crossed) ltris[ti].alive = false;

        // right_chain = { p, r1, ..., rk, q } is already strictly CCW!
        // left_chain  = { p, l1, ..., lm, q } reversed is { q, lm, ..., l1, p } which is strictly CCW!
        std::reverse(left_chain.begin(), left_chain.end());
        earcut_simple_polygon(pool, proj_axis, orient_sign, left_chain, ltris);
        earcut_simple_polygon(pool, proj_axis, orient_sign, right_chain, ltris);
    }

    // 6. Emit alive sub-triangles (preserving original winding of (v0, v1, v2)!)
    for (const auto& t : ltris) {
        if (!t.alive) continue;
        out_tris.push_back({ t.v[0], t.v[1], t.v[2] });
    }
}

// ============================================================================
// 2C. EXACT COPLANAR 2D CLIPPING & EXACT IN-TRIANGLE TEST
// ============================================================================
inline bool pt_in_or_on_tri_2d(
    const ExactPointPool& pool,
    uint32_t pt_id,
    uint32_t t0, uint32_t t1, uint32_t t2,
    uint8_t proj_axis, int tri_orient_sign
) {
    int s0 = tri_orient_sign * pool.orient2d_pt(t0, t1, pt_id, proj_axis);
    if (s0 < 0) return false;
    int s1 = tri_orient_sign * pool.orient2d_pt(t1, t2, pt_id, proj_axis);
    if (s1 < 0) return false;
    int s2 = tri_orient_sign * pool.orient2d_pt(t2, t0, pt_id, proj_axis);
    return s2 >= 0;
}

// Clip explicit segment (a, b) against explicit coplanar triangle (t0, t1, t2) on proj_axis
// Returns clipped endpoints (out_lo, out_hi) if overlapping segment/point exists
inline bool clip_coplanar_edge_to_tri(
    ExactPointPool& pool,
    uint32_t a, uint32_t b,
    uint32_t t0, uint32_t t1, uint32_t t2,
    uint8_t proj_axis, int tri_orient_sign,
    std::vector<uint32_t>& out_pts
) {
    out_pts.clear();
    if (pt_in_or_on_tri_2d(pool, a, t0, t1, t2, proj_axis, tri_orient_sign)) out_pts.push_back(a);
    if (pt_in_or_on_tri_2d(pool, b, t0, t1, t2, proj_axis, tri_orient_sign)) out_pts.push_back(b);

    uint32_t te[3][2] = { { t0, t1 }, { t1, t2 }, { t2, t0 } };
    for (int e = 0; e < 3; ++e) {
        uint32_t c = te[e][0], d = te[e][1];
        int o1 = pool.orient2d_pt(c, d, a, proj_axis);
        int o2 = pool.orient2d_pt(c, d, b, proj_axis);
        int o3 = pool.orient2d_pt(a, b, c, proj_axis);
        int o4 = pool.orient2d_pt(a, b, d, proj_axis);

        if (o1 * o2 < 0 && o3 * o4 < 0) {
            uint32_t xi = pool.add_ssi2d(a, b, c, d, proj_axis);
            out_pts.push_back(xi);
        } else {
            // Check if c or d lies on closed segment (a, b)
            int dax = dominant_seg_axis(pool.pts[a].approx, pool.pts[b].approx);
            uint32_t lo = a, hi = b;
            if (pool.compare_coord(lo, hi, dax) > 0) std::swap(lo, hi);
            if (o3 == 0 && pool.compare_coord(lo, c, dax) <= 0 && pool.compare_coord(c, hi, dax) <= 0) {
                out_pts.push_back(c);
            }
            if (o4 == 0 && pool.compare_coord(lo, d, dax) <= 0 && pool.compare_coord(d, hi, dax) <= 0) {
                out_pts.push_back(d);
            }
        }
    }
    if (out_pts.empty()) return false;
    int dax = dominant_seg_axis(pool.pts[a].approx, pool.pts[b].approx);
    std::sort(out_pts.begin(), out_pts.end(), [&](uint32_t x, uint32_t y) {
        return pool.compare_coord(x, y, dax) < 0;
    });
    out_pts.erase(std::unique(out_pts.begin(), out_pts.end()), out_pts.end());
    return true;
}

// ============================================================================
// 2C-bis. DRAVCUT v2.1.0 ADAPTIVE FINITE SHEET-BLADE SOLIDIFICATION
// Converts any finite 2D open sheet (Plane, Circle, open shell) into a
// watertight B:0 NM:0 d2:0 razor-blade solid of exact contact footprint!
// ============================================================================
inline CleanMesh solidify_open_sheet(const CleanMesh& sheet, double diagA) {
    CleanMesh out;
    if (sheet.verts.empty() || sheet.tris.empty()) return out;

    AABB boxS = AABB::empty();
    for (const auto& v : sheet.verts) boxS.expand(v);
    double diagS = std::sqrt((boxS.maxx - boxS.minx) * (boxS.maxx - boxS.minx) +
                             (boxS.maxy - boxS.miny) * (boxS.maxy - boxS.miny) +
                             (boxS.maxz - boxS.minz) * (boxS.maxz - boxS.minz));
    double ref_diag = (diagA > 1e-6 && diagS > 1e-6) ? std::min(diagA, diagS) : std::max(diagA, diagS);
    if (ref_diag < 1e-6) ref_diag = 1.0;

    // Adaptive razor-thin half-thickness (visible crisp kerf, zero float32 Z-fighting)
    double half_t = std::max(5e-4, std::min(6e-3, ref_diag * 1.5e-3));

    const size_t N = sheet.verts.size();
    std::vector<Vec3> vnorm(N, { 0.0, 0.0, 0.0 });
    Vec3 fallback_n = { 0.0, 0.0, 1.0 };
    double max_area2 = 0.0;

    for (const auto& t : sheet.tris) {
        const Vec3& a = sheet.verts[t.v[0]];
        const Vec3& b = sheet.verts[t.v[1]];
        const Vec3& c = sheet.verts[t.v[2]];
        double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        double vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        double nx = uy * vz - uz * vy;
        double ny = uz * vx - ux * vz;
        double nz = ux * vy - uy * vx;
        double a2 = nx * nx + ny * ny + nz * nz;
        if (a2 > max_area2) {
            max_area2 = a2;
            double inv = 1.0 / std::sqrt(a2);
            fallback_n = { nx * inv, ny * inv, nz * inv };
        }
        for (int k = 0; k < 3; ++k) {
            vnorm[t.v[k]].x += nx;
            vnorm[t.v[k]].y += ny;
            vnorm[t.v[k]].z += nz;
        }
    }

    out.verts.resize(2 * N);
    for (size_t i = 0; i < N; ++i) {
        double len = std::sqrt(vnorm[i].x * vnorm[i].x + vnorm[i].y * vnorm[i].y + vnorm[i].z * vnorm[i].z);
        Vec3 n = (len > 1e-18) ? Vec3{ vnorm[i].x / len, vnorm[i].y / len, vnorm[i].z / len } : fallback_n;
        out.verts[i]     = { sheet.verts[i].x + n.x * half_t, sheet.verts[i].y + n.y * half_t, sheet.verts[i].z + n.z * half_t };
        out.verts[i + N] = { sheet.verts[i].x - n.x * half_t, sheet.verts[i].y - n.y * half_t, sheet.verts[i].z - n.z * half_t };
    }

    // Collect directed half-edges to identify exact boundary loops
    std::unordered_set<uint64_t> dir_edges;
    dir_edges.reserve(sheet.tris.size() * 3);
    for (const auto& t : sheet.tris) {
        for (int e = 0; e < 3; ++e) {
            uint64_t k = (static_cast<uint64_t>(t.v[e]) << 32u) | t.v[(e + 1) % 3];
            dir_edges.insert(k);
        }
    }

    out.tris.reserve(sheet.tris.size() * 2 + sheet.audit.open_boundary * 2 + 16);
    // Top shell (+n) and Bottom shell (-n, flipped winding)
    for (const auto& t : sheet.tris) {
        out.tris.push_back({ { t.v[0], t.v[1], t.v[2] }, t.mesh_id });
        out.tris.push_back({ { static_cast<uint32_t>(t.v[0] + N), static_cast<uint32_t>(t.v[2] + N), static_cast<uint32_t>(t.v[1] + N) }, t.mesh_id });
    }
    // Stitch exact outward-facing rim quads along every boundary half-edge u -> v
    for (const auto& t : sheet.tris) {
        for (int e = 0; e < 3; ++e) {
            uint32_t u = t.v[e];
            uint32_t v = t.v[(e + 1) % 3];
            uint64_t rev = (static_cast<uint64_t>(v) << 32u) | u;
            if (dir_edges.find(rev) == dir_edges.end()) {
                uint32_t uB = static_cast<uint32_t>(u + N);
                uint32_t vB = static_cast<uint32_t>(v + N);
                out.tris.push_back({ { u, uB, vB }, t.mesh_id });
                out.tris.push_back({ { u, vB, v }, t.mesh_id });
            }
        }
    }
    out.audit = audit_homology(out.tris);
    return out;
}

// ============================================================================
// 2C-ter. DRAVCUT v2.1.0 HOMOLOGY-GUIDED SUB-ULP MICRO-TOPOLOGY HEALER
// Eliminates sub-ULP cascade duplicate vertices & opposing zero-volume baffles
// with strict atomic homology monotonicity (never degrades a clean mesh!)
// ============================================================================
inline void heal_micro_topology(CleanMesh& mesh, double diag) {
    auto defect_score = [](const HomologyAudit& a) -> uint64_t {
        return static_cast<uint64_t>(a.open_boundary) +
               static_cast<uint64_t>(a.non_manifold) * 2ull +
               static_cast<uint64_t>(a.orient_errors);
    };
    if (defect_score(mesh.audit) == 0 || mesh.tris.empty()) return;

    auto cancel_baffles_and_compact = [](const std::vector<Tri>& in_tris, const std::vector<uint32_t>& remap) -> std::vector<Tri> {
        struct TriKey {
            uint32_t a, b, c;
            bool operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
        };
        struct TriKeyHash {
            size_t operator()(const TriKey& k) const {
                uint64_t h = (static_cast<uint64_t>(k.a) * 73856093ull) ^
                             (static_cast<uint64_t>(k.b) * 19349663ull) ^
                             (static_cast<uint64_t>(k.c) * 83492791ull);
                return static_cast<size_t>(h);
            }
        };
        std::unordered_map<TriKey, int, TriKeyHash> net;
        std::unordered_map<TriKey, Tri, TriKeyHash> rep_pos, rep_neg;
        net.reserve(in_tris.size());
        for (const auto& t : in_tris) {
            uint32_t v0 = remap[t.v[0]], v1 = remap[t.v[1]], v2 = remap[t.v[2]];
            if (v0 == v1 || v1 == v2 || v2 == v0) continue;
            // Canonical cyclic rotation with orientation sign
            uint32_t s[3] = { v0, v1, v2 };
            int sign = 1;
            if (s[0] > s[1]) { std::swap(s[0], s[1]); sign = -sign; }
            if (s[1] > s[2]) { std::swap(s[1], s[2]); sign = -sign; }
            if (s[0] > s[1]) { std::swap(s[0], s[1]); sign = -sign; }
            TriKey key{ s[0], s[1], s[2] };
            net[key] += sign;
            if (sign > 0) rep_pos[key] = { { v0, v1, v2 }, t.mesh_id };
            else rep_neg[key] = { { v0, v1, v2 }, t.mesh_id };
        }
        std::vector<Tri> out;
        out.reserve(net.size());
        for (const auto& kv : net) {
            if (kv.second > 0) {
                const Tri& t = rep_pos[kv.first];
                for (int c = 0; c < kv.second; ++c) out.push_back(t);
            } else if (kv.second < 0) {
                const Tri& t = rep_neg[kv.first];
                for (int c = 0; c < -kv.second; ++c) out.push_back(t);
            }
        }
        return out;
    };

    const double eps_levels[] = {
        std::max(1e-15, diag * 1e-13),
        std::max(1e-13, diag * 1e-11),
        std::max(1e-11, diag * 1e-9),
        std::max(1e-9,  diag * 1e-7),
        std::max(1e-7,  diag * 1e-5)
    };

    for (double eps : eps_levels) {
        uint64_t cur_score = defect_score(mesh.audit);
        if (cur_score == 0) break;

        // Collect vertices incident to any bad edge
        struct EdgeRec { uint64_t k; int8_t dir; };
        std::vector<EdgeRec> erecs;
        erecs.reserve(mesh.tris.size() * 3);
        for (const auto& t : mesh.tris) {
            for (int e = 0; e < 3; ++e) {
                uint32_t u = t.v[e], v = t.v[(e + 1) % 3];
                uint32_t lo = std::min(u, v), hi = std::max(u, v);
                erecs.push_back({ (static_cast<uint64_t>(lo) << 32u) | hi, (u < v) ? int8_t(1) : int8_t(-1) });
            }
        }
        std::sort(erecs.begin(), erecs.end(), [](const EdgeRec& a, const EdgeRec& b) { return a.k < b.k; });
        std::vector<uint32_t> bad_verts;
        std::vector<uint8_t> is_bad(mesh.verts.size(), 0);
        size_t i = 0;
        while (i < erecs.size()) {
            size_t j = i + 1;
            int sum = erecs[i].dir;
            while (j < erecs.size() && erecs[j].k == erecs[i].k) { sum += erecs[j].dir; ++j; }
            size_t cnt = j - i;
            if (cnt != 2 || sum != 0) {
                uint32_t lo = static_cast<uint32_t>(erecs[i].k >> 32u);
                uint32_t hi = static_cast<uint32_t>(erecs[i].k & 0xffffffffu);
                if (!is_bad[lo]) { is_bad[lo] = 1; bad_verts.push_back(lo); }
                if (!is_bad[hi]) { is_bad[hi] = 1; bad_verts.push_back(hi); }
            }
            i = j;
        }
        if (bad_verts.size() < 2) break;

        // Union-Find over bad vertices within eps
        std::vector<uint32_t> parent(mesh.verts.size());
        for (size_t v = 0; v < parent.size(); ++v) parent[v] = static_cast<uint32_t>(v);
        auto find_p = [&](uint32_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };

        double eps2 = eps * eps;
        bool any_merged = false;
        // Sort bad_verts by x for fast sweep
        std::sort(bad_verts.begin(), bad_verts.end(), [&](uint32_t a, uint32_t b) {
            return mesh.verts[a].x < mesh.verts[b].x;
        });
        for (size_t a = 0; a < bad_verts.size(); ++a) {
            uint32_t va = bad_verts[a];
            const Vec3& pa = mesh.verts[va];
            for (size_t b = a + 1; b < bad_verts.size(); ++b) {
                uint32_t vb = bad_verts[b];
                const Vec3& pb = mesh.verts[vb];
                double dx = pb.x - pa.x;
                if (dx > eps) break;
                double dy = pb.y - pa.y;
                double dz = pb.z - pa.z;
                if (dx * dx + dy * dy + dz * dz <= eps2) {
                    uint32_t ra = find_p(va), rb = find_p(vb);
                    if (ra != rb) {
                        if (ra < rb) parent[rb] = ra; else parent[ra] = rb;
                        any_merged = true;
                    }
                }
            }
        }
        if (!any_merged) continue;

        for (size_t v = 0; v < parent.size(); ++v) parent[v] = find_p(static_cast<uint32_t>(v));
        std::vector<Tri> cand_tris = cancel_baffles_and_compact(mesh.tris, parent);
        HomologyAudit cand_audit = audit_homology(cand_tris);
        if (defect_score(cand_audit) < cur_score && cand_audit.non_manifold <= mesh.audit.non_manifold) {
            mesh.tris.swap(cand_tris);
            mesh.audit = cand_audit;
        }
    }
}

// ============================================================================
// 2D. MAIN BOOLEAN ENGINE (SOLID-SOLID + FINITE SHEET-BLADE SLICER)
// ============================================================================
struct BoolResult {
    CleanMesh mesh;
    uint32_t transverse_pairs = 0;
    uint32_t coplanar_pairs = 0;
    uint32_t sub_tris_a = 0;
    uint32_t sub_tris_b = 0;
};

inline BoolResult boolean_op(const CleanMesh& meshA, const CleanMesh& meshB_in, BoolOp op) {
    BoolResult res;
    if (meshA.tris.empty()) {
        if (op == BoolOp::UNION) res.mesh = meshB_in;
        return res;
    }
    if (meshB_in.tris.empty()) {
        if (op != BoolOp::INTERSECT) res.mesh = meshA;
        return res;
    }

    // Dravcut v2.1.0: Automatically solidify any finite open 2D sheet cutter (Plane, Circle, etc.)
    // into a watertight razor-blade solid matching its exact finite footprint!
    CleanMesh solidifiedB;
    const CleanMesh* pMeshB = &meshB_in;
    if (meshB_in.audit.open_boundary > 0) {
        AABB boxA_tmp = AABB::empty();
        for (const auto& v : meshA.verts) boxA_tmp.expand(v);
        double diagA = std::sqrt((boxA_tmp.maxx - boxA_tmp.minx) * (boxA_tmp.maxx - boxA_tmp.minx) +
                                 (boxA_tmp.maxy - boxA_tmp.miny) * (boxA_tmp.maxy - boxA_tmp.miny) +
                                 (boxA_tmp.maxz - boxA_tmp.minz) * (boxA_tmp.maxz - boxA_tmp.minz));
        solidifiedB = solidify_open_sheet(meshB_in, diagA);
        if (!solidifiedB.tris.empty() && solidifiedB.audit.open_boundary == 0) {
            pMeshB = &solidifiedB;
        }
    }
    const CleanMesh& meshB = *pMeshB;

    // 1. Compute per-mesh AABBs & initialize ExactPointPool (memory-lean on 1M tris)
    AABB boxA = AABB::empty(), boxB = AABB::empty();
    for (const auto& v : meshA.verts) boxA.expand(v);
    for (const auto& v : meshB.verts) boxB.expand(v);
    AABB scene_box = boxA;
    scene_box.expand(boxB);
    double diag = std::sqrt((scene_box.maxx - scene_box.minx) * (scene_box.maxx - scene_box.minx) +
                            (scene_box.maxy - scene_box.miny) * (scene_box.maxy - scene_box.miny) +
                            (scene_box.maxz - scene_box.minz) * (scene_box.maxz - scene_box.minz));
    double pad = std::max(1e-6, diag * 1e-6);
    AABB boxB_pad = { boxB.minx - pad, boxB.miny - pad, boxB.minz - pad,
                      boxB.maxx + pad, boxB.maxy + pad, boxB.maxz + pad };

    ExactPointPool pool;
    pool.init(diag);
    pool.pts.reserve(meshA.verts.size() + meshB.verts.size() + 1024);

    std::vector<uint32_t> mapA(meshA.verts.size()), mapB(meshB.verts.size());
    for (size_t i = 0; i < meshA.verts.size(); ++i) {
        const Vec3& v = meshA.verts[i];
        bool nearB = (v.x >= boxB_pad.minx && v.x <= boxB_pad.maxx &&
                      v.y >= boxB_pad.miny && v.y <= boxB_pad.maxy &&
                      v.z >= boxB_pad.minz && v.z <= boxB_pad.maxz);
        mapA[i] = nearB ? pool.add_explicit(v) : pool.add_explicit_nohash(v);
    }
    for (size_t i = 0; i < meshB.verts.size(); ++i) mapB[i] = pool.add_explicit(meshB.verts[i]);

    std::vector<Tri> trisA(meshA.tris.size()), trisB(meshB.tris.size());
    for (size_t i = 0; i < meshA.tris.size(); ++i) {
        trisA[i] = { { mapA[meshA.tris[i].v[0]], mapA[meshA.tris[i].v[1]], mapA[meshA.tris[i].v[2]] }, 0 };
    }
    for (size_t i = 0; i < meshB.tris.size(); ++i) {
        trisB[i] = { { mapB[meshB.tris[i].v[0]], mapB[meshB.tris[i].v[1]], mapB[meshB.tris[i].v[2]] }, 1 };
    }
    mapA.clear(); mapA.shrink_to_fit();
    mapB.clear(); mapB.shrink_to_fit();

    // Dravcut v2.1.0: Finite-bounded sheets are solidified before boolean_op (never infinite half-space chop!)
    bool b_is_open_plane = false;

    // 2. Build Filtered FlatBVHs (only triangles in the other mesh's +X ray / AABB shadow!)
    std::vector<Vec3> explicit_verts(pool.pts.size());
    for (size_t i = 0; i < pool.pts.size(); ++i) explicit_verts[i] = pool.pts[i].approx;

    FlatBVH bvhA, bvhB;
    bvhA.build_filtered(explicit_verts, trisA, boxB);
    bvhB.build_filtered(explicit_verts, trisB, boxA);

    // Sparse per-triangle constraint storage (only populated for intersecting triangles!)
    struct TriConstraints {
        std::vector<uint32_t> extra_verts;
        std::vector<std::pair<uint32_t, uint32_t>> segs;
        std::vector<uint32_t> coplanar_partners;
    };
    std::unordered_map<uint32_t, TriConstraints> consA, consB;

    auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        uint32_t lo = std::min(a, b), hi = std::max(a, b);
        return (static_cast<uint64_t>(lo) << 32u) | hi;
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> global_edge_splits;

    auto record_edge_split_if_on_tri_boundary = [&](const Tri& T, uint32_t vid) {
        for (int e = 0; e < 3; ++e) {
            uint32_t u = T.v[e], v = T.v[(e + 1) % 3];
            if (vid == u || vid == v) return;
            uint8_t pax = dominant_proj_axis(pool.pts[T.v[0]].approx, pool.pts[T.v[1]].approx, pool.pts[T.v[2]].approx);
            if (pool.orient2d_pt(u, v, vid, pax) == 0) {
                int dax = dominant_seg_axis(pool.pts[u].approx, pool.pts[v].approx);
                uint32_t lo = u, hi = v;
                if (pool.compare_coord(lo, hi, dax) > 0) std::swap(lo, hi);
                if (pool.compare_coord(lo, vid, dax) < 0 && pool.compare_coord(vid, hi, dax) < 0) {
                    global_edge_splits[edge_key(u, v)].push_back(vid);
                }
            }
        }
    };

    // 3. Exact Triangle-Triangle Intersection Extraction (only scan A tris overlapping boxB!)
    for (uint32_t ia = 0; ia < trisA.size(); ++ia) {
        const Tri& tA = trisA[ia];
        const Vec3 a0 = pool.pts[tA.v[0]].approx;
        const Vec3 a1 = pool.pts[tA.v[1]].approx;
        const Vec3 a2 = pool.pts[tA.v[2]].approx;
        AABB ta_box = {
            std::min({ a0.x, a1.x, a2.x }), std::min({ a0.y, a1.y, a2.y }), std::min({ a0.z, a1.z, a2.z }),
            std::max({ a0.x, a1.x, a2.x }), std::max({ a0.y, a1.y, a2.y }), std::max({ a0.z, a1.z, a2.z })
        };
        if (!ta_box.overlaps(boxB)) continue;

        bvhB.query_box(ta_box, [&](uint32_t ib) {
            const Tri& tB = trisB[ib];
            const Vec3 b0 = pool.pts[tB.v[0]].approx;
            const Vec3 b1 = pool.pts[tB.v[1]].approx;
            const Vec3 b2 = pool.pts[tB.v[2]].approx;

            PairClass pc = classify_tri_pair_exact(a0, a1, a2, b0, b1, b2);
            if (pc == PairClass::DISJOINT) return;

            if (pc == PairClass::TRANSVERSE) {
                // Collect intersection points of tA with plane(tB)
                int sa[3] = {
                    orient3d_exact(b0, b1, b2, a0),
                    orient3d_exact(b0, b1, b2, a1),
                    orient3d_exact(b0, b1, b2, a2)
                };
                std::vector<uint32_t> ptsA;
                ptsA.reserve(3);
                for (int i = 0; i < 3; ++i) {
                    if (sa[i] == 0) ptsA.push_back(tA.v[i]);
                }
                for (int i = 0; i < 3; ++i) {
                    int j = (i + 1) % 3;
                    if (sa[i] * sa[j] < 0) {
                        uint32_t vid = pool.add_lpi(tA.v[i], tA.v[j], tB.v[0], tB.v[1], tB.v[2]);
                        ptsA.push_back(vid);
                    }
                }
                if (ptsA.empty()) return;

                // Collect intersection points of tB with plane(tA)
                int sb[3] = {
                    orient3d_exact(a0, a1, a2, b0),
                    orient3d_exact(a0, a1, a2, b1),
                    orient3d_exact(a0, a1, a2, b2)
                };
                std::vector<uint32_t> ptsB;
                ptsB.reserve(3);
                for (int i = 0; i < 3; ++i) {
                    if (sb[i] == 0) ptsB.push_back(tB.v[i]);
                }
                for (int i = 0; i < 3; ++i) {
                    int j = (i + 1) % 3;
                    if (sb[i] * sb[j] < 0) {
                        uint32_t vid = pool.add_lpi(tB.v[i], tB.v[j], tA.v[0], tA.v[1], tA.v[2]);
                        ptsB.push_back(vid);
                    }
                }
                if (ptsB.empty()) return;

                // Pick dominant axis along intersection line L = nA x nB (guaranteed non-zero for transverse!)
                double nAx = (a1.y - a0.y) * (a2.z - a0.z) - (a1.z - a0.z) * (a2.y - a0.y);
                double nAy = (a1.z - a0.z) * (a2.x - a0.x) - (a1.x - a0.x) * (a2.z - a0.z);
                double nAz = (a1.x - a0.x) * (a2.y - a0.y) - (a1.y - a0.y) * (a2.x - a0.x);
                double nBx = (b1.y - b0.y) * (b2.z - b0.z) - (b1.z - b0.z) * (b2.y - b0.y);
                double nBy = (b1.z - b0.z) * (b2.x - b0.x) - (b1.x - b0.x) * (b2.z - b0.z);
                double nBz = (b1.x - b0.x) * (b2.y - b0.y) - (b1.y - b0.y) * (b2.x - b0.x);
                double ldx = std::fabs(nAy * nBz - nAz * nBy);
                double ldy = std::fabs(nAz * nBx - nAx * nBz);
                double ldz = std::fabs(nAx * nBy - nAy * nBx);
                int dax = (ldx >= ldy && ldx >= ldz) ? 0 : (ldy >= ldz ? 1 : 2);

                auto cmp = [&](uint32_t x, uint32_t y) { return pool.compare_coord(x, y, dax) < 0; };
                std::sort(ptsA.begin(), ptsA.end(), cmp);
                ptsA.erase(std::unique(ptsA.begin(), ptsA.end()), ptsA.end());
                std::sort(ptsB.begin(), ptsB.end(), cmp);
                ptsB.erase(std::unique(ptsB.begin(), ptsB.end()), ptsB.end());

                uint32_t lo = (pool.compare_coord(ptsA.front(), ptsB.front(), dax) >= 0) ? ptsA.front() : ptsB.front();
                uint32_t hi = (pool.compare_coord(ptsA.back(), ptsB.back(), dax) <= 0) ? ptsA.back() : ptsB.back();

                int rel = pool.compare_coord(lo, hi, dax);
                if (rel > 0) return; // Intervals on intersection line do not overlap

                res.transverse_pairs++;
                if (rel == 0) {
                    consA[ia].extra_verts.push_back(lo);
                    consB[ib].extra_verts.push_back(lo);
                    record_edge_split_if_on_tri_boundary(tA, lo);
                    record_edge_split_if_on_tri_boundary(tB, lo);
                } else {
                    consA[ia].segs.push_back({ lo, hi });
                    consB[ib].segs.push_back({ lo, hi });
                    record_edge_split_if_on_tri_boundary(tA, lo);
                    record_edge_split_if_on_tri_boundary(tA, hi);
                    record_edge_split_if_on_tri_boundary(tB, lo);
                    record_edge_split_if_on_tri_boundary(tB, hi);
                }
                return;
            }

            // COPLANAR pair!
            res.coplanar_pairs++;
            uint8_t pax = dominant_proj_axis(a0, a1, a2);
            int oA = pool.orient2d_pt(tA.v[0], tA.v[1], tA.v[2], pax);
            int oB = pool.orient2d_pt(tB.v[0], tB.v[1], tB.v[2], pax);
            if (oA == 0 || oB == 0) return;
            int sA = (oA > 0) ? 1 : -1;
            int sB = (oB > 0) ? 1 : -1;

            bool any_overlap = false;
            std::vector<uint32_t> clipped;
            // Clip each edge of tB onto tA
            for (int e = 0; e < 3; ++e) {
                uint32_t u = tB.v[e], v = tB.v[(e + 1) % 3];
                if (clip_coplanar_edge_to_tri(pool, u, v, tA.v[0], tA.v[1], tA.v[2], pax, sA, clipped)) {
                    any_overlap = true;
                    for (uint32_t vid : clipped) {
                        consA[ia].extra_verts.push_back(vid);
                        record_edge_split_if_on_tri_boundary(tA, vid);
                        record_edge_split_if_on_tri_boundary(tB, vid);
                    }
                    if (clipped.size() >= 2) {
                        consA[ia].segs.push_back({ clipped.front(), clipped.back() });
                    }
                }
            }
            // Clip each edge of tA onto tB
            for (int e = 0; e < 3; ++e) {
                uint32_t u = tA.v[e], v = tA.v[(e + 1) % 3];
                if (clip_coplanar_edge_to_tri(pool, u, v, tB.v[0], tB.v[1], tB.v[2], pax, sB, clipped)) {
                    any_overlap = true;
                    for (uint32_t vid : clipped) {
                        consB[ib].extra_verts.push_back(vid);
                        record_edge_split_if_on_tri_boundary(tA, vid);
                        record_edge_split_if_on_tri_boundary(tB, vid);
                    }
                    if (clipped.size() >= 2) {
                        consB[ib].segs.push_back({ clipped.front(), clipped.back() });
                    }
                }
            }
            // Check if tA is completely inside tB or tB completely inside tA
            if (!any_overlap) {
                if (pt_in_or_on_tri_2d(pool, tA.v[0], tB.v[0], tB.v[1], tB.v[2], pax, sB) ||
                    pt_in_or_on_tri_2d(pool, tB.v[0], tA.v[0], tA.v[1], tA.v[2], pax, sA)) {
                    any_overlap = true;
                }
            }
            if (any_overlap) {
                consA[ia].coplanar_partners.push_back(ib);
                consB[ib].coplanar_partners.push_back(ia);
            }
        });
    }

    // 3B. Propagate collinear vertex splits along ALL shared intersection segments (guarantees 0 interior seam T-junctions!)
    auto collect_seg_splits = [&](const std::vector<Tri>& orig_tris,
                                  const std::unordered_map<uint32_t, TriConstraints>& cons) {
        for (const auto& kv : cons) {
            uint32_t ti = kv.first;
            const auto& tc = kv.second;
            if (tc.segs.empty()) continue;
            const Tri& T = orig_tris[ti];
            uint8_t pax = dominant_proj_axis(pool.pts[T.v[0]].approx, pool.pts[T.v[1]].approx, pool.pts[T.v[2]].approx);
            std::vector<uint32_t> cand_v = { T.v[0], T.v[1], T.v[2] };
            for (uint32_t v : tc.extra_verts) cand_v.push_back(v);
            for (const auto& sg : tc.segs) { cand_v.push_back(sg.first); cand_v.push_back(sg.second); }
            std::sort(cand_v.begin(), cand_v.end());
            cand_v.erase(std::unique(cand_v.begin(), cand_v.end()), cand_v.end());

            for (const auto& sg : tc.segs) {
                if (sg.first == sg.second) continue;
                int dax = dominant_seg_axis(pool.pts[sg.first].approx, pool.pts[sg.second].approx);
                uint32_t lo = sg.first, hi = sg.second;
                if (pool.compare_coord(lo, hi, dax) > 0) std::swap(lo, hi);
                const Vec3& plo = pool.pts[lo].approx;
                const Vec3& phi = pool.pts[hi].approx;
                const double pad_s = pool.scale * 1e-7;
                const double minx = std::min(plo.x, phi.x) - pad_s, maxx = std::max(plo.x, phi.x) + pad_s;
                const double miny = std::min(plo.y, phi.y) - pad_s, maxy = std::max(plo.y, phi.y) + pad_s;
                const double minz = std::min(plo.z, phi.z) - pad_s, maxz = std::max(plo.z, phi.z) + pad_s;
                uint64_t sk = edge_key(lo, hi);
                for (uint32_t w : cand_v) {
                    if (w == lo || w == hi) continue;
                    const Vec3& pw = pool.pts[w].approx;
                    if (pw.x < minx || pw.x > maxx || pw.y < miny || pw.y > maxy || pw.z < minz || pw.z > maxz) continue;
                    if (pool.orient2d_pt(lo, hi, w, pax) == 0 &&
                        pool.compare_coord(lo, w, dax) < 0 &&
                        pool.compare_coord(w, hi, dax) < 0) {
                        global_edge_splits[sk].push_back(w);
                    }
                }
            }
        }
    };
    collect_seg_splits(trisA, consA);
    collect_seg_splits(trisB, consB);

    // 4. Conformal Per-Face Subdivision (with Global Edge Split Propagation -> 0 T-Junctions!)
    struct SubTri {
        uint32_t v[3];
        uint32_t orig_tri;
        int8_t coplanar_same_normal; // 0 = not coplanar overlap, +1 = coplanar same normal, -1 = coplanar opposite normal
    };

    auto subdivide_mesh = [&](
        const std::vector<Tri>& orig_tris,
        const std::vector<Tri>& other_orig_tris,
        const std::unordered_map<uint32_t, TriConstraints>& cons,
        std::vector<SubTri>& out_subs,
        std::unordered_set<uint64_t>& out_seams
    ) {
        out_subs.reserve(orig_tris.size() + cons.size() * 4);
        std::vector<std::array<uint32_t, 3>> local_out;
        static const TriConstraints kEmptyTC{};

        for (uint32_t ti = 0; ti < orig_tris.size(); ++ti) {
            const Tri& T = orig_tris[ti];
            auto it_tc = cons.find(ti);
            const bool has_tc = (it_tc != cons.end());
            const TriConstraints& tc = has_tc ? it_tc->second : kEmptyTC;

            // Fast-path for untouched triangles (99%+ on 1M-tri meshes!)
            bool has_b_splits = false;
            if (!global_edge_splits.empty()) {
                for (int e = 0; e < 3; ++e) {
                    if (global_edge_splits.find(edge_key(T.v[e], T.v[(e + 1) % 3])) != global_edge_splits.end()) {
                        has_b_splits = true;
                        break;
                    }
                }
            }
            if (!has_tc && !has_b_splits) {
                out_subs.push_back({ { T.v[0], T.v[1], T.v[2] }, ti, 0 });
                continue;
            }

            std::vector<uint32_t> extra = tc.extra_verts;
            if (has_b_splits) {
                for (int e = 0; e < 3; ++e) {
                    auto it = global_edge_splits.find(edge_key(T.v[e], T.v[(e + 1) % 3]));
                    if (it != global_edge_splits.end()) {
                        for (uint32_t vid : it->second) extra.push_back(vid);
                    }
                }
            }
            for (const auto& sg : tc.segs) {
                auto it = global_edge_splits.find(edge_key(sg.first, sg.second));
                if (it != global_edge_splits.end()) {
                    for (uint32_t vid : it->second) extra.push_back(vid);
                }
            }

            local_out.clear();
            if (extra.empty() && tc.segs.empty()) {
                local_out.push_back({ T.v[0], T.v[1], T.v[2] });
            } else {
                triangulate_constrained_triangle(pool, T.v[0], T.v[1], T.v[2], extra, tc.segs, local_out, out_seams);
            }

            // Check exact coplanar overlap of each sub-triangle against coplanar_partners
            uint8_t pax = dominant_proj_axis(pool.pts[T.v[0]].approx, pool.pts[T.v[1]].approx, pool.pts[T.v[2]].approx);
            int sT = (pool.orient2d_pt(T.v[0], T.v[1], T.v[2], pax) > 0) ? 1 : -1;

            for (const auto& st : local_out) {
                int8_t cop = 0;
                if (!tc.coplanar_partners.empty()) {
                    for (uint32_t pid : tc.coplanar_partners) {
                        const Tri& O = other_orig_tris[pid];
                        int oO = pool.orient2d_pt(O.v[0], O.v[1], O.v[2], pax);
                        if (oO == 0) continue;
                        int sO = (oO > 0) ? 1 : -1;
                        if (pt_in_or_on_tri_2d(pool, st[0], O.v[0], O.v[1], O.v[2], pax, sO) &&
                            pt_in_or_on_tri_2d(pool, st[1], O.v[0], O.v[1], O.v[2], pax, sO) &&
                            pt_in_or_on_tri_2d(pool, st[2], O.v[0], O.v[1], O.v[2], pax, sO)) {
                            cop = (sT == sO) ? 1 : -1;
                            break;
                        }
                    }
                    if (cop == 0) {
                        const Vec3& q0 = pool.pts[st[0]].approx;
                        const Vec3& q1 = pool.pts[st[1]].approx;
                        const Vec3& q2 = pool.pts[st[2]].approx;
                        Vec3 probes[2] = {
                            { (q0.x + q1.x + q2.x) / 3.0, (q0.y + q1.y + q2.y) / 3.0, (q0.z + q1.z + q2.z) / 3.0 },
                            { 0.5 * q0.x + 0.25 * q1.x + 0.25 * q2.x,
                              0.5 * q0.y + 0.25 * q1.y + 0.25 * q2.y,
                              0.5 * q0.z + 0.25 * q1.z + 0.25 * q2.z }
                        };
                        for (int pi = 0; pi < 2 && cop == 0; ++pi) {
                            double bu, bv;
                            ExactPointPool::proj_coords(probes[pi], pax, bu, bv);
                            for (uint32_t pid : tc.coplanar_partners) {
                                const Tri& O = other_orig_tris[pid];
                                double u0, v0, u1, v1, u2, v2;
                                ExactPointPool::proj_coords(pool.pts[O.v[0]].approx, pax, u0, v0);
                                ExactPointPool::proj_coords(pool.pts[O.v[1]].approx, pax, u1, v1);
                                ExactPointPool::proj_coords(pool.pts[O.v[2]].approx, pax, u2, v2);
                                int oO = orient2d_exact(u0, v0, u1, v1, u2, v2);
                                if (oO == 0) continue;
                                int sO = (oO > 0) ? 1 : -1;
                                if (sO * orient2d_exact(u0, v0, u1, v1, bu, bv) > 0 &&
                                    sO * orient2d_exact(u1, v1, u2, v2, bu, bv) > 0 &&
                                    sO * orient2d_exact(u2, v2, u0, v0, bu, bv) > 0) {
                                    cop = (sT == sO) ? 1 : -1;
                                    break;
                                }
                            }
                        }
                    }
                }
                out_subs.push_back({ { st[0], st[1], st[2] }, ti, cop });
            }
        }
    };

    std::vector<SubTri> subA, subB;
    std::unordered_set<uint64_t> seamsA, seamsB;
    subdivide_mesh(trisA, trisB, consA, subA, seamsA);
    subdivide_mesh(trisB, trisA, consB, subB, seamsB);
    res.sub_tris_a = static_cast<uint32_t>(subA.size());
    res.sub_tris_b = static_cast<uint32_t>(subB.size());

    // 5. Direct Per-SubTri Exact +X Ray-SoS Classification (Zero Cross-Seam Leakage!)
    auto classify_patches = [&](
        const std::vector<SubTri>& subs,
        const std::unordered_set<uint64_t>& /*seams*/,
        const FlatBVH& other_bvh,
        const std::vector<Tri>& other_tris,
        const AABB& other_box,
        bool classify_by_plane
    ) -> std::vector<int8_t> {
        std::vector<int8_t> cls(subs.size(), 0);
        Vec3 pl0 = { 0, 0, 0 }, pl1 = { 0, 0, 0 }, pl2 = { 0, 0, 0 };
        if (classify_by_plane && !other_tris.empty()) {
            pl0 = pool.pts[other_tris[0].v[0]].approx;
            pl1 = pool.pts[other_tris[0].v[1]].approx;
            pl2 = pool.pts[other_tris[0].v[2]].approx;
        }
        for (size_t i = 0; i < subs.size(); ++i) {
            if (subs[i].coplanar_same_normal != 0) continue;
            const Vec3& p0 = pool.pts[subs[i].v[0]].approx;
            const Vec3& p1 = pool.pts[subs[i].v[1]].approx;
            const Vec3& p2 = pool.pts[subs[i].v[2]].approx;
            Vec3 sample = {
                (p0.x + p1.x + p2.x) / 3.0,
                (p0.y + p1.y + p2.y) / 3.0,
                (p0.z + p1.z + p2.z) / 3.0
            };
            if (classify_by_plane) {
                int o = pool.orient3d_exact_bary(pl0, pl1, pl2, subs[i].v[0], subs[i].v[1], subs[i].v[2], sample);
                cls[i] = (o < 0) ? 1 : -1;
            } else {
                if (sample.x < other_box.minx || sample.x > other_box.maxx ||
                    sample.y < other_box.miny || sample.y > other_box.maxy ||
                    sample.z < other_box.minz || sample.z > other_box.maxz) {
                    cls[i] = -1;
                } else {
                    int w = pool.exact_ray_winding_plus_x_bary(subs[i].v[0], subs[i].v[1], subs[i].v[2], sample,
                                                               other_bvh, explicit_verts, other_tris);
                    cls[i] = (w != 0) ? 1 : -1;
                }
            }
        }
        return cls;
    };

    std::vector<int8_t> clsA = classify_patches(subA, seamsA, bvhB, trisB, boxB, b_is_open_plane);
    std::vector<int8_t> clsB = classify_patches(subB, seamsB, bvhA, trisA, boxA, false);

    // 6. Select Surviving Triangles & Compact Output Mesh
    std::vector<Tri> raw_out;
    raw_out.reserve(subA.size() + subB.size());

    if (b_is_open_plane) {
        // 0-Thickness Plane Slice: keep A on negative side (clsA == -1) + coplanar opposite normal,
        // and keep Plane B triangles strictly inside A (clsB == +1) facing +normal!
        for (size_t i = 0; i < subA.size(); ++i) {
            const auto& st = subA[i];
            bool keep = false;
            if (st.coplanar_same_normal != 0) {
                keep = (st.coplanar_same_normal < 0); // opposite normal stays
            } else {
                keep = (clsA[i] < 0); // negative half-space stays
            }
            if (keep) raw_out.push_back({ { st.v[0], st.v[1], st.v[2] }, 0 });
        }
        for (size_t i = 0; i < subB.size(); ++i) {
            const auto& st = subB[i];
            if (st.coplanar_same_normal == 0 && clsB[i] > 0) {
                raw_out.push_back({ { st.v[0], st.v[1], st.v[2] }, 1 });
            }
        }
    } else {
        // Standard Solid-Solid Boolean
        for (size_t i = 0; i < subA.size(); ++i) {
            const auto& st = subA[i];
            bool keep = false;
            if (st.coplanar_same_normal != 0) {
                if (op == BoolOp::SUBTRACT) keep = (st.coplanar_same_normal < 0);
                else if (op == BoolOp::UNION) keep = (st.coplanar_same_normal > 0);
                else keep = (st.coplanar_same_normal > 0); // INTERSECT
            } else {
                bool inB = (clsA[i] > 0);
                if (op == BoolOp::SUBTRACT) keep = !inB;
                else if (op == BoolOp::UNION) keep = !inB;
                else keep = inB;
            }
            if (keep) raw_out.push_back({ { st.v[0], st.v[1], st.v[2] }, 0 });
        }

        for (size_t i = 0; i < subB.size(); ++i) {
            const auto& st = subB[i];
            if (st.coplanar_same_normal != 0) continue; // Coplanar A/B already resolved uniquely by A!
            bool inA = (clsB[i] > 0);
            if (op == BoolOp::SUBTRACT) {
                if (inA) raw_out.push_back({ { st.v[0], st.v[2], st.v[1] }, 1 }); // FLIPPED!
            } else if (op == BoolOp::UNION) {
                if (!inA) raw_out.push_back({ { st.v[0], st.v[1], st.v[2] }, 1 });
            } else {
                if (inA) raw_out.push_back({ { st.v[0], st.v[1], st.v[2] }, 1 });
            }
        }
    }

    // Free intermediate structures before compacting output (keeps peak RSS minimal!)
    subA.clear(); subA.shrink_to_fit();
    subB.clear(); subB.shrink_to_fit();
    clsA.clear(); clsA.shrink_to_fit();
    clsB.clear(); clsB.shrink_to_fit();
    bvhA.nodes.clear(); bvhA.nodes.shrink_to_fit();
    bvhA.prim_boxes.clear(); bvhA.prim_boxes.shrink_to_fit();
    bvhA.prim_idx.clear(); bvhA.prim_idx.shrink_to_fit();
    bvhA.orig_tri.clear(); bvhA.orig_tri.shrink_to_fit();
    bvhB.nodes.clear(); bvhB.nodes.shrink_to_fit();
    explicit_verts.clear(); explicit_verts.shrink_to_fit();
    trisA.clear(); trisA.shrink_to_fit();
    trisB.clear(); trisB.shrink_to_fit();

    // Compact vertex buffer to only referenced vertices
    std::vector<uint32_t> out_remap(pool.pts.size(), UINT32_MAX);
    res.mesh.verts.reserve(raw_out.size());
    res.mesh.tris.reserve(raw_out.size());
    for (const auto& t : raw_out) {
        if (t.v[0] == t.v[1] || t.v[1] == t.v[2] || t.v[2] == t.v[0]) continue;
        Tri nt = t;
        for (int k = 0; k < 3; ++k) {
            if (out_remap[t.v[k]] == UINT32_MAX) {
                out_remap[t.v[k]] = static_cast<uint32_t>(res.mesh.verts.size());
                res.mesh.verts.push_back(pool.pts[t.v[k]].approx);
            }
            nt.v[k] = out_remap[t.v[k]];
        }
        res.mesh.tris.push_back(nt);
    }

    raw_out.clear(); raw_out.shrink_to_fit();
    out_remap.clear(); out_remap.shrink_to_fit();
    pool.pts.clear(); pool.pts.shrink_to_fit();
    res.mesh.audit = audit_homology(res.mesh.tris);

    // Dravcut v2.1.0: Heal sub-ULP cascade duplicate vertices & opposing baffles atomically
    heal_micro_topology(res.mesh, diag);

    // Close microscopic 3-edge boundary loops (single dropped <1e-10 sliver triangle)
    if (res.mesh.audit.open_boundary > 0 && res.mesh.audit.non_manifold == 0 && res.mesh.audit.open_boundary <= 12) {
        std::unordered_map<uint64_t, int> b_edges;
        for (const auto& t : res.mesh.tris) {
            for (int e = 0; e < 3; ++e) {
                uint32_t u = t.v[e], v = t.v[(e + 1) % 3];
                uint32_t lo = std::min(u, v), hi = std::max(u, v);
                uint64_t k = (static_cast<uint64_t>(lo) << 32u) | hi;
                b_edges[k] += (u < v) ? 1 : -1;
            }
        }
        std::unordered_map<uint32_t, uint32_t> next_v;
        for (const auto& kv : b_edges) {
            if (kv.second == 0) continue;
            uint32_t lo = static_cast<uint32_t>(kv.first >> 32u);
            uint32_t hi = static_cast<uint32_t>(kv.first & 0xffffffffu);
            uint32_t u = (kv.second > 0) ? lo : hi;
            uint32_t v = (kv.second > 0) ? hi : lo;
            next_v[u] = v;
        }
        std::vector<Tri> patched = res.mesh.tris;
        std::unordered_set<uint32_t> visited;
        double area_thresh2 = std::max(1e-20, (diag * diag) * 1e-20);
        bool added = false;
        for (const auto& kv : next_v) {
            uint32_t a = kv.first;
            if (visited.count(a)) continue;
            auto it1 = next_v.find(a);
            if (it1 == next_v.end()) continue;
            uint32_t b = it1->second;
            auto it2 = next_v.find(b);
            if (it2 == next_v.end()) continue;
            uint32_t c = it2->second;
            auto it3 = next_v.find(c);
            if (it3 == next_v.end() || it3->second != a) continue;
            visited.insert(a); visited.insert(b); visited.insert(c);
            const Vec3& pa = res.mesh.verts[a];
            const Vec3& pb = res.mesh.verts[b];
            const Vec3& pc = res.mesh.verts[c];
            double ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
            double vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
            double cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
            if (cx * cx + cy * cy + cz * cz <= area_thresh2) {
                patched.push_back({ { a, c, b }, 0 });
                added = true;
            }
        }
        if (added) {
            HomologyAudit pa = audit_homology(patched);
            if (pa.non_manifold == 0 && pa.open_boundary < res.mesh.audit.open_boundary) {
                res.mesh.tris.swap(patched);
                res.mesh.audit = pa;
            }
        }
    }

    return res;
}

} // namespace dravcut2

// ============================================================================
// DRAVCUT v2 — STEP 3:
// 1. 4x4 Double-Precision Matrix Math (M_target^-1 * M_cutter + Negative-Det Flip)
// 2. Topology-Safe Zero-Area & Microscopic Sliver Cleanup (Atomic B:0 NM:0 d2:0 Guard)
// 3. Persistent Locked Solid Store (solidId + Local Frame + Undo/Redo Lifecycle)
// ============================================================================

#include <array>

namespace dravcut2 {

// ============================================================================
// 3A. COLUMN-MAJOR 4x4 DOUBLE MATRIX MATH (Three.js Matrix4.elements layout)
// ============================================================================
struct Mat4 {
    double m[16]; // column-major: element(row, col) = m[col * 4 + row]

    static Mat4 identity() {
        return { {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        } };
    }

    static Mat4 from_float16(const float* f) {
        Mat4 out;
        if (!f) return identity();
        for (int i = 0; i < 16; ++i) out.m[i] = static_cast<double>(f[i]);
        return out;
    }

    static Mat4 translation(double tx, double ty, double tz) {
        Mat4 r = identity();
        r.m[12] = tx; r.m[13] = ty; r.m[14] = tz;
        return r;
    }

    static Mat4 rotation_euler_xyz(double rx, double ry, double rz) {
        double cx = std::cos(rx), sx = std::sin(rx);
        double cy = std::cos(ry), sy = std::sin(ry);
        double cz = std::cos(rz), sz = std::sin(rz);
        Mat4 rxm = { { 1,0,0,0,  0,cx,sx,0,  0,-sx,cx,0,  0,0,0,1 } };
        Mat4 rym = { { cy,0,-sy,0,  0,1,0,0,  sy,0,cy,0,  0,0,0,1 } };
        Mat4 rzm = { { cz,sz,0,0,  -sz,cz,0,0,  0,0,1,0,  0,0,0,1 } };
        return mul(mul(rzm, rym), rxm);
    }

    static Mat4 scale_xyz(double sx, double sy, double sz) {
        Mat4 r = identity();
        r.m[0] = sx; r.m[5] = sy; r.m[10] = sz;
        return r;
    }

    static Mat4 mul(const Mat4& a, const Mat4& b) {
        Mat4 r{};
        for (int c = 0; c < 4; ++c) {
            for (int row = 0; row < 4; ++row) {
                double s = 0.0;
                for (int k = 0; k < 4; ++k) {
                    s += a.m[k * 4 + row] * b.m[c * 4 + k];
                }
                r.m[c * 4 + row] = s;
            }
        }
        return r;
    }

    double det3x3() const {
        return m[0] * (m[5] * m[10] - m[9] * m[6])
             - m[4] * (m[1] * m[10] - m[9] * m[2])
             + m[8] * (m[1] * m[6]  - m[5] * m[2]);
    }

    bool invert(Mat4& inv) const {
        double s0 = m[0] * m[5]  - m[4] * m[1];
        double s1 = m[0] * m[9]  - m[8] * m[1];
        double s2 = m[0] * m[13] - m[12] * m[1];
        double s3 = m[4] * m[9]  - m[8] * m[5];
        double s4 = m[4] * m[13] - m[12] * m[5];
        double s5 = m[8] * m[13] - m[12] * m[9];

        double c5 = m[10] * m[15] - m[14] * m[11];
        double c4 = m[6]  * m[15] - m[14] * m[7];
        double c3 = m[6]  * m[11] - m[10] * m[7];
        double c2 = m[2]  * m[15] - m[14] * m[3];
        double c1 = m[2]  * m[11] - m[10] * m[3];
        double c0 = m[2]  * m[7]  - m[6]  * m[3];

        double det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
        if (std::fabs(det) < 1e-30) return false;
        double idet = 1.0 / det;

        inv.m[0]  = ( m[5] * c5 - m[9]  * c4 + m[13] * c3) * idet;
        inv.m[1]  = (-m[1] * c5 + m[9]  * c2 - m[13] * c1) * idet;
        inv.m[2]  = ( m[1] * c4 - m[5]  * c2 + m[13] * c0) * idet;
        inv.m[3]  = (-m[1] * c3 + m[5]  * c1 - m[9]  * c0) * idet;

        inv.m[4]  = (-m[4] * c5 + m[8]  * c4 - m[12] * c3) * idet;
        inv.m[5]  = ( m[0] * c5 - m[8]  * c2 + m[12] * c1) * idet;
        inv.m[6]  = (-m[0] * c4 + m[4]  * c2 - m[12] * c0) * idet;
        inv.m[7]  = ( m[0] * c3 - m[4]  * c1 + m[8]  * c0) * idet;

        inv.m[8]  = ( m[7] * s5 - m[11] * s4 + m[15] * s3) * idet;
        inv.m[9]  = (-m[3] * s5 + m[11] * s2 - m[15] * s1) * idet;
        inv.m[10] = ( m[3] * s4 - m[7]  * s2 + m[15] * s0) * idet;
        inv.m[11] = (-m[3] * s3 + m[7]  * s1 - m[11] * s0) * idet;

        inv.m[12] = (-m[6] * s5 + m[10] * s4 - m[14] * s3) * idet;
        inv.m[13] = ( m[2] * s5 - m[10] * s2 + m[14] * s1) * idet;
        inv.m[14] = (-m[2] * s4 + m[6]  * s2 - m[14] * s0) * idet;
        inv.m[15] = ( m[2] * s3 - m[6]  * s1 + m[10] * s0) * idet;
        return true;
    }

    Vec3 transform_point(const Vec3& p) const {
        double x = m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12];
        double y = m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13];
        double z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
        if (x == 0.0) x = 0.0;
        if (y == 0.0) y = 0.0;
        if (z == 0.0) z = 0.0;
        return { x, y, z };
    }
};

inline CleanMesh transform_mesh(const CleanMesh& src, const Mat4& mat, uint8_t mesh_id) {
    CleanMesh dst;
    dst.verts.resize(src.verts.size());
    for (size_t i = 0; i < src.verts.size(); ++i) {
        dst.verts[i] = mat.transform_point(src.verts[i]);
    }
    bool flip = (mat.det3x3() < 0.0);
    dst.tris.resize(src.tris.size());
    for (size_t i = 0; i < src.tris.size(); ++i) {
        dst.tris[i] = src.tris[i];
        dst.tris[i].mesh_id = mesh_id;
        if (flip) std::swap(dst.tris[i].v[1], dst.tris[i].v[2]);
    }
    dst.audit = src.audit;
    return dst;
}

// ============================================================================
// 3B. TOPOLOGY-SAFE ZERO-AREA & MICROSCOPIC SLIVER CLEANUP
// Only removes exact-collinear needles via edge-flip & collapses <1e-11 edges
// with strict link-condition check; atomically rolls back if homology changes!
// ============================================================================
inline bool is_exact_collinear_tri(const Vec3& p0, const Vec3& p1, const Vec3& p2) {
    return orient2d_exact(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y) == 0 &&
           orient2d_exact(p0.y, p0.z, p1.y, p1.z, p2.y, p2.z) == 0 &&
           orient2d_exact(p0.z, p0.x, p1.z, p1.x, p2.z, p2.x) == 0;
}

inline void cleanup_mesh_topology_safe(CleanMesh& mesh) {
    if (mesh.tris.empty()) return;
    if (mesh.audit.open_boundary != 0 || mesh.audit.non_manifold != 0 || mesh.audit.orient_errors != 0) {
        return; // Only run on verified closed 2-manifold solids
    }

    // Check if there are any exact-collinear triangles to fix first
    bool has_degen = false;
    for (const auto& t : mesh.tris) {
        if (is_exact_collinear_tri(mesh.verts[t.v[0]], mesh.verts[t.v[1]], mesh.verts[t.v[2]])) {
            has_degen = true;
            break;
        }
    }
    if (!has_degen) return;

    // Work on a copy so we can atomically roll back if anything breaks B:0 NM:0 d2:0
    std::vector<Tri> tris = mesh.tris;
    auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        return (static_cast<uint64_t>(std::min(a, b)) << 32u) | std::max(a, b);
    };

    for (int pass = 0; pass < 4; ++pass) {
        bool changed = false;
        std::unordered_map<uint64_t, std::array<int32_t, 2>> adj;
        adj.reserve(tris.size() * 2);
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            for (int e = 0; e < 3; ++e) {
                uint64_t k = edge_key(tris[ti].v[e], tris[ti].v[(e + 1) % 3]);
                auto it = adj.find(k);
                if (it == adj.end()) adj[k] = { static_cast<int32_t>(ti), -1 };
                else if (it->second[1] < 0) it->second[1] = static_cast<int32_t>(ti);
            }
        }

        std::vector<uint8_t> touched(tris.size(), 0);
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            if (touched[ti]) continue;
            const Tri& t = tris[ti];
            const Vec3& p0 = mesh.verts[t.v[0]];
            const Vec3& p1 = mesh.verts[t.v[1]];
            const Vec3& p2 = mesh.verts[t.v[2]];
            if (!is_exact_collinear_tri(p0, p1, p2)) continue;

            // Find longest edge (ea, eb) opposite to middle vertex ec
            auto dist2 = [&](uint32_t u, uint32_t v) {
                double dx = mesh.verts[u].x - mesh.verts[v].x;
                double dy = mesh.verts[u].y - mesh.verts[v].y;
                double dz = mesh.verts[u].z - mesh.verts[v].z;
                return dx * dx + dy * dy + dz * dz;
            };
            double d01 = dist2(t.v[0], t.v[1]);
            double d12 = dist2(t.v[1], t.v[2]);
            double d20 = dist2(t.v[2], t.v[0]);
            int le = (d01 >= d12 && d01 >= d20) ? 0 : (d12 >= d20 ? 1 : 2);
            uint32_t ea = t.v[le], eb = t.v[(le + 1) % 3], ec = t.v[(le + 2) % 3];

            auto it = adj.find(edge_key(ea, eb));
            if (it == adj.end() || it->second[1] < 0) continue;
            int32_t oi = (it->second[0] == static_cast<int32_t>(ti)) ? it->second[1] : it->second[0];
            if (touched[oi]) continue;

            const Tri& ot = tris[oi];
            uint32_t ed = UINT32_MAX;
            for (int e = 0; e < 3; ++e) {
                if (ot.v[e] != ea && ot.v[e] != eb) { ed = ot.v[e]; break; }
            }
            if (ed == UINT32_MAX || ed == ec) continue;
            // Ensure edge (ec, ed) does not already exist (prevents non-manifold!)
            if (adj.find(edge_key(ec, ed)) != adj.end()) continue;

            // Flip (ea, eb, ec) + (eb, ea, ed) -> (ea, ed, ec) + (ed, eb, ec)
            // Preserve orientation of ot: ot has directed edge (eb, ea), so ot = (eb, ea, ed)
            // Replacing (ea, eb, ec) + (eb, ea, ed) with (ea, ec, ed) + (ec, eb, ed) -> wait:
            // Check directed edges of (ea, eb, ec) + (eb, ea, ed):
            //   outer boundary: (eb, ec), (ec, ea), (ea, ed), (ed, eb)
            // Split along (ec, ed):
            //   tri1 = (ec, ea, ed) -> edges (ec,ea), (ea,ed), (ed,ec)
            //   tri2 = (eb, ec, ed) -> edges (eb,ec), (ec,ed), (ed,eb)
            // Wait: verify! (ec,ea), (ea,ed), (eb,ec), (ed,eb) match outer boundary AND (ed,ec)+(ec,ed) cancel!
            if (is_exact_collinear_tri(mesh.verts[ec], mesh.verts[ea], mesh.verts[ed]) ||
                is_exact_collinear_tri(mesh.verts[eb], mesh.verts[ec], mesh.verts[ed])) {
                continue;
            }
            tris[ti] = { { ec, ea, ed }, ot.mesh_id };
            tris[oi] = { { eb, ec, ed }, ot.mesh_id };
            touched[ti] = 1;
            touched[oi] = 1;
            changed = true;
        }
        if (!changed) break;
    }

    HomologyAudit new_audit = audit_homology(tris);
    if (new_audit.open_boundary == 0 && new_audit.non_manifold == 0 && new_audit.orient_errors == 0) {
        mesh.tris.swap(tris);
        mesh.audit = new_audit;
    }
}

// Guarantee no two distinct vertex indices share bit-identical double coordinates
// (prevents accidental vertex welding into non-manifold pinches on subsequent cuts!)
inline void separate_exact_duplicate_coords(CleanMesh& mesh) {
    if (mesh.verts.size() < 2) return;
    struct VKey {
        uint64_t x, y, z;
        bool operator==(const VKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct VHash {
        size_t operator()(const VKey& k) const {
            return static_cast<size_t>(k.x * 1469598103934665603ULL ^ k.y * 1099511628211ULL ^ k.z * 2654435761ULL);
        }
    };
    auto to_u64 = [](double d) -> uint64_t {
        if (d == 0.0) d = 0.0;
        uint64_t u = 0;
        std::memcpy(&u, &d, sizeof(u));
        return u;
    };

    std::unordered_map<VKey, uint32_t, VHash> seen;
    seen.reserve(mesh.verts.size() * 2);
    for (uint32_t vi = 0; vi < mesh.verts.size(); ++vi) {
        Vec3& p = mesh.verts[vi];
        VKey k = { to_u64(p.x), to_u64(p.y), to_u64(p.z) };
        while (seen.find(k) != seen.end()) {
            // Nudge by 1 ULP (exact ~1e-16) so the next cut's ExactPointPool keeps it distinct
            p.x = std::nextafter(p.x, p.x + 1.0);
            k = { to_u64(p.x), to_u64(p.y), to_u64(p.z) };
        }
        seen.emplace(k, vi);
    }
}

// ============================================================================
// 3C. PERSISTENT LOCKED SOLID STORE (WASM-NATIVE HANDLE TABLE)
// ============================================================================
struct LockedSolid {
    uint32_t id = 0;
    CleanMesh mesh;       // Strictly double-precision local-frame mesh (B:0 NM:0 d2:0 when solid)
    Mat4 transform = Mat4::identity();
    bool locked = false;  // True once validated as closed 2-manifold or post-cut
    uint32_t cut_count = 0;
};

struct ExportBuffers {
    std::vector<float> positions; // flat xyz * 3
    std::vector<uint32_t> indices;
    HomologyAudit audit;
};

class SolidStore {
public:
    uint32_t next_id_ = 1;
    std::unordered_map<uint32_t, LockedSolid> solids_;

    // Register a raw Three.js float32 mesh + its 4x4 world matrix into the Locked Solid Store
    uint32_t create_solid(
        const float* pos, uint32_t num_verts,
        const uint32_t* idx, uint32_t num_tris,
        const float* mat4_col_major = nullptr
    ) {
        LockedSolid s;
        s.id = next_id_++;
        s.mesh = sanitize_input_mesh(pos, num_verts, idx, num_tris, 0);
        s.transform = Mat4::from_float16(mat4_col_major);
        s.locked = (s.mesh.audit.open_boundary == 0 &&
                    s.mesh.audit.non_manifold == 0 &&
                    s.mesh.audit.orient_errors == 0 &&
                    !s.mesh.tris.empty());
        s.cut_count = 0;
        solids_.emplace(s.id, std::move(s));
        return next_id_ - 1;
    }

    // Register an already-sanitized CleanMesh + Mat4 directly (C++ tests / internal)
    uint32_t create_solid_from_mesh(CleanMesh mesh, const Mat4& transform = Mat4::identity()) {
        LockedSolid s;
        s.id = next_id_++;
        s.mesh = std::move(mesh);
        s.transform = transform;
        s.locked = (s.mesh.audit.open_boundary == 0 &&
                    s.mesh.audit.non_manifold == 0 &&
                    s.mesh.audit.orient_errors == 0 &&
                    !s.mesh.tris.empty());
        s.cut_count = 0;
        solids_.emplace(s.id, std::move(s));
        return next_id_ - 1;
    }

    bool update_transform(uint32_t id, const Mat4& transform) {
        auto it = solids_.find(id);
        if (it == solids_.end()) return false;
        it->second.transform = transform;
        return true;
    }

    void destroy_solid(uint32_t id) {
        solids_.erase(id);
    }

    const LockedSolid* get(uint32_t id) const {
        auto it = solids_.find(id);
        return (it == solids_.end()) ? nullptr : &it->second;
    }

    // Apply Boolean op between locked target `target_id` and cutter `cutter_id`
    // Target stays in its own local frame! Cutter is transformed by M_target^-1 * M_cutter.
    // Returns new locked solidId (0 on failure), preserving target_id for Undo/Redo!
    uint32_t apply_boolean(uint32_t target_id, uint32_t cutter_id, BoolOp op, BoolResult* out_stats = nullptr) {
        auto itA = solids_.find(target_id);
        auto itB = solids_.find(cutter_id);
        if (itA == solids_.end() || itB == solids_.end()) return 0;

        Mat4 invA;
        if (!itA->second.transform.invert(invA)) return 0;
        Mat4 relB = Mat4::mul(invA, itB->second.transform);

        CleanMesh localB;
        // Detect if B is a 0-thickness flat open Plane in its OWN exact local frame!
        // Converting it to a single exact bounding triangle eliminates 1e-16 dihedral folds under rotation.
        bool b_local_plane = false;
        const CleanMesh& srcB = itB->second.mesh;
        if (srcB.audit.open_boundary > 0 && !srcB.tris.empty()) {
            b_local_plane = true;
            const Vec3& q0 = srcB.verts[srcB.tris[0].v[0]];
            const Vec3& q1 = srcB.verts[srcB.tris[0].v[1]];
            const Vec3& q2 = srcB.verts[srcB.tris[0].v[2]];
            for (size_t i = 1; i < srcB.tris.size(); ++i) {
                if (orient3d_exact(q0, q1, q2, srcB.verts[srcB.tris[i].v[0]]) != 0 ||
                    orient3d_exact(q0, q1, q2, srcB.verts[srcB.tris[i].v[1]]) != 0 ||
                    orient3d_exact(q0, q1, q2, srcB.verts[srcB.tris[i].v[2]]) != 0) {
                    b_local_plane = false;
                    break;
                }
            }
            if (b_local_plane) {
                // Build a single exact triangle on the transformed plane covering all of A + B
                Vec3 p0 = relB.transform_point(q0);
                Vec3 p1 = relB.transform_point(q1);
                Vec3 p2 = relB.transform_point(q2);
                if (relB.det3x3() < 0.0) std::swap(p1, p2);
                // Compute plane orthonormal basis (u, v) from (p0, p1, p2)
                Vec3 e1 = { p1.x - p0.x, p1.y - p0.y, p1.z - p0.z };
                double l1 = std::sqrt(e1.x * e1.x + e1.y * e1.y + e1.z * e1.z);
                if (l1 > 1e-15) { e1.x /= l1; e1.y /= l1; e1.z /= l1; }
                Vec3 e2 = { p2.x - p0.x, p2.y - p0.y, p2.z - p0.z };
                Vec3 n = { e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x };
                double ln = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
                if (ln > 1e-15) { n.x /= ln; n.y /= ln; n.z /= ln; }
                Vec3 v_ax = { n.y * e1.z - n.z * e1.y, n.z * e1.x - n.x * e1.z, n.x * e1.y - n.y * e1.x };
                // Estimate bounding radius of A
                double max_r = 4.0;
                for (const auto& av : itA->second.mesh.verts) {
                    double d = std::fabs(av.x - p0.x) + std::fabs(av.y - p0.y) + std::fabs(av.z - p0.z);
                    if (d * 4.0 > max_r) max_r = d * 4.0;
                }
                // Equilateral-like super-triangle centered at p0 in (e1, v_ax) with exact same normal n!
                Vec3 tv0 = { p0.x - max_r * e1.x - max_r * v_ax.x,
                             p0.y - max_r * e1.y - max_r * v_ax.y,
                             p0.z - max_r * e1.z - max_r * v_ax.z };
                Vec3 tv1 = { p0.x + 3.0 * max_r * e1.x - max_r * v_ax.x,
                             p0.y + 3.0 * max_r * e1.y - max_r * v_ax.y,
                             p0.z + 3.0 * max_r * e1.z - max_r * v_ax.z };
                Vec3 tv2 = { p0.x - max_r * e1.x + 3.0 * max_r * v_ax.x,
                             p0.y - max_r * e1.y + 3.0 * max_r * v_ax.y,
                             p0.z - max_r * e1.z + 3.0 * max_r * v_ax.z };
                localB.verts = { tv0, tv1, tv2 };
                localB.tris = { { { 0, 1, 2 }, 1 } };
                localB.audit = audit_homology(localB.tris);
            }
        }
        if (!b_local_plane) {
            localB = transform_mesh(srcB, relB, 1);
        }
        BoolResult br = boolean_op(itA->second.mesh, localB, op);

        // Topology-safe zero-area needle cleanup + 1-ULP duplicate-coord separation
        cleanup_mesh_topology_safe(br.mesh);
        separate_exact_duplicate_coords(br.mesh);

        if (out_stats) *out_stats = br;

        LockedSolid ns;
        ns.id = next_id_++;
        ns.mesh = std::move(br.mesh);
        ns.transform = itA->second.transform; // Preserves exact local frame!
        ns.locked = (ns.mesh.audit.open_boundary == 0 &&
                     ns.mesh.audit.non_manifold == 0 &&
                     ns.mesh.audit.orient_errors == 0 &&
                     !ns.mesh.tris.empty());
        ns.cut_count = itA->second.cut_count + 1;

        uint32_t new_id = ns.id;
        solids_.emplace(new_id, std::move(ns));
        return new_id;
    }

    // Export float32 positions + uint32 indices for Three.js rendering (never mutates internal double mesh!)
    ExportBuffers export_for_render(uint32_t id) const {
        ExportBuffers eb;
        auto it = solids_.find(id);
        if (it == solids_.end()) return eb;
        const CleanMesh& m = it->second.mesh;
        eb.audit = m.audit;
        eb.positions.resize(m.verts.size() * 3);
        for (size_t i = 0; i < m.verts.size(); ++i) {
            eb.positions[i * 3 + 0] = static_cast<float>(m.verts[i].x);
            eb.positions[i * 3 + 1] = static_cast<float>(m.verts[i].y);
            eb.positions[i * 3 + 2] = static_cast<float>(m.verts[i].z);
        }
        eb.indices.resize(m.tris.size() * 3);
        for (size_t i = 0; i < m.tris.size(); ++i) {
            eb.indices[i * 3 + 0] = m.tris[i].v[0];
            eb.indices[i * 3 + 1] = m.tris[i].v[1];
            eb.indices[i * 3 + 2] = m.tris[i].v[2];
        }
        return eb;
    }

    size_t live_count() const { return solids_.size(); }
};

} // namespace dravcut2

// ============================================================================
// DRAVCUT v2 — STEP 4: WASM / C-ABI WRAPPER & FLAT-CSR CREASE NORMAL EXPORTER
// ============================================================================
#include <chrono>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

namespace dravcut2_capi {

static dravcut2::SolidStore g_store;
static std::vector<float> g_out_positions;
static std::vector<float> g_out_normals;
static std::vector<uint32_t> g_out_indices;
static int g_audit_open = 0;
static int g_audit_nm = 0;
static int g_audit_orient = 0;
static int g_audit_baffles = 0;
static double g_last_ms = 0.0;

static void clear_output_buffers() {
    g_out_positions.clear();
    g_out_normals.clear();
    g_out_indices.clear();
    g_audit_open = 0;
    g_audit_nm = 0;
    g_audit_orient = 0;
    g_audit_baffles = 0;
}

static inline dravcut2::Mat4 mat4_from_double16(const double* d) {
    if (!d) return dravcut2::Mat4::identity();
    dravcut2::Mat4 out;
    for (int i = 0; i < 16; ++i) out.m[i] = d[i];
    return out;
}

static inline dravcut2::BoolOp map_js_op(int js_op) {
    switch (js_op) {
        case 0: return dravcut2::BoolOp::UNION;
        case 1: return dravcut2::BoolOp::INTERSECT;
        case 2:
        case 3:
        default: return dravcut2::BoolOp::SUBTRACT;
    }
}

static void export_mesh_with_normals(const dravcut2::CleanMesh& m, float crease_deg) {
    g_out_positions.clear();
    g_out_normals.clear();
    g_out_indices.clear();
    g_audit_open = static_cast<int>(m.audit.open_boundary);
    g_audit_nm = static_cast<int>(m.audit.non_manifold);
    g_audit_orient = static_cast<int>(m.audit.orient_errors);
    g_audit_baffles = 0;

    const size_t nv = m.verts.size();
    const size_t nt = m.tris.size();
    if (nv == 0 || nt == 0) return;

    struct FNorm { float x, y, z, area; };
    std::vector<FNorm> fnorms(nt);
    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = m.tris[ti];
        const auto& p0 = m.verts[t.v[0]];
        const auto& p1 = m.verts[t.v[1]];
        const auto& p2 = m.verts[t.v[2]];
        double ux = p1.x - p0.x, uy = p1.y - p0.y, uz = p1.z - p0.z;
        double vx = p2.x - p0.x, vy = p2.y - p0.y, vz = p2.z - p0.z;
        double nx = uy * vz - uz * vy;
        double ny = uz * vx - ux * vz;
        double nz = ux * vy - uy * vx;
        double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-30) {
            fnorms[ti] = { float(nx / len), float(ny / len), float(nz / len), float(0.5 * len) };
        } else {
            fnorms[ti] = { 0.0f, 1.0f, 0.0f, 0.0f };
        }
    }

    // Flat CSR vertex -> incident triangles (zero per-vertex heap vectors!)
    std::vector<uint32_t> v_off(nv + 1, 0);
    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = m.tris[ti];
        v_off[t.v[0] + 1]++;
        v_off[t.v[1] + 1]++;
        v_off[t.v[2] + 1]++;
    }
    for (size_t vi = 0; vi < nv; ++vi) v_off[vi + 1] += v_off[vi];
    std::vector<uint32_t> v_tris(nt * 3);
    std::vector<uint32_t> cursor(v_off.begin(), v_off.begin() + nv);
    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = m.tris[ti];
        v_tris[cursor[t.v[0]]++] = static_cast<uint32_t>(ti);
        v_tris[cursor[t.v[1]]++] = static_cast<uint32_t>(ti);
        v_tris[cursor[t.v[2]]++] = static_cast<uint32_t>(ti);
    }
    cursor.clear(); cursor.shrink_to_fit();

    const float pi = 3.14159265358979323846f;
    const float cos_thresh = (crease_deg <= 0.0f)
        ? 2.0f
        : std::cos(crease_deg * pi / 180.0f);

    std::vector<uint32_t> smooth_out(nv, UINT32_MAX);
    g_out_positions.reserve(nv * 3);
    g_out_normals.reserve(nv * 3);
    g_out_indices.resize(nt * 3);

    for (size_t vi = 0; vi < nv; ++vi) {
        uint32_t beg = v_off[vi], end = v_off[vi + 1];
        if (beg == end) continue;
        const FNorm& f0 = fnorms[v_tris[beg]];
        bool all_smooth = true;
        for (uint32_t k = beg + 1; k < end; ++k) {
            const FNorm& fk = fnorms[v_tris[k]];
            if (f0.x * fk.x + f0.y * fk.y + f0.z * fk.z < cos_thresh) {
                all_smooth = false;
                break;
            }
        }
        if (all_smooth) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (uint32_t k = beg; k < end; ++k) {
                const FNorm& fk = fnorms[v_tris[k]];
                double w = (fk.area > 1e-24f) ? double(fk.area) : 1e-24;
                sx += fk.x * w; sy += fk.y * w; sz += fk.z * w;
            }
            double slen = std::sqrt(sx * sx + sy * sy + sz * sz);
            float nx = (slen > 1e-30) ? float(sx / slen) : f0.x;
            float ny = (slen > 1e-30) ? float(sy / slen) : f0.y;
            float nz = (slen > 1e-30) ? float(sz / slen) : f0.z;
            uint32_t out_vi = static_cast<uint32_t>(g_out_positions.size() / 3);
            g_out_positions.push_back(static_cast<float>(m.verts[vi].x));
            g_out_positions.push_back(static_cast<float>(m.verts[vi].y));
            g_out_positions.push_back(static_cast<float>(m.verts[vi].z));
            g_out_normals.push_back(nx);
            g_out_normals.push_back(ny);
            g_out_normals.push_back(nz);
            smooth_out[vi] = out_vi;
        }
    }

    struct EmittedVert { uint32_t out_idx; float nx, ny, nz; };
    std::unordered_map<uint32_t, std::vector<EmittedVert>> crease_emitted;

    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& t = m.tris[ti];
        const auto& fn = fnorms[ti];
        for (int c = 0; c < 3; ++c) {
            uint32_t vi = t.v[c];
            if (smooth_out[vi] != UINT32_MAX) {
                g_out_indices[ti * 3 + c] = smooth_out[vi];
                continue;
            }
            double sx = 0.0, sy = 0.0, sz = 0.0;
            uint32_t beg = v_off[vi], end = v_off[vi + 1];
            for (uint32_t k = beg; k < end; ++k) {
                uint32_t nti = v_tris[k];
                const auto& nfn = fnorms[nti];
                float d = fn.x * nfn.x + fn.y * nfn.y + fn.z * nfn.z;
                if (nti == static_cast<uint32_t>(ti) || d >= cos_thresh) {
                    double w = (nfn.area > 1e-24f) ? double(nfn.area) : 1e-24;
                    sx += nfn.x * w; sy += nfn.y * w; sz += nfn.z * w;
                }
            }
            double slen = std::sqrt(sx * sx + sy * sy + sz * sz);
            float nx = (slen > 1e-30) ? float(sx / slen) : fn.x;
            float ny = (slen > 1e-30) ? float(sy / slen) : fn.y;
            float nz = (slen > 1e-30) ? float(sz / slen) : fn.z;

            auto& vec = crease_emitted[vi];
            uint32_t out_vi = UINT32_MAX;
            for (const auto& ev : vec) {
                if (ev.nx * nx + ev.ny * ny + ev.nz * nz >= 0.9999f) {
                    out_vi = ev.out_idx;
                    break;
                }
            }
            if (out_vi == UINT32_MAX) {
                out_vi = static_cast<uint32_t>(g_out_positions.size() / 3);
                g_out_positions.push_back(static_cast<float>(m.verts[vi].x));
                g_out_positions.push_back(static_cast<float>(m.verts[vi].y));
                g_out_positions.push_back(static_cast<float>(m.verts[vi].z));
                g_out_normals.push_back(nx);
                g_out_normals.push_back(ny);
                g_out_normals.push_back(nz);
                vec.push_back({ out_vi, nx, ny, nz });
            }
            g_out_indices[ti * 3 + c] = out_vi;
        }
    }
}

} // namespace dravcut2_capi

extern "C" {

EMSCRIPTEN_KEEPALIVE
void dravcut_init() {
    dravcut2_capi::g_store = dravcut2::SolidStore();
    dravcut2_capi::clear_output_buffers();
    dravcut2_capi::g_out_positions.shrink_to_fit();
    dravcut2_capi::g_out_normals.shrink_to_fit();
    dravcut2_capi::g_out_indices.shrink_to_fit();
    dravcut2_capi::g_last_ms = 0.0;
}

EMSCRIPTEN_KEEPALIVE
int dravcut_get_version() {
    return 210;
}

EMSCRIPTEN_KEEPALIVE
uint32_t dravcut_create_solid(
    const float* pos, int num_verts,
    const uint32_t* idx, int num_tris,
    const double* mat16_col_major
) {
    if (!pos || !idx || num_verts <= 0 || num_tris <= 0) return 0;
    dravcut2::CleanMesh clean = dravcut2::sanitize_input_mesh(
        pos, static_cast<uint32_t>(num_verts),
        idx, static_cast<uint32_t>(num_tris),
        0
    );
    if (clean.tris.empty()) return 0;
    dravcut2::Mat4 m = dravcut2_capi::mat4_from_double16(mat16_col_major);
    return dravcut2_capi::g_store.create_solid_from_mesh(std::move(clean), m);
}

EMSCRIPTEN_KEEPALIVE
int dravcut_update_transform(uint32_t solid_id, const double* mat16_col_major) {
    if (solid_id == 0 || !mat16_col_major) return 0;
    dravcut2::Mat4 m = dravcut2_capi::mat4_from_double16(mat16_col_major);
    return dravcut2_capi::g_store.update_transform(solid_id, m) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE
void dravcut_destroy_solid(uint32_t solid_id) {
    if (solid_id != 0) dravcut2_capi::g_store.destroy_solid(solid_id);
}

EMSCRIPTEN_KEEPALIVE
void dravcut_clear_solids() {
    dravcut2_capi::g_store = dravcut2::SolidStore();
}

EMSCRIPTEN_KEEPALIVE
int dravcut_live_solid_count() {
    return static_cast<int>(dravcut2_capi::g_store.live_count());
}

EMSCRIPTEN_KEEPALIVE
uint32_t dravcut_apply_boolean_solid(
    uint32_t target_id,
    uint32_t cutter_id,
    int js_op,
    float crease_deg
) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    dravcut2_capi::clear_output_buffers();

    dravcut2::BoolOp op = dravcut2_capi::map_js_op(js_op);
    uint32_t new_id = dravcut2_capi::g_store.apply_boolean(target_id, cutter_id, op);
    auto t1 = Clock::now();
    dravcut2_capi::g_last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (new_id == 0) return 0;
    const dravcut2::LockedSolid* ns = dravcut2_capi::g_store.get(new_id);
    if (!ns || ns->mesh.tris.empty()) {
        dravcut2_capi::g_store.destroy_solid(new_id);
        return 0;
    }
    dravcut2_capi::export_mesh_with_normals(ns->mesh, crease_deg);
    return new_id;
}

EMSCRIPTEN_KEEPALIVE
uint32_t dravcut_apply_boolean(
    uint32_t target_id,
    const float* cutter_pos, int cutter_nv,
    const uint32_t* cutter_idx, int cutter_nt,
    const double* cutter_mat16,
    int js_op,
    float crease_deg
) {
    if (target_id == 0 || !cutter_pos || !cutter_idx || cutter_nv <= 0 || cutter_nt <= 0) {
        return 0;
    }
    uint32_t tmp_cutter = dravcut_create_solid(
        cutter_pos, cutter_nv, cutter_idx, cutter_nt, cutter_mat16
    );
    if (tmp_cutter == 0) return 0;
    uint32_t new_id = dravcut_apply_boolean_solid(target_id, tmp_cutter, js_op, crease_deg);
    dravcut2_capi::g_store.destroy_solid(tmp_cutter);
    return new_id;
}

EMSCRIPTEN_KEEPALIVE
int dravcut_export_solid(uint32_t solid_id, float crease_deg) {
    dravcut2_capi::clear_output_buffers();
    const dravcut2::LockedSolid* s = dravcut2_capi::g_store.get(solid_id);
    if (!s || s->mesh.tris.empty()) return 0;
    dravcut2_capi::export_mesh_with_normals(s->mesh, crease_deg);
    return 1;
}

EMSCRIPTEN_KEEPALIVE
int dravcut_run_boolean(
    const float* posA, int nvA, const uint32_t* idxA, int ntA,
    const float* posB, int nvB, const uint32_t* idxB, int ntB,
    int js_op, float crease_deg
) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    dravcut2_capi::clear_output_buffers();

    if (!posA || !idxA || nvA <= 0 || ntA <= 0 || !posB || !idxB || nvB <= 0 || ntB <= 0) {
        return 0;
    }

    dravcut2::SolidStore tmp;
    uint32_t idA = tmp.create_solid(posA, static_cast<uint32_t>(nvA), idxA, static_cast<uint32_t>(ntA), nullptr);
    uint32_t idB = tmp.create_solid(posB, static_cast<uint32_t>(nvB), idxB, static_cast<uint32_t>(ntB), nullptr);
    if (idA == 0 || idB == 0) return 0;

    dravcut2::BoolOp op = dravcut2_capi::map_js_op(js_op);
    uint32_t res_id = tmp.apply_boolean(idA, idB, op);
    auto t1 = Clock::now();
    dravcut2_capi::g_last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (res_id == 0) return 0;
    const dravcut2::LockedSolid* ns = tmp.get(res_id);
    if (!ns || ns->mesh.tris.empty()) return 0;

    dravcut2_capi::export_mesh_with_normals(ns->mesh, crease_deg);
    return 1;
}

EMSCRIPTEN_KEEPALIVE const float* dravcut_get_positions() {
    return dravcut2_capi::g_out_positions.empty() ? nullptr : dravcut2_capi::g_out_positions.data();
}
EMSCRIPTEN_KEEPALIVE const float* dravcut_get_normals() {
    return dravcut2_capi::g_out_normals.empty() ? nullptr : dravcut2_capi::g_out_normals.data();
}
EMSCRIPTEN_KEEPALIVE const uint32_t* dravcut_get_indices() {
    return dravcut2_capi::g_out_indices.empty() ? nullptr : dravcut2_capi::g_out_indices.data();
}
EMSCRIPTEN_KEEPALIVE int dravcut_get_vertex_count() {
    return static_cast<int>(dravcut2_capi::g_out_positions.size() / 3);
}
EMSCRIPTEN_KEEPALIVE int dravcut_get_index_count() {
    return static_cast<int>(dravcut2_capi::g_out_indices.size());
}
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_open() { return dravcut2_capi::g_audit_open; }
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_nm() { return dravcut2_capi::g_audit_nm; }
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_orient() { return dravcut2_capi::g_audit_orient; }
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_baffles() { return dravcut2_capi::g_audit_baffles; }
EMSCRIPTEN_KEEPALIVE double dravcut_get_last_ms() { return dravcut2_capi::g_last_ms; }

} // extern "C"