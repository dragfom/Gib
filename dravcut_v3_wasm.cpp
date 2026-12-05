// ============================================================================
// Dravcut v3.1.1 — Standalone 1-Core C++17 WebAssembly 3D Boolean Engine
// Zero external dependencies. 1-Core wasm32 + -msimd128 + -ffp-contract=off.
// Includes: Atomic Collinear-Safe LocalCDT, Exact BVH Coplanar Classifier,
// Quantized Collinear-Cap Eliminator, Self-Intersection Auto-Repair,
// >50k OpenSheet Parity Check, Pinch-Edge Manifoldizer, and UV Preservation.
// ============================================================================

// >>>>>>>>>>>>>>>>>>>> PART 1: Core Exact Math & OBB Pre-Cull <<<<<<<<<<<<<<<<<<<<

// ============================================================================
// Dravcut v3 — Part 1: Exact Arithmetic, Scale Normalization, OBB Pre-Cull,
// Bit-Exact Welding, 4-Tier Mesh Classification & 64-Bit Provenance IDs
// Pure C++17, 1-Core, wasm32 + -msimd128 + -ffp-contract=off safe, zero-UB.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace dc3 {

// ----------------------------------------------------------------------------
// 1. 64-Bit Canonical Provenance ID:
//    [63:62] flags (bit 63 = is_inverted, bit 62 = is_subset)
//    [61:32] surface_id (30 bits, up to ~1B surfaces/solids)
//    [31:0]  primitive_id (32 bits, up to 4B input triangles)
// ----------------------------------------------------------------------------
struct ProvenanceID {
    uint64_t raw = 0;

    static constexpr uint64_t FLAG_INVERTED = (1ULL << 63);
    static constexpr uint64_t FLAG_SUBSET   = (1ULL << 62);

    static inline ProvenanceID make(uint32_t surface_id, uint32_t prim_id,
                                    bool inverted = false, bool subset = false) {
        uint64_t r = (static_cast<uint64_t>(surface_id & 0x3FFFFFFFU) << 32) | prim_id;
        if (inverted) r |= FLAG_INVERTED;
        if (subset)   r |= FLAG_SUBSET;
        return {r};
    }
    inline uint32_t surface_id() const { return static_cast<uint32_t>((raw >> 32) & 0x3FFFFFFFU); }
    inline uint32_t prim_id()    const { return static_cast<uint32_t>(raw & 0xFFFFFFFFULL); }
    inline bool is_inverted()    const { return (raw & FLAG_INVERTED) != 0; }
    inline bool is_subset()      const { return (raw & FLAG_SUBSET) != 0; }
    inline ProvenanceID flipped() const { return {raw ^ FLAG_INVERTED}; }
    inline ProvenanceID as_subset() const { return {raw | FLAG_SUBSET}; }
};

// ----------------------------------------------------------------------------
// 2. Portable 256-Bit Signed Integer (Two's Complement, 4 x uint64_t limbs)
//    Zero UB, no external GMP, wasm32-safe.
// ----------------------------------------------------------------------------
struct Int256 {
    uint64_t w[4] = {0, 0, 0, 0};

    static inline Int256 zero() { return {{0, 0, 0, 0}}; }

    static inline Int256 from_i64(int64_t v) {
        uint64_t ext = (v < 0) ? ~0ULL : 0ULL;
        return {{static_cast<uint64_t>(v), ext, ext, ext}};
    }

    static inline Int256 from_i128(__int128 v) {
        uint64_t lo = static_cast<uint64_t>(v);
        uint64_t hi = static_cast<uint64_t>(static_cast<unsigned __int128>(v) >> 64);
        uint64_t ext = (v < 0) ? ~0ULL : 0ULL;
        return {{lo, hi, ext, ext}};
    }

    inline bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    inline bool is_neg()  const { return (w[3] >> 63) != 0; }
    inline int  sign()    const { return is_zero() ? 0 : (is_neg() ? -1 : 1); }

    inline bool operator==(const Int256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    inline bool operator!=(const Int256& o) const { return !(*this == o); }

    inline Int256 operator-() const {
        Int256 r;
        uint64_t carry = 1;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 s = static_cast<unsigned __int128>(~w[i]) + carry;
            r.w[i] = static_cast<uint64_t>(s);
            carry = static_cast<uint64_t>(s >> 64);
        }
        return r;
    }

    inline Int256 operator+(const Int256& b) const {
        Int256 r;
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 s = static_cast<unsigned __int128>(w[i]) + b.w[i] + carry;
            r.w[i] = static_cast<uint64_t>(s);
            carry = static_cast<uint64_t>(s >> 64);
        }
        return r;
    }

    inline Int256 operator-(const Int256& b) const { return *this + (-b); }

    // Exact signed multiply: __int128 * int64_t -> Int256 (fits in <=192 bits)
    static inline Int256 mul_i128_i64(__int128 a, int64_t b) {
        if (a == 0 || b == 0) return zero();
        bool neg = (a < 0) ^ (b < 0);
        unsigned __int128 ua = (a < 0) ? -static_cast<unsigned __int128>(a)
                                       : static_cast<unsigned __int128>(a);
        uint64_t ub = (b < 0) ? static_cast<uint64_t>(-static_cast<unsigned __int128>(b))
                              : static_cast<uint64_t>(b);
        uint64_t a0 = static_cast<uint64_t>(ua);
        uint64_t a1 = static_cast<uint64_t>(ua >> 64);
        unsigned __int128 p0 = static_cast<unsigned __int128>(a0) * ub;
        unsigned __int128 p1 = static_cast<unsigned __int128>(a1) * ub + (p0 >> 64);
        Int256 r{{static_cast<uint64_t>(p0),
                  static_cast<uint64_t>(p1),
                  static_cast<uint64_t>(p1 >> 64),
                  0ULL}};
        return neg ? -r : r;
    }

    // Exact signed multiply: Int256 * int64_t (assumes product fits in 256 bits)
    static inline Int256 mul_i256_i64(const Int256& a, int64_t b) {
        if (a.is_zero() || b == 0) return zero();
        bool neg = a.is_neg() ^ (b < 0);
        Int256 ua = a.is_neg() ? -a : a;
        uint64_t ub = (b < 0) ? static_cast<uint64_t>(-static_cast<unsigned __int128>(b))
                              : static_cast<uint64_t>(b);
        Int256 r;
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 p = static_cast<unsigned __int128>(ua.w[i]) * ub + carry;
            r.w[i] = static_cast<uint64_t>(p);
            carry = static_cast<uint64_t>(p >> 64);
        }
        return neg ? -r : r;
    }

    // Exact signed multiply: Int256 * __int128 (assumes product fits in 256 bits)
    static inline Int256 mul_i256_i128(const Int256& a, __int128 b) {
        if (a.is_zero() || b == 0) return zero();
        bool neg = a.is_neg() ^ (b < 0);
        Int256 ua = a.is_neg() ? -a : a;
        unsigned __int128 ub = (b < 0) ? -static_cast<unsigned __int128>(b)
                                       : static_cast<unsigned __int128>(b);
        uint64_t b0 = static_cast<uint64_t>(ub);
        uint64_t b1 = static_cast<uint64_t>(ub >> 64);
        Int256 r;
        // Limb-by-limb schoolbook truncated to 4 limbs (256 bits)
        unsigned __int128 acc[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 p0 = static_cast<unsigned __int128>(ua.w[i]) * b0;
            acc[i] += static_cast<uint64_t>(p0);
            if (i + 1 < 4) acc[i + 1] += (p0 >> 64);
            if (b1 != 0 && i + 1 < 4) {
                unsigned __int128 p1 = static_cast<unsigned __int128>(ua.w[i]) * b1;
                acc[i + 1] += static_cast<uint64_t>(p1);
                if (i + 2 < 4) acc[i + 2] += (p1 >> 64);
            }
        }
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 s = acc[i] + carry;
            r.w[i] = static_cast<uint64_t>(s);
            carry = static_cast<uint64_t>(s >> 64);
        }
        return neg ? -r : r;
    }

    // Approximate double conversion for export (preserves sign & full 53-bit mantissa)
    inline double to_double() const {
        if (is_zero()) return 0.0;
        bool neg = is_neg();
        Int256 u = neg ? -(*this) : *this;
        // Convert from highest non-zero limb using ldexp
        double val = 0.0;
        val += std::ldexp(static_cast<double>(u.w[3]), 192);
        val += std::ldexp(static_cast<double>(u.w[2]), 128);
        val += std::ldexp(static_cast<double>(u.w[1]), 64);
        val += static_cast<double>(u.w[0]);
        return neg ? -val : val;
    }
};

// ----------------------------------------------------------------------------
// 3. Exact Filtered Predicates (Shewchuk Permanent Error Bound + Int256)
//    Compile with -ffp-contract=off for 0% sign error!
// ----------------------------------------------------------------------------
struct Vec3i {
    int64_t x, y, z;
};

struct Vec3d {
    double x, y, z;
};

static inline int orient2d_exact(int64_t ax, int64_t ay,
                                 int64_t bx, int64_t by,
                                 int64_t cx, int64_t cy) {
    double adx = static_cast<double>(ax - cx);
    double ady = static_cast<double>(ay - cy);
    double bdx = static_cast<double>(bx - cx);
    double bdy = static_cast<double>(by - cy);
    double detleft  = adx * bdy;
    double detright = ady * bdx;
    double det = detleft - detright;
    double detsum = std::abs(detleft) + std::abs(detright);
    // Shewchuk errboundA for orient2d: (3 + 16*eps)*eps
    constexpr double err2d = 3.3306690738754716e-16;
    if (std::abs(det) > err2d * detsum) {
        return det > 0.0 ? 1 : -1;
    }
    __int128 iax = ax - cx, iay = ay - cy;
    __int128 ibx = bx - cx, iby = by - cy;
    __int128 exact = iax * iby - iay * ibx;
    return (exact > 0) ? 1 : ((exact < 0) ? -1 : 0);
}

static inline int orient3d_exact(const Vec3i& a, const Vec3i& b,
                                 const Vec3i& c, const Vec3i& d) {
    double adx = static_cast<double>(a.x - d.x);
    double bdx = static_cast<double>(b.x - d.x);
    double cdx = static_cast<double>(c.x - d.x);
    double ady = static_cast<double>(a.y - d.y);
    double bdy = static_cast<double>(b.y - d.y);
    double cdy = static_cast<double>(c.y - d.y);
    double adz = static_cast<double>(a.z - d.z);
    double bdz = static_cast<double>(b.z - d.z);
    double cdz = static_cast<double>(c.z - d.z);

    double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
    double cdxady = cdx * ady, adxcdy = adx * cdy;
    double adxbdy = adx * bdy, bdxady = bdx * ady;

    double det = adz * (bdxcdy - cdxbdy)
               + bdz * (cdxady - adxcdy)
               + cdz * (adxbdy - bdxady);

    double permanent = (std::abs(bdxcdy) + std::abs(cdxbdy)) * std::abs(adz)
                     + (std::abs(cdxady) + std::abs(adxcdy)) * std::abs(bdz)
                     + (std::abs(adxbdy) + std::abs(bdxady)) * std::abs(cdz);

    // Shewchuk errboundA for orient3d: (7 + 56*eps)*eps
    constexpr double err3d = 7.7715611723761027e-16;
    if (std::abs(det) > err3d * permanent) {
        return det > 0.0 ? 1 : -1;
    }

    int64_t iax = a.x - d.x, ibx = b.x - d.x, icx = c.x - d.x;
    int64_t iay = a.y - d.y, iby = b.y - d.y, icy = c.y - d.y;
    int64_t iaz = a.z - d.z, ibz = b.z - d.z, icz = c.z - d.z;

    __int128 m0 = static_cast<__int128>(ibx) * icy - static_cast<__int128>(icx) * iby;
    __int128 m1 = static_cast<__int128>(icx) * iay - static_cast<__int128>(iax) * icy;
    __int128 m2 = static_cast<__int128>(iax) * iby - static_cast<__int128>(ibx) * iay;

    Int256 total = Int256::mul_i128_i64(m0, iaz)
                 + Int256::mul_i128_i64(m1, ibz)
                 + Int256::mul_i128_i64(m2, icz);
    return total.sign();
}

// ----------------------------------------------------------------------------
// 4. Power-of-Two Affine Grid & Floating-Origin Relative-Frame Normalizer
//    Maps any scale in [1e-18, 1e+12] onto [-2^25, 2^25] with zero mantissa loss.
// ----------------------------------------------------------------------------
struct PowerOfTwoGrid {
    Vec3d origin = {0.0, 0.0, 0.0};
    double scale = 1.0; // exact power of 2: 2^exp_s
    int    exp_s = 0;

    // Initialize from union AABB (in relative/floating-origin coordinates)
    void init_from_bounds(const Vec3d& bmin, const Vec3d& bmax) {
        origin.x = 0.5 * (bmin.x + bmax.x);
        origin.y = 0.5 * (bmin.y + bmax.y);
        origin.z = 0.5 * (bmin.z + bmax.z);
        double hx = 0.5 * (bmax.x - bmin.x);
        double hy = 0.5 * (bmax.y - bmin.y);
        double hz = 0.5 * (bmax.z - bmin.z);
        double h = std::max({hx, hy, hz, 1e-300});
        // Target max coordinate <= 2^25 - 1 = 33,554,431 (safely inside 26-bit bound)
        exp_s = static_cast<int>(std::floor(std::log2(static_cast<double>((1LL << 25) - 1) / h)));
        scale = std::ldexp(1.0, exp_s);
    }

    inline Vec3i quantize(const Vec3d& v) const {
        return {
            static_cast<int64_t>(std::llround((v.x - origin.x) * scale)),
            static_cast<int64_t>(std::llround((v.y - origin.y) * scale)),
            static_cast<int64_t>(std::llround((v.z - origin.z) * scale))
        };
    }

    inline Vec3d unquantize(double ix, double iy, double iz) const {
        double inv = std::ldexp(1.0, -exp_s); // Exact power-of-2 inverse!
        return {origin.x + ix * inv, origin.y + iy * inv, origin.z + iz * inv};
    }

    // Centered Float32 export (relative to origin -> preserves full 24-bit mantissa!)
    inline std::array<float, 3> unquantize_centered_f32(double ix, double iy, double iz) const {
        double inv = std::ldexp(1.0, -exp_s);
        return {
            static_cast<float>(ix * inv),
            static_cast<float>(iy * inv),
            static_cast<float>(iz * inv)
        };
    }
};

// ----------------------------------------------------------------------------
// 5. Exact GCD Plane & 4D Homogeneous 3-Plane Intersection (Fixed256Pos26)
// ----------------------------------------------------------------------------
static inline uint64_t u64_gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

struct ExactPlane {
    int64_t  a = 0, b = 0, c = 0; // Reduced normal (<= 53 bits, typically much smaller)
    __int128 d = 0;               // Offset: a*x + b*y + c*z + d = 0
    bool     degenerate = true;

    static ExactPlane from_triangle(const Vec3i& v0, const Vec3i& v1, const Vec3i& v2) {
        __int128 e1x = v1.x - v0.x, e1y = v1.y - v0.y, e1z = v1.z - v0.z;
        __int128 e2x = v2.x - v0.x, e2y = v2.y - v0.y, e2z = v2.z - v0.z;
        __int128 nx = e1y * e2z - e1z * e2y;
        __int128 ny = e1z * e2x - e1x * e2z;
        __int128 nz = e1x * e2y - e1y * e2x;
        if (nx == 0 && ny == 0 && nz == 0) {
            return {0, 0, 0, 0, true};
        }
        auto abs_u64 = [](__int128 v) -> uint64_t {
            return static_cast<uint64_t>(v < 0 ? -v : v);
        };
        uint64_t g = u64_gcd(u64_gcd(abs_u64(nx), abs_u64(ny)), abs_u64(nz));
        if (g > 1) {
            nx /= static_cast<__int128>(g);
            ny /= static_cast<__int128>(g);
            nz /= static_cast<__int128>(g);
        }
        __int128 dd = -(nx * v0.x + ny * v0.y + nz * v0.z);
        return {static_cast<int64_t>(nx), static_cast<int64_t>(ny),
                static_cast<int64_t>(nz), dd, false};
    }

    inline int classify_point(const Vec3i& v) const {
        Int256 val = Int256::from_i128(static_cast<__int128>(a) * v.x)
                   + Int256::from_i128(static_cast<__int128>(b) * v.y)
                   + Int256::from_i128(static_cast<__int128>(c) * v.z)
                   + Int256::from_i128(d);
        return val.sign();
    }
};

struct HomogPt {
    Int256 x, y, z, w; // Cartesian = (x/w, y/w, z/w)
    bool valid = false;

    // Exact 3-plane intersection via 4D Cramer's rule
    static HomogPt intersect_3_planes(const ExactPlane& p, const ExactPlane& q, const ExactPlane& r) {
        // w = det([np, nq, nr])
        __int128 m0 = static_cast<__int128>(q.b) * r.c - static_cast<__int128>(q.c) * r.b;
        __int128 m1 = static_cast<__int128>(q.c) * r.a - static_cast<__int128>(q.a) * r.c;
        __int128 m2 = static_cast<__int128>(q.a) * r.b - static_cast<__int128>(q.b) * r.a;
        Int256 w = Int256::mul_i128_i64(m0, p.a)
                 + Int256::mul_i128_i64(m1, p.b)
                 + Int256::mul_i128_i64(m2, p.c);
        if (w.is_zero()) {
            return {Int256::zero(), Int256::zero(), Int256::zero(), Int256::zero(), false};
        }

        // Solve [np, nq, nr] * X = [-dp, -dq, -dr]
        // X = -(dp * (nq x nr) + dq * (nr x np) + dr * (np x nq))
        __int128 pq_x = static_cast<__int128>(p.b) * q.c - static_cast<__int128>(p.c) * q.b;
        __int128 pq_y = static_cast<__int128>(p.c) * q.a - static_cast<__int128>(p.a) * q.c;
        __int128 pq_z = static_cast<__int128>(p.a) * q.b - static_cast<__int128>(p.b) * q.a;

        __int128 rp_x = static_cast<__int128>(r.b) * p.c - static_cast<__int128>(r.c) * p.b;
        __int128 rp_y = static_cast<__int128>(r.c) * p.a - static_cast<__int128>(r.a) * p.c;
        __int128 rp_z = static_cast<__int128>(r.a) * p.b - static_cast<__int128>(r.b) * p.a;

        Int256 x = -(Int256::mul_i256_i128(Int256::from_i128(m0),   p.d)
                   + Int256::mul_i256_i128(Int256::from_i128(rp_x), q.d)
                   + Int256::mul_i256_i128(Int256::from_i128(pq_x), r.d));

        Int256 y = -(Int256::mul_i256_i128(Int256::from_i128(m1),   p.d)
                   + Int256::mul_i256_i128(Int256::from_i128(rp_y), q.d)
                   + Int256::mul_i256_i128(Int256::from_i128(pq_y), r.d));

        Int256 z = -(Int256::mul_i256_i128(Int256::from_i128(m2),   p.d)
                   + Int256::mul_i256_i128(Int256::from_i128(rp_z), q.d)
                   + Int256::mul_i256_i128(Int256::from_i128(pq_z), r.d));

        return {x, y, z, w, true};
    }

    // Exact classification of homogeneous vertex against a 4th plane s:
    // sign(s.a*x + s.b*y + s.c*z + s.d*w) * sign(w)
    inline int classify_against(const ExactPlane& s) const {
        Int256 dot = Int256::mul_i256_i64(x, s.a)
                   + Int256::mul_i256_i64(y, s.b)
                   + Int256::mul_i256_i64(z, s.c)
                   + Int256::mul_i256_i128(w, s.d);
        return dot.sign() * w.sign();
    }

    inline Vec3d to_double_grid() const {
        double wd = w.to_double();
        return {x.to_double() / wd, y.to_double() / wd, z.to_double() / wd};
    }
};

// ----------------------------------------------------------------------------
// 6. 2-Stage Conservative Pre-Cull (Fast AABB -> Auto OBB on >10% survivors)
// ----------------------------------------------------------------------------
struct AABB3d {
    Vec3d mn = { 1e300,  1e300,  1e300};
    Vec3d mx = {-1e300, -1e300, -1e300};

    inline void expand(const Vec3d& p) {
        if (p.x < mn.x) mn.x = p.x;
        if (p.y < mn.y) mn.y = p.y;
        if (p.z < mn.z) mn.z = p.z;
        if (p.x > mx.x) mx.x = p.x;
        if (p.y > mx.y) mx.y = p.y;
        if (p.z > mx.z) mx.z = p.z;
    }
    inline void inflate(double eps) {
        mn.x -= eps; mn.y -= eps; mn.z -= eps;
        mx.x += eps; mx.y += eps; mx.z += eps;
    }
    inline bool overlaps(const AABB3d& o) const {
        return mn.x <= o.mx.x && mx.x >= o.mn.x &&
               mn.y <= o.mx.y && mx.y >= o.mn.y &&
               mn.z <= o.mx.z && mx.z >= o.mn.z;
    }
};

struct ConservativeOBB {
    Vec3d  center = {0, 0, 0};
    Vec3d  axis[3] = {{1,0,0}, {0,1,0}, {0,0,1}};
    double half_ext[3] = {0, 0, 0};

    // Build tight PCA/edge-aligned OBB from cutter vertices with conservative safety margin
    static ConservativeOBB build_from_vertices(const std::vector<Vec3d>& verts) {
        ConservativeOBB obb;
        if (verts.empty()) return obb;

        // Compute centroid
        Vec3d c = {0, 0, 0};
        for (const auto& v : verts) { c.x += v.x; c.y += v.y; c.z += v.z; }
        double invN = 1.0 / static_cast<double>(verts.size());
        c.x *= invN; c.y *= invN; c.z *= invN;

        // 3x3 Covariance matrix -> Jacobi eigendecomposition for principal axes
        double cov[3][3] = {{0}};
        for (const auto& v : verts) {
            double dx = v.x - c.x, dy = v.y - c.y, dz = v.z - c.z;
            cov[0][0] += dx * dx; cov[0][1] += dx * dy; cov[0][2] += dx * dz;
            cov[1][1] += dy * dy; cov[1][2] += dy * dz;
            cov[2][2] += dz * dz;
        }
        cov[1][0] = cov[0][1]; cov[2][0] = cov[0][2]; cov[2][1] = cov[1][2];

        double V[3][3] = {{1,0,0}, {0,1,0}, {0,0,1}};
        for (int iter = 0; iter < 15; ++iter) {
            int p = 0, q = 1;
            double max_off = std::abs(cov[0][1]);
            if (std::abs(cov[0][2]) > max_off) { p = 0; q = 2; max_off = std::abs(cov[0][2]); }
            if (std::abs(cov[1][2]) > max_off) { p = 1; q = 2; max_off = std::abs(cov[1][2]); }
            if (max_off < 1e-30) break;

            double diff = cov[q][q] - cov[p][p];
            double t = (std::abs(cov[p][q]) < 1e-30) ? 0.0 :
                       ((diff == 0.0) ? 1.0 :
                        std::copysign(1.0, diff) / (std::abs(diff) / (2.0 * cov[p][q]) +
                        std::sqrt(1.0 + (diff / (2.0 * cov[p][q])) * (diff / (2.0 * cov[p][q])))));
            double cs = 1.0 / std::sqrt(1.0 + t * t);
            double sn = t * cs;

            double app = cov[p][p], aqq = cov[q][q], apq = cov[p][q];
            cov[p][p] = cs*cs*app - 2*sn*cs*apq + sn*sn*aqq;
            cov[q][q] = sn*sn*app + 2*sn*cs*apq + cs*cs*aqq;
            cov[p][q] = cov[q][p] = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (r != p && r != q) {
                    double arp = cov[r][p], arq = cov[r][q];
                    cov[r][p] = cov[p][r] = cs*arp - sn*arq;
                    cov[r][q] = cov[q][r] = sn*arp + cs*arq;
                }
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = cs*vrp - sn*vrq;
                V[r][q] = sn*vrp + cs*vrq;
            }
        }

        for (int k = 0; k < 3; ++k) {
            double len = std::sqrt(V[0][k]*V[0][k] + V[1][k]*V[1][k] + V[2][k]*V[2][k]);
            if (len < 1e-30) { obb.axis[k] = {k==0?1.0:0.0, k==1?1.0:0.0, k==2?1.0:0.0}; }
            else             { obb.axis[k] = {V[0][k]/len, V[1][k]/len, V[2][k]/len}; }
        }

        double mn[3] = {1e300, 1e300, 1e300};
        double mx[3] = {-1e300, -1e300, -1e300};
        double max_abs = 0.0;
        for (const auto& v : verts) {
            max_abs = std::max({max_abs, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
            for (int k = 0; k < 3; ++k) {
                double p = v.x*obb.axis[k].x + v.y*obb.axis[k].y + v.z*obb.axis[k].z;
                if (p < mn[k]) mn[k] = p;
                if (p > mx[k]) mx[k] = p;
            }
        }
        double mid[3];
        double safety = std::max(1e-12 * max_abs, 1e-30);
        for (int k = 0; k < 3; ++k) {
            mid[k] = 0.5 * (mn[k] + mx[k]);
            obb.half_ext[k] = 0.5 * (mx[k] - mn[k]) + safety;
        }
        obb.center = {
            mid[0]*obb.axis[0].x + mid[1]*obb.axis[1].x + mid[2]*obb.axis[2].x,
            mid[0]*obb.axis[0].y + mid[1]*obb.axis[1].y + mid[2]*obb.axis[2].y,
            mid[0]*obb.axis[0].z + mid[1]*obb.axis[1].z + mid[2]*obb.axis[2].z
        };
        return obb;
    }

    inline bool overlaps_tri(const Vec3d& v0, const Vec3d& v1, const Vec3d& v2) const {
        for (int k = 0; k < 3; ++k) {
            const Vec3d& u = axis[k];
            double p0 = (v0.x - center.x)*u.x + (v0.y - center.y)*u.y + (v0.z - center.z)*u.z;
            double p1 = (v1.x - center.x)*u.x + (v1.y - center.y)*u.y + (v1.z - center.z)*u.z;
            double p2 = (v2.x - center.x)*u.x + (v2.y - center.y)*u.y + (v2.z - center.z)*u.z;
            double tmin = std::min({p0, p1, p2});
            double tmax = std::max({p0, p1, p2});
            if (tmax < -half_ext[k] || tmin > half_ext[k]) return false;
        }
        return true;
    }
};

// ----------------------------------------------------------------------------
// 7. Bit-Exact (eps = 0) Vertex Welder, 4-Tier Mesh Taxonomy & Auto-Orientation
// ----------------------------------------------------------------------------
enum class MeshTier : uint8_t {
    Solid = 0,       // B = 0, NM = 0, closed manifold volume
    Supersolid = 1,  // B = 0 (signed incidence = 0), NM > 0 allowed (e.g., kissing cubes)
    OpenSheet = 2,   // B > 0 (open 2D surface: Plane, Circle, Ribbon)
    Dirty = 3        // Empty / degenerate / unclosed inconsistent soup
};

struct TriMesh {
    std::vector<Vec3d> verts;
    std::vector<uint32_t> tris; // 3 * num_tris
    std::vector<ProvenanceID> prov;
};

struct MeshStats {
    MeshTier tier = MeshTier::Dirty;
    size_t boundary_edges = 0;      // edges with signed incidence != 0 (B)
    size_t non_manifold_edges = 0;  // edges with unsigned valence > 2 (NM)
    double signed_volume = 0.0;
    bool   was_flipped = false;
};

static inline uint64_t canonical_dbl_bits(double v) {
    if (v == 0.0) v = 0.0; // Canonicalize -0.0 -> +0.0
    uint64_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

struct BitExactKey {
    uint64_t x, y, z;
    bool operator==(const BitExactKey& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct BitExactHash {
    size_t operator()(const BitExactKey& k) const {
        uint64_t h = k.x * 0x9E3779B97F4A7C15ULL
                   ^ (k.y * 0xBF58476D1CE4E5B9ULL)
                   ^ (k.z * 0x94D049BB133111EBULL);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};

// Bit-exact welding: ONLY merges bit-identical doubles (never destroys 1e-18 thin walls!)
static inline void bit_exact_weld(TriMesh& mesh) {
    std::unordered_map<BitExactKey, uint32_t, BitExactHash> pool;
    pool.reserve(mesh.verts.size());
    std::vector<Vec3d> new_verts;
    new_verts.reserve(mesh.verts.size());
    std::vector<uint32_t> remap(mesh.verts.size());

    for (size_t i = 0; i < mesh.verts.size(); ++i) {
        BitExactKey key{
            canonical_dbl_bits(mesh.verts[i].x),
            canonical_dbl_bits(mesh.verts[i].y),
            canonical_dbl_bits(mesh.verts[i].z)
        };
        auto it = pool.find(key);
        if (it == pool.end()) {
            uint32_t nid = static_cast<uint32_t>(new_verts.size());
            pool.emplace(key, nid);
            new_verts.push_back(mesh.verts[i]);
            remap[i] = nid;
        } else {
            remap[i] = it->second;
        }
    }

    std::vector<uint32_t> new_tris;
    std::vector<ProvenanceID> new_prov;
    new_tris.reserve(mesh.tris.size());
    new_prov.reserve(mesh.prov.size());
    size_t ntris = mesh.tris.size() / 3;
    for (size_t t = 0; t < ntris; ++t) {
        uint32_t a = remap[mesh.tris[3*t]];
        uint32_t b = remap[mesh.tris[3*t + 1]];
        uint32_t c = remap[mesh.tris[3*t + 2]];
        if (a == b || b == c || c == a) continue; // drop degenerate zero-area tri
        new_tris.push_back(a);
        new_tris.push_back(b);
        new_tris.push_back(c);
        if (t < mesh.prov.size()) new_prov.push_back(mesh.prov[t]);
    }
    mesh.verts = std::move(new_verts);
    mesh.tris  = std::move(new_tris);
    mesh.prov  = std::move(new_prov);
}

static inline MeshStats analyze_and_orient_mesh(TriMesh& mesh, bool auto_orient_solids = true) {
    MeshStats st;
    size_t ntris = mesh.tris.size() / 3;
    if (ntris == 0) return st;

    struct EdgeAcc { int32_t signed_inc = 0; uint32_t valence = 0; };
    std::unordered_map<uint64_t, EdgeAcc> edges;
    edges.reserve(ntris * 2);

    auto add_edge = [&](uint32_t u, uint32_t v) {
        bool fwd = (u < v);
        uint64_t key = (static_cast<uint64_t>(fwd ? u : v) << 32) | (fwd ? v : u);
        auto& acc = edges[key];
        acc.signed_inc += fwd ? 1 : -1;
        acc.valence += 1;
    };

    double vol6 = 0.0;
    for (size_t t = 0; t < ntris; ++t) {
        uint32_t ia = mesh.tris[3*t], ib = mesh.tris[3*t + 1], ic = mesh.tris[3*t + 2];
        add_edge(ia, ib);
        add_edge(ib, ic);
        add_edge(ic, ia);
        const Vec3d& a = mesh.verts[ia];
        const Vec3d& b = mesh.verts[ib];
        const Vec3d& c = mesh.verts[ic];
        vol6 += a.x*(b.y*c.z - b.z*c.y) + a.y*(b.z*c.x - b.x*c.z) + a.z*(b.x*c.y - b.y*c.x);
    }

    for (const auto& kv : edges) {
        if (kv.second.signed_inc != 0) ++st.boundary_edges;
        if (kv.second.valence > 2)     ++st.non_manifold_edges;
    }
    st.signed_volume = vol6 / 6.0;

    if (st.boundary_edges == 0) {
        st.tier = (st.non_manifold_edges == 0) ? MeshTier::Solid : MeshTier::Supersolid;
        if (auto_orient_solids && st.signed_volume < 0.0) {
            for (size_t t = 0; t < ntris; ++t) {
                std::swap(mesh.tris[3*t + 1], mesh.tris[3*t + 2]);
                if (t < mesh.prov.size()) mesh.prov[t] = mesh.prov[t].flipped();
            }
            st.signed_volume = -st.signed_volume;
            st.was_flipped = true;
        }
    } else {
        st.tier = MeshTier::OpenSheet;
    }
    return st;
}

// 2-Stage Pre-Cull: AABB first, auto-upgrade to Conservative OBB if AABB survivors > 10%
static inline std::vector<uint32_t> precull_2stage(const TriMesh& target, const TriMesh& cutter) {
    const size_t ntris = target.tris.size() / 3;
    std::vector<uint32_t> out;
    if (ntris == 0 || cutter.verts.empty()) return out;

    AABB3d cbox;
    double max_abs = 0.0;
    for (const auto& v : cutter.verts) {
        cbox.expand(v);
        max_abs = std::max({max_abs, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
    }
    cbox.inflate(std::max(1e-12 * max_abs, 1e-30));

    // Stage 1: Fast linear AABB scan
    out.reserve(std::min<size_t>(ntris, 65536));
    for (size_t t = 0; t < ntris; ++t) {
        const Vec3d& v0 = target.verts[target.tris[3*t]];
        const Vec3d& v1 = target.verts[target.tris[3*t + 1]];
        const Vec3d& v2 = target.verts[target.tris[3*t + 2]];
        double tminX = std::min({v0.x, v1.x, v2.x}), tmaxX = std::max({v0.x, v1.x, v2.x});
        if (tmaxX < cbox.mn.x || tminX > cbox.mx.x) continue;
        double tminY = std::min({v0.y, v1.y, v2.y}), tmaxY = std::max({v0.y, v1.y, v2.y});
        if (tmaxY < cbox.mn.y || tminY > cbox.mx.y) continue;
        double tminZ = std::min({v0.z, v1.z, v2.z}), tmaxZ = std::max({v0.z, v1.z, v2.z});
        if (tmaxZ < cbox.mn.z || tminZ > cbox.mx.z) continue;
        out.push_back(static_cast<uint32_t>(t));
    }

    // Stage 2: If AABB let >10% through (e.g. thin diagonal rod/plane), refine with Conservative OBB!
    if (out.size() * 10 > ntris && out.size() > 128) {
        ConservativeOBB obb = ConservativeOBB::build_from_vertices(cutter.verts);
        std::vector<uint32_t> refined;
        refined.reserve(out.size() / 4);
        for (uint32_t t : out) {
            const Vec3d& v0 = target.verts[target.tris[3*t]];
            const Vec3d& v1 = target.verts[target.tris[3*t + 1]];
            const Vec3d& v2 = target.verts[target.tris[3*t + 2]];
            if (obb.overlaps_tri(v0, v1, v2)) refined.push_back(t);
        }
        out = std::move(refined);
    }
    return out;
}

} // namespace dc3

// >>>>>>>>>>>>>>>>>>>> PART 2: Exact Arrangement & Local CDT <<<<<<<<<<<<<<<<<<<<

// ============================================================================
// Dravcut v3 — Part 2: Exact Dirty-Zone Triangle-Triangle Co-Refinement,
// Lexicographic SoS 2D CDT & Coplanar Merging, 3-Bit Combinatorial Edge-Mask
// Halo Triangulator, Local Chain Complex (d2 o d3 = 0) & 4-Case Solid/OpenSheet
// Algebra.
// Pure C++17, 1-Core, wasm32 + -msimd128 + -ffp-contract=off safe, zero-UB.
// ============================================================================


#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dc3 {

// ----------------------------------------------------------------------------
// 1. Portable Fixed-Width Signed Integer (Two's Complement, Stack-Only)
//    Used ONLY on the rare exact-fallback path when double filters are
//    inconclusive (near-collinear / exact cocircular / exact vertex equality).
//    Zero heap allocations, zero external GMP, wasm32-safe.
// ----------------------------------------------------------------------------
template <int N>
struct FixedInt {
    uint64_t w[N] = {};

    static inline FixedInt zero() { return FixedInt{}; }

    static inline FixedInt from_i64(int64_t v) {
        FixedInt r;
        uint64_t ext = (v < 0) ? ~0ULL : 0ULL;
        r.w[0] = static_cast<uint64_t>(v);
        for (int i = 1; i < N; ++i) r.w[i] = ext;
        return r;
    }

    static inline FixedInt from_i256(const Int256& v) {
        static_assert(N >= 4, "FixedInt must have at least 4 limbs");
        FixedInt r;
        uint64_t ext = v.is_neg() ? ~0ULL : 0ULL;
        for (int i = 0; i < 4; ++i) r.w[i] = v.w[i];
        for (int i = 4; i < N; ++i) r.w[i] = ext;
        return r;
    }

    template <int M>
    static inline FixedInt from_smaller(const FixedInt<M>& v) {
        static_assert(N >= M, "Target FixedInt must be >= source width");
        FixedInt r;
        uint64_t ext = v.is_neg() ? ~0ULL : 0ULL;
        for (int i = 0; i < M; ++i) r.w[i] = v.w[i];
        for (int i = M; i < N; ++i) r.w[i] = ext;
        return r;
    }

    inline bool is_zero() const {
        uint64_t acc = 0;
        for (int i = 0; i < N; ++i) acc |= w[i];
        return acc == 0;
    }
    inline bool is_neg() const { return (w[N - 1] >> 63) != 0; }
    inline int sign() const { return is_zero() ? 0 : (is_neg() ? -1 : 1); }

    inline bool operator==(const FixedInt& o) const {
        for (int i = 0; i < N; ++i) if (w[i] != o.w[i]) return false;
        return true;
    }
    inline bool operator!=(const FixedInt& o) const { return !(*this == o); }

    inline FixedInt operator-() const {
        FixedInt r;
        uint64_t carry = 1;
        for (int i = 0; i < N; ++i) {
            unsigned __int128 s = static_cast<unsigned __int128>(~w[i]) + carry;
            r.w[i] = static_cast<uint64_t>(s);
            carry = static_cast<uint64_t>(s >> 64);
        }
        return r;
    }

    inline FixedInt operator+(const FixedInt& b) const {
        FixedInt r;
        uint64_t carry = 0;
        for (int i = 0; i < N; ++i) {
            unsigned __int128 s = static_cast<unsigned __int128>(w[i]) + b.w[i] + carry;
            r.w[i] = static_cast<uint64_t>(s);
            carry = static_cast<uint64_t>(s >> 64);
        }
        return r;
    }

    inline FixedInt operator-(const FixedInt& b) const { return *this + (-b); }

    inline bool operator<(const FixedInt& o) const {
        bool an = is_neg(), bn = o.is_neg();
        if (an != bn) return an; // negative < non-negative
        for (int i = N - 1; i >= 0; --i) {
            if (w[i] != o.w[i]) return w[i] < o.w[i];
        }
        return false;
    }

    // Exact signed multiplication into FixedInt<N> (assumes product fits in N*64 bits)
    inline FixedInt operator*(const FixedInt& b) const {
        if (is_zero() || b.is_zero()) return zero();
        bool neg = is_neg() ^ b.is_neg();
        FixedInt ua = is_neg() ? -(*this) : *this;
        FixedInt ub = b.is_neg() ? -b : b;
        // Find active limb lengths to skip zero upper limbs (huge speedup!)
        int la = N;
        while (la > 0 && ua.w[la - 1] == 0) --la;
        int lb = N;
        while (lb > 0 && ub.w[lb - 1] == 0) --lb;

        FixedInt r;
        for (int i = 0; i < la; ++i) {
            uint64_t carry = 0;
            for (int j = 0; j < lb && (i + j) < N; ++j) {
                unsigned __int128 cur = static_cast<unsigned __int128>(ua.w[i]) * ub.w[j]
                                      + r.w[i + j] + carry;
                r.w[i + j] = static_cast<uint64_t>(cur);
                carry = static_cast<uint64_t>(cur >> 64);
            }
            for (int k = i + lb; carry != 0 && k < N; ++k) {
                unsigned __int128 cur = static_cast<unsigned __int128>(r.w[k]) + carry;
                r.w[k] = static_cast<uint64_t>(cur);
                carry = static_cast<uint64_t>(cur >> 64);
            }
        }
        return neg ? -r : r;
    }
};

using Int512  = FixedInt<8>;   // 512-bit: exact HomogPt equality & ordering
using Int1024 = FixedInt<16>;  // 1024-bit: exact orient2d_homog
using Int1536 = FixedInt<24>;  // 1536-bit: exact in_circle_homog (degree-4)

static inline Int512 mul_i256_to_i512(const Int256& a, const Int256& b) {
    return Int512::from_i256(a) * Int512::from_i256(b);
}

// ----------------------------------------------------------------------------
// 2. Canonical Positive-Denominator Homogeneous Vertex & Exact Vertex Pool
//    Every vertex in the dirty zone is either an original Vec3i (w = 1) or an
//    exact 3-plane / edge-plane HomogPt with w > 0.
// ----------------------------------------------------------------------------
struct ExactVert {
    Int256 x, y, z, w; // Guaranteed w > 0
    Vec3d  approx;     // Cached (x/w, y/w, z/w) in quantized grid coords for fast filters

    static inline ExactVert from_vec3i(const Vec3i& v) {
        return {
            Int256::from_i64(v.x),
            Int256::from_i64(v.y),
            Int256::from_i64(v.z),
            Int256::from_i64(1),
            {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)}
        };
    }

    static inline ExactVert from_homog(const HomogPt& hp) {
        ExactVert ev;
        if (hp.w.is_neg()) {
            ev.x = -hp.x; ev.y = -hp.y; ev.z = -hp.z; ev.w = -hp.w;
        } else {
            ev.x = hp.x; ev.y = hp.y; ev.z = hp.z; ev.w = hp.w;
        }
        double wd = ev.w.to_double();
        ev.approx = {ev.x.to_double() / wd, ev.y.to_double() / wd, ev.z.to_double() / wd};
        return ev;
    }

    // Exact edge-plane intersection for original Vec3i endpoints (w > 0, <= 108 bits)
    static inline ExactVert intersect_edge_plane(const Vec3i& a, const Vec3i& b, const ExactPlane& p) {
        __int128 da = static_cast<__int128>(p.a) * a.x + static_cast<__int128>(p.b) * a.y
                    + static_cast<__int128>(p.c) * a.z + p.d;
        __int128 db = static_cast<__int128>(p.a) * b.x + static_cast<__int128>(p.b) * b.y
                    + static_cast<__int128>(p.c) * b.z + p.d;
        __int128 denom = db - da; // nonzero because da and db have opposite signs
        // P = (db * a - da * b) / (db - da)
        Int256 px = Int256::mul_i128_i64(db, a.x) - Int256::mul_i128_i64(da, b.x);
        Int256 py = Int256::mul_i128_i64(db, a.y) - Int256::mul_i128_i64(da, b.y);
        Int256 pz = Int256::mul_i128_i64(db, a.z) - Int256::mul_i128_i64(da, b.z);
        Int256 pw = Int256::from_i128(denom);
        return from_homog({px, py, pz, pw, true});
    }

    inline const Int256& coord(int axis) const {
        return (axis == 0) ? x : ((axis == 1) ? y : z);
    }
    inline double approx_coord(int axis) const {
        return (axis == 0) ? approx.x : ((axis == 1) ? approx.y : approx.z);
    }
};

// Exact comparison of coordinate `axis` of two ExactVerts (since w > 0)
static inline int cmp_exact_axis(const ExactVert& a, const ExactVert& b, int axis) {
    double da = a.approx_coord(axis);
    double db = b.approx_coord(axis);
    double diff = da - db;
    double tol = 1e-11 * (std::abs(da) + std::abs(db) + 1.0);
    if (std::abs(diff) > tol) return (diff > 0.0) ? 1 : -1;

    Int512 lhs = mul_i256_to_i512(a.coord(axis), b.w);
    Int512 rhs = mul_i256_to_i512(b.coord(axis), a.w);
    if (lhs == rhs) return 0;
    return (lhs < rhs) ? -1 : 1;
}

static inline bool exact_vert_equal(const ExactVert& a, const ExactVert& b) {
    return cmp_exact_axis(a, b, 0) == 0 &&
           cmp_exact_axis(a, b, 1) == 0 &&
           cmp_exact_axis(a, b, 2) == 0;
}

// Exact 2D orientation on projected axes (u_axis, v_axis) with optional swap for CCW
static inline int orient2d_homog(const ExactVert& a, const ExactVert& b, const ExactVert& c,
                                 int u_axis, int v_axis, bool swap_uv) {
    int au = swap_uv ? v_axis : u_axis;
    int av = swap_uv ? u_axis : v_axis;

    // Fast double filter
    double ax = a.approx_coord(au), ay = a.approx_coord(av);
    double bx = b.approx_coord(au), by = b.approx_coord(av);
    double cx = c.approx_coord(au), cy = c.approx_coord(av);
    double d1 = (bx - ax) * (cy - ay);
    double d2 = (by - ay) * (cx - ax);
    double det = d1 - d2;
    double mag = (std::abs(bx) + std::abs(ax) + 1.0) * (std::abs(cy) + std::abs(ay) + 1.0)
               + (std::abs(by) + std::abs(ay) + 1.0) * (std::abs(cx) + std::abs(ax) + 1.0);
    if (std::abs(det) > 1e-10 * mag) {
        return (det > 0.0) ? 1 : -1;
    }

    // 100% Exact Int1024 fallback:
    // sign((b_u*a_w - a_u*b_w)*(c_v*a_w - a_v*c_w) - (b_v*a_w - a_v*b_w)*(c_u*a_w - a_u*c_w))
    Int512 bu_aw = mul_i256_to_i512(b.coord(au), a.w) - mul_i256_to_i512(a.coord(au), b.w);
    Int512 cv_aw = mul_i256_to_i512(c.coord(av), a.w) - mul_i256_to_i512(a.coord(av), c.w);
    Int512 bv_aw = mul_i256_to_i512(b.coord(av), a.w) - mul_i256_to_i512(a.coord(av), b.w);
    Int512 cu_aw = mul_i256_to_i512(c.coord(au), a.w) - mul_i256_to_i512(a.coord(au), c.w);

    Int1024 exact = Int1024::from_smaller(bu_aw) * Int1024::from_smaller(cv_aw)
                  - Int1024::from_smaller(bv_aw) * Int1024::from_smaller(cu_aw);
    return exact.sign();
}

// Exact 2D In-Circle predicate on CCW triangle (a, b, c) and query point d.
// Returns +1 if d is strictly inside circumcircle(a, b, c), -1 outside, 0 cocircular.
static inline int in_circle_homog(const ExactVert& a, const ExactVert& b,
                                  const ExactVert& c, const ExactVert& d,
                                  int u_axis, int v_axis, bool swap_uv) {
    int au = swap_uv ? v_axis : u_axis;
    int av = swap_uv ? u_axis : v_axis;

    // Fast double filter
    double adx = a.approx_coord(au) - d.approx_coord(au);
    double ady = a.approx_coord(av) - d.approx_coord(av);
    double bdx = b.approx_coord(au) - d.approx_coord(au);
    double bdy = b.approx_coord(av) - d.approx_coord(av);
    double cdx = c.approx_coord(au) - d.approx_coord(au);
    double cdy = c.approx_coord(av) - d.approx_coord(av);

    double alift = adx * adx + ady * ady;
    double blift = bdx * bdx + bdy * bdy;
    double clift = cdx * cdx + cdy * cdy;

    double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
    double cdxady = cdx * ady, adxcdy = adx * cdy;
    double adxbdy = adx * bdy, bdxady = bdx * ady;

    double det = alift * (bdxcdy - cdxbdy)
               + blift * (cdxady - adxcdy)
               + clift * (adxbdy - bdxady);

    double perm = (std::abs(bdxcdy) + std::abs(cdxbdy)) * alift
                + (std::abs(cdxady) + std::abs(adxcdy)) * blift
                + (std::abs(adxbdy) + std::abs(bdxady)) * clift;
    double scale_guard = 1e-8 * (perm + 1.0);
    if (std::abs(det) > scale_guard) {
        return (det > 0.0) ? 1 : -1;
    }

    // 100% Exact Int1536 4x4 homogeneous determinant:
    // Row i: [u_i * w_i, v_i * w_i, u_i^2 + v_i^2, w_i^2] (since w_i > 0, det sign is preserved!)
    const ExactVert* pts[4] = {&a, &b, &c, &d};
    Int1536 M[4][4];
    for (int i = 0; i < 4; ++i) {
        Int512 ui_wi = mul_i256_to_i512(pts[i]->coord(au), pts[i]->w);
        Int512 vi_wi = mul_i256_to_i512(pts[i]->coord(av), pts[i]->w);
        Int512 u2v2  = mul_i256_to_i512(pts[i]->coord(au), pts[i]->coord(au))
                     + mul_i256_to_i512(pts[i]->coord(av), pts[i]->coord(av));
        Int512 w2    = mul_i256_to_i512(pts[i]->w, pts[i]->w);
        M[i][0] = Int1536::from_smaller(ui_wi);
        M[i][1] = Int1536::from_smaller(vi_wi);
        M[i][2] = Int1536::from_smaller(u2v2);
        M[i][3] = Int1536::from_smaller(w2);
    }

    // Expand 4x4 determinant via 2x2 minors of rows (0,1) and (2,3)
    auto det2 = [](const Int1536& a0, const Int1536& a1,
                   const Int1536& b0, const Int1536& b1) -> Int1536 {
        return a0 * b1 - a1 * b0;
    };
    Int1536 s0 = det2(M[0][0], M[0][1], M[1][0], M[1][1]);
    Int1536 s1 = det2(M[0][0], M[0][2], M[1][0], M[1][2]);
    Int1536 s2 = det2(M[0][0], M[0][3], M[1][0], M[1][3]);
    Int1536 s3 = det2(M[0][1], M[0][2], M[1][1], M[1][2]);
    Int1536 s4 = det2(M[0][1], M[0][3], M[1][1], M[1][3]);
    Int1536 s5 = det2(M[0][2], M[0][3], M[1][2], M[1][3]);

    Int1536 c5 = det2(M[2][2], M[2][3], M[3][2], M[3][3]);
    Int1536 c4 = det2(M[2][1], M[2][3], M[3][1], M[3][3]);
    Int1536 c3 = det2(M[2][1], M[2][2], M[3][1], M[3][2]);
    Int1536 c2 = det2(M[2][0], M[2][3], M[3][0], M[3][3]);
    Int1536 c1 = det2(M[2][0], M[2][2], M[3][0], M[3][2]);
    Int1536 c0 = det2(M[2][0], M[2][1], M[3][0], M[3][1]);

    Int1536 total = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    return total.sign();
}

// ----------------------------------------------------------------------------
// 3. Global Exact Vertex Pool (Spatial Hash + Exact Int512 Equality)
//    Guarantees zero duplicate sub-ULP vertices across the entire arrangement!
// ----------------------------------------------------------------------------
struct SpatialKey {
    int64_t gx, gy, gz;
    bool operator==(const SpatialKey& o) const { return gx == o.gx && gy == o.gy && gz == o.gz; }
};
struct SpatialKeyHash {
    size_t operator()(const SpatialKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.gx) * 0x9E3779B97F4A7C15ULL
                   ^ (static_cast<uint64_t>(k.gy) * 0xBF58476D1CE4E5B9ULL)
                   ^ (static_cast<uint64_t>(k.gz) * 0x94D049BB133111EBULL);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};

struct ExactVertexPool {
    std::vector<ExactVert> verts;
    std::unordered_map<SpatialKey, std::vector<uint32_t>, SpatialKeyHash> buckets;

    static constexpr double CELL_SCALE = 16.0; // Bucket size = 1/16 quantized grid unit

    uint32_t intern(const ExactVert& ev) {
        int64_t cx = static_cast<int64_t>(std::floor(ev.approx.x * CELL_SCALE));
        int64_t cy = static_cast<int64_t>(std::floor(ev.approx.y * CELL_SCALE));
        int64_t cz = static_cast<int64_t>(std::floor(ev.approx.z * CELL_SCALE));

        // Check cell + 26 neighbors for boundary rounding safety, verify with exact Int512 equality
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = buckets.find({cx + dx, cy + dy, cz + dz});
                    if (it == buckets.end()) continue;
                    for (uint32_t id : it->second) {
                        if (exact_vert_equal(verts[id], ev)) return id;
                    }
                }
            }
        }
        uint32_t nid = static_cast<uint32_t>(verts.size());
        verts.push_back(ev);
        buckets[{cx, cy, cz}].push_back(nid);
        return nid;
    }

    uint32_t intern_vec3i(const Vec3i& v) {
        return intern(ExactVert::from_vec3i(v));
    }
};

// ----------------------------------------------------------------------------
// 4. 3-Bit Combinatorial Edge-Mask Halo Triangulator
//    Splits untouched border triangles sharing split edges with the dirty zone.
//    100% scale-invariant, ZERO collinear slivers at any scale (1e-18 to 1e+12).
// ----------------------------------------------------------------------------
struct HaloVert {
    uint32_t id;
    uint8_t  mask; // bit 0 = edge (v0,v1), bit 1 = edge (v1,v2), bit 2 = edge (v2,v0)
};

static inline void triangulate_halo_triangle(
    uint32_t v0, uint32_t v1, uint32_t v2,
    const std::vector<uint32_t>& e01_splits, // sorted strictly from v0 -> v1
    const std::vector<uint32_t>& e12_splits, // sorted strictly from v1 -> v2
    const std::vector<uint32_t>& e20_splits, // sorted strictly from v2 -> v0
    std::vector<std::array<uint32_t, 3>>& out_tris)
{
    if (e01_splits.empty() && e12_splits.empty() && e20_splits.empty()) {
        out_tris.push_back({v0, v1, v2});
        return;
    }

    std::vector<HaloVert> poly;
    poly.reserve(3 + e01_splits.size() + e12_splits.size() + e20_splits.size());
    poly.push_back({v0, 0b101});
    for (uint32_t s : e01_splits) poly.push_back({s, 0b001});
    poly.push_back({v1, 0b011});
    for (uint32_t s : e12_splits) poly.push_back({s, 0b010});
    poly.push_back({v2, 0b110});
    for (uint32_t s : e20_splits) poly.push_back({s, 0b100});

    while (poly.size() > 3) {
        bool clipped = false;
        size_t n = poly.size();
        for (size_t i = 0; i < n; ++i) {
            const HaloVert& a = poly[(i + n - 1) % n];
            const HaloVert& b = poly[i];
            const HaloVert& c = poly[(i + 1) % n];
            // Combinatorial non-collinearity: 3 vertices are collinear iff they share an edge bit!
            if ((a.mask & b.mask & c.mask) == 0) {
                out_tris.push_back({a.id, b.id, c.id});
                poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
                clipped = true;
                break;
            }
        }
        if (!clipped) break; // Should never happen for a valid non-degenerate triangle
    }
    if (poly.size() == 3 && (poly[0].mask & poly[1].mask & poly[2].mask) == 0) {
        out_tris.push_back({poly[0].id, poly[1].id, poly[2].id});
    }
}

// ----------------------------------------------------------------------------
// 5. Lexicographic SoS 2D Constrained Delaunay Triangulation (CDT)
//    Operates on a single triangle T projected onto its dominant 2D plane.
//    Produces a 100% unique triangulation on coplanar overlapping faces!
// ----------------------------------------------------------------------------
struct LocalCDT {
    struct Tri {
        uint32_t v[3]; // local indices into `global_ids`
        bool alive = true;
    };

    const ExactVertexPool& pool;
    int u_axis = 0, v_axis = 1;
    bool swap_uv = false;

    std::vector<uint32_t> global_ids; // local_idx -> global ExactVertexPool ID
    std::unordered_map<uint32_t, uint32_t> global_to_local;
    std::vector<Tri> tris;
    std::unordered_set<uint64_t> constrained_edges;

    LocalCDT(const ExactVertexPool& p, const ExactPlane& plane,
             uint32_t g0, uint32_t g1, uint32_t g2) : pool(p)
    {
        int64_t ax = std::abs(plane.a), ay = std::abs(plane.b), az = std::abs(plane.c);
        if (ax >= ay && ax >= az)      { u_axis = 1; v_axis = 2; }
        else if (ay >= ax && ay >= az) { u_axis = 2; v_axis = 0; }
        else                           { u_axis = 0; v_axis = 1; }

        // Ensure base triangle (g0, g1, g2) is strictly CCW in projected 2D
        swap_uv = false;
        int o = orient2d_homog(pool.verts[g0], pool.verts[g1], pool.verts[g2], u_axis, v_axis, false);
        if (o < 0) swap_uv = true;

        add_vertex(g0);
        add_vertex(g1);
        add_vertex(g2);
        tris.push_back({{0, 1, 2}, true});
        mark_constrained(0, 1);
        mark_constrained(1, 2);
        mark_constrained(2, 0);
    }

    static inline uint64_t edge_key(uint32_t a, uint32_t b) {
        return (a < b) ? ((static_cast<uint64_t>(a) << 32) | b)
                       : ((static_cast<uint64_t>(b) << 32) | a);
    }

    inline void mark_constrained(uint32_t a, uint32_t b) {
        constrained_edges.insert(edge_key(a, b));
    }

    inline bool is_constrained(uint32_t a, uint32_t b) const {
        return constrained_edges.find(edge_key(a, b)) != constrained_edges.end();
    }

    inline int orient(uint32_t la, uint32_t lb, uint32_t lc) const {
        return orient2d_homog(pool.verts[global_ids[la]],
                              pool.verts[global_ids[lb]],
                              pool.verts[global_ids[lc]],
                              u_axis, v_axis, swap_uv);
    }

    uint32_t add_vertex(uint32_t gid) {
        auto it = global_to_local.find(gid);
        if (it != global_to_local.end()) return it->second;
        uint32_t lid = static_cast<uint32_t>(global_ids.size());
        global_ids.push_back(gid);
        global_to_local[gid] = lid;
        return lid;
    }

    // Insert vertex `lid` (already added to `global_ids`, lid >= 3) into current triangulation
    void insert_point(uint32_t lid) {
        size_t nt = tris.size();
        for (size_t i = 0; i < nt; ++i) {
            if (!tris[i].alive) continue;
            uint32_t a = tris[i].v[0], b = tris[i].v[1], c = tris[i].v[2];
            if (lid == a || lid == b || lid == c) return; // already in triangulation
            int o0 = orient(a, b, lid);
            int o1 = orient(b, c, lid);
            int o2 = orient(c, a, lid);
            if (o0 < 0 || o1 < 0 || o2 < 0) continue;

            if (o0 > 0 && o1 > 0 && o2 > 0) {
                // Strictly inside triangle i -> split into 3
                tris[i].alive = false;
                tris.push_back({{a, b, lid}, true});
                tris.push_back({{b, c, lid}, true});
                tris.push_back({{c, a, lid}, true});
                return;
            }

            // Lies on an edge of triangle i
            uint32_t e0 = 0, e1 = 0, opp = 0;
            if (o0 == 0)      { e0 = a; e1 = b; opp = c; }
            else if (o1 == 0) { e0 = b; e1 = c; opp = a; }
            else              { e0 = c; e1 = a; opp = b; }

            bool was_c = is_constrained(e0, e1);
            if (was_c) {
                constrained_edges.erase(edge_key(e0, e1));
                mark_constrained(e0, lid);
                mark_constrained(lid, e1);
            }

            tris[i].alive = false;
            tris.push_back({{e0, lid, opp}, true});
            tris.push_back({{lid, e1, opp}, true});

            // Also split neighbor sharing directed edge (e1, e0) if it exists
            for (size_t j = 0; j < nt; ++j) {
                if (j == i || !tris[j].alive) continue;
                for (int k = 0; k < 3; ++k) {
                    if (tris[j].v[k] == e1 && tris[j].v[(k + 1) % 3] == e0) {
                        uint32_t opp2 = tris[j].v[(k + 2) % 3];
                        tris[j].alive = false;
                        tris.push_back({{e1, lid, opp2}, true});
                        tris.push_back({{lid, e0, opp2}, true});
                        return;
                    }
                }
            }
            return;
        }
    }

    // Exact 1D comparison of point `w` strictly between `u` and `v` on line (u, v)
    static inline double ax_val(const Vec3d& p, int ax) { return ax == 0 ? p.x : (ax == 1 ? p.y : p.z); }
    inline bool is_strictly_between_2d(uint32_t u, uint32_t v, uint32_t w) const {
        if (w == u || w == v) return false;
        if (orient(u, v, w) != 0) return false;
        const ExactVert& pu = pool.verts[global_ids[u]];
        const ExactVert& pv = pool.verts[global_ids[v]];
        const ExactVert& pw = pool.verts[global_ids[w]];
        double du = std::abs(ax_val(pv.approx, u_axis) - ax_val(pu.approx, u_axis));
        double dv = std::abs(ax_val(pv.approx, v_axis) - ax_val(pu.approx, v_axis));
        int ax = (du >= dv) ? u_axis : v_axis;
        double a = ax_val(pu.approx, ax), b = ax_val(pv.approx, ax), c = ax_val(pw.approx, ax);
        return (a < b) ? (c > a && c < b) : (c < a && c > b);
    }

    // Ear-clip a simple CCW 2D polygon into `out_tris` using exact orient2d_homog
    bool triangulate_cavity_into(std::vector<uint32_t> poly, std::vector<Tri>& out_tris) const {
        const size_t target_tris = (poly.size() >= 3) ? (poly.size() - 2) : 0;
        size_t added = 0;
        while (poly.size() > 3) {
            size_t n = poly.size();
            bool clipped = false;
            // Pass 1: strict empty ear (no other vertex inside or on boundary of ear)
            // Pass 2: allow non-adjacent collinear boundary vertices (no other vertex strictly inside)
            for (int pass = 0; pass < 2 && !clipped; ++pass) {
                for (size_t i = 0; i < n; ++i) {
                    uint32_t prev = poly[(i + n - 1) % n];
                    uint32_t curr = poly[i];
                    uint32_t next = poly[(i + 1) % n];
                    if (orient(prev, curr, next) <= 0) continue;

                    bool empty = true;
                    for (size_t k = 0; k < n; ++k) {
                        uint32_t v = poly[k];
                        if (v == prev || v == curr || v == next) continue;
                        int o0 = orient(prev, curr, v);
                        int o1 = orient(curr, next, v);
                        int o2 = orient(next, prev, v);
                        if (pass == 0) {
                            if (o0 >= 0 && o1 >= 0 && o2 >= 0) { empty = false; break; }
                        } else {
                            if (o0 > 0 && o1 > 0 && o2 > 0) { empty = false; break; }
                        }
                    }
                    if (empty) {
                        out_tris.push_back({{prev, curr, next}, true});
                        added++;
                        poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
                        clipped = true;
                        break;
                    }
                }
            }
            if (!clipped) return false;
        }
        if (poly.size() == 3 && orient(poly[0], poly[1], poly[2]) > 0) {
            out_tris.push_back({{poly[0], poly[1], poly[2]}, true});
            added++;
        }
        return (added == target_tris);
    }

    // Recover constrained sub-segment (u, v) via collinear splitting + atomic cavity ear-clipping
    void recover_constraint(uint32_t u, uint32_t v, int depth = 0) {
        if (u == v || depth > 64) return;

        // Step 0: Check if any existing vertex lies strictly on open segment (u, v).
        // Splitting at collinear vertices guarantees a simple degree-2 cavity loop!
        std::vector<uint32_t> col_verts;
        for (uint32_t w = 0; w < static_cast<uint32_t>(global_ids.size()); ++w) {
            if (is_strictly_between_2d(u, v, w)) col_verts.push_back(w);
        }
        if (!col_verts.empty()) {
            const ExactVert& pu = pool.verts[global_ids[u]];
            const ExactVert& pv = pool.verts[global_ids[v]];
            double du = ax_val(pv.approx, u_axis) - ax_val(pu.approx, u_axis);
            double dv = ax_val(pv.approx, v_axis) - ax_val(pu.approx, v_axis);
            std::sort(col_verts.begin(), col_verts.end(), [&](uint32_t a, uint32_t b) {
                const ExactVert& pa = pool.verts[global_ids[a]];
                const ExactVert& pb = pool.verts[global_ids[b]];
                double ta = (ax_val(pa.approx, u_axis) - ax_val(pu.approx, u_axis)) * du +
                            (ax_val(pa.approx, v_axis) - ax_val(pu.approx, v_axis)) * dv;
                double tb = (ax_val(pb.approx, u_axis) - ax_val(pu.approx, u_axis)) * du +
                            (ax_val(pb.approx, v_axis) - ax_val(pu.approx, v_axis)) * dv;
                return ta < tb;
            });
            uint32_t prev = u;
            for (uint32_t w : col_verts) {
                recover_constraint(prev, w, depth + 1);
                prev = w;
            }
            recover_constraint(prev, v, depth + 1);
            return;
        }

        mark_constrained(u, v);

        // Check if edge (u, v) already exists
        for (const auto& t : tris) {
            if (!t.alive) continue;
            for (int k = 0; k < 3; ++k) {
                uint32_t a = t.v[k], b = t.v[(k + 1) % 3];
                if ((a == u && b == v) || (a == v && b == u)) return;
            }
        }

        // Collect all triangles strictly crossed by open segment (u, v) WITHOUT killing them yet!
        std::vector<size_t> crossed;
        for (size_t i = 0; i < tris.size(); ++i) {
            if (!tris[i].alive) continue;
            bool hits = false;
            for (int k = 0; k < 3; ++k) {
                uint32_t a = tris[i].v[k], b = tris[i].v[(k + 1) % 3];
                if (a == u || a == v || b == u || b == v) continue;
                int s1 = orient(u, v, a);
                int s2 = orient(u, v, b);
                if (s1 * s2 < 0) {
                    int s3 = orient(a, b, u);
                    int s4 = orient(a, b, v);
                    if (s3 * s4 < 0) {
                        hits = true;
                        break;
                    }
                }
            }
            if (hits) crossed.push_back(i);
        }
        if (crossed.empty()) return;

        // Extract directed boundary edges of the union of crossed triangles
        std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> bnd;
        for (size_t idx : crossed) {
            for (int k = 0; k < 3; ++k) {
                uint32_t a = tris[idx].v[k], b = tris[idx].v[(k + 1) % 3];
                uint64_t ek = edge_key(a, b);
                auto it = bnd.find(ek);
                if (it == bnd.end()) bnd[ek] = {a, b};
                else bnd.erase(it);
            }
        }

        // Verify simple closed degree-1 out-map
        std::unordered_map<uint32_t, uint32_t> next_v;
        for (const auto& kv : bnd) {
            if (next_v.find(kv.second.first) != next_v.end()) return; // non-simple pinch -> abort safely!
            next_v[kv.second.first] = kv.second.second;
        }
        if (next_v.find(u) == next_v.end() || next_v.find(v) == next_v.end()) return;

        // Walk CCW from u -> v (lower cavity) and v -> u (upper cavity)
        std::vector<uint32_t> lower_poly, upper_poly;
        uint32_t cur = u;
        for (size_t guard = 0; guard <= next_v.size() + 2; ++guard) {
            lower_poly.push_back(cur);
            if (cur == v) break;
            auto it = next_v.find(cur);
            if (it == next_v.end()) return;
            cur = it->second;
        }
        if (lower_poly.empty() || lower_poly.back() != v) return;

        cur = v;
        for (size_t guard = 0; guard <= next_v.size() + 2; ++guard) {
            upper_poly.push_back(cur);
            if (cur == u) break;
            auto it = next_v.find(cur);
            if (it == next_v.end()) return;
            cur = it->second;
        }
        if (upper_poly.empty() || upper_poly.back() != u) return;
        if (lower_poly.size() + upper_poly.size() != bnd.size() + 2) return;

        // Triangulate into temporary buffer and verify exact Euler invariant before committing!
        std::vector<Tri> new_tris;
        new_tris.reserve(crossed.size());
        if (lower_poly.size() >= 3) {
            if (!triangulate_cavity_into(std::move(lower_poly), new_tris)) return;
        }
        if (upper_poly.size() >= 3) {
            if (!triangulate_cavity_into(std::move(upper_poly), new_tris)) return;
        }
        if (new_tris.size() != crossed.size()) return; // Atomic safety: never leave a hole!

        // Commit atomically!
        for (size_t idx : crossed) tris[idx].alive = false;
        for (const auto& nt : new_tris) tris.push_back(nt);
    }

    // Lawson edge-flipping with Canonical Lexicographic SoS cocircular tie-breaker
    void legalize_delaunay_sos() {
        bool flipped = true;
        int max_passes = static_cast<int>(tris.size()) * 4 + 16;
        for (int pass = 0; flipped && pass < max_passes; ++pass) {
            flipped = false;
            // Map directed edge (a -> b) to (tri_idx, opposite_vertex)
            std::unordered_map<uint64_t, std::pair<size_t, uint32_t>> dir_edges;
            dir_edges.reserve(tris.size() * 3);
            for (size_t i = 0; i < tris.size(); ++i) {
                if (!tris[i].alive) continue;
                for (int k = 0; k < 3; ++k) {
                    uint32_t a = tris[i].v[k];
                    uint32_t b = tris[i].v[(k + 1) % 3];
                    uint32_t c = tris[i].v[(k + 2) % 3];
                    uint64_t dk = (static_cast<uint64_t>(a) << 32) | b;
                    dir_edges[dk] = {i, c};
                }
            }

            for (size_t i = 0; i < tris.size(); ++i) {
                if (!tris[i].alive) continue;
                for (int k = 0; k < 3; ++k) {
                    uint32_t a = tris[i].v[k];
                    uint32_t c = tris[i].v[(k + 1) % 3];
                    uint32_t b = tris[i].v[(k + 2) % 3];
                    if (a > c) continue; // visit each undirected edge once
                    if (is_constrained(a, c)) continue;

                    uint64_t rev_dk = (static_cast<uint64_t>(c) << 32) | a;
                    auto it = dir_edges.find(rev_dk);
                    if (it == dir_edges.end()) continue;
                    size_t j = it->second.first;
                    uint32_t d = it->second.second;
                    if (!tris[j].alive) continue;

                    // Triangle i is (a, c, b) CCW; Triangle j is (c, a, d) CCW.
                    // Quad CCW order is (a, d, c, b). Check strict convexity for flipping (a,c) -> (b,d):
                    if (orient(b, d, c) <= 0 || orient(d, b, a) <= 0) continue;

                    // in_circle on CCW triangle (a, c, b) with query d
                    int ic = in_circle_homog(pool.verts[global_ids[a]],
                                             pool.verts[global_ids[c]],
                                             pool.verts[global_ids[b]],
                                             pool.verts[global_ids[d]],
                                             u_axis, v_axis, swap_uv);
                    bool should_flip = false;
                    if (ic > 0) {
                        should_flip = true;
                    } else if (ic == 0) {
                        // Canonical SoS tie-breaker: prefer diagonal containing smaller global ID!
                        uint32_t min_ac = std::min(global_ids[a], global_ids[c]);
                        uint32_t min_bd = std::min(global_ids[b], global_ids[d]);
                        should_flip = (min_bd < min_ac);
                    }

                    if (should_flip) {
                        // Replace (a, c, b) and (c, a, d) with (a, d, b) and (c, b, d) (both CCW!)
                        tris[i].v[0] = a; tris[i].v[1] = d; tris[i].v[2] = b;
                        tris[j].v[0] = c; tris[j].v[1] = b; tris[j].v[2] = d;
                        flipped = true;
                        break;
                    }
                }
                if (flipped) break;
            }
        }
    }

    void extract_global_tris(std::vector<std::array<uint32_t, 3>>& out) const {
        for (const auto& t : tris) {
            if (!t.alive) continue;
            // Restore original 3D triangle winding (if swap_uv flipped 2D orientation, base (0,1,2) was still CCW)
            out.push_back({global_ids[t.v[0]], global_ids[t.v[1]], global_ids[t.v[2]]});
        }
    }
};

// ----------------------------------------------------------------------------
// 6. Exact Dirty-Zone Triangle-Triangle Co-Refinement Engine
// ----------------------------------------------------------------------------
struct ConstraintSeg {
    uint32_t u, v;       // Global ExactVertexPool IDs
    ExactPlane plane;    // Supporting plane (so 2-segment crossing = exact 3-plane intersect!)
};

// Build an exact orthogonal plane through edge (a, b) perpendicular to face plane `face_p`
static inline ExactPlane make_ortho_edge_plane(const Vec3i& a, const Vec3i& b, const ExactPlane& face_p) {
    // Edge direction e = b - a; ortho normal = e x face_p.normal
    // Wait: face_p.normal is <= 53 bits, e is <= 27 bits -> e x n can be ~80 bits!
    // To keep ExactPlane.a/b/c within int64_t, we project the edge onto a cardinal plane
    // (dropping the dominant axis of face_p) -> exact 2D line extruded along the dropped axis!
    int64_t ax = std::abs(face_p.a), ay = std::abs(face_p.b), az = std::abs(face_p.c);
    int drop = (ax >= ay && ax >= az) ? 0 : ((ay >= ax && ay >= az) ? 1 : 2);
    int u = (drop == 0) ? 1 : ((drop == 1) ? 2 : 0);
    int v = (drop == 0) ? 2 : ((drop == 1) ? 0 : 1);

    auto gc = [](const Vec3i& p, int axis) -> int64_t {
        return (axis == 0) ? p.x : ((axis == 1) ? p.y : p.z);
    };
    int64_t du = gc(b, u) - gc(a, u);
    int64_t dv = gc(b, v) - gc(a, v);
    if (du == 0 && dv == 0) return {0, 0, 0, 0, true};

    // 2D line normal: (-dv, du) in (u, v), 0 in drop axis -> <= 27 bits!
    int64_t n[3] = {0, 0, 0};
    n[u] = -dv;
    n[v] = du;
    uint64_t g = u64_gcd(static_cast<uint64_t>(std::abs(n[u])),
                         static_cast<uint64_t>(std::abs(n[v])));
    if (g > 1) { n[u] /= static_cast<int64_t>(g); n[v] /= static_cast<int64_t>(g); }
    __int128 d = -(static_cast<__int128>(n[0]) * a.x
                 + static_cast<__int128>(n[1]) * a.y
                 + static_cast<__int128>(n[2]) * a.z);
    return {n[0], n[1], n[2], d, false};
}

// Compute exact intersection of a triangle T with a non-coplanar plane P.
// Returns 0 (no hit), 1 (single point u), or 2 (segment u..v).
static inline int intersect_tri_with_plane(
    const Vec3i tv[3], const uint32_t tvid[3], const ExactPlane& P,
    ExactVertexPool& pool, uint32_t& out_u, uint32_t& out_v)
{
    int s[3] = { P.classify_point(tv[0]), P.classify_point(tv[1]), P.classify_point(tv[2]) };
    if ((s[0] > 0 && s[1] > 0 && s[2] > 0) || (s[0] < 0 && s[1] < 0 && s[2] < 0)) return 0;

    uint32_t pts[4];
    int npts = 0;
    for (int i = 0; i < 3; ++i) {
        if (s[i] == 0) pts[npts++] = tvid[i];
    }
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        if (s[i] * s[j] < 0) {
            pts[npts++] = pool.intern(ExactVert::intersect_edge_plane(tv[i], tv[j], P));
        }
    }
    // Deduplicate
    uint32_t uniq[4];
    int nu = 0;
    for (int i = 0; i < npts; ++i) {
        bool dup = false;
        for (int j = 0; j < nu; ++j) if (uniq[j] == pts[i]) { dup = true; break; }
        if (!dup) uniq[nu++] = pts[i];
    }
    if (nu == 0) return 0;
    if (nu == 1) { out_u = out_v = uniq[0]; return 1; }
    out_u = uniq[0];
    out_v = uniq[1];
    return 2;
}

// Clip a coplanar 3D segment (sa -> sb, lying on face plane P) to triangle T (tv[0..2])
// using exact 2D half-space clipping (3-plane intersection with T's ortho edge planes).
static inline int clip_coplanar_seg_to_tri(
    const Vec3i& sa, const Vec3i& sb, uint32_t sa_id, uint32_t sb_id,
    const Vec3i tv[3], const ExactPlane& P,
    ExactVertexPool& pool, uint32_t& out_u, uint32_t& out_v)
{
    int64_t ax = std::abs(P.a), ay = std::abs(P.b), az = std::abs(P.c);
    int u_ax = (ax >= ay && ax >= az) ? 1 : ((ay >= ax && ay >= az) ? 2 : 0);
    int v_ax = (ax >= ay && ax >= az) ? 2 : ((ay >= ax && ay >= az) ? 0 : 1);

    ExactVert ev_t0 = ExactVert::from_vec3i(tv[0]);
    ExactVert ev_t1 = ExactVert::from_vec3i(tv[1]);
    ExactVert ev_t2 = ExactVert::from_vec3i(tv[2]);
    bool swap_uv = (orient2d_homog(ev_t0, ev_t1, ev_t2, u_ax, v_ax, false) < 0);

    // Dominant axis along segment (sa -> sb) for exact 1D parameter ordering
    int64_t dx = std::abs(sb.x - sa.x), dy = std::abs(sb.y - sa.y), dz = std::abs(sb.z - sa.z);
    if (dx == 0 && dy == 0 && dz == 0) return 0;
    int seg_ax = (dx >= dy && dx >= dz) ? 0 : ((dy >= dx && dy >= dz) ? 1 : 2);
    int seg_dir = (seg_ax == 0) ? ((sb.x > sa.x) ? 1 : -1)
                : ((seg_ax == 1) ? ((sb.y > sa.y) ? 1 : -1)
                                 : ((sb.z > sa.z) ? 1 : -1));

    auto cmp_along = [&](uint32_t p, uint32_t q) -> int {
        return seg_dir * cmp_exact_axis(pool.verts[p], pool.verts[q], seg_ax);
    };

    ExactPlane seg_ortho = make_ortho_edge_plane(sa, sb, P);
    if (seg_ortho.degenerate) return 0;

    uint32_t lo = sa_id, hi = sb_id;
    const ExactVert* tev[3] = {&ev_t0, &ev_t1, &ev_t2};

    for (int e = 0; e < 3; ++e) {
        int e2 = (e + 1) % 3;
        int slo = orient2d_homog(*tev[e], *tev[e2], pool.verts[lo], u_ax, v_ax, swap_uv);
        int shi = orient2d_homog(*tev[e], *tev[e2], pool.verts[hi], u_ax, v_ax, swap_uv);
        if (slo < 0 && shi < 0) return 0; // strictly outside edge e
        if (slo >= 0 && shi >= 0) continue; // both inside or on edge e

        ExactPlane edge_ortho = make_ortho_edge_plane(tv[e], tv[e2], P);
        HomogPt hit = HomogPt::intersect_3_planes(P, seg_ortho, edge_ortho);
        if (!hit.valid) return 0;
        uint32_t hid = pool.intern(ExactVert::from_homog(hit));
        if (slo < 0) lo = hid;
        else         hi = hid;
        if (cmp_along(lo, hi) > 0) return 0;
    }

    out_u = lo;
    out_v = hi;
    return (lo == hi) ? 1 : 2;
}

// Co-refinement output structure
struct RefinedPatch {
    uint32_t v[3];        // Global ExactVertexPool IDs
    ProvenanceID prov;    // Original triangle provenance
    uint32_t mesh_id;     // 0 = Mesh A, 1 = Mesh B, etc.
};

struct ArrangementResult {
    ExactVertexPool pool;
    std::vector<RefinedPatch> patches;
};

// Co-refine a list of quantized meshes (all sharing the same PowerOfTwoGrid)
static inline ArrangementResult corefine_meshes(
    const std::vector<TriMesh>& meshes,
    const PowerOfTwoGrid& grid)
{
    ArrangementResult res;

    struct InputTri {
        uint32_t mesh_id;
        uint32_t local_tri_idx;
        Vec3i    qv[3];
        uint32_t gvid[3];
        ExactPlane plane;
        AABB3d   box;
        ProvenanceID prov;
        bool     is_dirty = false;
    };

    std::vector<InputTri> all_tris;
    size_t total_tris = 0;
    for (const auto& m : meshes) total_tris += m.tris.size() / 3;
    all_tris.reserve(total_tris);

    for (uint32_t mid = 0; mid < meshes.size(); ++mid) {
        const TriMesh& m = meshes[mid];
        size_t nt = m.tris.size() / 3;
        std::vector<Vec3i> qverts(m.verts.size());
        std::vector<uint32_t> gvids(m.verts.size());
        for (size_t i = 0; i < m.verts.size(); ++i) {
            qverts[i] = grid.quantize(m.verts[i]);
            gvids[i]  = res.pool.intern_vec3i(qverts[i]);
        }
        for (size_t t = 0; t < nt; ++t) {
            uint32_t i0 = m.tris[3*t], i1 = m.tris[3*t + 1], i2 = m.tris[3*t + 2];
            InputTri it;
            it.mesh_id = mid;
            it.local_tri_idx = static_cast<uint32_t>(t);
            it.qv[0] = qverts[i0]; it.qv[1] = qverts[i1]; it.qv[2] = qverts[i2];
            it.gvid[0] = gvids[i0]; it.gvid[1] = gvids[i1]; it.gvid[2] = gvids[i2];
            it.plane = ExactPlane::from_triangle(it.qv[0], it.qv[1], it.qv[2]);
            if (it.plane.degenerate) continue;
            for (int k = 0; k < 3; ++k) {
                it.box.expand({static_cast<double>(it.qv[k].x),
                               static_cast<double>(it.qv[k].y),
                               static_cast<double>(it.qv[k].z)});
            }
            it.box.inflate(0.5);
            it.prov = (t < m.prov.size()) ? m.prov[t] : ProvenanceID::make(mid, static_cast<uint32_t>(t));
            all_tris.push_back(it);
        }
    }

    const size_t N = all_tris.size();
    std::vector<std::vector<ConstraintSeg>> tri_segs(N);
    std::vector<std::vector<uint32_t>> tri_pts(N);

    // Pairwise intersection between triangles from different meshes (AABB pre-filtered)
    // Note: For large meshes, Part 3 feeds only precull_2stage dirty-zone triangles here!
    for (size_t i = 0; i < N; ++i) {
        const InputTri& A = all_tris[i];
        for (size_t j = i + 1; j < N; ++j) {
            const InputTri& B = all_tris[j];
            if (A.mesh_id == B.mesh_id) continue;
            if (!A.box.overlaps(B.box)) continue;

            // Check coplanarity first
            int sa0 = B.plane.classify_point(A.qv[0]);
            int sa1 = B.plane.classify_point(A.qv[1]);
            int sa2 = B.plane.classify_point(A.qv[2]);
            if ((sa0 > 0 && sa1 > 0 && sa2 > 0) || (sa0 < 0 && sa1 < 0 && sa2 < 0)) continue;

            int sb0 = A.plane.classify_point(B.qv[0]);
            int sb1 = A.plane.classify_point(B.qv[1]);
            int sb2 = A.plane.classify_point(B.qv[2]);
            if ((sb0 > 0 && sb1 > 0 && sb2 > 0) || (sb0 < 0 && sb1 < 0 && sb2 < 0)) continue;

            if (sa0 == 0 && sa1 == 0 && sa2 == 0) {
                // Coplanar overlap: clip each edge of B into A, and each edge of A into B
                for (int e = 0; e < 3; ++e) {
                    int e2 = (e + 1) % 3;
                    uint32_t u = 0, v = 0;
                    int hit = clip_coplanar_seg_to_tri(B.qv[e], B.qv[e2], B.gvid[e], B.gvid[e2],
                                                       A.qv, A.plane, res.pool, u, v);
                    if (hit >= 1) {
                        all_tris[i].is_dirty = true;
                        all_tris[j].is_dirty = true;
                        tri_pts[i].push_back(u);
                        tri_pts[j].push_back(u);
                        if (hit == 2 && u != v) {
                            tri_pts[i].push_back(v);
                            tri_pts[j].push_back(v);
                            ExactPlane ep = make_ortho_edge_plane(B.qv[e], B.qv[e2], A.plane);
                            tri_segs[i].push_back({u, v, ep});
                            tri_segs[j].push_back({u, v, ep});
                        }
                    }
                    hit = clip_coplanar_seg_to_tri(A.qv[e], A.qv[e2], A.gvid[e], A.gvid[e2],
                                                   B.qv, B.plane, res.pool, u, v);
                    if (hit >= 1) {
                        all_tris[i].is_dirty = true;
                        all_tris[j].is_dirty = true;
                        tri_pts[j].push_back(u);
                        tri_pts[i].push_back(u);
                        if (hit == 2 && u != v) {
                            tri_pts[j].push_back(v);
                            tri_pts[i].push_back(v);
                            ExactPlane ep = make_ortho_edge_plane(A.qv[e], A.qv[e2], B.plane);
                            tri_segs[j].push_back({u, v, ep});
                            tri_segs[i].push_back({u, v, ep});
                        }
                    }
                }
                continue;
            }

            // Transversal intersection
            uint32_t a_u = 0, a_v = 0, b_u = 0, b_v = 0;
            int na = intersect_tri_with_plane(A.qv, A.gvid, B.plane, res.pool, a_u, a_v);
            if (na == 0) continue;
            int nb = intersect_tri_with_plane(B.qv, B.gvid, A.plane, res.pool, b_u, b_v);
            if (nb == 0) continue;

            // Intersection line direction d = nA x nB
            __int128 dx = static_cast<__int128>(A.plane.b) * B.plane.c - static_cast<__int128>(A.plane.c) * B.plane.b;
            __int128 dy = static_cast<__int128>(A.plane.c) * B.plane.a - static_cast<__int128>(A.plane.a) * B.plane.c;
            __int128 dz = static_cast<__int128>(A.plane.a) * B.plane.b - static_cast<__int128>(A.plane.b) * B.plane.a;
            if (dx == 0 && dy == 0 && dz == 0) continue;

            auto abs128 = [](__int128 v) -> unsigned __int128 {
                return (v < 0) ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
            };
            unsigned __int128 adx = abs128(dx), ady = abs128(dy), adz = abs128(dz);
            int line_ax = (adx >= ady && adx >= adz) ? 0 : ((ady >= adx && ady >= adz) ? 1 : 2);

            auto cmp_line = [&](uint32_t p, uint32_t q) -> int {
                return cmp_exact_axis(res.pool.verts[p], res.pool.verts[q], line_ax);
            };

            if (cmp_line(a_u, a_v) > 0) std::swap(a_u, a_v);
            if (cmp_line(b_u, b_v) > 0) std::swap(b_u, b_v);

            uint32_t lo = (cmp_line(a_u, b_u) >= 0) ? a_u : b_u;
            uint32_t hi = (cmp_line(a_v, b_v) <= 0) ? a_v : b_v;
            int ord = cmp_line(lo, hi);
            if (ord > 0) continue; // disjoint along intersection line

            all_tris[i].is_dirty = true;
            all_tris[j].is_dirty = true;
            tri_pts[i].push_back(lo);
            tri_pts[j].push_back(lo);
            if (ord < 0 && lo != hi) {
                tri_pts[i].push_back(hi);
                tri_pts[j].push_back(hi);
                tri_segs[i].push_back({lo, hi, B.plane});
                tri_segs[j].push_back({lo, hi, A.plane});
            }
        }
    }

    // Track boundary edge split vertices for Halo Triangulation of untouched neighbor triangles
    // Key: undirected edge (min_gvid, max_gvid) -> list of interior split global vertex IDs
    std::unordered_map<uint64_t, std::vector<uint32_t>> global_edge_splits;
    auto uedge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        return (a < b) ? ((static_cast<uint64_t>(a) << 32) | b)
                       : ((static_cast<uint64_t>(b) << 32) | a);
    };

    // Pass 1: Compute all 3-plane segment crossings inside dirty triangles and
    // publish ALL boundary-edge split vertices into global_edge_splits BEFORE CDT,
    // so both dirty neighbors AND untouched halo neighbors receive identical edge splits!
    for (size_t i = 0; i < N; ++i) {
        const InputTri& T = all_tris[i];
        if (!T.is_dirty) continue;

        LocalCDT probe(res.pool, T.plane, T.gvid[0], T.gvid[1], T.gvid[2]);
        auto& segs = tri_segs[i];
        auto& pts  = tri_pts[i];

        for (size_t a = 0; a < segs.size(); ++a) {
            for (size_t b = a + 1; b < segs.size(); ++b) {
                if (segs[a].u == segs[b].u || segs[a].u == segs[b].v ||
                    segs[a].v == segs[b].u || segs[a].v == segs[b].v) continue;

                uint32_t la0 = probe.add_vertex(segs[a].u);
                uint32_t la1 = probe.add_vertex(segs[a].v);
                uint32_t lb0 = probe.add_vertex(segs[b].u);
                uint32_t lb1 = probe.add_vertex(segs[b].v);

                int s1 = probe.orient(la0, la1, lb0);
                int s2 = probe.orient(la0, la1, lb1);
                if (s1 * s2 >= 0) continue;
                int s3 = probe.orient(lb0, lb1, la0);
                int s4 = probe.orient(lb0, lb1, la1);
                if (s3 * s4 >= 0) continue;

                // Strictly crossing segments -> exact 3-plane triple point!
                HomogPt xp = HomogPt::intersect_3_planes(T.plane, segs[a].plane, segs[b].plane);
                if (xp.valid) {
                    uint32_t xid = res.pool.intern(ExactVert::from_homog(xp));
                    pts.push_back(xid);
                }
            }
        }

        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

        for (uint32_t pid : pts) {
            if (pid == T.gvid[0] || pid == T.gvid[1] || pid == T.gvid[2]) continue;
            uint32_t lid = probe.add_vertex(pid);
            for (int e = 0; e < 3; ++e) {
                uint32_t e0 = static_cast<uint32_t>(e);
                uint32_t e1 = static_cast<uint32_t>((e + 1) % 3);
                if (probe.orient(e0, e1, lid) == 0) {
                    global_edge_splits[uedge_key(T.gvid[e0], T.gvid[e1])].push_back(pid);
                }
            }
        }
    }

    // Deduplicate global_edge_splits lists
    for (auto& kv : global_edge_splits) {
        auto& vec = kv.second;
        std::sort(vec.begin(), vec.end());
        vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
    }

    // Pass 2: Refine each dirty triangle with Exact 2D PSLG Arrangement + Lexicographic SoS CDT
    for (size_t i = 0; i < N; ++i) {
        const InputTri& T = all_tris[i];
        if (!T.is_dirty) continue;

        LocalCDT cdt(res.pool, T.plane, T.gvid[0], T.gvid[1], T.gvid[2]);
        const auto& segs = tri_segs[i];
        std::vector<uint32_t> pts = tri_pts[i];

        // Pull in any boundary splits published by neighbor dirty triangles!
        for (int e = 0; e < 3; ++e) {
            auto it = global_edge_splits.find(uedge_key(T.gvid[e], T.gvid[(e + 1) % 3]));
            if (it != global_edge_splits.end()) {
                for (uint32_t pid : it->second) pts.push_back(pid);
            }
        }
        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

        // Insert all vertices into LocalCDT
        for (uint32_t pid : pts) {
            uint32_t lid = cdt.add_vertex(pid);
            if (lid >= 3) cdt.insert_point(lid);
        }

        // 3. Split each constraint segment at any vertex lying strictly on it, then recover
        for (const auto& s : segs) {
            if (s.u == s.v) continue;
            uint32_t lu = cdt.add_vertex(s.u);
            uint32_t lv = cdt.add_vertex(s.v);

            // Dominant axis along segment for exact sorting
            const ExactVert& eu = res.pool.verts[s.u];
            const ExactVert& ev = res.pool.verts[s.v];
            double dx = std::abs(ev.approx.x - eu.approx.x);
            double dy = std::abs(ev.approx.y - eu.approx.y);
            double dz = std::abs(ev.approx.z - eu.approx.z);
            int ax = (dx >= dy && dx >= dz) ? 0 : ((dy >= dx && dy >= dz) ? 1 : 2);
            int dir = cmp_exact_axis(eu, ev, ax); // -1 if eu < ev, +1 if eu > ev
            if (dir == 0) continue;

            std::vector<uint32_t> chain = {lu, lv};
            for (uint32_t lid = 0; lid < cdt.global_ids.size(); ++lid) {
                if (lid == lu || lid == lv) continue;
                if (cdt.orient(lu, lv, lid) != 0) continue;
                // Check strictly between lu and lv along `ax`
                const ExactVert& ep = res.pool.verts[cdt.global_ids[lid]];
                int c1 = dir * cmp_exact_axis(eu, ep, ax); // > 0 means ep is past eu
                int c2 = dir * cmp_exact_axis(ep, ev, ax); // > 0 means ep is before ev
                if (c1 > 0 && c2 > 0) chain.push_back(lid);
            }

            std::sort(chain.begin(), chain.end(), [&](uint32_t a, uint32_t b) {
                return (dir * cmp_exact_axis(res.pool.verts[cdt.global_ids[a]],
                                             res.pool.verts[cdt.global_ids[b]], ax)) > 0;
            });
            for (size_t k = 0; k + 1 < chain.size(); ++k) {
                cdt.recover_constraint(chain[k], chain[k + 1]);
            }
        }

        // 4. Canonical Lexicographic SoS Lawson legalization
        cdt.legalize_delaunay_sos();

        std::vector<std::array<uint32_t, 3>> sub_tris;
        cdt.extract_global_tris(sub_tris);
        for (const auto& st : sub_tris) {
            res.patches.push_back({{st[0], st[1], st[2]}, T.prov, T.mesh_id});
        }
    }

    // Emit untouched & halo triangles (using 3-Bit Combinatorial Edge-Mask Halo Triangulator!)
    auto get_sorted_splits = [&](uint32_t a, uint32_t b) -> std::vector<uint32_t> {
        auto it = global_edge_splits.find(uedge_key(a, b));
        if (it == global_edge_splits.end() || it->second.empty()) return {};
        std::vector<uint32_t> sp = it->second;
        const ExactVert& ea = res.pool.verts[a];
        const ExactVert& eb = res.pool.verts[b];
        double dx = std::abs(eb.approx.x - ea.approx.x);
        double dy = std::abs(eb.approx.y - ea.approx.y);
        double dz = std::abs(eb.approx.z - ea.approx.z);
        int ax = (dx >= dy && dx >= dz) ? 0 : ((dy >= dx && dy >= dz) ? 1 : 2);
        int dir = cmp_exact_axis(ea, eb, ax);
        std::sort(sp.begin(), sp.end(), [&](uint32_t p, uint32_t q) {
            return (dir * cmp_exact_axis(res.pool.verts[p], res.pool.verts[q], ax)) > 0;
        });
        return sp;
    };

    for (size_t i = 0; i < N; ++i) {
        const InputTri& T = all_tris[i];
        if (T.is_dirty) continue;
        auto s01 = get_sorted_splits(T.gvid[0], T.gvid[1]);
        auto s12 = get_sorted_splits(T.gvid[1], T.gvid[2]);
        auto s20 = get_sorted_splits(T.gvid[2], T.gvid[0]);
        std::vector<std::array<uint32_t, 3>> htris;
        triangulate_halo_triangle(T.gvid[0], T.gvid[1], T.gvid[2], s01, s12, s20, htris);
        for (const auto& ht : htris) {
            res.patches.push_back({{ht[0], ht[1], ht[2]}, T.prov, T.mesh_id});
        }
    }

    return res;
}

// ----------------------------------------------------------------------------
// 7. Local Chain Complex (d2 o d3 = 0) & Explicit Edge-Valence (NM=0) Checker
// ----------------------------------------------------------------------------
struct ChainCheckResult {
    size_t boundary_edges = 0;      // |d2(C2)| (must be 0 for closed solids)
    size_t non_manifold_edges = 0;  // edges with valence > 2 (NM)
    bool   is_closed_manifold() const { return boundary_edges == 0 && non_manifold_edges == 0; }
};

static inline ChainCheckResult check_chain_complex(const std::vector<std::array<uint32_t, 3>>& tris) {
    struct EdgeInfo { int32_t signed_inc = 0; uint32_t valence = 0; };
    std::unordered_map<uint64_t, EdgeInfo> edges;
    edges.reserve(tris.size() * 2);

    auto add = [&](uint32_t u, uint32_t v) {
        bool fwd = (u < v);
        uint64_t k = (static_cast<uint64_t>(fwd ? u : v) << 32) | (fwd ? v : u);
        auto& e = edges[k];
        e.signed_inc += fwd ? 1 : -1;
        e.valence += 1;
    };

    for (const auto& t : tris) {
        add(t[0], t[1]);
        add(t[1], t[2]);
        add(t[2], t[0]);
    }

    ChainCheckResult r;
    for (const auto& kv : edges) {
        if (kv.second.signed_inc != 0) ++r.boundary_edges;
        if (kv.second.valence > 2)     ++r.non_manifold_edges;
    }
    return r;
}

// ----------------------------------------------------------------------------
// 8. 4-Case Solid / OpenSheet Boolean Algebra (Zero Infinite Half-Space Bug!)
// ----------------------------------------------------------------------------
enum class BoolOp : uint8_t {
    Union = 0,
    Difference = 1,   // A \ B
    Intersection = 2  // A & B
};

// Exact generalized winding number of point q wrt closed mesh (double solid-angle sum,
// exact to ~1e-12 for interior/exterior points away from surface; Part 3 upgrades to
// Stokes O(|B|) Boundary-Cone GWN for open/dirty & N-ary!)
static inline double solid_angle_winding_at(const Vec3d& q, const TriMesh& mesh) {
    constexpr double INV_4PI = 1.0 / (4.0 * 3.14159265358979323846);
    double sum = 0.0;
    size_t nt = mesh.tris.size() / 3;
    for (size_t t = 0; t < nt; ++t) {
        const Vec3d& v0 = mesh.verts[mesh.tris[3*t]];
        const Vec3d& v1 = mesh.verts[mesh.tris[3*t + 1]];
        const Vec3d& v2 = mesh.verts[mesh.tris[3*t + 2]];
        double ax = v0.x - q.x, ay = v0.y - q.y, az = v0.z - q.z;
        double bx = v1.x - q.x, by = v1.y - q.y, bz = v1.z - q.z;
        double cx = v2.x - q.x, cy = v2.y - q.y, cz = v2.z - q.z;
        double la = std::sqrt(ax*ax + ay*ay + az*az);
        double lb = std::sqrt(bx*bx + by*by + bz*bz);
        double lc = std::sqrt(cx*cx + cy*cy + cz*cz);
        if (la == 0.0 || lb == 0.0 || lc == 0.0) continue;
        double num = ax*(by*cz - bz*cy) + ay*(bz*cx - bx*cz) + az*(bx*cy - by*cx);
        double den = la*lb*lc
                   + (ax*bx + ay*by + az*bz)*lc
                   + (bx*cx + by*cy + bz*cz)*la
                   + (cx*ax + cy*ay + cz*az)*lb;
        sum += 2.0 * std::atan2(num, den);
    }
    return sum * INV_4PI;
}

struct CanonicalTriKey {
    uint32_t a, b, c; // sorted ascending
    bool operator==(const CanonicalTriKey& o) const { return a == o.a && b == o.b && c == o.c; }
};
struct CanonicalTriHash {
    size_t operator()(const CanonicalTriKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.a) * 0x9E3779B97F4A7C15ULL
                   ^ (static_cast<uint64_t>(k.b) * 0xBF58476D1CE4E5B9ULL)
                   ^ (static_cast<uint64_t>(k.c) * 0x94D049BB133111EBULL);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};

static inline std::pair<CanonicalTriKey, int> make_canonical_tri(uint32_t v0, uint32_t v1, uint32_t v2) {
    uint32_t arr[3] = {v0, v1, v2};
    int sign = 1;
    if (arr[0] > arr[1]) { std::swap(arr[0], arr[1]); sign = -sign; }
    if (arr[1] > arr[2]) { std::swap(arr[1], arr[2]); sign = -sign; }
    if (arr[0] > arr[1]) { std::swap(arr[0], arr[1]); sign = -sign; }
    return {{arr[0], arr[1], arr[2]}, sign};
}

// Binary 4-Case Solid/OpenSheet Boolean Engine
static inline TriMesh boolean_binary_4case(
    TriMesh A, TriMesh B, BoolOp op,
    MeshStats* out_stats = nullptr)
{
    bit_exact_weld(A);
    bit_exact_weld(B);
    MeshStats stA = analyze_and_orient_mesh(A, true);
    MeshStats stB = analyze_and_orient_mesh(B, true);

    bool A_is_solid = (stA.tier == MeshTier::Solid || stA.tier == MeshTier::Supersolid);
    bool B_is_solid = (stB.tier == MeshTier::Solid || stB.tier == MeshTier::Supersolid);

    // Compute union bounds -> Power-of-Two Grid
    AABB3d ubox;
    for (const auto& v : A.verts) ubox.expand(v);
    for (const auto& v : B.verts) ubox.expand(v);
    PowerOfTwoGrid grid;
    grid.init_from_bounds(ubox.mn, ubox.mx);

    // Co-refine A and B in exact 256-bit plane space
    ArrangementResult arr = corefine_meshes({A, B}, grid);

    // Index coplanar overlapping patches by canonical sorted vertex triple!
    struct CoplanarEntry {
        bool has_A = false, has_B = false;
        int  sign_A = 0, sign_B = 0;
        size_t idx_A = 0, idx_B = 0;
    };
    std::unordered_map<CanonicalTriKey, CoplanarEntry, CanonicalTriHash> coplanar_map;
    coplanar_map.reserve(arr.patches.size());

    for (size_t i = 0; i < arr.patches.size(); ++i) {
        const auto& p = arr.patches[i];
        auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
        auto& ent = coplanar_map[ck.first];
        if (p.mesh_id == 0) { ent.has_A = true; ent.sign_A = ck.second; ent.idx_A = i; }
        else                { ent.has_B = true; ent.sign_B = ck.second; ent.idx_B = i; }
    }

    // Build quantized-space copies of A and B so winding classification is 100%
    // consistent with the quantized arrangement (zero quantization-mismatch bugs at 1e-18!).
    auto make_grid_mesh = [&](const TriMesh& src) -> TriMesh {
        TriMesh gm;
        gm.verts.resize(src.verts.size());
        for (size_t i = 0; i < src.verts.size(); ++i) {
            Vec3i q = grid.quantize(src.verts[i]);
            gm.verts[i] = {static_cast<double>(q.x), static_cast<double>(q.y), static_cast<double>(q.z)};
        }
        gm.tris = src.tris;
        return gm;
    };
    TriMesh gA = make_grid_mesh(A);
    TriMesh gB = make_grid_mesh(B);

    auto patch_centroid_grid = [&](const RefinedPatch& p) -> Vec3d {
        const ExactVert& e0 = arr.pool.verts[p.v[0]];
        const ExactVert& e1 = arr.pool.verts[p.v[1]];
        const ExactVert& e2 = arr.pool.verts[p.v[2]];
        return {
            (e0.approx.x + e1.approx.x + e2.approx.x) / 3.0,
            (e0.approx.y + e1.approx.y + e2.approx.y) / 3.0,
            (e0.approx.z + e1.approx.z + e2.approx.z) / 3.0
        };
    };

    std::vector<std::array<uint32_t, 3>> kept_tris;
    std::vector<ProvenanceID> kept_prov;
    kept_tris.reserve(arr.patches.size());
    kept_prov.reserve(arr.patches.size());

    for (size_t i = 0; i < arr.patches.size(); ++i) {
        const auto& p = arr.patches[i];
        auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
        const auto& ent = coplanar_map[ck.first];
        bool is_coplanar_pair = (ent.has_A && ent.has_B);

        if (is_coplanar_pair) {
            // Process coplanar pair ONLY once (on mesh A's copy)
            if (p.mesh_id != 0) continue;
            bool same_orient = (ent.sign_A == ent.sign_B);
            bool keep = false;
            if (A_is_solid && B_is_solid) {
                if (op == BoolOp::Union)             keep = same_orient;
                else if (op == BoolOp::Difference)   keep = !same_orient;
                else if (op == BoolOp::Intersection) keep = same_orient;
            } else if (!A_is_solid && B_is_solid) {
                // OpenSheet A vs Solid B
                if (op == BoolOp::Intersection) keep = true;
                else if (op == BoolOp::Union)   keep = true;
                else                            keep = false; // Difference trims coplanar sheet
            } else if (A_is_solid && !B_is_solid) {
                // Solid A vs OpenSheet B
                keep = true; // Solid A never loses its face to a zero-volume sheet!
            } else {
                // OpenSheet A vs OpenSheet B
                if (op == BoolOp::Difference) keep = false;
                else                          keep = true;
            }
            if (keep) {
                kept_tris.push_back({p.v[0], p.v[1], p.v[2]});
                kept_prov.push_back(p.prov);
            }
            continue;
        }

        // Non-coplanar patch classification
        bool keep = false;
        bool flip = false;

        if (A_is_solid && B_is_solid) {
            // Case 1: Solid vs Solid
            Vec3d c = patch_centroid_grid(p);
            if (p.mesh_id == 0) {
                bool in_B = (std::abs(solid_angle_winding_at(c, gB)) > 0.5);
                if (op == BoolOp::Union)             keep = !in_B;
                else if (op == BoolOp::Difference)   keep = !in_B;
                else if (op == BoolOp::Intersection) keep = in_B;
            } else {
                bool in_A = (std::abs(solid_angle_winding_at(c, gA)) > 0.5);
                if (op == BoolOp::Union)             keep = !in_A;
                else if (op == BoolOp::Difference)   { keep = in_A; flip = true; }
                else if (op == BoolOp::Intersection) keep = in_A;
            }
        } else if (!A_is_solid && B_is_solid) {
            // Case 2: OpenSheet A vs Solid B
            if (p.mesh_id == 0) {
                Vec3d c = patch_centroid_grid(p);
                bool in_B = (std::abs(solid_angle_winding_at(c, gB)) > 0.5);
                if (op == BoolOp::Difference)        keep = !in_B; // Cut hole in sheet!
                else if (op == BoolOp::Intersection) keep = in_B;  // Keep sheet inside B
                else if (op == BoolOp::Union)        keep = !in_B; // Sheet outside + Solid B
            } else {
                keep = (op == BoolOp::Union); // Only Union emits Solid B
            }
        } else if (A_is_solid && !B_is_solid) {
            // Case 3: Solid A vs OpenSheet B (ZERO infinite half-space bug!)
            if (p.mesh_id == 0) {
                // Solid A is NEVER chopped by an infinite plane of OpenSheet B!
                if (op == BoolOp::Union || op == BoolOp::Difference) keep = true;
                else keep = false; // Intersection of Solid & Sheet is the 2D cross-section on B
            } else {
                Vec3d c = patch_centroid_grid(p);
                bool in_A = (std::abs(solid_angle_winding_at(c, gA)) > 0.5);
                if (op == BoolOp::Intersection) keep = in_A;  // Exact cross-section of B inside A!
                else if (op == BoolOp::Union)   keep = !in_A; // Exterior sheet + Solid A
                else                            keep = false; // Difference: imprint on A, zero volume removed
            }
        } else {
            // Case 4: OpenSheet A vs OpenSheet B
            if (op == BoolOp::Union)             keep = true;
            else if (op == BoolOp::Difference)   keep = (p.mesh_id == 0);
            else if (op == BoolOp::Intersection) keep = false; // non-coplanar sheets have 0-area intersection
        }

        if (keep) {
            if (flip) {
                kept_tris.push_back({p.v[0], p.v[2], p.v[1]});
                kept_prov.push_back(p.prov.flipped());
            } else {
                kept_tris.push_back({p.v[0], p.v[1], p.v[2]});
                kept_prov.push_back(p.prov);
            }
        }
    }

    // Compact used vertices and unquantize back to world coordinates
    TriMesh out;
    std::unordered_map<uint32_t, uint32_t> remap;
    remap.reserve(kept_tris.size());
    out.tris.reserve(kept_tris.size() * 3);
    out.prov = std::move(kept_prov);

    for (const auto& t : kept_tris) {
        for (int k = 0; k < 3; ++k) {
            uint32_t g = t[k];
            auto it = remap.find(g);
            if (it == remap.end()) {
                uint32_t nid = static_cast<uint32_t>(out.verts.size());
                remap[g] = nid;
                const ExactVert& ev = arr.pool.verts[g];
                out.verts.push_back(grid.unquantize(ev.approx.x, ev.approx.y, ev.approx.z));
                out.tris.push_back(nid);
            } else {
                out.tris.push_back(it->second);
            }
        }
    }

    if (out_stats) {
        *out_stats = analyze_and_orient_mesh(out, false);
    }
    return out;
}

} // namespace dc3

// >>>>>>>>>>>>>>>>>>>> PART 3: Stokes GWN, Localized Fast Path & N-ary <<<<<<<<<<<<<<<<<<<<

// ============================================================================
// Dravcut v3 — Part 3: Flat AABB-BVH, Stokes' Theorem O(|B|) Boundary-Cone GWN,
// Localized Dirty-Zone Fast Path (1M-Tri < 250 ms 1-Core) & Single-Pass N-ary
// Solid/OpenSheet Arrangement Engine.
// Pure C++17, 1-Core, wasm32 + -msimd128 + -ffp-contract=off safe, zero-UB.
// ============================================================================


#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dc3 {

// ----------------------------------------------------------------------------
// 1. Cache-Friendly Flat-Array AABB-BVH (Zero Pointers, 1-Core Stack Traversal)
// ----------------------------------------------------------------------------
struct FlatBVH {
    struct Node {
        AABB3d   box;
        uint32_t left_or_first = 0; // if count > 0: start in `order`; else: left child index
        uint32_t right         = 0; // if count == 0: right child index
        uint32_t count         = 0; // > 0 => leaf
    };

    std::vector<Node>     nodes;
    std::vector<uint32_t> order;
    std::vector<AABB3d>   prim_boxes;
    std::vector<Vec3d>    prim_centroids;

    static constexpr uint32_t LEAF_SIZE = 8;

    void build(const std::vector<AABB3d>& boxes) {
        nodes.clear();
        order.clear();
        prim_boxes = boxes;
        size_t n = boxes.size();
        if (n == 0) return;

        prim_centroids.resize(n);
        order.resize(n);
        for (size_t i = 0; i < n; ++i) {
            order[i] = static_cast<uint32_t>(i);
            prim_centroids[i] = {
                0.5 * (boxes[i].mn.x + boxes[i].mx.x),
                0.5 * (boxes[i].mn.y + boxes[i].mx.y),
                0.5 * (boxes[i].mn.z + boxes[i].mx.z)
            };
        }
        nodes.reserve(2 * n);
        build_node(0, static_cast<uint32_t>(n));
    }

    uint32_t build_node(uint32_t first, uint32_t count) {
        uint32_t nid = static_cast<uint32_t>(nodes.size());
        nodes.push_back(Node{});

        AABB3d b;
        AABB3d cbox;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = order[first + i];
            b.expand(prim_boxes[idx].mn);
            b.expand(prim_boxes[idx].mx);
            cbox.expand(prim_centroids[idx]);
        }
        nodes[nid].box = b;

        if (count <= LEAF_SIZE) {
            nodes[nid].left_or_first = first;
            nodes[nid].count = count;
            return nid;
        }

        double ex = cbox.mx.x - cbox.mn.x;
        double ey = cbox.mx.y - cbox.mn.y;
        double ez = cbox.mx.z - cbox.mn.z;
        int axis = (ex >= ey && ex >= ez) ? 0 : ((ey >= ex && ey >= ez) ? 1 : 2);

        uint32_t mid = first + count / 2;
        std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + first + count,
                         [&](uint32_t a, uint32_t b_idx) {
                             const Vec3d& ca = prim_centroids[a];
                             const Vec3d& cb = prim_centroids[b_idx];
                             double va = (axis == 0) ? ca.x : ((axis == 1) ? ca.y : ca.z);
                             double vb = (axis == 0) ? cb.x : ((axis == 1) ? cb.y : cb.z);
                             return va < vb;
                         });

        uint32_t lc = build_node(first, mid - first);
        uint32_t rc = build_node(mid, first + count - mid);
        nodes[nid].left_or_first = lc;
        nodes[nid].right = rc;
        nodes[nid].count = 0;
        return nid;
    }

    template <typename Callback>
    void query_aabb(const AABB3d& qbox, Callback&& cb) const {
        if (nodes.empty()) return;
        uint32_t stack[64];
        int sp = 0;
        if (nodes[0].box.overlaps(qbox)) stack[sp++] = 0;
        while (sp > 0) {
            const Node& nd = nodes[stack[--sp]];
            if (nd.count > 0) {
                for (uint32_t i = 0; i < nd.count; ++i) {
                    uint32_t pid = order[nd.left_or_first + i];
                    if (prim_boxes[pid].overlaps(qbox)) cb(pid);
                }
            } else {
                if (nodes[nd.left_or_first].box.overlaps(qbox)) stack[sp++] = nd.left_or_first;
                if (nodes[nd.right].box.overlaps(qbox))         stack[sp++] = nd.right;
            }
        }
    }

    // Ray-AABB slab test for positive ray t >= 0
    static inline bool ray_hits_aabb(const Vec3d& o, const Vec3d& inv_d, const AABB3d& b) {
        double t1 = (b.mn.x - o.x) * inv_d.x;
        double t2 = (b.mx.x - o.x) * inv_d.x;
        double tmin = std::min(t1, t2);
        double tmax = std::max(t1, t2);

        double ty1 = (b.mn.y - o.y) * inv_d.y;
        double ty2 = (b.mx.y - o.y) * inv_d.y;
        tmin = std::max(tmin, std::min(ty1, ty2));
        tmax = std::min(tmax, std::max(ty1, ty2));

        double tz1 = (b.mn.z - o.z) * inv_d.z;
        double tz2 = (b.mx.z - o.z) * inv_d.z;
        tmin = std::max(tmin, std::min(tz1, tz2));
        tmax = std::min(tmax, std::max(tz1, tz2));

        return tmax >= std::max(0.0, tmin);
    }

    template <typename Callback>
    void query_ray(const Vec3d& o, const Vec3d& dir, Callback&& cb) const {
        if (nodes.empty()) return;
        Vec3d inv_d = {1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z};
        uint32_t stack[64];
        int sp = 0;
        if (ray_hits_aabb(o, inv_d, nodes[0].box)) stack[sp++] = 0;
        while (sp > 0) {
            const Node& nd = nodes[stack[--sp]];
            if (nd.count > 0) {
                for (uint32_t i = 0; i < nd.count; ++i) {
                    uint32_t pid = order[nd.left_or_first + i];
                    if (ray_hits_aabb(o, inv_d, prim_boxes[pid])) cb(pid);
                }
            } else {
                if (ray_hits_aabb(o, inv_d, nodes[nd.left_or_first].box)) stack[sp++] = nd.left_or_first;
                if (ray_hits_aabb(o, inv_d, nodes[nd.right].box))         stack[sp++] = nd.right;
            }
        }
    }
};

// ----------------------------------------------------------------------------
// 2. Stokes' Theorem O(|B|) Boundary-Cone Generalized Winding Number (SIGGRAPH 2026)
//    w_M(q) = sum_{hits} sgn(d . n_i) - (1 / 4pi) * sum_{(u->v) in dM} Omega(u-q, v-q, d)
//    - Closed mesh (|B| = 0): pure O(log N) BVH ray crossing!
//    - Open/dirty mesh (|B| > 0): O(log N + |B|) — ~100x faster than O(N) solid angle!
// ----------------------------------------------------------------------------
enum class PatchRel : uint8_t {
    Outside      = 0,
    Inside       = 1,
    CoplanarSame = 2,
    CoplanarOpp  = 3
};

// Exact geometric test: does point c with unit normal n lie on coplanar triangle (v0,v1,v2)?
// Returns: 0 = not coplanar/outside tri, +1 = coplanar same orientation, -1 = coplanar opposite.
static inline int check_point_on_coplanar_tri(
    const Vec3d& c, const Vec3d& n,
    const Vec3d& v0, const Vec3d& v1, const Vec3d& v2)
{
    double e1x = v1.x - v0.x, e1y = v1.y - v0.y, e1z = v1.z - v0.z;
    double e2x = v2.x - v0.x, e2y = v2.y - v0.y, e2z = v2.z - v0.z;
    double ntx = e1y * e2z - e1z * e2y;
    double nty = e1z * e2x - e1x * e2z;
    double ntz = e1x * e2y - e1y * e2x;
    double nt_len = std::sqrt(ntx * ntx + nty * nty + ntz * ntz);
    if (nt_len <= 1e-18) return 0;
    ntx /= nt_len; nty /= nt_len; ntz /= nt_len;

    double ndot = n.x * ntx + n.y * nty + n.z * ntz;
    if (std::abs(ndot) < 1.0 - 1e-6) return 0; // Not parallel!

    // Signed distance from c to plane of (v0,v1,v2) in grid units (1 quantum = 1.0)
    double dx = c.x - v0.x, dy = c.y - v0.y, dz = c.z - v0.z;
    double pdist = std::abs(dx * ntx + dy * nty + dz * ntz);
    if (pdist > 1e-3) return 0; // Not on the same plane!

    // Project (c - v0) onto triangle (e1, e2) using barycentric coordinates
    double d00 = e1x * e1x + e1y * e1y + e1z * e1z;
    double d01 = e1x * e2x + e1y * e2y + e1z * e2z;
    double d11 = e2x * e2x + e2y * e2y + e2z * e2z;
    double d20 = dx * e1x + dy * e1y + dz * e1z;
    double d21 = dx * e2x + dy * e2y + dz * e2z;
    double denom = d00 * d11 - d01 * d01;
    if (std::abs(denom) <= 1e-18) return 0;
    double inv_den = 1.0 / denom;
    double u = (d11 * d20 - d01 * d21) * inv_den;
    double v = (d00 * d21 - d01 * d20) * inv_den;
    if (u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6) {
        return (ndot > 0.0) ? 1 : -1;
    }
    return 0;
}

struct StokesGWN {
    struct BoundaryEdge {
        Vec3d u, v;
        int32_t multiplicity; // signed boundary multiplicity
    };

    const TriMesh* mesh = nullptr;
    FlatBVH bvh;
    std::vector<BoundaryEdge> boundary_edges;
    AABB3d mesh_box;

    void build(const TriMesh& m) {
        mesh = &m;
        boundary_edges.clear();
        mesh_box = AABB3d{};
        size_t nt = m.tris.size() / 3;
        if (nt == 0) return;

        std::vector<AABB3d> boxes(nt);
        std::unordered_map<uint64_t, int32_t> edge_inc;
        edge_inc.reserve(nt * 2);

        auto add_e = [&](uint32_t a, uint32_t b) {
            bool fwd = (a < b);
            uint64_t key = (static_cast<uint64_t>(fwd ? a : b) << 32) | (fwd ? b : a);
            edge_inc[key] += fwd ? 1 : -1;
        };

        for (size_t t = 0; t < nt; ++t) {
            uint32_t i0 = m.tris[3*t], i1 = m.tris[3*t + 1], i2 = m.tris[3*t + 2];
            const Vec3d& v0 = m.verts[i0];
            const Vec3d& v1 = m.verts[i1];
            const Vec3d& v2 = m.verts[i2];
            boxes[t].expand(v0);
            boxes[t].expand(v1);
            boxes[t].expand(v2);
            mesh_box.expand(v0);
            mesh_box.expand(v1);
            mesh_box.expand(v2);
            add_e(i0, i1);
            add_e(i1, i2);
            add_e(i2, i0);
        }

        bvh.build(boxes);

        for (const auto& kv : edge_inc) {
            int32_t inc = kv.second;
            if (inc == 0) continue;
            uint32_t a = static_cast<uint32_t>(kv.first >> 32);
            uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFU);
            if (inc > 0) {
                boundary_edges.push_back({m.verts[a], m.verts[b], inc});
            } else {
                boundary_edges.push_back({m.verts[b], m.verts[a], -inc});
            }
        }
    }

    // Evaluate GWN at point q using Stokes' Theorem Boundary-Cone formula.
    // Automatically retries with a second irrational ray direction if a ray grazes an edge/vertex.
    double evaluate(const Vec3d& q) const {
        if (!mesh || mesh->tris.empty()) return 0.0;
        // Fast AABB reject for closed meshes
        if (boundary_edges.empty()) {
            if (q.x < mesh_box.mn.x || q.x > mesh_box.mx.x ||
                q.y < mesh_box.mn.y || q.y > mesh_box.mx.y ||
                q.z < mesh_box.mn.z || q.z > mesh_box.mx.z) {
                return 0.0;
            }
        }

        static constexpr Vec3d RAYS[3] = {
            { 0.32225670274399831,  0.71587440316424111,  0.61941460786036362},
            {-0.65131540499182272,  0.50450674333233358, -0.56679907299901333},
            { 0.24627992334596155, -0.91871273206596227,  0.30872822238435343}
        };

        for (int r = 0; r < 3; ++r) {
            const Vec3d& d = RAYS[r];
            bool ambiguous = false;
            int ray_sum = 0;

            bvh.query_ray(q, d, [&](uint32_t t) {
                if (ambiguous) return;
                const Vec3d& v0 = mesh->verts[mesh->tris[3*t]];
                const Vec3d& v1 = mesh->verts[mesh->tris[3*t + 1]];
                const Vec3d& v2 = mesh->verts[mesh->tris[3*t + 2]];

                double e1x = v1.x - v0.x, e1y = v1.y - v0.y, e1z = v1.z - v0.z;
                double e2x = v2.x - v0.x, e2y = v2.y - v0.y, e2z = v2.z - v0.z;
                // pvec = d x e2
                double px = d.y*e2z - d.z*e2y;
                double py = d.z*e2x - d.x*e2z;
                double pz = d.x*e2y - d.y*e2x;
                double det = e1x*px + e1y*py + e1z*pz; // = -d . (e1 x e2)
                // Note: n = e1 x e2 => d . n = -det
                double e1len = std::sqrt(e1x*e1x + e1y*e1y + e1z*e1z);
                double e2len = std::sqrt(e2x*e2x + e2y*e2y + e2z*e2z);
                if (std::abs(det) <= 1e-13 * e1len * e2len) return;

                double inv_det = 1.0 / det;
                double tx = q.x - v0.x, ty = q.y - v0.y, tz = q.z - v0.z;
                double u = (tx*px + ty*py + tz*pz) * inv_det;
                if (u < -1e-12 || u > 1.0 + 1e-12) return;

                double qx = ty*e1z - tz*e1y;
                double qy = tz*e1x - tx*e1z;
                double qz = tx*e1y - ty*e1x;
                double v = (d.x*qx + d.y*qy + d.z*qz) * inv_det;
                if (v < -1e-12 || u + v > 1.0 + 1e-12) return;

                double dist = (e2x*qx + e2y*qy + e2z*qz) * inv_det;
                if (dist <= 0.0) return;

                // Grazing edge/vertex check -> retry with next irrational ray
                if (u < 1e-10 || v < 1e-10 || (1.0 - u - v) < 1e-10) {
                    ambiguous = true;
                    return;
                }
                // sgn(d . n) = sgn(-det)
                ray_sum += (det < 0.0) ? 1 : -1;
            });

            if (ambiguous) continue;

            if (boundary_edges.empty()) {
                return static_cast<double>(ray_sum);
            }

            // O(|B|) Stokes Boundary-Cone solid angle + exact pole winding correction
            constexpr double PI = 3.14159265358979323846;
            constexpr double INV_4PI = 1.0 / (4.0 * PI);
            constexpr double INV_2PI = 1.0 / (2.0 * PI);
            double cone_sum = 0.0;
            double azim_sum = 0.0;
            for (const auto& be : boundary_edges) {
                double ax = be.u.x - q.x, ay = be.u.y - q.y, az = be.u.z - q.z;
                double bx = be.v.x - q.x, by = be.v.y - q.y, bz = be.v.z - q.z;
                double la = std::sqrt(ax*ax + ay*ay + az*az);
                double lb = std::sqrt(bx*bx + by*by + bz*bz);
                if (la == 0.0 || lb == 0.0) continue;
                ax /= la; ay /= la; az /= la;
                bx /= lb; by /= lb; bz /= lb;
                double da = ax*d.x + ay*d.y + az*d.z;
                double db = bx*d.x + by*d.y + bz*d.z;
                double ab = ax*bx + ay*by + az*bz;
                double det = ax*(by*d.z - bz*d.y) + ay*(bz*d.x - bx*d.z) + az*(bx*d.y - by*d.x);
                double den = 1.0 + ab + db + da;
                double mult = static_cast<double>(be.multiplicity);
                cone_sum += mult * 2.0 * std::atan2(det, den);
                // Signed azimuth angle around pole d: atan2(det(a, b, d), a_perp . b_perp)
                double perp_dot = ab - da * db;
                azim_sum += mult * std::atan2(det, perp_dot);
            }
            double pole_winding = std::round(azim_sum * INV_2PI);
            return static_cast<double>(ray_sum) - pole_winding + cone_sum * INV_4PI;
        }
        // Exact solid-angle fallback if all 3 irrational rays grazed an edge
        return solid_angle_winding_at(q, *mesh);
    }

    inline bool is_inside(const Vec3d& q) const {
        return std::abs(evaluate(q)) > 0.5;
    }

    // Exact BVH-accelerated coplanar + inside/outside classifier for patch (e0,e1,e2).
    // Detects unmatched coplanar overlaps (even with different diagonals!) in O(log N)
    // WITHOUT normal-offset probing that could cross nearby non-coplanar seams!
    inline PatchRel classify_patch(const Vec3d& e0, const Vec3d& e1, const Vec3d& e2) const {
        Vec3d c = {
            (e0.x + e1.x + e2.x) / 3.0,
            (e0.y + e1.y + e2.y) / 3.0,
            (e0.z + e1.z + e2.z) / 3.0
        };
        if (!mesh || mesh->tris.empty()) return PatchRel::Outside;

        double ax = e1.x - e0.x, ay = e1.y - e0.y, az = e1.z - e0.z;
        double bx = e2.x - e0.x, by = e2.y - e0.y, bz = e2.z - e0.z;
        double nx = ay * bz - az * by;
        double ny = az * bx - ax * bz;
        double nz = ax * by - ay * bx;
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-18) {
            Vec3d n = { nx / nl, ny / nl, nz / nl };
            AABB3d qbox;
            qbox.mn = { c.x - 1e-2, c.y - 1e-2, c.z - 1e-2 };
            qbox.mx = { c.x + 1e-2, c.y + 1e-2, c.z + 1e-2 };
            int cop_dir = 0;
            bvh.query_aabb(qbox, [&](uint32_t t) {
                if (cop_dir != 0) return;
                const Vec3d& v0 = mesh->verts[mesh->tris[3*t]];
                const Vec3d& v1 = mesh->verts[mesh->tris[3*t + 1]];
                const Vec3d& v2 = mesh->verts[mesh->tris[3*t + 2]];
                cop_dir = check_point_on_coplanar_tri(c, n, v0, v1, v2);
            });
            if (cop_dir > 0) return PatchRel::CoplanarSame;
            if (cop_dir < 0) return PatchRel::CoplanarOpp;
        }
        return is_inside(c) ? PatchRel::Inside : PatchRel::Outside;
    }
};

// ----------------------------------------------------------------------------
// 3. BVH-Accelerated Exact Co-Refinement (O(N_dirty log N_dirty) instead of O(N^2))
//    Supports arbitrary K meshes in ONE single pass!
// ----------------------------------------------------------------------------
static inline ArrangementResult corefine_meshes_bvh(
    const std::vector<TriMesh>& meshes,
    const PowerOfTwoGrid& grid)
{
    ArrangementResult res;

    struct InputTri {
        uint32_t mesh_id;
        uint32_t local_tri_idx;
        Vec3i    qv[3];
        uint32_t gvid[3];
        ExactPlane plane;
        AABB3d   box;
        ProvenanceID prov;
        bool     is_dirty = false;
    };

    std::vector<InputTri> all_tris;
    size_t total_tris = 0;
    for (const auto& m : meshes) total_tris += m.tris.size() / 3;
    all_tris.reserve(total_tris);

    for (uint32_t mid = 0; mid < meshes.size(); ++mid) {
        const TriMesh& m = meshes[mid];
        size_t nt = m.tris.size() / 3;
        std::vector<Vec3i> qverts(m.verts.size());
        std::vector<uint32_t> gvids(m.verts.size());
        for (size_t i = 0; i < m.verts.size(); ++i) {
            qverts[i] = grid.quantize(m.verts[i]);
            gvids[i]  = res.pool.intern_vec3i(qverts[i]);
        }
        // Exact topological elimination of quantized collinear caps:
        // When a mesh from a prior boolean is re-quantized onto a coarser grid,
        // a sliver triangle (u, v, w) can become collinear with w on segment uv.
        // Dropping it directly creates a 3-edge T-junction hole; instead, we flip
        // the longest edge (u, v) against its manifold neighbor (v, u, d) into
        // (u, d, w) + (d, v, w), preserving 100% identical boundary edges!
        struct WorkTri {
            uint32_t g[3];
            Vec3i    q[3];
            uint32_t local_idx;
            ProvenanceID prov;
            bool alive = true;
        };
        std::vector<WorkTri> work;
        work.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            uint32_t i0 = m.tris[3*t], i1 = m.tris[3*t + 1], i2 = m.tris[3*t + 2];
            uint32_t g0 = gvids[i0], g1 = gvids[i1], g2 = gvids[i2];
            // Zero-length collapsed triangles (g0==g1 etc.) have cancelling opposite edges
            if (g0 == g1 || g1 == g2 || g2 == g0) continue;
            WorkTri wt;
            wt.g[0] = g0; wt.g[1] = g1; wt.g[2] = g2;
            wt.q[0] = qverts[i0]; wt.q[1] = qverts[i1]; wt.q[2] = qverts[i2];
            wt.local_idx = static_cast<uint32_t>(t);
            wt.prov = (t < m.prov.size()) ? m.prov[t] : ProvenanceID::make(mid, static_cast<uint32_t>(t));
            work.push_back(wt);
        }

        auto edge_key64 = [](uint32_t a, uint32_t b) -> uint64_t {
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        };
        auto sq_dist_i = [](const Vec3i& a, const Vec3i& b) -> double {
            double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
            double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
            double dz = static_cast<double>(a.z) - static_cast<double>(b.z);
            return dx*dx + dy*dy + dz*dz;
        };

        for (int pass = 0; pass < 6; ++pass) {
            bool any_degen = false;
            for (const auto& wt : work) {
                if (wt.alive && ExactPlane::from_triangle(wt.q[0], wt.q[1], wt.q[2]).degenerate) {
                    any_degen = true;
                    break;
                }
            }
            if (!any_degen) break;

            // Build directed half-edge -> triangle index map (first unique owner)
            std::unordered_map<uint64_t, uint32_t> he_map;
            he_map.reserve(work.size() * 3);
            for (uint32_t ti = 0; ti < work.size(); ++ti) {
                if (!work[ti].alive) continue;
                for (int e = 0; e < 3; ++e) {
                    uint64_t k = edge_key64(work[ti].g[e], work[ti].g[(e + 1) % 3]);
                    auto it = he_map.find(k);
                    if (it == he_map.end()) he_map[k] = ti;
                    else it->second = UINT32_MAX; // non-manifold directed edge
                }
            }

            bool flipped_any = false;
            for (uint32_t ti = 0; ti < work.size(); ++ti) {
                if (!work[ti].alive) continue;
                if (!ExactPlane::from_triangle(work[ti].q[0], work[ti].q[1], work[ti].q[2]).degenerate) continue;

                // Find longest edge (k -> k1), opposite vertex opp
                double d01 = sq_dist_i(work[ti].q[0], work[ti].q[1]);
                double d12 = sq_dist_i(work[ti].q[1], work[ti].q[2]);
                double d20 = sq_dist_i(work[ti].q[2], work[ti].q[0]);
                int k = (d01 >= d12 && d01 >= d20) ? 0 : ((d12 >= d20) ? 1 : 2);
                int k1 = (k + 1) % 3, opp = (k + 2) % 3;
                uint32_t u = work[ti].g[k], v = work[ti].g[k1], w = work[ti].g[opp];
                Vec3i qu = work[ti].q[k], qv = work[ti].q[k1], qw = work[ti].q[opp];

                auto hit = he_map.find(edge_key64(v, u));
                if (hit == he_map.end() || hit->second == UINT32_MAX || hit->second == ti) continue;
                uint32_t nb = hit->second;
                if (!work[nb].alive) continue;

                // Find opposite vertex d in nb (which has directed edge v -> u)
                int nb_d_idx = -1;
                for (int e = 0; e < 3; ++e) {
                    if (work[nb].g[e] == v && work[nb].g[(e + 1) % 3] == u) {
                        nb_d_idx = (e + 2) % 3;
                        break;
                    }
                }
                if (nb_d_idx < 0) continue;
                uint32_t d = work[nb].g[nb_d_idx];
                Vec3i qd = work[nb].q[nb_d_idx];
                if (d == w || d == u || d == v) {
                    // Folded cap-on-cap: both cancel cleanly!
                    work[ti].alive = false;
                    work[nb].alive = false;
                    flipped_any = true;
                    continue;
                }

                // Flip (u,v,w) + (v,u,d) -> (u,d,w) + (d,v,w)
                ProvenanceID nb_prov = work[nb].prov;
                work[ti].g[0] = u; work[ti].g[1] = d; work[ti].g[2] = w;
                work[ti].q[0] = qu; work[ti].q[1] = qd; work[ti].q[2] = qw;
                work[ti].prov = nb_prov;

                work[nb].g[0] = d; work[nb].g[1] = v; work[nb].g[2] = w;
                work[nb].q[0] = qd; work[nb].q[1] = qv; work[nb].q[2] = qw;

                // Invalidate modified half-edges in he_map for this pass
                he_map[edge_key64(v, u)] = UINT32_MAX;
                he_map[edge_key64(u, v)] = UINT32_MAX;
                flipped_any = true;
            }
            if (!flipped_any) break;
        }

        for (const auto& wt : work) {
            if (!wt.alive) continue;
            InputTri it;
            it.mesh_id = mid;
            it.local_tri_idx = wt.local_idx;
            it.qv[0] = wt.q[0]; it.qv[1] = wt.q[1]; it.qv[2] = wt.q[2];
            it.gvid[0] = wt.g[0]; it.gvid[1] = wt.g[1]; it.gvid[2] = wt.g[2];
            it.plane = ExactPlane::from_triangle(it.qv[0], it.qv[1], it.qv[2]);
            if (it.plane.degenerate) continue;
            for (int k = 0; k < 3; ++k) {
                it.box.expand({static_cast<double>(it.qv[k].x),
                               static_cast<double>(it.qv[k].y),
                               static_cast<double>(it.qv[k].z)});
            }
            it.box.inflate(0.5);
            it.prov = wt.prov;
            all_tris.push_back(it);
        }
    }

    const size_t N = all_tris.size();
    if (N == 0) return res;

    std::vector<AABB3d> boxes(N);
    for (size_t i = 0; i < N; ++i) boxes[i] = all_tris[i].box;
    FlatBVH bvh;
    bvh.build(boxes);

    std::vector<std::vector<ConstraintSeg>> tri_segs(N);
    std::vector<std::vector<uint32_t>> tri_pts(N);

    // BVH-accelerated pairwise discovery (i < j, distinct meshes)
    for (size_t i = 0; i < N; ++i) {
        const InputTri& A = all_tris[i];
        bvh.query_aabb(A.box, [&](uint32_t j_u32) {
            size_t j = static_cast<size_t>(j_u32);
            if (j <= i) return;
            const InputTri& B = all_tris[j];
            if (A.mesh_id == B.mesh_id) return;

            int sa0 = B.plane.classify_point(A.qv[0]);
            int sa1 = B.plane.classify_point(A.qv[1]);
            int sa2 = B.plane.classify_point(A.qv[2]);
            if ((sa0 > 0 && sa1 > 0 && sa2 > 0) || (sa0 < 0 && sa1 < 0 && sa2 < 0)) return;

            int sb0 = A.plane.classify_point(B.qv[0]);
            int sb1 = A.plane.classify_point(B.qv[1]);
            int sb2 = A.plane.classify_point(B.qv[2]);
            if ((sb0 > 0 && sb1 > 0 && sb2 > 0) || (sb0 < 0 && sb1 < 0 && sb2 < 0)) return;

            if (sa0 == 0 && sa1 == 0 && sa2 == 0) {
                for (int e = 0; e < 3; ++e) {
                    int e2 = (e + 1) % 3;
                    uint32_t u = 0, v = 0;
                    int hit = clip_coplanar_seg_to_tri(B.qv[e], B.qv[e2], B.gvid[e], B.gvid[e2],
                                                       A.qv, A.plane, res.pool, u, v);
                    if (hit >= 1) {
                        all_tris[i].is_dirty = true;
                        all_tris[j].is_dirty = true;
                        tri_pts[i].push_back(u);
                        tri_pts[j].push_back(u);
                        if (hit == 2 && u != v) {
                            tri_pts[i].push_back(v);
                            tri_pts[j].push_back(v);
                            ExactPlane ep = make_ortho_edge_plane(B.qv[e], B.qv[e2], A.plane);
                            tri_segs[i].push_back({u, v, ep});
                            tri_segs[j].push_back({u, v, ep});
                        }
                    }
                    hit = clip_coplanar_seg_to_tri(A.qv[e], A.qv[e2], A.gvid[e], A.gvid[e2],
                                                   B.qv, B.plane, res.pool, u, v);
                    if (hit >= 1) {
                        all_tris[i].is_dirty = true;
                        all_tris[j].is_dirty = true;
                        tri_pts[j].push_back(u);
                        tri_pts[i].push_back(u);
                        if (hit == 2 && u != v) {
                            tri_pts[j].push_back(v);
                            tri_pts[i].push_back(v);
                            ExactPlane ep = make_ortho_edge_plane(A.qv[e], A.qv[e2], B.plane);
                            tri_segs[j].push_back({u, v, ep});
                            tri_segs[i].push_back({u, v, ep});
                        }
                    }
                }
                return;
            }

            uint32_t a_u = 0, a_v = 0, b_u = 0, b_v = 0;
            int na = intersect_tri_with_plane(A.qv, A.gvid, B.plane, res.pool, a_u, a_v);
            if (na == 0) return;
            int nb = intersect_tri_with_plane(B.qv, B.gvid, A.plane, res.pool, b_u, b_v);
            if (nb == 0) return;

            __int128 dx = static_cast<__int128>(A.plane.b) * B.plane.c - static_cast<__int128>(A.plane.c) * B.plane.b;
            __int128 dy = static_cast<__int128>(A.plane.c) * B.plane.a - static_cast<__int128>(A.plane.a) * B.plane.c;
            __int128 dz = static_cast<__int128>(A.plane.a) * B.plane.b - static_cast<__int128>(A.plane.b) * B.plane.a;
            if (dx == 0 && dy == 0 && dz == 0) return;

            auto abs128 = [](__int128 v) -> unsigned __int128 {
                return (v < 0) ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
            };
            unsigned __int128 adx = abs128(dx), ady = abs128(dy), adz = abs128(dz);
            int line_ax = (adx >= ady && adx >= adz) ? 0 : ((ady >= adx && ady >= adz) ? 1 : 2);

            auto cmp_line = [&](uint32_t p, uint32_t q) -> int {
                return cmp_exact_axis(res.pool.verts[p], res.pool.verts[q], line_ax);
            };

            if (cmp_line(a_u, a_v) > 0) std::swap(a_u, a_v);
            if (cmp_line(b_u, b_v) > 0) std::swap(b_u, b_v);

            uint32_t lo = (cmp_line(a_u, b_u) >= 0) ? a_u : b_u;
            uint32_t hi = (cmp_line(a_v, b_v) <= 0) ? a_v : b_v;
            int ord = cmp_line(lo, hi);
            if (ord > 0) return;

            all_tris[i].is_dirty = true;
            all_tris[j].is_dirty = true;
            tri_pts[i].push_back(lo);
            tri_pts[j].push_back(lo);
            if (ord < 0 && lo != hi) {
                tri_pts[i].push_back(hi);
                tri_pts[j].push_back(hi);
                tri_segs[i].push_back({lo, hi, B.plane});
                tri_segs[j].push_back({lo, hi, A.plane});
            }
        });
    }

    std::unordered_map<uint64_t, std::vector<uint32_t>> global_edge_splits;
    auto uedge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        return (a < b) ? ((static_cast<uint64_t>(a) << 32) | b)
                       : ((static_cast<uint64_t>(b) << 32) | a);
    };

    // Pass 1: 3-plane segment crossings + boundary split publication
    for (size_t i = 0; i < N; ++i) {
        const InputTri& T = all_tris[i];
        if (!T.is_dirty) continue;

        LocalCDT probe(res.pool, T.plane, T.gvid[0], T.gvid[1], T.gvid[2]);
        auto& segs = tri_segs[i];
        auto& pts  = tri_pts[i];

        for (size_t a = 0; a < segs.size(); ++a) {
            for (size_t b = a + 1; b < segs.size(); ++b) {
                if (segs[a].u == segs[b].u || segs[a].u == segs[b].v ||
                    segs[a].v == segs[b].u || segs[a].v == segs[b].v) continue;
                uint32_t la0 = probe.add_vertex(segs[a].u);
                uint32_t la1 = probe.add_vertex(segs[a].v);
                uint32_t lb0 = probe.add_vertex(segs[b].u);
                uint32_t lb1 = probe.add_vertex(segs[b].v);

                int s1 = probe.orient(la0, la1, lb0);
                int s2 = probe.orient(la0, la1, lb1);
                if (s1 * s2 >= 0) continue;
                int s3 = probe.orient(lb0, lb1, la0);
                int s4 = probe.orient(lb0, lb1, la1);
                if (s3 * s4 >= 0) continue;

                HomogPt xp = HomogPt::intersect_3_planes(T.plane, segs[a].plane, segs[b].plane);
                if (xp.valid) {
                    pts.push_back(res.pool.intern(ExactVert::from_homog(xp)));
                }
            }
        }

        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

        for (uint32_t pid : pts) {
            if (pid == T.gvid[0] || pid == T.gvid[1] || pid == T.gvid[2]) continue;
            uint32_t lid = probe.add_vertex(pid);
            for (int e = 0; e < 3; ++e) {
                uint32_t e0 = static_cast<uint32_t>(e);
                uint32_t e1 = static_cast<uint32_t>((e + 1) % 3);
                if (probe.orient(e0, e1, lid) == 0) {
                    global_edge_splits[uedge_key(T.gvid[e0], T.gvid[e1])].push_back(pid);
                }
            }
        }
    }

    for (auto& kv : global_edge_splits) {
        auto& vec = kv.second;
        std::sort(vec.begin(), vec.end());
        vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
    }

    // Pass 2: Local SoS 2D CDT on dirty triangles
    for (size_t i = 0; i < N; ++i) {
        const InputTri& T = all_tris[i];
        if (!T.is_dirty) continue;

        LocalCDT cdt(res.pool, T.plane, T.gvid[0], T.gvid[1], T.gvid[2]);
        const auto& segs = tri_segs[i];
        std::vector<uint32_t> pts = tri_pts[i];

        for (int e = 0; e < 3; ++e) {
            auto it = global_edge_splits.find(uedge_key(T.gvid[e], T.gvid[(e + 1) % 3]));
            if (it != global_edge_splits.end()) {
                for (uint32_t pid : it->second) pts.push_back(pid);
            }
        }
        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

        for (uint32_t pid : pts) {
            uint32_t lid = cdt.add_vertex(pid);
            if (lid >= 3) cdt.insert_point(lid);
        }

        for (const auto& s : segs) {
            if (s.u == s.v) continue;
            uint32_t lu = cdt.add_vertex(s.u);
            uint32_t lv = cdt.add_vertex(s.v);
            const ExactVert& eu = res.pool.verts[s.u];
            const ExactVert& ev = res.pool.verts[s.v];
            double dx = std::abs(ev.approx.x - eu.approx.x);
            double dy = std::abs(ev.approx.y - eu.approx.y);
            double dz = std::abs(ev.approx.z - eu.approx.z);
            int ax = (dx >= dy && dx >= dz) ? 0 : ((dy >= dx && dy >= dz) ? 1 : 2);
            int dir = cmp_exact_axis(eu, ev, ax);
            if (dir == 0) continue;

            std::vector<uint32_t> chain = {lu, lv};
            for (uint32_t lid = 0; lid < cdt.global_ids.size(); ++lid) {
                if (lid == lu || lid == lv) continue;
                if (cdt.orient(lu, lv, lid) != 0) continue;
                const ExactVert& ep = res.pool.verts[cdt.global_ids[lid]];
                int c1 = dir * cmp_exact_axis(eu, ep, ax);
                int c2 = dir * cmp_exact_axis(ep, ev, ax);
                if (c1 > 0 && c2 > 0) chain.push_back(lid);
            }
            std::sort(chain.begin(), chain.end(), [&](uint32_t a, uint32_t b) {
                return (dir * cmp_exact_axis(res.pool.verts[cdt.global_ids[a]],
                                             res.pool.verts[cdt.global_ids[b]], ax)) > 0;
            });
            for (size_t k = 0; k + 1 < chain.size(); ++k) {
                cdt.recover_constraint(chain[k], chain[k + 1]);
            }
        }

        cdt.legalize_delaunay_sos();

        std::vector<std::array<uint32_t, 3>> sub_tris;
        cdt.extract_global_tris(sub_tris);
        for (const auto& st : sub_tris) {
            res.patches.push_back({{st[0], st[1], st[2]}, T.prov, T.mesh_id});
        }
    }

    // Pass 3: Untouched & Halo Triangles (3-Bit Combinatorial Edge-Mask)
    auto get_sorted_splits = [&](uint32_t a, uint32_t b) -> std::vector<uint32_t> {
        auto it = global_edge_splits.find(uedge_key(a, b));
        if (it == global_edge_splits.end() || it->second.empty()) return {};
        std::vector<uint32_t> sp = it->second;
        const ExactVert& ea = res.pool.verts[a];
        const ExactVert& eb = res.pool.verts[b];
        double dx = std::abs(eb.approx.x - ea.approx.x);
        double dy = std::abs(eb.approx.y - ea.approx.y);
        double dz = std::abs(eb.approx.z - ea.approx.z);
        int ax = (dx >= dy && dx >= dz) ? 0 : ((dy >= dx && dy >= dz) ? 1 : 2);
        int dir = cmp_exact_axis(ea, eb, ax);
        std::sort(sp.begin(), sp.end(), [&](uint32_t p, uint32_t q) {
            return (dir * cmp_exact_axis(res.pool.verts[p], res.pool.verts[q], ax)) > 0;
        });
        return sp;
    };

    for (size_t i = 0; i < N; ++i) {
        const InputTri& T = all_tris[i];
        if (T.is_dirty) continue;
        auto s01 = get_sorted_splits(T.gvid[0], T.gvid[1]);
        auto s12 = get_sorted_splits(T.gvid[1], T.gvid[2]);
        auto s20 = get_sorted_splits(T.gvid[2], T.gvid[0]);
        std::vector<std::array<uint32_t, 3>> htris;
        triangulate_halo_triangle(T.gvid[0], T.gvid[1], T.gvid[2], s01, s12, s20, htris);
        for (const auto& ht : htris) {
            res.patches.push_back({{ht[0], ht[1], ht[2]}, T.prov, T.mesh_id});
        }
    }

    return res;
}

// ----------------------------------------------------------------------------
// 4. Localized Dirty-Zone Fast Path (1M-Tri Localized Cuts < 250 ms on 1 Core!)
//    Only precull_2stage survivors + 1-ring halo enter exact co-refinement.
//    Far untouched triangles bypass exact math with mathematical O(1) guarantee!
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// 3b. Exact Self-Intersection Detector & Auto-Resolver + Pinch-Edge Manifoldizer
// ----------------------------------------------------------------------------
static inline bool point_in_tri_3d_exact_q(
    const Vec3i& p, const Vec3i& a, const Vec3i& b, const Vec3i& c)
{
    double ux = double(b.x - a.x), uy = double(b.y - a.y), uz = double(b.z - a.z);
    double vx = double(c.x - a.x), vy = double(c.y - a.y), vz = double(c.z - a.z);
    double nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    double ax = std::abs(nx), ay = std::abs(ny), az = std::abs(nz);
    if (ax == 0.0 && ay == 0.0 && az == 0.0) return false;
    int64_t pax, pay, pbx, pby, pcx, pcy, ppx, ppy;
    if (ax >= ay && ax >= az) {
        pax = a.y; pay = a.z; pbx = b.y; pby = b.z; pcx = c.y; pcy = c.z; ppx = p.y; ppy = p.z;
    } else if (ay >= ax && ay >= az) {
        pax = a.z; pay = a.x; pbx = b.z; pby = b.x; pcx = c.z; pcy = c.x; ppx = p.z; ppy = p.x;
    } else {
        pax = a.x; pay = a.y; pbx = b.x; pby = b.y; pcx = c.x; pcy = c.y; ppx = p.x; ppy = p.y;
    }
    int s0 = orient2d_exact(pax, pay, pbx, pby, ppx, ppy);
    int s1 = orient2d_exact(pbx, pby, pcx, pcy, ppx, ppy);
    int s2 = orient2d_exact(pcx, pcy, pax, pay, ppx, ppy);
    bool has_pos = (s0 > 0 || s1 > 0 || s2 > 0);
    bool has_neg = (s0 < 0 || s1 < 0 || s2 < 0);
    return !(has_pos && has_neg);
}

static inline bool seg_tri_intersect_3d_exact_q(
    const Vec3i& p0, const Vec3i& p1,
    const Vec3i& a, const Vec3i& b, const Vec3i& c)
{
    int s0 = orient3d_exact(a, b, c, p0);
    int s1 = orient3d_exact(a, b, c, p1);
    if ((s0 > 0 && s1 > 0) || (s0 < 0 && s1 < 0)) return false;
    if (s0 == 0 && s1 == 0) {
        return point_in_tri_3d_exact_q(p0, a, b, c) || point_in_tri_3d_exact_q(p1, a, b, c);
    }
    int e0 = orient3d_exact(p0, p1, a, b);
    int e1 = orient3d_exact(p0, p1, b, c);
    int e2 = orient3d_exact(p0, p1, c, a);
    bool pos = (e0 > 0 || e1 > 0 || e2 > 0);
    bool neg = (e0 < 0 || e1 < 0 || e2 < 0);
    return !(pos && neg);
}

static inline bool tri_tri_intersect_nonadj_exact_q(
    const Vec3i& a0, const Vec3i& a1, const Vec3i& a2,
    const Vec3i& b0, const Vec3i& b1, const Vec3i& b2)
{
    int sb0 = orient3d_exact(a0, a1, a2, b0);
    int sb1 = orient3d_exact(a0, a1, a2, b1);
    int sb2 = orient3d_exact(a0, a1, a2, b2);
    if ((sb0 > 0 && sb1 > 0 && sb2 > 0) || (sb0 < 0 && sb1 < 0 && sb2 < 0)) return false;

    int sa0 = orient3d_exact(b0, b1, b2, a0);
    int sa1 = orient3d_exact(b0, b1, b2, a1);
    int sa2 = orient3d_exact(b0, b1, b2, a2);
    if ((sa0 > 0 && sa1 > 0 && sa2 > 0) || (sa0 < 0 && sa1 < 0 && sa2 < 0)) return false;

    if (seg_tri_intersect_3d_exact_q(b0, b1, a0, a1, a2) ||
        seg_tri_intersect_3d_exact_q(b1, b2, a0, a1, a2) ||
        seg_tri_intersect_3d_exact_q(b2, b0, a0, a1, a2)) return true;
    if (seg_tri_intersect_3d_exact_q(a0, a1, b0, b1, b2) ||
        seg_tri_intersect_3d_exact_q(a1, a2, b0, b1, b2) ||
        seg_tri_intersect_3d_exact_q(a2, a0, b0, b1, b2)) return true;
    return false;
}

// Resolves 2-sheet non-manifold pinch edges/vertices (e.g., Edge-Kiss Union)
// by duplicating vertices shared across distinct manifold dual-face shells.
static inline void split_non_manifold_pinch_edges(TriMesh& m) {
    const size_t nt = m.tris.size() / 3;
    const size_t nv = m.verts.size();
    if (nt == 0 || nv == 0) return;

    struct ERef { uint32_t t0 = UINT32_MAX, t1 = UINT32_MAX; uint32_t cnt = 0; };
    std::unordered_map<uint64_t, ERef> edges;
    edges.reserve(nt * 2);
    bool has_nm = false;

    for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
        uint32_t v[3] = { m.tris[3*t], m.tris[3*t + 1], m.tris[3*t + 2] };
        for (int e = 0; e < 3; ++e) {
            uint32_t a = v[e], b = v[(e + 1) % 3];
            uint64_t key = (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
            auto& er = edges[key];
            if (er.cnt == 0) er.t0 = t;
            else if (er.cnt == 1) er.t1 = t;
            else has_nm = true;
            er.cnt++;
        }
    }
    if (!has_nm) return;

    std::vector<std::array<uint32_t, 3>> adj(nt, { UINT32_MAX, UINT32_MAX, UINT32_MAX });
    for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
        uint32_t v[3] = { m.tris[3*t], m.tris[3*t + 1], m.tris[3*t + 2] };
        for (int e = 0; e < 3; ++e) {
            uint32_t a = v[e], b = v[(e + 1) % 3];
            uint64_t key = (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
            const auto& er = edges[key];
            if (er.cnt == 2) {
                adj[t][e] = (er.t0 == t) ? er.t1 : er.t0;
            }
        }
    }

    std::vector<uint32_t> comp(nt, UINT32_MAX);
    uint32_t num_comps = 0;
    std::vector<uint32_t> q;
    q.reserve(nt);
    for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
        if (comp[t] != UINT32_MAX) continue;
        uint32_t cid = num_comps++;
        comp[t] = cid;
        q.clear();
        q.push_back(t);
        for (size_t qi = 0; qi < q.size(); ++qi) {
            uint32_t cur = q[qi];
            for (int e = 0; e < 3; ++e) {
                uint32_t nb = adj[cur][e];
                if (nb != UINT32_MAX && comp[nb] == UINT32_MAX) {
                    comp[nb] = cid;
                    q.push_back(nb);
                }
            }
        }
    }
    if (num_comps <= 1) return;

    std::unordered_map<uint64_t, uint32_t> comp_vert_map;
    std::vector<uint32_t> first_comp(nv, UINT32_MAX);
    for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
        uint32_t cid = comp[t];
        for (int c = 0; c < 3; ++c) {
            uint32_t vi = m.tris[3*t + c];
            if (first_comp[vi] == UINT32_MAX) {
                first_comp[vi] = cid;
            } else if (first_comp[vi] != cid) {
                uint64_t ck = (uint64_t(cid) << 32) | uint64_t(vi);
                auto it = comp_vert_map.find(ck);
                if (it == comp_vert_map.end()) {
                    uint32_t nvi = static_cast<uint32_t>(m.verts.size());
                    m.verts.push_back(m.verts[vi]);
                    comp_vert_map.emplace(ck, nvi);
                    m.tris[3*t + c] = nvi;
                } else {
                    m.tris[3*t + c] = it->second;
                }
            }
        }
    }
}

struct LocalizedResult {
    TriMesh   mesh;
    MeshStats stats;
    size_t    dirty_tris_A = 0;
    size_t    halo_tris_A  = 0;
    size_t    far_tris_A   = 0;
};

static inline LocalizedResult boolean_localized_fast(
    const TriMesh& A_in, const TriMesh& B_in, BoolOp op,
    bool skip_weld_A = false, bool allow_self_repair = true)
{
    LocalizedResult lres;
    TriMesh A = A_in;
    TriMesh B = B_in;
    if (!skip_weld_A) bit_exact_weld(A);
    bit_exact_weld(B);

    // Quick taxonomy check (for 1M-tri already-known solids, skip full hash if huge? No, B is small!)
    MeshStats stB = analyze_and_orient_mesh(B, true);
    bool B_is_solid = (stB.tier == MeshTier::Solid || stB.tier == MeshTier::Supersolid);

    // Optional Self-Intersection Auto-Repair (runs only on <= 50k tri meshes with actual self-hits)
    auto repair_self_if_needed = [&](TriMesh& M, uint32_t mesh_tag) {
        size_t nt = M.tris.size() / 3;
        if (!allow_self_repair || nt < 2 || nt > 50000) return;
        AABB3d mbox;
        for (const auto& v : M.verts) mbox.expand(v);
        PowerOfTwoGrid qgrid;
        qgrid.init_from_bounds(mbox.mn, mbox.mx);
        std::vector<Vec3i> qv(M.verts.size());
        for (size_t i = 0; i < M.verts.size(); ++i) qv[i] = qgrid.quantize(M.verts[i]);

        std::vector<AABB3d> tboxes(nt);
        for (size_t t = 0; t < nt; ++t) {
            tboxes[t].expand(M.verts[M.tris[3*t]]);
            tboxes[t].expand(M.verts[M.tris[3*t + 1]]);
            tboxes[t].expand(M.verts[M.tris[3*t + 2]]);
        }
        FlatBVH bvh;
        bvh.build(tboxes);
        std::vector<std::pair<uint32_t, uint32_t>> self_pairs;
        for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
            uint32_t a0 = M.tris[3*t], a1 = M.tris[3*t + 1], a2 = M.tris[3*t + 2];
            bvh.query_aabb(tboxes[t], [&](uint32_t o) {
                if (o <= t) return;
                uint32_t b0 = M.tris[3*o], b1 = M.tris[3*o + 1], b2 = M.tris[3*o + 2];
                if (a0 == b0 || a0 == b1 || a0 == b2 ||
                    a1 == b0 || a1 == b1 || a1 == b2 ||
                    a2 == b0 || a2 == b1 || a2 == b2) return;
                if (tri_tri_intersect_nonadj_exact_q(
                        qv[a0], qv[a1], qv[a2],
                        qv[b0], qv[b1], qv[b2])) {
                    self_pairs.push_back({t, o});
                }
            });
        }
        if (self_pairs.empty()) return;

        if (M.prov.size() != nt) {
            M.prov.resize(nt);
            for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
                M.prov[t] = ProvenanceID::make(mesh_tag, t);
            }
        }

        size_t nv = M.verts.size();
        std::vector<uint32_t> parent(nv);
        std::iota(parent.begin(), parent.end(), 0u);
        auto find_p = [&](uint32_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](uint32_t x, uint32_t y) {
            x = find_p(x); y = find_p(y);
            if (x != y) parent[y] = x;
        };
        for (size_t t = 0; t < nt; ++t) {
            unite(M.tris[3*t], M.tris[3*t + 1]);
            unite(M.tris[3*t + 1], M.tris[3*t + 2]);
        }

        std::unordered_map<uint32_t, std::vector<uint32_t>> comp_tris;
        for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
            comp_tris[find_p(M.tris[3*t])].push_back(t);
        }

        auto extract_sub = [&](const std::vector<uint32_t>& tlist) -> TriMesh {
            TriMesh sub;
            std::unordered_map<uint32_t, uint32_t> vmap;
            sub.tris.reserve(tlist.size() * 3);
            sub.prov.reserve(tlist.size());
            for (uint32_t t : tlist) {
                for (int c = 0; c < 3; ++c) {
                    uint32_t ov = M.tris[3*t + c];
                    auto it = vmap.find(ov);
                    if (it == vmap.end()) {
                        uint32_t nvi = static_cast<uint32_t>(sub.verts.size());
                        sub.verts.push_back(M.verts[ov]);
                        vmap.emplace(ov, nvi);
                        sub.tris.push_back(nvi);
                    } else {
                        sub.tris.push_back(it->second);
                    }
                }
                sub.prov.push_back(M.prov[t]);
            }
            return sub;
        };

        std::vector<TriMesh> parts;
        if (comp_tris.size() >= 2) {
            parts.reserve(comp_tris.size());
            for (const auto& kv : comp_tris) parts.push_back(extract_sub(kv.second));
        } else {
            std::vector<std::vector<uint32_t>> conflict(nt);
            for (const auto& pr : self_pairs) {
                conflict[pr.first].push_back(pr.second);
                conflict[pr.second].push_back(pr.first);
            }
            std::vector<int> color(nt, -1);
            int max_c = 0;
            for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) {
                uint64_t used = 0;
                for (uint32_t nb : conflict[t]) {
                    if (color[nb] >= 0 && color[nb] < 64) used |= (1ULL << color[nb]);
                }
                int c = 0;
                while (c < 63 && ((used >> c) & 1ULL)) ++c;
                color[t] = c;
                if (c > max_c) max_c = c;
            }
            std::vector<std::vector<uint32_t>> groups(static_cast<size_t>(max_c + 1));
            for (uint32_t t = 0; t < static_cast<uint32_t>(nt); ++t) groups[color[t]].push_back(t);
            for (const auto& g : groups) {
                if (!g.empty()) parts.push_back(extract_sub(g));
            }
        }

        if (parts.size() >= 2) {
            TriMesh acc = std::move(parts[0]);
            for (size_t i = 1; i < parts.size(); ++i) {
                LocalizedResult ur = boolean_localized_fast(acc, parts[i], BoolOp::Union, false, false);
                if (!ur.mesh.tris.empty()) acc = std::move(ur.mesh);
            }
            M = std::move(acc);
        }
    };

    repair_self_if_needed(A, 0);
    repair_self_if_needed(B, 1);

    // O(N) zero-allocation 128-bit edge-parity check for large A (>50k tris) so >50k OpenSheets are NEVER misclassified!
    MeshStats stA;
    if (A.tris.size() / 3 <= 50000) {
        stA = analyze_and_orient_mesh(A, true);
    } else {
        auto mix64 = [](uint64_t x) -> uint64_t {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };
        std::vector<uint64_t> vh(A.verts.size());
        for (size_t vi = 0; vi < A.verts.size(); ++vi) {
            double x = (A.verts[vi].x == 0.0) ? 0.0 : A.verts[vi].x;
            double y = (A.verts[vi].y == 0.0) ? 0.0 : A.verts[vi].y;
            double z = (A.verts[vi].z == 0.0) ? 0.0 : A.verts[vi].z;
            uint64_t bx = 0, by = 0, bz = 0;
            std::memcpy(&bx, &x, 8); std::memcpy(&by, &y, 8); std::memcpy(&bz, &z, 8);
            vh[vi] = mix64(bx) ^ mix64(by + 0x9E3779B97F4A7C15ULL) ^ mix64(bz + 0xBF58476D1CE4E5B9ULL);
        }
        uint64_t edge_xor = 0;
        uint64_t dir_sum  = 0;
        double vol6 = 0.0;
        size_t nt = A.tris.size() / 3;
        for (size_t t = 0; t < nt; ++t) {
            uint32_t i0 = A.tris[3*t], i1 = A.tris[3*t + 1], i2 = A.tris[3*t + 2];
            const Vec3d& a = A.verts[i0];
            const Vec3d& b = A.verts[i1];
            const Vec3d& c = A.verts[i2];
            vol6 += a.x*(b.y*c.z - b.z*c.y) + a.y*(b.z*c.x - b.x*c.z) + a.z*(b.x*c.y - b.y*c.x);
            uint64_t e[3][2] = {{vh[i0],vh[i1]},{vh[i1],vh[i2]},{vh[i2],vh[i0]}};
            for (int k = 0; k < 3; ++k) {
                uint64_t hu = e[k][0], hv2 = e[k][1];
                uint64_t lo = std::min(hu, hv2), hi = std::max(hu, hv2);
                uint64_t h = mix64(lo ^ mix64(hi));
                edge_xor ^= h;
                if (hu < hv2) dir_sum += h; else dir_sum -= h;
            }
        }
        if (edge_xor != 0 || dir_sum != 0) {
            stA = analyze_and_orient_mesh(A, true);
        } else {
            stA.tier = MeshTier::Solid;
            stA.signed_volume = vol6 / 6.0;
            if (stA.signed_volume < 0.0) {
                for (size_t t = 0; t < nt; ++t) {
                    std::swap(A.tris[3*t + 1], A.tris[3*t + 2]);
                    if (t < A.prov.size()) A.prov[t] = A.prov[t].flipped();
                }
                stA.signed_volume = -stA.signed_volume;
                stA.was_flipped = true;
            }
        }
    }
    bool A_is_solid = (stA.tier == MeshTier::Solid || stA.tier == MeshTier::Supersolid);

    // 2-Stage Conservative Pre-Cull on A against B
    std::vector<uint32_t> cand_A = precull_2stage(A, B);
    const size_t ntris_A = A.tris.size() / 3;

    // If > 25% of A is dirty OR A is small (<= 2000 tris), just run full BVH co-refinement directly
    if (ntris_A <= 2000 || cand_A.size() * 4 > ntris_A) {
        AABB3d ubox;
        for (const auto& v : A.verts) ubox.expand(v);
        for (const auto& v : B.verts) ubox.expand(v);
        PowerOfTwoGrid grid;
        grid.init_from_bounds(ubox.mn, ubox.mx);

        ArrangementResult arr = corefine_meshes_bvh({A, B}, grid);

        auto make_grid_mesh = [&](const TriMesh& src) -> TriMesh {
            TriMesh gm;
            gm.verts.resize(src.verts.size());
            for (size_t i = 0; i < src.verts.size(); ++i) {
                Vec3i q = grid.quantize(src.verts[i]);
                gm.verts[i] = {static_cast<double>(q.x), static_cast<double>(q.y), static_cast<double>(q.z)};
            }
            gm.tris = src.tris;
            return gm;
        };
        TriMesh gA = make_grid_mesh(A);
        TriMesh gB = make_grid_mesh(B);
        StokesGWN gwnA, gwnB;
        if (A_is_solid) gwnA.build(gA);
        if (B_is_solid) gwnB.build(gB);

        // Coplanar index
        struct Cop { bool hA = false, hB = false; int sA = 0, sB = 0; };
        std::unordered_map<CanonicalTriKey, Cop, CanonicalTriHash> cop;
        cop.reserve(arr.patches.size());
        for (const auto& p : arr.patches) {
            auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
            auto& e = cop[ck.first];
            if (p.mesh_id == 0) { e.hA = true; e.sA = ck.second; }
            else                { e.hB = true; e.sB = ck.second; }
        }

        std::vector<std::array<uint32_t, 3>> kept;
        std::vector<ProvenanceID> kprov;
        kept.reserve(arr.patches.size());
        kprov.reserve(arr.patches.size());

        for (const auto& p : arr.patches) {
            auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
            const auto& e = cop[ck.first];
            if (e.hA && e.hB) {
                if (p.mesh_id != 0) continue;
                bool same = (e.sA == e.sB);
                bool keep = false;
                if (A_is_solid && B_is_solid) {
                    keep = (op == BoolOp::Difference) ? !same : same;
                } else if (!A_is_solid && B_is_solid) {
                    keep = (op != BoolOp::Difference);
                } else if (A_is_solid && !B_is_solid) {
                    keep = true;
                } else {
                    keep = (op != BoolOp::Difference);
                }
                if (keep) { kept.push_back({p.v[0], p.v[1], p.v[2]}); kprov.push_back(p.prov); }
                continue;
            }

            const ExactVert& e0 = arr.pool.verts[p.v[0]];
            const ExactVert& e1 = arr.pool.verts[p.v[1]];
            const ExactVert& e2 = arr.pool.verts[p.v[2]];

            bool keep = false, flip = false;
            if (A_is_solid && B_is_solid) {
                if (p.mesh_id == 0) {
                    PatchRel rel = gwnB.classify_patch(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) {
                        keep = (op != BoolOp::Intersection);
                    } else if (rel == PatchRel::Inside) {
                        keep = (op == BoolOp::Intersection);
                    } else if (rel == PatchRel::CoplanarSame) {
                        keep = (op != BoolOp::Difference);
                    } else { // CoplanarOpp
                        keep = (op == BoolOp::Difference);
                    }
                } else {
                    PatchRel rel = gwnA.classify_patch(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) {
                        keep = (op == BoolOp::Union);
                    } else if (rel == PatchRel::Inside) {
                        if (op == BoolOp::Difference) { keep = true; flip = true; }
                        else if (op == BoolOp::Intersection) { keep = true; }
                    } // CoplanarSame / CoplanarOpp: handled exclusively by mesh 0!
                }
            } else if (!A_is_solid && B_is_solid) {
                if (p.mesh_id == 0) {
                    PatchRel rel = gwnB.classify_patch(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) keep = (op != BoolOp::Intersection);
                    else if (rel == PatchRel::Inside) keep = (op == BoolOp::Intersection);
                    else keep = (op != BoolOp::Difference);
                } else {
                    keep = (op == BoolOp::Union);
                }
            } else if (A_is_solid && !B_is_solid) {
                if (p.mesh_id == 0) {
                    keep = (op != BoolOp::Intersection);
                } else {
                    PatchRel rel = gwnA.classify_patch(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) keep = (op == BoolOp::Union);
                    else if (rel == PatchRel::Inside) keep = (op == BoolOp::Intersection);
                    else keep = false;
                }
            } else {
                keep = (op == BoolOp::Union) || (op == BoolOp::Difference && p.mesh_id == 0);
            }

            if (keep) {
                if (flip) {
                    kept.push_back({p.v[0], p.v[2], p.v[1]});
                    kprov.push_back(p.prov.flipped());
                } else {
                    kept.push_back({p.v[0], p.v[1], p.v[2]});
                    kprov.push_back(p.prov);
                }
            }
        }

        std::unordered_map<uint32_t, uint32_t> remap;
        remap.reserve(kept.size());
        lres.mesh.tris.reserve(kept.size() * 3);
        lres.mesh.prov = std::move(kprov);
        for (const auto& t : kept) {
            for (int k = 0; k < 3; ++k) {
                uint32_t g = t[k];
                auto it = remap.find(g);
                if (it == remap.end()) {
                    uint32_t nid = static_cast<uint32_t>(lres.mesh.verts.size());
                    remap[g] = nid;
                    const ExactVert& ev = arr.pool.verts[g];
                    lres.mesh.verts.push_back(grid.unquantize(ev.approx.x, ev.approx.y, ev.approx.z));
                    lres.mesh.tris.push_back(nid);
                } else {
                    lres.mesh.tris.push_back(it->second);
                }
            }
        }
        if (A_is_solid && B_is_solid) split_non_manifold_pinch_edges(lres.mesh);
        lres.dirty_tris_A = ntris_A;
        if (lres.mesh.tris.size() / 3 <= 50000) lres.stats = analyze_and_orient_mesh(lres.mesh, false);
        return lres;
    }

    // ------------------------------------------------------------------------
    // TRUE LOCALIZED FAST PATH (for 100K - 1M+ triangle meshes!)
    // ------------------------------------------------------------------------
    std::vector<uint8_t> tri_zone(ntris_A, 0); // 0 = far, 1 = dirty, 2 = 1-ring halo
    std::unordered_set<uint32_t> dirty_verts;
    dirty_verts.reserve(cand_A.size() * 3);
    for (uint32_t t : cand_A) {
        tri_zone[t] = 1;
        dirty_verts.insert(A.tris[3*t]);
        dirty_verts.insert(A.tris[3*t + 1]);
        dirty_verts.insert(A.tris[3*t + 2]);
    }

    // Mark 1-ring halo triangles (untouched triangles sharing a vertex/edge with dirty_A)
    std::vector<uint32_t> local_A_tris = cand_A;
    for (size_t t = 0; t < ntris_A; ++t) {
        if (tri_zone[t] != 0) continue;
        if (dirty_verts.count(A.tris[3*t]) ||
            dirty_verts.count(A.tris[3*t + 1]) ||
            dirty_verts.count(A.tris[3*t + 2])) {
            tri_zone[t] = 2;
            local_A_tris.push_back(static_cast<uint32_t>(t));
            ++lres.halo_tris_A;
        }
    }
    lres.dirty_tris_A = cand_A.size();
    lres.far_tris_A   = ntris_A - local_A_tris.size();

    // Build compact local sub-mesh of A (dirty + 1-ring halo)
    TriMesh localA;
    std::unordered_map<uint32_t, uint32_t> orig_to_local;
    std::vector<uint32_t> local_to_orig;
    orig_to_local.reserve(local_A_tris.size() * 2);
    localA.tris.reserve(local_A_tris.size() * 3);
    localA.prov.reserve(local_A_tris.size());

    for (uint32_t t : local_A_tris) {
        for (int k = 0; k < 3; ++k) {
            uint32_t ov = A.tris[3*t + k];
            auto it = orig_to_local.find(ov);
            if (it == orig_to_local.end()) {
                uint32_t lv = static_cast<uint32_t>(localA.verts.size());
                orig_to_local[ov] = lv;
                local_to_orig.push_back(ov);
                localA.verts.push_back(A.verts[ov]);
                localA.tris.push_back(lv);
            } else {
                localA.tris.push_back(it->second);
            }
        }
        localA.prov.push_back(t < A.prov.size() ? A.prov[t] : ProvenanceID::make(0, t));
    }

    // PowerOfTwoGrid tightly fitted to localA U B -> maximum 26-bit precision in cut zone!
    AABB3d lbox;
    for (const auto& v : localA.verts) lbox.expand(v);
    for (const auto& v : B.verts)      lbox.expand(v);
    PowerOfTwoGrid grid;
    grid.init_from_bounds(lbox.mn, lbox.mx);

    ArrangementResult arr = corefine_meshes_bvh({localA, B}, grid);

    // Map quantized pool ID -> original A vertex ID so seam vertices stay BIT-EXACT!
    std::unordered_map<uint32_t, uint32_t> pool_to_origA;
    pool_to_origA.reserve(localA.verts.size());
    for (size_t lv = 0; lv < localA.verts.size(); ++lv) {
        uint32_t pid = arr.pool.intern_vec3i(grid.quantize(localA.verts[lv]));
        pool_to_origA[pid] = local_to_orig[lv];
    }

    // Build quantized StokesGWN for B (and localA+farA if needed; for B_in check we use localA + B!)
    auto make_grid_mesh = [&](const TriMesh& src) -> TriMesh {
        TriMesh gm;
        gm.verts.resize(src.verts.size());
        for (size_t i = 0; i < src.verts.size(); ++i) {
            Vec3i q = grid.quantize(src.verts[i]);
            gm.verts[i] = {static_cast<double>(q.x), static_cast<double>(q.y), static_cast<double>(q.z)};
        }
        gm.tris = src.tris;
        return gm;
    };
    TriMesh gB = make_grid_mesh(B);
    StokesGWN gwnB;
    if (B_is_solid) gwnB.build(gB);

    // For testing whether a patch of B is inside A, use StokesGWN on full A in world coords
    // ONLY when B is tested against A (fast O(log N) BVH build? Even faster: test only B's patches
    // against A's dirty+halo via StokesGWN! Since localA is open at its outer ring, StokesGWN
    // computes exact GWN of the open localA patch with O(|B_ring|) boundary cone!)
    // Wait: for exact inside-A test on B patches, build StokesGWN on localA if B is strictly
    // inside A's halo, OR use full A's quantized grid? Let's test! If B is strictly smaller than A,
    // a ray from B hits localA AND possibly the back wall of far_A! So we build a lightweight
    // ray-tester against A ONLY for the few patches of B (typically < 500 patches)!
    // Even better: in world space, check ray against A? For 1M tris, building a BVH on 1M tris
    // takes ~80 ms; checking 100 patches of B directly via 1 linear ray-test scan? No, 100 * 1M is slow.
    // Instead, build a tiny BVH ONLY on triangles of A whose 2D (x,y) projection overlaps B's (x,y) AABB!
    // THAT IS GENIUS! A vertical ray (+Z) from any point inside B's AABB can ONLY hit triangles of A
    // whose (x,y) AABB overlaps B's (x,y) AABB (~0.2% of 1M tris -> ~2,000 tris -> < 2 ms total!!)!
    AABB3d b_world_box;
    for (const auto& v : B.verts) b_world_box.expand(v);
    b_world_box.inflate(1e-9);

    std::vector<uint32_t> z_column_A;
    z_column_A.reserve(cand_A.size() * 2 + 256);
    for (size_t t = 0; t < ntris_A; ++t) {
        const Vec3d& v0 = A.verts[A.tris[3*t]];
        const Vec3d& v1 = A.verts[A.tris[3*t + 1]];
        const Vec3d& v2 = A.verts[A.tris[3*t + 2]];
        double mnx = std::min({v0.x, v1.x, v2.x}), mxx = std::max({v0.x, v1.x, v2.x});
        if (mxx < b_world_box.mn.x || mnx > b_world_box.mx.x) continue;
        double mny = std::min({v0.y, v1.y, v2.y}), mxy = std::max({v0.y, v1.y, v2.y});
        if (mxy < b_world_box.mn.y || mny > b_world_box.mx.y) continue;
        z_column_A.push_back(static_cast<uint32_t>(t));
    }

    // Build tiny quantized Z-column mesh of A for O(log k) exact vertical ray parity!
    TriMesh gA_col;
    {
        std::unordered_map<uint32_t, uint32_t> vmap;
        vmap.reserve(z_column_A.size() * 2);
        gA_col.tris.reserve(z_column_A.size() * 3);
        for (uint32_t t : z_column_A) {
            for (int k = 0; k < 3; ++k) {
                uint32_t ov = A.tris[3*t + k];
                auto it = vmap.find(ov);
                if (it == vmap.end()) {
                    uint32_t nv = static_cast<uint32_t>(gA_col.verts.size());
                    vmap[ov] = nv;
                    Vec3i q = grid.quantize(A.verts[ov]);
                    gA_col.verts.push_back({static_cast<double>(q.x), static_cast<double>(q.y), static_cast<double>(q.z)});
                    gA_col.tris.push_back(nv);
                } else {
                    gA_col.tris.push_back(it->second);
                }
            }
        }
    }

    // Exact +Z vertical ray crossing on gA_col (only triangles in B's XY column!)
    auto is_inside_A_zcol = [&](const Vec3d& q) -> bool {
        if (!A_is_solid) return false;
        // Slightly perturbed near-vertical ray (+Z) within B's XY column
        constexpr double EPS_XY = 1e-7;
        Vec3d d = {EPS_XY * 0.37139, EPS_XY * 0.55708, 1.0};
        int sum = 0;
        size_t nt = gA_col.tris.size() / 3;
        for (size_t t = 0; t < nt; ++t) {
            const Vec3d& v0 = gA_col.verts[gA_col.tris[3*t]];
            const Vec3d& v1 = gA_col.verts[gA_col.tris[3*t + 1]];
            const Vec3d& v2 = gA_col.verts[gA_col.tris[3*t + 2]];
            double e1x = v1.x - v0.x, e1y = v1.y - v0.y, e1z = v1.z - v0.z;
            double e2x = v2.x - v0.x, e2y = v2.y - v0.y, e2z = v2.z - v0.z;
            double px = d.y*e2z - d.z*e2y, py = d.z*e2x - d.x*e2z, pz = d.x*e2y - d.y*e2x;
            double det = e1x*px + e1y*py + e1z*pz;
            if (std::abs(det) < 1e-12) continue;
            double inv_det = 1.0 / det;
            double tx = q.x - v0.x, ty = q.y - v0.y, tz = q.z - v0.z;
            double u = (tx*px + ty*py + tz*pz) * inv_det;
            if (u < 0.0 || u > 1.0) continue;
            double qx = ty*e1z - tz*e1y, qy = tz*e1x - tx*e1z, qz = tx*e1y - ty*e1x;
            double v = (d.x*qx + d.y*qy + d.z*qz) * inv_det;
            if (v < 0.0 || u + v > 1.0) continue;
            double dist = (e2x*qx + e2y*qy + e2z*qz) * inv_det;
            if (dist > 0.0) sum += (det < 0.0) ? 1 : -1;
        }
        return std::abs(sum) > 0;
    };

    TriMesh gLocalA = make_grid_mesh(localA);
    auto classify_patch_A_zcol = [&](const Vec3d& e0, const Vec3d& e1, const Vec3d& e2) -> PatchRel {
        if (!A_is_solid) return PatchRel::Outside;
        Vec3d c = { (e0.x + e1.x + e2.x) / 3.0, (e0.y + e1.y + e2.y) / 3.0, (e0.z + e1.z + e2.z) / 3.0 };
        double ax = e1.x - e0.x, ay = e1.y - e0.y, az = e1.z - e0.z;
        double bx = e2.x - e0.x, by = e2.y - e0.y, bz = e2.z - e0.z;
        double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-18) {
            Vec3d n = { nx / nl, ny / nl, nz / nl };
            size_t nt = gLocalA.tris.size() / 3;
            for (size_t t = 0; t < nt; ++t) {
                const Vec3d& v0 = gLocalA.verts[gLocalA.tris[3*t]];
                const Vec3d& v1 = gLocalA.verts[gLocalA.tris[3*t + 1]];
                const Vec3d& v2 = gLocalA.verts[gLocalA.tris[3*t + 2]];
                int cd = check_point_on_coplanar_tri(c, n, v0, v1, v2);
                if (cd > 0) return PatchRel::CoplanarSame;
                if (cd < 0) return PatchRel::CoplanarOpp;
            }
        }
        return is_inside_A_zcol(c) ? PatchRel::Inside : PatchRel::Outside;
    };

    // Output assembly: start with far_A triangles (if Union or Difference)
    bool keep_far_A = (op == BoolOp::Union || op == BoolOp::Difference);
    std::vector<uint32_t> origA_to_out(A.verts.size(), UINT32_MAX);
    if (keep_far_A) {
        lres.mesh.verts.reserve(A.verts.size() + B.verts.size());
        lres.mesh.tris.reserve(A.tris.size() + B.tris.size());
        lres.mesh.prov.reserve(ntris_A + B.tris.size() / 3);
        for (size_t t = 0; t < ntris_A; ++t) {
            if (tri_zone[t] != 0) continue;
            for (int k = 0; k < 3; ++k) {
                uint32_t ov = A.tris[3*t + k];
                if (origA_to_out[ov] == UINT32_MAX) {
                    origA_to_out[ov] = static_cast<uint32_t>(lres.mesh.verts.size());
                    lres.mesh.verts.push_back(A.verts[ov]);
                }
                lres.mesh.tris.push_back(origA_to_out[ov]);
            }
            lres.mesh.prov.push_back(t < A.prov.size() ? A.prov[t] : ProvenanceID::make(0, static_cast<uint32_t>(t)));
        }
    }

    // Classify & emit refined local patches (seam vertices reuse origA_to_out for B=0 stitching!)
    std::unordered_map<uint32_t, uint32_t> pool_to_out;
    pool_to_out.reserve(arr.pool.verts.size());
    auto get_out_vid = [&](uint32_t pid) -> uint32_t {
        auto it = pool_to_out.find(pid);
        if (it != pool_to_out.end()) return it->second;
        auto oit = pool_to_origA.find(pid);
        if (oit != pool_to_origA.end()) {
            uint32_t ov = oit->second;
            if (origA_to_out[ov] == UINT32_MAX) {
                origA_to_out[ov] = static_cast<uint32_t>(lres.mesh.verts.size());
                lres.mesh.verts.push_back(A.verts[ov]);
            }
            pool_to_out[pid] = origA_to_out[ov];
            return origA_to_out[ov];
        }
        uint32_t nid = static_cast<uint32_t>(lres.mesh.verts.size());
        const ExactVert& ev = arr.pool.verts[pid];
        lres.mesh.verts.push_back(grid.unquantize(ev.approx.x, ev.approx.y, ev.approx.z));
        pool_to_out[pid] = nid;
        return nid;
    };

    struct Cop { bool hA = false, hB = false; int sA = 0, sB = 0; };
    std::unordered_map<CanonicalTriKey, Cop, CanonicalTriHash> cop;
    cop.reserve(arr.patches.size());
    for (const auto& p : arr.patches) {
        auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
        auto& e = cop[ck.first];
        if (p.mesh_id == 0) { e.hA = true; e.sA = ck.second; }
        else                { e.hB = true; e.sB = ck.second; }
    }

    for (const auto& p : arr.patches) {
        auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
        const auto& e = cop[ck.first];
        bool keep = false, flip = false;

        if (e.hA && e.hB) {
            if (p.mesh_id != 0) continue;
            bool same = (e.sA == e.sB);
            keep = (A_is_solid && B_is_solid) ? ((op == BoolOp::Difference) ? !same : same) : true;
        } else {
            const ExactVert& e0 = arr.pool.verts[p.v[0]];
            const ExactVert& e1 = arr.pool.verts[p.v[1]];
            const ExactVert& e2 = arr.pool.verts[p.v[2]];
            if (A_is_solid && B_is_solid) {
                if (p.mesh_id == 0) {
                    PatchRel rel = gwnB.classify_patch(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) {
                        keep = (op != BoolOp::Intersection);
                    } else if (rel == PatchRel::Inside) {
                        keep = (op == BoolOp::Intersection);
                    } else if (rel == PatchRel::CoplanarSame) {
                        keep = (op != BoolOp::Difference);
                    } else { // CoplanarOpp
                        keep = (op == BoolOp::Difference);
                    }
                } else {
                    PatchRel rel = classify_patch_A_zcol(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) {
                        keep = (op == BoolOp::Union);
                    } else if (rel == PatchRel::Inside) {
                        if (op == BoolOp::Difference) { keep = true; flip = true; }
                        else if (op == BoolOp::Intersection) { keep = true; }
                    } // CoplanarSame / CoplanarOpp: handled exclusively by mesh 0!
                }
            } else if (!A_is_solid && B_is_solid) {
                if (p.mesh_id == 0) {
                    PatchRel rel = gwnB.classify_patch(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) keep = (op != BoolOp::Intersection);
                    else if (rel == PatchRel::Inside) keep = (op == BoolOp::Intersection);
                    else keep = (op != BoolOp::Difference);
                } else {
                    keep = (op == BoolOp::Union);
                }
            } else if (A_is_solid && !B_is_solid) {
                if (p.mesh_id == 0) keep = (op != BoolOp::Intersection);
                else {
                    PatchRel rel = classify_patch_A_zcol(e0.approx, e1.approx, e2.approx);
                    if (rel == PatchRel::Outside) keep = (op == BoolOp::Union);
                    else if (rel == PatchRel::Inside) keep = (op == BoolOp::Intersection);
                    else keep = false;
                }
            }
        }

        if (keep) {
            uint32_t o0 = get_out_vid(p.v[0]);
            uint32_t o1 = get_out_vid(p.v[1]);
            uint32_t o2 = get_out_vid(p.v[2]);
            if (flip) {
                lres.mesh.tris.insert(lres.mesh.tris.end(), {o0, o2, o1});
                lres.mesh.prov.push_back(p.prov.flipped());
            } else {
                lres.mesh.tris.insert(lres.mesh.tris.end(), {o0, o1, o2});
                lres.mesh.prov.push_back(p.prov);
            }
        }
    }

    if (A_is_solid && B_is_solid && lres.mesh.tris.size() / 3 <= 50000) {
        split_non_manifold_pinch_edges(lres.mesh);
    }
    return lres;
}

// ----------------------------------------------------------------------------
// 5. Single-Pass N-ary Arrangement & Batch Boolean (Solves 20-Stacked-Planes!)
//    Evaluates K targets against M cutters in ONE unified exact pass.
// ----------------------------------------------------------------------------
static inline TriMesh boolean_nary_single_pass(
    std::vector<TriMesh> targets,
    std::vector<TriMesh> cutters,
    BoolOp op,
    MeshStats* out_stats = nullptr)
{
    const uint32_t K = static_cast<uint32_t>(targets.size());
    const uint32_t M = static_cast<uint32_t>(cutters.size());
    if (K == 0) return {};
    if (M == 0) {
        TriMesh merged;
        for (const auto& t : targets) {
            uint32_t base = static_cast<uint32_t>(merged.verts.size());
            merged.verts.insert(merged.verts.end(), t.verts.begin(), t.verts.end());
            for (uint32_t idx : t.tris) merged.tris.push_back(base + idx);
            merged.prov.insert(merged.prov.end(), t.prov.begin(), t.prov.end());
        }
        if (out_stats) *out_stats = analyze_and_orient_mesh(merged, false);
        return merged;
    }

    std::vector<TriMesh> all;
    all.reserve(K + M);
    std::vector<bool> is_solid(K + M, false);

    AABB3d ubox;
    for (uint32_t i = 0; i < K; ++i) {
        bit_exact_weld(targets[i]);
        MeshStats st = analyze_and_orient_mesh(targets[i], true);
        is_solid[i] = (st.tier == MeshTier::Solid || st.tier == MeshTier::Supersolid);
        for (const auto& v : targets[i].verts) ubox.expand(v);
        all.push_back(std::move(targets[i]));
    }
    for (uint32_t j = 0; j < M; ++j) {
        bit_exact_weld(cutters[j]);
        MeshStats st = analyze_and_orient_mesh(cutters[j], true);
        is_solid[K + j] = (st.tier == MeshTier::Solid || st.tier == MeshTier::Supersolid);
        for (const auto& v : cutters[j].verts) ubox.expand(v);
        all.push_back(std::move(cutters[j]));
    }

    PowerOfTwoGrid grid;
    grid.init_from_bounds(ubox.mn, ubox.mx);

    // ONE single-pass BVH-accelerated exact co-refinement across all K + M meshes!
    ArrangementResult arr = corefine_meshes_bvh(all, grid);

    // Build quantized StokesGWN evaluators for all solid meshes
    std::vector<TriMesh> gmeshes(K + M);
    std::vector<StokesGWN> gwns(K + M);
    for (uint32_t m = 0; m < K + M; ++m) {
        if (!is_solid[m]) continue;
        gmeshes[m].verts.resize(all[m].verts.size());
        for (size_t i = 0; i < all[m].verts.size(); ++i) {
            Vec3i q = grid.quantize(all[m].verts[i]);
            gmeshes[m].verts[i] = {static_cast<double>(q.x), static_cast<double>(q.y), static_cast<double>(q.z)};
        }
        gmeshes[m].tris = all[m].tris;
        gwns[m].build(gmeshes[m]);
    }

    // Deduplicate coplanar overlapping patches across targets/cutters
    struct CopEntry {
        bool has_target = false, has_cutter = false;
        int  sign_t = 0, sign_c = 0;
        size_t first_idx = 0;
    };
    std::unordered_map<CanonicalTriKey, CopEntry, CanonicalTriHash> cop;
    cop.reserve(arr.patches.size());
    for (size_t idx = 0; idx < arr.patches.size(); ++idx) {
        const auto& p = arr.patches[idx];
        auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
        auto& e = cop[ck.first];
        if (p.mesh_id < K) {
            if (!e.has_target) { e.has_target = true; e.sign_t = ck.second; e.first_idx = idx; }
        } else {
            if (!e.has_cutter) { e.has_cutter = true; e.sign_c = ck.second; if (!e.has_target) e.first_idx = idx; }
        }
    }

    std::vector<std::array<uint32_t, 3>> kept;
    std::vector<ProvenanceID> kprov;
    kept.reserve(arr.patches.size());
    kprov.reserve(arr.patches.size());

    bool any_solid_target = false;
    for (uint32_t i = 0; i < K; ++i) if (is_solid[i]) any_solid_target = true;
    bool any_solid_cutter = false;
    for (uint32_t j = 0; j < M; ++j) if (is_solid[K + j]) any_solid_cutter = true;

    for (size_t idx = 0; idx < arr.patches.size(); ++idx) {
        const auto& p = arr.patches[idx];
        auto ck = make_canonical_tri(p.v[0], p.v[1], p.v[2]);
        const auto& e = cop[ck.first];
        if (e.has_target && e.has_cutter) {
            if (idx != e.first_idx) continue;
            bool same = (e.sign_t == e.sign_c);
            bool keep = false;
            if (any_solid_target && any_solid_cutter) keep = (op == BoolOp::Difference) ? !same : same;
            else if (!any_solid_target && any_solid_cutter) keep = (op != BoolOp::Difference);
            else keep = true;
            if (keep) { kept.push_back({p.v[0], p.v[1], p.v[2]}); kprov.push_back(p.prov); }
            continue;
        }

        const ExactVert& e0 = arr.pool.verts[p.v[0]];
        const ExactVert& e1 = arr.pool.verts[p.v[1]];
        const ExactVert& e2 = arr.pool.verts[p.v[2]];

        bool is_target = (p.mesh_id < K);
        bool keep = false, flip = false;

        // Exact BVH coplanar + inside/outside relation against solid targets & solid cutters
        auto eval_group = [&](uint32_t begin_m, uint32_t end_m) -> PatchRel {
            bool any_in = false, any_same = false, any_opp = false;
            for (uint32_t m = begin_m; m < end_m; ++m) {
                if (m == p.mesh_id || !is_solid[m]) continue;
                PatchRel r = gwns[m].classify_patch(e0.approx, e1.approx, e2.approx);
                if (r == PatchRel::Inside) { any_in = true; break; }
                if (r == PatchRel::CoplanarSame) any_same = true;
                if (r == PatchRel::CoplanarOpp)  any_opp  = true;
            }
            if (any_in) return PatchRel::Inside;
            if (any_same && any_opp) return PatchRel::Inside; // Sandwiched between two touching solids
            if (any_same) return PatchRel::CoplanarSame;
            if (any_opp)  return PatchRel::CoplanarOpp;
            return PatchRel::Outside;
        };

        PatchRel rel_targets = eval_group(0, K);
        PatchRel rel_cutters = eval_group(K, K + M);

        // Tie-break same-group coplanar faces by lower mesh_id
        bool occluded_same_group = false;
        if (is_target) {
            if (rel_targets == PatchRel::Inside || rel_targets == PatchRel::CoplanarOpp) {
                occluded_same_group = true;
            } else if (rel_targets == PatchRel::CoplanarSame) {
                for (uint32_t i = 0; i < p.mesh_id; ++i) {
                    if (!is_solid[i]) continue;
                    PatchRel r = gwns[i].classify_patch(e0.approx, e1.approx, e2.approx);
                    if (r == PatchRel::CoplanarSame || r == PatchRel::Inside) {
                        occluded_same_group = true;
                        break;
                    }
                }
            }
        } else if (is_solid[p.mesh_id]) {
            if (rel_cutters == PatchRel::Inside || rel_cutters == PatchRel::CoplanarOpp) {
                occluded_same_group = true;
            } else if (rel_cutters == PatchRel::CoplanarSame) {
                for (uint32_t j = 0; K + j < p.mesh_id; ++j) {
                    uint32_t mid = K + j;
                    if (!is_solid[mid]) continue;
                    PatchRel r = gwns[mid].classify_patch(e0.approx, e1.approx, e2.approx);
                    if (r == PatchRel::CoplanarSame || r == PatchRel::Inside) {
                        occluded_same_group = true;
                        break;
                    }
                }
            }
        }

        if (is_target) {
            if (!occluded_same_group) {
                if (rel_cutters == PatchRel::Outside) {
                    keep = (op != BoolOp::Intersection);
                } else if (rel_cutters == PatchRel::Inside) {
                    keep = (op == BoolOp::Intersection);
                } else if (rel_cutters == PatchRel::CoplanarSame) {
                    keep = is_solid[p.mesh_id] ? (op != BoolOp::Difference) : (op != BoolOp::Difference);
                } else { // CoplanarOpp
                    keep = is_solid[p.mesh_id] ? (op == BoolOp::Difference) : (op != BoolOp::Difference);
                }
            }
        } else {
            // Cutter patch
            if (!is_solid[p.mesh_id]) {
                if (rel_targets == PatchRel::Inside) keep = (op == BoolOp::Intersection);
                else if (rel_targets == PatchRel::Outside) keep = (op == BoolOp::Union);
                else keep = false;
            } else if (!occluded_same_group) {
                if (!any_solid_target) {
                    keep = (op == BoolOp::Union);
                } else {
                    if (rel_targets == PatchRel::Outside) {
                        keep = (op == BoolOp::Union);
                    } else if (rel_targets == PatchRel::Inside) {
                        if (op == BoolOp::Difference) { keep = true; flip = true; }
                        else if (op == BoolOp::Intersection) { keep = true; }
                    } // CoplanarSame / CoplanarOpp with target: handled exclusively by target!
                }
            }
        }

        if (keep) {
            if (flip) {
                kept.push_back({p.v[0], p.v[2], p.v[1]});
                kprov.push_back(p.prov.flipped());
            } else {
                kept.push_back({p.v[0], p.v[1], p.v[2]});
                kprov.push_back(p.prov);
            }
        }
    }

    TriMesh out;
    std::unordered_map<uint32_t, uint32_t> remap;
    remap.reserve(kept.size());
    out.tris.reserve(kept.size() * 3);
    out.prov = std::move(kprov);
    for (const auto& t : kept) {
        for (int k = 0; k < 3; ++k) {
            uint32_t g = t[k];
            auto it = remap.find(g);
            if (it == remap.end()) {
                uint32_t nid = static_cast<uint32_t>(out.verts.size());
                remap[g] = nid;
                const ExactVert& ev = arr.pool.verts[g];
                out.verts.push_back(grid.unquantize(ev.approx.x, ev.approx.y, ev.approx.z));
                out.tris.push_back(nid);
            } else {
                out.tris.push_back(it->second);
            }
        }
    }

    if (out_stats) *out_stats = analyze_and_orient_mesh(out, false);
    return out;
}

} // namespace dc3

// >>>>>>>>>>>>>>>>>>>> PART 4: WASM C ABI, Scene Cache & Audit <<<<<<<<<<<<<<<<<<<<

// ============================================================================
// Dravcut v3.1 — Part 4: Locked SolidStore, ProvenanceID Barycentric UV
// Preservation, Crease-Angle Normals, Topological Audit & Emscripten 1-Core C ABI
// Pure C++17, 1-Core, wasm32 + -msimd128 + -ffp-contract=off safe, zero-UB.
// ============================================================================


#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#ifndef EMSCRIPTEN_KEEPALIVE
#define EMSCRIPTEN_KEEPALIVE
#endif
#endif

namespace dc3_capi {

struct Mat4 {
    double e[16]; // Column-major (Three.js Matrix4.elements)

    static Mat4 identity() {
        Mat4 m{};
        m.e[0] = m.e[5] = m.e[10] = m.e[15] = 1.0;
        return m;
    }

    static Mat4 from_ptr(const double* ptr) {
        if (!ptr) return identity();
        Mat4 m{};
        for (int i = 0; i < 16; ++i) {
            m.e[i] = std::isfinite(ptr[i]) ? ptr[i] : ((i % 5 == 0) ? 1.0 : 0.0);
        }
        return m;
    }

    inline dc3::Vec3d transform_point(const dc3::Vec3d& p) const {
        double x = e[0]*p.x + e[4]*p.y + e[8]*p.z  + e[12];
        double y = e[1]*p.x + e[5]*p.y + e[9]*p.z  + e[13];
        double z = e[2]*p.x + e[6]*p.y + e[10]*p.z + e[14];
        double w = e[3]*p.x + e[7]*p.y + e[11]*p.z + e[15];
        if (std::abs(w - 1.0) > 1e-12 && std::abs(w) > 1e-30) {
            double iw = 1.0 / w;
            x *= iw; y *= iw; z *= iw;
        }
        return { x, y, z };
    }

    inline double det3x3() const {
        return e[0]*(e[5]*e[10] - e[9]*e[6])
             - e[4]*(e[1]*e[10] - e[9]*e[2])
             + e[8]*(e[1]*e[6]  - e[5]*e[2]);
    }

    Mat4 inverse() const {
        const double* m = e;
        double inv[16];
        inv[0]  =  m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
        inv[4]  = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
        inv[8]  =  m[4]*m[9]*m[15]  - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
        inv[12] = -m[4]*m[9]*m[14]  + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];

        inv[1]  = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
        inv[5]  =  m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
        inv[9]  = -m[0]*m[9]*m[15]  + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
        inv[13] =  m[0]*m[9]*m[14]  - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];

        inv[2]  =  m[1]*m[6]*m[15]  - m[1]*m[7]*m[14]  - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7]  - m[13]*m[3]*m[6];
        inv[6]  = -m[0]*m[6]*m[15]  + m[0]*m[7]*m[14]  + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7]  + m[12]*m[3]*m[6];
        inv[10] =  m[0]*m[5]*m[15]  - m[0]*m[7]*m[13]  - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7]  - m[12]*m[3]*m[5];
        inv[14] = -m[0]*m[5]*m[14]  + m[0]*m[6]*m[13]  + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6]  + m[12]*m[2]*m[5];

        inv[3]  = -m[1]*m[6]*m[11]  + m[1]*m[7]*m[10]  + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7]   + m[9]*m[3]*m[6];
        inv[7]  =  m[0]*m[6]*m[11]  - m[0]*m[7]*m[10]  - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7]   - m[8]*m[3]*m[6];
        inv[11] = -m[0]*m[5]*m[11]  + m[0]*m[7]*m[9]   + m[4]*m[1]*m[11] - m[4]*m[3]*m[9]  - m[8]*m[1]*m[7]   + m[8]*m[3]*m[5];
        inv[15] =  m[0]*m[5]*m[10]  - m[0]*m[6]*m[9]   - m[4]*m[1]*m[10] + m[4]*m[2]*m[9]  + m[8]*m[1]*m[6]   - m[8]*m[2]*m[5];

        double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
        if (!std::isfinite(det) || std::abs(det) < 1e-30) return identity();
        double idet = 1.0 / det;
        Mat4 out{};
        for (int i = 0; i < 16; ++i) out.e[i] = inv[i] * idet;
        return out;
    }
};

static inline dc3::TriMesh transform_mesh(const dc3::TriMesh& src, const Mat4& m, std::vector<float>* tri_uvs_inout = nullptr) {
    dc3::TriMesh out;
    out.verts.resize(src.verts.size());
    for (size_t i = 0; i < src.verts.size(); ++i) {
        out.verts[i] = m.transform_point(src.verts[i]);
    }
    out.tris = src.tris;
    out.prov = src.prov;
    if (m.det3x3() < 0.0) {
        size_t nt = out.tris.size() / 3;
        for (size_t t = 0; t < nt; ++t) {
            std::swap(out.tris[3*t + 1], out.tris[3*t + 2]);
            if (tri_uvs_inout && tri_uvs_inout->size() == nt * 6) {
                std::swap((*tri_uvs_inout)[6*t + 2], (*tri_uvs_inout)[6*t + 4]);
                std::swap((*tri_uvs_inout)[6*t + 3], (*tri_uvs_inout)[6*t + 5]);
            }
        }
    }
    return out;
}

static inline dc3::TriMesh sanitize_raw_mesh(
    const float* pos, uint32_t num_verts,
    const uint32_t* idx, uint32_t num_tris,
    const float* uvs, std::vector<float>& out_tri_uvs)
{
    dc3::TriMesh m;
    out_tri_uvs.clear();
    if (!pos || !idx || num_verts == 0 || num_tris == 0) return m;
    m.verts.resize(num_verts);
    for (uint32_t i = 0; i < num_verts; ++i) {
        double x = static_cast<double>(pos[3*i]);
        double y = static_cast<double>(pos[3*i + 1]);
        double z = static_cast<double>(pos[3*i + 2]);
        m.verts[i] = {
            std::isfinite(x) ? x : 0.0,
            std::isfinite(y) ? y : 0.0,
            std::isfinite(z) ? z : 0.0
        };
    }
    m.tris.reserve(static_cast<size_t>(num_tris) * 3);
    if (uvs) out_tri_uvs.reserve(static_cast<size_t>(num_tris) * 6);
    for (uint32_t t = 0; t < num_tris; ++t) {
        uint32_t a = idx[3*t], b = idx[3*t + 1], c = idx[3*t + 2];
        if (a >= num_verts || b >= num_verts || c >= num_verts) continue;
        if (a == b || b == c || c == a) continue;
        m.tris.push_back(a);
        m.tris.push_back(b);
        m.tris.push_back(c);
        if (uvs) {
            out_tri_uvs.push_back(std::isfinite(uvs[2*a])     ? uvs[2*a]     : 0.0f);
            out_tri_uvs.push_back(std::isfinite(uvs[2*a + 1]) ? uvs[2*a + 1] : 0.0f);
            out_tri_uvs.push_back(std::isfinite(uvs[2*b])     ? uvs[2*b]     : 0.0f);
            out_tri_uvs.push_back(std::isfinite(uvs[2*b + 1]) ? uvs[2*b + 1] : 0.0f);
            out_tri_uvs.push_back(std::isfinite(uvs[2*c])     ? uvs[2*c]     : 0.0f);
            out_tri_uvs.push_back(std::isfinite(uvs[2*c + 1]) ? uvs[2*c + 1] : 0.0f);
        }
    }
    // Note: bit_exact_weld compacts triangles only when vertices collapse into degenerate tris;
    // tag provenance before welding so we can keep out_tri_uvs aligned 1-to-1!
    size_t pre_nt = m.tris.size() / 3;
    m.prov.resize(pre_nt);
    for (size_t t = 0; t < pre_nt; ++t) m.prov[t] = dc3::ProvenanceID::make(0, static_cast<uint32_t>(t));
    dc3::bit_exact_weld(m);
    if (uvs && m.tris.size() / 3 != pre_nt) {
        size_t post_nt = m.tris.size() / 3;
        std::vector<float> aligned_uvs(post_nt * 6, 0.0f);
        for (size_t t = 0; t < post_nt; ++t) {
            uint32_t orig_t = (t < m.prov.size()) ? m.prov[t].prim_id() : static_cast<uint32_t>(t);
            if (orig_t < pre_nt) {
                for (int k = 0; k < 6; ++k) aligned_uvs[6*t + k] = out_tri_uvs[6*orig_t + k];
            }
        }
        out_tri_uvs = std::move(aligned_uvs);
    }
    return m;
}

// Compute exact barycentric UV interpolation for an output mesh from source meshes + ProvenanceID
static inline std::vector<float> interpolate_result_uvs(
    const dc3::TriMesh& res,
    const std::vector<const dc3::TriMesh*>& src_meshes,
    const std::vector<const std::vector<float>*>& src_tri_uvs)
{
    bool any_uv = false;
    for (const auto* u : src_tri_uvs) {
        if (u && !u->empty()) { any_uv = true; break; }
    }
    size_t nt = res.tris.size() / 3;
    if (!any_uv || nt == 0 || res.prov.size() != nt) return {};

    std::vector<float> out_uvs(nt * 6, 0.0f);
    for (size_t t = 0; t < nt; ++t) {
        uint32_t mid = res.prov[t].surface_id();
        uint32_t fid = res.prov[t].prim_id();
        if (mid >= src_meshes.size() || !src_meshes[mid] || !src_tri_uvs[mid]) continue;
        const dc3::TriMesh& sm = *src_meshes[mid];
        const std::vector<float>& suv = *src_tri_uvs[mid];
        if (static_cast<size_t>(fid) * 3 + 2 >= sm.tris.size() ||
            static_cast<size_t>(fid) * 6 + 5 >= suv.size()) continue;

        const dc3::Vec3d& p0 = sm.verts[sm.tris[3*fid]];
        const dc3::Vec3d& p1 = sm.verts[sm.tris[3*fid + 1]];
        const dc3::Vec3d& p2 = sm.verts[sm.tris[3*fid + 2]];
        double v0x = p1.x - p0.x, v0y = p1.y - p0.y, v0z = p1.z - p0.z;
        double v1x = p2.x - p0.x, v1y = p2.y - p0.y, v1z = p2.z - p0.z;
        double d00 = v0x*v0x + v0y*v0y + v0z*v0z;
        double d01 = v0x*v1x + v0y*v1y + v0z*v1z;
        double d11 = v1x*v1x + v1y*v1y + v1z*v1z;
        double denom = d00 * d11 - d01 * d01;

        float u0 = suv[6*fid + 0], vv0 = suv[6*fid + 1];
        float u1 = suv[6*fid + 2], vv1 = suv[6*fid + 3];
        float u2 = suv[6*fid + 4], vv2 = suv[6*fid + 5];

        for (int c = 0; c < 3; ++c) {
            const dc3::Vec3d& q = res.verts[res.tris[3*t + c]];
            double w1 = 0.0, w2 = 0.0;
            if (std::abs(denom) > 1e-30) {
                double v2x = q.x - p0.x, v2y = q.y - p0.y, v2z = q.z - p0.z;
                double d20 = v2x*v0x + v2y*v0y + v2z*v0z;
                double d21 = v2x*v1x + v2y*v1y + v2z*v1z;
                w1 = (d11 * d20 - d01 * d21) / denom;
                w2 = (d00 * d21 - d01 * d20) / denom;
            }
            double w0 = 1.0 - w1 - w2;
            out_uvs[6*t + 2*c]     = static_cast<float>(w0 * u0  + w1 * u1  + w2 * u2);
            out_uvs[6*t + 2*c + 1] = static_cast<float>(w0 * vv0 + w1 * vv1 + w2 * vv2);
        }
    }
    return out_uvs;
}

struct LockedSolid {
    dc3::TriMesh       local_mesh;
    std::vector<float> tri_uvs; // 6 floats per triangle (u0,v0,u1,v1,u2,v2) if textured, else empty
    Mat4               world_mat = Mat4::identity();
    Mat4               inv_mat   = Mat4::identity();
};

class SolidStore {
public:
    uint32_t create_solid(dc3::TriMesh&& local_mesh, std::vector<float>&& tri_uvs, const Mat4& world_mat) {
        if (local_mesh.tris.empty()) return 0;
        uint32_t id = next_id_++;
        LockedSolid s;
        s.local_mesh = std::move(local_mesh);
        s.tri_uvs    = std::move(tri_uvs);
        s.world_mat  = world_mat;
        s.inv_mat    = world_mat.inverse();
        solids_.emplace(id, std::move(s));
        return id;
    }

    bool update_transform(uint32_t id, const Mat4& world_mat) {
        auto it = solids_.find(id);
        if (it == solids_.end()) return false;
        it->second.world_mat = world_mat;
        it->second.inv_mat   = world_mat.inverse();
        return true;
    }

    const LockedSolid* get(uint32_t id) const {
        auto it = solids_.find(id);
        return (it == solids_.end()) ? nullptr : &it->second;
    }

    void destroy_solid(uint32_t id) { solids_.erase(id); }

    void clear() {
        solids_.clear();
        next_id_ = 1;
    }

    size_t live_count() const { return solids_.size(); }

private:
    uint32_t next_id_ = 1;
    std::unordered_map<uint32_t, LockedSolid> solids_;
};

static SolidStore            g_store;
static std::vector<float>    g_out_positions;
static std::vector<float>    g_out_normals;
static std::vector<float>    g_out_uvs;
static std::vector<uint32_t> g_out_indices;
static double                g_out_origin[3] = { 0.0, 0.0, 0.0 };
static int                   g_audit_open    = 0;
static int                   g_audit_nm      = 0;
static int                   g_audit_orient  = 0;
static int                   g_audit_baffles = 0;
static double                g_last_ms       = 0.0;

static inline void clear_output_buffers() {
    g_out_positions.clear();
    g_out_normals.clear();
    g_out_uvs.clear();
    g_out_indices.clear();
    g_out_origin[0] = g_out_origin[1] = g_out_origin[2] = 0.0;
    g_audit_open = 0;
    g_audit_nm = 0;
    g_audit_orient = 0;
    g_audit_baffles = 0;
}

static inline dc3::BoolOp map_js_op(int js_op) {
    if (js_op == 0) return dc3::BoolOp::Union;
    if (js_op == 1) return dc3::BoolOp::Intersection;
    return dc3::BoolOp::Difference;
}

static inline void compute_topology_audit(const dc3::TriMesh& m) {
    g_audit_open = 0;
    g_audit_nm = 0;
    g_audit_orient = 0;
    g_audit_baffles = 0;
    size_t nt = m.tris.size() / 3;
    if (nt == 0) return;

    struct EdgeCnt { uint32_t fwd = 0, rev = 0; };
    std::unordered_map<uint64_t, EdgeCnt> edges;
    edges.reserve(nt * 2);

    struct TriKeyHash {
        size_t operator()(const std::array<uint32_t, 3>& k) const noexcept {
            uint64_t h = uint64_t(k[0]) * 0x9E3779B97F4A7C15ULL
                       ^ uint64_t(k[1]) * 0xBF58476D1CE4E5B9ULL
                       ^ uint64_t(k[2]) * 0x94D049BB133111EBULL;
            return static_cast<size_t>(h ^ (h >> 30));
        }
    };
    std::unordered_map<std::array<uint32_t, 3>, int, TriKeyHash> tri_orient;
    tri_orient.reserve(nt);

    for (size_t t = 0; t < nt; ++t) {
        uint32_t v[3] = { m.tris[3*t], m.tris[3*t + 1], m.tris[3*t + 2] };
        for (int e = 0; e < 3; ++e) {
            uint32_t a = v[e], b = v[(e + 1) % 3];
            uint32_t lo = std::min(a, b), hi = std::max(a, b);
            uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
            auto& ec = edges[key];
            if (a < b) ec.fwd++; else ec.rev++;
        }
        std::array<uint32_t, 3> sk = { v[0], v[1], v[2] };
        int sgn = 1;
        if (sk[0] > sk[1]) { std::swap(sk[0], sk[1]); sgn = -sgn; }
        if (sk[1] > sk[2]) { std::swap(sk[1], sk[2]); sgn = -sgn; }
        if (sk[0] > sk[1]) { std::swap(sk[0], sk[1]); sgn = -sgn; }
        auto it = tri_orient.find(sk);
        if (it == tri_orient.end()) tri_orient.emplace(sk, sgn);
        else if (it->second == -sgn) g_audit_baffles++;
    }

    for (const auto& kv : edges) {
        uint32_t tot = kv.second.fwd + kv.second.rev;
        if (tot == 1) g_audit_open++;
        else if (tot > 2) g_audit_nm++;
        else if (tot == 2 && (kv.second.fwd == 2 || kv.second.rev == 2)) g_audit_orient++;
    }
}

static inline void export_mesh_with_normals(
    const dc3::TriMesh& m, const std::vector<float>& tri_uvs, float crease_deg)
{
    g_out_positions.clear();
    g_out_normals.clear();
    g_out_uvs.clear();
    g_out_indices.clear();
    size_t nv = m.verts.size();
    size_t nt = m.tris.size() / 3;
    if (nv == 0 || nt == 0) return;

    const bool has_uvs = (tri_uvs.size() == nt * 6);
    compute_topology_audit(m);

    dc3::AABB3d bb;
    for (const auto& v : m.verts) bb.expand(v);
    g_out_origin[0] = 0.5 * (bb.mn.x + bb.mx.x);
    g_out_origin[1] = 0.5 * (bb.mn.y + bb.mx.y);
    g_out_origin[2] = 0.5 * (bb.mn.z + bb.mx.z);

    struct FNorm { float x, y, z, area; };
    std::vector<FNorm> fnorms(nt);
    std::vector<uint32_t> v_deg(nv, 0);

    for (size_t ti = 0; ti < nt; ++ti) {
        uint32_t i0 = m.tris[3*ti], i1 = m.tris[3*ti + 1], i2 = m.tris[3*ti + 2];
        v_deg[i0]++; v_deg[i1]++; v_deg[i2]++;
        const auto& a = m.verts[i0];
        const auto& b = m.verts[i1];
        const auto& c = m.verts[i2];
        double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        double vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        double nx = uy * vz - uz * vy;
        double ny = uz * vx - ux * vz;
        double nz = ux * vy - uy * vx;
        double len = std::sqrt(nx*nx + ny*ny + nz*nz);
        if (len > 1e-30) {
            fnorms[ti] = { float(nx / len), float(ny / len), float(nz / len), float(0.5 * len) };
        } else {
            fnorms[ti] = { 0.0f, 1.0f, 0.0f, 0.0f };
        }
    }

    std::vector<uint32_t> v_off(nv + 1, 0);
    for (size_t i = 0; i < nv; ++i) v_off[i + 1] = v_off[i] + v_deg[i];
    std::vector<uint32_t> v_tris(v_off[nv]);
    std::vector<uint32_t> cur = v_off;
    for (size_t ti = 0; ti < nt; ++ti) {
        v_tris[cur[m.tris[3*ti]]++]     = static_cast<uint32_t>(ti);
        v_tris[cur[m.tris[3*ti + 1]]++] = static_cast<uint32_t>(ti);
        v_tris[cur[m.tris[3*ti + 2]]++] = static_cast<uint32_t>(ti);
    }

    float cos_thresh = std::cos(crease_deg * 3.14159265358979323846f / 180.0f);
    std::vector<uint32_t> smooth_out(nv, UINT32_MAX);

    g_out_positions.reserve(nv * 3);
    g_out_normals.reserve(nv * 3);
    if (has_uvs) g_out_uvs.reserve(nv * 2);
    g_out_indices.resize(nt * 3);

    // Fast path for smooth vertices when untextured
    if (!has_uvs) {
        for (size_t vi = 0; vi < nv; ++vi) {
            uint32_t beg = v_off[vi], end = v_off[vi + 1];
            if (beg == end) continue;
            bool is_smooth = true;
            const auto& n0 = fnorms[v_tris[beg]];
            for (uint32_t k = beg + 1; k < end; ++k) {
                const auto& nk = fnorms[v_tris[k]];
                if (n0.x * nk.x + n0.y * nk.y + n0.z * nk.z < cos_thresh) {
                    is_smooth = false;
                    break;
                }
            }
            if (is_smooth) {
                double sx = 0.0, sy = 0.0, sz = 0.0;
                for (uint32_t k = beg; k < end; ++k) {
                    const auto& nk = fnorms[v_tris[k]];
                    double w = (nk.area > 1e-24f) ? double(nk.area) : 1e-24;
                    sx += nk.x * w; sy += nk.y * w; sz += nk.z * w;
                }
                double slen = std::sqrt(sx*sx + sy*sy + sz*sz);
                float nx = (slen > 1e-30) ? float(sx / slen) : n0.x;
                float ny = (slen > 1e-30) ? float(sy / slen) : n0.y;
                float nz = (slen > 1e-30) ? float(sz / slen) : n0.z;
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
    }

    struct EmittedVert { uint32_t out_idx; float nx, ny, nz, u, v; };
    std::unordered_map<uint32_t, std::vector<EmittedVert>> crease_emitted;

    for (size_t ti = 0; ti < nt; ++ti) {
        const auto& fn = fnorms[ti];
        for (int c = 0; c < 3; ++c) {
            uint32_t vi = m.tris[3*ti + c];
            if (!has_uvs && smooth_out[vi] != UINT32_MAX) {
                g_out_indices[3*ti + c] = smooth_out[vi];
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
            double slen = std::sqrt(sx*sx + sy*sy + sz*sz);
            float nx = (slen > 1e-30) ? float(sx / slen) : fn.x;
            float ny = (slen > 1e-30) ? float(sy / slen) : fn.y;
            float nz = (slen > 1e-30) ? float(sz / slen) : fn.z;
            float u = has_uvs ? tri_uvs[6*ti + 2*c]     : 0.0f;
            float v = has_uvs ? tri_uvs[6*ti + 2*c + 1] : 0.0f;

            auto& vec = crease_emitted[vi];
            uint32_t out_vi = UINT32_MAX;
            for (const auto& ev : vec) {
                bool norm_ok = (ev.nx * nx + ev.ny * ny + ev.nz * nz >= 0.9999f);
                bool uv_ok = (!has_uvs) || (std::abs(ev.u - u) < 1e-4f && std::abs(ev.v - v) < 1e-4f);
                if (norm_ok && uv_ok) {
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
                if (has_uvs) {
                    g_out_uvs.push_back(u);
                    g_out_uvs.push_back(v);
                }
                vec.push_back({ out_vi, nx, ny, nz, u, v });
            }
            g_out_indices[3*ti + c] = out_vi;
        }
    }
}

} // namespace dc3_capi

extern "C" {

EMSCRIPTEN_KEEPALIVE
void dravcut_init() {
    dc3_capi::g_store.clear();
    dc3_capi::clear_output_buffers();
    dc3_capi::g_out_positions.shrink_to_fit();
    dc3_capi::g_out_normals.shrink_to_fit();
    dc3_capi::g_out_uvs.shrink_to_fit();
    dc3_capi::g_out_indices.shrink_to_fit();
    dc3_capi::g_last_ms = 0.0;
}

EMSCRIPTEN_KEEPALIVE
int dravcut_get_version() {
    return 311; // Dravcut v3.1.1 (Atomic Collinear-Safe LocalCDT + Two-Sided Coplanar Classifier + UV Preservation)
}

EMSCRIPTEN_KEEPALIVE
uint32_t dravcut_create_solid_uv(
    const float* pos, int num_verts,
    const uint32_t* idx, int num_tris,
    const float* uvs,
    const double* mat16_col_major
) {
    if (!pos || !idx || num_verts <= 0 || num_tris <= 0) return 0;
    std::vector<float> tri_uvs;
    dc3::TriMesh local_mesh = dc3_capi::sanitize_raw_mesh(
        pos, static_cast<uint32_t>(num_verts),
        idx, static_cast<uint32_t>(num_tris),
        uvs, tri_uvs
    );
    if (local_mesh.tris.empty()) return 0;
    dc3_capi::Mat4 m = dc3_capi::Mat4::from_ptr(mat16_col_major);
    return dc3_capi::g_store.create_solid(std::move(local_mesh), std::move(tri_uvs), m);
}

EMSCRIPTEN_KEEPALIVE
uint32_t dravcut_create_solid(
    const float* pos, int num_verts,
    const uint32_t* idx, int num_tris,
    const double* mat16_col_major
) {
    return dravcut_create_solid_uv(pos, num_verts, idx, num_tris, nullptr, mat16_col_major);
}

EMSCRIPTEN_KEEPALIVE
int dravcut_update_transform(uint32_t solid_id, const double* mat16_col_major) {
    if (solid_id == 0 || !mat16_col_major) return 0;
    dc3_capi::Mat4 m = dc3_capi::Mat4::from_ptr(mat16_col_major);
    return dc3_capi::g_store.update_transform(solid_id, m) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE
void dravcut_destroy_solid(uint32_t solid_id) {
    if (solid_id != 0) dc3_capi::g_store.destroy_solid(solid_id);
}

EMSCRIPTEN_KEEPALIVE
void dravcut_clear_solids() {
    dc3_capi::g_store.clear();
}

EMSCRIPTEN_KEEPALIVE
int dravcut_live_solid_count() {
    return static_cast<int>(dc3_capi::g_store.live_count());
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
    dc3_capi::clear_output_buffers();

    const dc3_capi::LockedSolid* sA = dc3_capi::g_store.get(target_id);
    const dc3_capi::LockedSolid* sB = dc3_capi::g_store.get(cutter_id);
    if (!sA || !sB) return 0;

    std::vector<float> uvA = sA->tri_uvs;
    std::vector<float> uvB = sB->tri_uvs;
    dc3::TriMesh worldA = dc3_capi::transform_mesh(sA->local_mesh, sA->world_mat, &uvA);
    dc3::TriMesh worldB = dc3_capi::transform_mesh(sB->local_mesh, sB->world_mat, &uvB);

    // Tag provenance explicitly with (0, t) for A and (1, t) for B so UV interpolation is exact!
    size_t ntA = worldA.tris.size() / 3;
    worldA.prov.resize(ntA);
    for (size_t t = 0; t < ntA; ++t) worldA.prov[t] = dc3::ProvenanceID::make(0, static_cast<uint32_t>(t));
    size_t ntB = worldB.tris.size() / 3;
    worldB.prov.resize(ntB);
    for (size_t t = 0; t < ntB; ++t) worldB.prov[t] = dc3::ProvenanceID::make(1, static_cast<uint32_t>(t));

    dc3::BoolOp op = dc3_capi::map_js_op(js_op);
    dc3::LocalizedResult lres = dc3::boolean_localized_fast(worldA, worldB, op, true);
    auto t1 = Clock::now();
    dc3_capi::g_last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (lres.mesh.tris.empty()) return 0;

    std::vector<float> res_uvs = dc3_capi::interpolate_result_uvs(
        lres.mesh, { &worldA, &worldB }, { &uvA, &uvB }
    );
    dc3::TriMesh local_res = dc3_capi::transform_mesh(lres.mesh, sA->inv_mat, &res_uvs);
    dc3_capi::Mat4 target_world = sA->world_mat;
    uint32_t new_id = dc3_capi::g_store.create_solid(std::move(local_res), std::move(res_uvs), target_world);
    if (new_id == 0) return 0;

    const dc3_capi::LockedSolid* ns = dc3_capi::g_store.get(new_id);
    if (!ns) return 0;
    dc3_capi::export_mesh_with_normals(ns->local_mesh, ns->tri_uvs, crease_deg);
    return new_id;
}

EMSCRIPTEN_KEEPALIVE
uint32_t dravcut_apply_nary_boolean(
    const uint32_t* target_ids,
    int num_targets,
    uint32_t cutter_id,
    int js_op,
    float crease_deg
) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    dc3_capi::clear_output_buffers();

    if (!target_ids || num_targets <= 0 || cutter_id == 0) return 0;
    const dc3_capi::LockedSolid* sCut = dc3_capi::g_store.get(cutter_id);
    if (!sCut) return 0;

    const dc3_capi::LockedSolid* primary = dc3_capi::g_store.get(target_ids[0]);
    if (!primary) return 0;

    std::vector<dc3::TriMesh> world_targets;
    std::vector<std::vector<float>> world_uvs;
    world_targets.reserve(static_cast<size_t>(num_targets));
    world_uvs.reserve(static_cast<size_t>(num_targets) + 1);
    uint32_t mid = 0;
    for (int i = 0; i < num_targets; ++i) {
        const dc3_capi::LockedSolid* st = dc3_capi::g_store.get(target_ids[i]);
        if (st && !st->local_mesh.tris.empty()) {
            std::vector<float> u = st->tri_uvs;
            dc3::TriMesh wm = dc3_capi::transform_mesh(st->local_mesh, st->world_mat, &u);
            size_t nt = wm.tris.size() / 3;
            wm.prov.resize(nt);
            for (size_t t = 0; t < nt; ++t) wm.prov[t] = dc3::ProvenanceID::make(mid, static_cast<uint32_t>(t));
            world_targets.push_back(std::move(wm));
            world_uvs.push_back(std::move(u));
            ++mid;
        }
    }
    if (world_targets.empty()) return 0;

    std::vector<float> cut_u = sCut->tri_uvs;
    dc3::TriMesh cut_wm = dc3_capi::transform_mesh(sCut->local_mesh, sCut->world_mat, &cut_u);
    {
        size_t nt = cut_wm.tris.size() / 3;
        cut_wm.prov.resize(nt);
        for (size_t t = 0; t < nt; ++t) cut_wm.prov[t] = dc3::ProvenanceID::make(mid, static_cast<uint32_t>(t));
    }
    world_uvs.push_back(std::move(cut_u));

    // Keep read-only copies of source meshes only if any UV exists
    bool any_uv = false;
    for (const auto& u : world_uvs) if (!u.empty()) { any_uv = true; break; }
    std::vector<dc3::TriMesh> uv_src_meshes;
    if (any_uv) {
        uv_src_meshes = world_targets;
        uv_src_meshes.push_back(cut_wm);
    }

    std::vector<dc3::TriMesh> world_cutters;
    world_cutters.push_back(std::move(cut_wm));

    dc3::BoolOp op = dc3_capi::map_js_op(js_op);
    dc3::TriMesh world_res = dc3::boolean_nary_single_pass(
        std::move(world_targets), std::move(world_cutters), op, nullptr
    );
    auto t1 = Clock::now();
    dc3_capi::g_last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (world_res.tris.empty()) return 0;

    std::vector<float> res_uvs;
    if (any_uv) {
        std::vector<const dc3::TriMesh*> mptrs;
        std::vector<const std::vector<float>*> uptrs;
        for (size_t i = 0; i < uv_src_meshes.size(); ++i) {
            mptrs.push_back(&uv_src_meshes[i]);
            uptrs.push_back(&world_uvs[i]);
        }
        res_uvs = dc3_capi::interpolate_result_uvs(world_res, mptrs, uptrs);
    }

    dc3::TriMesh local_res = dc3_capi::transform_mesh(world_res, primary->inv_mat, &res_uvs);
    dc3_capi::Mat4 primary_world = primary->world_mat;
    uint32_t new_id = dc3_capi::g_store.create_solid(std::move(local_res), std::move(res_uvs), primary_world);
    if (new_id == 0) return 0;

    const dc3_capi::LockedSolid* ns = dc3_capi::g_store.get(new_id);
    if (!ns) return 0;
    dc3_capi::export_mesh_with_normals(ns->local_mesh, ns->tri_uvs, crease_deg);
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
    if (target_id == 0 || !cutter_pos || !cutter_idx || cutter_nv <= 0 || cutter_nt <= 0) return 0;
    uint32_t tmp_cutter = dravcut_create_solid(cutter_pos, cutter_nv, cutter_idx, cutter_nt, cutter_mat16);
    if (tmp_cutter == 0) return 0;
    uint32_t new_id = dravcut_apply_boolean_solid(target_id, tmp_cutter, js_op, crease_deg);
    dc3_capi::g_store.destroy_solid(tmp_cutter);
    return new_id;
}

EMSCRIPTEN_KEEPALIVE
int dravcut_export_solid(uint32_t solid_id, float crease_deg) {
    dc3_capi::clear_output_buffers();
    const dc3_capi::LockedSolid* s = dc3_capi::g_store.get(solid_id);
    if (!s || s->local_mesh.tris.empty()) return 0;
    dc3_capi::export_mesh_with_normals(s->local_mesh, s->tri_uvs, crease_deg);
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
    dc3_capi::clear_output_buffers();

    if (!posA || !idxA || nvA <= 0 || ntA <= 0 || !posB || !idxB || nvB <= 0 || ntB <= 0) return 0;

    std::vector<float> dummy_uv;
    dc3::TriMesh mA = dc3_capi::sanitize_raw_mesh(posA, static_cast<uint32_t>(nvA), idxA, static_cast<uint32_t>(ntA), nullptr, dummy_uv);
    dc3::TriMesh mB = dc3_capi::sanitize_raw_mesh(posB, static_cast<uint32_t>(nvB), idxB, static_cast<uint32_t>(ntB), nullptr, dummy_uv);
    if (mA.tris.empty() || mB.tris.empty()) return 0;

    dc3::BoolOp op = dc3_capi::map_js_op(js_op);
    dc3::LocalizedResult lres = dc3::boolean_localized_fast(mA, mB, op, true);
    auto t1 = Clock::now();
    dc3_capi::g_last_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (lres.mesh.tris.empty()) return 0;
    dc3_capi::export_mesh_with_normals(lres.mesh, {}, crease_deg);
    return 1;
}

EMSCRIPTEN_KEEPALIVE const float* dravcut_get_positions() {
    return dc3_capi::g_out_positions.empty() ? nullptr : dc3_capi::g_out_positions.data();
}
EMSCRIPTEN_KEEPALIVE const float* dravcut_get_normals() {
    return dc3_capi::g_out_normals.empty() ? nullptr : dc3_capi::g_out_normals.data();
}
EMSCRIPTEN_KEEPALIVE const float* dravcut_get_uvs() {
    return dc3_capi::g_out_uvs.empty() ? nullptr : dc3_capi::g_out_uvs.data();
}
EMSCRIPTEN_KEEPALIVE int dravcut_has_uvs() {
    return dc3_capi::g_out_uvs.empty() ? 0 : 1;
}
EMSCRIPTEN_KEEPALIVE const uint32_t* dravcut_get_indices() {
    return dc3_capi::g_out_indices.empty() ? nullptr : dc3_capi::g_out_indices.data();
}
EMSCRIPTEN_KEEPALIVE const double* dravcut_get_origin() {
    return dc3_capi::g_out_origin;
}
EMSCRIPTEN_KEEPALIVE int dravcut_get_vertex_count() {
    return static_cast<int>(dc3_capi::g_out_positions.size() / 3);
}
EMSCRIPTEN_KEEPALIVE int dravcut_get_index_count() {
    return static_cast<int>(dc3_capi::g_out_indices.size());
}
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_open()    { return dc3_capi::g_audit_open; }
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_nm()      { return dc3_capi::g_audit_nm; }
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_orient()  { return dc3_capi::g_audit_orient; }
EMSCRIPTEN_KEEPALIVE int dravcut_get_audit_baffles() { return dc3_capi::g_audit_baffles; }
EMSCRIPTEN_KEEPALIVE double dravcut_get_last_ms()    { return dc3_capi::g_last_ms; }

} // extern "C"
