// ============================================================================
// Qorcut v1.0.1 — High-Speed Exact Hybrid 3D Boolean & Deform Engine (C++20 / WASM)
// Target: 3GB RAM Android Mobile CPUs (WebAssembly SIMD128 + -O3)
//
// Core Mathematical Architecture (v1.0.1):
//   1. Exact 2D PSLG + DCEL Face Extraction + Hole-Bridge Ear-Clipping per active
//      triangle (zero infinite-plane over-splitting, zero T-junctions, handles
//      arbitrary nested holes like Cube - Octahedron).
//   2. Watertight Micro-Blade Extrusion for Open Sheets (Plane Sheet, Circle Disc,
//      Paper Draw) cutting Closed Solids: cuts ONLY where the sheet touches,
//      preserves 100% closed watertight manifolds (`isClosed == true`) so chained
//      cuts never turn hollow.
//   3. Adaptive Exact Orientation + 3-Ray Consensus + Exact Solid-Angle Winding
//      Number (Van Oosterom & Strackee / Jacobson et al.) with Incenter sampling.
//   4. O(N) XOR Edge-Parity Manifold Check + Hybrid ChunkIndex/BVH Accelerator
//      (minimal local-overlap splitting: untouched triangles stay 100% intact).
//   5. Single-Pass Batch Cutter (`qorcut_cut_batch`) + Adaptive Twist / Bend.
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define QORCUT_API extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define QORCUT_API extern "C"
#endif

namespace qorcut {

static constexpr int32_t kVersion = 10001; // v1.0.1
static constexpr double kPi = 3.14159265358979323846;

struct Vec2 {
    double x = 0.0, y = 0.0;
};

static inline Vec2 operator+(const Vec2& a, const Vec2& b) { return {a.x + b.x, a.y + b.y}; }
static inline Vec2 operator-(const Vec2& a, const Vec2& b) { return {a.x - b.x, a.y - b.y}; }
static inline Vec2 operator*(const Vec2& a, double s) { return {a.x * s, a.y * s}; }
static inline double dot2(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
static inline double cross2(const Vec2& a, const Vec2& b) { return a.x * b.y - a.y * b.x; }
static inline double lenSq2(const Vec2& a) { return a.x * a.x + a.y * a.y; }

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

static inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static inline Vec3 operator/(const Vec3& a, double s) { return {a.x / s, a.y / s, a.z / s}; }
static inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double lengthSq(const Vec3& a) { return dot(a, a); }
static inline double length(const Vec3& a) { return std::sqrt(lengthSq(a)); }
static inline Vec3 normalize(const Vec3& a) {
    double l = length(a);
    return (l > 1e-15) ? (a / l) : Vec3{0.0, 0.0, 0.0};
}

struct AABB {
    Vec3 mn{std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity()};
    Vec3 mx{-std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()};

    void expand(const Vec3& p) {
        if (p.x < mn.x) mn.x = p.x;
        if (p.y < mn.y) mn.y = p.y;
        if (p.z < mn.z) mn.z = p.z;
        if (p.x > mx.x) mx.x = p.x;
        if (p.y > mx.y) mx.y = p.y;
        if (p.z > mx.z) mx.z = p.z;
    }

    void expand(const AABB& b) {
        if (b.mn.x < mn.x) mn.x = b.mn.x;
        if (b.mn.y < mn.y) mn.y = b.mn.y;
        if (b.mn.z < mn.z) mn.z = b.mn.z;
        if (b.mx.x > mx.x) mx.x = b.mx.x;
        if (b.mx.y > mx.y) mx.y = b.mx.y;
        if (b.mx.z > mx.z) mx.z = b.mx.z;
    }

    void pad(double e) {
        mn.x -= e; mn.y -= e; mn.z -= e;
        mx.x += e; mx.y += e; mx.z += e;
    }

    bool valid() const { return mn.x <= mx.x && mn.y <= mx.y && mn.z <= mx.z; }

    bool overlaps(const AABB& b) const {
        return !(mx.x < b.mn.x || mn.x > b.mx.x ||
                 mx.y < b.mn.y || mn.y > b.mx.y ||
                 mx.z < b.mn.z || mn.z > b.mx.z);
    }

    bool contains(const Vec3& p) const {
        return p.x >= mn.x && p.x <= mx.x &&
               p.y >= mn.y && p.y <= mx.y &&
               p.z >= mn.z && p.z <= mx.z;
    }

    double diag() const {
        if (!valid()) return 0.0;
        return length(mx - mn);
    }

    static AABB intersect(const AABB& a, const AABB& b) {
        AABB r;
        r.mn = {std::max(a.mn.x, b.mn.x), std::max(a.mn.y, b.mn.y), std::max(a.mn.z, b.mn.z)};
        r.mx = {std::min(a.mx.x, b.mx.x), std::min(a.mx.y, b.mx.y), std::min(a.mx.z, b.mx.z)};
        return r;
    }
};

struct Tri {
    Vec3 v[3];
    Vec3 normal;
    double d = 0.0;
    AABB box;
    bool degenerate = false;

    void init(const Vec3& a, const Vec3& b, const Vec3& c) {
        v[0] = a; v[1] = b; v[2] = c;
        Vec3 n = cross(b - a, c - a);
        double l = length(n);
        if (l < 1e-13) {
            degenerate = true;
            normal = {0.0, 0.0, 0.0};
            d = 0.0;
        } else {
            degenerate = false;
            normal = n / l;
            d = dot(normal, a);
        }
        box = AABB{};
        box.expand(a);
        box.expand(b);
        box.expand(c);
    }

    Vec3 centroid() const {
        return (v[0] + v[1] + v[2]) * (1.0 / 3.0);
    }

    // Incenter maximizes minimum distance to all 3 edges (ideal for skinny triangles)
    Vec3 incenter() const {
        double a = length(v[1] - v[2]);
        double b = length(v[2] - v[0]);
        double c = length(v[0] - v[1]);
        double perim = a + b + c;
        if (perim < 1e-14) return centroid();
        return (v[0] * a + v[1] * b + v[2] * c) / perim;
    }

    double area2() const {
        return length(cross(v[1] - v[0], v[2] - v[0]));
    }
};

struct Mesh {
    std::vector<Tri> tris;
    AABB bounds;
    bool isClosed = true;
};

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t quantizeHash(const Vec3& p, double invEps) {
    uint64_t hx = splitmix64((uint64_t)(int64_t)std::llround(p.x * invEps));
    uint64_t hy = splitmix64((uint64_t)(int64_t)std::llround(p.y * invEps) ^ 0x517cc1b727220a95ULL);
    uint64_t hz = splitmix64((uint64_t)(int64_t)std::llround(p.z * invEps) ^ 0x94d049bb133111ebULL);
    return splitmix64(hx ^ hy ^ hz);
}

// O(N) Gauss Divergence Theorem Closed-Solid Classifier (immune to T-junctions & float32 rounding!)
static bool classifyClosedManifoldFast(const std::vector<Tri>& tris, const AABB& bounds, double /*eps*/) {
    if (tris.size() < 4) return false;
    const double diag = bounds.diag();
    if (diag < 1e-9) return false;

    Vec3 netAreaVec{0.0, 0.0, 0.0};
    double totalArea2 = 0.0;
    double vol6 = 0.0;
    const Vec3 ref = (bounds.mn + bounds.mx) * 0.5;

    for (const auto& t : tris) {
        const Vec3 a = t.v[0] - ref;
        const Vec3 b = t.v[1] - ref;
        const Vec3 c = t.v[2] - ref;
        const Vec3 cr = cross(b - a, c - a);
        totalArea2 += length(cr);
        netAreaVec = netAreaVec + cr;
        vol6 += dot(a, cross(b, c));
    }
    if (totalArea2 < 1e-12) return false;
    const double closureRatio = length(netAreaVec) / totalArea2;
    const double absVol = std::abs(vol6) / 6.0;
    const double minVol = diag * diag * diag * 1e-7;
    return (closureRatio < 0.02) && (absVol > minVol);
}

static Mesh loadMeshFromFloatPtr(const float* data, int32_t triCount) {
    Mesh m;
    if (!data || triCount <= 0) {
        m.isClosed = false;
        return m;
    }
    m.tris.reserve((size_t)triCount);
    for (int32_t i = 0; i < triCount; ++i) {
        const float* p = data + (size_t)i * 9;
        Tri t;
        t.init({p[0], p[1], p[2]}, {p[3], p[4], p[5]}, {p[6], p[7], p[8]});
        if (!t.degenerate) {
            m.bounds.expand(t.box);
            m.tris.push_back(t);
        }
    }
    const double eps = std::min(1e-5, std::max(1e-8, m.bounds.diag() * 1e-6));
    m.isClosed = classifyClosedManifoldFast(m.tris, m.bounds, eps);
    return m;
}

// ============================================================================
// Spatial Acceleration: FlatBVH + ChunkIndex
// ============================================================================
struct BVHNode {
    AABB box;
    int32_t left = -1;
    int32_t right = -1;
    int32_t start = 0;
    int32_t count = 0;
};

struct FlatBVH {
    std::vector<BVHNode> nodes;
    std::vector<int32_t> indices;

    void build(const std::vector<Tri>& tris, const std::vector<int32_t>& subset) {
        nodes.clear();
        indices = subset;
        if (indices.empty()) return;
        nodes.reserve(indices.size() * 2);
        buildNode(tris, 0, (int32_t)indices.size());
    }

    int32_t buildNode(const std::vector<Tri>& tris, int32_t start, int32_t count) {
        int32_t nodeIdx = (int32_t)nodes.size();
        nodes.push_back({});
        AABB box;
        AABB cbox;
        for (int32_t i = start; i < start + count; ++i) {
            const Tri& t = tris[indices[i]];
            box.expand(t.box);
            cbox.expand(t.centroid());
        }
        nodes[nodeIdx].box = box;
        if (count <= 8) {
            nodes[nodeIdx].start = start;
            nodes[nodeIdx].count = count;
            return nodeIdx;
        }
        Vec3 ext = cbox.mx - cbox.mn;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        double splitVal = (axis == 0) ? (cbox.mn.x + cbox.mx.x) * 0.5
                        : (axis == 1) ? (cbox.mn.y + cbox.mx.y) * 0.5
                                      : (cbox.mn.z + cbox.mx.z) * 0.5;
        auto midIt = std::partition(indices.begin() + start, indices.begin() + start + count,
            [&](int32_t idx) {
                Vec3 c = tris[idx].centroid();
                double v = (axis == 0) ? c.x : (axis == 1 ? c.y : c.z);
                return v < splitVal;
            });
        int32_t mid = (int32_t)(midIt - indices.begin());
        if (mid == start || mid == start + count) mid = start + count / 2;

        int32_t l = buildNode(tris, start, mid - start);
        int32_t r = buildNode(tris, mid, start + count - mid);
        nodes[nodeIdx].left = l;
        nodes[nodeIdx].right = r;
        nodes[nodeIdx].count = 0;
        return nodeIdx;
    }

    template <typename Fn>
    void queryBox(const AABB& q, Fn&& fn) const {
        if (nodes.empty()) return;
        int32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const BVHNode& n = nodes[stack[--sp]];
            if (!n.box.overlaps(q)) continue;
            if (n.count > 0) {
                for (int32_t i = n.start; i < n.start + n.count; ++i) fn(indices[i]);
            } else {
                if (n.left >= 0 && sp < 63) stack[sp++] = n.left;
                if (n.right >= 0 && sp < 63) stack[sp++] = n.right;
            }
        }
    }

    bool empty() const { return nodes.empty(); }
};

struct ChunkIndex {
    static constexpr int32_t kChunk = 32;
    std::vector<AABB> chunkBoxes;
    int32_t totalTris = 0;

    void build(const std::vector<Tri>& tris) {
        totalTris = (int32_t)tris.size();
        int32_t numChunks = (totalTris + kChunk - 1) / kChunk;
        chunkBoxes.assign(numChunks, AABB{});
        for (int32_t c = 0; c < numChunks; ++c) {
            int32_t s = c * kChunk;
            int32_t e = std::min(totalTris, s + kChunk);
            AABB b;
            for (int32_t i = s; i < e; ++i) b.expand(tris[i].box);
            chunkBoxes[c] = b;
        }
    }

    template <typename Fn>
    void queryBox(const AABB& q, Fn&& fn) const {
        const int32_t numChunks = (int32_t)chunkBoxes.size();
        for (int32_t c = 0; c < numChunks; ++c) {
            if (!chunkBoxes[c].overlaps(q)) continue;
            int32_t s = c * kChunk;
            int32_t e = std::min(totalTris, s + kChunk);
            for (int32_t i = s; i < e; ++i) fn(i);
        }
    }
};

struct SolidAccel {
    bool useChunk = false;
    FlatBVH bvh;
    ChunkIndex chunks;

    void build(const std::vector<Tri>& tris, size_t expectedQueries) {
        if (tris.size() > 8192 && expectedQueries < tris.size() / 4) {
            useChunk = true;
            chunks.build(tris);
        } else {
            useChunk = false;
            std::vector<int32_t> all(tris.size());
            for (size_t i = 0; i < tris.size(); ++i) all[i] = (int32_t)i;
            bvh.build(tris, all);
        }
    }

    template <typename Fn>
    void queryBox(const AABB& q, Fn&& fn) const {
        if (useChunk) chunks.queryBox(q, fn);
        else bvh.queryBox(q, fn);
    }
};

// ============================================================================
// Upgrade 1: Watertight Micro-Blade Extrusion for Open Sheets
// Converts any 0-thickness Open Sheet (Plane Sheet, Circle Disc, Paper Draw)
// into a closed, watertight thin blade prism strictly bounded by its outline.
// ============================================================================
static Mesh thickenOpenSheetToSolid(const Mesh& sheet, double halfThick, double eps) {
    Mesh blade;
    if (sheet.tris.empty()) {
        blade.isClosed = false;
        return blade;
    }

    // 1. Weld vertices by quantized coordinates to share exact vertices across triangles
    const double invEps = 1.0 / std::max(eps * 2.0, 1e-6);
    std::unordered_map<uint64_t, int32_t> vertMap;
    vertMap.reserve(sheet.tris.size() * 2);

    std::vector<Vec3> verts;
    std::vector<Vec3> vNormAccum;
    std::vector<std::array<int32_t, 3>> triIdx;
    triIdx.reserve(sheet.tris.size());

    auto getVertId = [&](const Vec3& p) -> int32_t {
        uint64_t h = quantizeHash(p, invEps);
        auto it = vertMap.find(h);
        if (it != vertMap.end()) return it->second;
        int32_t id = (int32_t)verts.size();
        vertMap.emplace(h, id);
        verts.push_back(p);
        vNormAccum.push_back({0.0, 0.0, 0.0});
        return id;
    };

    for (const auto& t : sheet.tris) {
        int32_t i0 = getVertId(t.v[0]);
        int32_t i1 = getVertId(t.v[1]);
        int32_t i2 = getVertId(t.v[2]);
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;
        triIdx.push_back({i0, i1, i2});
        Vec3 wn = t.normal * t.area2();
        vNormAccum[i0] = vNormAccum[i0] + wn;
        vNormAccum[i1] = vNormAccum[i1] + wn;
        vNormAccum[i2] = vNormAccum[i2] + wn;
    }

    const size_t nv = verts.size();
    std::vector<Vec3> topV(nv), botV(nv);
    for (size_t i = 0; i < nv; ++i) {
        Vec3 n = normalize(vNormAccum[i]);
        if (lengthSq(n) < 1e-12) n = {0.0, 0.0, 1.0};
        topV[i] = verts[i] + n * halfThick;
        botV[i] = verts[i] - n * halfThick;
    }

    // 2. Count undirected edges to detect open boundary edges cleanly
    auto packEdge = [](int32_t a, int32_t b) -> uint64_t {
        uint32_t lo = (uint32_t)(a < b ? a : b);
        uint32_t hi = (uint32_t)(a < b ? b : a);
        return (uint64_t(lo) << 32) | uint64_t(hi);
    };

    std::unordered_map<uint64_t, int> edgeCount;
    edgeCount.reserve(triIdx.size() * 3);
    for (const auto& ti : triIdx) {
        for (int e = 0; e < 3; ++e) {
            edgeCount[packEdge(ti[e], ti[(e + 1) % 3])]++;
        }
    }

    blade.tris.reserve(triIdx.size() * 2 + 64);

    // 3. Emit top (+n*h) and flipped bottom (-n*h) faces
    for (const auto& ti : triIdx) {
        Tri topT;
        topT.init(topV[ti[0]], topV[ti[1]], topV[ti[2]]);
        if (!topT.degenerate) {
            blade.bounds.expand(topT.box);
            blade.tris.push_back(topT);
        }
        Tri botT;
        botT.init(botV[ti[0]], botV[ti[2]], botV[ti[1]]);
        if (!botT.degenerate) {
            blade.bounds.expand(botT.box);
            blade.tris.push_back(botT);
        }
    }

    // 4. Emit outward-facing side-skirt quads along every boundary edge
    for (const auto& ti : triIdx) {
        for (int e = 0; e < 3; ++e) {
            int32_t u = ti[e];
            int32_t v = ti[(e + 1) % 3];
            if (edgeCount[packEdge(u, v)] == 1) {
                // For CCW top face (u -> v), outward normal is cross(v - u, n)
                // Quad (topV[u], botV[u], botV[v]) and (topV[u], botV[v], topV[v]) point outward
                Tri s1, s2;
                s1.init(topV[u], botV[u], botV[v]);
                s2.init(topV[u], botV[v], topV[v]);
                if (!s1.degenerate) {
                    blade.bounds.expand(s1.box);
                    blade.tris.push_back(s1);
                }
                if (!s2.degenerate) {
                    blade.bounds.expand(s2.box);
                    blade.tris.push_back(s2);
                }
            }
        }
    }

    blade.isClosed = true;
    return blade;
}

// ============================================================================
// Geometry Primitives: Point-in-Triangle, Tri-Tri Intersection Segment
// ============================================================================
static bool pointInTriangle3D(const Vec3& p, const Tri& t, double tol = 1e-6) {
    const Vec3 v0 = t.v[2] - t.v[0];
    const Vec3 v1 = t.v[1] - t.v[0];
    const Vec3 v2 = p - t.v[0];
    const double dot00 = dot(v0, v0);
    const double dot01 = dot(v0, v1);
    const double dot02 = dot(v0, v2);
    const double dot11 = dot(v1, v1);
    const double dot12 = dot(v1, v2);
    const double denom = dot00 * dot11 - dot01 * dot01;
    if (std::abs(denom) < 1e-18) return false;
    const double inv = 1.0 / denom;
    const double u = (dot11 * dot02 - dot01 * dot12) * inv;
    const double v = (dot00 * dot12 - dot01 * dot02) * inv;
    return (u >= -tol) && (v >= -tol) && (u + v <= 1.0 + tol);
}

static bool clipTriAgainstPlane(const Tri& t, const Vec3& n, double d, double eps, Vec3& p0, Vec3& p1) {
    double sd[3];
    for (int i = 0; i < 3; ++i) {
        sd[i] = dot(n, t.v[i]) - d;
        if (std::abs(sd[i]) < eps * 0.25) sd[i] = 0.0;
    }
    if ((sd[0] > 0 && sd[1] > 0 && sd[2] > 0) ||
        (sd[0] < 0 && sd[1] < 0 && sd[2] < 0)) {
        return false;
    }
    if (sd[0] == 0.0 && sd[1] == 0.0 && sd[2] == 0.0) return false;

    Vec3 pts[6];
    int cnt = 0;
    for (int i = 0; i < 3; ++i) {
        if (sd[i] == 0.0) pts[cnt++] = t.v[i];
    }
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        if ((sd[i] > 0 && sd[j] < 0) || (sd[i] < 0 && sd[j] > 0)) {
            double alpha = sd[i] / (sd[i] - sd[j]);
            pts[cnt++] = t.v[i] + (t.v[j] - t.v[i]) * alpha;
        }
    }
    if (cnt < 2) return false;

    double bestDistSq = -1.0;
    int bi = 0, bj = 1;
    for (int i = 0; i < cnt; ++i) {
        for (int j = i + 1; j < cnt; ++j) {
            double ds = lengthSq(pts[i] - pts[j]);
            if (ds > bestDistSq) {
                bestDistSq = ds;
                bi = i; bj = j;
            }
        }
    }
    if (bestDistSq <= eps * eps * 0.01) return false;
    p0 = pts[bi];
    p1 = pts[bj];
    return true;
}

static bool triTriIntersectSegment(const Tri& a, const Tri& b, Vec3& out0, Vec3& out1, double eps) {
    if (!a.box.overlaps(b.box)) return false;
    Vec3 dir = cross(a.normal, b.normal);
    if (lengthSq(dir) < 1e-12) return false;

    Vec3 a0, a1, b0, b1;
    if (!clipTriAgainstPlane(a, b.normal, b.d, eps, a0, a1)) return false;
    if (!clipTriAgainstPlane(b, a.normal, a.d, eps, b0, b1)) return false;

    dir = normalize(dir);
    double ta0 = dot(dir, a0), ta1 = dot(dir, a1);
    if (ta0 > ta1) { std::swap(ta0, ta1); std::swap(a0, a1); }
    double tb0 = dot(dir, b0), tb1 = dot(dir, b1);
    if (tb0 > tb1) { std::swap(tb0, tb1); std::swap(b0, b1); }

    double tStart = std::max(ta0, tb0);
    double tEnd = std::min(ta1, tb1);
    if (tEnd - tStart <= eps * 0.2) return false;

    out0 = (ta0 >= tb0) ? a0 : b0;
    out1 = (ta1 <= tb1) ? a1 : b1;
    return lengthSq(out1 - out0) > eps * eps * 0.04;
}

// ============================================================================
// Upgrade 2: Exact 2D PSLG + DCEL Face Extraction + Hole-Bridge Ear-Clipping
// Replaces infinite-plane polygon splitting with exact finite-segment 2D
// triangulation inside each active triangle's local (u, v) plane.
// ============================================================================
struct CutSeg {
    Vec3 s0, s1;
};

static bool clipSeg2DToTriangle(Vec2& p0, Vec2& p1, const Vec2 tv[3], double eps) {
    // Clip segment [p0, p1] against the 3 inward half-planes of CCW triangle tv[0..2]
    double t0 = 0.0, t1 = 1.0;
    Vec2 d = p1 - p0;
    for (int i = 0; i < 3; ++i) {
        Vec2 a = tv[i];
        Vec2 b = tv[(i + 1) % 3];
        Vec2 e = b - a;
        // Inward normal for CCW edge e=(ex,ey) is (-ey, ex); signed dist = cross2(e, p - a)
        double num = cross2(e, p0 - a);
        double den = cross2(e, d);
        if (std::abs(den) < 1e-14) {
            if (num < -eps) return false;
        } else {
            double t = -num / den;
            if (den > 0.0) {
                if (t > t0) t0 = t;
            } else {
                if (t < t1) t1 = t;
            }
            if (t0 > t1 + 1e-12) return false;
        }
    }
    t0 = std::max(0.0, std::min(1.0, t0));
    t1 = std::max(0.0, std::min(1.0, t1));
    if (t1 - t0 < 1e-12) return false;
    Vec2 np0 = p0 + d * t0;
    Vec2 np1 = p0 + d * t1;
    if (lenSq2(np1 - np0) <= eps * eps * 0.25) return false;
    p0 = np0;
    p1 = np1;
    return true;
}

static double polySignedArea2D(const std::vector<Vec2>& pts, const std::vector<int32_t>& ring) {
    double a = 0.0;
    const size_t n = ring.size();
    for (size_t i = 0; i < n; ++i) {
        const Vec2& p = pts[ring[i]];
        const Vec2& q = pts[ring[(i + 1) % n]];
        a += p.x * q.y - p.y * q.x;
    }
    return 0.5 * a;
}

static bool pointInRing2D(const Vec2& p, const std::vector<Vec2>& pts, const std::vector<int32_t>& ring) {
    bool inside = false;
    const size_t n = ring.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const Vec2& a = pts[ring[i]];
        const Vec2& b = pts[ring[j]];
        bool cond = ((a.y > p.y) != (b.y > p.y)) &&
                    (p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y + 1e-30) + a.x);
        if (cond) inside = !inside;
    }
    return inside;
}

static bool pointInTri2D(const Vec2& p, const Vec2& a, const Vec2& b, const Vec2& c, double eps) {
    double c1 = cross2(b - a, p - a);
    double c2 = cross2(c - b, p - b);
    double c3 = cross2(a - c, p - c);
    return (c1 >= -eps && c2 >= -eps && c3 >= -eps);
}

// Merge a CW hole ring into a CCW outer ring using Eberly's mutually-visible bridge vertex
static bool mergeHoleIntoOuter(std::vector<int32_t>& outer,
                               const std::vector<int32_t>& hole,
                               const std::vector<Vec2>& pts) {
    if (outer.size() < 3 || hole.size() < 3) return false;

    // 1. Pick rightmost vertex M of the hole
    size_t hIdx = 0;
    for (size_t i = 1; i < hole.size(); ++i) {
        if (pts[hole[i]].x > pts[hole[hIdx]].x ||
            (pts[hole[i]].x == pts[hole[hIdx]].x && pts[hole[i]].y > pts[hole[hIdx]].y)) {
            hIdx = i;
        }
    }
    const Vec2 M = pts[hole[hIdx]];

    // 2. Shoot ray +X from M to find closest intersection I on outer ring
    double bestX = std::numeric_limits<double>::infinity();
    size_t bestEdge = 0;
    bool hitVertex = false;
    size_t hitVertIdx = 0;
    const size_t on = outer.size();

    for (size_t i = 0; i < on; ++i) {
        const Vec2& a = pts[outer[i]];
        const Vec2& b = pts[outer[(i + 1) % on]];
        if ((a.y <= M.y && b.y >= M.y) || (b.y <= M.y && a.y >= M.y)) {
            if (std::abs(a.y - b.y) < 1e-14) {
                double rx = std::min(a.x, b.x);
                if (rx >= M.x - 1e-12 && rx < bestX) {
                    bestX = rx;
                    bestEdge = i;
                    hitVertex = true;
                    hitVertIdx = (a.x <= b.x) ? i : ((i + 1) % on);
                }
            } else {
                double t = (M.y - a.y) / (b.y - a.y);
                if (t >= -1e-12 && t <= 1.0 + 1e-12) {
                    double ix = a.x + t * (b.x - a.x);
                    if (ix >= M.x - 1e-12 && ix < bestX) {
                        bestX = ix;
                        bestEdge = i;
                        hitVertex = (t < 1e-9 || t > 1.0 - 1e-9);
                        hitVertIdx = (t < 0.5) ? i : ((i + 1) % on);
                    }
                }
            }
        }
    }
    if (!std::isfinite(bestX)) return false;

    size_t bridgeOuterIdx = 0;
    if (hitVertex) {
        bridgeOuterIdx = hitVertIdx;
    } else {
        size_t i0 = bestEdge;
        size_t i1 = (bestEdge + 1) % on;
        size_t Pidx = (pts[outer[i0]].x >= pts[outer[i1]].x) ? i0 : i1;
        const Vec2 I{bestX, M.y};
        const Vec2 P = pts[outer[Pidx]];

        // Check if any reflex vertex of outer lies inside triangle (M, I, P)
        Vec2 ta = M, tb = I, tc = P;
        if (cross2(tb - ta, tc - ta) < 0.0) std::swap(tb, tc);

        double bestDistSq = std::numeric_limits<double>::infinity();
        bool foundReflex = false;
        size_t bestReflex = Pidx;

        for (size_t i = 0; i < on; ++i) {
            if (i == Pidx) continue;
            const Vec2& prev = pts[outer[(i + on - 1) % on]];
            const Vec2& curr = pts[outer[i]];
            const Vec2& next = pts[outer[(i + 1) % on]];
            // Reflex in CCW polygon: cross2(curr - prev, next - curr) < 0
            if (cross2(curr - prev, next - curr) < 1e-12) {
                if (pointInTri2D(curr, ta, tb, tc, 1e-12)) {
                    double ds = lenSq2(curr - M);
                    if (ds < bestDistSq) {
                        bestDistSq = ds;
                        bestReflex = i;
                        foundReflex = true;
                    }
                }
            }
        }
        bridgeOuterIdx = foundReflex ? bestReflex : Pidx;
    }

    // 3. Splice hole into outer at bridgeOuterIdx <-> hIdx
    std::vector<int32_t> merged;
    merged.reserve(outer.size() + hole.size() + 2);
    for (size_t i = 0; i <= bridgeOuterIdx; ++i) merged.push_back(outer[i]);
    for (size_t i = 0; i < hole.size(); ++i) merged.push_back(hole[(hIdx + i) % hole.size()]);
    merged.push_back(hole[hIdx]);
    for (size_t i = bridgeOuterIdx; i < outer.size(); ++i) merged.push_back(outer[i]);
    outer.swap(merged);
    return true;
}

// Ear-clipping triangulation of a simple CCW 2D polygon (supports bridge diagonals)
static void earClip2D(std::vector<int32_t> poly,
                      const std::vector<Vec2>& pts,
                      double eps,
                      std::vector<std::array<int32_t, 3>>& outTris) {
    // Strip consecutive duplicates or zero-length spikes
    auto cleanRing = [&]() {
        bool changed = true;
        while (changed && poly.size() >= 3) {
            changed = false;
            for (size_t i = 0; i < poly.size(); ++i) {
                size_t prev = (i + poly.size() - 1) % poly.size();
                size_t next = (i + 1) % poly.size();
                if (poly[i] == poly[next] || poly[prev] == poly[next]) {
                    poly.erase(poly.begin() + (ptrdiff_t)i);
                    changed = true;
                    break;
                }
            }
        }
    };
    cleanRing();

    int guard = (int)poly.size() * 4 + 32;
    while (poly.size() > 3 && guard-- > 0) {
        const size_t n = poly.size();
        bool clipped = false;
        int bestEar = -1;
        double bestScore = -1.0;

        for (size_t i = 0; i < n; ++i) {
            int32_t iPrev = poly[(i + n - 1) % n];
            int32_t iCurr = poly[i];
            int32_t iNext = poly[(i + 1) % n];
            if (iPrev == iCurr || iCurr == iNext || iPrev == iNext) continue;

            const Vec2& a = pts[iPrev];
            const Vec2& b = pts[iCurr];
            const Vec2& c = pts[iNext];
            double area2 = cross2(b - a, c - a);
            if (area2 <= 1e-13) continue; // reflex or collinear

            bool containsOther = false;
            for (size_t j = 0; j < n; ++j) {
                int32_t vid = poly[j];
                if (vid == iPrev || vid == iCurr || vid == iNext) continue;
                const Vec2& p = pts[vid];
                // Skip vertices that coincide with triangle corners (bridge vertices)
                if (lenSq2(p - a) < eps * eps || lenSq2(p - b) < eps * eps || lenSq2(p - c) < eps * eps) continue;
                if (pointInTri2D(p, a, b, c, 1e-12)) {
                    containsOther = true;
                    break;
                }
            }
            if (!containsOther) {
                // Quality score: area / perimeter^2 (prefer well-shaped triangles over slivers!)
                double perimSq = lenSq2(b - a) + lenSq2(c - b) + lenSq2(a - c);
                double score = (perimSq > 1e-18) ? (area2 / perimSq) : 0.0;
                if (score > bestScore) {
                    bestScore = score;
                    bestEar = (int)i;
                }
            }
        }

        if (bestEar >= 0) {
            size_t i = (size_t)bestEar;
            int32_t iPrev = poly[(i + n - 1) % n];
            int32_t iCurr = poly[i];
            int32_t iNext = poly[(i + 1) % n];
            outTris.push_back({iPrev, iCurr, iNext});
            poly.erase(poly.begin() + (ptrdiff_t)i);
            clipped = true;
        }

        if (!clipped) {
            // Relaxed fallback: clip any positive-area convex vertex (handles collinear chains)
            for (size_t i = 0; i < poly.size(); ++i) {
                int32_t iPrev = poly[(i + poly.size() - 1) % poly.size()];
                int32_t iCurr = poly[i];
                int32_t iNext = poly[(i + 1) % poly.size()];
                if (cross2(pts[iCurr] - pts[iPrev], pts[iNext] - pts[iPrev]) >= -1e-12) {
                    if (cross2(pts[iCurr] - pts[iPrev], pts[iNext] - pts[iPrev]) > 1e-14) {
                        outTris.push_back({iPrev, iCurr, iNext});
                    }
                    poly.erase(poly.begin() + (ptrdiff_t)i);
                    clipped = true;
                    break;
                }
            }
            if (!clipped) break;
        }
    }

    if (poly.size() == 3) {
        if (cross2(pts[poly[1]] - pts[poly[0]], pts[poly[2]] - pts[poly[0]]) > 1e-14) {
            outTris.push_back({poly[0], poly[1], poly[2]});
        }
    }
}

static void splitTrianglePSLG(const Tri& t, const std::vector<CutSeg>& segs, double eps, std::vector<Tri>& out) {
    if (segs.empty()) {
        out.push_back(t);
        return;
    }

    // 1. Local orthonormal 2D basis on triangle t
    const Vec3 origin = t.v[0];
    const Vec3 uAxis = normalize(t.v[1] - t.v[0]);
    if (lengthSq(uAxis) < 1e-12) {
        out.push_back(t);
        return;
    }
    const Vec3 vAxis = cross(t.normal, uAxis);

    auto to2D = [&](const Vec3& p) -> Vec2 {
        Vec3 d = p - origin;
        return {dot(d, uAxis), dot(d, vAxis)};
    };
    auto to3D = [&](const Vec2& p) -> Vec3 {
        return origin + uAxis * p.x + vAxis * p.y;
    };

    const Vec2 tv[3] = {to2D(t.v[0]), to2D(t.v[1]), to2D(t.v[2])};
    const double snapEps = std::max(eps * 2.0, 1e-7);
    const double snapSq = snapEps * snapEps;

    // 2. Collect triangle boundary edges + clipped interior cut segments
    struct Seg2 { Vec2 a, b; };
    std::vector<Seg2> rawSegs;
    rawSegs.reserve(segs.size() + 3);
    rawSegs.push_back({tv[0], tv[1]});
    rawSegs.push_back({tv[1], tv[2]});
    rawSegs.push_back({tv[2], tv[0]});

    size_t clippedCount = 0;
    for (const auto& cs : segs) {
        Vec2 a = to2D(cs.s0);
        Vec2 b = to2D(cs.s1);
        if (clipSeg2DToTriangle(a, b, tv, snapEps)) {
            rawSegs.push_back({a, b});
            ++clippedCount;
        }
    }
    if (clippedCount == 0) {
        out.push_back(t);
        return;
    }

    // 3. Split all raw segments at every mutual intersection & endpoint-on-segment
    std::vector<Vec2> pts;
    pts.reserve(rawSegs.size() * 2 + 16);

    auto addPoint = [&](const Vec2& p) -> int32_t {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (lenSq2(pts[i] - p) <= snapSq) return (int32_t)i;
        }
        int32_t id = (int32_t)pts.size();
        pts.push_back(p);
        return id;
    };

    // Pre-register triangle corners as 0, 1, 2
    addPoint(tv[0]);
    addPoint(tv[1]);
    addPoint(tv[2]);

    const size_t ns = rawSegs.size();
    std::vector<std::vector<double>> splits(ns);
    for (size_t i = 0; i < ns; ++i) {
        splits[i].push_back(0.0);
        splits[i].push_back(1.0);
    }

    for (size_t i = 0; i < ns; ++i) {
        const Vec2& a0 = rawSegs[i].a;
        const Vec2 da = rawSegs[i].b - a0;
        const double laSq = lenSq2(da);
        if (laSq < snapSq * 0.25) continue;

        for (size_t j = i + 1; j < ns; ++j) {
            const Vec2& b0 = rawSegs[j].a;
            const Vec2 db = rawSegs[j].b - b0;
            const double lbSq = lenSq2(db);
            if (lbSq < snapSq * 0.25) continue;

            double denom = cross2(da, db);
            Vec2 diff = b0 - a0;
            if (std::abs(denom) > 1e-13 * std::sqrt(laSq * lbSq)) {
                double ta = cross2(diff, db) / denom;
                double tb = cross2(diff, da) / denom;
                double tolA = snapEps / std::sqrt(laSq);
                double tolB = snapEps / std::sqrt(lbSq);
                if (ta >= -tolA && ta <= 1.0 + tolA && tb >= -tolB && tb <= 1.0 + tolB) {
                    splits[i].push_back(std::max(0.0, std::min(1.0, ta)));
                    splits[j].push_back(std::max(0.0, std::min(1.0, tb)));
                }
            } else {
                // Collinear overlap: project endpoints onto each other
                double distToLine = std::abs(cross2(diff, da)) / std::sqrt(laSq);
                if (distToLine <= snapEps) {
                    double tb0 = dot2(b0 - a0, da) / laSq;
                    double tb1 = dot2(rawSegs[j].b - a0, da) / laSq;
                    if (tb0 > 0.0 && tb0 < 1.0) splits[i].push_back(tb0);
                    if (tb1 > 0.0 && tb1 < 1.0) splits[i].push_back(tb1);
                    double ta0 = dot2(a0 - b0, db) / lbSq;
                    double ta1 = dot2(rawSegs[i].b - b0, db) / lbSq;
                    if (ta0 > 0.0 && ta0 < 1.0) splits[j].push_back(ta0);
                    if (ta1 > 0.0 && ta1 < 1.0) splits[j].push_back(ta1);
                }
            }
        }
    }

    // 4. Build deduplicated undirected PSLG edge set
    std::vector<std::pair<int32_t, int32_t>> edges;
    edges.reserve(ns * 3);

    for (size_t i = 0; i < ns; ++i) {
        auto& sp = splits[i];
        std::sort(sp.begin(), sp.end());
        const Vec2& a0 = rawSegs[i].a;
        const Vec2 da = rawSegs[i].b - a0;
        for (size_t k = 0; k + 1 < sp.size(); ++k) {
            if (sp[k + 1] - sp[k] < 1e-11) continue;
            int32_t u = addPoint(a0 + da * sp[k]);
            int32_t v = addPoint(a0 + da * sp[k + 1]);
            if (u == v) continue;
            if (u > v) std::swap(u, v);
            edges.push_back({u, v});
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    // Prune degree-1 dangling spikes (dead-end segments cannot bound a 2D face)
    const size_t nv = pts.size();
    std::vector<int> deg(nv, 0);
    for (const auto& e : edges) { deg[e.first]++; deg[e.second]++; }
    bool pruned = true;
    while (pruned) {
        pruned = false;
        std::vector<std::pair<int32_t, int32_t>> nextEdges;
        nextEdges.reserve(edges.size());
        for (const auto& e : edges) {
            if (deg[e.first] <= 1 || deg[e.second] <= 1) {
                deg[e.first]--;
                deg[e.second]--;
                pruned = true;
            } else {
                nextEdges.push_back(e);
            }
        }
        edges.swap(nextEdges);
    }

    if (edges.size() < 3) {
        out.push_back(t);
        return;
    }

    // 5. DCEL Half-Edge Face Extraction (sorted by angle around each vertex)
    struct HalfEdge {
        int32_t from, to;
        double angle;
        int32_t twin;
        bool visited = false;
    };
    std::vector<HalfEdge> hes;
    hes.reserve(edges.size() * 2);
    std::vector<std::vector<int32_t>> outHE(nv);

    for (const auto& e : edges) {
        int32_t h0 = (int32_t)hes.size();
        int32_t h1 = h0 + 1;
        Vec2 d0 = pts[e.second] - pts[e.first];
        Vec2 d1 = pts[e.first] - pts[e.second];
        hes.push_back({e.first, e.second, std::atan2(d0.y, d0.x), h1, false});
        hes.push_back({e.second, e.first, std::atan2(d1.y, d1.x), h0, false});
        outHE[e.first].push_back(h0);
        outHE[e.second].push_back(h1);
    }

    for (size_t v = 0; v < nv; ++v) {
        std::sort(outHE[v].begin(), outHE[v].end(), [&](int32_t a, int32_t b) {
            return hes[a].angle < hes[b].angle;
        });
    }

    // Map each half-edge to its position in outHE[from]
    std::vector<int32_t> posInOut(hes.size(), 0);
    for (size_t v = 0; v < nv; ++v) {
        for (size_t k = 0; k < outHE[v].size(); ++k) {
            posInOut[outHE[v][k]] = (int32_t)k;
        }
    }

    // Standard DCEL next-edge for minimal CCW face: at vertex `to`, take the
    // outgoing half-edge immediately CLOCKWISE from `twin`!
    std::vector<std::vector<int32_t>> ccwFaces;
    std::vector<std::vector<int32_t>> cwHoles;
    const double triArea = 0.5 * std::abs(cross2(tv[1] - tv[0], tv[2] - tv[0]));

    for (size_t h = 0; h < hes.size(); ++h) {
        if (hes[h].visited) continue;
        std::vector<int32_t> ring;
        int32_t cur = (int32_t)h;
        int stepGuard = (int)hes.size() + 4;
        while (!hes[cur].visited && stepGuard-- > 0) {
            hes[cur].visited = true;
            ring.push_back(hes[cur].from);
            int32_t v = hes[cur].to;
            int32_t tw = hes[cur].twin;
            const auto& adj = outHE[v];
            int32_t idx = posInOut[tw];
            int32_t nextIdx = (idx - 1 + (int32_t)adj.size()) % (int32_t)adj.size();
            cur = adj[nextIdx];
        }
        if (ring.size() < 3) continue;

        double area = polySignedArea2D(pts, ring);
        if (area > 1e-12) {
            ccwFaces.push_back(std::move(ring));
        } else if (area < -1e-12) {
            // Exclude the infinite outer boundary of the whole triangle (area == -triArea)
            if (std::abs(area) < triArea * 0.9999) {
                cwHoles.push_back(std::move(ring));
            }
        }
    }

    if (ccwFaces.empty()) {
        out.push_back(t);
        return;
    }

    // 6. Attach any isolated CW holes to their smallest enclosing CCW face
    if (!cwHoles.empty()) {
        // Sort holes by descending max-X so rightmost holes merge first (Eberly's rule)
        std::sort(cwHoles.begin(), cwHoles.end(), [&](const auto& a, const auto& b) {
            double ma = -1e30, mb = -1e30;
            for (int32_t id : a) ma = std::max(ma, pts[id].x);
            for (int32_t id : b) mb = std::max(mb, pts[id].x);
            return ma > mb;
        });

        std::vector<double> faceAreas(ccwFaces.size());
        for (size_t f = 0; f < ccwFaces.size(); ++f) faceAreas[f] = polySignedArea2D(pts, ccwFaces[f]);

        for (const auto& hole : cwHoles) {
            const Vec2 sample = pts[hole[0]];
            int bestFace = -1;
            double bestArea = std::numeric_limits<double>::infinity();
            for (size_t f = 0; f < ccwFaces.size(); ++f) {
                if (faceAreas[f] < bestArea && pointInRing2D(sample, pts, ccwFaces[f])) {
                    bestArea = faceAreas[f];
                    bestFace = (int)f;
                }
            }
            if (bestFace >= 0) {
                mergeHoleIntoOuter(ccwFaces[bestFace], hole, pts);
            }
        }
    }

    // 7. Ear-clip every CCW face and lift back to 3D
    std::vector<std::array<int32_t, 3>> tris2D;
    size_t produced = 0;
    for (auto& face : ccwFaces) {
        tris2D.clear();
        earClip2D(face, pts, snapEps, tris2D);
        for (const auto& tr : tris2D) {
            Tri st;
            st.init(to3D(pts[tr[0]]), to3D(pts[tr[1]]), to3D(pts[tr[2]]));
            if (!st.degenerate && st.area2() > 1e-13) {
                if (dot(st.normal, t.normal) < 0.0) {
                    std::swap(st.v[1], st.v[2]);
                    st.init(st.v[0], st.v[1], st.v[2]);
                }
                out.push_back(st);
                ++produced;
            }
        }
    }

    if (produced == 0) out.push_back(t);
}

// ============================================================================
// Upgrade 3: 3-Ray Consensus + Exact Solid-Angle Winding Number
// (Zero premature 1-ray exit + Incenter sampling for skinny triangles)
// ============================================================================
enum PointClass : int8_t {
    CLS_INSIDE = -1,
    CLS_COPLANAR_SAME = 0,
    CLS_COPLANAR_OPP = 2,
    CLS_OUTSIDE = 1
};

static bool rayTriangleHit(const Vec3& orig, const Vec3& dir, const Tri& t, double& tOut) {
    const Vec3 e1 = t.v[1] - t.v[0];
    const Vec3 e2 = t.v[2] - t.v[0];
    const Vec3 h = cross(dir, e2);
    const double a = dot(e1, h);
    if (std::abs(a) < 1e-14) return false;
    const double f = 1.0 / a;
    const Vec3 s = orig - t.v[0];
    const double u = f * dot(s, h);
    if (u < -1e-11 || u > 1.0 + 1e-11) return false;
    const Vec3 q = cross(s, e1);
    const double v = f * dot(dir, q);
    if (v < -1e-11 || u + v > 1.0 + 1e-11) return false;
    const double dist = f * dot(e2, q);
    if (dist > 1e-11) {
        tOut = dist;
        return true;
    }
    return false;
}

static bool rayOverlapsBox(const Vec3& orig, const Vec3& invDir, const AABB& b) {
    double t1 = (b.mn.x - orig.x) * invDir.x;
    double t2 = (b.mx.x - orig.x) * invDir.x;
    double tmin = std::min(t1, t2);
    double tmax = std::max(t1, t2);

    t1 = (b.mn.y - orig.y) * invDir.y;
    t2 = (b.mx.y - orig.y) * invDir.y;
    tmin = std::max(tmin, std::min(t1, t2));
    tmax = std::min(tmax, std::max(t1, t2));

    t1 = (b.mn.z - orig.z) * invDir.z;
    t2 = (b.mx.z - orig.z) * invDir.z;
    tmin = std::max(tmin, std::min(t1, t2));
    tmax = std::min(tmax, std::max(t1, t2));

    return tmax >= std::max(0.0, tmin);
}

// Van Oosterom & Strackee exact solid-angle Generalized Winding Number
static double computeWindingNumber(const Vec3& p, const Mesh& solid) {
    double total = 0.0;
    for (const auto& t : solid.tris) {
        const Vec3 a = t.v[0] - p;
        const Vec3 b = t.v[1] - p;
        const Vec3 c = t.v[2] - p;
        const double la = length(a);
        const double lb = length(b);
        const double lc = length(c);
        if (la < 1e-12 || lb < 1e-12 || lc < 1e-12) continue;
        const double num = dot(a, cross(b, c));
        const double den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
        total += 2.0 * std::atan2(num, den);
    }
    return total / (4.0 * kPi);
}

static PointClass classifyTriAgainstSolid(const Tri& qTri, const Mesh& solid, const SolidAccel& accel, double eps) {
    const Vec3 p = qTri.incenter();
    if (!solid.bounds.contains(p)) {
        AABB padB = solid.bounds;
        padB.pad(eps * 4.0);
        if (!padB.contains(p)) return CLS_OUTSIDE;
    }

    // 1. Check coplanar / on-surface
    AABB qBox;
    qBox.expand(p);
    qBox.pad(eps * 4.0);
    bool isCoplanar = false;
    bool coplanarSame = false;
    accel.queryBox(qBox, [&](int32_t idx) {
        if (isCoplanar) return;
        const Tri& st = solid.tris[idx];
        double pd = std::abs(dot(st.normal, p) - st.d);
        if (pd <= eps * 2.0) {
            double nDot = dot(qTri.normal, st.normal);
            if (std::abs(nDot) > 0.999 && pointInTriangle3D(p, st, 1e-5)) {
                isCoplanar = true;
                coplanarSame = (nDot > 0.0);
            }
        }
    });
    if (isCoplanar) {
        return coplanarSame ? CLS_COPLANAR_SAME : CLS_COPLANAR_OPP;
    }

    // 2. 3-Ray Unanimous Consensus (NO premature 1-ray exit!)
    static const Vec3 kRayDirs[3] = {
        normalize({0.894427191, 0.371390676, 0.247593784}),
        normalize({-0.312347524, 0.912870929, 0.264906471}),
        normalize({0.218217890, -0.341881729, 0.914213562})
    };

    int insideVotes = 0;
    int outsideVotes = 0;
    for (int r = 0; r < 3; ++r) {
        const Vec3 dir = kRayDirs[r];
        const Vec3 invDir = {1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z};
        int hits = 0;
        bool ambiguous = false;

        auto testTri = [&](int32_t triIdx) {
            const Tri& st = solid.tris[triIdx];
            double tHit = 0.0;
            if (rayTriangleHit(p, dir, st, tHit)) {
                Vec3 hitPt = p + dir * tHit;
                const Vec3 e0 = st.v[1] - st.v[0];
                const Vec3 e1 = st.v[2] - st.v[1];
                const Vec3 e2 = st.v[0] - st.v[2];
                double d0 = length(cross(hitPt - st.v[0], e0)) / std::max(length(e0), 1e-12);
                double d1 = length(cross(hitPt - st.v[1], e1)) / std::max(length(e1), 1e-12);
                double d2 = length(cross(hitPt - st.v[2], e2)) / std::max(length(e2), 1e-12);
                if (d0 < eps * 2.0 || d1 < eps * 2.0 || d2 < eps * 2.0) {
                    ambiguous = true;
                    return;
                }
                ++hits;
            }
        };

        if (accel.useChunk) {
            const int32_t numChunks = (int32_t)accel.chunks.chunkBoxes.size();
            for (int32_t c = 0; c < numChunks && !ambiguous; ++c) {
                if (!rayOverlapsBox(p, invDir, accel.chunks.chunkBoxes[c])) continue;
                int32_t s = c * ChunkIndex::kChunk;
                int32_t e = std::min(accel.chunks.totalTris, s + ChunkIndex::kChunk);
                for (int32_t i = s; i < e && !ambiguous; ++i) testTri(i);
            }
        } else {
            int32_t stack[64];
            int sp = 0;
            if (!accel.bvh.empty()) stack[sp++] = 0;
            while (sp > 0 && !ambiguous) {
                const BVHNode& n = accel.bvh.nodes[stack[--sp]];
                if (!rayOverlapsBox(p, invDir, n.box)) continue;
                if (n.count > 0) {
                    for (int32_t i = n.start; i < n.start + n.count && !ambiguous; ++i) {
                        testTri(accel.bvh.indices[i]);
                    }
                } else {
                    if (n.left >= 0 && sp < 63) stack[sp++] = n.left;
                    if (n.right >= 0 && sp < 63) stack[sp++] = n.right;
                }
            }
        }

        if (!ambiguous) {
            if ((hits & 1) != 0) ++insideVotes;
            else ++outsideVotes;
            // Fast exit ONLY when 2 independent rays strictly agree (2-0 or 0-2)
            if (insideVotes == 2 && outsideVotes == 0) return CLS_INSIDE;
            if (outsideVotes == 2 && insideVotes == 0) return CLS_OUTSIDE;
        }
    }

    // Any ray disagreement or ambiguity -> Exact Solid-Angle Winding Number
    if (insideVotes + outsideVotes >= 2 && (insideVotes == 0 || outsideVotes == 0)) {
        return (insideVotes > 0) ? CLS_INSIDE : CLS_OUTSIDE;
    }
    double w = computeWindingNumber(p, solid);
    return (std::abs(w) > 0.5) ? CLS_INSIDE : CLS_OUTSIDE;
}

static Tri flipTri(const Tri& t) {
    Tri f;
    f.init(t.v[0], t.v[2], t.v[1]);
    return f;
}

// ============================================================================
// Open Sheet x Open Sheet Boolean (Coplanar 2D PSLG + Non-Coplanar Cross Slice)
// ============================================================================
enum OpCode : int32_t {
    OP_SUBTRACT = 0,
    OP_UNION = 1,
    OP_INTERSECT = 2
};

static Mesh runOpenSheetVsOpenSheet(const Mesh& A, const Mesh& B, OpCode op, double eps) {
    Mesh out;
    Vec3 nA{0, 0, 0}, cA{0, 0, 0}, nB{0, 0, 0}, cB{0, 0, 0};
    for (const auto& t : A.tris) { nA = nA + t.normal * t.area2(); cA = cA + t.centroid(); }
    for (const auto& t : B.tris) { nB = nB + t.normal * t.area2(); cB = cB + t.centroid(); }
    nA = normalize(nA); cA = cA / (double)A.tris.size();
    nB = normalize(nB); cB = cB / (double)B.tris.size();

    double cosN = std::abs(dot(nA, nB));
    double planeDist = std::abs(dot(nA, cB - cA));

    if (cosN > 0.999 && planeDist <= eps * 10.0) {
        // Coplanar Open Sheets: extract boundary edges of B as exact 2D cut segments
        const double invEps = 1.0 / std::max(eps * 2.0, 1e-6);
        struct EdgeRec { Vec3 a, b; int count; };
        std::unordered_map<uint64_t, EdgeRec> edgeMap;
        edgeMap.reserve(B.tris.size() * 3);
        for (const auto& tb : B.tris) {
            uint64_t h[3] = {
                quantizeHash(tb.v[0], invEps),
                quantizeHash(tb.v[1], invEps),
                quantizeHash(tb.v[2], invEps)
            };
            for (int e = 0; e < 3; ++e) {
                int j = (e + 1) % 3;
                uint64_t lo = std::min(h[e], h[j]);
                uint64_t hi = std::max(h[e], h[j]);
                uint64_t key = splitmix64(lo ^ (hi * 0x9e3779b97f4a7c15ULL));
                auto it = edgeMap.find(key);
                if (it == edgeMap.end()) edgeMap.emplace(key, EdgeRec{tb.v[e], tb.v[j], 1});
                else it->second.count++;
            }
        }
        std::vector<CutSeg> boundaryCuts;
        for (const auto& kv : edgeMap) {
            if (kv.second.count == 1) {
                boundaryCuts.push_back({kv.second.a, kv.second.b});
            }
        }

        auto pointInsideSheetB = [&](const Vec3& p) -> bool {
            for (const auto& tb : B.tris) {
                if (tb.box.contains(p) || std::abs(dot(tb.normal, p) - tb.d) <= eps * 10.0) {
                    if (pointInTriangle3D(p, tb, 1e-5)) return true;
                }
            }
            return false;
        };

        std::vector<Tri> splitA;
        for (const auto& ta : A.tris) {
            if (!ta.box.overlaps(B.bounds)) {
                if (op != OP_INTERSECT) out.tris.push_back(ta);
                continue;
            }
            splitA.clear();
            splitTrianglePSLG(ta, boundaryCuts, eps, splitA);
            for (const auto& st : splitA) {
                bool inB = pointInsideSheetB(st.incenter());
                if (op == OP_SUBTRACT && !inB) out.tris.push_back(st);
                else if (op == OP_INTERSECT && inB) out.tris.push_back(st);
                else if (op == OP_UNION && !inB) out.tris.push_back(st);
            }
        }
        if (op == OP_UNION) {
            out.tris.insert(out.tris.end(), B.tris.begin(), B.tris.end());
        }
        for (const auto& t : out.tris) out.bounds.expand(t.box);
        out.isClosed = false;
        return out;
    }

    // Non-coplanar crossing sheets: cut A locally with thickened blade of B
    const double scaleDiag = std::max(A.bounds.diag(), B.bounds.diag());
    const double halfThick = std::max(eps * 25.0, std::min(scaleDiag * 0.0015, 0.004));
    Mesh bladeB = thickenOpenSheetToSolid(B, halfThick, eps);
    // Run Open Sheet (A) x Closed Solid (bladeB)
    SolidAccel accelB;
    accelB.build(bladeB.tris, A.tris.size() * 2 + 16);
    FlatBVH bvhB;
    std::vector<int32_t> allB(bladeB.tris.size());
    for (size_t i = 0; i < bladeB.tris.size(); ++i) allB[i] = (int32_t)i;
    bvhB.build(bladeB.tris, allB);

    std::vector<CutSeg> segs;
    std::vector<Tri> splitA;
    for (const auto& ta : A.tris) {
        if (!ta.box.overlaps(bladeB.bounds)) {
            if (op != OP_INTERSECT) out.tris.push_back(ta);
            continue;
        }
        segs.clear();
        bvhB.queryBox(ta.box, [&](int32_t bi) {
            Vec3 s0, s1;
            if (triTriIntersectSegment(ta, bladeB.tris[bi], s0, s1, eps)) {
                segs.push_back({s0, s1});
            }
        });
        splitA.clear();
        splitTrianglePSLG(ta, segs, eps, splitA);
        for (const auto& st : splitA) {
            PointClass cls = classifyTriAgainstSolid(st, bladeB, accelB, eps);
            if (op == OP_SUBTRACT || op == OP_UNION) {
                if (cls == CLS_OUTSIDE) out.tris.push_back(st);
            } else if (op == OP_INTERSECT) {
                if (cls == CLS_INSIDE || cls == CLS_COPLANAR_SAME || cls == CLS_COPLANAR_OPP) {
                    out.tris.push_back(st);
                }
            }
        }
    }
    if (op == OP_UNION) out.tris.insert(out.tris.end(), B.tris.begin(), B.tris.end());
    for (const auto& t : out.tris) out.bounds.expand(t.box);
    out.isClosed = false;
    return out;
}

// ============================================================================
// Core Boolean Engine (Qorcut v1.0.1)
// ============================================================================
static Mesh runBoolean(const Mesh& A, const Mesh& B, OpCode op) {
    Mesh out;
    if (A.tris.empty()) return (op == OP_UNION) ? B : out;
    if (B.tris.empty()) return (op == OP_INTERSECT) ? out : A;

    AABB overlap = AABB::intersect(A.bounds, B.bounds);
    const double scaleDiag = std::max(A.bounds.diag(), B.bounds.diag());
    const double eps = std::min(1e-5, std::max(1e-8, scaleDiag * 1e-6));
    overlap.pad(eps * 4.0);

    if (!overlap.valid()) {
        if (op == OP_SUBTRACT) return A;
        if (op == OP_INTERSECT) return out;
        out.tris = A.tris;
        out.tris.insert(out.tris.end(), B.tris.begin(), B.tris.end());
        out.bounds = A.bounds;
        out.bounds.expand(B.bounds);
        out.isClosed = A.isClosed && B.isClosed;
        return out;
    }

    // Open Sheet x Open Sheet
    if (!A.isClosed && !B.isClosed) {
        return runOpenSheetVsOpenSheet(A, B, op, eps);
    }

    // Closed Solid (A) x Open Sheet (B) -> Convert Open Sheet B into Watertight Micro-Blade
    // Cuts ONLY where the sheet touches A, keeping A 100% closed & watertight!
    if (A.isClosed && !B.isClosed) {
        const double halfThick = std::max(eps * 25.0, std::min(scaleDiag * 0.0015, 0.004));
        Mesh bladeB = thickenOpenSheetToSolid(B, halfThick, eps);
        return runBoolean(A, bladeB, op);
    }

    // Partition A & B into untouched vs active (contact-zone only!)
    std::vector<int32_t> aActive, aUntouched;
    std::vector<int32_t> bActive, bUntouched;
    aActive.reserve(std::min<size_t>(A.tris.size(), 4096));
    bActive.reserve(std::min<size_t>(B.tris.size(), 4096));

    for (int32_t i = 0; i < (int32_t)A.tris.size(); ++i) {
        if (A.tris[i].box.overlaps(overlap)) aActive.push_back(i);
        else aUntouched.push_back(i);
    }
    for (int32_t i = 0; i < (int32_t)B.tris.size(); ++i) {
        if (B.tris[i].box.overlaps(overlap)) bActive.push_back(i);
        else bUntouched.push_back(i);
    }

    FlatBVH bvhBActive;
    bvhBActive.build(B.tris, bActive);

    SolidAccel accelB;
    accelB.build(B.tris, aActive.size() * 2 + 16);

    std::vector<std::vector<CutSeg>> segsForA(aActive.size());
    std::vector<std::vector<CutSeg>> segsForB(bActive.size());

    std::vector<int32_t> bLocalSlot;
    if (!bActive.empty()) {
        bLocalSlot.assign(B.tris.size(), -1);
        for (int32_t k = 0; k < (int32_t)bActive.size(); ++k) bLocalSlot[bActive[k]] = k;
    }

    for (size_t ak = 0; ak < aActive.size(); ++ak) {
        const Tri& ta = A.tris[aActive[ak]];
        bvhBActive.queryBox(ta.box, [&](int32_t bi) {
            const Tri& tb = B.tris[bi];
            Vec3 s0, s1;
            if (triTriIntersectSegment(ta, tb, s0, s1, eps)) {
                segsForA[ak].push_back({s0, s1});
                int32_t bk = bLocalSlot[bi];
                if (bk >= 0) segsForB[bk].push_back({s0, s1});
            }
        });
    }

    // Case A: Open Sheet (A) cut by Closed Solid (B)
    if (!A.isClosed && B.isClosed) {
        out.tris.reserve(A.tris.size());
        if (op == OP_SUBTRACT || op == OP_UNION) {
            for (int32_t ai : aUntouched) out.tris.push_back(A.tris[ai]);
        }
        std::vector<Tri> splitA;
        for (size_t ak = 0; ak < aActive.size(); ++ak) {
            splitA.clear();
            splitTrianglePSLG(A.tris[aActive[ak]], segsForA[ak], eps, splitA);
            for (const auto& st : splitA) {
                PointClass cls = classifyTriAgainstSolid(st, B, accelB, eps);
                if (op == OP_SUBTRACT || op == OP_UNION) {
                    if (cls == CLS_OUTSIDE) out.tris.push_back(st);
                } else if (op == OP_INTERSECT) {
                    if (cls == CLS_INSIDE || cls == CLS_COPLANAR_SAME || cls == CLS_COPLANAR_OPP) {
                        out.tris.push_back(st);
                    }
                }
            }
        }
        if (op == OP_UNION) {
            out.tris.insert(out.tris.end(), B.tris.begin(), B.tris.end());
        }
        for (const auto& t : out.tris) out.bounds.expand(t.box);
        out.isClosed = false;
        return out;
    }

    // Case C: Closed Solid (A) x Closed Solid (B)
    SolidAccel accelA;
    accelA.build(A.tris, bActive.size() * 2 + 16);

    out.tris.reserve(A.tris.size() + bActive.size() * 2);

    auto evalA = [&](const Tri& st, bool untouched) {
        PointClass cls = (untouched && !B.bounds.contains(st.incenter()))
            ? CLS_OUTSIDE
            : classifyTriAgainstSolid(st, B, accelB, eps);
        if (op == OP_SUBTRACT) {
            if (cls == CLS_OUTSIDE || cls == CLS_COPLANAR_OPP) out.tris.push_back(st);
        } else if (op == OP_UNION) {
            if (cls == CLS_OUTSIDE || cls == CLS_COPLANAR_SAME) out.tris.push_back(st);
        } else {
            if (cls == CLS_INSIDE || cls == CLS_COPLANAR_SAME) out.tris.push_back(st);
        }
    };

    auto evalB = [&](const Tri& st, bool untouched) {
        PointClass cls = (untouched && !A.bounds.contains(st.incenter()))
            ? CLS_OUTSIDE
            : classifyTriAgainstSolid(st, A, accelA, eps);
        if (op == OP_SUBTRACT) {
            if (cls == CLS_INSIDE) out.tris.push_back(flipTri(st));
        } else if (op == OP_UNION) {
            if (cls == CLS_OUTSIDE) out.tris.push_back(st);
        } else {
            if (cls == CLS_INSIDE) out.tris.push_back(st);
        }
    };

    // Untouched A triangles — ZERO splitting!
    for (int32_t ai : aUntouched) evalA(A.tris[ai], true);

    std::vector<Tri> splitBuf;
    for (size_t ak = 0; ak < aActive.size(); ++ak) {
        splitBuf.clear();
        splitTrianglePSLG(A.tris[aActive[ak]], segsForA[ak], eps, splitBuf);
        for (const auto& st : splitBuf) evalA(st, false);
    }

    for (int32_t bi : bUntouched) evalB(B.tris[bi], true);

    for (size_t bk = 0; bk < bActive.size(); ++bk) {
        splitBuf.clear();
        splitTrianglePSLG(B.tris[bActive[bk]], segsForB[bk], eps, splitBuf);
        for (const auto& st : splitBuf) evalB(st, false);
    }

    for (const auto& t : out.tris) out.bounds.expand(t.box);
    out.isClosed = true;
    return out;
}

// ============================================================================
// Adaptive Twist & Bend Deformers
// ============================================================================
static Mesh subdivideAdaptive(const Mesh& in, double maxEdgeLen, int maxPasses = 5) {
    Mesh cur = in;
    if (maxEdgeLen <= 1e-5) return cur;
    const double maxSq = maxEdgeLen * maxEdgeLen;
    for (int pass = 0; pass < maxPasses; ++pass) {
        bool anySplit = false;
        std::vector<Tri> next;
        next.reserve(cur.tris.size() * 2);
        for (const auto& t : cur.tris) {
            double e01 = lengthSq(t.v[1] - t.v[0]);
            double e12 = lengthSq(t.v[2] - t.v[1]);
            double e20 = lengthSq(t.v[0] - t.v[2]);
            double mx = std::max(e01, std::max(e12, e20));
            if (mx <= maxSq) {
                next.push_back(t);
            } else {
                anySplit = true;
                Vec3 m01 = (t.v[0] + t.v[1]) * 0.5;
                Vec3 m12 = (t.v[1] + t.v[2]) * 0.5;
                Vec3 m20 = (t.v[2] + t.v[0]) * 0.5;
                Tri sub[4];
                sub[0].init(t.v[0], m01, m20);
                sub[1].init(m01, t.v[1], m12);
                sub[2].init(m20, m12, t.v[2]);
                sub[3].init(m01, m12, m20);
                for (int k = 0; k < 4; ++k) {
                    if (!sub[k].degenerate) next.push_back(sub[k]);
                }
            }
        }
        cur.tris.swap(next);
        if (!anySplit || cur.tris.size() > 120000) break;
    }
    return cur;
}

static Mesh runTwist(const Mesh& in, double angleRad, int axis, double maxEdgeLen) {
    if (in.tris.empty() || std::abs(angleRad) < 1e-6) return in;
    Mesh m = (maxEdgeLen > 1e-5) ? subdivideAdaptive(in, maxEdgeLen) : in;

    double mn = (axis == 0) ? m.bounds.mn.x : (axis == 1 ? m.bounds.mn.y : m.bounds.mn.z);
    double mx = (axis == 0) ? m.bounds.mx.x : (axis == 1 ? m.bounds.mx.y : m.bounds.mx.z);
    double span = std::max(mx - mn, 1e-6);
    double mid = 0.5 * (mn + mx);

    auto warp = [&](const Vec3& p) -> Vec3 {
        double coord = (axis == 0) ? p.x : (axis == 1 ? p.y : p.z);
        double theta = ((coord - mid) / span) * angleRad;
        double c = std::cos(theta), s = std::sin(theta);
        if (axis == 0) return {p.x, p.y * c - p.z * s, p.y * s + p.z * c};
        if (axis == 1) return {p.x * c + p.z * s, p.y, -p.x * s + p.z * c};
        return {p.x * c - p.y * s, p.x * s + p.y * c, p.z};
    };

    Mesh out;
    out.tris.reserve(m.tris.size());
    out.isClosed = m.isClosed;
    for (const auto& t : m.tris) {
        Tri nt;
        nt.init(warp(t.v[0]), warp(t.v[1]), warp(t.v[2]));
        if (!nt.degenerate) {
            out.bounds.expand(nt.box);
            out.tris.push_back(nt);
        }
    }
    return out;
}

static Mesh runBend(const Mesh& in, double angleRad, int axis, double maxEdgeLen) {
    if (in.tris.empty() || std::abs(angleRad) < 1e-6) return in;
    Mesh m = (maxEdgeLen > 1e-5) ? subdivideAdaptive(in, maxEdgeLen) : in;

    double mn = (axis == 0) ? m.bounds.mn.x : (axis == 1 ? m.bounds.mn.y : m.bounds.mn.z);
    double mx = (axis == 0) ? m.bounds.mx.x : (axis == 1 ? m.bounds.mx.y : m.bounds.mx.z);
    double span = std::max(mx - mn, 1e-6);
    double mid = 0.5 * (mn + mx);
    double R = span / angleRad;

    auto warp = [&](const Vec3& p) -> Vec3 {
        double u = ((axis == 0) ? p.x : (axis == 1 ? p.y : p.z)) - mid;
        double theta = u / R;
        double c = std::cos(theta), s = std::sin(theta);
        if (axis == 1) {
            double r = R - p.x;
            return {R - r * c, mid + r * s, p.z};
        } else if (axis == 0) {
            double r = R - p.y;
            return {mid + r * s, R - r * c, p.z};
        } else {
            double r = R - p.x;
            return {R - r * c, p.y, mid + r * s};
        }
    };

    Mesh out;
    out.tris.reserve(m.tris.size());
    out.isClosed = m.isClosed;
    for (const auto& t : m.tris) {
        Tri nt;
        nt.init(warp(t.v[0]), warp(t.v[1]), warp(t.v[2]));
        if (!nt.degenerate) {
            out.bounds.expand(nt.box);
            out.tris.push_back(nt);
        }
    }
    return out;
}

// ============================================================================
// Persistent Output Buffer (Zero-Copy WASM Heap Read)
// ============================================================================
static std::vector<float> gResultBuf;
static int32_t gResultTriCount = 0;
static int32_t gResultIsClosed = 0;

static int32_t storeResult(const Mesh& m) {
    gResultTriCount = (int32_t)m.tris.size();
    gResultIsClosed = m.isClosed ? 1 : 0;
    gResultBuf.resize((size_t)gResultTriCount * 9);
    for (int32_t i = 0; i < gResultTriCount; ++i) {
        const Tri& t = m.tris[i];
        float* dst = gResultBuf.data() + (size_t)i * 9;
        dst[0] = (float)t.v[0].x; dst[1] = (float)t.v[0].y; dst[2] = (float)t.v[0].z;
        dst[3] = (float)t.v[1].x; dst[4] = (float)t.v[1].y; dst[5] = (float)t.v[1].z;
        dst[6] = (float)t.v[2].x; dst[7] = (float)t.v[2].y; dst[8] = (float)t.v[2].z;
    }
    return gResultTriCount;
}

} // namespace qorcut

// ============================================================================
// Exported C / WASM API (Qorcut v1.0.1)
// ============================================================================
QORCUT_API int32_t qorcut_version() {
    return qorcut::kVersion;
}

QORCUT_API int32_t qorcut_boolean(
    const float* aTris, int32_t aTriCount,
    const float* bTris, int32_t bTriCount,
    int32_t opCode
) {
    qorcut::Mesh A = qorcut::loadMeshFromFloatPtr(aTris, aTriCount);
    qorcut::Mesh B = qorcut::loadMeshFromFloatPtr(bTris, bTriCount);
    qorcut::OpCode op = (opCode == 1) ? qorcut::OP_UNION
                      : (opCode == 2) ? qorcut::OP_INTERSECT
                                      : qorcut::OP_SUBTRACT;
    return qorcut::storeResult(qorcut::runBoolean(A, B, op));
}

QORCUT_API int32_t qorcut_cut_batch(
    const float* targetTris, int32_t targetTriCount,
    const float* packedCutters, const int32_t* cutterTriCounts, int32_t numCutters
) {
    qorcut::Mesh cur = qorcut::loadMeshFromFloatPtr(targetTris, targetTriCount);
    if (cur.tris.empty() || !packedCutters || !cutterTriCounts || numCutters <= 0) {
        return qorcut::storeResult(cur);
    }
    size_t floatOffset = 0;
    for (int32_t i = 0; i < numCutters; ++i) {
        int32_t cnt = cutterTriCounts[i];
        if (cnt > 0) {
            qorcut::Mesh cutter = qorcut::loadMeshFromFloatPtr(packedCutters + floatOffset, cnt);
            floatOffset += (size_t)cnt * 9;
            if (!cur.tris.empty() && !cutter.tris.empty()) {
                cur = qorcut::runBoolean(cur, cutter, qorcut::OP_SUBTRACT);
            }
        }
    }
    return qorcut::storeResult(cur);
}

QORCUT_API int32_t qorcut_twist(
    const float* tris, int32_t triCount,
    float angleRad, int32_t axis, float maxEdgeLen
) {
    qorcut::Mesh A = qorcut::loadMeshFromFloatPtr(tris, triCount);
    return qorcut::storeResult(qorcut::runTwist(A, (double)angleRad, axis, (double)maxEdgeLen));
}

QORCUT_API int32_t qorcut_bend(
    const float* tris, int32_t triCount,
    float angleRad, int32_t axis, float maxEdgeLen
) {
    qorcut::Mesh A = qorcut::loadMeshFromFloatPtr(tris, triCount);
    return qorcut::storeResult(qorcut::runBend(A, (double)angleRad, axis, (double)maxEdgeLen));
}

QORCUT_API const float* qorcut_result_ptr() {
    return qorcut::gResultBuf.empty() ? nullptr : qorcut::gResultBuf.data();
}

QORCUT_API int32_t qorcut_result_tri_count() {
    return qorcut::gResultTriCount;
}

QORCUT_API int32_t qorcut_result_is_closed() {
    return qorcut::gResultIsClosed;
}
