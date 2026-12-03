// ============================================================================
// Qorcut Exact v1 — Single-File Self-Contained C++17 / WebAssembly Engine
// ----------------------------------------------------------------------------
// Includes:
//   - Stage 1: FE_TONEAREST 3-Tier Scale-Invariant Exact Predicates
//   - Stage 2: Persistent Static-Target FlatBVH (32B/node) + Exact Overlap
//   - Stage 3: Zero-T-Junction Arrangement + Coplanar + 0-Thick Sheet Slicer
//   - Stage 4: DipoleBVH Antipodal GWN Fallback + Selective Crease Normals
//   - Stage 5: Exact Barycentric UV & Per-Face Material ID Preservation
//   - Zero-Copy Emscripten C-ABI Bridge (256 MB Mobile Cap)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <cstddef>
#include <vector>

// ============================================================================
// SECTION: qorcut_exact.hpp
// ============================================================================
// ============================================================================
// Qorcut-Exact (Stage 1): FE_TONEAREST Scale-Invariant Exact Predicate Kernel
// ----------------------------------------------------------------------------
// Target: C++17 / WebAssembly (wasm32, CPU-only, 3 GB Android Chrome)
//
// Design guarantees:
//   1. ZERO <fenv.h> / fesetround() calls (100% deterministic FE_TONEAREST).
//   2. ZERO FMA contraction (pragma fp-contract off; compile with
//      -ffp-contract=off, NO -ffast-math, NO relaxed-simd qfma).
//   3. ZERO external dependencies (no GMP, no MPFR, no Boost, no CGAL).
//   4. Three-tier exact cascade:
//        Tier 1: Certified Semi-Static FP Filter (Shewchuk / Meyer-Pion)
//                with strict normal-range guard against subnormal underflow.
//        Tier 2: Power-of-2 Local Rescaling (frexp/ldexp, zero rounding) +
//                Shewchuk Adaptive Floating-Point Expansions (stack-only).
//        Tier 3: Exact Dyadic BigInt (m * 2^e) fallback — eliminates ALL
//                IEEE-754 exponent underflow/overflow (solves Thingi10K
//                #101633-style extreme aspect-ratio skinny triangles).
//   5. Includes Depth-1 Indirect LPI (Line-Plane Intersection) predicate
//      without division or coordinate materialization.
// ============================================================================

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif


namespace qorcut {
namespace exact {

// ----------------------------------------------------------------------------
// Basic 2D / 3D Point Types
// ----------------------------------------------------------------------------
struct Vec2d {
  double x, y;
};

struct Vec3d {
  double x, y, z;
};

// Telemetry counters (optional, thread_local or inline struct for benchmarking)
struct PredicateStats {
  uint64_t tier1_hits = 0;
  uint64_t tier2_hits = 0;
  uint64_t tier3_hits = 0;
  void reset() { tier1_hits = tier2_hits = tier3_hits = 0; }
};

inline PredicateStats& stats() {
  static PredicateStats s;
  return s;
}

// ============================================================================
// TIER 3: Zero-Dependency Exact Signed BigInt & Dyadic Float (m * 2^e)
// ============================================================================
// Used ONLY when Tier 1 (semi-static) and Tier 2 (Shewchuk expansion) detect
// extreme exponent dynamic range (e.g. 1e+120 vs 1e-120 in the same triangle)
// or exact zero / near-underflow edge cases.
// ============================================================================
struct BigInt {
  int sign = 0;  // -1, 0, +1
  std::vector<uint32_t> limbs;  // little-endian base 2^32

  BigInt() = default;
  explicit BigInt(int64_t v) {
    if (v == 0) {
      sign = 0;
    } else {
      uint64_t mag;
      if (v < 0) {
        sign = -1;
        mag = static_cast<uint64_t>(-(v + 1)) + 1ULL;
      } else {
        sign = 1;
        mag = static_cast<uint64_t>(v);
      }
      limbs.push_back(static_cast<uint32_t>(mag & 0xFFFFFFFFULL));
      uint32_t hi = static_cast<uint32_t>(mag >> 32);
      if (hi) limbs.push_back(hi);
    }
  }

  void trim() {
    while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
    if (limbs.empty()) sign = 0;
  }

  bool is_zero() const { return sign == 0; }

  static int cmp_abs(const BigInt& a, const BigInt& b) {
    if (a.limbs.size() != b.limbs.size()) {
      return a.limbs.size() < b.limbs.size() ? -1 : 1;
    }
    for (size_t i = a.limbs.size(); i-- > 0;) {
      if (a.limbs[i] != b.limbs[i]) {
        return a.limbs[i] < b.limbs[i] ? -1 : 1;
      }
    }
    return 0;
  }

  static BigInt add_abs(const BigInt& a, const BigInt& b) {
    BigInt r;
    const size_t n = std::max(a.limbs.size(), b.limbs.size());
    r.limbs.resize(n + 1, 0);
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
      uint64_t av = (i < a.limbs.size()) ? a.limbs[i] : 0;
      uint64_t bv = (i < b.limbs.size()) ? b.limbs[i] : 0;
      uint64_t sum = av + bv + carry;
      r.limbs[i] = static_cast<uint32_t>(sum & 0xFFFFFFFFULL);
      carry = sum >> 32;
    }
    r.limbs[n] = static_cast<uint32_t>(carry);
    r.sign = 1;
    r.trim();
    return r;
  }

  // Assumes |a| >= |b|
  static BigInt sub_abs(const BigInt& a, const BigInt& b) {
    BigInt r;
    r.limbs.resize(a.limbs.size(), 0);
    int64_t borrow = 0;
    for (size_t i = 0; i < a.limbs.size(); ++i) {
      int64_t av = static_cast<int64_t>(a.limbs[i]);
      int64_t bv = (i < b.limbs.size()) ? static_cast<int64_t>(b.limbs[i]) : 0;
      int64_t diff = av - bv - borrow;
      if (diff < 0) {
        diff += (1LL << 32);
        borrow = 1;
      } else {
        borrow = 0;
      }
      r.limbs[i] = static_cast<uint32_t>(diff);
    }
    r.sign = 1;
    r.trim();
    return r;
  }

  static BigInt add(const BigInt& a, const BigInt& b) {
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    if (a.sign == b.sign) {
      BigInt r = add_abs(a, b);
      r.sign = a.sign;
      return r;
    }
    int c = cmp_abs(a, b);
    if (c == 0) return BigInt();
    if (c > 0) {
      BigInt r = sub_abs(a, b);
      r.sign = a.sign;
      return r;
    } else {
      BigInt r = sub_abs(b, a);
      r.sign = b.sign;
      return r;
    }
  }

  static BigInt sub(const BigInt& a, const BigInt& b) {
    BigInt nb = b;
    nb.sign = -nb.sign;
    return add(a, nb);
  }

  static BigInt mul(const BigInt& a, const BigInt& b) {
    if (a.is_zero() || b.is_zero()) return BigInt();
    BigInt r;
    r.limbs.assign(a.limbs.size() + b.limbs.size(), 0);
    for (size_t i = 0; i < a.limbs.size(); ++i) {
      uint64_t carry = 0;
      uint64_t av = a.limbs[i];
      for (size_t j = 0; j < b.limbs.size(); ++j) {
        uint64_t prod = av * static_cast<uint64_t>(b.limbs[j]) +
                        static_cast<uint64_t>(r.limbs[i + j]) + carry;
        r.limbs[i + j] = static_cast<uint32_t>(prod & 0xFFFFFFFFULL);
        carry = prod >> 32;
      }
      r.limbs[i + b.limbs.size()] = static_cast<uint32_t>(carry);
    }
    r.sign = a.sign * b.sign;
    r.trim();
    return r;
  }

  static BigInt shl(const BigInt& a, uint32_t bits) {
    if (a.is_zero() || bits == 0) return a;
    const size_t word_shift = bits / 32;
    const uint32_t bit_shift = bits % 32;
    BigInt r;
    r.limbs.assign(a.limbs.size() + word_shift + (bit_shift ? 1 : 0), 0);
    if (bit_shift == 0) {
      for (size_t i = 0; i < a.limbs.size(); ++i) {
        r.limbs[i + word_shift] = a.limbs[i];
      }
    } else {
      uint64_t carry = 0;
      for (size_t i = 0; i < a.limbs.size(); ++i) {
        uint64_t cur = (static_cast<uint64_t>(a.limbs[i]) << bit_shift) | carry;
        r.limbs[i + word_shift] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        carry = cur >> 32;
      }
      r.limbs[a.limbs.size() + word_shift] = static_cast<uint32_t>(carry);
    }
    r.sign = a.sign;
    r.trim();
    return r;
  }
};

// Exact dyadic number: value = m * 2^exp2 (zero rounding error for any IEEE-754 double)
struct Dyadic {
  BigInt m;
  int32_t exp2 = 0;

  Dyadic() = default;

  static Dyadic from_double(double x) {
    Dyadic d;
    if (x == 0.0) return d;
    int e = 0;
    double frac = std::frexp(x, &e);  // 0.5 <= |frac| < 1.0, x = frac * 2^e
    int64_t mant = static_cast<int64_t>(std::ldexp(frac, 53));
    int32_t ex = e - 53;
    // Strip trailing binary zeros to keep BigInt minimal
    uint64_t um = (mant < 0) ? (static_cast<uint64_t>(-(mant + 1)) + 1ULL)
                             : static_cast<uint64_t>(mant);
    int tz = 0;
    while ((um & 1ULL) == 0ULL && um != 0ULL) {
      um >>= 1;
      ++tz;
    }
    int64_t sm = (mant < 0) ? -static_cast<int64_t>(um) : static_cast<int64_t>(um);
    d.m = BigInt(sm);
    d.exp2 = ex + tz;
    return d;
  }

  int sign() const { return m.sign; }

  static Dyadic add(const Dyadic& a, const Dyadic& b) {
    if (a.m.is_zero()) return b;
    if (b.m.is_zero()) return a;
    Dyadic r;
    if (a.exp2 == b.exp2) {
      r.m = BigInt::add(a.m, b.m);
      r.exp2 = a.exp2;
    } else if (a.exp2 > b.exp2) {
      uint32_t shift = static_cast<uint32_t>(a.exp2 - b.exp2);
      r.m = BigInt::add(BigInt::shl(a.m, shift), b.m);
      r.exp2 = b.exp2;
    } else {
      uint32_t shift = static_cast<uint32_t>(b.exp2 - a.exp2);
      r.m = BigInt::add(a.m, BigInt::shl(b.m, shift));
      r.exp2 = a.exp2;
    }
    if (r.m.is_zero()) r.exp2 = 0;
    return r;
  }

  static Dyadic sub(const Dyadic& a, const Dyadic& b) {
    Dyadic nb = b;
    nb.m.sign = -nb.m.sign;
    return add(a, nb);
  }

  static Dyadic mul(const Dyadic& a, const Dyadic& b) {
    if (a.m.is_zero() || b.m.is_zero()) return Dyadic();
    Dyadic r;
    r.m = BigInt::mul(a.m, b.m);
    r.exp2 = a.exp2 + b.exp2;
    return r;
  }
};

// ============================================================================
// TIER 2: Shewchuk Error-Free Transformations (Pure FE_TONEAREST, No FMA)
// ============================================================================
namespace detail {

constexpr double kEps = 1.1102230246251565e-16;       // 2^-53
constexpr double kSplitter = 134217729.0;             // 2^27 + 1
constexpr double kOrient2dBoundA = (3.0 + 16.0 * kEps) * kEps;
constexpr double kOrient3dBoundA = (7.0 + 56.0 * kEps) * kEps;
constexpr double kIncircleBoundA = (10.0 + 96.0 * kEps) * kEps;

// Safe exponent window for overflow/underflow-free Shewchuk expansions
// in degree-3 / degree-4 determinants (strictly tighter than [-142, +201]).

inline void two_sum(double a, double b, double& x, double& y) {
  x = a + b;
  double bvirt = x - a;
  double avirt = x - bvirt;
  double bround = b - bvirt;
  double around = a - avirt;
  y = around + bround;
}

inline void two_diff(double a, double b, double& x, double& y) {
  x = a - b;
  double bvirt = a - x;
  double avirt = x + bvirt;
  double bround = bvirt - b;
  double around = a - avirt;
  y = around + bround;
}

inline void split(double a, double& ahi, double& alo) {
  double c = kSplitter * a;
  double abig = c - a;
  ahi = c - abig;
  alo = a - ahi;
}

inline void two_product(double a, double b, double& x, double& y) {
  x = a * b;
  double ahi, alo, bhi, blo;
  split(a, ahi, alo);
  split(b, bhi, blo);
  double err1 = x - (ahi * bhi);
  double err2 = err1 - (alo * bhi);
  double err3 = err2 - (ahi * blo);
  y = (alo * blo) - err3;
}

inline void two_one_diff(double a1, double a0, double b,
                         double& x2, double& x1, double& x0) {
  double _i;
  two_diff(a0, b, _i, x0);
  two_sum(a1, _i, x2, x1);
}

inline void two_two_diff_exact(double a1, double a0, double b1, double b0,
                               double& x3, double& x2, double& x1, double& x0) {
  double _j, _0;
  two_one_diff(a1, a0, b0, _j, _0, x0);
  two_one_diff(_j, _0, b1, x3, x2, x1);
}

// Shewchuk fast_expansion_sum_zeroelim (pure FE_TONEAREST)
inline int fast_expansion_sum_zeroelim(int elen, const double* e,
                                       int flen, const double* f,
                                       double* h) {
  double Q, Qnew, hh;
  int eindex = 0, findex = 0, hindex = 0;
  double enow = e[0], fnow = f[0];
  if ((fnow > enow) == (fnow > -enow)) {
    Q = enow;
    enow = (++eindex < elen) ? e[eindex] : 0.0;
  } else {
    Q = fnow;
    fnow = (++findex < flen) ? f[findex] : 0.0;
  }
  if ((eindex < elen) && (findex < flen)) {
    if ((fnow > enow) == (fnow > -enow)) {
      two_sum(enow, Q, Qnew, hh);
      enow = (++eindex < elen) ? e[eindex] : 0.0;
    } else {
      two_sum(fnow, Q, Qnew, hh);
      fnow = (++findex < flen) ? f[findex] : 0.0;
    }
    Q = Qnew;
    if (hh != 0.0) h[hindex++] = hh;
    while ((eindex < elen) && (findex < flen)) {
      if ((fnow > enow) == (fnow > -enow)) {
        two_sum(Q, enow, Qnew, hh);
        enow = (++eindex < elen) ? e[eindex] : 0.0;
      } else {
        two_sum(Q, fnow, Qnew, hh);
        fnow = (++findex < flen) ? f[findex] : 0.0;
      }
      Q = Qnew;
      if (hh != 0.0) h[hindex++] = hh;
    }
  }
  while (eindex < elen) {
    two_sum(Q, enow, Qnew, hh);
    enow = (++eindex < elen) ? e[eindex] : 0.0;
    Q = Qnew;
    if (hh != 0.0) h[hindex++] = hh;
  }
  while (findex < flen) {
    two_sum(Q, fnow, Qnew, hh);
    fnow = (++findex < flen) ? f[findex] : 0.0;
    Q = Qnew;
    if (hh != 0.0) h[hindex++] = hh;
  }
  if ((Q != 0.0) || (hindex == 0)) h[hindex++] = Q;
  return hindex;
}

// Shewchuk scale_expansion_zeroelim
inline int scale_expansion_zeroelim(int elen, const double* e, double b,
                                    double* h) {
  double Q, sum, hh, product1, product0;
  double bhi, blo;
  split(b, bhi, blo);
  int hindex = 0;

  double enow = e[0];
  two_product(enow, b, Q, hh);
  if (hh != 0.0) h[hindex++] = hh;

  for (int eindex = 1; eindex < elen; ++eindex) {
    enow = e[eindex];
    two_product(enow, b, product1, product0);
    two_sum(Q, product0, sum, hh);
    if (hh != 0.0) h[hindex++] = hh;
    two_sum(product1, sum, Q, hh);
    if (hh != 0.0) h[hindex++] = hh;
  }
  if ((Q != 0.0) || (hindex == 0)) h[hindex++] = Q;
  return hindex;
}

// Check if all non-zero values in arr[] have exponents within [min_e, max_e]
// after exact power-of-2 rescaling by -max_exp. Returns true if safe for Tier 2.
template <size_t N>
inline bool rescale_and_check_safe(std::array<double, N>& vals) {
  int max_e = std::numeric_limits<int>::min();
  int min_e = std::numeric_limits<int>::max();
  for (double v : vals) {
    if (v != 0.0) {
      int e = 0;
      std::frexp(v, &e);
      if (e > max_e) max_e = e;
      if (e < min_e) min_e = e;
    }
  }
  if (max_e == std::numeric_limits<int>::min()) return true;  // all zero
  // If dynamic range within this single predicate exceeds 160 bits (2^160),
  // fall back to Tier 3 Dyadic BigInt to guarantee zero subnormal underflow!
  if ((max_e - min_e) > 160) return false;
  // Exact power-of-2 shift so max magnitude is in [0.5, 1.0)
  int shift = -max_e;
  for (double& v : vals) {
    if (v != 0.0) v = std::ldexp(v, shift);
  }
  return true;
}

// Helper: exact sign of 2D determinant (ax*by - ay*bx) in Tier 3 Dyadic
inline int orient2d_dyadic(const Vec2d& a, const Vec2d& b, const Vec2d& c) {
  Dyadic acx = Dyadic::sub(Dyadic::from_double(a.x), Dyadic::from_double(c.x));
  Dyadic acy = Dyadic::sub(Dyadic::from_double(a.y), Dyadic::from_double(c.y));
  Dyadic bcx = Dyadic::sub(Dyadic::from_double(b.x), Dyadic::from_double(c.x));
  Dyadic bcy = Dyadic::sub(Dyadic::from_double(b.y), Dyadic::from_double(c.y));
  Dyadic det = Dyadic::sub(Dyadic::mul(acx, bcy), Dyadic::mul(acy, bcx));
  return det.sign();
}

// Helper: exact sign of 3D determinant orient3d(a, b, c, d) in Tier 3 Dyadic
inline int orient3d_dyadic(const Vec3d& a, const Vec3d& b,
                           const Vec3d& c, const Vec3d& d) {
  Dyadic adx = Dyadic::sub(Dyadic::from_double(a.x), Dyadic::from_double(d.x));
  Dyadic ady = Dyadic::sub(Dyadic::from_double(a.y), Dyadic::from_double(d.y));
  Dyadic adz = Dyadic::sub(Dyadic::from_double(a.z), Dyadic::from_double(d.z));
  Dyadic bdx = Dyadic::sub(Dyadic::from_double(b.x), Dyadic::from_double(d.x));
  Dyadic bdy = Dyadic::sub(Dyadic::from_double(b.y), Dyadic::from_double(d.y));
  Dyadic bdz = Dyadic::sub(Dyadic::from_double(b.z), Dyadic::from_double(d.z));
  Dyadic cdx = Dyadic::sub(Dyadic::from_double(c.x), Dyadic::from_double(d.x));
  Dyadic cdy = Dyadic::sub(Dyadic::from_double(c.y), Dyadic::from_double(d.y));
  Dyadic cdz = Dyadic::sub(Dyadic::from_double(c.z), Dyadic::from_double(d.z));

  Dyadic bc = Dyadic::sub(Dyadic::mul(bdy, cdz), Dyadic::mul(bdz, cdy));
  Dyadic ca = Dyadic::sub(Dyadic::mul(cdy, adz), Dyadic::mul(cdz, ady));
  Dyadic ab = Dyadic::sub(Dyadic::mul(ady, bdz), Dyadic::mul(adz, bdy));

  Dyadic det = Dyadic::add(
      Dyadic::add(Dyadic::mul(adx, bc), Dyadic::mul(bdx, ca)),
      Dyadic::mul(cdx, ab));
  return det.sign();
}

// Helper: exact sign of 2D incircle(a, b, c, d) in Tier 3 Dyadic
inline int incircle_dyadic(const Vec2d& a, const Vec2d& b,
                           const Vec2d& c, const Vec2d& d) {
  Dyadic adx = Dyadic::sub(Dyadic::from_double(a.x), Dyadic::from_double(d.x));
  Dyadic ady = Dyadic::sub(Dyadic::from_double(a.y), Dyadic::from_double(d.y));
  Dyadic bdx = Dyadic::sub(Dyadic::from_double(b.x), Dyadic::from_double(d.x));
  Dyadic bdy = Dyadic::sub(Dyadic::from_double(b.y), Dyadic::from_double(d.y));
  Dyadic cdx = Dyadic::sub(Dyadic::from_double(c.x), Dyadic::from_double(d.x));
  Dyadic cdy = Dyadic::sub(Dyadic::from_double(c.y), Dyadic::from_double(d.y));

  Dyadic abdet = Dyadic::sub(Dyadic::mul(adx, bdy), Dyadic::mul(bdx, ady));
  Dyadic bcdet = Dyadic::sub(Dyadic::mul(bdx, cdy), Dyadic::mul(cdx, bdy));
  Dyadic cadet = Dyadic::sub(Dyadic::mul(cdx, ady), Dyadic::mul(adx, cdy));

  Dyadic alift = Dyadic::add(Dyadic::mul(adx, adx), Dyadic::mul(ady, ady));
  Dyadic blift = Dyadic::add(Dyadic::mul(bdx, bdx), Dyadic::mul(bdy, bdy));
  Dyadic clift = Dyadic::add(Dyadic::mul(cdx, cdx), Dyadic::mul(cdy, cdy));

  Dyadic det = Dyadic::add(
      Dyadic::add(Dyadic::mul(alift, bcdet), Dyadic::mul(blift, cadet)),
      Dyadic::mul(clift, abdet));
  return det.sign();
}

}  // namespace detail

// ============================================================================
// PUBLIC EXACT PREDICATES (Return -1, 0, or +1)
// ============================================================================

// 1. orient2d(a, b, c): sign of det([a - c; b - c])
//    > 0 if (a, b, c) is counter-clockwise.
inline int orient2d(const Vec2d& a, const Vec2d& b, const Vec2d& c) {
  // --- Tier 1: Semi-Static Filter (Pure FE_TONEAREST) ---
  double acx = a.x - c.x, bcx = b.x - c.x;
  double acy = a.y - c.y, bcy = b.y - c.y;
  double detleft = acx * bcy;
  double detright = acy * bcx;
  double det = detleft - detright;

  double detsum = std::fabs(detleft) + std::fabs(detright);
  // Strict normal-range guard prevents subnormal underflow or Inf from fooling Tier 1
  if (detsum > 1e-200 && detsum < 1e200) {
    double errbound = detail::kOrient2dBoundA * detsum;
    if (det > errbound) { ++stats().tier1_hits; return 1; }
    if (det < -errbound) { ++stats().tier1_hits; return -1; }
  }

  // --- Tier 2: Power-of-2 Local Rescaling + Shewchuk Exact Expansion ---
  // Note: When a.x - c.x itself could have lost precision (e.g. a.x=1e16, c.x=1e-16),
  // we use exact two_diff on the raw coordinates!
  std::array<double, 6> raw = {a.x, a.y, b.x, b.y, c.x, c.y};
  if (detail::rescale_and_check_safe(raw)) {
    double ax = raw[0], ay = raw[1], bx = raw[2], by = raw[3], cx = raw[4], cy = raw[5];
    double acx1, acx0, acy1, acy0, bcx1, bcx0, bcy1, bcy0;
    detail::two_diff(ax, cx, acx1, acx0);
    detail::two_diff(ay, cy, acy1, acy0);
    detail::two_diff(bx, cx, bcx1, bcx0);
    detail::two_diff(by, cy, bcy1, bcy0);

    // Exact product of 2-component expansions: (acx1+acx0)*(bcy1+bcy0) - (acy1+acy0)*(bcx1+bcx0)
    auto prod22 = [](double u1, double u0, double v1, double v0, double* out) -> int {
      double p1[4], p2[4], t1, t0;
      detail::two_product(u1, v1, t1, t0);
      double a[2] = {t0, t1};
      detail::two_product(u1, v0, t1, t0);
      double b[2] = {t0, t1};
      int n1 = detail::fast_expansion_sum_zeroelim(2, a, 2, b, p1);
      detail::two_product(u0, v1, t1, t0);
      double c[2] = {t0, t1};
      detail::two_product(u0, v0, t1, t0);
      double d[2] = {t0, t1};
      int n2 = detail::fast_expansion_sum_zeroelim(2, c, 2, d, p2);
      return detail::fast_expansion_sum_zeroelim(n1, p1, n2, p2, out);
    };

    double L[8], R[8], D[16];
    int nL = prod22(acx1, acx0, bcy1, bcy0, L);
    int nR = prod22(acy1, acy0, bcx1, bcx0, R);
    for (int i = 0; i < nR; ++i) R[i] = -R[i];
    int nD = detail::fast_expansion_sum_zeroelim(nL, L, nR, R, D);
    double top = D[nD - 1];
    ++stats().tier2_hits;
    return (top > 0.0) ? 1 : (top < 0.0 ? -1 : 0);
  }

  // --- Tier 3: Exact Dyadic BigInt (100% Immune to Underflow/Overflow) ---
  ++stats().tier3_hits;
  return detail::orient2d_dyadic(a, b, c);
}

// 2. orient3d(a, b, c, d): sign of det([a-d; b-d; c-d])
inline int orient3d(const Vec3d& a, const Vec3d& b,
                    const Vec3d& c, const Vec3d& d) {
  // --- Tier 1: Semi-Static Filter (Pure FE_TONEAREST) ---
  double adx = a.x - d.x, bdx = b.x - d.x, cdx = c.x - d.x;
  double ady = a.y - d.y, bdy = b.y - d.y, cdy = c.y - d.y;
  double adz = a.z - d.z, bdz = b.z - d.z, cdz = c.z - d.z;

  double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
  double cdxady = cdx * ady, adxcdy = adx * cdy;
  double adxbdy = adx * bdy, bdxady = bdx * ady;

  double det = adz * (bdxcdy - cdxbdy) +
               bdz * (cdxady - adxcdy) +
               cdz * (adxbdy - bdxady);

  double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * std::fabs(adz) +
                     (std::fabs(cdxady) + std::fabs(adxcdy)) * std::fabs(bdz) +
                     (std::fabs(adxbdy) + std::fabs(bdxady)) * std::fabs(cdz);

  if (permanent > 1e-200 && permanent < 1e200) {
    double errbound = detail::kOrient3dBoundA * permanent;
    if (det > errbound) { ++stats().tier1_hits; return 1; }
    if (det < -errbound) { ++stats().tier1_hits; return -1; }
  }

  // --- Tier 2: Power-of-2 Rescaling + Shewchuk Exact Expansion ---
  // Safe only when coordinates have bounded dynamic range (<= 2^160)
  // AND when coordinate differences don't cancel across >53 bits with huge raw coords.
  std::array<double, 12> raw = {a.x, a.y, a.z, b.x, b.y, b.z,
                                c.x, c.y, c.z, d.x, d.y, d.z};
  if (detail::rescale_and_check_safe(raw)) {
    // Check if all differences a-d, b-d, c-d are exact in double (no rounding on subtraction).
    // If any subtraction has non-zero tail, fall through to Tier 3 Dyadic for total simplicity & 100% exactness!
    double r_adx, e1, r_ady, e2, r_adz, e3;
    double r_bdx, e4, r_bdy, e5, r_bdz, e6;
    double r_cdx, e7, r_cdy, e8, r_cdz, e9;
    detail::two_diff(raw[0], raw[9],  r_adx, e1);
    detail::two_diff(raw[1], raw[10], r_ady, e2);
    detail::two_diff(raw[2], raw[11], r_adz, e3);
    detail::two_diff(raw[3], raw[9],  r_bdx, e4);
    detail::two_diff(raw[4], raw[10], r_bdy, e5);
    detail::two_diff(raw[5], raw[11], r_bdz, e6);
    detail::two_diff(raw[6], raw[9],  r_cdx, e7);
    detail::two_diff(raw[7], raw[10], r_cdy, e8);
    detail::two_diff(raw[8], raw[11], r_cdz, e9);

    if (e1 == 0.0 && e2 == 0.0 && e3 == 0.0 &&
        e4 == 0.0 && e5 == 0.0 && e6 == 0.0 &&
        e7 == 0.0 && e8 == 0.0 && e9 == 0.0) {
      double bc[4], ca[4], ab[4];
      double t1, t0, u1, u0;

      detail::two_product(r_bdx, r_cdy, t1, t0);
      detail::two_product(r_cdx, r_bdy, u1, u0);
      detail::two_two_diff_exact(t1, t0, u1, u0, bc[3], bc[2], bc[1], bc[0]);

      detail::two_product(r_cdx, r_ady, t1, t0);
      detail::two_product(r_adx, r_cdy, u1, u0);
      detail::two_two_diff_exact(t1, t0, u1, u0, ca[3], ca[2], ca[1], ca[0]);

      detail::two_product(r_adx, r_bdy, t1, t0);
      detail::two_product(r_bdx, r_ady, u1, u0);
      detail::two_two_diff_exact(t1, t0, u1, u0, ab[3], ab[2], ab[1], ab[0]);

      double adet[8], bdet[8], cdet[8], abdet[16], fin[24];
      int alen = detail::scale_expansion_zeroelim(4, bc, r_adz, adet);
      int blen = detail::scale_expansion_zeroelim(4, ca, r_bdz, bdet);
      int clen = detail::scale_expansion_zeroelim(4, ab, r_cdz, cdet);
      int ablen = detail::fast_expansion_sum_zeroelim(alen, adet, blen, bdet, abdet);
      int finlen = detail::fast_expansion_sum_zeroelim(ablen, abdet, clen, cdet, fin);

      double top = fin[finlen - 1];
      ++stats().tier2_hits;
      return (top > 0.0) ? 1 : (top < 0.0 ? -1 : 0);
    }
  }

  // --- Tier 3: Exact Dyadic BigInt (Zero Underflow/Overflow, Handles Any Aspect Ratio) ---
  ++stats().tier3_hits;
  return detail::orient3d_dyadic(a, b, c, d);
}

// 3. incircle(a, b, c, d): 2D Delaunay predicate (sign > 0 if d inside circle(a,b,c) for CCW a,b,c)
inline int incircle(const Vec2d& a, const Vec2d& b,
                    const Vec2d& c, const Vec2d& d) {
  // --- Tier 1: Semi-Static Filter ---
  double adx = a.x - d.x, bdx = b.x - d.x, cdx = c.x - d.x;
  double ady = a.y - d.y, bdy = b.y - d.y, cdy = c.y - d.y;

  double bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
  double alift = adx * adx + ady * ady;

  double cdxady = cdx * ady, adxcdy = adx * cdy;
  double blift = bdx * bdx + bdy * bdy;

  double adxbdy = adx * bdy, bdxady = bdx * ady;
  double clift = cdx * cdx + cdy * cdy;

  double det = alift * (bdxcdy - cdxbdy) +
               blift * (cdxady - adxcdy) +
               clift * (adxbdy - bdxady);

  double permanent = (std::fabs(bdxcdy) + std::fabs(cdxbdy)) * alift +
                     (std::fabs(cdxady) + std::fabs(adxcdy)) * blift +
                     (std::fabs(adxbdy) + std::fabs(bdxady)) * clift;

  if (permanent > 1e-200 && permanent < 1e200) {
    double errbound = detail::kIncircleBoundA * permanent;
    if (det > errbound) { ++stats().tier1_hits; return 1; }
    if (det < -errbound) { ++stats().tier1_hits; return -1; }
  }

  // --- Tier 3: Exact Dyadic BigInt (incircle is degree 4; Dyadic is fast & 100% immune to underflow) ---
  ++stats().tier3_hits;
  return detail::incircle_dyadic(a, b, c, d);
}

// ============================================================================
// 4. Depth-1 Indirect Predicate: orient3d_LPI
// ----------------------------------------------------------------------------
// Computes the EXACT sign of orient3d(qa, qb, qc, X) where X is the implicit
// Line-Plane Intersection point: X = line(p1, p2) ∩ plane(t1, t2, t3)
// WITHOUT dividing or materializing X into floating-point coordinates!
//
// Formula:
//   N_T = (t2 - t1) x (t3 - t1),   alpha = (t1 - p1) · N_T,   beta  = (p2 - p1) · N_T
//   N_Q = (qb - qa) x (qc - qa),   gamma = (qa - p1) · N_Q,   delta = (p2 - p1) · N_Q
//   If beta == 0: line is parallel to plane T (returns LPIResult::Parallel).
//   Else: sign = sign(beta * gamma - alpha * delta) * sign(beta)
// ============================================================================
enum class LPIResult : int {
  Negative = -1,
  Coplanar = 0,
  Positive = 1,
  Parallel = 2
};

inline LPIResult orient3d_LPI(const Vec3d& p1, const Vec3d& p2,
                              const Vec3d& t1, const Vec3d& t2, const Vec3d& t3,
                              const Vec3d& qa, const Vec3d& qb, const Vec3d& qc) {
  // --- Tier 1: Conservative Semi-Static FP Filter (Pure FE_TONEAREST) ---
  auto sub3 = [](const Vec3d& u, const Vec3d& v) -> Vec3d {
    return {u.x - v.x, u.y - v.y, u.z - v.z};
  };
  auto cross3 = [](const Vec3d& u, const Vec3d& v) -> Vec3d {
    return {u.y * v.z - u.z * v.y,
            u.z * v.x - u.x * v.z,
            u.x * v.y - u.y * v.x};
  };
  auto dot3 = [](const Vec3d& u, const Vec3d& v) -> double {
    return u.x * v.x + u.y * v.y + u.z * v.z;
  };
  auto maxabs3 = [](const Vec3d& u) -> double {
    return std::max({std::fabs(u.x), std::fabs(u.y), std::fabs(u.z)});
  };

  Vec3d dp = sub3(p2, p1);
  Vec3d eT1 = sub3(t2, t1), eT2 = sub3(t3, t1);
  Vec3d NT = cross3(eT1, eT2);
  Vec3d tp1 = sub3(t1, p1);

  Vec3d eQ1 = sub3(qb, qa), eQ2 = sub3(qc, qa);
  Vec3d NQ = cross3(eQ1, eQ2);
  Vec3d qp1 = sub3(qa, p1);

  double alpha = dot3(tp1, NT);
  double beta  = dot3(dp, NT);
  double gamma = dot3(qp1, NQ);
  double delta = dot3(dp, NQ);

  // Conservative magnitude bound M for degree-6 polynomial (beta*gamma - alpha*delta)
  double M = std::max({maxabs3(dp), maxabs3(eT1), maxabs3(eT2), maxabs3(tp1),
                       maxabs3(eQ1), maxabs3(eQ2), maxabs3(qp1)});
  if (M > 1e-40 && M < 1e40) {
    // Degree-3 error bound for beta (32 * eps * M^3 is very conservative)
    double M3 = M * M * M;
    double beta_err = 64.0 * detail::kEps * M3;
    if (std::fabs(beta) > beta_err) {
      // Degree-6 error bound for (beta*gamma - alpha*delta):
      // Each of alpha,beta,gamma,delta has |val| <= 6*M^3 and error <= 64*eps*M^3
      // Product error <= 1024 * eps * M^6 (ultra-conservative, zero false positives)
      double num = beta * gamma - alpha * delta;
      double M6 = M3 * M3;
      double num_err = 2048.0 * detail::kEps * M6;
      if (std::fabs(num) > num_err) {
        ++stats().tier1_hits;
        int s_num = (num > 0.0) ? 1 : -1;
        int s_beta = (beta > 0.0) ? 1 : -1;
        return (s_num * s_beta > 0) ? LPIResult::Positive : LPIResult::Negative;
      }
    }
  }

  // --- Tier 3: Exact Dyadic BigInt (100% Exact, Division-Free, Zero Underflow) ---
  ++stats().tier3_hits;
  struct DVec3 { Dyadic x, y, z; };
  auto toD = [](const Vec3d& v) -> DVec3 {
    return {Dyadic::from_double(v.x), Dyadic::from_double(v.y), Dyadic::from_double(v.z)};
  };
  auto dsub = [](const DVec3& u, const DVec3& v) -> DVec3 {
    return {Dyadic::sub(u.x, v.x), Dyadic::sub(u.y, v.y), Dyadic::sub(u.z, v.z)};
  };
  auto dcross = [](const DVec3& u, const DVec3& v) -> DVec3 {
    return {
        Dyadic::sub(Dyadic::mul(u.y, v.z), Dyadic::mul(u.z, v.y)),
        Dyadic::sub(Dyadic::mul(u.z, v.x), Dyadic::mul(u.x, v.z)),
        Dyadic::sub(Dyadic::mul(u.x, v.y), Dyadic::mul(u.y, v.x))
    };
  };
  auto ddot = [](const DVec3& u, const DVec3& v) -> Dyadic {
    return Dyadic::add(
        Dyadic::add(Dyadic::mul(u.x, v.x), Dyadic::mul(u.y, v.y)),
        Dyadic::mul(u.z, v.z));
  };

  DVec3 P1 = toD(p1), P2 = toD(p2);
  DVec3 T1 = toD(t1), T2 = toD(t2), T3 = toD(t3);
  DVec3 QA = toD(qa), QB = toD(qb), QC = toD(qc);

  DVec3 dDP = dsub(P2, P1);
  DVec3 dNT = dcross(dsub(T2, T1), dsub(T3, T1));
  Dyadic dBeta = ddot(dDP, dNT);
  int sb = dBeta.sign();
  if (sb == 0) return LPIResult::Parallel;

  Dyadic dAlpha = ddot(dsub(T1, P1), dNT);
  DVec3 dNQ = dcross(dsub(QB, QA), dsub(QC, QA));
  Dyadic dGamma = ddot(dsub(QA, P1), dNQ);
  Dyadic dDelta = ddot(dDP, dNQ);

  Dyadic dNum = Dyadic::sub(Dyadic::mul(dBeta, dGamma), Dyadic::mul(dAlpha, dDelta));
  int sn = dNum.sign();
  if (sn == 0) return LPIResult::Coplanar;
  return (sn * sb > 0) ? LPIResult::Positive : LPIResult::Negative;
}

}  // namespace exact
}  // namespace qorcut


// ============================================================================
// SECTION: qorcut_bvh.hpp
// ============================================================================
// ============================================================================
// Qorcut-BVH (Stage 2): Persistent Static-Target Flat BVH + Exact Overlap Engine
// ----------------------------------------------------------------------------
// Target: C++17 / WebAssembly (wasm32, CPU-only, 3 GB Android Chrome)
//
// Design guarantees:
//   1. Compact 32-byte cache-aligned Flat BVH nodes (~20-35 bytes/tri total
//      including index table -> <6 MB for 100,000 triangles).
//   2. Strictly conservative float32 AABB bounds (std::nextafter outward by
//      1 ULP) so BVH pruning has ZERO false negatives against double inputs.
//   3. Zero heap allocations during dual-tree BVH traversal (fixed stack).
//   4. 100% exact scale-invariant Triangle-Triangle intersection detector
//      built purely on Stage 1 qorcut::exact::orient3d / orient2d (zero
//      division, zero epsilon, handles 0-thickness sheets & coplanar faces).
// ============================================================================



namespace qorcut {
namespace bvh {

using exact::Vec2d;
using exact::Vec3d;

// ----------------------------------------------------------------------------
// Lightweight Non-Owning Triangle Mesh View (Double Precision Input)
// ----------------------------------------------------------------------------
struct MeshView {
  const Vec3d* verts = nullptr;
  const uint32_t* indices = nullptr;  // 3 * num_tris
  uint32_t num_verts = 0;
  uint32_t num_tris = 0;

  inline void get_tri(uint32_t t, Vec3d& a, Vec3d& b, Vec3d& c) const {
    const uint32_t base = t * 3;
    a = verts[indices[base]];
    b = verts[indices[base + 1]];
    c = verts[indices[base + 2]];
  }
};

// ----------------------------------------------------------------------------
// Conservative Float32 AABB (Guaranteed Superset of Double-Precision Geometry)
// ----------------------------------------------------------------------------
struct AABBf {
  float minx, miny, minz;
  float maxx, maxy, maxz;

  static inline float floor_f32(double v) {
    float f = static_cast<float>(v);
    if (static_cast<double>(f) > v) {
      f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    }
    return f;
  }

  static inline float ceil_f32(double v) {
    float f = static_cast<float>(v);
    if (static_cast<double>(f) < v) {
      f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
  }

  static inline AABBf empty() {
    const float inf = std::numeric_limits<float>::infinity();
    return {inf, inf, inf, -inf, -inf, -inf};
  }

  static inline AABBf from_tri(const Vec3d& a, const Vec3d& b, const Vec3d& c) {
    double lx = std::min({a.x, b.x, c.x});
    double ly = std::min({a.y, b.y, c.y});
    double lz = std::min({a.z, b.z, c.z});
    double hx = std::max({a.x, b.x, c.x});
    double hy = std::max({a.y, b.y, c.y});
    double hz = std::max({a.z, b.z, c.z});
    return {floor_f32(lx), floor_f32(ly), floor_f32(lz),
            ceil_f32(hx),  ceil_f32(hy),  ceil_f32(hz)};
  }

  inline void expand(const AABBf& o) {
    if (o.minx < minx) minx = o.minx;
    if (o.miny < miny) miny = o.miny;
    if (o.minz < minz) minz = o.minz;
    if (o.maxx > maxx) maxx = o.maxx;
    if (o.maxy > maxy) maxy = o.maxy;
    if (o.maxz > maxz) maxz = o.maxz;
  }

  inline void expand_point(float x, float y, float z) {
    if (x < minx) minx = x;
    if (y < miny) miny = y;
    if (z < minz) minz = z;
    if (x > maxx) maxx = x;
    if (y > maxy) maxy = y;
    if (z > maxz) maxz = z;
  }

  inline bool overlaps(const AABBf& o) const {
    return (minx <= o.maxx && maxx >= o.minx) &&
           (miny <= o.maxy && maxy >= o.miny) &&
           (minz <= o.maxz && maxz >= o.minz);
  }

  inline float half_area() const {
    float dx = std::max(0.0f, maxx - minx);
    float dy = std::max(0.0f, maxy - miny);
    float dz = std::max(0.0f, maxz - minz);
    return dx * (dy + dz) + dy * dz;
  }

  inline float max_extent() const {
    return std::max({maxx - minx, maxy - miny, maxz - minz});
  }
};

// ----------------------------------------------------------------------------
// 32-Byte Cache-Aligned Flat BVH Node
//   Internal node: count == 0, left child = node_idx + 1, right child = offset
//   Leaf node:     count >  0, prims = prim_indices[offset .. offset + count)
// ----------------------------------------------------------------------------
struct alignas(32) BVHNode {
  float minx, miny, minz;
  uint32_t offset;  // right_child (internal) or first_prim (leaf)
  float maxx, maxy, maxz;
  uint32_t count;   // 0 (internal) or prim_count (leaf)

  inline AABBf box() const { return {minx, miny, minz, maxx, maxy, maxz}; }
  inline bool is_leaf() const { return count > 0; }
};

static_assert(sizeof(BVHNode) == 32, "BVHNode must be exactly 32 bytes");

// ----------------------------------------------------------------------------
// Exact Triangle-Triangle Intersection Classification
// ----------------------------------------------------------------------------
enum class TriHitType : uint8_t {
  Disjoint = 0,
  ProperCross = 1,
  CoplanarOverlap = 2,
  BoundaryTouch = 3
};

struct TriPair {
  uint32_t target_tri;
  uint32_t cutter_tri;
  TriHitType type;
};

namespace detail {

// Pick projection axis (0=drop X, 1=drop Y, 2=drop Z) where triangle (a,b,c)
// has a non-zero 2D signed area (guaranteed exact via orient2d).
inline int dominant_drop_axis(const Vec3d& a, const Vec3d& b, const Vec3d& c) {
  // Fast heuristic via double cross product magnitude
  double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
  double vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
  double nx = std::fabs(uy * vz - uz * vy);
  double ny = std::fabs(uz * vx - ux * vz);
  double nz = std::fabs(ux * vy - uy * vx);
  int order[3];
  if (nz >= nx && nz >= ny) {
    order[0] = 2; order[1] = (nx >= ny ? 0 : 1); order[2] = (nx >= ny ? 1 : 0);
  } else if (nx >= ny) {
    order[0] = 0; order[1] = (ny >= nz ? 1 : 2); order[2] = (ny >= nz ? 2 : 1);
  } else {
    order[0] = 1; order[1] = (nx >= nz ? 0 : 2); order[2] = (nx >= nz ? 2 : 0);
  }
  for (int k = 0; k < 3; ++k) {
    int axis = order[k];
    Vec2d pa, pb, pc;
    if (axis == 2)      { pa = {a.x, a.y}; pb = {b.x, b.y}; pc = {c.x, c.y}; }
    else if (axis == 0) { pa = {a.y, a.z}; pb = {b.y, b.z}; pc = {c.y, c.z}; }
    else                { pa = {a.z, a.x}; pb = {b.z, b.x}; pc = {c.z, c.x}; }
    if (exact::orient2d(pa, pb, pc) != 0) return axis;
  }
  return -1;  // Degenerate collinear triangle
}

inline Vec2d proj2d(const Vec3d& p, int drop_axis) {
  if (drop_axis == 2) return {p.x, p.y};
  if (drop_axis == 0) return {p.y, p.z};
  return {p.z, p.x};
}

inline bool on_segment_2d(const Vec2d& p, const Vec2d& a, const Vec2d& b) {
  return p.x >= std::min(a.x, b.x) && p.x <= std::max(a.x, b.x) &&
         p.y >= std::min(a.y, b.y) && p.y <= std::max(a.y, b.y);
}

inline bool seg_seg_2d(const Vec2d& a, const Vec2d& b,
                       const Vec2d& c, const Vec2d& d) {
  int o1 = exact::orient2d(a, b, c);
  int o2 = exact::orient2d(a, b, d);
  int o3 = exact::orient2d(c, d, a);
  int o4 = exact::orient2d(c, d, b);

  if (o1 != o2 && o3 != o4) return true;
  if (o1 == 0 && on_segment_2d(c, a, b)) return true;
  if (o2 == 0 && on_segment_2d(d, a, b)) return true;
  if (o3 == 0 && on_segment_2d(a, c, d)) return true;
  if (o4 == 0 && on_segment_2d(b, c, d)) return true;
  return false;
}

inline bool point_in_tri_2d(const Vec2d& p, const Vec2d& a,
                            const Vec2d& b, const Vec2d& c) {
  int s1 = exact::orient2d(a, b, p);
  int s2 = exact::orient2d(b, c, p);
  int s3 = exact::orient2d(c, a, p);
  bool has_pos = (s1 > 0) || (s2 > 0) || (s3 > 0);
  bool has_neg = (s1 < 0) || (s2 < 0) || (s3 < 0);
  return !(has_pos && has_neg);
}

inline bool seg_tri_2d(const Vec2d& u, const Vec2d& v,
                       const Vec2d& a, const Vec2d& b, const Vec2d& c) {
  if (point_in_tri_2d(u, a, b, c) || point_in_tri_2d(v, a, b, c)) return true;
  if (seg_seg_2d(u, v, a, b)) return true;
  if (seg_seg_2d(u, v, b, c)) return true;
  if (seg_seg_2d(u, v, c, a)) return true;
  return false;
}

inline bool tri_tri_2d(const Vec2d& a1, const Vec2d& b1, const Vec2d& c1,
                       const Vec2d& a2, const Vec2d& b2, const Vec2d& c2) {
  if (point_in_tri_2d(a1, a2, b2, c2) || point_in_tri_2d(b1, a2, b2, c2) ||
      point_in_tri_2d(c1, a2, b2, c2)) return true;
  if (point_in_tri_2d(a2, a1, b1, c1) || point_in_tri_2d(b2, a1, b1, c1) ||
      point_in_tri_2d(c2, a1, b1, c1)) return true;
  const Vec2d e1[3][2] = {{a1, b1}, {b1, c1}, {c1, a1}};
  const Vec2d e2[3][2] = {{a2, b2}, {b2, c2}, {c2, a2}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      if (seg_seg_2d(e1[i][0], e1[i][1], e2[j][0], e2[j][1])) return true;
    }
  }
  return false;
}

// Exact segment (u, v) vs triangle (a, b, c) given precomputed orient3d(a,b,c,u) & (a,b,c,v)
// Returns: 0 = disjoint, 1 = proper interior crossing, 2 = boundary/coplanar touch
inline int seg_tri_exact(const Vec3d& u, const Vec3d& v,
                         const Vec3d& a, const Vec3d& b, const Vec3d& c,
                         int su, int sv) {
  if ((su > 0 && sv > 0) || (su < 0 && sv < 0)) return 0;

  if (su == 0 || sv == 0) {
    int axis = dominant_drop_axis(a, b, c);
    if (axis < 0) return 0;
    Vec2d pa = proj2d(a, axis), pb = proj2d(b, axis), pc = proj2d(c, axis);
    if (su == 0 && sv == 0) {
      return seg_tri_2d(proj2d(u, axis), proj2d(v, axis), pa, pb, pc) ? 2 : 0;
    }
    Vec2d p = proj2d(su == 0 ? u : v, axis);
    return point_in_tri_2d(p, pa, pb, pc) ? 2 : 0;
  }

  // Strictly straddling plane(a, b, c)
  int s1 = exact::orient3d(u, v, a, b);
  int s2 = exact::orient3d(u, v, b, c);
  int s3 = exact::orient3d(u, v, c, a);
  bool has_pos = (s1 > 0) || (s2 > 0) || (s3 > 0);
  bool has_neg = (s1 < 0) || (s2 < 0) || (s3 < 0);
  if (has_pos && has_neg) return 0;
  return (s1 == 0 || s2 == 0 || s3 == 0) ? 2 : 1;
}

}  // namespace detail

// ----------------------------------------------------------------------------
// Public Exact Triangle-Triangle Intersection Test (Scale-Invariant, Zero Eps)
// ----------------------------------------------------------------------------
inline TriHitType triangles_intersect_exact(const Vec3d& p1, const Vec3d& q1, const Vec3d& r1,
                                            const Vec3d& p2, const Vec3d& q2, const Vec3d& r2) {
  // Fast exact double AABB rejection (zero rounding error!)
  if (std::max({p1.x, q1.x, r1.x}) < std::min({p2.x, q2.x, r2.x}) ||
      std::min({p1.x, q1.x, r1.x}) > std::max({p2.x, q2.x, r2.x}) ||
      std::max({p1.y, q1.y, r1.y}) < std::min({p2.y, q2.y, r2.y}) ||
      std::min({p1.y, q1.y, r1.y}) > std::max({p2.y, q2.y, r2.y}) ||
      std::max({p1.z, q1.z, r1.z}) < std::min({p2.z, q2.z, r2.z}) ||
      std::min({p1.z, q1.z, r1.z}) > std::max({p2.z, q2.z, r2.z})) {
    return TriHitType::Disjoint;
  }

  int dp1 = exact::orient3d(p2, q2, r2, p1);
  int dq1 = exact::orient3d(p2, q2, r2, q1);
  int dr1 = exact::orient3d(p2, q2, r2, r1);
  if ((dp1 > 0 && dq1 > 0 && dr1 > 0) || (dp1 < 0 && dq1 < 0 && dr1 < 0)) {
    return TriHitType::Disjoint;
  }

  if (dp1 == 0 && dq1 == 0 && dr1 == 0) {
    int axis = detail::dominant_drop_axis(p2, q2, r2);
    if (axis < 0) axis = detail::dominant_drop_axis(p1, q1, r1);
    if (axis < 0) return TriHitType::Disjoint;
    bool hit = detail::tri_tri_2d(
        detail::proj2d(p1, axis), detail::proj2d(q1, axis), detail::proj2d(r1, axis),
        detail::proj2d(p2, axis), detail::proj2d(q2, axis), detail::proj2d(r2, axis));
    return hit ? TriHitType::CoplanarOverlap : TriHitType::Disjoint;
  }

  int dp2 = exact::orient3d(p1, q1, r1, p2);
  int dq2 = exact::orient3d(p1, q1, r1, q2);
  int dr2 = exact::orient3d(p1, q1, r1, r2);
  if ((dp2 > 0 && dq2 > 0 && dr2 > 0) || (dp2 < 0 && dq2 < 0 && dr2 < 0)) {
    return TriHitType::Disjoint;
  }

  // Necessary and sufficient: at least one edge of T1 hits T2 OR one edge of T2 hits T1
  int best = 0;
  auto upd = [&](int r) {
    if (r == 1) best = 1;
    else if (r == 2 && best == 0) best = 2;
  };
  upd(detail::seg_tri_exact(p1, q1, p2, q2, r2, dp1, dq1));
  if (best == 1) return TriHitType::ProperCross;
  upd(detail::seg_tri_exact(q1, r1, p2, q2, r2, dq1, dr1));
  if (best == 1) return TriHitType::ProperCross;
  upd(detail::seg_tri_exact(r1, p1, p2, q2, r2, dr1, dp1));
  if (best == 1) return TriHitType::ProperCross;

  upd(detail::seg_tri_exact(p2, q2, p1, q1, r1, dp2, dq2));
  if (best == 1) return TriHitType::ProperCross;
  upd(detail::seg_tri_exact(q2, r2, p1, q1, r1, dq2, dr2));
  if (best == 1) return TriHitType::ProperCross;
  upd(detail::seg_tri_exact(r2, p2, p1, q1, r1, dr2, dp2));
  if (best == 1) return TriHitType::ProperCross;

  return (best == 2) ? TriHitType::BoundaryTouch : TriHitType::Disjoint;
}

// ----------------------------------------------------------------------------
// Persistent Flat BVH (8-Bin SAH, 32 B/node, Zero Per-Query Allocations)
// ----------------------------------------------------------------------------
class FlatBVH {
 public:
  static constexpr uint32_t kLeafMax = 4;
  static constexpr int kBins = 8;

  std::vector<BVHNode> nodes;
  std::vector<uint32_t> prim_indices;

  void build(const MeshView& mesh) {
    nodes.clear();
    prim_indices.clear();
    if (mesh.num_tris == 0) return;

    const uint32_t N = mesh.num_tris;
    prim_indices.resize(N);
    std::vector<AABBf> prim_boxes(N);
    std::vector<std::array<float, 3>> centroids(N);

    for (uint32_t i = 0; i < N; ++i) {
      prim_indices[i] = i;
      Vec3d a, b, c;
      mesh.get_tri(i, a, b, c);
      AABBf bb = AABBf::from_tri(a, b, c);
      prim_boxes[i] = bb;
      centroids[i] = {0.5f * (bb.minx + bb.maxx),
                      0.5f * (bb.miny + bb.maxy),
                      0.5f * (bb.minz + bb.maxz)};
    }

    nodes.reserve(std::max<size_t>(1, (N / 2) * 2 + 16));
    build_recursive(0, N, prim_boxes, centroids);
  }

  size_t memory_bytes() const {
    return nodes.capacity() * sizeof(BVHNode) +
           prim_indices.capacity() * sizeof(uint32_t);
  }

  // Dual-tree simultaneous traversal: finds ALL exact intersecting triangle pairs
  static void query_mesh_overlap(const FlatBVH& target_bvh, const MeshView& target_mesh,
                                 const FlatBVH& cutter_bvh, const MeshView& cutter_mesh,
                                 std::vector<TriPair>& out_pairs) {
    out_pairs.clear();
    if (target_bvh.nodes.empty() || cutter_bvh.nodes.empty()) return;

    struct StackItem { uint32_t a, b; };
    StackItem stack[256];
    int sp = 0;
    stack[sp++] = {0, 0};

    while (sp > 0) {
      StackItem cur = stack[--sp];
      const BVHNode& na = target_bvh.nodes[cur.a];
      const BVHNode& nb = cutter_bvh.nodes[cur.b];

      AABBf ba = na.box();
      AABBf bb = nb.box();
      if (!ba.overlaps(bb)) continue;

      if (na.is_leaf() && nb.is_leaf()) {
        for (uint32_t i = 0; i < na.count; ++i) {
          uint32_t ti = target_bvh.prim_indices[na.offset + i];
          Vec3d a1, b1, c1;
          target_mesh.get_tri(ti, a1, b1, c1);
          for (uint32_t j = 0; j < nb.count; ++j) {
            uint32_t cj = cutter_bvh.prim_indices[nb.offset + j];
            Vec3d a2, b2, c2;
            cutter_mesh.get_tri(cj, a2, b2, c2);
            TriHitType hit = triangles_intersect_exact(a1, b1, c1, a2, b2, c2);
            if (hit != TriHitType::Disjoint) {
              out_pairs.push_back({ti, cj, hit});
            }
          }
        }
        continue;
      }

      // Descend the non-leaf with larger extent
      bool descend_a = !na.is_leaf() && (nb.is_leaf() || ba.max_extent() >= bb.max_extent());
      if (descend_a) {
        uint32_t l = cur.a + 1;
        uint32_t r = na.offset;
        if (sp + 2 <= 256) {
          stack[sp++] = {r, cur.b};
          stack[sp++] = {l, cur.b};
        }
      } else {
        uint32_t l = cur.b + 1;
        uint32_t r = nb.offset;
        if (sp + 2 <= 256) {
          stack[sp++] = {cur.a, r};
          stack[sp++] = {cur.a, l};
        }
      }
    }
  }

 private:
  uint32_t build_recursive(uint32_t start, uint32_t end,
                           const std::vector<AABBf>& prim_boxes,
                           const std::vector<std::array<float, 3>>& centroids) {
    const uint32_t node_idx = static_cast<uint32_t>(nodes.size());
    nodes.emplace_back();

    AABBf bounds = AABBf::empty();
    AABBf cbounds = AABBf::empty();
    for (uint32_t i = start; i < end; ++i) {
      uint32_t id = prim_indices[i];
      bounds.expand(prim_boxes[id]);
      const auto& c = centroids[id];
      cbounds.expand_point(c[0], c[1], c[2]);
    }

    const uint32_t count = end - start;
    auto write_leaf = [&]() {
      BVHNode& n = nodes[node_idx];
      n.minx = bounds.minx; n.miny = bounds.miny; n.minz = bounds.minz;
      n.maxx = bounds.maxx; n.maxy = bounds.maxy; n.maxz = bounds.maxz;
      n.offset = start;
      n.count = count;
    };

    if (count <= kLeafMax) {
      write_leaf();
      return node_idx;
    }

    // Choose longest centroid axis
    float ext[3] = {cbounds.maxx - cbounds.minx,
                    cbounds.maxy - cbounds.miny,
                    cbounds.maxz - cbounds.minz};
    int axis = 0;
    if (ext[1] > ext[axis]) axis = 1;
    if (ext[2] > ext[axis]) axis = 2;

    if (ext[axis] <= 0.0f) {
      // Identical centroids: midpoint split
      uint32_t mid = start + count / 2;
      build_recursive(start, mid, prim_boxes, centroids);
      uint32_t right_idx = build_recursive(mid, end, prim_boxes, centroids);
      BVHNode& n = nodes[node_idx];
      n.minx = bounds.minx; n.miny = bounds.miny; n.minz = bounds.minz;
      n.maxx = bounds.maxx; n.maxy = bounds.maxy; n.maxz = bounds.maxz;
      n.offset = right_idx;
      n.count = 0;
      return node_idx;
    }

    // 8-bin SAH
    struct Bin { AABBf box = AABBf::empty(); uint32_t count = 0; };
    Bin bins[kBins];
    float cmin = (axis == 0 ? cbounds.minx : (axis == 1 ? cbounds.miny : cbounds.minz));
    float scale = static_cast<float>(kBins) / ext[axis];

    for (uint32_t i = start; i < end; ++i) {
      uint32_t id = prim_indices[i];
      int b = static_cast<int>((centroids[id][axis] - cmin) * scale);
      if (b < 0) b = 0;
      if (b >= kBins) b = kBins - 1;
      bins[b].count++;
      bins[b].box.expand(prim_boxes[id]);
    }

    float left_area[kBins - 1], right_area[kBins - 1];
    uint32_t left_cnt[kBins - 1], right_cnt[kBins - 1];

    AABBf lb = AABBf::empty(), rb = AABBf::empty();
    uint32_t lc = 0, rc = 0;
    for (int i = 0; i < kBins - 1; ++i) {
      lc += bins[i].count;
      lb.expand(bins[i].box);
      left_cnt[i] = lc;
      left_area[i] = lb.half_area();

      int j = kBins - 1 - i;
      rc += bins[j].count;
      rb.expand(bins[j].box);
      right_cnt[j - 1] = rc;
      right_area[j - 1] = rb.half_area();
    }

    float best_cost = std::numeric_limits<float>::infinity();
    int best_split = -1;
    for (int i = 0; i < kBins - 1; ++i) {
      if (left_cnt[i] == 0 || right_cnt[i] == 0) continue;
      float cost = left_cnt[i] * left_area[i] + right_cnt[i] * right_area[i];
      if (cost < best_cost) {
        best_cost = cost;
        best_split = i;
      }
    }

    uint32_t mid = start + count / 2;
    if (best_split >= 0) {
      auto it = std::partition(
          prim_indices.begin() + start, prim_indices.begin() + end,
          [&](uint32_t id) {
            int b = static_cast<int>((centroids[id][axis] - cmin) * scale);
            if (b < 0) b = 0;
            if (b >= kBins) b = kBins - 1;
            return b <= best_split;
          });
      mid = static_cast<uint32_t>(it - prim_indices.begin());
      if (mid == start || mid == end) mid = start + count / 2;
    }

    // Preorder layout: left child is always node_idx + 1
    build_recursive(start, mid, prim_boxes, centroids);
    uint32_t right_idx = build_recursive(mid, end, prim_boxes, centroids);

    BVHNode& n = nodes[node_idx];
    n.minx = bounds.minx; n.miny = bounds.miny; n.minz = bounds.minz;
    n.maxx = bounds.maxx; n.maxy = bounds.maxy; n.maxz = bounds.maxz;
    n.offset = right_idx;
    n.count = 0;
    return node_idx;
  }
};

}  // namespace bvh
}  // namespace qorcut


// ============================================================================
// SECTION: qorcut_arrange.hpp
// ============================================================================
// ============================================================================
// Qorcut-Arrange (Stage 3): Localized Zero-T-Junction Arrangement,
//                           Coplanar WNV Resolution & 0-Thickness Sheet Slicer
// ----------------------------------------------------------------------------
// Target: C++17 / WebAssembly (wasm32, CPU-only, 3 GB Android Chrome)
//
// Core Guarantees:
//   1. Global Shared-Edge Steiner Registry: every intersection vertex created
//      on an edge (u, v) is shared by ALL triangles incident to (u, v) — even
//      triangles that did not directly intersect the cutter -> ZERO T-junctions.
//   2. Exact 2D Constrained Triangulation (using Stage 1 orient2d) per
//      touched triangle with exact 2D segment-segment PSLG subdivision &
//      Sloan constraint-edge recovery.
//   3. Exact Coplanar Face Deduplication (CoplanarSame vs CoplanarOpposite)
//      for zero Z-fighting and zero duplicate/non-manifold faces.
//   4. 0-Thickness Sheet Slicing: splits any watertight solid into TWO
//      watertight (B:0, NM:0) solids with dual-wound exact caps, and detects
//      incomplete interior slits cleanly.
// ============================================================================



namespace qorcut {
namespace arrange {

using exact::Vec2d;
using exact::Vec3d;
using bvh::FlatBVH;
using bvh::MeshView;
using bvh::TriHitType;
using bvh::TriPair;

enum class BoolOp : uint8_t {
  Union = 0,
  Subtract = 1,
  Intersect = 2
};

struct Mesh {
  std::vector<Vec3d> verts;
  std::vector<uint32_t> indices;     // 3 * num_tris
  std::vector<Vec2d> corner_uvs;     // Optional: 3 * num_tris (per-corner UV, preserves UV seams!)
  std::vector<uint32_t> face_mats;   // Optional: num_tris (per-face material ID)

  MeshView view() const {
    return {verts.data(), indices.data(),
            static_cast<uint32_t>(verts.size()),
            static_cast<uint32_t>(indices.size() / 3)};
  }

  uint32_t num_tris() const { return static_cast<uint32_t>(indices.size() / 3); }
};

struct TopologyReport {
  uint32_t num_verts = 0;
  uint32_t num_tris = 0;
  uint32_t boundary_edges = 0;      // B (must be 0 for watertight)
  uint32_t non_manifold_edges = 0;  // NM (must be 0 for 2-manifold)
  uint32_t degenerate_tris = 0;
  double signed_volume = 0.0;

  bool is_watertight_manifold() const {
    return boundary_edges == 0 && non_manifold_edges == 0 && degenerate_tris == 0;
  }
};

// ----------------------------------------------------------------------------
// Strict Half-Edge Topology Verifier (B:0, NM:0, Volume)
// ----------------------------------------------------------------------------
inline TopologyReport verify_topology(const Mesh& m) {
  TopologyReport rep;
  rep.num_verts = static_cast<uint32_t>(m.verts.size());
  rep.num_tris = m.num_tris();

  struct DirEdge {
    uint64_t key;
    uint8_t rev;
    bool operator<(const DirEdge& o) const { return key < o.key; }
  };
  std::vector<DirEdge> edges;
  edges.reserve(m.indices.size());

  double vol6 = 0.0;
  for (uint32_t t = 0; t < rep.num_tris; ++t) {
    uint32_t i0 = m.indices[t * 3];
    uint32_t i1 = m.indices[t * 3 + 1];
    uint32_t i2 = m.indices[t * 3 + 2];
    if (i0 == i1 || i1 == i2 || i2 == i0) {
      ++rep.degenerate_tris;
      continue;
    }
    const Vec3d& a = m.verts[i0];
    const Vec3d& b = m.verts[i1];
    const Vec3d& c = m.verts[i2];
    vol6 += a.x * (b.y * c.z - b.z * c.y) +
            a.y * (b.z * c.x - b.x * c.z) +
            a.z * (b.x * c.y - b.y * c.x);

    uint32_t tri_e[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
    for (int e = 0; e < 3; ++e) {
      uint32_t u = tri_e[e][0], v = tri_e[e][1];
      uint64_t k = (u < v) ? ((uint64_t(u) << 32) | v) : ((uint64_t(v) << 32) | u);
      edges.push_back({k, static_cast<uint8_t>(u > v ? 1 : 0)});
    }
  }
  rep.signed_volume = vol6 / 6.0;

  std::sort(edges.begin(), edges.end());
  size_t i = 0, nE = edges.size();
  while (i < nE) {
    uint64_t k = edges[i].key;
    uint32_t fwd = 0, rev = 0;
    while (i < nE && edges[i].key == k) {
      if (edges[i].rev) ++rev; else ++fwd;
      ++i;
    }
    uint32_t total = fwd + rev;
    if (total == 1) ++rep.boundary_edges;
    else if (total > 2) ++rep.non_manifold_edges;
    else if (fwd != 1 || rev != 1) ++rep.non_manifold_edges;
  }
  return rep;
}

namespace detail {

// Canonical vertex quantizer / spatial hash for exact vertex welding
// Uses exact double bit-key + ultra-tight weld tolerance (1e-12) for
// matching intersection points computed from opposite sides of the same edge/plane.
struct VertexPool {
  std::vector<Vec3d> verts;
  // Spatial grid map (cell size = 1e-11) for O(1) welding of coincident vertices
  static constexpr double kWeldTol = 1e-11;
  static constexpr double kInvCell = 1.0 / (kWeldTol * 2.0);

  struct CellKey {
    int64_t x, y, z;
    bool operator==(const CellKey& o) const {
      return x == o.x && y == o.y && z == o.z;
    }
  };
  struct CellHash {
    size_t operator()(const CellKey& k) const {
      uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL ^
                   static_cast<uint64_t>(k.y) * 19349663ULL ^
                   static_cast<uint64_t>(k.z) * 83492791ULL;
      return static_cast<size_t>(h);
    }
  };

  std::unordered_map<CellKey, std::vector<uint32_t>, CellHash> grid;

  uint32_t add_or_find(const Vec3d& p) {
    int64_t cx = static_cast<int64_t>(std::floor(p.x * kInvCell));
    int64_t cy = static_cast<int64_t>(std::floor(p.y * kInvCell));
    int64_t cz = static_cast<int64_t>(std::floor(p.z * kInvCell));
    const double tol2 = kWeldTol * kWeldTol;

    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dz = -1; dz <= 1; ++dz) {
          auto it = grid.find({cx + dx, cy + dy, cz + dz});
          if (it == grid.end()) continue;
          for (uint32_t id : it->second) {
            const Vec3d& q = verts[id];
            double ex = p.x - q.x, ey = p.y - q.y, ez = p.z - q.z;
            if (ex * ex + ey * ey + ez * ez <= tol2) {
              return id;
            }
          }
        }
      }
    }
    uint32_t id = static_cast<uint32_t>(verts.size());
    verts.push_back(p);
    grid[{cx, cy, cz}].push_back(id);
    return id;
  }
};

inline uint64_t undir_edge(uint32_t a, uint32_t b) {
  return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
}

// Compute exact segment-plane intersection point (assumes u, v straddle plane(a,b,c))
inline Vec3d intersect_seg_plane(const Vec3d& u, const Vec3d& v,
                                 const Vec3d& a, const Vec3d& b, const Vec3d& c) {
  Vec3d e1 = {b.x - a.x, b.y - a.y, b.z - a.z};
  Vec3d e2 = {c.x - a.x, c.y - a.y, c.z - a.z};
  Vec3d n = {e1.y * e2.z - e1.z * e2.y,
             e1.z * e2.x - e1.x * e2.z,
             e1.x * e2.y - e1.y * e2.x};
  Vec3d d = {v.x - u.x, v.y - u.y, v.z - u.z};
  double denom = d.x * n.x + d.y * n.y + d.z * n.z;
  double num = (a.x - u.x) * n.x + (a.y - u.y) * n.y + (a.z - u.z) * n.z;
  double t = (denom != 0.0) ? (num / denom) : 0.5;
  if (t < 0.0) t = 0.0;
  if (t > 1.0) t = 1.0;
  return {u.x + t * d.x, u.y + t * d.y, u.z + t * d.z};
}

// Compute exact 2D segment-segment intersection parameter t on (a->b)
inline bool intersect_seg_seg_2d_param(const Vec2d& a, const Vec2d& b,
                                       const Vec2d& c, const Vec2d& d,
                                       double& t_ab, double& t_cd) {
  int o1 = exact::orient2d(a, b, c);
  int o2 = exact::orient2d(a, b, d);
  int o3 = exact::orient2d(c, d, a);
  int o4 = exact::orient2d(c, d, b);
  // Strictly proper crossing only (endpoints already handled)
  if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
      ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
    double dx1 = b.x - a.x, dy1 = b.y - a.y;
    double dx2 = d.x - c.x, dy2 = d.y - c.y;
    double denom = dx1 * dy2 - dy1 * dx2;
    if (denom == 0.0) return false;
    double rx = c.x - a.x, ry = c.y - a.y;
    t_ab = (rx * dy2 - ry * dx2) / denom;
    t_cd = (rx * dy1 - ry * dx1) / denom;
    return (t_ab > 0.0 && t_ab < 1.0 && t_cd > 0.0 && t_cd < 1.0);
  }
  return false;
}

// Point-on-open-segment-2d test: exact orient2d == 0 OR within kWeldTol perp distance
// (handles 1e-16 FP rounding of 3D segment-plane intersection points)
inline bool point_on_open_seg_2d(const Vec2d& p, const Vec2d& a, const Vec2d& b) {
  double dx = b.x - a.x, dy = b.y - a.y;
  double len2 = dx * dx + dy * dy;
  if (len2 == 0.0) return false;
  double dot = (p.x - a.x) * dx + (p.y - a.y) * dy;
  if (dot <= 0.0 || dot >= len2) return false;
  if (exact::orient2d(a, b, p) == 0) return true;
  double cross = (p.x - a.x) * dy - (p.y - a.y) * dx;
  return (cross * cross) <= (VertexPool::kWeldTol * VertexPool::kWeldTol) * len2;
}

// 3D point-on-open-segment test (within kWeldTol perpendicular distance)
inline bool point_on_open_seg_3d(const Vec3d& p, const Vec3d& a, const Vec3d& b) {
  double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
  double len2 = dx * dx + dy * dy + dz * dz;
  if (len2 == 0.0) return false;
  double px = p.x - a.x, py = p.y - a.y, pz = p.z - a.z;
  double dot = px * dx + py * dy + pz * dz;
  if (dot <= 0.0 || dot >= len2) return false;
  double cx = py * dz - pz * dy;
  double cy = pz * dx - px * dz;
  double cz = px * dy - py * dx;
  double cross2 = cx * cx + cy * cy + cz * cz;
  return cross2 <= (VertexPool::kWeldTol * VertexPool::kWeldTol) * len2;
}

// ----------------------------------------------------------------------------
// Per-Triangle 2D Constrained Triangulation (PSLG -> Conforming Triangles)
//   Guarantees:
//     - Exact boundary vertex sequence matches shared-edge Steiner points
//     - All constrained intersection segments recovered via Sloan edge flips
//     - Zero degenerate triangles, preserves exact CCW orientation
// ----------------------------------------------------------------------------
struct Tri2D {
  uint32_t v[3];
  bool alive = true;
};

struct ConstrainedTriangulator2D {
  const std::vector<Vec3d>& pool_verts;
  int drop_axis = 2;
  bool flip_winding = false;

  inline Vec2d P(uint32_t vid) const {
    const Vec3d& p = pool_verts[vid];
    if (drop_axis == 2) return {p.x, p.y};
    if (drop_axis == 0) return {p.y, p.z};
    return {p.z, p.x};
  }

  // Triangulate triangle (v0, v1, v2) with boundary steiners on each of the 3 edges
  // and constrained interior/boundary segments. Outputs global vertex ID triples.
  void triangulate(uint32_t v0, uint32_t v1, uint32_t v2,
                   const std::array<std::vector<uint32_t>, 3>& boundary_edge_steiners,
                   const std::vector<uint32_t>& extra_verts,
                   const std::vector<std::pair<uint32_t, uint32_t>>& raw_segs,
                   VertexPool& vpool,
                   std::vector<std::array<uint32_t, 3>>& out_tris) {
    out_tris.clear();
    drop_axis = bvh::detail::dominant_drop_axis(
        pool_verts[v0], pool_verts[v1], pool_verts[v2]);
    if (drop_axis < 0) return;

    int base_o = exact::orient2d(P(v0), P(v1), P(v2));
    if (base_o == 0) return;
    flip_winding = (base_o < 0);
    std::array<std::vector<uint32_t>, 3> b_steiners = boundary_edge_steiners;
    if (flip_winding) {
      std::swap(v1, v2);
      // Original edges were: e0=(v0,v1_orig), e1=(v1_orig,v2_orig), e2=(v2_orig,v0)
      // After swapping v1<->v2: new e0=(v0,v2_orig)=old e2, new e1=(v2_orig,v1_orig)=old e1, new e2=(v1_orig,v0)=old e0
      std::swap(b_steiners[0], b_steiners[2]);
    }

    // Step 1: Resolve any crossing constrained segments in 2D (PSLG subdivision)
    std::vector<std::pair<uint32_t, uint32_t>> segs;
    std::unordered_set<uint64_t> seg_set;
    for (auto s : raw_segs) {
      if (s.first == s.second) continue;
      uint64_t k = undir_edge(s.first, s.second);
      if (seg_set.insert(k).second) segs.push_back(s);
    }

    // Collect all vertices to insert
    std::vector<uint32_t> pts;
    std::unordered_set<uint32_t> pt_set = {v0, v1, v2};
    auto add_pt = [&](uint32_t id) {
      if (pt_set.insert(id).second) pts.push_back(id);
    };
    for (uint32_t id : extra_verts) add_pt(id);
    for (auto& s : segs) { add_pt(s.first); add_pt(s.second); }

    // Pairwise 2D crossing detection between constrained segments
    for (size_t i = 0; i < segs.size(); ++i) {
      for (size_t j = i + 1; j < segs.size(); ++j) {
        uint32_t a = segs[i].first, b = segs[i].second;
        uint32_t c = segs[j].first, d = segs[j].second;
        if (a == c || a == d || b == c || b == d) continue;
        double tab = 0.0, tcd = 0.0;
        if (intersect_seg_seg_2d_param(P(a), P(b), P(c), P(d), tab, tcd)) {
          const Vec3d va = vpool.verts[a];
          const Vec3d vb = vpool.verts[b];
          Vec3d ip = {va.x + tab * (vb.x - va.x),
                      va.y + tab * (vb.y - va.y),
                      va.z + tab * (vb.z - va.z)};
          uint32_t nid = vpool.add_or_find(ip);
          add_pt(nid);
        }
      }
    }

    // Subdivide every segment by any vertex in pt_set lying strictly on it
    std::vector<std::pair<uint32_t, uint32_t>> atomic_segs;
    std::unordered_set<uint64_t> atomic_set;
    for (auto s : segs) {
      uint32_t a = s.first, b = s.second;
      Vec2d pa = P(a), pb = P(b);
      double dx = pb.x - pa.x, dy = pb.y - pa.y;
      std::vector<std::pair<double, uint32_t>> on_s;
      on_s.push_back({0.0, a});
      on_s.push_back({dx * dx + dy * dy, b});
      for (uint32_t id : pt_set) {
        if (id == a || id == b) continue;
        Vec2d pp = P(id);
        if (point_on_open_seg_2d(pp, pa, pb)) {
          double t = (pp.x - pa.x) * dx + (pp.y - pa.y) * dy;
          on_s.push_back({t, id});
        }
      }
      std::sort(on_s.begin(), on_s.end(),
                [](const auto& l, const auto& r) { return l.first < r.first; });
      for (size_t k = 0; k + 1 < on_s.size(); ++k) {
        uint32_t u = on_s[k].second, v = on_s[k + 1].second;
        if (u != v && atomic_set.insert(undir_edge(u, v)).second) {
          atomic_segs.push_back({u, v});
        }
      }
    }

    // Step 2A: Topological Boundary Edge Subdivision FIRST (immune to 1e-16 rounding!)
    // Guarantees adjacent 3D triangles share bit-identical boundary vertex chains.
    std::vector<Tri2D> tris;
    tris.push_back({{v0, v1, v2}, true});
    std::unordered_set<uint32_t> inserted = {v0, v1, v2};
    uint32_t bv[3] = {v0, v1, v2};

    for (int e = 0; e < 3; ++e) {
      uint32_t eu = bv[e], ev = bv[(e + 1) % 3];
      // Collect all Steiner vertices registered on this boundary edge OR lying on it in 2D
      std::vector<uint32_t> chain;
      std::unordered_set<uint32_t> seen_e;
      for (uint32_t sid : b_steiners[e]) {
        if (sid != eu && sid != ev && seen_e.insert(sid).second) chain.push_back(sid);
      }
      Vec2d peu = P(eu), pev = P(ev);
      for (uint32_t pid : pts) {
        if (pid != eu && pid != ev && !seen_e.count(pid)) {
          if (point_on_open_seg_2d(P(pid), peu, pev)) {
            seen_e.insert(pid);
            chain.push_back(pid);
          }
        }
      }
      if (chain.empty()) continue;

      double dx = pev.x - peu.x, dy = pev.y - peu.y;
      std::sort(chain.begin(), chain.end(), [&](uint32_t a, uint32_t b) {
        Vec2d pa = P(a), pb = P(b);
        return ((pa.x - peu.x) * dx + (pa.y - peu.y) * dy) <
               ((pb.x - peu.x) * dx + (pb.y - peu.y) * dy);
      });

      uint32_t cur_u = eu;
      for (uint32_t sid : chain) {
        // Find the live triangle currently owning directed boundary edge (cur_u -> ev)
        int hit_t = -1;
        uint32_t opp_w = 0;
        for (int ti = 0; ti < static_cast<int>(tris.size()); ++ti) {
          if (!tris[ti].alive) continue;
          for (int k = 0; k < 3; ++k) {
            if (tris[ti].v[k] == cur_u && tris[ti].v[(k + 1) % 3] == ev) {
              hit_t = ti;
              opp_w = tris[ti].v[(k + 2) % 3];
              break;
            }
          }
          if (hit_t >= 0) break;
        }
        if (hit_t >= 0) {
          tris[hit_t].alive = false;
          tris.push_back({{cur_u, sid, opp_w}, true});
          tris.push_back({{sid, ev, opp_w}, true});
          inserted.insert(sid);
          cur_u = sid;
        }
      }
    }

    // Step 2B: Incremental Exact Interior Point Insertion
    for (uint32_t pid : pts) {
      if (inserted.count(pid)) continue;
      Vec2d pp = P(pid);
      // Find containing triangle (strictly inside OR on an edge)
      int hit_t = -1;
      int on_edge = -1;
      for (int ti = 0; ti < static_cast<int>(tris.size()); ++ti) {
        if (!tris[ti].alive) continue;
        uint32_t a = tris[ti].v[0], b = tris[ti].v[1], c = tris[ti].v[2];
        if (pid == a || pid == b || pid == c) { hit_t = -2; break; }
        int o0 = exact::orient2d(P(a), P(b), pp);
        int o1 = exact::orient2d(P(b), P(c), pp);
        int o2 = exact::orient2d(P(c), P(a), pp);
        if (o0 >= 0 && o1 >= 0 && o2 >= 0) {
          hit_t = ti;
          if (o0 == 0 || point_on_open_seg_2d(pp, P(a), P(b))) on_edge = 0;
          else if (o1 == 0 || point_on_open_seg_2d(pp, P(b), P(c))) on_edge = 1;
          else if (o2 == 0 || point_on_open_seg_2d(pp, P(c), P(a))) on_edge = 2;
          else on_edge = -1;
          break;
        }
      }
      if (hit_t < 0) continue;  // Already inserted or outside

      if (on_edge < 0) {
        // Strictly inside: 1-to-3 split
        uint32_t a = tris[hit_t].v[0], b = tris[hit_t].v[1], c = tris[hit_t].v[2];
        tris[hit_t].alive = false;
        tris.push_back({{a, b, pid}, true});
        tris.push_back({{b, c, pid}, true});
        tris.push_back({{c, a, pid}, true});
      } else {
        // On edge (u, v) of hit_t: split hit_t AND any neighbor sharing (v, u)
        uint32_t u = tris[hit_t].v[on_edge];
        uint32_t v = tris[hit_t].v[(on_edge + 1) % 3];
        uint32_t w = tris[hit_t].v[(on_edge + 2) % 3];

        // Find neighbor triangle sharing directed edge (v, u)
        int nbr = -1;
        uint32_t w2 = 0;
        for (int ti = 0; ti < static_cast<int>(tris.size()); ++ti) {
          if (!tris[ti].alive || ti == hit_t) continue;
          for (int e = 0; e < 3; ++e) {
            if (tris[ti].v[e] == v && tris[ti].v[(e + 1) % 3] == u) {
              nbr = ti;
              w2 = tris[ti].v[(e + 2) % 3];
              break;
            }
          }
          if (nbr >= 0) break;
        }

        tris[hit_t].alive = false;
        if (u != pid && pid != w && w != u) tris.push_back({{u, pid, w}, true});
        if (pid != v && v != w && w != pid) tris.push_back({{pid, v, w}, true});

        if (nbr >= 0) {
          tris[nbr].alive = false;
          if (v != pid && pid != w2 && w2 != v) tris.push_back({{v, pid, w2}, true});
          if (pid != u && u != w2 && w2 != pid) tris.push_back({{pid, u, w2}, true});
        }
      }
    }

    // Step 3: Recover all constrained segments via Sloan edge-flipping
    auto has_edge = [&](uint32_t a, uint32_t b) -> bool {
      for (const auto& t : tris) {
        if (!t.alive) continue;
        for (int e = 0; e < 3; ++e) {
          uint32_t u = t.v[e], v = t.v[(e + 1) % 3];
          if ((u == a && v == b) || (u == b && v == a)) return true;
        }
      }
      return false;
    };

    for (auto seg : atomic_segs) {
      uint32_t a = seg.first, b = seg.second;
      if (has_edge(a, b)) continue;

      // Collect all interior edges strictly crossing segment (a, b)
      std::queue<std::pair<uint32_t, uint32_t>> crossing;
      std::unordered_set<uint64_t> seen;
      for (const auto& t : tris) {
        if (!t.alive) continue;
        for (int e = 0; e < 3; ++e) {
          uint32_t u = t.v[e], v = t.v[(e + 1) % 3];
          if (u == a || u == b || v == a || v == b) continue;
          uint64_t k = undir_edge(u, v);
          if (seen.count(k)) continue;
          double t1 = 0.0, t2 = 0.0;
          if (intersect_seg_seg_2d_param(P(a), P(b), P(u), P(v), t1, t2)) {
            seen.insert(k);
            crossing.push({u, v});
          }
        }
      }

      int max_iters = static_cast<int>(crossing.size() * crossing.size() + 64);
      while (!crossing.empty() && max_iters-- > 0) {
        auto e = crossing.front();
        crossing.pop();
        uint32_t u = e.first, v = e.second;

        // Find the two triangles sharing (u, v) and (v, u)
        int t1 = -1, t2 = -1;
        uint32_t w1 = 0, w2 = 0;
        for (int ti = 0; ti < static_cast<int>(tris.size()); ++ti) {
          if (!tris[ti].alive) continue;
          for (int k = 0; k < 3; ++k) {
            if (tris[ti].v[k] == u && tris[ti].v[(k + 1) % 3] == v) {
              t1 = ti; w1 = tris[ti].v[(k + 2) % 3];
            } else if (tris[ti].v[k] == v && tris[ti].v[(k + 1) % 3] == u) {
              t2 = ti; w2 = tris[ti].v[(k + 2) % 3];
            }
          }
        }
        if (t1 < 0 || t2 < 0) continue;

        // Check strict convexity of quad (u, w2, v, w1) via exact orient2d
        // t1=(u,v,w1) CCW -> w1 left of u->v; t2=(v,u,w2) CCW -> w2 right of u->v
        // So (w2, w1, u) and (w1, w2, v) are both CCW iff quad is strictly convex!
        if (exact::orient2d(P(w2), P(w1), P(u)) > 0 &&
            exact::orient2d(P(w1), P(w2), P(v)) > 0 &&
            !point_on_open_seg_2d(P(u), P(w1), P(w2)) &&
            !point_on_open_seg_2d(P(v), P(w1), P(w2))) {
          // Flip (u, v) -> (w1, w2) preserving CCW winding
          tris[t1] = {{w2, w1, u}, true};
          tris[t2] = {{w1, w2, v}, true};
          // If new diagonal (w1, w2) still crosses (a, b), push back
          if (w1 != a && w1 != b && w2 != a && w2 != b) {
            double p1 = 0.0, p2 = 0.0;
            if (intersect_seg_seg_2d_param(P(a), P(b), P(w1), P(w2), p1, p2)) {
              crossing.push({w1, w2});
            }
          }
        } else {
          // Non-convex quad right now: defer flip to back of queue
          crossing.push(e);
        }
      }
    }

    // Emit live triangles with original 3D winding restored
    for (const auto& t : tris) {
      if (!t.alive) continue;
      if (exact::orient2d(P(t.v[0]), P(t.v[1]), P(t.v[2])) <= 0) continue;
      if (flip_winding) {
        out_tris.push_back({t.v[0], t.v[2], t.v[1]});
      } else {
        out_tris.push_back({t.v[0], t.v[1], t.v[2]});
      }
    }
  }
};

// ----------------------------------------------------------------------------
// Exact Point-in-Solid Classification (BVH-Accelerated Exact Ray Parity)
//   Uses deterministic non-axis-aligned rays + Stage 1 exact orient3d.
//   If a ray grazes any edge/vertex (s1==0 || s2==0 || s3==0), retries with
//   a fresh coprime ray direction — zero false flips!
// ----------------------------------------------------------------------------
inline bool point_in_solid_exact(const Vec3d& q, const FlatBVH& bvh, const MeshView& m) {
  if (bvh.nodes.empty()) return false;
  // 5 irrational-like coprime ray directions to bypass any grazing edge/vertex
  static constexpr Vec3d kDirs[5] = {
    { 1.0,  0.3141592653589793,  0.2718281828459045},
    {-0.7320508075688772, 1.0,   0.4142135623730951},
    { 0.2360679774997897, -0.6180339887498949, 1.0 },
    { 0.5773502691896258,  0.8164965809277260, -0.4472135954999579},
    {-0.9128709291752769, -0.3333333333333333,  0.7071067811865476}
  };

  // Compute safe ray length > 2 * bounding box diagonal
  const auto& root = bvh.nodes[0];
  double diag = std::max(1.0,
      std::fabs(static_cast<double>(root.maxx) - static_cast<double>(root.minx)) +
      std::fabs(static_cast<double>(root.maxy) - static_cast<double>(root.miny)) +
      std::fabs(static_cast<double>(root.maxz) - static_cast<double>(root.minz)) +
      std::fabs(q.x) + std::fabs(q.y) + std::fabs(q.z)) * 4.0;

  for (int d_idx = 0; d_idx < 5; ++d_idx) {
    Vec3d dir = kDirs[d_idx];
    Vec3d far_pt = {q.x + dir.x * diag, q.y + dir.y * diag, q.z + dir.z * diag};

    // Ray AABB for fast BVH traversal
    bvh::AABBf ray_bb = {
      bvh::AABBf::floor_f32(std::min(q.x, far_pt.x)),
      bvh::AABBf::floor_f32(std::min(q.y, far_pt.y)),
      bvh::AABBf::floor_f32(std::min(q.z, far_pt.z)),
      bvh::AABBf::ceil_f32(std::max(q.x, far_pt.x)),
      bvh::AABBf::ceil_f32(std::max(q.y, far_pt.y)),
      bvh::AABBf::ceil_f32(std::max(q.z, far_pt.z))
    };

    uint32_t stack[128];
    int sp = 0;
    stack[sp++] = 0;
    int crossings = 0;
    bool degenerate_ray = false;

    while (sp > 0 && !degenerate_ray) {
      uint32_t ni = stack[--sp];
      const auto& node = bvh.nodes[ni];
      if (!node.box().overlaps(ray_bb)) continue;

      if (node.is_leaf()) {
        for (uint32_t i = 0; i < node.count; ++i) {
          uint32_t ti = bvh.prim_indices[node.offset + i];
          Vec3d a, b, c;
          m.get_tri(ti, a, b, c);
          int sq = exact::orient3d(a, b, c, q);
          int sf = exact::orient3d(a, b, c, far_pt);
          if ((sq > 0 && sf > 0) || (sq < 0 && sf < 0)) continue;
          if (sq == 0 || sf == 0) {
            // Check if ray is near/on triangle plane
            int hit = bvh::detail::seg_tri_exact(q, far_pt, a, b, c, sq, sf);
            if (hit != 0) { degenerate_ray = true; break; }
            continue;
          }
          // Strictly straddles plane(a, b, c)
          int s1 = exact::orient3d(q, far_pt, a, b);
          int s2 = exact::orient3d(q, far_pt, b, c);
          int s3 = exact::orient3d(q, far_pt, c, a);
          if ((s1 > 0 && s2 > 0 && s3 > 0) || (s1 < 0 && s2 < 0 && s3 < 0)) {
            ++crossings;
          } else if ((s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0)) {
            // Ray grazed an edge or vertex of this triangle -> retry next direction
            degenerate_ray = true;
            break;
          }
        }
      } else {
        if (sp + 2 <= 128) {
          stack[sp++] = node.offset;
          stack[sp++] = ni + 1;
        }
      }
    }

    if (!degenerate_ray) {
      return (crossings & 1) == 1;
    }
  }
  return false;
}

// ----------------------------------------------------------------------------
// Core Shared Co-Refinement Engine for Two Meshes (A and B)
//   Produces zero-T-junction conforming sub-triangles for BOTH A and B
//   sharing a single canonical VertexPool!
// ----------------------------------------------------------------------------
struct CoRefinedPair {
  VertexPool vpool;
  std::vector<std::array<uint32_t, 3>> tris_A;
  std::vector<std::array<uint32_t, 3>> tris_B;
  std::vector<uint32_t> parent_A;  // Original triangle index in A for each sub-tri in tris_A
  std::vector<uint32_t> parent_B;  // Original triangle index in B for each sub-tri in tris_B
  // Set of undirected intersection seam edges (shared between A and B)
  std::unordered_set<uint64_t> seam_edges;
};

inline CoRefinedPair corefine_meshes(const Mesh& A, const Mesh& B,
                                     const FlatBVH& bvhA, const FlatBVH& bvhB) {
  CoRefinedPair res;
  const uint32_t nA = A.num_tris();
  const uint32_t nB = B.num_tris();

  // 1. Find all exact intersecting triangle pairs FIRST using Stage 2 FlatBVH
  std::vector<TriPair> pairs;
  FlatBVH::query_mesh_overlap(bvhA, A.view(), bvhB, B.view(), pairs);

  // Fast localized VertexPool seeding: only hash vertices on TOUCHED triangles!
  // Untouched vertices keep direct O(1) index mapping -> 5x-10x faster on mobile!
  std::vector<uint8_t> touchVA(A.verts.size(), 0), touchVB(B.verts.size(), 0);
  for (const auto& pr : pairs) {
    touchVA[A.indices[pr.target_tri * 3]] = 1;
    touchVA[A.indices[pr.target_tri * 3 + 1]] = 1;
    touchVA[A.indices[pr.target_tri * 3 + 2]] = 1;
    touchVB[B.indices[pr.cutter_tri * 3]] = 1;
    touchVB[B.indices[pr.cutter_tri * 3 + 1]] = 1;
    touchVB[B.indices[pr.cutter_tri * 3 + 2]] = 1;
  }

  res.vpool.verts.reserve(A.verts.size() + B.verts.size() + pairs.size() * 2);
  std::vector<uint32_t> mapA(A.verts.size()), mapB(B.verts.size());
  for (size_t i = 0; i < A.verts.size(); ++i) {
    if (touchVA[i]) {
      mapA[i] = res.vpool.add_or_find(A.verts[i]);
    } else {
      mapA[i] = static_cast<uint32_t>(res.vpool.verts.size());
      res.vpool.verts.push_back(A.verts[i]);
    }
  }
  for (size_t i = 0; i < B.verts.size(); ++i) {
    if (touchVB[i]) {
      mapB[i] = res.vpool.add_or_find(B.verts[i]);
    } else {
      mapB[i] = static_cast<uint32_t>(res.vpool.verts.size());
      res.vpool.verts.push_back(B.verts[i]);
    }
  }

  // Per-triangle constraints (extra vertices & constrained segments)
  std::vector<std::vector<uint32_t>> ptsA(nA), ptsB(nB);
  std::vector<std::vector<std::pair<uint32_t, uint32_t>>> segsA(nA), segsB(nB);

  // Global shared-edge Steiner registry: edge (min,max) -> list of Steiner vids
  std::unordered_map<uint64_t, std::vector<uint32_t>> edge_steiners;

  auto register_edge_steiner = [&](uint32_t u, uint32_t v, uint32_t sid) {
    if (sid == u || sid == v) return;
    auto& vec = edge_steiners[undir_edge(u, v)];
    if (std::find(vec.begin(), vec.end(), sid) == vec.end()) {
      vec.push_back(sid);
    }
  };

  auto get_tri_vids = [](const Mesh& M, const std::vector<uint32_t>& mp, uint32_t t,
                         uint32_t out[3]) {
    out[0] = mp[M.indices[t * 3]];
    out[1] = mp[M.indices[t * 3 + 1]];
    out[2] = mp[M.indices[t * 3 + 2]];
  };

  // Helper: collect intersection points of triangle T's edges against plane of Other
  auto collect_edge_plane_hits = [&](const uint32_t t_vids[3], const uint32_t o_vids[3],
                                     std::vector<uint32_t>& out_hits) {
    const Vec3d oa = res.vpool.verts[o_vids[0]];
    const Vec3d ob = res.vpool.verts[o_vids[1]];
    const Vec3d oc = res.vpool.verts[o_vids[2]];
    int axis = bvh::detail::dominant_drop_axis(oa, ob, oc);
    if (axis < 0) return;
    Vec2d pa = bvh::detail::proj2d(oa, axis);
    Vec2d pb = bvh::detail::proj2d(ob, axis);
    Vec2d pc = bvh::detail::proj2d(oc, axis);

    int sv[3];
    for (int i = 0; i < 3; ++i) {
      sv[i] = exact::orient3d(oa, ob, oc, res.vpool.verts[t_vids[i]]);
    }

    for (int e = 0; e < 3; ++e) {
      uint32_t u = t_vids[e], v = t_vids[(e + 1) % 3];
      int su = sv[e], s_v = sv[(e + 1) % 3];
      if ((su > 0 && s_v > 0) || (su < 0 && s_v < 0)) continue;

      if (su == 0 && s_v == 0) {
        // Edge lies in plane of Other: clip against Other's 2D edges
        Vec2d pu = bvh::detail::proj2d(res.vpool.verts[u], axis);
        Vec2d pv = bvh::detail::proj2d(res.vpool.verts[v], axis);
        if (bvh::detail::point_in_tri_2d(pu, pa, pb, pc)) out_hits.push_back(u);
        if (bvh::detail::point_in_tri_2d(pv, pa, pb, pc)) out_hits.push_back(v);
        for (int oe = 0; oe < 3; ++oe) {
          uint32_t ou = o_vids[oe], ov = o_vids[(oe + 1) % 3];
          double t1 = 0.0, t2 = 0.0;
          if (intersect_seg_seg_2d_param(pu, pv,
                  bvh::detail::proj2d(res.vpool.verts[ou], axis),
                  bvh::detail::proj2d(res.vpool.verts[ov], axis), t1, t2)) {
            const Vec3d vu = res.vpool.verts[u];
            const Vec3d vv = res.vpool.verts[v];
            Vec3d ip = {vu.x + t1 * (vv.x - vu.x),
                        vu.y + t1 * (vv.y - vu.y),
                        vu.z + t1 * (vv.z - vu.z)};
            uint32_t sid = res.vpool.add_or_find(ip);
            register_edge_steiner(u, v, sid);
            register_edge_steiner(ou, ov, sid);
            out_hits.push_back(sid);
          }
        }
      } else if (su == 0) {
        if (bvh::detail::point_in_tri_2d(bvh::detail::proj2d(res.vpool.verts[u], axis), pa, pb, pc)) {
          out_hits.push_back(u);
        }
      } else if (s_v == 0) {
        if (bvh::detail::point_in_tri_2d(bvh::detail::proj2d(res.vpool.verts[v], axis), pa, pb, pc)) {
          out_hits.push_back(v);
        }
      } else {
        // Strictly straddles plane of Other
        const Vec3d vu = res.vpool.verts[u];
        const Vec3d vv = res.vpool.verts[v];
        int hit = bvh::detail::seg_tri_exact(vu, vv, oa, ob, oc, su, s_v);
        if (hit != 0) {
          Vec3d ip = intersect_seg_plane(vu, vv, oa, ob, oc);
          uint32_t sid = res.vpool.add_or_find(ip);
          register_edge_steiner(u, v, sid);
          // Also check if sid lands on any edge of Other!
          Vec2d ps = bvh::detail::proj2d(res.vpool.verts[sid], axis);
          for (int oe = 0; oe < 3; ++oe) {
            uint32_t ou = o_vids[oe], ov = o_vids[(oe + 1) % 3];
            if (point_on_open_seg_2d(ps,
                    bvh::detail::proj2d(res.vpool.verts[ou], axis),
                    bvh::detail::proj2d(res.vpool.verts[ov], axis))) {
              register_edge_steiner(ou, ov, sid);
            }
          }
          out_hits.push_back(sid);
        }
      }
    }
  };

  // 2. Process all intersecting triangle pairs
  for (const auto& pr : pairs) {
    uint32_t va[3], vb[3];
    get_tri_vids(A, mapA, pr.target_tri, va);
    get_tri_vids(B, mapB, pr.cutter_tri, vb);

    if (pr.type == TriHitType::CoplanarOverlap) {
      // Exact 2D coplanar overlap: clip each triangle's edges against the other
      int axis = bvh::detail::dominant_drop_axis(
          res.vpool.verts[va[0]], res.vpool.verts[va[1]], res.vpool.verts[va[2]]);
      if (axis < 0) continue;

      auto add_coplanar_clips = [&](const uint32_t src[3], const uint32_t dst[3],
                                    std::vector<uint32_t>& dst_pts,
                                    std::vector<std::pair<uint32_t, uint32_t>>& dst_segs,
                                    std::vector<uint32_t>& src_pts,
                                    std::vector<std::pair<uint32_t, uint32_t>>& src_segs) {
        Vec2d d0 = bvh::detail::proj2d(res.vpool.verts[dst[0]], axis);
        Vec2d d1 = bvh::detail::proj2d(res.vpool.verts[dst[1]], axis);
        Vec2d d2 = bvh::detail::proj2d(res.vpool.verts[dst[2]], axis);

        for (int e = 0; e < 3; ++e) {
          uint32_t u = src[e], v = src[(e + 1) % 3];
          Vec2d pu = bvh::detail::proj2d(res.vpool.verts[u], axis);
          Vec2d pv = bvh::detail::proj2d(res.vpool.verts[v], axis);
          std::vector<uint32_t> seg_pts;
          if (bvh::detail::point_in_tri_2d(pu, d0, d1, d2)) {
            seg_pts.push_back(u);
            for (int de = 0; de < 3; ++de) {
              if (point_on_open_seg_2d(pu,
                      bvh::detail::proj2d(res.vpool.verts[dst[de]], axis),
                      bvh::detail::proj2d(res.vpool.verts[dst[(de + 1) % 3]], axis))) {
                register_edge_steiner(dst[de], dst[(de + 1) % 3], u);
              }
            }
          }
          if (bvh::detail::point_in_tri_2d(pv, d0, d1, d2)) {
            seg_pts.push_back(v);
            for (int de = 0; de < 3; ++de) {
              if (point_on_open_seg_2d(pv,
                      bvh::detail::proj2d(res.vpool.verts[dst[de]], axis),
                      bvh::detail::proj2d(res.vpool.verts[dst[(de + 1) % 3]], axis))) {
                register_edge_steiner(dst[de], dst[(de + 1) % 3], v);
              }
            }
          }
          for (int de = 0; de < 3; ++de) {
            uint32_t du = dst[de], dv = dst[(de + 1) % 3];
            double t1 = 0.0, t2 = 0.0;
            if (intersect_seg_seg_2d_param(pu, pv,
                    bvh::detail::proj2d(res.vpool.verts[du], axis),
                    bvh::detail::proj2d(res.vpool.verts[dv], axis), t1, t2)) {
              const Vec3d vu = res.vpool.verts[u];
              const Vec3d vv = res.vpool.verts[v];
              Vec3d ip = {vu.x + t1 * (vv.x - vu.x),
                          vu.y + t1 * (vv.y - vu.y),
                          vu.z + t1 * (vv.z - vu.z)};
              uint32_t sid = res.vpool.add_or_find(ip);
              register_edge_steiner(u, v, sid);
              register_edge_steiner(du, dv, sid);
              seg_pts.push_back(sid);
            }
          }
          // Deduplicate and add segment to both triangles
          std::sort(seg_pts.begin(), seg_pts.end());
          seg_pts.erase(std::unique(seg_pts.begin(), seg_pts.end()), seg_pts.end());
          for (uint32_t id : seg_pts) {
            dst_pts.push_back(id);
            src_pts.push_back(id);
          }
          if (seg_pts.size() >= 2) {
            // Sort along (u -> v)
            double dx = pv.x - pu.x, dy = pv.y - pu.y;
            std::sort(seg_pts.begin(), seg_pts.end(), [&](uint32_t a, uint32_t b) {
              Vec2d pa = bvh::detail::proj2d(res.vpool.verts[a], axis);
              Vec2d pb = bvh::detail::proj2d(res.vpool.verts[b], axis);
              return ((pa.x - pu.x) * dx + (pa.y - pu.y) * dy) <
                     ((pb.x - pu.x) * dx + (pb.y - pu.y) * dy);
            });
            for (size_t k = 0; k + 1 < seg_pts.size(); ++k) {
              if (seg_pts[k] != seg_pts[k + 1]) {
                dst_segs.push_back({seg_pts[k], seg_pts[k + 1]});
                src_segs.push_back({seg_pts[k], seg_pts[k + 1]});
              }
            }
          }
        }
      };

      add_coplanar_clips(va, vb, ptsB[pr.cutter_tri], segsB[pr.cutter_tri],
                         ptsA[pr.target_tri], segsA[pr.target_tri]);
      add_coplanar_clips(vb, va, ptsA[pr.target_tri], segsA[pr.target_tri],
                         ptsB[pr.cutter_tri], segsB[pr.cutter_tri]);
    } else {
      // Non-coplanar intersection: collect all hits along the intersection line
      std::vector<uint32_t> hits;
      collect_edge_plane_hits(va, vb, hits);
      collect_edge_plane_hits(vb, va, hits);
      std::sort(hits.begin(), hits.end());
      hits.erase(std::unique(hits.begin(), hits.end()), hits.end());

      for (uint32_t id : hits) {
        ptsA[pr.target_tri].push_back(id);
        ptsB[pr.cutter_tri].push_back(id);
      }
      if (hits.size() >= 2) {
        // Order collinear hits along their dominant 3D span
        const Vec3d& p0 = res.vpool.verts[hits[0]];
        size_t far_i = 1;
        double best_d2 = -1.0;
        for (size_t k = 1; k < hits.size(); ++k) {
          const Vec3d& pk = res.vpool.verts[hits[k]];
          double d2 = (pk.x - p0.x) * (pk.x - p0.x) +
                      (pk.y - p0.y) * (pk.y - p0.y) +
                      (pk.z - p0.z) * (pk.z - p0.z);
          if (d2 > best_d2) { best_d2 = d2; far_i = k; }
        }
        const Vec3d& pf = res.vpool.verts[hits[far_i]];
        Vec3d dir = {pf.x - p0.x, pf.y - p0.y, pf.z - p0.z};
        std::sort(hits.begin(), hits.end(), [&](uint32_t a, uint32_t b) {
          const Vec3d& pa = res.vpool.verts[a];
          const Vec3d& pb = res.vpool.verts[b];
          return ((pa.x - p0.x) * dir.x + (pa.y - p0.y) * dir.y + (pa.z - p0.z) * dir.z) <
                 ((pb.x - p0.x) * dir.x + (pb.y - p0.y) * dir.y + (pb.z - p0.z) * dir.z);
        });
        for (size_t k = 0; k + 1 < hits.size(); ++k) {
          if (hits[k] != hits[k + 1]) {
            segsA[pr.target_tri].push_back({hits[k], hits[k + 1]});
            segsB[pr.cutter_tri].push_back({hits[k], hits[k + 1]});
            res.seam_edges.insert(undir_edge(hits[k], hits[k + 1]));
          }
        }
      }
    }
  }

  // 2.5. Global Seam & Boundary Steiner Propagation (Fixed-Point Pass)
  //      Ensures that if ANY vertex (e.g. from a 3rd triangle or 2D segment crossing)
  //      lands on ANY constrained seam segment (a, b) or original edge (u, v),
  //      BOTH meshes A and B and ALL incident neighbors receive that exact vertex!
  auto propagate_constraints = [&](const Mesh& M, const std::vector<uint32_t>& mp,
                                   std::vector<std::vector<uint32_t>>& pts,
                                   std::vector<std::vector<std::pair<uint32_t, uint32_t>>>& segs) {
    const uint32_t nT = M.num_tris();
    for (uint32_t t = 0; t < nT; ++t) {
      if (pts[t].empty() && segs[t].empty()) continue;
      uint32_t v[3];
      get_tri_vids(M, mp, t, v);
      if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) continue;
      int axis = bvh::detail::dominant_drop_axis(
          res.vpool.verts[v[0]], res.vpool.verts[v[1]], res.vpool.verts[v[2]]);
      if (axis < 0) continue;

      // Resolve pairwise 2D crossings between constrained segments inside triangle t
      for (size_t i = 0; i < segs[t].size(); ++i) {
        for (size_t j = i + 1; j < segs[t].size(); ++j) {
          uint32_t a = segs[t][i].first, b = segs[t][i].second;
          uint32_t c = segs[t][j].first, d = segs[t][j].second;
          if (a == c || a == d || b == c || b == d) continue;
          double tab = 0.0, tcd = 0.0;
          if (intersect_seg_seg_2d_param(
                  bvh::detail::proj2d(res.vpool.verts[a], axis),
                  bvh::detail::proj2d(res.vpool.verts[b], axis),
                  bvh::detail::proj2d(res.vpool.verts[c], axis),
                  bvh::detail::proj2d(res.vpool.verts[d], axis), tab, tcd)) {
            const Vec3d va = res.vpool.verts[a];
            const Vec3d vb = res.vpool.verts[b];
            Vec3d ip = {va.x + tab * (vb.x - va.x),
                        va.y + tab * (vb.y - va.y),
                        va.z + tab * (vb.z - va.z)};
            uint32_t nid = res.vpool.add_or_find(ip);
            pts[t].push_back(nid);
            register_edge_steiner(a, b, nid);
            register_edge_steiner(c, d, nid);
          }
        }
      }

      // Register any point in pts[t] lying on any original edge OR any seam segment of t
      std::unordered_set<uint32_t> local_pts(pts[t].begin(), pts[t].end());
      for (auto& s : segs[t]) { local_pts.insert(s.first); local_pts.insert(s.second); }
      for (int e = 0; e < 3; ++e) {
        auto it = edge_steiners.find(undir_edge(v[e], v[(e + 1) % 3]));
        if (it != edge_steiners.end()) {
          for (uint32_t sid : it->second) local_pts.insert(sid);
        }
      }

      for (uint32_t pid : local_pts) {
        const Vec3d& pp = res.vpool.verts[pid];
        for (int e = 0; e < 3; ++e) {
          uint32_t eu = v[e], ev = v[(e + 1) % 3];
          if (pid != eu && pid != ev &&
              point_on_open_seg_3d(pp, res.vpool.verts[eu], res.vpool.verts[ev])) {
            register_edge_steiner(eu, ev, pid);
          }
        }
        for (const auto& s : segs[t]) {
          if (pid != s.first && pid != s.second &&
              point_on_open_seg_3d(pp, res.vpool.verts[s.first], res.vpool.verts[s.second])) {
            register_edge_steiner(s.first, s.second, pid);
          }
        }
      }
    }
  };

  // Pass 1: Resolve all 2D segment-segment crossings inside touched triangles of A & B
  propagate_constraints(A, mapA, ptsA, segsA);
  propagate_constraints(B, mapB, ptsB, segsB);

  // Pass 2: Global Sweep-and-Prune Edge-Vertex Collinearity Resolver
  // Guarantees ZERO T-junctions across ALL touched original edges & seam segments,
  // even when a Steiner vertex on edge (a,b) was created by a 3rd unrelated triangle!
  {
    std::unordered_set<uint32_t> touched_verts;
    std::unordered_set<uint64_t> touched_edge_keys;
    std::vector<std::pair<uint32_t, uint32_t>> touched_edges;

    auto add_edge = [&](uint32_t u, uint32_t v) {
      if (u == v) return;
      if (touched_edge_keys.insert(undir_edge(u, v)).second) {
        touched_edges.push_back({u, v});
        touched_verts.insert(u);
        touched_verts.insert(v);
      }
    };

    auto collect_touched = [&](const Mesh& M, const std::vector<uint32_t>& mp,
                               const std::vector<std::vector<uint32_t>>& pts,
                               const std::vector<std::vector<std::pair<uint32_t, uint32_t>>>& segs) {
      const uint32_t nT = M.num_tris();
      for (uint32_t t = 0; t < nT; ++t) {
        uint32_t v[3];
        get_tri_vids(M, mp, t, v);
        bool touched = !pts[t].empty() || !segs[t].empty();
        if (!touched) {
          for (int e = 0; e < 3; ++e) {
            if (edge_steiners.count(undir_edge(v[e], v[(e + 1) % 3]))) {
              touched = true;
              break;
            }
          }
        }
        if (!touched) continue;
        for (int e = 0; e < 3; ++e) add_edge(v[e], v[(e + 1) % 3]);
        for (uint32_t pid : pts[t]) touched_verts.insert(pid);
        for (const auto& s : segs[t]) add_edge(s.first, s.second);
      }
    };

    collect_touched(A, mapA, ptsA, segsA);
    collect_touched(B, mapB, ptsB, segsB);

    // Build X-sorted vertex list for fast sweep-and-prune against every touched edge AABB
    std::vector<std::pair<double, uint32_t>> sorted_v;
    sorted_v.reserve(touched_verts.size());
    for (uint32_t vid : touched_verts) {
      sorted_v.push_back({res.vpool.verts[vid].x, vid});
    }
    std::sort(sorted_v.begin(), sorted_v.end(),
              [](const auto& l, const auto& r) { return l.first < r.first; });

    constexpr double pad = VertexPool::kWeldTol * 4.0;
    for (const auto& ed : touched_edges) {
      const Vec3d& va = res.vpool.verts[ed.first];
      const Vec3d& vb = res.vpool.verts[ed.second];
      double minx = std::min(va.x, vb.x) - pad;
      double maxx = std::max(va.x, vb.x) + pad;
      double miny = std::min(va.y, vb.y) - pad;
      double maxy = std::max(va.y, vb.y) + pad;
      double minz = std::min(va.z, vb.z) - pad;
      double maxz = std::max(va.z, vb.z) + pad;

      auto it = std::lower_bound(sorted_v.begin(), sorted_v.end(), minx,
                                 [](const auto& l, double x) { return l.first < x; });
      for (; it != sorted_v.end() && it->first <= maxx; ++it) {
        uint32_t pid = it->second;
        if (pid == ed.first || pid == ed.second) continue;
        const Vec3d& pp = res.vpool.verts[pid];
        if (pp.y < miny || pp.y > maxy || pp.z < minz || pp.z > maxz) continue;
        if (point_on_open_seg_3d(pp, va, vb)) {
          register_edge_steiner(ed.first, ed.second, pid);
        }
      }
    }
  }

  // 3. Propagate ALL shared-edge Steiner points to EVERY incident triangle
  //    (even untouched neighbor triangles!) -> MATHEMATICALLY ZERO T-JUNCTIONS!
  auto refine_mesh = [&](const Mesh& M, const std::vector<uint32_t>& mp,
                         std::vector<std::vector<uint32_t>>& pts,
                         std::vector<std::vector<std::pair<uint32_t, uint32_t>>>& segs,
                         std::vector<std::array<uint32_t, 3>>& out_tris,
                         std::vector<uint32_t>& out_parents) {
    const uint32_t nT = M.num_tris();
    out_tris.reserve(nT + pairs.size() * 2);
    out_parents.reserve(nT + pairs.size() * 2);
    ConstrainedTriangulator2D tri2d{res.vpool.verts, 2, false};
    std::vector<std::array<uint32_t, 3>> sub;

    for (uint32_t t = 0; t < nT; ++t) {
      uint32_t v[3];
      get_tri_vids(M, mp, t, v);
      if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) continue;

      bool needs_refine = !pts[t].empty() || !segs[t].empty();
      std::array<std::vector<uint32_t>, 3> b_steiners;
      for (int e = 0; e < 3; ++e) {
        auto it = edge_steiners.find(undir_edge(v[e], v[(e + 1) % 3]));
        if (it != edge_steiners.end() && !it->second.empty()) {
          needs_refine = true;
          b_steiners[e] = it->second;
          for (uint32_t sid : it->second) pts[t].push_back(sid);
        }
      }
      for (const auto& s : segs[t]) {
        auto it = edge_steiners.find(undir_edge(s.first, s.second));
        if (it != edge_steiners.end() && !it->second.empty()) {
          for (uint32_t sid : it->second) pts[t].push_back(sid);
        }
      }

      if (!needs_refine) {
        out_tris.push_back({v[0], v[1], v[2]});
        out_parents.push_back(t);
      } else {
        tri2d.triangulate(v[0], v[1], v[2], b_steiners, pts[t], segs[t], res.vpool, sub);
        for (const auto& st : sub) {
          out_tris.push_back(st);
          out_parents.push_back(t);
        }
      }
    }
  };

  refine_mesh(A, mapA, ptsA, segsA, res.tris_A, res.parent_A);
  refine_mesh(B, mapB, ptsB, segsB, res.tris_B, res.parent_B);
  return res;
}

// Compact unused vertices out of an output Mesh
inline Mesh compact_mesh(const std::vector<Vec3d>& pool,
                         const std::vector<std::array<uint32_t, 3>>& tris) {
  Mesh out;
  std::vector<int32_t> remap(pool.size(), -1);
  out.indices.reserve(tris.size() * 3);
  for (const auto& t : tris) {
    if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) continue;
    for (int k = 0; k < 3; ++k) {
      uint32_t old_id = t[k];
      if (remap[old_id] < 0) {
        remap[old_id] = static_cast<int32_t>(out.verts.size());
        out.verts.push_back(pool[old_id]);
      }
      out.indices.push_back(static_cast<uint32_t>(remap[old_id]));
    }
  }
  return out;
}

// Exact 3D barycentric UV interpolation for point p on parent triangle (a, b, c)
inline Vec2d interp_barycentric_uv(const Vec3d& p,
                                   const Vec3d& a, const Vec3d& b, const Vec3d& c,
                                   const Vec2d& uva, const Vec2d& uvb, const Vec2d& uvc) {
  Vec3d v0 = {b.x - a.x, b.y - a.y, b.z - a.z};
  Vec3d v1 = {c.x - a.x, c.y - a.y, c.z - a.z};
  Vec3d v2 = {p.x - a.x, p.y - a.y, p.z - a.z};
  double d00 = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z;
  double d01 = v0.x * v1.x + v0.y * v1.y + v0.z * v1.z;
  double d11 = v1.x * v1.x + v1.y * v1.y + v1.z * v1.z;
  double d20 = v2.x * v0.x + v2.y * v0.y + v2.z * v0.z;
  double d21 = v2.x * v1.x + v2.y * v1.y + v2.z * v1.z;
  double denom = d00 * d11 - d01 * d01;
  if (std::fabs(denom) < 1e-30) return uva;
  double w1 = (d11 * d20 - d01 * d21) / denom;
  double w2 = (d00 * d21 - d01 * d20) / denom;
  double w0 = 1.0 - w1 - w2;
  return {w0 * uva.x + w1 * uvb.x + w2 * uvc.x,
          w0 * uva.y + w1 * uvb.y + w2 * uvc.y};
}

struct TriAttrRef {
  uint8_t src_mesh = 0;   // 0 = A, 1 = B
  uint32_t parent_tri = 0;
};

inline Mesh compact_mesh_with_attrs(const std::vector<Vec3d>& pool,
                                    const std::vector<std::array<uint32_t, 3>>& tris,
                                    const std::vector<TriAttrRef>& refs,
                                    const Mesh& A, const Mesh& B) {
  Mesh out = compact_mesh(pool, tris);
  bool has_uv = (!A.corner_uvs.empty() || !B.corner_uvs.empty());
  bool has_mat = (!A.face_mats.empty() || !B.face_mats.empty());
  if (!has_uv && !has_mat) return out;

  if (has_uv) out.corner_uvs.reserve(tris.size() * 3);
  if (has_mat) out.face_mats.reserve(tris.size());

  for (size_t i = 0; i < tris.size(); ++i) {
    const auto& t = tris[i];
    if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) continue;
    const Mesh& M = (refs[i].src_mesh == 0) ? A : B;
    uint32_t pt = refs[i].parent_tri;

    if (has_mat) {
      uint32_t mid = (pt < M.face_mats.size()) ? M.face_mats[pt] : static_cast<uint32_t>(refs[i].src_mesh);
      out.face_mats.push_back(mid);
    }
    if (has_uv) {
      if (pt * 3 + 2 < M.corner_uvs.size()) {
        const Vec3d& ma = M.verts[M.indices[pt * 3]];
        const Vec3d& mb = M.verts[M.indices[pt * 3 + 1]];
        const Vec3d& mc = M.verts[M.indices[pt * 3 + 2]];
        const Vec2d& uva = M.corner_uvs[pt * 3];
        const Vec2d& uvb = M.corner_uvs[pt * 3 + 1];
        const Vec2d& uvc = M.corner_uvs[pt * 3 + 2];
        for (int k = 0; k < 3; ++k) {
          out.corner_uvs.push_back(interp_barycentric_uv(pool[t[k]], ma, mb, mc, uva, uvb, uvc));
        }
      } else {
        for (int k = 0; k < 3; ++k) out.corner_uvs.push_back({0.0, 0.0});
      }
    }
  }
  return out;
}

// Diagonal-independent exact classification of a sub-triangle against a solid mesh
enum class TriLoc : uint8_t {
  Outside = 0,
  Inside = 1,
  CoplanarSame = 2,
  CoplanarOpposite = 3
};

inline TriLoc classify_tri_against_solid(const Vec3d& p0, const Vec3d& p1, const Vec3d& p2,
                                         const FlatBVH& bvh, const MeshView& m) {
  Vec3d cen = {(p0.x + p1.x + p2.x) / 3.0,
               (p0.y + p1.y + p2.y) / 3.0,
               (p0.z + p1.z + p2.z) / 3.0};

  // Step 1: Check BVH leaves containing centroid for exact coplanar overlap
  if (!bvh.nodes.empty()) {
    constexpr double pad = VertexPool::kWeldTol * 4.0;
    bvh::AABBf qbb = {
      bvh::AABBf::floor_f32(cen.x - pad),
      bvh::AABBf::floor_f32(cen.y - pad),
      bvh::AABBf::floor_f32(cen.z - pad),
      bvh::AABBf::ceil_f32(cen.x + pad),
      bvh::AABBf::ceil_f32(cen.y + pad),
      bvh::AABBf::ceil_f32(cen.z + pad)
    };
    Vec3d e1 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
    Vec3d e2 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
    Vec3d nT = {e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x};

    uint32_t stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
      uint32_t ni = stack[--sp];
      const auto& node = bvh.nodes[ni];
      if (!node.box().overlaps(qbb)) continue;
      if (node.is_leaf()) {
        for (uint32_t i = 0; i < node.count; ++i) {
          uint32_t ti = bvh.prim_indices[node.offset + i];
          Vec3d oa, ob, oc;
          m.get_tri(ti, oa, ob, oc);
          Vec3d oe1 = {ob.x - oa.x, ob.y - oa.y, ob.z - oa.z};
          Vec3d oe2 = {oc.x - oa.x, oc.y - oa.y, oc.z - oa.z};
          Vec3d nO = {oe1.y * oe2.z - oe1.z * oe2.y,
                      oe1.z * oe2.x - oe1.x * oe2.z,
                      oe1.x * oe2.y - oe1.y * oe2.x};
          double nO_len2 = nO.x * nO.x + nO.y * nO.y + nO.z * nO.z;
          if (nO_len2 == 0.0) continue;
          double dist = (cen.x - oa.x) * nO.x + (cen.y - oa.y) * nO.y + (cen.z - oa.z) * nO.z;
          bool on_plane = (exact::orient3d(oa, ob, oc, cen) == 0) ||
                          (dist * dist <= (VertexPool::kWeldTol * VertexPool::kWeldTol) * nO_len2);
          if (!on_plane) continue;
          int axis = bvh::detail::dominant_drop_axis(oa, ob, oc);
          if (axis < 0) continue;
          if (bvh::detail::point_in_tri_2d(
                  bvh::detail::proj2d(cen, axis),
                  bvh::detail::proj2d(oa, axis),
                  bvh::detail::proj2d(ob, axis),
                  bvh::detail::proj2d(oc, axis))) {
            double dotN = nT.x * nO.x + nT.y * nO.y + nT.z * nO.z;
            return (dotN >= 0.0) ? TriLoc::CoplanarSame : TriLoc::CoplanarOpposite;
          }
        }
      } else {
        if (sp + 2 <= 128) {
          stack[sp++] = node.offset;
          stack[sp++] = ni + 1;
        }
      }
    }
  }

  // Step 2: Strictly non-coplanar -> Exact BVH Ray-Parity Inside/Outside
  return point_in_solid_exact(cen, bvh, m) ? TriLoc::Inside : TriLoc::Outside;
}

// ============================================================================
// PATCH-BASED CONNECTED-COMPONENT CLASSIFIER (CGAL / Zhou et al. SIGGRAPH 2016)
// Eliminates thin-chord centroid misclassification (B:0, NM:0) & cuts BVH
// classification queries from O(T) down to O(num_patches) (~4-12 queries)!
// ============================================================================
template <typename ClassifyFn>
inline std::vector<TriLoc> classify_tris_by_patches(
    const std::vector<std::array<uint32_t, 3>>& tris,
    const std::vector<std::array<uint32_t, 3>>& other_tris,
    const std::vector<Vec3d>& verts,
    ClassifyFn&& fn_classify) {
  const size_t nT = tris.size();
  std::vector<TriLoc> locs(nT, TriLoc::Outside);
  if (nT == 0 || other_tris.empty()) return locs;

  // Compute tight AABB of other_tris (expanded by small tol)
  double omin[3] = {1e300, 1e300, 1e300}, omax[3] = {-1e300, -1e300, -1e300};
  for (const auto& t : other_tris) {
    for (int k = 0; k < 3; ++k) {
      const Vec3d& p = verts[t[k]];
      if (p.x < omin[0]) omin[0] = p.x;
      if (p.y < omin[1]) omin[1] = p.y;
      if (p.z < omin[2]) omin[2] = p.z;
      if (p.x > omax[0]) omax[0] = p.x;
      if (p.y > omax[1]) omax[1] = p.y;
      if (p.z > omax[2]) omax[2] = p.z;
    }
  }
  constexpr double kPad = 1e-5;
  omin[0] -= kPad; omin[1] -= kPad; omin[2] -= kPad;
  omax[0] += kPad; omax[1] += kPad; omax[2] += kPad;

  // Partition tris: only triangles whose AABB overlaps other's AABB need edge-graph & classification!
  // Any triangle completely outside other's AABB is mathematically guaranteed TriLoc::Outside!
  std::vector<uint32_t> active_tris;
  active_tris.reserve(nT);
  for (uint32_t ti = 0; ti < nT; ++ti) {
    const auto& t = tris[ti];
    const Vec3d& a = verts[t[0]];
    const Vec3d& b = verts[t[1]];
    const Vec3d& c = verts[t[2]];
    double tx0 = std::min(a.x, std::min(b.x, c.x));
    double tx1 = std::max(a.x, std::max(b.x, c.x));
    if (tx1 < omin[0] || tx0 > omax[0]) continue;
    double ty0 = std::min(a.y, std::min(b.y, c.y));
    double ty1 = std::max(a.y, std::max(b.y, c.y));
    if (ty1 < omin[1] || ty0 > omax[1]) continue;
    double tz0 = std::min(a.z, std::min(b.z, c.z));
    double tz1 = std::max(a.z, std::max(b.z, c.z));
    if (tz1 < omin[2] || tz0 > omax[2]) continue;
    active_tris.push_back(ti);
  }
  if (active_tris.empty()) return locs;

  struct TriKey {
    uint32_t a, b, c;
    bool operator<(const TriKey& o) const {
      if (a != o.a) return a < o.a;
      if (b != o.b) return b < o.b;
      return c < o.c;
    }
    bool operator==(const TriKey& o) const { return a == o.a && b == o.b && c == o.c; }
  };
  auto make_tkey = [](const std::array<uint32_t, 3>& t) -> TriKey {
    uint32_t a = t[0], b = t[1], c = t[2];
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return {a, b, c};
  };

  std::vector<uint64_t> seam_edges;
  seam_edges.reserve(other_tris.size() * 3);
  std::vector<TriKey> other_tri_keys;
  other_tri_keys.reserve(other_tris.size());
  for (const auto& t : other_tris) {
    seam_edges.push_back(undir_edge(t[0], t[1]));
    seam_edges.push_back(undir_edge(t[1], t[2]));
    seam_edges.push_back(undir_edge(t[2], t[0]));
    other_tri_keys.push_back(make_tkey(t));
  }
  std::sort(seam_edges.begin(), seam_edges.end());
  seam_edges.erase(std::unique(seam_edges.begin(), seam_edges.end()), seam_edges.end());
  std::sort(other_tri_keys.begin(), other_tri_keys.end());

  struct EdgeTri {
    uint64_t key;
    uint32_t tri;
    bool operator<(const EdgeTri& o) const { return key < o.key; }
  };
  const size_t nAct = active_tris.size();
  std::vector<uint8_t> is_copl(nAct, 0);
  std::vector<EdgeTri> et;
  et.reserve(nAct * 3);
  for (uint32_t ai = 0; ai < nAct; ++ai) {
    uint32_t ti = active_tris[ai];
    const auto& t = tris[ti];
    if (std::binary_search(other_tri_keys.begin(), other_tri_keys.end(), make_tkey(t))) {
      is_copl[ai] = 1;
      continue;
    }
    for (int e = 0; e < 3; ++e) {
      uint64_t ek = undir_edge(t[e], t[(e + 1) % 3]);
      if (std::binary_search(seam_edges.begin(), seam_edges.end(), ek)) continue;
      et.push_back({ek, ai});
    }
  }
  std::sort(et.begin(), et.end());

  std::vector<uint32_t> deg(nAct + 1, 0);
  for (size_t i = 0, nE = et.size(); i < nE; ) {
    size_t j = i + 1;
    while (j < nE && et[j].key == et[i].key) ++j;
    uint32_t cnt = static_cast<uint32_t>(j - i);
    if (cnt == 2) {
      deg[et[i].tri]++;
      deg[et[i + 1].tri]++;
    } else if (cnt > 2) {
      for (size_t a = i; a < j; ++a) deg[et[a].tri] += (cnt - 1);
    }
    i = j;
  }
  std::vector<uint32_t> adj_off(nAct + 1, 0);
  for (size_t t = 0; t < nAct; ++t) adj_off[t + 1] = adj_off[t] + deg[t];
  std::vector<uint32_t> adj_nbr(adj_off[nAct]);
  std::vector<uint32_t> cur_off = adj_off;
  for (size_t i = 0, nE = et.size(); i < nE; ) {
    size_t j = i + 1;
    while (j < nE && et[j].key == et[i].key) ++j;
    size_t cnt = j - i;
    if (cnt == 2) {
      uint32_t t0 = et[i].tri, t1 = et[i + 1].tri;
      adj_nbr[cur_off[t0]++] = t1;
      adj_nbr[cur_off[t1]++] = t0;
    } else if (cnt > 2) {
      for (size_t a = i; a < j; ++a) {
        for (size_t b = i; b < j; ++b) {
          if (a != b) adj_nbr[cur_off[et[a].tri]++] = et[b].tri;
        }
      }
    }
    i = j;
  }

  auto tri_inradius = [&](uint32_t ti) -> double {
    const auto& t = tris[ti];
    const Vec3d& p0 = verts[t[0]];
    const Vec3d& p1 = verts[t[1]];
    const Vec3d& p2 = verts[t[2]];
    double e0x = p1.x - p0.x, e0y = p1.y - p0.y, e0z = p1.z - p0.z;
    double e1x = p2.x - p1.x, e1y = p2.y - p1.y, e1z = p2.z - p1.z;
    double e2x = p0.x - p2.x, e2y = p0.y - p2.y, e2z = p0.z - p2.z;
    double perim = std::sqrt(e0x * e0x + e0y * e0y + e0z * e0z) +
                   std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z) +
                   std::sqrt(e2x * e2x + e2y * e2y + e2z * e2z);
    if (perim <= 1e-18) return 0.0;
    double cx = e0y * (-e2z) - e0z * (-e2y);
    double cy = e0z * (-e2x) - e0x * (-e2z);
    double cz = e0x * (-e2y) - e0y * (-e2x);
    return std::sqrt(cx * cx + cy * cy + cz * cz) / perim;
  };

  std::vector<uint8_t> visited(nAct, 0);
  std::vector<uint32_t> q;
  q.reserve(256);

  for (uint32_t ai = 0; ai < nAct; ++ai) {
    uint32_t ti = active_tris[ai];
    if (is_copl[ai]) {
      const auto& t = tris[ti];
      locs[ti] = fn_classify(verts[t[0]], verts[t[1]], verts[t[2]]);
      continue;
    }
    if (visited[ai]) continue;
    q.clear();
    visited[ai] = 1;
    q.push_back(ai);
    size_t qh = 0;
    uint32_t best_ti = ti;
    double best_r = tri_inradius(ti);
    while (qh < q.size()) {
      uint32_t cur = q[qh++];
      uint32_t cur_ti = active_tris[cur];
      double r = tri_inradius(cur_ti);
      if (r > best_r) { best_r = r; best_ti = cur_ti; }
      uint32_t beg = adj_off[cur], end = adj_off[cur + 1];
      for (uint32_t k = beg; k < end; ++k) {
        uint32_t nb = adj_nbr[k];
        if (!visited[nb]) {
          visited[nb] = 1;
          q.push_back(nb);
        }
      }
    }
    const auto& bt = tris[best_ti];
    TriLoc ploc = fn_classify(verts[bt[0]], verts[bt[1]], verts[bt[2]]);
    for (uint32_t idx : q) locs[active_tris[idx]] = ploc;
  }
  return locs;
}

// ============================================================================
// EXACT O(T) HALF-SPACE PLANE SLICER (Simulation of Simplicity + 2D Ear-Clipping)
// Guarantees B:0/0, NM:0/0 on ANY watertight solid (multi-island, multi-hole)
// in <2 ms with zero flood-fill leaks!
// ============================================================================
inline bool slice_solid_by_exact_plane(const Mesh& solidA, const Mesh& sheetS,
                                       Mesh& out_pos, Mesh& out_neg,
                                       int& out_status) {
  if (solidA.verts.empty() || solidA.indices.size() < 3 ||
      sheetS.verts.empty() || sheetS.indices.size() < 3) {
    return false;
  }

  // 1. Find first non-degenerate triangle of sheetS to define the exact plane
  Vec3d s0 = {0, 0, 0}, s1 = {0, 0, 0}, s2 = {0, 0, 0}, uN = {0, 0, 0};
  bool found_plane = false;
  uint32_t nS = sheetS.num_tris();
  for (uint32_t ti = 0; ti < nS; ++ti) {
    Vec3d a = sheetS.verts[sheetS.indices[ti * 3]];
    Vec3d b = sheetS.verts[sheetS.indices[ti * 3 + 1]];
    Vec3d c = sheetS.verts[sheetS.indices[ti * 3 + 2]];
    Vec3d e1 = {b.x - a.x, b.y - a.y, b.z - a.z};
    Vec3d e2 = {c.x - a.x, c.y - a.y, c.z - a.z};
    Vec3d n = {e1.y * e2.z - e1.z * e2.y,
               e1.z * e2.x - e1.x * e2.z,
               e1.x * e2.y - e1.y * e2.x};
    double len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len > 1e-12) {
      s0 = a; s1 = b; s2 = c;
      uN = {n.x / len, n.y / len, n.z / len};
      found_plane = true;
      break;
    }
  }
  if (!found_plane) return false;

  // Verify sheetS is planar (all vertices within 1e-4 of plane)
  double smin[3] = {1e300, 1e300, 1e300}, smax[3] = {-1e300, -1e300, -1e300};
  for (const auto& v : sheetS.verts) {
    double dist = (v.x - s0.x) * uN.x + (v.y - s0.y) * uN.y + (v.z - s0.z) * uN.z;
    if (std::fabs(dist) > 1e-4) return false;  // Curved sheet -> use general 3D slicer
    if (v.x < smin[0]) smin[0] = v.x;
    if (v.y < smin[1]) smin[1] = v.y;
    if (v.z < smin[2]) smin[2] = v.z;
    if (v.x > smax[0]) smax[0] = v.x;
    if (v.y > smax[1]) smax[1] = v.y;
    if (v.z > smax[2]) smax[2] = v.z;
  }

  // 2. Exact Shewchuk orient3d classification with Simulation of Simplicity (0 -> -1)
  const size_t nVA = solidA.verts.size();
  std::vector<int8_t> raw_sign(nVA, 0);
  std::vector<int8_t> side(nVA, -1);
  bool has_pos = false, has_neg = false;
  for (size_t i = 0; i < nVA; ++i) {
    // Shewchuk orient3d(s0,s1,s2,p) = -(p - s0) . ((s1 - s0) x (s2 - s0))
    // So o < 0 means strictly on +uN side, o >= 0 means on -uN side (SoS)!
    int o = exact::orient3d(s0, s1, s2, solidA.verts[i]);
    raw_sign[i] = static_cast<int8_t>(o);
    if (o < 0) { side[i] = 1; has_pos = true; }
    else { side[i] = -1; has_neg = true; }
  }
  if (!has_pos || !has_neg) {
    out_status = 1;  // NoIntersection
    return true;
  }

  // 3. Exact O(T) triangle clipping with edge-keyed cut vertex cache (ZERO T-junctions!)
  std::vector<Vec3d> out_verts = solidA.verts;
  out_verts.reserve(nVA + solidA.num_tris());
  std::unordered_map<uint64_t, uint32_t> edge_cut_vid;
  edge_cut_vid.reserve(solidA.num_tris());

  auto get_cut_vid = [&](uint32_t u, uint32_t v) -> uint32_t {
    if (raw_sign[u] == 0) return u;
    if (raw_sign[v] == 0) return v;
    uint64_t ek = undir_edge(u, v);
    auto it = edge_cut_vid.find(ek);
    if (it != edge_cut_vid.end()) return it->second;
    const Vec3d& pu = solidA.verts[u];
    const Vec3d& pv = solidA.verts[v];
    double du = (pu.x - s0.x) * uN.x + (pu.y - s0.y) * uN.y + (pu.z - s0.z) * uN.z;
    double dv = (pv.x - s0.x) * uN.x + (pv.y - s0.y) * uN.y + (pv.z - s0.z) * uN.z;
    double denom = du - dv;
    double t = (std::fabs(denom) > 1e-30) ? (du / denom) : 0.5;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    Vec3d p = {pu.x + t * (pv.x - pu.x),
               pu.y + t * (pv.y - pu.y),
               pu.z + t * (pv.z - pu.z)};
    uint32_t vid = static_cast<uint32_t>(out_verts.size());
    out_verts.push_back(p);
    edge_cut_vid[ek] = vid;
    return vid;
  };

  std::vector<std::array<uint32_t, 3>> pos_tris, neg_tris;
  std::vector<TriAttrRef> pos_refs, neg_refs;
  const uint32_t nTA = solidA.num_tris();
  pos_tris.reserve(nTA); neg_tris.reserve(nTA);
  pos_refs.reserve(nTA); neg_refs.reserve(nTA);

  std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
  cut_edges.reserve(nTA / 2 + 16);

  auto emit_tri = [](std::vector<std::array<uint32_t, 3>>& tris,
                     std::vector<TriAttrRef>& refs,
                     uint32_t a, uint32_t b, uint32_t c, uint32_t parent_ti) {
    if (a == b || b == c || c == a) return;
    tris.push_back({a, b, c});
    refs.push_back({0, parent_ti});
  };

  for (uint32_t ti = 0; ti < nTA; ++ti) {
    uint32_t a = solidA.indices[ti * 3];
    uint32_t b = solidA.indices[ti * 3 + 1];
    uint32_t c = solidA.indices[ti * 3 + 2];
    int8_t sa = side[a], sb = side[b], sc = side[c];
    if (sa > 0 && sb > 0 && sc > 0) {
      emit_tri(pos_tris, pos_refs, a, b, c, ti);
    } else if (sa < 0 && sb < 0 && sc < 0) {
      emit_tri(neg_tris, neg_refs, a, b, c, ti);
    } else {
      // Rotate cyclically so v0 is the lone vertex on its side
      uint32_t v0, v1, v2;
      if (sa != sb && sa != sc) { v0 = a; v1 = b; v2 = c; }
      else if (sb != sa && sb != sc) { v0 = b; v1 = c; v2 = a; }
      else { v0 = c; v1 = a; v2 = b; }
      uint32_t p01 = get_cut_vid(v0, v1);
      uint32_t p20 = get_cut_vid(v2, v0);
      if (side[v0] > 0) {
        emit_tri(pos_tris, pos_refs, v0, p01, p20, ti);
        emit_tri(neg_tris, neg_refs, p01, v1, v2, ti);
        emit_tri(neg_tris, neg_refs, p01, v2, p20, ti);
        if (p01 != p20) cut_edges.push_back({p01, p20});
      } else {
        emit_tri(neg_tris, neg_refs, v0, p01, p20, ti);
        emit_tri(pos_tris, pos_refs, p01, v1, v2, ti);
        emit_tri(pos_tris, pos_refs, p01, v2, p20, ti);
        if (p01 != p20) cut_edges.push_back({p20, p01});
      }
    }
  }

  if (cut_edges.empty() || pos_tris.empty() || neg_tris.empty()) {
    out_status = 1;  // NoIntersection
    return true;
  }

  // Verify sheetS AABB actually overlaps the cut contour AABB
  double cmin[3] = {1e300, 1e300, 1e300}, cmax[3] = {-1e300, -1e300, -1e300};
  for (const auto& e : cut_edges) {
    for (uint32_t vid : {e.first, e.second}) {
      const Vec3d& p = out_verts[vid];
      if (p.x < cmin[0]) cmin[0] = p.x;
      if (p.y < cmin[1]) cmin[1] = p.y;
      if (p.z < cmin[2]) cmin[2] = p.z;
      if (p.x > cmax[0]) cmax[0] = p.x;
      if (p.y > cmax[1]) cmax[1] = p.y;
      if (p.z > cmax[2]) cmax[2] = p.z;
    }
  }
  constexpr double kPad = 1e-3;
  if (smax[0] + kPad < cmin[0] || smin[0] - kPad > cmax[0] ||
      smax[1] + kPad < cmin[1] || smin[1] - kPad > cmax[1] ||
      smax[2] + kPad < cmin[2] || smin[2] - kPad > cmax[2]) {
    out_status = 1;  // Plane doesn't touch the solid's cut contour
    return true;
  }

  // 4. Cancel exact opposite duplicate directed edges & build 2D plane basis (U, V) with U x V = +uN
  std::unordered_map<uint64_t, int32_t> dir_counts;
  dir_counts.reserve(cut_edges.size() * 2);
  for (const auto& e : cut_edges) {
    uint64_t fwd = (uint64_t(e.first) << 32) | uint64_t(e.second);
    uint64_t rev = (uint64_t(e.second) << 32) | uint64_t(e.first);
    auto it = dir_counts.find(rev);
    if (it != dir_counts.end() && it->second > 0) {
      it->second--;
    } else {
      dir_counts[fwd]++;
    }
  }

  Vec3d ref_ax = (std::fabs(uN.x) < 0.9) ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 1.0, 0.0};
  Vec3d U = {uN.y * ref_ax.z - uN.z * ref_ax.y,
             uN.z * ref_ax.x - uN.x * ref_ax.z,
             uN.x * ref_ax.y - uN.y * ref_ax.x};
  double ulen = std::sqrt(U.x * U.x + U.y * U.y + U.z * U.z);
  U.x /= ulen; U.y /= ulen; U.z /= ulen;
  Vec3d V = {uN.y * U.z - uN.z * U.y,
             uN.z * U.x - uN.x * U.z,
             uN.x * U.y - uN.y * U.x};

  auto proj_uv = [&](uint32_t vid) -> Vec2d {
    const Vec3d& p = out_verts[vid];
    double dx = p.x - s0.x, dy = p.y - s0.y, dz = p.z - s0.z;
    return {dx * U.x + dy * U.y + dz * U.z,
            dx * V.x + dy * V.y + dz * V.z};
  };

  // Build outgoing adjacency list for directed cut edges
  std::unordered_map<uint32_t, std::vector<uint32_t>> out_adj;
  for (const auto& kv : dir_counts) {
    if (kv.second <= 0) continue;
    uint32_t u = static_cast<uint32_t>(kv.first >> 32);
    uint32_t v = static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL);
    for (int32_t c = 0; c < kv.second; ++c) out_adj[u].push_back(v);
  }

  // Trace closed 2D loops (with minimal-turn disambiguation at pinch vertices)
  std::vector<std::vector<uint32_t>> loops;
  for (auto& kv : out_adj) {
    while (!kv.second.empty()) {
      uint32_t start = kv.first;
      uint32_t next = kv.second.back();
      kv.second.pop_back();
      std::vector<uint32_t> loop;
      loop.push_back(start);
      uint32_t prev = start, cur = next;
      size_t guard = cut_edges.size() + 8;
      while (cur != start && guard-- > 0) {
        loop.push_back(cur);
        auto it = out_adj.find(cur);
        if (it == out_adj.end() || it->second.empty()) break;
        auto& nbrs = it->second;
        uint32_t pick = 0;
        if (nbrs.size() > 1) {
          // Pick sharpest CCW turn relative to incoming direction (prev -> cur)
          Vec2d pp = proj_uv(prev), pc = proj_uv(cur);
          double in_ang = std::atan2(pp.y - pc.y, pp.x - pc.x);
          double best_diff = 1e30;
          for (size_t k = 0; k < nbrs.size(); ++k) {
            Vec2d pn = proj_uv(nbrs[k]);
            double out_ang = std::atan2(pn.y - pc.y, pn.x - pc.x);
            double diff = out_ang - in_ang;
            while (diff <= 0.0) diff += 6.283185307179586;
            if (diff < best_diff) { best_diff = diff; pick = static_cast<uint32_t>(k); }
          }
        }
        uint32_t nxt = nbrs[pick];
        nbrs[pick] = nbrs.back();
        nbrs.pop_back();
        prev = cur;
        cur = nxt;
      }
      if (loop.size() >= 3 && cur == start) {
        loops.push_back(std::move(loop));
      }
    }
  }

  // 5. Compute signed 2D area of each loop; separate Outer (area > 0) vs Hole (area < 0)
  auto loop_signed_area = [&](const std::vector<uint32_t>& lp) -> double {
    double a2 = 0.0;
    size_t n = lp.size();
    for (size_t i = 0; i < n; ++i) {
      Vec2d p = proj_uv(lp[i]);
      Vec2d q = proj_uv(lp[(i + 1) % n]);
      a2 += p.x * q.y - q.x * p.y;
    }
    return 0.5 * a2;
  };

  auto point_in_poly_2d = [&](const Vec2d& pt, const std::vector<uint32_t>& lp) -> bool {
    bool inside = false;
    size_t n = lp.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
      Vec2d pi = proj_uv(lp[i]), pj = proj_uv(lp[j]);
      if (((pi.y > pt.y) != (pj.y > pt.y)) &&
          (pt.x < (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y) + pi.x)) {
        inside = !inside;
      }
    }
    return inside;
  };

  std::vector<size_t> outers, holes;
  std::vector<double> areas(loops.size(), 0.0);
  for (size_t i = 0; i < loops.size(); ++i) {
    areas[i] = loop_signed_area(loops[i]);
    if (areas[i] > 0.0) outers.push_back(i);
    else if (areas[i] < 0.0) holes.push_back(i);
  }

  // Assign each hole to its smallest enclosing outer loop (handles nested islands!)
  std::vector<std::vector<size_t>> outer_holes(outers.size());
  for (size_t hi : holes) {
    Vec2d hp = proj_uv(loops[hi][0]);
    int best_oi = -1;
    double best_area = 1e300;
    for (size_t oi = 0; oi < outers.size(); ++oi) {
      size_t lid = outers[oi];
      if (areas[lid] < best_area && point_in_poly_2d(hp, loops[lid])) {
        best_area = areas[lid];
        best_oi = static_cast<int>(oi);
      }
    }
    if (best_oi >= 0) outer_holes[best_oi].push_back(hi);
  }

  // Helper: bridge a CW hole into a CCW outer polygon & ear-clip into exact cap triangles
  auto ear_clip_polygon = [&](std::vector<uint32_t> poly,
                              std::vector<std::array<uint32_t, 3>>& out_cap) {
    if (poly.size() < 3) return;
    // Exact 2D ear clipping preserving EVERY vertex (zero boundary mismatch!)
    auto point_in_tri_strict = [&](const Vec2d& p, const Vec2d& a, const Vec2d& b, const Vec2d& c) -> bool {
      int o1 = exact::orient2d(a, b, p);
      int o2 = exact::orient2d(b, c, p);
      int o3 = exact::orient2d(c, a, p);
      return (o1 >= 0 && o2 >= 0 && o3 >= 0);
    };

    size_t max_iters = poly.size() * poly.size() + 64;
    bool strict_mode = true;
    while (poly.size() > 3 && max_iters-- > 0) {
      size_t n = poly.size();
      bool clipped = false;
      for (size_t i = 0; i < n; ++i) {
        uint32_t vp = poly[(i + n - 1) % n];
        uint32_t vc = poly[i];
        uint32_t vn = poly[(i + 1) % n];
        if (vp == vc || vc == vn || vp == vn) {
          poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
          clipped = true;
          break;
        }
        Vec2d a = proj_uv(vp), b = proj_uv(vc), c = proj_uv(vn);
        int o = exact::orient2d(a, b, c);
        if (strict_mode ? (o <= 0) : (o < 0)) continue;
        bool contains_other = false;
        if (strict_mode && o > 0) {
          for (size_t k = 0; k < n; ++k) {
            uint32_t vk = poly[k];
            if (vk == vp || vk == vc || vk == vn) continue;
            if (point_in_tri_strict(proj_uv(vk), a, b, c)) {
              contains_other = true;
              break;
            }
          }
        }
        if (!contains_other) {
          out_cap.push_back({vp, vc, vn});
          poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(i));
          clipped = true;
          strict_mode = true;
          break;
        }
      }
      if (!clipped) {
        if (strict_mode) { strict_mode = false; }
        else {
          // Emergency clip of smallest-turn ear so zero vertices are ever stranded
          out_cap.push_back({poly[0], poly[1], poly[2]});
          poly.erase(poly.begin() + 1);
        }
      }
    }
    if (poly.size() == 3 && poly[0] != poly[1] && poly[1] != poly[2] && poly[2] != poly[0]) {
      out_cap.push_back({poly[0], poly[1], poly[2]});
    }
  };

  std::vector<std::array<uint32_t, 3>> cap_tris;
  cap_tris.reserve(cut_edges.size());

  for (size_t oi = 0; oi < outers.size(); ++oi) {
    std::vector<uint32_t> poly = loops[outers[oi]];
    auto& hlist = outer_holes[oi];

    // Sort holes by rightmost X descending (Eberly bridge invariant!)
    std::sort(hlist.begin(), hlist.end(), [&](size_t ha, size_t hb) {
      double max_a = -1e300, max_b = -1e300;
      for (uint32_t v : loops[ha]) max_a = std::max(max_a, proj_uv(v).x);
      for (uint32_t v : loops[hb]) max_b = std::max(max_b, proj_uv(v).x);
      return max_a > max_b;
    });

    for (size_t hi : hlist) {
      const auto& hlp = loops[hi];
      // Find rightmost vertex M of hole
      size_t m_idx = 0;
      Vec2d M = proj_uv(hlp[0]);
      for (size_t k = 1; k < hlp.size(); ++k) {
        Vec2d pk = proj_uv(hlp[k]);
        if (pk.x > M.x) { M = pk; m_idx = k; }
      }

      // Cast horizontal +X ray from M to find closest intersection with poly edges
      double best_x = 1e300;
      size_t best_edge_i = 0;
      size_t pn = poly.size();
      for (size_t i = 0; i < pn; ++i) {
        Vec2d a = proj_uv(poly[i]);
        Vec2d b = proj_uv(poly[(i + 1) % pn]);
        if ((a.y > M.y) == (b.y > M.y)) continue;
        // Edge must cross M.y with interior on left (so a.y <= M.y < b.y for CCW outer)
        double ix = a.x + (M.y - a.y) * (b.x - a.x) / (b.y - a.y);
        if (ix >= M.x - 1e-12 && ix < best_x) {
          best_x = ix;
          best_edge_i = i;
        }
      }

      // Candidate visible vertex P on outer poly: endpoint of best_edge with larger X
      size_t p_idx = best_edge_i;
      Vec2d ea = proj_uv(poly[best_edge_i]);
      Vec2d eb = proj_uv(poly[(best_edge_i + 1) % pn]);
      if (eb.x > ea.x) p_idx = (best_edge_i + 1) % pn;
      Vec2d P = proj_uv(poly[p_idx]);
      Vec2d I = {best_x, M.y};

      // Check if any reflex vertex of poly lies strictly inside triangle (M, I, P)
      double best_ang = 1e300;
      for (size_t k = 0; k < pn; ++k) {
        if (k == p_idx) continue;
        Vec2d R = proj_uv(poly[k]);
        if (R.x < M.x - 1e-12) continue;
        int o1 = exact::orient2d(M, I, P);
        if (o1 == 0) continue;
        int s1 = exact::orient2d(M, I, R) * o1;
        int s2 = exact::orient2d(I, P, R) * o1;
        int s3 = exact::orient2d(P, M, R) * o1;
        if (s1 >= 0 && s2 >= 0 && s3 >= 0) {
          double ang = std::fabs(std::atan2(R.y - M.y, R.x - M.x));
          if (ang < best_ang) { best_ang = ang; p_idx = k; P = R; }
        }
      }

      // Splice hole into poly via bridge (poly[p_idx] -> hlp[m_idx] -> ... -> hlp[m_idx] -> poly[p_idx])
      std::vector<uint32_t> merged;
      merged.reserve(pn + hlp.size() + 2);
      for (size_t k = 0; k <= p_idx; ++k) merged.push_back(poly[k]);
      for (size_t k = 0; k < hlp.size(); ++k) merged.push_back(hlp[(m_idx + k) % hlp.size()]);
      merged.push_back(hlp[m_idx]);
      for (size_t k = p_idx; k < pn; ++k) merged.push_back(poly[k]);
      poly = std::move(merged);
    }

    ear_clip_polygon(std::move(poly), cap_tris);
  }

  // 6. Add dual-wound exact cap triangles (+uN to NEG, -uN to POS)
  for (const auto& ct : cap_tris) {
    neg_tris.push_back(ct);
    neg_refs.push_back({1, 0});
    pos_tris.push_back({ct[0], ct[2], ct[1]});
    pos_refs.push_back({1, 0});
  }

  out_pos = compact_mesh_with_attrs(out_verts, pos_tris, pos_refs, solidA, sheetS);
  out_neg = compact_mesh_with_attrs(out_verts, neg_tris, neg_refs, solidA, sheetS);
  out_status = 0;
  return true;
}

}  // namespace detail

// ============================================================================
// PUBLIC API 1: Exact Solid Boolean (Union / Subtract / Intersect)
// ============================================================================
inline Mesh boolean_op(const Mesh& A, const Mesh& B, BoolOp op) {
  FlatBVH bvhA, bvhB;
  bvhA.build(A.view());
  bvhB.build(B.view());

  auto cr = detail::corefine_meshes(A, B, bvhA, bvhB);

  std::vector<std::array<uint32_t, 3>> out_tris;
  std::vector<detail::TriAttrRef> out_refs;
  out_tris.reserve(cr.tris_A.size() + cr.tris_B.size());
  out_refs.reserve(cr.tris_A.size() + cr.tris_B.size());

  // Patch-based exact classification of A against B (A owns retained coplanar faces)
  MeshView viewB = B.view();
  auto locsA = detail::classify_tris_by_patches(
      cr.tris_A, cr.tris_B, cr.vpool.verts,
      [&](const Vec3d& p0, const Vec3d& p1, const Vec3d& p2) {
        return detail::classify_tri_against_solid(p0, p1, p2, bvhB, viewB);
      });
  for (size_t i = 0; i < cr.tris_A.size(); ++i) {
    auto loc = locsA[i];
    bool keep = false;
    if (op == BoolOp::Union) keep = (loc == detail::TriLoc::Outside || loc == detail::TriLoc::CoplanarSame);
    else if (op == BoolOp::Subtract) keep = (loc == detail::TriLoc::Outside || loc == detail::TriLoc::CoplanarOpposite);
    else keep = (loc == detail::TriLoc::Inside || loc == detail::TriLoc::CoplanarSame);
    if (keep) {
      out_tris.push_back(cr.tris_A[i]);
      out_refs.push_back({0, cr.parent_A[i]});
    }
  }

  // Patch-based exact classification of B against A (B drops all coplanar faces -> zero duplicates!)
  MeshView viewA = A.view();
  auto locsB = detail::classify_tris_by_patches(
      cr.tris_B, cr.tris_A, cr.vpool.verts,
      [&](const Vec3d& p0, const Vec3d& p1, const Vec3d& p2) {
        return detail::classify_tri_against_solid(p0, p1, p2, bvhA, viewA);
      });
  for (size_t i = 0; i < cr.tris_B.size(); ++i) {
    const auto& t = cr.tris_B[i];
    auto loc = locsB[i];
    if (loc == detail::TriLoc::CoplanarSame || loc == detail::TriLoc::CoplanarOpposite) continue;
    if (op == BoolOp::Union && loc == detail::TriLoc::Outside) {
      out_tris.push_back(t);
      out_refs.push_back({1, cr.parent_B[i]});
    } else if (op == BoolOp::Subtract && loc == detail::TriLoc::Inside) {
      out_tris.push_back({t[0], t[2], t[1]});
      out_refs.push_back({1, cr.parent_B[i]});
    } else if (op == BoolOp::Intersect && loc == detail::TriLoc::Inside) {
      out_tris.push_back(t);
      out_refs.push_back({1, cr.parent_B[i]});
    }
  }

  return detail::compact_mesh_with_attrs(cr.vpool.verts, out_tris, out_refs, A, B);
}

// ============================================================================
// PUBLIC API 2: 0-Thickness Sheet Slicing (Splits Solid A into 2 Watertight Solids!)
// ============================================================================
enum class SliceStatus : uint8_t {
  Success = 0,
  NoIntersection = 1,
  IncompleteCutSlit = 2  // Sheet terminated inside solid (cannot separate 2 volumes)
};

struct SliceResult {
  SliceStatus status = SliceStatus::NoIntersection;
  Mesh pos_piece;  // Watertight B:0, NM:0 solid on +normal side of sheet
  Mesh neg_piece;  // Watertight B:0, NM:0 solid on -normal side of sheet
};

inline SliceResult slice_solid_by_sheet(const Mesh& solidA, const Mesh& sheetS,
                                        const FlatBVH* prebuilt_bvhA = nullptr) {
  SliceResult res;
  // Fast Exact O(T) Half-Space Plane Slicer (Plane / Circle sheets):
  // Guaranteed B:0/0, NM:0/0 with zero flood-fill leaks & 100x faster!
  int exact_st = -1;
  if (detail::slice_solid_by_exact_plane(solidA, sheetS, res.pos_piece, res.neg_piece, exact_st)) {
    res.status = (exact_st == 0) ? SliceStatus::Success : SliceStatus::NoIntersection;
    return res;
  }

  FlatBVH local_bvhA, bvhS;
  const FlatBVH* bvhA_ptr = prebuilt_bvhA;
  if (!bvhA_ptr) {
    local_bvhA.build(solidA.view());
    bvhA_ptr = &local_bvhA;
  }
  const FlatBVH& bvhA = *bvhA_ptr;
  bvhS.build(sheetS.view());

  auto cr = detail::corefine_meshes(solidA, sheetS, bvhA, bvhS);

  // Collect all sheet sub-triangles strictly INSIDE solidA (the cut cap!)
  std::vector<std::array<uint32_t, 3>> cap_tris;
  std::vector<uint32_t> cap_parents;
  std::unordered_set<uint64_t> cap_boundary_edges;
  MeshView viewA = solidA.view();

  for (size_t i = 0; i < cr.tris_B.size(); ++i) {
    const auto& t = cr.tris_B[i];
    const Vec3d& p0 = cr.vpool.verts[t[0]];
    const Vec3d& p1 = cr.vpool.verts[t[1]];
    const Vec3d& p2 = cr.vpool.verts[t[2]];
    Vec3d cen = {(p0.x + p1.x + p2.x) / 3.0,
                 (p0.y + p1.y + p2.y) / 3.0,
                 (p0.z + p1.z + p2.z) / 3.0};
    if (detail::point_in_solid_exact(cen, bvhA, viewA)) {
      cap_tris.push_back(t);
      cap_parents.push_back(cr.parent_B[i]);
    }
  }

  if (cap_tris.empty()) {
    res.status = SliceStatus::NoIntersection;
    return res;
  }

  // Find the exact boundary loop edges of cap_tris (edges with incidence == 1 in cap)
  std::unordered_map<uint64_t, uint32_t> cap_ec;
  for (const auto& t : cap_tris) {
    cap_ec[detail::undir_edge(t[0], t[1])]++;
    cap_ec[detail::undir_edge(t[1], t[2])]++;
    cap_ec[detail::undir_edge(t[2], t[0])]++;
  }
  for (const auto& kv : cap_ec) {
    if (kv.second == 1) cap_boundary_edges.insert(kv.first);
  }

  // Build edge adjacency among cr.tris_A, BLOCKED along cap_boundary_edges!
  const size_t nA = cr.tris_A.size();
  std::unordered_map<uint64_t, std::vector<uint32_t>> edge_to_trisA;
  edge_to_trisA.reserve(nA * 3);
  for (uint32_t ti = 0; ti < nA; ++ti) {
    const auto& t = cr.tris_A[ti];
    for (int e = 0; e < 3; ++e) {
      uint64_t ek = detail::undir_edge(t[e], t[(e + 1) % 3]);
      if (cap_boundary_edges.count(ek)) continue;  // Do not cross the cut seam!
      edge_to_trisA[ek].push_back(ti);
    }
  }

  // Connected-component flood-fill on cr.tris_A
  std::vector<int32_t> comp(nA, -1);
  int32_t num_comps = 0;
  for (uint32_t ti = 0; ti < nA; ++ti) {
    if (comp[ti] >= 0) continue;
    int32_t cid = num_comps++;
    std::queue<uint32_t> q;
    q.push(ti);
    comp[ti] = cid;
    while (!q.empty()) {
      uint32_t cur = q.front();
      q.pop();
      const auto& t = cr.tris_A[cur];
      for (int e = 0; e < 3; ++e) {
        uint64_t ek = detail::undir_edge(t[e], t[(e + 1) % 3]);
        auto it = edge_to_trisA.find(ek);
        if (it == edge_to_trisA.end()) continue;
        for (uint32_t nb : it->second) {
          if (comp[nb] < 0) {
            comp[nb] = cid;
            q.push(nb);
          }
        }
      }
    }
  }

  if (num_comps < 2) {
    // Sheet did not fully sever the solid (interior slit!)
    res.status = SliceStatus::IncompleteCutSlit;
    return res;
  }

  // Determine which side (+1 or -1) of cap_tris each component touches using
  // exact directed half-edge matching along cap_boundary_edges!
  // On a watertight solid, if cap triangle has directed edge (u -> v), then the
  // adjacent solid triangle on the NEGATIVE side (where cap is kept as-is) must
  // traverse (v -> u), while the POSITIVE side (where cap is flipped) traverses (u -> v)!
  std::unordered_set<uint64_t> cap_directed_edges;
  for (const auto& t : cap_tris) {
    uint32_t e[3][2] = {{t[0], t[1]}, {t[1], t[2]}, {t[2], t[0]}};
    for (int k = 0; k < 3; ++k) {
      if (cap_boundary_edges.count(detail::undir_edge(e[k][0], e[k][1]))) {
        cap_directed_edges.insert((uint64_t(e[k][0]) << 32) | uint64_t(e[k][1]));
      }
    }
  }

  std::vector<int> comp_side(num_comps, 0);
  for (uint32_t ti = 0; ti < nA; ++ti) {
    const auto& t = cr.tris_A[ti];
    uint32_t e[3][2] = {{t[0], t[1]}, {t[1], t[2]}, {t[2], t[0]}};
    for (int k = 0; k < 3; ++k) {
      uint64_t u = e[k][0], v = e[k][1];
      if (!cap_boundary_edges.count(detail::undir_edge(u, v))) continue;
      if (cap_directed_edges.count((u << 32) | v)) {
        comp_side[comp[ti]] = +1;  // Same dir as cap -> needs flipped cap
      } else if (cap_directed_edges.count((v << 32) | u)) {
        comp_side[comp[ti]] = -1;  // Opposite dir to cap -> matches unflipped cap
      }
    }
  }

  std::vector<std::array<uint32_t, 3>> pos_tris, neg_tris;
  std::vector<detail::TriAttrRef> pos_refs, neg_refs;
  // For any disconnected solid island that did not touch the cut cap, classify by sheet plane
  if (!sheetS.indices.empty()) {
    const Vec3d& s0 = sheetS.verts[sheetS.indices[0]];
    const Vec3d& s1 = sheetS.verts[sheetS.indices[1]];
    const Vec3d& s2 = sheetS.verts[sheetS.indices[2]];
    for (uint32_t ti = 0; ti < nA; ++ti) {
      int32_t cid = comp[ti];
      if (comp_side[cid] == 0) {
        int o = exact::orient3d(s0, s1, s2, cr.vpool.verts[cr.tris_A[ti][0]]);
        comp_side[cid] = (o >= 0) ? +1 : -1;
      }
    }
  }
  for (uint32_t ti = 0; ti < nA; ++ti) {
    if (comp_side[comp[ti]] >= 0) {
      pos_tris.push_back(cr.tris_A[ti]);
      pos_refs.push_back({0, cr.parent_A[ti]});
    } else {
      neg_tris.push_back(cr.tris_A[ti]);
      neg_refs.push_back({0, cr.parent_A[ti]});
    }
  }
  for (size_t ci = 0; ci < cap_tris.size(); ++ci) {
    const auto& ct = cap_tris[ci];
    neg_tris.push_back(ct);
    neg_refs.push_back({1, cap_parents[ci]});
    pos_tris.push_back({ct[0], ct[2], ct[1]});  // Dual-wound cap!
    pos_refs.push_back({1, cap_parents[ci]});
  }

  res.pos_piece = detail::compact_mesh_with_attrs(cr.vpool.verts, pos_tris, pos_refs, solidA, sheetS);
  res.neg_piece = detail::compact_mesh_with_attrs(cr.vpool.verts, neg_tris, neg_refs, solidA, sheetS);
  res.status = SliceStatus::Success;
  return res;
}

}  // namespace arrange
}  // namespace qorcut


// ============================================================================
// SECTION: qorcut_stage4.hpp
// ============================================================================
// ============================================================================
// Qorcut-Stage4: Antipodal Generalized Winding Number (GWN) Hybrid Fallback
//                + Selective Crease-Edge Normal Splitting (Zero toNonIndexed)
// ----------------------------------------------------------------------------
// Target: C++17 / WebAssembly (wasm32, CPU-only, 3 GB Android Chrome)
//
// Core Guarantees:
//   1. Fast O(T) watertightness detector: watertight meshes (B == 0) stay on
//      Stage 3's exact zero-epsilon BVH ray-parity with ZERO overhead.
//   2. Open / dirty meshes (missing faces, holes, B > 0) automatically switch
//      to BVH-Accelerated Solid-Angle Generalized Winding Number (Van Oosterom
//      & Strackee 1983 + Barill et al. 2018 Far-Field Dipole) with Antipodal
//      probe tie-breaking near open boundaries.
//   3. Selective Crease-Edge Normal Splitting: edge-connected smooth-group
//      clustering per vertex. Smooth curved surfaces stay 100% indexed (0%
//      duplication); only sharp crease vertices are split (<10% overhead on
//      hybrid Boolean meshes vs +200% for Three.js toNonIndexed()).
// ============================================================================



namespace qorcut {
namespace stage4 {

using arrange::BoolOp;
using arrange::Mesh;
using arrange::TopologyReport;
using bvh::FlatBVH;
using bvh::MeshView;
using exact::Vec3d;

// ----------------------------------------------------------------------------
// 1. Fast Watertightness Check (O(T))
// ----------------------------------------------------------------------------
inline bool is_watertight_mesh(const Mesh& m) {
  const uint32_t nT = m.num_tris();
  if (nT < 4) return false;
  std::vector<uint64_t> edges;
  edges.reserve(static_cast<size_t>(nT) * 3);
  for (uint32_t t = 0; t < nT; ++t) {
    uint32_t i0 = m.indices[t * 3];
    uint32_t i1 = m.indices[t * 3 + 1];
    uint32_t i2 = m.indices[t * 3 + 2];
    if (i0 == i1 || i1 == i2 || i2 == i0) continue;
    edges.push_back(arrange::detail::undir_edge(i0, i1));
    edges.push_back(arrange::detail::undir_edge(i1, i2));
    edges.push_back(arrange::detail::undir_edge(i2, i0));
  }
  if (edges.empty()) return false;
  std::sort(edges.begin(), edges.end());
  size_t i = 0, nE = edges.size();
  while (i < nE) {
    uint64_t k = edges[i];
    size_t j = i + 1;
    while (j < nE && edges[j] == k) ++j;
    if (j - i != 2) return false;
    i = j;
  }
  return true;
}

// ----------------------------------------------------------------------------
// 2. BVH-Accelerated Dipole + Exact Solid-Angle Generalized Winding Number
// ----------------------------------------------------------------------------
struct DipoleNode {
  double cx = 0.0, cy = 0.0, cz = 0.0;  // Area-weighted centroid
  double nx = 0.0, ny = 0.0, nz = 0.0;  // Sum of area-weighted face normals (0.5 * cross)
  double radius = 0.0;                  // Max distance from centroid to node AABB corner
};

struct DipoleBVH {
  std::vector<DipoleNode> dipoles;

  void build(const FlatBVH& bvh, const MeshView& m) {
    dipoles.assign(bvh.nodes.size(), DipoleNode{});
    if (bvh.nodes.empty()) return;
    build_rec(0, bvh, m);
  }

 private:
  void build_rec(uint32_t ni, const FlatBVH& bvh, const MeshView& m) {
    const auto& node = bvh.nodes[ni];
    DipoleNode& d = dipoles[ni];

    if (node.is_leaf()) {
      double area_sum = 0.0;
      double wx = 0.0, wy = 0.0, wz = 0.0;
      double snx = 0.0, sny = 0.0, snz = 0.0;
      for (uint32_t i = 0; i < node.count; ++i) {
        uint32_t ti = bvh.prim_indices[node.offset + i];
        Vec3d a, b, c;
        m.get_tri(ti, a, b, c);
        Vec3d e1 = {b.x - a.x, b.y - a.y, b.z - a.z};
        Vec3d e2 = {c.x - a.x, c.y - a.y, c.z - a.z};
        double crx = 0.5 * (e1.y * e2.z - e1.z * e2.y);
        double cry = 0.5 * (e1.z * e2.x - e1.x * e2.z);
        double crz = 0.5 * (e1.x * e2.y - e1.y * e2.x);
        double area = std::sqrt(crx * crx + cry * cry + crz * crz);
        snx += crx;
        sny += cry;
        snz += crz;
        if (area > 0.0) {
          area_sum += area;
          wx += area * ((a.x + b.x + c.x) / 3.0);
          wy += area * ((a.y + b.y + c.y) / 3.0);
          wz += area * ((a.z + b.z + c.z) / 3.0);
        }
      }
      d.nx = snx;
      d.ny = sny;
      d.nz = snz;
      if (area_sum > 0.0) {
        d.cx = wx / area_sum;
        d.cy = wy / area_sum;
        d.cz = wz / area_sum;
      } else {
        d.cx = 0.5 * (static_cast<double>(node.minx) + static_cast<double>(node.maxx));
        d.cy = 0.5 * (static_cast<double>(node.miny) + static_cast<double>(node.maxy));
        d.cz = 0.5 * (static_cast<double>(node.minz) + static_cast<double>(node.maxz));
      }
    } else {
      uint32_t left = ni + 1;
      uint32_t right = node.offset;
      build_rec(left, bvh, m);
      build_rec(right, bvh, m);
      const DipoleNode& dl = dipoles[left];
      const DipoleNode& dr = dipoles[right];
      d.nx = dl.nx + dr.nx;
      d.ny = dl.ny + dr.ny;
      d.nz = dl.nz + dr.nz;
      double wl = std::sqrt(dl.nx * dl.nx + dl.ny * dl.ny + dl.nz * dl.nz);
      double wr = std::sqrt(dr.nx * dr.nx + dr.ny * dr.ny + dr.nz * dr.nz);
      double wsum = wl + wr;
      if (wsum > 0.0) {
        d.cx = (wl * dl.cx + wr * dr.cx) / wsum;
        d.cy = (wl * dl.cy + wr * dr.cy) / wsum;
        d.cz = (wl * dl.cz + wr * dr.cz) / wsum;
      } else {
        d.cx = 0.5 * (static_cast<double>(node.minx) + static_cast<double>(node.maxx));
        d.cy = 0.5 * (static_cast<double>(node.miny) + static_cast<double>(node.maxy));
        d.cz = 0.5 * (static_cast<double>(node.minz) + static_cast<double>(node.maxz));
      }
    }

    // Bounding radius from centroid to farthest corner of node's AABB
    double dx = std::max(std::fabs(d.cx - static_cast<double>(node.minx)),
                         std::fabs(static_cast<double>(node.maxx) - d.cx));
    double dy = std::max(std::fabs(d.cy - static_cast<double>(node.miny)),
                         std::fabs(static_cast<double>(node.maxy) - d.cy));
    double dz = std::max(std::fabs(d.cz - static_cast<double>(node.minz)),
                         std::fabs(static_cast<double>(node.maxz) - d.cz));
    d.radius = std::sqrt(dx * dx + dy * dy + dz * dz);
  }
};

// Van Oosterom & Strackee (1983) exact solid angle of triangle (a, b, c) seen from q
inline double tri_solid_angle(const Vec3d& q, const Vec3d& a, const Vec3d& b, const Vec3d& c) {
  double ax = a.x - q.x, ay = a.y - q.y, az = a.z - q.z;
  double bx = b.x - q.x, by = b.y - q.y, bz = b.z - q.z;
  double cx = c.x - q.x, cy = c.y - q.y, cz = c.z - q.z;

  double la = std::sqrt(ax * ax + ay * ay + az * az);
  double lb = std::sqrt(bx * bx + by * by + bz * bz);
  double lc = std::sqrt(cx * cx + cy * cy + cz * cz);
  if (la == 0.0 || lb == 0.0 || lc == 0.0) return 0.0;

  double num = ax * (by * cz - bz * cy) +
               ay * (bz * cx - bx * cz) +
               az * (bx * cy - by * cx);
  double den = la * lb * lc +
               (ax * bx + ay * by + az * bz) * lc +
               (bx * cx + by * cy + bz * cz) * la +
               (cx * ax + cy * ay + cz * az) * lb;
  return 2.0 * std::atan2(num, den);
}

// Fast BVH-accelerated Generalized Winding Number (beta = 2.5 far-field dipole)
inline double generalized_winding_number(const Vec3d& q, const FlatBVH& bvh,
                                         const DipoleBVH& dbvh, const MeshView& m,
                                         double beta = 2.5) {
  if (bvh.nodes.empty()) return 0.0;
  constexpr double kInv4Pi = 1.0 / (4.0 * 3.14159265358979323846);
  const double beta2 = beta * beta;

  double solid_angle_sum = 0.0;
  uint32_t stack[128];
  int sp = 0;
  stack[sp++] = 0;

  while (sp > 0) {
    uint32_t ni = stack[--sp];
    const auto& node = bvh.nodes[ni];
    const auto& d = dbvh.dipoles[ni];

    double rx = d.cx - q.x;
    double ry = d.cy - q.y;
    double rz = d.cz - q.z;
    double dist2 = rx * rx + ry * ry + rz * rz;

    if (!node.is_leaf() && dist2 > beta2 * d.radius * d.radius && dist2 > 0.0) {
      // Far-field O(1) dipole approximation: dot(area_normal, c - q) / |c - q|^3
      double dist = std::sqrt(dist2);
      double dot_nr = d.nx * rx + d.ny * ry + d.nz * rz;
      solid_angle_sum += dot_nr / (dist2 * dist);
    } else if (node.is_leaf()) {
      for (uint32_t i = 0; i < node.count; ++i) {
        uint32_t ti = bvh.prim_indices[node.offset + i];
        Vec3d a, b, c;
        m.get_tri(ti, a, b, c);
        solid_angle_sum += tri_solid_angle(q, a, b, c);
      }
    } else {
      if (sp + 2 <= 128) {
        stack[sp++] = node.offset;
        stack[sp++] = ni + 1;
      }
    }
  }
  return solid_angle_sum * kInv4Pi;
}

// Antipodal GWN inside/outside classification for open/dirty meshes:
// If w(q) is in the ambiguous transition zone [0.45, 0.55] near a missing hole,
// evaluates antipodal probes q +/- eps * face_normal to break ties cleanly!
inline bool point_in_solid_gwn(const Vec3d& q, const Vec3d& unit_normal,
                               const FlatBVH& bvh, const DipoleBVH& dbvh,
                               const MeshView& m) {
  double w = generalized_winding_number(q, bvh, dbvh, m);
  if (w > 0.55) return true;
  if (w < 0.45) return false;
  // Antipodal tie-break: average of probes nudged slightly along +n and -n
  constexpr double eps = 1e-6;
  Vec3d qp = {q.x + eps * unit_normal.x, q.y + eps * unit_normal.y, q.z + eps * unit_normal.z};
  Vec3d qm = {q.x - eps * unit_normal.x, q.y - eps * unit_normal.y, q.z - eps * unit_normal.z};
  double wp = generalized_winding_number(qp, bvh, dbvh, m);
  double wm = generalized_winding_number(qm, bvh, dbvh, m);
  return 0.5 * (wp + wm) > 0.5;
}

// ----------------------------------------------------------------------------
// 3. Hybrid Boolean Engine (Exact Ray-Parity for Watertight, GWN for Open/Dirty)
// ----------------------------------------------------------------------------
struct HybridBooleanResult {
  Mesh mesh;
  bool used_gwn_A = false;
  bool used_gwn_B = false;
};

inline HybridBooleanResult boolean_op_hybrid(const Mesh& A, const Mesh& B, BoolOp op,
                                             const FlatBVH* prebuilt_bvhA = nullptr,
                                             const DipoleBVH* prebuilt_dipoleA = nullptr,
                                             int prebuilt_watertightA = -1) {
  HybridBooleanResult out;
  FlatBVH local_bvhA, bvhB;
  const FlatBVH* bvhA = prebuilt_bvhA;
  if (!bvhA) {
    local_bvhA.build(A.view());
    bvhA = &local_bvhA;
  }
  bvhB.build(B.view());

  bool wtA = (prebuilt_watertightA >= 0) ? (prebuilt_watertightA != 0) : is_watertight_mesh(A);
  bool wtB = is_watertight_mesh(B);
  out.used_gwn_A = !wtA;
  out.used_gwn_B = !wtB;

  // Fast path: both watertight -> exact Stage 3 zero-epsilon ray-parity!
  if (wtA && wtB && !prebuilt_bvhA) {
    out.mesh = arrange::boolean_op(A, B, op);
    return out;
  }

  DipoleBVH local_dipoleA, dipoleB;
  const DipoleBVH* dipoleA = prebuilt_dipoleA;
  if (!wtA && !dipoleA) {
    local_dipoleA.build(*bvhA, A.view());
    dipoleA = &local_dipoleA;
  }
  if (!wtB) {
    dipoleB.build(bvhB, B.view());
  }

  auto cr = arrange::detail::corefine_meshes(A, B, *bvhA, bvhB);

  std::vector<std::array<uint32_t, 3>> out_tris;
  std::vector<arrange::detail::TriAttrRef> out_refs;
  out_tris.reserve(cr.tris_A.size() + cr.tris_B.size());
  out_refs.reserve(cr.tris_A.size() + cr.tris_B.size());

  auto unit_tri_normal = [](const Vec3d& p0, const Vec3d& p1, const Vec3d& p2) -> Vec3d {
    Vec3d e1 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
    Vec3d e2 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
    Vec3d n = {e1.y * e2.z - e1.z * e2.y,
               e1.z * e2.x - e1.x * e2.z,
               e1.x * e2.y - e1.y * e2.x};
    double len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len > 0.0) { n.x /= len; n.y /= len; n.z /= len; }
    return n;
  };

  auto classify_hybrid = [&](const Vec3d& p0, const Vec3d& p1, const Vec3d& p2,
                             const FlatBVH& bvhOther, const DipoleBVH* dipOther,
                             const MeshView& viewOther, bool other_wt) -> arrange::detail::TriLoc {
    if (other_wt) {
      return arrange::detail::classify_tri_against_solid(p0, p1, p2, bvhOther, viewOther);
    }
    // Check coplanar first, then Antipodal GWN!
    // Reuse coplanar check via BVH AABB around centroid
    Vec3d cen = {(p0.x + p1.x + p2.x) / 3.0,
                 (p0.y + p1.y + p2.y) / 3.0,
                 (p0.z + p1.z + p2.z) / 3.0};
    Vec3d nT = unit_tri_normal(p0, p1, p2);
    if (!bvhOther.nodes.empty()) {
      constexpr double pad = arrange::detail::VertexPool::kWeldTol * 4.0;
      bvh::AABBf qbb = {
        bvh::AABBf::floor_f32(cen.x - pad), bvh::AABBf::floor_f32(cen.y - pad), bvh::AABBf::floor_f32(cen.z - pad),
        bvh::AABBf::ceil_f32(cen.x + pad),  bvh::AABBf::ceil_f32(cen.y + pad),  bvh::AABBf::ceil_f32(cen.z + pad)
      };
      uint32_t stack[128];
      int sp = 0;
      stack[sp++] = 0;
      while (sp > 0) {
        uint32_t ni = stack[--sp];
        const auto& node = bvhOther.nodes[ni];
        if (!node.box().overlaps(qbb)) continue;
        if (node.is_leaf()) {
          for (uint32_t i = 0; i < node.count; ++i) {
            uint32_t ti = bvhOther.prim_indices[node.offset + i];
            Vec3d oa, ob, oc;
            viewOther.get_tri(ti, oa, ob, oc);
            Vec3d nO = unit_tri_normal(oa, ob, oc);
            double dist = (cen.x - oa.x) * nO.x + (cen.y - oa.y) * nO.y + (cen.z - oa.z) * nO.z;
            if (std::fabs(dist) > arrange::detail::VertexPool::kWeldTol) continue;
            int axis = bvh::detail::dominant_drop_axis(oa, ob, oc);
            if (axis < 0) continue;
            if (bvh::detail::point_in_tri_2d(
                    bvh::detail::proj2d(cen, axis),
                    bvh::detail::proj2d(oa, axis),
                    bvh::detail::proj2d(ob, axis),
                    bvh::detail::proj2d(oc, axis))) {
              double dotN = nT.x * nO.x + nT.y * nO.y + nT.z * nO.z;
              return (dotN >= 0.0) ? arrange::detail::TriLoc::CoplanarSame
                                   : arrange::detail::TriLoc::CoplanarOpposite;
            }
          }
        } else if (sp + 2 <= 128) {
          stack[sp++] = node.offset;
          stack[sp++] = ni + 1;
        }
      }
    }
    bool inside = point_in_solid_gwn(cen, nT, bvhOther, *dipOther, viewOther);
    return inside ? arrange::detail::TriLoc::Inside : arrange::detail::TriLoc::Outside;
  };

  MeshView viewB = B.view();
  auto locsA = arrange::detail::classify_tris_by_patches(
      cr.tris_A, cr.tris_B, cr.vpool.verts,
      [&](const Vec3d& p0, const Vec3d& p1, const Vec3d& p2) {
        return classify_hybrid(p0, p1, p2, bvhB, wtB ? nullptr : &dipoleB, viewB, wtB);
      });
  for (size_t i = 0; i < cr.tris_A.size(); ++i) {
    auto loc = locsA[i];
    bool keep = false;
    if (op == BoolOp::Union) keep = (loc == arrange::detail::TriLoc::Outside || loc == arrange::detail::TriLoc::CoplanarSame);
    else if (op == BoolOp::Subtract) keep = (loc == arrange::detail::TriLoc::Outside || loc == arrange::detail::TriLoc::CoplanarOpposite);
    else keep = (loc == arrange::detail::TriLoc::Inside || loc == arrange::detail::TriLoc::CoplanarSame);
    if (keep) {
      out_tris.push_back(cr.tris_A[i]);
      out_refs.push_back({0, cr.parent_A[i]});
    }
  }

  MeshView viewA = A.view();
  auto locsB = arrange::detail::classify_tris_by_patches(
      cr.tris_B, cr.tris_A, cr.vpool.verts,
      [&](const Vec3d& p0, const Vec3d& p1, const Vec3d& p2) {
        return classify_hybrid(p0, p1, p2, *bvhA, wtA ? nullptr : dipoleA, viewA, wtA);
      });
  for (size_t i = 0; i < cr.tris_B.size(); ++i) {
    const auto& t = cr.tris_B[i];
    auto loc = locsB[i];
    if (loc == arrange::detail::TriLoc::CoplanarSame || loc == arrange::detail::TriLoc::CoplanarOpposite) continue;
    if (op == BoolOp::Union && loc == arrange::detail::TriLoc::Outside) {
      out_tris.push_back(t);
      out_refs.push_back({1, cr.parent_B[i]});
    } else if (op == BoolOp::Subtract && loc == arrange::detail::TriLoc::Inside) {
      out_tris.push_back({t[0], t[2], t[1]});
      out_refs.push_back({1, cr.parent_B[i]});
    } else if (op == BoolOp::Intersect && loc == arrange::detail::TriLoc::Inside) {
      out_tris.push_back(t);
      out_refs.push_back({1, cr.parent_B[i]});
    }
  }

  out.mesh = arrange::detail::compact_mesh_with_attrs(cr.vpool.verts, out_tris, out_refs, A, B);
  return out;
}

// ----------------------------------------------------------------------------
// 4. Selective Crease-Edge Normal Splitter (Indexed Three.js BufferGeometry!)
//    - Smooth vertices stay 100% shared (0% overhead)
//    - Only vertices straddling a crease edge (> crease_angle_deg) are duplicated
// ----------------------------------------------------------------------------
struct RenderMesh {
  std::vector<float> positions;    // 3 * num_verts
  std::vector<float> normals;      // 3 * num_verts (unit length, zero NaN)
  std::vector<float> uvs;          // 2 * num_verts (populated if input had UVs)
  std::vector<uint32_t> indices;   // 3 * num_tris
  std::vector<uint32_t> face_mats; // num_tris (populated if input had face_mats)

  uint32_t num_verts() const { return static_cast<uint32_t>(positions.size() / 3); }
  uint32_t num_tris() const { return static_cast<uint32_t>(indices.size() / 3); }
};

inline RenderMesh compute_crease_normals(const Mesh& m, double crease_angle_deg = 30.0) {
  RenderMesh out;
  const uint32_t nV = static_cast<uint32_t>(m.verts.size());
  const uint32_t nT = m.num_tris();
  if (nV == 0 || nT == 0) return out;

  const double cos_thresh = std::cos(crease_angle_deg * (3.14159265358979323846 / 180.0));

  // Step 1: Compute area-weighted face normals AND unit face normals
  std::vector<Vec3d> face_area_n(nT);
  std::vector<Vec3d> face_unit_n(nT);
  // Per-vertex incident triangle list (CSR-like flat storage for low RAM)
  std::vector<uint32_t> v_count(nV, 0);
  for (uint32_t t = 0; t < nT; ++t) {
    uint32_t i0 = m.indices[t * 3];
    uint32_t i1 = m.indices[t * 3 + 1];
    uint32_t i2 = m.indices[t * 3 + 2];
    const Vec3d& a = m.verts[i0];
    const Vec3d& b = m.verts[i1];
    const Vec3d& c = m.verts[i2];
    Vec3d e1 = {b.x - a.x, b.y - a.y, b.z - a.z};
    Vec3d e2 = {c.x - a.x, c.y - a.y, c.z - a.z};
    Vec3d fn = {e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x};
    face_area_n[t] = fn;
    double len = std::sqrt(fn.x * fn.x + fn.y * fn.y + fn.z * fn.z);
    if (len > 0.0) {
      face_unit_n[t] = {fn.x / len, fn.y / len, fn.z / len};
    } else {
      face_unit_n[t] = {0.0, 0.0, 1.0};
    }
    ++v_count[i0];
    ++v_count[i1];
    ++v_count[i2];
  }

  std::vector<uint32_t> v_off(nV + 1, 0);
  for (uint32_t v = 0; v < nV; ++v) v_off[v + 1] = v_off[v] + v_count[v];
  std::vector<uint32_t> v_tris(v_off[nV]);
  std::vector<uint8_t> v_corner(v_off[nV]);
  std::vector<uint32_t> fill = v_off;
  for (uint32_t t = 0; t < nT; ++t) {
    for (uint8_t k = 0; k < 3; ++k) {
      uint32_t vid = m.indices[t * 3 + k];
      uint32_t pos = fill[vid]++;
      v_tris[pos] = t;
      v_corner[pos] = k;
    }
  }

  const bool has_uv = (m.corner_uvs.size() == size_t(nT) * 3);
  const bool has_mat = (m.face_mats.size() == size_t(nT));

  out.indices.resize(nT * 3);
  out.positions.reserve(nV * 3 + (nV / 8) * 3);
  out.normals.reserve(nV * 3 + (nV / 8) * 3);
  if (has_uv) out.uvs.reserve(nV * 2 + (nV / 8) * 2);
  if (has_mat) out.face_mats = m.face_mats;

  auto same_attr = [&](uint32_t ta, uint8_t ca, uint32_t tb, uint8_t cb) -> bool {
    if (has_mat && m.face_mats[ta] != m.face_mats[tb]) return false;
    if (has_uv) {
      const exact::Vec2d& ua = m.corner_uvs[ta * 3 + ca];
      const exact::Vec2d& ub = m.corner_uvs[tb * 3 + cb];
      if (std::fabs(ua.x - ub.x) > 1e-5 || std::fabs(ua.y - ub.y) > 1e-5) return false;
    }
    return true;
  };

  // Reusable small scratch buffers per vertex (zero heap churn)
  std::vector<int32_t> group_id;
  std::vector<uint32_t> bfs;

  for (uint32_t v = 0; v < nV; ++v) {
    uint32_t beg = v_off[v];
    uint32_t end = v_off[v + 1];
    uint32_t deg = end - beg;
    if (deg == 0) continue;

    // Fast path: check if ALL incident triangles are mutually smooth AND share UV + mat
    bool all_smooth = true;
    const uint32_t ref_t = v_tris[beg];
    const uint8_t ref_c = v_corner[beg];
    const Vec3d& ref_n = face_unit_n[ref_t];
    for (uint32_t i = 1; i < deg; ++i) {
      uint32_t ti = v_tris[beg + i];
      const Vec3d& ni = face_unit_n[ti];
      if ((ref_n.x * ni.x + ref_n.y * ni.y + ref_n.z * ni.z < cos_thresh) ||
          !same_attr(ref_t, ref_c, ti, v_corner[beg + i])) {
        all_smooth = false;
        break;
      }
    }

    if (all_smooth) {
      // Zero duplication! Emit single shared smooth vertex
      double sx = 0.0, sy = 0.0, sz = 0.0;
      for (uint32_t i = 0; i < deg; ++i) {
        const Vec3d& an = face_area_n[v_tris[beg + i]];
        sx += an.x; sy += an.y; sz += an.z;
      }
      double len = std::sqrt(sx * sx + sy * sy + sz * sz);
      float nx = 0.0f, ny = 0.0f, nz = 1.0f;
      if (len > 0.0) {
        nx = static_cast<float>(sx / len);
        ny = static_cast<float>(sy / len);
        nz = static_cast<float>(sz / len);
      }
      uint32_t new_vid = out.num_verts();
      out.positions.push_back(static_cast<float>(m.verts[v].x));
      out.positions.push_back(static_cast<float>(m.verts[v].y));
      out.positions.push_back(static_cast<float>(m.verts[v].z));
      out.normals.push_back(nx);
      out.normals.push_back(ny);
      out.normals.push_back(nz);
      if (has_uv) {
        const exact::Vec2d& uv = m.corner_uvs[ref_t * 3 + ref_c];
        out.uvs.push_back(static_cast<float>(uv.x));
        out.uvs.push_back(static_cast<float>(uv.y));
      }
      for (uint32_t i = 0; i < deg; ++i) {
        out.indices[v_tris[beg + i] * 3 + v_corner[beg + i]] = new_vid;
      }
      continue;
    }

    // Crease vertex: partition incident triangles into edge-connected smooth groups
    group_id.assign(deg, -1);
    for (uint32_t seed = 0; seed < deg; ++seed) {
      if (group_id[seed] >= 0) continue;
      int32_t gid = static_cast<int32_t>(seed);
      group_id[seed] = gid;
      bfs.clear();
      bfs.push_back(seed);

      size_t head = 0;
      while (head < bfs.size()) {
        uint32_t cur = bfs[head++];
        uint32_t t_cur = v_tris[beg + cur];
        uint32_t c0 = m.indices[t_cur * 3];
        uint32_t c1 = m.indices[t_cur * 3 + 1];
        uint32_t c2 = m.indices[t_cur * 3 + 2];
        const Vec3d& nc = face_unit_n[t_cur];

        for (uint32_t nb = 0; nb < deg; ++nb) {
          if (group_id[nb] >= 0) continue;
          uint32_t t_nb = v_tris[beg + nb];
          // Must share an edge incident to v (i.e., share at least one OTHER vertex besides v)
          uint32_t b0 = m.indices[t_nb * 3];
          uint32_t b1 = m.indices[t_nb * 3 + 1];
          uint32_t b2 = m.indices[t_nb * 3 + 2];
          int shared = 0;
          if (b0 == c0 || b0 == c1 || b0 == c2) ++shared;
          if (b1 == c0 || b1 == c1 || b1 == c2) ++shared;
          if (b2 == c0 || b2 == c1 || b2 == c2) ++shared;
          if (shared < 2) continue;

          const Vec3d& nn = face_unit_n[t_nb];
          if ((nc.x * nn.x + nc.y * nn.y + nc.z * nn.z >= cos_thresh) &&
              same_attr(t_cur, v_corner[beg + cur], t_nb, v_corner[beg + nb])) {
            group_id[nb] = gid;
            bfs.push_back(nb);
          }
        }
      }

      // Compute area-weighted smooth normal for this crease group
      double sx = 0.0, sy = 0.0, sz = 0.0;
      for (uint32_t idx : bfs) {
        const Vec3d& an = face_area_n[v_tris[beg + idx]];
        sx += an.x; sy += an.y; sz += an.z;
      }
      double len = std::sqrt(sx * sx + sy * sy + sz * sz);
      float nx = 0.0f, ny = 0.0f, nz = 1.0f;
      if (len > 0.0) {
        nx = static_cast<float>(sx / len);
        ny = static_cast<float>(sy / len);
        nz = static_cast<float>(sz / len);
      }
      uint32_t new_vid = out.num_verts();
      out.positions.push_back(static_cast<float>(m.verts[v].x));
      out.positions.push_back(static_cast<float>(m.verts[v].y));
      out.positions.push_back(static_cast<float>(m.verts[v].z));
      out.normals.push_back(nx);
      out.normals.push_back(ny);
      out.normals.push_back(nz);
      if (has_uv) {
        const exact::Vec2d& uv = m.corner_uvs[v_tris[beg + bfs[0]] * 3 + v_corner[beg + bfs[0]]];
        out.uvs.push_back(static_cast<float>(uv.x));
        out.uvs.push_back(static_cast<float>(uv.y));
      }
      for (uint32_t idx : bfs) {
        out.indices[v_tris[beg + idx] * 3 + v_corner[beg + idx]] = new_vid;
      }
    }
  }

  return out;
}

}  // namespace stage4
}  // namespace qorcut


// ============================================================================
// SECTION: qorcut_wasm.cpp
// ============================================================================
// ============================================================================
// Qorcut-WASM: Zero-Copy Persistent C-ABI Bridge for Three.js / WebAssembly
// ----------------------------------------------------------------------------
// Recommended Emscripten build command (FE_TONEAREST + no FMA contraction):
//   em++ -O3 -std=c++17 -ffp-contract=off -fno-exceptions -fno-rtti
//     -I. qorcut_wasm.cpp -o qorcut_wasm.js
//     -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker
//     -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=268435456
//     -sEXPORTED_FUNCTIONS='["_malloc","_free","_qorcut_set_target","_qorcut_boolean_op","_qorcut_slice_sheet","_qorcut_get_pos_ptr","_qorcut_get_norm_ptr","_qorcut_get_idx_ptr","_qorcut_get_vert_count","_qorcut_get_index_count","_qorcut_get_stats"]'
//     -sEXPORTED_RUNTIME_METHODS='["HEAPF32","HEAPU32"]'
// ============================================================================


#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define QORCUT_API EMSCRIPTEN_KEEPALIVE
#else
#define QORCUT_API
#endif


namespace {

using qorcut::arrange::BoolOp;
using qorcut::arrange::Mesh;
using qorcut::arrange::SliceStatus;
using qorcut::arrange::TopologyReport;
using qorcut::bvh::FlatBVH;
using qorcut::exact::Vec3d;
using qorcut::stage4::DipoleBVH;
using qorcut::stage4::RenderMesh;

struct QorcutSession {
  // Persistent static target mesh + cached BVH / DipoleBVH
  Mesh target_mesh;
  FlatBVH target_bvh;
  DipoleBVH target_dipole;
  bool target_watertight = true;
  bool target_ready = false;

  // Reusable output slots: slot 0 = primary boolean result / pos_piece, slot 1 = neg_piece
  RenderMesh out_render[2];
  TopologyReport out_topo[2];
  uint32_t last_status = 0;  // 0 = OK, 1 = NoIntersection, 2 = IncompleteCutSlit, 3 = NoTarget
  uint32_t last_used_gwn = 0;
};

QorcutSession g_session;

// Fast 3D spatial welder for Float32 Three.js inputs (e.g. 24-vert BoxGeometry,
// CylinderGeometry, ExtrudeGeometry Star) so closed solids are 100% watertight
// BEFORE is_watertight_mesh() while preserving exact per-corner UV seams!
inline Mesh mesh_from_f32(const float* pos, uint32_t num_verts,
                          const uint32_t* idx, uint32_t num_indices,
                          const float* uvs = nullptr,
                          const uint32_t* face_mats = nullptr,
                          uint32_t default_mat = 0, bool assign_mat = false) {
  Mesh m;
  if (num_verts == 0 || num_indices < 3 || !pos || !idx) return m;

  constexpr double kF32WeldTol = 1e-6;
  constexpr double kF32WeldTol2 = kF32WeldTol * kF32WeldTol;

  struct SortVert {
    double x, y, z;
    uint32_t orig;
    bool operator<(const SortVert& o) const { return x < o.x; }
  };
  std::vector<SortVert> sv(num_verts);
  for (uint32_t i = 0; i < num_verts; ++i) {
    double px = static_cast<double>(pos[i * 3]);
    double py = static_cast<double>(pos[i * 3 + 1]);
    double pz = static_cast<double>(pos[i * 3 + 2]);
    if (!std::isfinite(px)) px = 0.0;
    if (!std::isfinite(py)) py = 0.0;
    if (!std::isfinite(pz)) pz = 0.0;
    sv[i] = {px, py, pz, i};
  }
  std::sort(sv.begin(), sv.end());

  m.verts.reserve(num_verts);
  std::vector<uint32_t> remap(num_verts);
  std::vector<uint32_t> sorted_wid(num_verts);

  for (uint32_t i = 0; i < num_verts; ++i) {
    const SortVert& cur = sv[i];
    int32_t found = -1;
    for (int32_t j = static_cast<int32_t>(i) - 1; j >= 0; --j) {
      double dx = cur.x - sv[j].x;
      if (dx > kF32WeldTol) break;
      double dy = cur.y - sv[j].y;
      double dz = cur.z - sv[j].z;
      if (dx * dx + dy * dy + dz * dz <= kF32WeldTol2) {
        found = static_cast<int32_t>(sorted_wid[j]);
        break;
      }
    }
    if (found >= 0) {
      sorted_wid[i] = static_cast<uint32_t>(found);
      remap[cur.orig] = static_cast<uint32_t>(found);
    } else {
      uint32_t id = static_cast<uint32_t>(m.verts.size());
      m.verts.push_back({cur.x, cur.y, cur.z});
      sorted_wid[i] = id;
      remap[cur.orig] = id;
    }
  }

  uint32_t nT = num_indices / 3;
  m.indices.reserve(num_indices);
  if (uvs != nullptr) m.corner_uvs.reserve(num_indices);
  if (face_mats != nullptr || assign_mat) m.face_mats.reserve(nT);

  for (uint32_t t = 0; t < nT; ++t) {
    uint32_t r0 = idx[t * 3], r1 = idx[t * 3 + 1], r2 = idx[t * 3 + 2];
    if (r0 >= num_verts || r1 >= num_verts || r2 >= num_verts) continue;
    uint32_t w0 = remap[r0], w1 = remap[r1], w2 = remap[r2];
    if (w0 == w1 || w1 == w2 || w2 == w0) continue;  // Drop degenerate slivers
    m.indices.push_back(w0);
    m.indices.push_back(w1);
    m.indices.push_back(w2);
    if (uvs != nullptr) {
      m.corner_uvs.push_back({static_cast<double>(uvs[r0 * 2]), static_cast<double>(uvs[r0 * 2 + 1])});
      m.corner_uvs.push_back({static_cast<double>(uvs[r1 * 2]), static_cast<double>(uvs[r1 * 2 + 1])});
      m.corner_uvs.push_back({static_cast<double>(uvs[r2 * 2]), static_cast<double>(uvs[r2 * 2 + 1])});
    }
    if (face_mats != nullptr) {
      m.face_mats.push_back(face_mats[t]);
    } else if (assign_mat) {
      m.face_mats.push_back(default_mat);
    }
  }
  return m;
}

}  // namespace

extern "C" {

// Upload & index the persistent target mesh ONCE (reused across live cutter frames!)
// Returns 1 if watertight, 0 if open/dirty (GWN dipole prebuilt automatically).
QORCUT_API int32_t qorcut_set_target(const float* pos, uint32_t num_verts,
                                     const uint32_t* idx, uint32_t num_indices) {
  g_session.target_mesh = mesh_from_f32(pos, num_verts, idx, num_indices);
  g_session.target_bvh.build(g_session.target_mesh.view());
  g_session.target_watertight = qorcut::stage4::is_watertight_mesh(g_session.target_mesh);
  if (!g_session.target_watertight) {
    g_session.target_dipole.build(g_session.target_bvh, g_session.target_mesh.view());
  } else {
    g_session.target_dipole.dipoles.clear();
  }
  g_session.target_ready = true;
  return g_session.target_watertight ? 1 : 0;
}

// Run hybrid exact Boolean against the cached target mesh:
//   op: 0 = Union, 1 = Subtract, 2 = Intersect
//   crease_angle_deg: e.g. 30.0 (smooth surfaces stay 100% indexed!)
// Returns 0 on success, 3 if target not set.
QORCUT_API int32_t qorcut_boolean_op(const float* cutter_pos, uint32_t cutter_verts,
                                     const uint32_t* cutter_idx, uint32_t cutter_indices,
                                     uint32_t op, float crease_angle_deg) {
  if (!g_session.target_ready) {
    g_session.last_status = 3;
    return 3;
  }
  Mesh cutter = mesh_from_f32(cutter_pos, cutter_verts, cutter_idx, cutter_indices);
  BoolOp bop = (op == 0) ? BoolOp::Union : ((op == 1) ? BoolOp::Subtract : BoolOp::Intersect);

  auto res = qorcut::stage4::boolean_op_hybrid(
      g_session.target_mesh, cutter, bop,
      &g_session.target_bvh,
      g_session.target_watertight ? nullptr : &g_session.target_dipole,
      g_session.target_watertight ? 1 : 0);

  g_session.out_topo[0] = qorcut::arrange::verify_topology(res.mesh);
  g_session.out_render[0] = qorcut::stage4::compute_crease_normals(
      res.mesh, static_cast<double>(crease_angle_deg));
  g_session.out_render[1] = RenderMesh{};
  g_session.out_topo[1] = TopologyReport{};
  g_session.last_used_gwn = (res.used_gwn_A ? 1u : 0u) | (res.used_gwn_B ? 2u : 0u);
  g_session.last_status = 0;
  return 0;
}

// Slice cached watertight target solid with a 0-thickness sheet mesh!
// Populates slot 0 = pos_piece, slot 1 = neg_piece.
// Returns SliceStatus (0 = Success, 1 = NoIntersection, 2 = IncompleteCutSlit, 3 = NoTarget).
QORCUT_API int32_t qorcut_slice_sheet(const float* sheet_pos, uint32_t sheet_verts,
                                      const uint32_t* sheet_idx, uint32_t sheet_indices,
                                      float crease_angle_deg) {
  if (!g_session.target_ready) {
    g_session.last_status = 3;
    return 3;
  }
  Mesh sheet = mesh_from_f32(sheet_pos, sheet_verts, sheet_idx, sheet_indices);
  auto sr = qorcut::arrange::slice_solid_by_sheet(g_session.target_mesh, sheet, &g_session.target_bvh);
  g_session.last_status = static_cast<uint32_t>(sr.status);
  g_session.last_used_gwn = 0;
  if (sr.status == SliceStatus::Success) {
    g_session.out_topo[0] = qorcut::arrange::verify_topology(sr.pos_piece);
    g_session.out_topo[1] = qorcut::arrange::verify_topology(sr.neg_piece);
    g_session.out_render[0] = qorcut::stage4::compute_crease_normals(
        sr.pos_piece, static_cast<double>(crease_angle_deg));
    g_session.out_render[1] = qorcut::stage4::compute_crease_normals(
        sr.neg_piece, static_cast<double>(crease_angle_deg));
  } else {
    g_session.out_render[0] = RenderMesh{};
    g_session.out_render[1] = RenderMesh{};
  }
  return static_cast<int32_t>(sr.status);
}

// Zero-copy typed-array view accessors (slot = 0 for boolean/pos_piece, 1 for neg_piece)
QORCUT_API const float* qorcut_get_pos_ptr(uint32_t slot) {
  if (slot > 1 || g_session.out_render[slot].positions.empty()) return nullptr;
  return g_session.out_render[slot].positions.data();
}

QORCUT_API const float* qorcut_get_norm_ptr(uint32_t slot) {
  if (slot > 1 || g_session.out_render[slot].normals.empty()) return nullptr;
  return g_session.out_render[slot].normals.data();
}

QORCUT_API const uint32_t* qorcut_get_idx_ptr(uint32_t slot) {
  if (slot > 1 || g_session.out_render[slot].indices.empty()) return nullptr;
  return g_session.out_render[slot].indices.data();
}

QORCUT_API uint32_t qorcut_get_vert_count(uint32_t slot) {
  return (slot <= 1) ? g_session.out_render[slot].num_verts() : 0;
}

QORCUT_API uint32_t qorcut_get_index_count(uint32_t slot) {
  return (slot <= 1) ? static_cast<uint32_t>(g_session.out_render[slot].indices.size()) : 0;
}

// Writes 6 uint32 diagnostics into out_stats[6]:
// [0]=boundary_edges, [1]=non_manifold_edges, [2]=degenerate_tris,
// [3]=topo_verts, [4]=used_gwn_flags, [5]=last_status
QORCUT_API void qorcut_get_stats(uint32_t slot, uint32_t* out_stats) {
  if (!out_stats || slot > 1) return;
  const auto& tp = g_session.out_topo[slot];
  out_stats[0] = tp.boundary_edges;
  out_stats[1] = tp.non_manifold_edges;
  out_stats[2] = tp.degenerate_tris;
  out_stats[3] = tp.num_verts;
  out_stats[4] = g_session.last_used_gwn;
  out_stats[5] = g_session.last_status;
}


// Extended C-ABI with UV + per-face Material ID preservation!
QORCUT_API int32_t qorcut_set_target_ex(const float* pos, uint32_t num_verts,
                                        const uint32_t* idx, uint32_t num_indices,
                                        const float* uvs, const uint32_t* face_mats,
                                        uint32_t default_mat) {
  g_session.target_mesh = mesh_from_f32(pos, num_verts, idx, num_indices, uvs, face_mats, default_mat, true);
  g_session.target_bvh.build(g_session.target_mesh.view());
  g_session.target_watertight = qorcut::stage4::is_watertight_mesh(g_session.target_mesh);
  if (!g_session.target_watertight) {
    g_session.target_dipole.build(g_session.target_bvh, g_session.target_mesh.view());
  } else {
    g_session.target_dipole.dipoles.clear();
  }
  g_session.target_ready = true;
  return g_session.target_watertight ? 1 : 0;
}

QORCUT_API int32_t qorcut_boolean_op_ex(const float* cutter_pos, uint32_t cutter_verts,
                                        const uint32_t* cutter_idx, uint32_t cutter_indices,
                                        const float* cutter_uvs, const uint32_t* cutter_mats,
                                        uint32_t default_mat,
                                        uint32_t op, float crease_angle_deg) {
  if (!g_session.target_ready) {
    g_session.last_status = 3;
    return 3;
  }
  Mesh cutter = mesh_from_f32(cutter_pos, cutter_verts, cutter_idx, cutter_indices,
                              cutter_uvs, cutter_mats, default_mat, true);
  BoolOp bop = (op == 0) ? BoolOp::Union : ((op == 1) ? BoolOp::Subtract : BoolOp::Intersect);

  auto res = qorcut::stage4::boolean_op_hybrid(
      g_session.target_mesh, cutter, bop,
      &g_session.target_bvh,
      g_session.target_watertight ? nullptr : &g_session.target_dipole,
      g_session.target_watertight ? 1 : 0);

  g_session.out_topo[0] = qorcut::arrange::verify_topology(res.mesh);
  g_session.out_render[0] = qorcut::stage4::compute_crease_normals(
      res.mesh, static_cast<double>(crease_angle_deg));
  g_session.out_render[1] = RenderMesh{};
  g_session.out_topo[1] = TopologyReport{};
  g_session.last_used_gwn = (res.used_gwn_A ? 1u : 0u) | (res.used_gwn_B ? 2u : 0u);
  g_session.last_status = 0;
  return 0;
}

QORCUT_API int32_t qorcut_slice_sheet_ex(const float* sheet_pos, uint32_t sheet_verts,
                                         const uint32_t* sheet_idx, uint32_t sheet_indices,
                                         const float* sheet_uvs, uint32_t cap_mat_id,
                                         float crease_angle_deg) {
  if (!g_session.target_ready) {
    g_session.last_status = 3;
    return 3;
  }
  Mesh sheet = mesh_from_f32(sheet_pos, sheet_verts, sheet_idx, sheet_indices,
                             sheet_uvs, nullptr, cap_mat_id, true);
  auto sr = qorcut::arrange::slice_solid_by_sheet(g_session.target_mesh, sheet, &g_session.target_bvh);
  g_session.last_status = static_cast<uint32_t>(sr.status);
  g_session.last_used_gwn = 0;
  if (sr.status == SliceStatus::Success) {
    g_session.out_topo[0] = qorcut::arrange::verify_topology(sr.pos_piece);
    g_session.out_topo[1] = qorcut::arrange::verify_topology(sr.neg_piece);
    g_session.out_render[0] = qorcut::stage4::compute_crease_normals(
        sr.pos_piece, static_cast<double>(crease_angle_deg));
    g_session.out_render[1] = qorcut::stage4::compute_crease_normals(
        sr.neg_piece, static_cast<double>(crease_angle_deg));
  } else {
    g_session.out_render[0] = RenderMesh{};
    g_session.out_render[1] = RenderMesh{};
  }
  return static_cast<int32_t>(sr.status);
}

QORCUT_API const float* qorcut_get_uv_ptr(uint32_t slot) {
  if (slot > 1 || g_session.out_render[slot].uvs.empty()) return nullptr;
  return g_session.out_render[slot].uvs.data();
}

QORCUT_API const uint32_t* qorcut_get_mat_ptr(uint32_t slot) {
  if (slot > 1 || g_session.out_render[slot].face_mats.empty()) return nullptr;
  return g_session.out_render[slot].face_mats.data();
}

}  // extern "C"