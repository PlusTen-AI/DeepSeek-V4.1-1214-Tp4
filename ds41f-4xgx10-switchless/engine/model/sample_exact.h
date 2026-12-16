// The sampler's noise and its exact top-k / top-p path (sample.cu), host and device alike, so that a host program
// (model/tests/sample_exact_test.cpp) runs the same arithmetic.
//
// The exact path. sample.cu's candidates (at most kCand logits per rank, the union sorted) give the kept tokens of
// top-k / top-p exactly when they all lie above the largest logit left out of the union; most rows do, and they keep
// that path. A row whose kept tokens reach past it (a flat distribution at top_p < 1, a top_k past the known ones),
// or whose union is empty, takes this one instead: the kept set and the draw are found from every token of the
// vocabulary by a search over its key (the token's order: logit descending, then id ascending, as better()) in
// rounds of the ranks' collective. A round: each rank counts its tokens whose key lies in the row's interval
// [lo, hi) into kBins equal bins (count, probability mass as an exact integer, largest key), the four ranks' bins
// are added in rank order (integers: any order gives the same sums), and the bin where the running sum from the top
// first reaches the target becomes the next interval; a bin that holds one token is that token. The searches:
//   1 top-k (count): the key of the top_k-th token; its kept mass Zk.
//   2 top-p (mass, >= top_p of the kept mass): the smallest set of the best tokens whose mass reaches it.
//   3 the draw (mass, > u * the set's mass): the first token whose running mass passes the uniform's share, as the
//     walk over the candidates does; or, on the Gumbel path (couple), each rank's Gumbel-max winner among its tokens
//     in the set, the best of the four.
// The arithmetic is float64's (the definition's): a token's mass is exp(l / T - logZ) in double, held as
// floor(m * 2^62) in 64 bits, its Gumbel l / T - log(-log u) in double (u: the sampler's float uniform).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define XS_HD __host__ __device__ __forceinline__
#else
#define XS_HD inline
#endif

namespace model::ops::samp {

XS_HD uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
// in (0, 1): the top bin (h >> 40 = 2^24 - 1) rounds to 1.0f (a tie, to even), where -log(-log u) is +inf; it alone
// is held just below 1, every other bin is as before (dspark/dspark.cu nz_gumbel: the same)
XS_HD float unit(uint64_t h) {
  const float u = ((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
  return u < 1.0f ? u : 0x1.fffffep-1f;
}

XS_HD bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// the noise of token id at (seed, position): its Gumbel g and the walk's uniform
XS_HD uint64_t noise_base(uint64_t seed, int pos) { return mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull); }
XS_HD float gumbel_of(float l, float invT, uint64_t base, int id) {
  return l * invT - logf(-logf(unit(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull))));
}
XS_HD float walk_unit(uint64_t seed, int pos) { return unit(mix64(mix64(seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos)); }

namespace xs {

constexpr int kBins = 256;
constexpr int kIdBits = 17;                        // ids < 131072
constexpr uint64_t kKeyEnd = 1ull << (32 + kIdBits);  // every key is below

// The token's key: larger is better(), so (logit descending, id ascending) is key descending. -0 counts as +0,
// as better() compares them equal.
XS_HD uint32_t ord(float v) {
  uint32_t u;
  v = v == 0.f ? 0.f : v;
  memcpy(&u, &v, 4);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
XS_HD float unord(uint32_t o) {
  const uint32_t u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
  float v;
  memcpy(&v, &u, 4);
  return v;
}
XS_HD uint64_t key(float v, int id) { return ((uint64_t)ord(v) << kIdBits) | (uint64_t)((1 << kIdBits) - 1 - id); }
XS_HD int key_id(uint64_t k) { return (1 << kIdBits) - 1 - (int)(k & ((1u << kIdBits) - 1)); }
XS_HD float key_logit(uint64_t k) { return unord((uint32_t)(k >> kIdBits)); }

// a probability mass as an exact integer: sums are the same in any order
XS_HD uint64_t qmass(float l, double T, double logZ) {
  const double m = exp((double)l / T - logZ);
  return m > 0. ? (uint64_t)ldexp(fmin(m, 3.), 62) : 0ull;
}
XS_HD double gumbel64(float l, double T, uint64_t base, int id) {
  return (double)l / T - log(-log((double)unit(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull))));
}
XS_HD bool better64(double a, int ia, double b, int ib) { return a > b || (a == b && ia < ib); }

// bins of an interval [lo, hi): bin = (key - lo) >> shift
XS_HD int shift_of(uint64_t lo, uint64_t hi) {
  const uint64_t w = hi - lo - 1;
  int b = 0;
  while ((w >> b) >= (uint64_t)kBins) ++b;
  return b;
}

enum : int { kDone = 0, kTopK = 1, kTopP = 2, kWalk = 3, kGumbel = 4 };

struct Row {
  int phase;           // the search this row is in (kDone: tok, val hold the result)
  int top_k;           // 0: none (or every token)
  float top_p, u;
  double T, logZ;      // the temperature and the partition sum's log (sample.cu's, from the ranks' float sums)
  uint64_t base;       // noise_base(seed, pos)
  bool gum;            // the draw by Gumbel-max (couple), else the walk
  bool total_unknown;  // kTopP's first round: the kept mass is the round's sum
  uint64_t lo, hi;     // the crossing is in [lo, hi)
  uint64_t n_hi, m_hi;  // count and mass of the keys >= hi
  double target;
  uint64_t cut;        // the kept tokens: keys >= cut
  uint64_t kept;       // their mass
  int tok;
  float val;
  int rounds;
};

XS_HD void after_kept(Row& x) {  // the set is known: the draw
  if (x.gum) {
    x.phase = kGumbel;
  } else {
    x.phase = kWalk, x.lo = x.cut, x.hi = kKeyEnd, x.n_hi = 0, x.m_hi = 0;
    x.target = (double)x.u * (double)x.kept;
  }
}

XS_HD void begin(Row& x, int top_k, float top_p, float T, float logZ, uint64_t seed, int pos, bool gum, int vocab) {
  x.top_k = top_k > 0 && top_k < vocab ? top_k : 0;
  x.top_p = top_p, x.T = T, x.logZ = logZ;
  x.u = walk_unit(seed, pos), x.base = noise_base(seed, pos), x.gum = gum;
  x.lo = 0, x.hi = kKeyEnd, x.n_hi = 0, x.m_hi = 0, x.cut = 0, x.kept = 0, x.tok = -1, x.val = 0.f, x.rounds = 0;
  x.total_unknown = false;
  if (x.top_k) {
    x.phase = kTopK, x.target = x.top_k;
  } else if (top_p < 1.f) {
    x.phase = kTopP, x.total_unknown = true;
  } else {  // no truncation: every token (not reached from sample.cu: such a row is on its Gumbel or walk path)
    x.phase = kTopP, x.total_unknown = true, x.top_p = 1.f;
  }
}

// One round's four-rank sums (cnt, mass, mk: kBins each) into the row's state.
XS_HD void scan(Row& x, const uint32_t* cnt, const uint64_t* mass, const uint64_t* mk) {
  ++x.rounds;
  const int sh = shift_of(x.lo, x.hi);
  if (x.total_unknown) {
    uint64_t tot = x.m_hi;
    for (int j = 0; j < kBins; ++j) tot += mass[j];
    x.target = (double)x.top_p * (double)tot;
    x.total_unknown = false;
  }
  // from the top bin down: the first bin where the running sum reaches the target (none, from rounding at the
  // very end: the last bin with tokens); n, m: the sums above it
  uint64_t n = x.n_hi, m = x.m_hi, an = n, am = m;
  int jx = -1;
  for (int j = kBins - 1; j >= 0; --j) {
    if (!cnt[j]) continue;
    const uint64_t n2 = an + cnt[j], m2 = am + mass[j];
    jx = j, n = an, m = am;
    const bool hit = x.phase == kTopK ? n2 >= (uint64_t)x.top_k : x.phase == kTopP ? (double)m2 >= x.target : (double)m2 > x.target;
    if (hit) break;
    an = n2, am = m2;
  }
  if (jx < 0) {  // nothing in the interval: cannot happen while the crossing is in it
    x.phase = kDone, x.tok = -1;
    return;
  }
  if (cnt[jx] > 1) {  // narrow to that bin
    const uint64_t lo = x.lo + ((uint64_t)jx << sh);
    const uint64_t hi = x.lo + ((uint64_t)(jx + 1) << sh);
    x.hi = hi < x.hi ? hi : x.hi;
    x.lo = lo, x.n_hi = n, x.m_hi = m;
    return;
  }
  // one token: that is the boundary
  const uint64_t k = mk[jx], mass_in = m + mass[jx];
  if (x.phase == kTopK) {
    x.cut = k, x.kept = mass_in;
    if (x.top_p < 1.f) {
      x.phase = kTopP, x.lo = x.cut, x.hi = kKeyEnd, x.n_hi = 0, x.m_hi = 0;
      x.target = (double)x.top_p * (double)x.kept;
    } else {
      after_kept(x);
    }
  } else if (x.phase == kTopP) {
    x.cut = k, x.kept = mass_in;
    after_kept(x);
  } else {  // kWalk
    x.phase = kDone, x.tok = key_id(k), x.val = key_logit(k);
  }
}

// kGumbel: the four ranks' winners (g, id, logit) in rank order
XS_HD void pick(Row& x, const double* g, const int* id, const float* l, int ranks) {
  ++x.rounds;
  double bg = -INFINITY;
  int bi = 0x7fffffff;
  for (int r = 0; r < ranks; ++r)
    if (better64(g[r], id[r], bg, bi)) bg = g[r], bi = id[r], x.val = l[r];
  x.tok = bi == 0x7fffffff ? -1 : bi;
  x.phase = kDone;
}

}  // namespace xs
}  // namespace model::ops::samp

#undef XS_HD
