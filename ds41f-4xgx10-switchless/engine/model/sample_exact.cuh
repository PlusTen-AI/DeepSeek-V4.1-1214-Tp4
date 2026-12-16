// The exact top-k / top-p path's device side (sample_exact.h has the search): a rank's part of a round and the
// four ranks' parts into a row's state. sample.cu runs them over its collective; model/tests/sample_exact_gpu_test.cu
// over four ranks' parts in device memory.
#pragma once
#include <climits>
#include <cstdint>

#include "model/config.h"
#include "model/sample_exact.h"

namespace model::ops::samp {

namespace X = xs;
// A row's part of one round, from each rank: the bins of its tokens in the row's interval, or (kGumbel) its
// Gumbel-max winner among the kept ones. A round posts kXHdr + rows * sizeof(XSlot).
struct XSlot {
  uint32_t phase, pad_[3];
  union {
    struct {
      uint32_t cnt[X::kBins];
      unsigned long long mass[X::kBins], mk[X::kBins];
    } b;
    struct {
      double g;
      int32_t id;
      float l;
    } w;
  };
};
static_assert(sizeof(XSlot) % 16 == 0, "XSlot");
constexpr uint32_t kXHdr = 16;
struct XBins {
  uint32_t cnt[X::kBins];
  uint64_t mass[X::kBins], mk[X::kBins];
};

// the block's best (g, id) by better64, its logit with it, in every thread
__device__ inline void xs_block_best(double& g, int& id, float& l) {
  __shared__ double sg[32];
  __shared__ int sid[32];
  __shared__ float sl[32];
  for (int o = 16; o; o >>= 1) {
    const double og = __shfl_xor_sync(0xffffffffu, g, o);
    const int oi = __shfl_xor_sync(0xffffffffu, id, o);
    const float ol = __shfl_xor_sync(0xffffffffu, l, o);
    if (X::better64(og, oi, g, id)) g = og, id = oi, l = ol;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sg[w] = g, sid[w] = id, sl[w] = l;
  __syncthreads();
  g = sg[0], id = sid[0], l = sl[0];
  for (int k = 1; k < nw; ++k)
    if (X::better64(sg[k], sid[k], g, id)) g = sg[k], id = sid[k], l = sl[k];
  __syncthreads();
}

// This rank's part of row x's round (block-wide), from its logits lrow (ids from vocab0), into out (the send buffer).
__device__ inline void xs_part(const X::Row& x, const float* lrow, int vocab0, XBins& sb, XSlot* out) {
  const int t = threadIdx.x;
  if (x.phase == X::kGumbel) {
    double g = -INFINITY;
    int id = INT_MAX;
    float lv = 0.f;
    for (int i = t; i < kVocabPart; i += blockDim.x) {
      const float l = lrow[i];
      const int k = vocab0 + i;
      if (X::key(l, k) < x.cut) continue;
      const double gg = X::gumbel64(l, x.T, x.base, k);
      if (X::better64(gg, k, g, id)) g = gg, id = k, lv = l;
    }
    xs_block_best(g, id, lv);
    if (t == 0) out->phase = x.phase, out->w.g = g, out->w.id = id, out->w.l = lv;
    __syncthreads();
    return;
  }
  for (int j = t; j < X::kBins; j += blockDim.x) sb.cnt[j] = 0, sb.mass[j] = 0, sb.mk[j] = 0;
  __syncthreads();
  const int sh = X::shift_of(x.lo, x.hi);
  for (int i = t; i < kVocabPart; i += blockDim.x) {
    const float l = lrow[i];
    const uint64_t k = X::key(l, vocab0 + i);
    if (k < x.lo || k >= x.hi) continue;
    const int b = (int)((k - x.lo) >> sh);
    atomicAdd(&sb.cnt[b], 1u);
    atomicAdd(reinterpret_cast<unsigned long long*>(&sb.mass[b]), (unsigned long long)X::qmass(l, x.T, x.logZ));
    atomicMax(reinterpret_cast<unsigned long long*>(&sb.mk[b]), (unsigned long long)k);
  }
  __syncthreads();
  for (int j = t; j < X::kBins; j += blockDim.x) out->b.cnt[j] = sb.cnt[j], out->b.mass[j] = sb.mass[j], out->b.mk[j] = sb.mk[j];
  if (t == 0) out->phase = x.phase;
  __syncthreads();
}

// Row x's round from the four ranks' parts, in rank order (block-wide; x in shared memory). The parts are read
// past the caches (ld.cv: what a collective brought).
__device__ inline void xs_merge(X::Row& x, const XSlot* const* parts, XBins& sb) {
  const int t = threadIdx.x;
  auto part = [&](int r) { return parts[r]; };
  if (x.phase == X::kGumbel) {
    if (t == 0) {
      double g[kRanks];
      int id[kRanks];
      float l[kRanks];
      for (int r = 0; r < kRanks; ++r) g[r] = __ldcv(&part(r)->w.g), id[r] = __ldcv(&part(r)->w.id), l[r] = __ldcv(&part(r)->w.l);
      X::pick(x, g, id, l, kRanks);
    }
    __syncthreads();
    return;
  }
  for (int j = t; j < X::kBins; j += blockDim.x) {
    uint32_t c = 0;
    unsigned long long m = 0, k = 0;
    for (int r = 0; r < kRanks; ++r) {
      const XSlot* p = part(r);
      c += __ldcv(&p->b.cnt[j]);
      m += __ldcv(&p->b.mass[j]);
      const unsigned long long kk = __ldcv(&p->b.mk[j]);
      k = kk > k ? kk : k;
    }
    sb.cnt[j] = c, sb.mass[j] = m, sb.mk[j] = k;
  }
  __syncthreads();
  if (t == 0) X::scan(x, sb.cnt, sb.mass, sb.mk);
  __syncthreads();
}

}  // namespace model::ops::samp
