// The W8A8 wo_a (dsk::gemv_woa8 / gemv_woa8_rows / gemm_woa8_p) on wo_a's shape at TP4 (N 2048 = 2 groups of 1024
// rows, K 4096 a group), against the bf16 kernels (gemv_woa / gemm_woa_p) and fp64, on an input o already on the
// e4m3 grid (attn::o_fp8, 1214 model.py:787):
//  - row invariance, exact: a row's bytes (act_quant of bf16(y), wo_b's input) are the same in every call that holds
//    it: gemv_woa8 at 1..16 rows (8-row and 16-row kernels), gemv_woa8_rows at 17..64, gemm_woa8_p at any M and tile;
//  - accuracy: every kernel's dequantised output against fp64, and W8A8 against bf16 (the same products, the sums in
//    another order: info).
// usage: test_woa8 (no files; synthetic weights)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

constexpr int N = 2048, K = 4096, G = 1024, NG = N / G, LDX = NG * K;
int g_fail = 0;

float h_e4m3(uint8_t b) {
  int e = (b >> 3) & 15, m = b & 7;
  float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b & 0x80) ? -v : v;
}
uint16_t h_f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template <class T>
T* dev(const std::vector<T>& h) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(h.size(), 1) * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

struct Out {
  std::vector<uint8_t> q, s;  // [M][N], [M][N/32]
  double val(int m, int n) const { return std::ldexp((double)h_e4m3(q[(size_t)m * N + n]), (int)s[(size_t)m * (N / 32) + n / 32] - 127); }
};

// rows [0, M) of a and b, byte for byte
void same_rows(const char* what, const Out& a, const Out& b, int M) {
  int64_t bad = 0;
  for (size_t i = 0; i < (size_t)M * N; ++i) bad += a.q[i] != b.q[i] && ((a.q[i] | b.q[i]) & 0x7F);
  for (size_t i = 0; i < (size_t)M * (N / 32); ++i) bad += a.s[i] != b.s[i];
  std::printf("%-60s differing bytes %lld %s\n", what, (long long)bad, bad ? "FAIL" : "ok");
  if (bad) ++g_fail;
}

// dequantised outputs against fp64 y (before the bf16 rounding and act_quant): an e4m3 step is 2^-3 relative, so
// the bound is a step's half plus the bf16 rounding; counts = false: info only
void vs_ref(const char* what, const Out& a, const std::vector<double>& y, int M, bool counts) {
  double worst = 0;
  int64_t bad = 0;
  for (int m = 0; m < M; ++m) {
    double amax = 0;
    for (int n = 0; n < N; ++n) amax = std::max(amax, std::fabs(y[(size_t)m * N + n]));
    for (int n = 0; n < N; ++n) {
      const double r = y[(size_t)m * N + n], d = std::fabs(a.val(m, n) - r);
      const double tol = std::fabs(r) * (1.0 / 16 + 1.0 / 128) + amax * 1e-3;  // + the subnormal end of a block
      worst = std::max(worst, d / std::max(std::fabs(r), 1e-30));
      bad += d > tol;
    }
  }
  std::printf("%-60s max rel %.3g, outside the e4m3 bound %lld %s\n", what, worst, (long long)bad,
              !counts ? "info" : bad ? "FAIL" : "ok");
  if (bad && counts) ++g_fail;
}

}  // namespace

int main() {
  std::mt19937 rng(20261217);
  // weights: e4m3 (no NaN, as the checkpoint), [N/32][K/32] ue8m0 scales <= 134 (gemv_woa's widening), tiled
  std::vector<uint8_t> w((size_t)N * K), sw((size_t)(N / 32) * (K / 32));
  for (auto& b : w) b = (uint8_t)(rng() & 0xF7);  // exponent field <= 14: no 0x7F / 0xFF
  for (auto& b : sw) b = (uint8_t)(118 + rng() % 17);
  // o on the e4m3 grid: bytes and a scale per 32 (what attn::sparse_attn's oq / os hold), and the same values in bf16
  constexpr int MMAX = 3000;
  std::vector<uint8_t> xq((size_t)MMAX * LDX), xs((size_t)MMAX * LDX / 32);
  std::vector<uint16_t> xb((size_t)MMAX * LDX);
  for (size_t b = 0; b < xs.size(); ++b) {
    xs[b] = (uint8_t)(112 + rng() % 12);
    const bool small = rng() % 64 == 0;  // a few blocks of tiny values (the 1e-4 clamp, subnormal codes)
    for (int i = 0; i < 32; ++i) {
      uint8_t c = (uint8_t)(rng() & 0xF7);
      if (small) c &= 0x87;
      xq[32 * b + i] = c;
      xb[32 * b + i] = h_f2bf(std::ldexp(h_e4m3(c), (int)xs[b] - 127));
    }
  }
  uint8_t *dW = dev(w), *dS = dev(sw), *dWt;
  CUDA_CHECK(cudaMalloc(&dWt, w.size()));
  dsk::tile_fp8(dW, dWt, N, K, 0);
  uint8_t *dxq = dev(xq), *dxs = dev(xs);
  uint16_t* dxb = dev(xb);
  uint8_t *dq, *dqs;
  CUDA_CHECK(cudaMalloc(&dq, (size_t)MMAX * N));
  CUDA_CHECK(cudaMalloc(&dqs, (size_t)MMAX * N / 32));
  const dsk::GemvCfg cwoa{1, 4, 4};  // model/impl.h's
  auto bx = reinterpret_cast<const __nv_bfloat16*>(dxb);
  auto get = [&](int M) {
    CUDA_CHECK(cudaDeviceSynchronize());
    return Out{host(dq, (size_t)M * N), host(dqs, (size_t)M * N / 32)};
  };
  auto clear = [&] {
    CUDA_CHECK(cudaMemset(dq, 0, (size_t)MMAX * N));
    CUDA_CHECK(cudaMemset(dqs, 0, (size_t)MMAX * N / 32));
  };

  // fp64 truth for the first 64 rows
  std::vector<double> y((size_t)64 * N), xd((size_t)64 * LDX), wd((size_t)N * K);
  for (size_t i = 0; i < xd.size(); ++i) xd[i] = std::ldexp((double)h_e4m3(xq[i]), (int)xs[i / 32] - 127);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k)
      wd[(size_t)n * K + k] = std::ldexp((double)h_e4m3(w[(size_t)n * K + k]), (int)sw[(size_t)(n / 32) * (K / 32) + k / 32] - 127);
  for (int m = 0; m < 64; ++m)
    for (int n = 0; n < N; ++n) {
      const double* xr = xd.data() + (size_t)m * LDX + (size_t)(n / G) * K;
      const double* wr = wd.data() + (size_t)n * K;
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
      y[(size_t)m * N + n] = acc;
    }

  // gemv_woa8: 16 rows (the 16-row kernel), 8 (8-row kernel, mt 1), 3, 1; mt 2 and 4 with wn 2 and 1
  clear();
  dsk::gemv_woa8(dxq, dxs, 16, dWt, dS, N, K, G, cwoa, 0, dq, dqs);
  const Out v16 = get(16);
  vs_ref("gemv_woa8 16 rows vs fp64", v16, y, 16, true);
  for (int M : {8, 3, 1}) {
    clear();
    dsk::gemv_woa8(dxq, dxs, M, dWt, dS, N, K, G, cwoa, 0, dq, dqs);
    char nm[96];
    std::snprintf(nm, sizeof nm, "gemv_woa8 %d rows == the 16-row call's", M);
    same_rows(nm, get(M), v16, M);
  }
  for (int mt : {2, 4}) {
    dsk::GemvCfg c = cwoa;
    c.mt = mt, c.wn = 4 / mt;
    clear();
    dsk::gemv_woa8(dxq, dxs, 8, dWt, dS, N, K, G, c, 0, dq, dqs);
    char nm[96];
    std::snprintf(nm, sizeof nm, "gemv_woa8 8 rows mt=%d == the 16-row call's", mt);
    same_rows(nm, get(8), v16, 8);
  }
  // gemv_woa8_rows at 40 and 64 rows: each 16-row group as its own call
  for (int M : {40, 64}) {
    clear();
    dsk::gemv_woa8_rows(dxq, dxs, M, dWt, dS, N, K, G, cwoa, 0, dq, dqs);
    const Out r = get(M);
    Out parts{std::vector<uint8_t>((size_t)M * N), std::vector<uint8_t>((size_t)M * N / 32)};
    for (int r0 = 0; r0 < M; r0 += 16) {
      const int m = std::min(16, M - r0);
      clear();
      dsk::gemv_woa8(dxq + (size_t)r0 * LDX, dxs + (size_t)r0 * LDX / 32, m, dWt, dS, N, K, G, cwoa, 0, dq, dqs);
      const Out o = get(m);
      std::copy(o.q.begin(), o.q.end(), parts.q.begin() + (size_t)r0 * N);
      std::copy(o.s.begin(), o.s.end(), parts.s.begin() + (size_t)r0 * N / 32);
    }
    char nm[96];
    std::snprintf(nm, sizeof nm, "gemv_woa8_rows %d rows == 16-row calls", M);
    same_rows(nm, r, parts, M);
  }
  // the bf16 kernel on the same o: the same products, another order (info), and its own accuracy
  clear();
  dsk::gemv_woa(bx, 16, dWt, dS, N, K, G, nullptr, cwoa, false, 0, dq, dqs);
  const Out b16 = get(16);
  vs_ref("gemv_woa (bf16, widened weights) 16 rows vs fp64", b16, y, 16, true);
  {
    int64_t diff = 0;
    for (size_t i = 0; i < b16.q.size(); ++i) diff += b16.q[i] != v16.q[i];
    std::printf("%-60s e4m3 bytes differing %lld of %zu info\n", "gemv_woa8 vs gemv_woa (sum order)", (long long)diff,
                b16.q.size());
  }

  // gemm_woa8_p: one chunk of 3000 rows (128x256 tiles), 300 (128x128), 40 and 1 (64x64): the same bytes per row
  clear();
  dsk::gemm_woa8_p(bx, MMAX, dWt, dS, N, K, G, dq, dqs, 0);
  const Out p3k = get(MMAX);
  vs_ref("gemm_woa8_p 3000 rows vs fp64 (first 64)", p3k, y, 64, true);
  for (int M : {300, 40, 1}) {
    clear();
    dsk::gemm_woa8_p(bx, M, dWt, dS, N, K, G, dq, dqs, 0);
    char nm[96];
    std::snprintf(nm, sizeof nm, "gemm_woa8_p %d rows == the 3000-row chunk's", M);
    same_rows(nm, get(M), p3k, M);
  }
  // a chunk that starts later (row 1000 on): the bytes of those rows in the big chunk
  clear();
  dsk::gemm_woa8_p(bx + (size_t)1000 * LDX, 777, dWt, dS, N, K, G, dq, dqs, 0);
  {
    const Out o = get(777);
    Out sub{std::vector<uint8_t>(p3k.q.begin() + (size_t)1000 * N, p3k.q.begin() + (size_t)1777 * N),
            std::vector<uint8_t>(p3k.s.begin() + (size_t)1000 * N / 32, p3k.s.begin() + (size_t)1777 * N / 32)};
    same_rows("gemm_woa8_p rows 1000..1776 alone == in the chunk", o, sub, 777);
  }
  clear();
  dsk::gemm_woa_p(bx, 64, dWt, dS, N, K, G, nullptr, dq, dqs, 0);
  vs_ref("gemm_woa_p (bf16) 64 rows vs fp64", get(64), y, 64, true);

  std::printf("%s (%d failing checks)\n", g_fail ? "FAILED" : "PASSED", g_fail);
  return g_fail ? 1 : 0;
}
