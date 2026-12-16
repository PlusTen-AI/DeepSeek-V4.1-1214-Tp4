// The exact top-k / top-p path on the GPU: sample.cu's device side (sample_exact.cuh: xs_part, a rank's bins or
// Gumbel winner, and xs_merge, the four ranks' parts in rank order) with the search (sample_exact.h), the four
// ranks emulated in turn by one block per row (their parts in device memory where sample.cu's come through the
// collective), against the sampler's definition in float64 on the host (sample_exact_ref.h), on random rows of many
// shapes; and the time of a row's rounds. One GPU, no ring.
//   sample_exact_gpu_test [N] [SEED]      exit 0 when every row draws the reference's token
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "model/sample_exact.cuh"
#include "sample_exact_ref.h"

using namespace xs_test;
namespace S = model::ops::samp;
namespace X = model::ops::samp::xs;

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
      exit(2);                                                                             \
    }                                                                                      \
  } while (0)

constexpr int V = model::kVocab, P = model::kVocabPart, NR = model::kRanks;

__global__ void __launch_bounds__(1024) k_exact(const float* L, S::XSlot* parts, const Case* cs, const float* logz,
                                                int* tok, int* rounds) {
  __shared__ S::XBins sb;
  __shared__ X::Row x;
  const int row = blockIdx.x;
  const Case c = cs[row];
  if (threadIdx.x == 0) X::begin(x, c.top_k, c.top_p, c.T, logz[row], c.seed, c.pos, c.gum, V);
  __syncthreads();
  while (x.phase != X::kDone) {
    for (int r = 0; r < NR; ++r) S::xs_part(x, L + (size_t)row * V + (size_t)r * P, r * P, sb, parts + (size_t)row * NR + r);
    __threadfence();
    __syncthreads();
    const S::XSlot* p[NR];
    for (int r = 0; r < NR; ++r) p[r] = parts + (size_t)row * NR + r;
    S::xs_merge(x, p, sb);
  }
  if (threadIdx.x == 0) tok[row] = x.tok, rounds[row] = x.rounds;
}

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 2000;
  std::mt19937_64 g(argc > 2 ? strtoull(argv[2], nullptr, 10) : 1214);
  std::vector<float> L((size_t)N * V), lz(N);
  std::vector<Case> cs(N);
  std::vector<int> want(N), kept(N);
  for (int t = 0; t < N; ++t) {
    const std::vector<float> l = logits(g, V, t);
    cs[t] = draw_case(g);
    want[t] = reference(l, cs[t], &kept[t]);
    lz[t] = log_z(l, 1.f / cs[t].T, NR);
    std::copy(l.begin(), l.end(), L.begin() + (size_t)t * V);
  }
  float *dL, *dz;
  S::XSlot* dp;
  Case* dc;
  int *dt, *dr;
  CK(cudaMalloc(&dL, L.size() * 4));
  CK(cudaMalloc(&dz, N * 4));
  CK(cudaMalloc(&dp, (size_t)N * NR * sizeof(S::XSlot)));
  CK(cudaMalloc(&dc, N * sizeof(Case)));
  CK(cudaMalloc(&dt, N * 4));
  CK(cudaMalloc(&dr, N * 4));
  CK(cudaMemcpy(dL, L.data(), L.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dz, lz.data(), N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dc, cs.data(), N * sizeof(Case), cudaMemcpyHostToDevice));
  k_exact<<<N, 1024>>>(dL, dp, dc, dz, dt, dr);  // warm
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  k_exact<<<1, 1024>>>(dL, dp, dc, dz, dt, dr);  // one row alone: the time of its rounds (four ranks' parts in turn)
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms1 = 0;
  CK(cudaEventElapsedTime(&ms1, e0, e1));
  std::vector<int> r0(1);
  CK(cudaMemcpy(r0.data(), dr, 4, cudaMemcpyDeviceToHost));
  k_exact<<<N, 1024>>>(dL, dp, dc, dz, dt, dr);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<int> tok(N), rounds(N);
  CK(cudaMemcpy(tok.data(), dt, N * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(rounds.data(), dr, N * 4, cudaMemcpyDeviceToHost));
  int bad = 0, past = 0, maxr = 0;
  long sr = 0;
  for (int t = 0; t < N; ++t) {
    past += kept[t] > 256, sr += rounds[t], maxr = std::max(maxr, rounds[t]);
    if (tok[t] != want[t]) {
      ++bad;
      const Case& c = cs[t];
      printf("MISMATCH row %d kind %d: T %.2f top_p %.3f top_k %d gum %d kept %d: got %d, want %d\n", t, t % 6, c.T, c.top_p,
             c.top_k, c.gum, kept[t], tok[t], want[t]);
    }
  }
  printf("sample_exact_gpu_test: %d rows, %d keep more than 256 tokens; %d differ from the float64 definition; rounds %.1f "
         "a row (at most %d); row 0: %d rounds in %.3f ms for the four ranks' parts in turn (~%.3f ms a rank's, %.3f ms a "
         "round's)\n", N, past, bad, (double)sr / N, maxr, r0[0], ms1, ms1 / NR, ms1 / NR / std::max(1, r0[0]));
  return bad ? 1 : 0;
}
