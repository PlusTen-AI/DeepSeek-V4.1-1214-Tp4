// The sampler's definition in float64, for the exact path's tests (sample_exact_test.cpp on the host,
// sample_exact_gpu_test.cu on the GPU): temperature, then top-k (renormalised), then top-p (the smallest set of the
// best tokens, logit descending and id ascending, whose probability reaches top_p), then the draw from that set by
// the sampler's own noise: the Gumbel-max winner (couple) or the walk (the first token whose running probability
// passes u * the set's), the noise and the uniform from (seed, position) as sample.cu's (sample_exact.h).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "model/sample_exact.h"

namespace xs_test {

using namespace model::ops::samp;

struct Case {
  float T, top_p;
  int top_k;
  uint64_t seed;
  int pos;
  bool gum;
};

// the token a sampler with this definition draws from logits l (the whole vocabulary)
inline int reference(const std::vector<float>& l, const Case& c, int* kept_n = nullptr) {
  const int V = (int)l.size();
  std::vector<int> ord(V);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return better(l[a], a, l[b], b); });
  const double T = c.T;
  const double mx = l[ord[0]];
  int K = c.top_k > 0 && c.top_k < V ? c.top_k : V;
  std::vector<double> p(K);
  double z = 0;
  for (int i = 0; i < K; ++i) z += (p[i] = std::exp(((double)l[ord[i]] - mx) / T));
  int keep = K;
  double cum = 0;
  for (int i = 0; i < K; ++i) {
    cum += p[i] / z;
    if (cum >= (double)c.top_p) {
      keep = i + 1;
      break;
    }
  }
  if (kept_n) *kept_n = keep;
  if (c.gum) {
    const uint64_t base = noise_base(c.seed, c.pos);
    double bg = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = 0; i < keep; ++i) {
      const int id = ord[i];
      const double u = unit(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
      const double g = (double)l[id] / T - std::log(-std::log(u));
      if (g > bg || (g == bg && id < bi)) bg = g, bi = id;
    }
    return bi;
  }
  double tot = 0;
  for (int i = 0; i < keep; ++i) tot += p[i];
  const double target = (double)walk_unit(c.seed, c.pos) * tot;
  double acc = 0;
  for (int i = 0; i < keep; ++i) {
    acc += p[i];
    if (acc > target) return ord[i];
  }
  return ord[keep - 1];
}

// logZ as sample.cu forms it from the ranks' max and partition sums (float), each rank a quarter
inline float log_z(const std::vector<float>& l, float invT, int ranks) {
  const int P = (int)l.size() / ranks;
  float M = -INFINITY;
  std::vector<float> m(ranks, -INFINITY), z(ranks, 0.f);
  for (int r = 0; r < ranks; ++r) {
    for (int i = 0; i < P; ++i) m[r] = std::max(m[r], l[r * P + i]);
    M = std::max(M, m[r]);
  }
  for (int r = 0; r < ranks; ++r)
    for (int i = 0; i < P; ++i) z[r] += expf((l[r * P + i] - m[r]) * invT);
  float Z = 0.f;
  for (int r = 0; r < ranks; ++r)
    if (z[r] > 0.f) Z += z[r] * expf((m[r] - M) * invT);
  return M * invT + logf(Z);
}

// a row's logits: kinds of distribution, many that a top-p of 0.8-0.99 keeps past 256 tokens
inline std::vector<float> logits(std::mt19937_64& g, int V, int kind) {
  std::vector<float> l(V);
  std::normal_distribution<float> n(0.f, 1.f);
  switch (kind % 6) {
    case 0:  // peaked: a few far above the rest
      for (auto& x : l) x = 2.f * n(g);
      for (int i = 0; i < 5; ++i) l[g() % V] = 14.f + 2.f * n(g);
      break;
    case 1:  // flat
      for (auto& x : l) x = 0.5f * n(g);
      break;
    case 2:  // very flat
      for (auto& x : l) x = 0.05f * n(g);
      break;
    case 3:  // ties: logits on a grid of 1/8
      for (auto& x : l) x = std::round(8.f * 1.5f * n(g)) / 8.f;
      break;
    case 4:  // a long plateau of equal logits near the top (ties across ranks)
      for (auto& x : l) x = 1.0f * n(g) - 3.f;
      for (int i = 0; i < 3000; ++i) l[g() % V] = 2.5f;
      break;
    default:  // as a model's: a heavy head and a long tail
      for (auto& x : l) x = 3.f * n(g) - 4.f;
      for (int i = 0; i < 50; ++i) l[g() % V] = 8.f + n(g);
      break;
  }
  return l;
}

inline Case draw_case(std::mt19937_64& g) {
  static const float Ts[] = {0.3f, 0.7f, 1.0f, 1.0f, 1.5f, 2.0f};
  static const float Ps[] = {0.5f, 0.8f, 0.9f, 0.95f, 0.99f, 0.999f, 1.0f};
  static const int Ks[] = {0, 0, 0, 0, 5, 40, 300, 1000, 20000};
  Case c;
  c.T = Ts[g() % 6];
  c.top_p = Ps[g() % 7];
  c.top_k = Ks[g() % 9];
  if (c.top_p >= 1.f && c.top_k == 0) c.top_k = 1000;  // every case truncates
  c.seed = g();
  c.pos = (int)(g() % 1000000);
  c.gum = g() & 1;
  return c;
}

}  // namespace xs_test
