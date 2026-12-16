// The exact top-k / top-p path's search (model/sample_exact.h: begin, scan, pick) on the host, four ranks of the
// vocabulary emulated in turn, against the sampler's definition in float64 (sample_exact_ref.h), on random rows of
// many shapes. No GPU. The device's bins (sample.cu xs_bins) are checked on the GPU by sample_exact_gpu_test.
//   sample_exact_test [N] [SEED]      exit 0 when every row draws the reference's token
#include <cstdio>
#include <cstdlib>

#include "sample_exact_ref.h"

using namespace xs_test;
namespace X = model::ops::samp::xs;

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 600;
  std::mt19937_64 g(argc > 2 ? strtoull(argv[2], nullptr, 10) : 1214);
  const int V = 129280, R = 4, P = V / R;
  int bad = 0, past256 = 0, rounds = 0, maxr = 0;
  for (int t = 0; t < N; ++t) {
    const std::vector<float> l = logits(g, V, t);
    const Case c = draw_case(g);
    int kept = 0;
    const int want = reference(l, c, &kept);
    past256 += kept > 256;
    const float invT = 1.f / c.T, logZ = log_z(l, invT, R);
    X::Row x;
    X::begin(x, c.top_k, c.top_p, c.T, logZ, c.seed, c.pos, c.gum, V);
    while (x.phase != X::kDone) {
      if (x.phase == X::kGumbel) {
        double gv[R];
        float lv[R];
        int iv[R];
        for (int r = 0; r < R; ++r) {
          gv[r] = -INFINITY, iv[r] = 0x7fffffff, lv[r] = 0.f;
          for (int i = 0; i < P; ++i) {
            const int id = r * P + i;
            if (X::key(l[id], id) < x.cut) continue;
            const double gg = X::gumbel64(l[id], x.T, x.base, id);
            if (X::better64(gg, id, gv[r], iv[r])) gv[r] = gg, iv[r] = id, lv[r] = l[id];
          }
        }
        X::pick(x, gv, iv, lv, R);
        continue;
      }
      uint32_t cnt[X::kBins] = {};
      uint64_t mass[X::kBins] = {}, mk[X::kBins] = {};
      const int sh = X::shift_of(x.lo, x.hi);
      for (int r = 0; r < R; ++r) {  // each rank's bins, then the sums in rank order (integers)
        uint32_t c1[X::kBins] = {};
        uint64_t m1[X::kBins] = {}, k1[X::kBins] = {};
        for (int i = 0; i < P; ++i) {
          const int id = r * P + i;
          const uint64_t k = X::key(l[id], id);
          if (k < x.lo || k >= x.hi) continue;
          const int b = (int)((k - x.lo) >> sh);
          ++c1[b], m1[b] += X::qmass(l[id], x.T, x.logZ), k1[b] = k1[b] > k ? k1[b] : k;
        }
        for (int b = 0; b < X::kBins; ++b) cnt[b] += c1[b], mass[b] += m1[b], mk[b] = mk[b] > k1[b] ? mk[b] : k1[b];
      }
      X::scan(x, cnt, mass, mk);
    }
    rounds += x.rounds, maxr = std::max(maxr, x.rounds);
    if (x.tok != want) {
      ++bad;
      printf("MISMATCH row %d kind %d: T %.2f top_p %.3f top_k %d gum %d kept %d: got %d (%.6g), want %d (%.6g)\n", t, t % 6,
             c.T, c.top_p, c.top_k, c.gum, kept, x.tok, x.tok >= 0 ? l[x.tok] : 0.f, want, l[want]);
    }
  }
  printf("sample_exact_test: %d rows, %d keep more than 256 tokens; %d differ from the float64 definition; rounds %.1f a row "
         "(at most %d)\n", N, past256, bad, (double)rounds / N, maxr);
  return bad ? 1 : 0;
}
