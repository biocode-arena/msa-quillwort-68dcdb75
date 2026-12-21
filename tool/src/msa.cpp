// Quillwort: consistency-based progressive protein multiple sequence aligner.
//
// Pipeline: pair-HMM forward/backward posteriors for all sequence pairs ->
// expected-accuracy distances -> UPGMA guide tree -> probabilistic
// consistency transformation -> progressive maximum-expected-accuracy
// profile alignment -> iterative refinement by bipartition realignment.
//
// All model parameters are in hmm_params.h, fitted by tools/fit_hmm_params.py
// from the supplied development reference alignments.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "hmm_params.h"

using std::string;
using std::vector;

// ---------------------------------------------------------------- options
struct Options {
  int threads = 1;
  int consistency = 2;      // consistency transformation rounds
  int refine = 100;         // refinement iterations (random bipartitions)
  double temp = 1.0;        // exponent applied to match-emission odds
  double gap_scale = 1.0;   // multiplier on gap-open probabilities
  double ext_scale = 1.0;   // multiplier on (1 - gap extend) (<1: longer gaps)
  double cutoff = 0.01;     // sparse posterior cutoff
  int reps = 4;             // fast mode: representatives per profile
  double ens_temp = 0;      // >0: average with a second model at this temperature
  double ens_ext = 1.0;     // ext scale of the second model
  double ens_gap = 1.0;     // gap scale of the second model
  int force_fast = 0;       // development switch
  int kmer_tree = 0;        // development switch
  int nnchain = 0;          // development switch
  int weights = 1;          // tree-based sequence weights in profile scoring
  int cons_weights = 0;     // weight intermediate sequences in consistency
  long max_full_n = 300;    // largest N for the all-pairs consistency mode
  double max_full_cells = 3.0e10;  // largest sum of pair DP cells for that mode
  double max_full_mem = 3.0e7;     // largest N*N*Lavg (sparse matrix memory proxy)
  double cons_budget = 1.2e10;     // multiply-adds per consistency round
  double refine_budget = 6.0e9;    // multiply-adds for all refinement iterations
  int verbose = 0;
};
static Options opt;

static void parallel_for(size_t n, const std::function<void(size_t, int)>& fn) {
  int T = (int)std::min<size_t>((size_t)std::max(1, opt.threads), n);
  if (T <= 1) {
    for (size_t i = 0; i < n; ++i) fn(i, 0);
    return;
  }
  std::atomic<size_t> next(0);
  vector<std::thread> th;
  th.reserve(T);
  for (int t = 0; t < T; ++t)
    th.emplace_back([&, t]() {
      size_t i;
      while ((i = next.fetch_add(1)) < n) fn(i, t);
    });
  for (auto& x : th) x.join();
}

// ---------------------------------------------------------------- input
struct Seq {
  string header;  // full header line without '>'
  string res;     // residues as given (gap symbols removed)
  vector<uint8_t> code;
};

static bool is_gap_char(char c) {
  return c == '-' || c == '.' || c == '~' || c == '+' || c == '#';
}

static int aa_index(char c) {
  if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
  const char* p = strchr(HMM_ALPHABET, c);
  if (c == 0 || p == nullptr) return 20;
  return (int)(p - HMM_ALPHABET);
}

static vector<Seq> read_fasta(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    exit(1);
  }
  vector<Seq> seqs;
  string line;
  int ch;
  bool have = false;
  auto flush_line = [&]() {
    // strip CR / trailing spaces
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
      line.pop_back();
    if (!line.empty() && line[0] == '>') {
      Seq s;
      s.header = line.substr(1);
      seqs.push_back(s);
      have = true;
    } else if (have) {
      for (char c : line) {
        if (c == ' ' || c == '\t' || c == '\r' || is_gap_char(c)) continue;
        seqs.back().res.push_back(c);
      }
    }
    line.clear();
  };
  while ((ch = fgetc(f)) != EOF) {
    if (ch == '\n')
      flush_line();
    else
      line.push_back((char)ch);
  }
  flush_line();
  fclose(f);
  for (auto& s : seqs) {
    s.code.resize(s.res.size());
    for (size_t i = 0; i < s.res.size(); ++i) s.code[i] = (uint8_t)aa_index(s.res[i]);
  }
  return seqs;
}

// ---------------------------------------------------------------- model
struct Model {
  double init[5];  // M, X1, Y1, X2, Y2
  double d1, d2, e1, e2;
  float odds[21][21];
};

struct RawParams {
  double init[5], open[2], ext[2], bg[20], joint[20][20];
};

static RawParams default_params() {
  RawParams r;
  memcpy(r.init, HMM_INIT, sizeof(r.init));
  memcpy(r.open, HMM_GAP_OPEN, sizeof(r.open));
  memcpy(r.ext, HMM_GAP_EXTEND, sizeof(r.ext));
  memcpy(r.bg, HMM_BACKGROUND, sizeof(r.bg));
  memcpy(r.joint, HMM_JOINT, sizeof(r.joint));
  return r;
}

// plain-text override (development use): init[5] open[2] ext[2] bg[20] joint[400]
static bool load_params(const char* path, RawParams& r) {
  FILE* f = fopen(path, "r");
  if (!f) return false;
  double* dst[5] = {r.init, r.open, r.ext, r.bg, &r.joint[0][0]};
  int cnt[5] = {5, 2, 2, 20, 400};
  for (int g = 0; g < 5; ++g)
    for (int k = 0; k < cnt[g]; ++k)
      if (fscanf(f, "%lf", &dst[g][k]) != 1) {
        fclose(f);
        return false;
      }
  fclose(f);
  return true;
}

static RawParams g_raw;

static Model make_model() {
  Model m;
  const RawParams& R = g_raw;
  for (int k = 0; k < 5; ++k) m.init[k] = R.init[k];
  m.d1 = R.open[0] * opt.gap_scale;
  m.d2 = R.open[1] * opt.gap_scale;
  m.e1 = 1.0 - (1.0 - R.ext[0]) * opt.ext_scale;
  m.e2 = 1.0 - (1.0 - R.ext[1]) * opt.ext_scale;
  if (2 * (m.d1 + m.d2) > 0.9) {
    double s = 0.9 / (2 * (m.d1 + m.d2));
    m.d1 *= s;
    m.d2 *= s;
  }
  for (int a = 0; a < 21; ++a)
    for (int b = 0; b < 21; ++b) {
      double o = 1.0;
      if (a < 20 && b < 20) o = R.joint[a][b] / (R.bg[a] * R.bg[b]);
      m.odds[a][b] = (float)pow(o, opt.temp);
    }
  return m;
}

// ---------------------------------------------------------------- sparse matrices
struct Sparse {
  int n = 0, m = 0;
  vector<int> rowptr;  // n+1
  vector<int> col;
  vector<float> val;
};

static Sparse transpose(const Sparse& s) {
  Sparse t;
  t.n = s.m;
  t.m = s.n;
  t.rowptr.assign(t.n + 1, 0);
  for (int c : s.col) t.rowptr[c + 1]++;
  for (int i = 0; i < t.n; ++i) t.rowptr[i + 1] += t.rowptr[i];
  t.col.resize(s.col.size());
  t.val.resize(s.val.size());
  vector<int> pos(t.rowptr.begin(), t.rowptr.end() - 1);
  for (int i = 0; i < s.n; ++i)
    for (int k = s.rowptr[i]; k < s.rowptr[i + 1]; ++k) {
      int p = pos[s.col[k]]++;
      t.col[p] = i;
      t.val[p] = s.val[k];
    }
  return t;
}

// ---------------------------------------------------------------- pair HMM
struct FBWork {
  vector<double> a[5], b[5];
  vector<double> scale;
  vector<float> post;
};

// Computes dense match posteriors post[(i-1)*m + (j-1)] for x (len n), y (len m).
static void pair_posterior(const Model& md, const uint8_t* x, int n, const uint8_t* y, int m,
                           FBWork& w) {
  vector<float>& post = w.post;
  post.assign((size_t)n * m, 0.f);
  if (n == 0 || m == 0) return;
  for (int k = 0; k < 5; ++k) {
    w.a[k].assign(m + 1, 0.0);
    w.b[k].assign(m + 1, 0.0);
  }
  w.scale.assign(n + 1, 1.0);
  const double d1 = md.d1, d2 = md.d2, e1 = md.e1, e2 = md.e2;
  const double ce1 = 1 - e1, ce2 = 1 - e2, tMM = 1 - 2 * d1 - 2 * d2;
  double *pM = w.a[0].data(), *pX1 = w.a[1].data(), *pY1 = w.a[2].data(), *pX2 = w.a[3].data(),
         *pY2 = w.a[4].data();
  double *cM = w.b[0].data(), *cX1 = w.b[1].data(), *cY1 = w.b[2].data(), *cX2 = w.b[3].data(),
         *cY2 = w.b[4].data();
  // row 0
  pY1[1] = md.init[2];
  pY2[1] = md.init[4];
  for (int j = 2; j <= m; ++j) {
    pY1[j] = pY1[j - 1] * e1;
    pY2[j] = pY2[j - 1] * e2;
  }
  {
    double s = 0;
    for (int j = 1; j <= m; ++j) s += pY1[j] + pY2[j];
    if (!(s > 0)) s = 1;
    w.scale[0] = s;
    double inv = 1.0 / s;
    for (int j = 1; j <= m; ++j) {
      pY1[j] *= inv;
      pY2[j] *= inv;
    }
  }
  for (int i = 1; i <= n; ++i) {
    const float* od = md.odds[x[i - 1]];
    cM[0] = 0;
    cY1[0] = 0;
    cY2[0] = 0;
    if (i == 1) {
      cX1[0] = md.init[1];
      cX2[0] = md.init[3];
    } else {
      cX1[0] = pX1[0] * e1;
      cX2[0] = pX2[0] * e2;
    }
    double s = cX1[0] + cX2[0];
    for (int j = 1; j <= m; ++j) {
      double diag;
      if (i == 1 && j == 1)
        diag = md.init[0];
      else
        diag = pM[j - 1] * tMM + (pX1[j - 1] + pY1[j - 1]) * ce1 + (pX2[j - 1] + pY2[j - 1]) * ce2;
      double vM = od[y[j - 1]] * diag;
      double vX1 = pM[j] * d1 + pX1[j] * e1;
      double vX2 = pM[j] * d2 + pX2[j] * e2;
      double vY1 = cM[j - 1] * d1 + cY1[j - 1] * e1;
      double vY2 = cM[j - 1] * d2 + cY2[j - 1] * e2;
      cM[j] = vM;
      cX1[j] = vX1;
      cX2[j] = vX2;
      cY1[j] = vY1;
      cY2[j] = vY2;
      s += vM + vX1 + vX2 + vY1 + vY2;
    }
    if (!(s > 0)) s = 1;
    w.scale[i] = s;
    double inv = 1.0 / s;
    float* prow = post.data() + (size_t)(i - 1) * m;
    for (int j = 0; j <= m; ++j) {
      cM[j] *= inv;
      cX1[j] *= inv;
      cX2[j] *= inv;
      cY1[j] *= inv;
      cY2[j] *= inv;
    }
    for (int j = 1; j <= m; ++j) prow[j - 1] = (float)cM[j];
    std::swap(pM, cM);
    std::swap(pX1, cX1);
    std::swap(pX2, cX2);
    std::swap(pY1, cY1);
    std::swap(pY2, cY2);
  }
  double pend = pM[m] + pX1[m] + pX2[m] + pY1[m] + pY2[m];
  if (!(pend > 0)) {
    post.assign((size_t)n * m, 0.f);
    return;
  }
  double ipend = 1.0 / pend;
  // backward; reuse buffers: n* = row i+1, c* = row i
  double *nM = pM, *nX1 = pX1, *nX2 = pX2, *nY1 = pY1, *nY2 = pY2;
  nM[m] = nX1[m] = nX2[m] = nY1[m] = nY2[m] = 1.0;
  for (int j = m - 1; j >= 0; --j) {
    nY1[j] = e1 * nY1[j + 1];
    nY2[j] = e2 * nY2[j + 1];
    nM[j] = d1 * nY1[j + 1] + d2 * nY2[j + 1];
    nX1[j] = 0;
    nX2[j] = 0;
  }
  {
    float* prow = post.data() + (size_t)(n - 1) * m;
    for (int j = 1; j <= m; ++j) prow[j - 1] = (float)(prow[j - 1] * nM[j] * ipend);
  }
  for (int i = n - 1; i >= 1; --i) {
    const double inv = 1.0 / w.scale[i + 1];
    const float* od = md.odds[x[i]];
    cM[m] = (d1 * nX1[m] + d2 * nX2[m]) * inv;
    cX1[m] = e1 * nX1[m] * inv;
    cX2[m] = e2 * nX2[m] * inv;
    cY1[m] = 0;
    cY2[m] = 0;
    for (int j = m - 1; j >= 0; --j) {
      double dg = od[y[j]] * nM[j + 1] * inv;
      double hx1 = nX1[j] * inv, hx2 = nX2[j] * inv;
      cM[j] = tMM * dg + d1 * hx1 + d2 * hx2 + d1 * cY1[j + 1] + d2 * cY2[j + 1];
      cX1[j] = ce1 * dg + e1 * hx1;
      cX2[j] = ce2 * dg + e2 * hx2;
      cY1[j] = ce1 * dg + e1 * cY1[j + 1];
      cY2[j] = ce2 * dg + e2 * cY2[j + 1];
    }
    float* prow = post.data() + (size_t)(i - 1) * m;
    for (int j = 1; j <= m; ++j) {
      double v = prow[j - 1] * cM[j] * ipend;
      prow[j - 1] = (float)(v > 1.0 ? 1.0 : v);
    }
    std::swap(nM, cM);
    std::swap(nX1, cX1);
    std::swap(nX2, cX2);
    std::swap(nY1, cY1);
    std::swap(nY2, cY2);
  }
}

// maximum expected accuracy score on a dense matrix (no gap penalty)
static double mea_score_dense(const vector<float>& post, int n, int m) {
  if (n == 0 || m == 0) return 0;
  vector<float> h0(m + 1, 0.f), h1(m + 1, 0.f);
  for (int i = 1; i <= n; ++i) {
    const float* pr = post.data() + (size_t)(i - 1) * m;
    h1[0] = 0;
    for (int j = 1; j <= m; ++j) {
      float v = h0[j - 1] + pr[j - 1];
      float u = std::max(h0[j], h1[j - 1]);
      h1[j] = v > u ? v : u;
    }
    std::swap(h0, h1);
  }
  return h0[m];
}

static Sparse sparsify(const vector<float>& post, int n, int m, float cut) {
  Sparse s;
  s.n = n;
  s.m = m;
  s.rowptr.assign(n + 1, 0);
  for (int i = 0; i < n; ++i) {
    const float* pr = post.data() + (size_t)i * m;
    for (int j = 0; j < m; ++j)
      if (pr[j] >= cut) {
        s.col.push_back(j);
        s.val.push_back(pr[j]);
      }
    s.rowptr[i + 1] = (int)s.col.size();
  }
  return s;
}

// ---------------------------------------------------------------- alignment state
struct Aln {
  vector<int> seqs;              // sequence ids
  vector<vector<int>> col;       // col[k][r]: column of residue r of seqs[k]
  int ncols = 0;
};

struct Ctx {
  int N;
  vector<Seq>* seqs;
  vector<Sparse> P;  // P[a*N+b], a != b
  vector<double> weight;
  const Sparse& get(int a, int b) const { return P[(size_t)a * N + b]; }
  int len(int a) const { return (int)(*seqs)[a].code.size(); }
};

// Merge two alignments by a maximum-sum path through the column score matrix S
// (na x nb, no gap penalty, ties resolved diagonal > up > left).
static Aln merge_with_scores(const Aln& A, const Aln& B, const vector<float>& S) {
  const int na = A.ncols, nb = B.ncols;
  // DP with traceback: 0 diag, 1 up (A col with gap), 2 left (B col with gap)
  vector<uint8_t> tb((size_t)(na + 1) * (nb + 1));
  vector<float> h0(nb + 1, 0.f), h1(nb + 1, 0.f);
  for (int j = 0; j <= nb; ++j) tb[j] = 2;
  for (int i = 1; i <= na; ++i) {
    const float* srow = S.data() + (size_t)(i - 1) * nb;
    uint8_t* trow = tb.data() + (size_t)i * (nb + 1);
    h1[0] = 0;
    trow[0] = 1;
    for (int j = 1; j <= nb; ++j) {
      float d = h0[j - 1] + srow[j - 1];
      float u = h0[j];
      float l = h1[j - 1];
      if (d >= u && d >= l) {
        h1[j] = d;
        trow[j] = 0;
      } else if (u >= l) {
        h1[j] = u;
        trow[j] = 1;
      } else {
        h1[j] = l;
        trow[j] = 2;
      }
    }
    std::swap(h0, h1);
  }
  // traceback
  vector<uint8_t> ops;
  ops.reserve(na + nb);
  int i = na, j = nb;
  while (i > 0 || j > 0) {
    uint8_t t = (i == 0) ? 2 : (j == 0 ? 1 : tb[(size_t)i * (nb + 1) + j]);
    ops.push_back(t);
    if (t == 0) {
      --i;
      --j;
    } else if (t == 1)
      --i;
    else
      --j;
  }
  std::reverse(ops.begin(), ops.end());
  vector<int> mapA(na), mapB(nb);
  int c = 0;
  i = 0;
  j = 0;
  for (uint8_t t : ops) {
    if (t == 0) {
      mapA[i++] = c;
      mapB[j++] = c;
    } else if (t == 1)
      mapA[i++] = c;
    else
      mapB[j++] = c;
    ++c;
  }
  Aln R;
  R.ncols = c;
  R.seqs = A.seqs;
  R.seqs.insert(R.seqs.end(), B.seqs.begin(), B.seqs.end());
  R.col.reserve(R.seqs.size());
  for (auto& v : A.col) {
    vector<int> nv(v.size());
    for (size_t r = 0; r < v.size(); ++r) nv[r] = mapA[v[r]];
    R.col.push_back(std::move(nv));
  }
  for (auto& v : B.col) {
    vector<int> nv(v.size());
    for (size_t r = 0; r < v.size(); ++r) nv[r] = mapB[v[r]];
    R.col.push_back(std::move(nv));
  }
  return R;
}

// Profile-profile maximum expected accuracy alignment of A and B (all pairs).
// Score accumulation is split into blocks of A columns, one per thread, so the
// summation order of every cell is independent of the thread count.
static Aln align_profiles(const Ctx& C, const Aln& A, const Aln& B) {
  const int na = A.ncols, nb = B.ncols;
  vector<float> S((size_t)na * nb, 0.f);
  long work = (long)A.seqs.size() * (long)B.seqs.size() * (long)std::max(na, nb);
  int T = work > 200000 ? std::max(1, std::min(opt.threads, na)) : 1;
  parallel_for(T, [&](size_t t, int) {
    int lo = (int)((long)na * t / T), hi = (int)((long)na * (t + 1) / T);
    for (size_t ia = 0; ia < A.seqs.size(); ++ia) {
      int a = A.seqs[ia];
      const vector<int>& ca = A.col[ia];
      int r0 = (int)(std::lower_bound(ca.begin(), ca.end(), lo) - ca.begin());
      int r1 = (int)(std::lower_bound(ca.begin(), ca.end(), hi) - ca.begin());
      if (r0 >= r1) continue;
      for (size_t ib = 0; ib < B.seqs.size(); ++ib) {
        int b = B.seqs[ib];
        const vector<int>& cb = B.col[ib];
        const Sparse& M = C.get(a, b);
        float w = (float)(C.weight[a] * C.weight[b]);
        for (int r = r0; r < r1; ++r) {
          float* srow = S.data() + (size_t)ca[r] * nb;
          for (int k = M.rowptr[r]; k < M.rowptr[r + 1]; ++k) srow[cb[M.col[k]]] += w * M.val[k];
        }
      }
    }
  });
  return merge_with_scores(A, B, S);
}

static Aln single(const Ctx& C, int s) {
  Aln a;
  a.seqs = {s};
  int L = C.len(s);
  vector<int> v(L);
  for (int r = 0; r < L; ++r) v[r] = r;
  a.col.push_back(v);
  a.ncols = L;
  return a;
}

// extract the sub-alignment of the listed member indices (positions in A.seqs)
static Aln extract(const Aln& A, const vector<int>& members) {
  vector<char> used(A.ncols, 0);
  for (int k : members)
    for (int c : A.col[k]) used[c] = 1;
  vector<int> remap(A.ncols, -1);
  int nc = 0;
  for (int c = 0; c < A.ncols; ++c)
    if (used[c]) remap[c] = nc++;
  Aln R;
  R.ncols = nc;
  for (int k : members) {
    R.seqs.push_back(A.seqs[k]);
    vector<int> v(A.col[k].size());
    for (size_t r = 0; r < v.size(); ++r) v[r] = remap[A.col[k][r]];
    R.col.push_back(std::move(v));
  }
  return R;
}

// ---------------------------------------------------------------- guide tree
struct Tree {
  vector<int> left, right;  // internal node k (id N+k)
  vector<double> height;    // merge height of internal node k
};

// ClustalW-style weights: each tree edge length is shared equally among the
// leaves below it; weights are normalised to mean 1.
static vector<double> tree_weights(const Tree& t, int N) {
  vector<double> w(N, 1.0);
  if (N < 3 || t.height.size() != (size_t)(N - 1)) return w;
  int M = 2 * N - 1;
  vector<int> parent(M, -1), nleaf(M, 1);
  vector<double> h(M, 0.0);
  for (int k = 0; k < N - 1; ++k) {
    parent[t.left[k]] = N + k;
    parent[t.right[k]] = N + k;
    h[N + k] = t.height[k];
    nleaf[N + k] = nleaf[t.left[k]] + nleaf[t.right[k]];
  }
  double tot = 0;
  for (int i = 0; i < N; ++i) {
    double acc = 0;
    for (int v = i; parent[v] >= 0; v = parent[v])
      acc += std::max(0.0, h[parent[v]] - h[v]) / nleaf[v];
    w[i] = acc;
    tot += acc;
  }
  if (!(tot > 0)) return vector<double>(N, 1.0);
  for (int i = 0; i < N; ++i) w[i] = std::min(5.0, std::max(0.05, w[i] * N / tot));
  return w;
}

static Tree upgma(vector<double> D, int N) {
  Tree t;
  vector<int> id(N), size(N, 1);
  vector<char> active(N, 1);
  for (int i = 0; i < N; ++i) id[i] = i;
  for (int step = 0; step < N - 1; ++step) {
    double best = 1e300;
    int bi = -1, bj = -1;
    for (int i = 0; i < N; ++i) {
      if (!active[i]) continue;
      for (int j = i + 1; j < N; ++j) {
        if (!active[j]) continue;
        double d = D[(size_t)i * N + j];
        if (d < best) {
          best = d;
          bi = i;
          bj = j;
        }
      }
    }
    t.left.push_back(id[bi]);
    t.right.push_back(id[bj]);
    t.height.push_back(best / 2);
    for (int k = 0; k < N; ++k) {
      if (!active[k] || k == bi || k == bj) continue;
      double d = (size[bi] * D[(size_t)bi * N + k] + size[bj] * D[(size_t)bj * N + k]) /
                 (size[bi] + size[bj]);
      D[(size_t)bi * N + k] = D[(size_t)k * N + bi] = d;
    }
    size[bi] += size[bj];
    active[bj] = 0;
    id[bi] = N + step;
  }
  return t;
}

// ---------------------------------------------------------------- consistency
static void consistency_round(Ctx& C, const vector<std::pair<int, int>>& pairs,
                              const vector<int>& Z) {
  const int N = C.N;
  vector<Sparse> NP(pairs.size());
  int T = std::max(1, opt.threads);
  vector<vector<float>> accs(T);
  parallel_for(pairs.size(), [&](size_t k, int t) {
    int x = pairs[k].first, y = pairs[k].second;
    const Sparse& Pxy = C.get(x, y);
    int n = C.len(x), m = C.len(y);
    vector<float>& acc = accs[t];
    if ((int)acc.size() < m) acc.assign(m, 0.f);
    int cnt = 0;
    for (int z : Z) cnt += (z != x && z != y);
    // P' = (2 P_xy + (N-2)/|Z'| sum_{z in Z'} P_xz P_zy) / N
    float zw = cnt > 0 ? (float)(N - 2) / (float)cnt : 0.f;
    float zsum = 0;
    if (opt.cons_weights) {
      for (int z : Z)
        if (z != x && z != y) zsum += (float)C.weight[z];
    }
    float inv = 1.0f / (float)N;
    Sparse out;
    out.n = n;
    out.m = m;
    out.rowptr.assign(n + 1, 0);
    float* ac = acc.data();
    for (int i = 0; i < n; ++i) {
      for (int q = Pxy.rowptr[i]; q < Pxy.rowptr[i + 1]; ++q) ac[Pxy.col[q]] += 2.0f * Pxy.val[q];
      for (int z : Z) {
        if (z == x || z == y) continue;
        const Sparse& A = C.get(x, z);
        const Sparse& B = C.get(z, y);
        const int* bcol = B.col.data();
        const float* bval = B.val.data();
        float zwz = opt.cons_weights && zsum > 0 ? (float)(N - 2) * (float)C.weight[z] / zsum : zw;
        for (int qa = A.rowptr[i]; qa < A.rowptr[i + 1]; ++qa) {
          int kz = A.col[qa];
          float p1 = zwz * A.val[qa];
          int e = B.rowptr[kz + 1];
          for (int qb = B.rowptr[kz]; qb < e; ++qb) ac[bcol[qb]] += p1 * bval[qb];
        }
      }
      for (int j = 0; j < m; ++j) {
        float v = ac[j];
        if (v != 0.f) {
          v *= inv;
          if (v >= opt.cutoff) {
            out.col.push_back(j);
            out.val.push_back(v > 1.f ? 1.f : v);
          }
          ac[j] = 0.f;
        }
      }
      out.rowptr[i + 1] = (int)out.col.size();
    }
    NP[k] = std::move(out);
  });
  for (size_t k = 0; k < pairs.size(); ++k) {
    int x = pairs[k].first, y = pairs[k].second;
    C.P[(size_t)y * N + x] = transpose(NP[k]);
    C.P[(size_t)x * N + y] = std::move(NP[k]);
  }
}

// leaves of the guide tree in depth-first order
static vector<int> leaf_order(const Tree& t, int N) {
  vector<int> out, st;
  st.push_back(2 * N - 2);
  while (!st.empty()) {
    int v = st.back();
    st.pop_back();
    if (v < N) {
      out.push_back(v);
      continue;
    }
    st.push_back(t.right[v - N]);
    st.push_back(t.left[v - N]);
  }
  return out;
}

// ---------------------------------------------------------------- refinement
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};

static Aln refine(const Ctx& C, Aln A, int iters) {
  int n = (int)A.seqs.size();
  if (n < 3) return A;
  Rng rng(0x5DEECE66DULL + (uint64_t)n * 7919ULL);
  for (int it = 0; it < iters; ++it) {
    vector<int> g0, g1;
    for (int k = 0; k < n; ++k) {
      if (rng.next() >> 63)
        g1.push_back(k);
      else
        g0.push_back(k);
    }
    if (g0.empty() || g1.empty()) continue;
    Aln a0 = extract(A, g0), a1 = extract(A, g1);
    A = align_profiles(C, a0, a1);
  }
  return A;
}


// ---------------------------------------------------------------- fast mode (large N)
// Fractional common 2-mer distance between all pairs (float, N x N).
static vector<float> kmer_distances(const Ctx& C) {
  const int N = C.N;
  vector<vector<std::pair<uint16_t, uint16_t>>> prof(N);
  parallel_for(N, [&](size_t a, int) {
    const vector<uint8_t>& c = (*C.seqs)[a].code;
    vector<uint16_t> km;
    for (size_t r = 0; r + 1 < c.size(); ++r) km.push_back((uint16_t)(c[r] * 21 + c[r + 1]));
    std::sort(km.begin(), km.end());
    auto& pv = prof[a];
    for (size_t r = 0; r < km.size();) {
      size_t e = r;
      while (e < km.size() && km[e] == km[r]) ++e;
      pv.push_back({km[r], (uint16_t)std::min<size_t>(e - r, 65535)});
      r = e;
    }
  });
  vector<float> D((size_t)N * N, 0.f);
  parallel_for(N, [&](size_t a, int) {
    for (int b = (int)a + 1; b < N; ++b) {
      const auto& x = prof[a];
      const auto& y = prof[b];
      size_t i = 0, j = 0;
      long shared = 0;
      while (i < x.size() && j < y.size()) {
        if (x[i].first < y[j].first)
          ++i;
        else if (x[i].first > y[j].first)
          ++j;
        else {
          shared += std::min(x[i].second, y[j].second);
          ++i;
          ++j;
        }
      }
      int mn = std::min(C.len((int)a), C.len(b)) - 1;
      float d = mn > 0 ? 1.0f - (float)shared / (float)mn : 1.0f;
      if (d < 0) d = 0;
      D[(size_t)a * N + b] = d;
    }
  });
  for (int a = 0; a < N; ++a)
    for (int b = a + 1; b < N; ++b) D[(size_t)b * N + a] = D[(size_t)a * N + b];
  return D;
}

// UPGMA by the nearest-neighbour-chain algorithm, O(N^2).
static Tree upgma_nnchain(vector<float>& D, int N) {
  Tree t;
  t.left.assign(N - 1, 0);
  t.right.assign(N - 1, 0);
  vector<int> id(N), size(N, 1);
  vector<char> active(N, 1);
  for (int i = 0; i < N; ++i) id[i] = i;
  vector<int> chain;
  int remaining = N, step = 0;
  while (remaining > 1) {
    if (chain.empty())
      for (int i = 0; i < N; ++i)
        if (active[i]) {
          chain.push_back(i);
          break;
        }
    int a = chain.back();
    int prev = chain.size() >= 2 ? chain[chain.size() - 2] : -1;
    float best = 3e38f;
    int b = -1;
    if (prev >= 0) {
      best = D[(size_t)a * N + prev];
      b = prev;
    }
    const float* row = D.data() + (size_t)a * N;
    for (int k = 0; k < N; ++k)
      if (active[k] && k != a && row[k] < best) {
        best = row[k];
        b = k;
      }
    if (b == prev) {
      chain.pop_back();
      chain.pop_back();
      int lo = std::min(a, b), hi = std::max(a, b);
      t.left[step] = id[lo];
      t.right[step] = id[hi];
      float sa = (float)size[lo], sb = (float)size[hi];
      for (int k = 0; k < N; ++k) {
        if (!active[k] || k == lo || k == hi) continue;
        float d = (sa * D[(size_t)lo * N + k] + sb * D[(size_t)hi * N + k]) / (sa + sb);
        D[(size_t)lo * N + k] = D[(size_t)k * N + lo] = d;
      }
      size[lo] += size[hi];
      active[hi] = 0;
      id[lo] = N + step;
      ++step;
      --remaining;
    } else {
      chain.push_back(b);
    }
  }
  return t;
}

// Greedy column-coverage choice of up to r representative members of A.
static vector<int> pick_reps(const Aln& A, int r) {
  int n = (int)A.seqs.size();
  vector<int> cand;
  int stride = std::max(1, n / 64);
  for (int k = 0; k < n; k += stride) cand.push_back(k);
  vector<char> covered(A.ncols, 0), used(n, 0);
  vector<int> reps;
  for (int t = 0; t < r && t < (int)cand.size(); ++t) {
    int best = -1, bestgain = -1;
    for (int k : cand) {
      if (used[k]) continue;
      int gain = 0;
      for (int c : A.col[k]) gain += !covered[c];
      if (gain > bestgain) {
        bestgain = gain;
        best = k;
      }
    }
    if (best < 0) break;
    used[best] = 1;
    reps.push_back(best);
    for (int c : A.col[best]) covered[c] = 1;
  }
  return reps;
}

static Aln align_profiles_sampled(const Ctx& C, const Model& md, const Aln& A, const Aln& B,
                                  int r, vector<FBWork>& works) {
  vector<int> ra = pick_reps(A, r), rb = pick_reps(B, r);
  vector<std::pair<int, int>> jobs;
  for (int x : ra)
    for (int y : rb) jobs.push_back({x, y});
  vector<Sparse> res(jobs.size());
  parallel_for(jobs.size(), [&](size_t k, int t) {
    int a = A.seqs[jobs[k].first], b = B.seqs[jobs[k].second];
    FBWork& w = works[t];
    pair_posterior(md, (*C.seqs)[a].code.data(), C.len(a), (*C.seqs)[b].code.data(), C.len(b), w);
    res[k] = sparsify(w.post, C.len(a), C.len(b), (float)opt.cutoff);
  });
  const int na = A.ncols, nb = B.ncols;
  vector<float> S((size_t)na * nb, 0.f);
  for (size_t k = 0; k < jobs.size(); ++k) {
    const vector<int>& ca = A.col[jobs[k].first];
    const vector<int>& cb = B.col[jobs[k].second];
    const Sparse& M = res[k];
    for (int i = 0; i < M.n; ++i) {
      float* srow = S.data() + (size_t)ca[i] * nb;
      for (int q = M.rowptr[i]; q < M.rowptr[i + 1]; ++q) srow[cb[M.col[q]]] += M.val[q];
    }
  }
  return merge_with_scores(A, B, S);
}

// Guide tree from an embedding: each sequence is described by its expected-
// accuracy distances to m anchor sequences chosen by farthest-point sampling
// on k-mer distance; UPGMA on Euclidean distances between these vectors.
static Tree anchor_tree(Ctx& C, const Model& md) {
  const int N = C.N;
  vector<float> K = kmer_distances(C);
  int m = std::min(N, N <= 5000 ? 32 : 16);
  vector<int> anchors;
  vector<float> mind(N, 3e38f);
  int first = 0;
  for (int i = 1; i < N; ++i)
    if (C.len(i) > C.len(first)) first = i;
  anchors.push_back(first);
  while ((int)anchors.size() < m) {
    int last = anchors.back();
    for (int i = 0; i < N; ++i) mind[i] = std::min(mind[i], K[(size_t)last * N + i]);
    for (int a : anchors) mind[a] = -1;
    int best = -1;
    for (int i = 0; i < N; ++i)
      if (best < 0 || mind[i] > mind[best]) best = i;
    if (best < 0 || mind[best] < 0) break;
    anchors.push_back(best);
  }
  m = (int)anchors.size();
  vector<float> V((size_t)N * m, 0.f);
  vector<FBWork> works(std::max(1, opt.threads));
  parallel_for((size_t)N * m, [&](size_t job, int t) {
    int i = (int)(job / m), k = (int)(job % m);
    int a = anchors[k];
    if (a == i) return;
    FBWork& w = works[t];
    int n = C.len(i), l = C.len(a);
    pair_posterior(md, (*C.seqs)[i].code.data(), n, (*C.seqs)[a].code.data(), l, w);
    int mn = std::min(n, l);
    V[job] = (float)(mn > 0 ? 1.0 - mea_score_dense(w.post, n, l) / mn : 1.0);
  });
  works.clear();
  // reuse K storage for embedding distances; add a small k-mer term to break ties
  parallel_for(N, [&](size_t i, int) {
    for (int j = 0; j < N; ++j) {
      if (j == (int)i) continue;
      double acc = 0;
      for (int k = 0; k < m; ++k) {
        double d = V[i * m + k] - V[(size_t)j * m + k];
        acc += d * d;
      }
      float e = (float)sqrt(acc / m);
      K[i * N + j] = e + 0.01f * K[i * N + j];
    }
  });
  for (int i = 0; i < N; ++i)
    for (int j = i + 1; j < N; ++j) {
      float v = 0.5f * (K[(size_t)i * N + j] + K[(size_t)j * N + i]);
      K[(size_t)i * N + j] = K[(size_t)j * N + i] = v;
    }
  return upgma_nnchain(K, N);
}

static Aln fast_align(Ctx& C, const Model& md) {
  const int N = C.N;
  Tree tree;
  if (N <= 20000) {
    tree = anchor_tree(C, md);
  } else {
    // emergency path for huge inputs: add sequences one by one, longest first
    vector<int> ord(N);
    for (int i = 0; i < N; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int u, int v) { return C.len(u) > C.len(v); });
    int cur = ord[0];
    for (int k = 1; k < N; ++k) {
      tree.left.push_back(cur);
      tree.right.push_back(ord[k]);
      cur = N + k - 1;
    }
  }
  if (opt.verbose) fprintf(stderr, "fast tree done\n");
  vector<FBWork> works(std::max(1, opt.threads));
  vector<Aln> nodes(2 * N - 1);
  for (int s = 0; s < N; ++s) nodes[s] = single(C, s);
  for (int k = 0; k < N - 1; ++k) {
    nodes[N + k] = align_profiles_sampled(C, md, nodes[tree.left[k]], nodes[tree.right[k]],
                                          opt.reps, works);
    nodes[tree.left[k]] = Aln();
    nodes[tree.right[k]] = Aln();
  }
  return std::move(nodes[2 * N - 2]);
}

// ---------------------------------------------------------------- output
static void write_alignment(const char* path, const vector<Seq>& seqs, const Aln& A) {
  FILE* f = fopen(path, "wb");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", path);
    exit(1);
  }
  vector<int> pos(seqs.size(), -1);
  for (size_t k = 0; k < A.seqs.size(); ++k) pos[A.seqs[k]] = (int)k;
  string row;
  for (size_t s = 0; s < seqs.size(); ++s) {
    row.assign(A.ncols, '-');
    int k = pos[s];
    for (size_t r = 0; r < seqs[s].res.size(); ++r) row[A.col[k][r]] = seqs[s].res[r];
    fprintf(f, ">%s\n%s\n", seqs[s].header.c_str(), row.c_str());
  }
  fclose(f);
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr,
            "usage: %s in.fasta out.afa [threads] [--cons N] [--refine N] [--temp X] "
            "[--gapscale X] [--extscale X] [--cutoff X] [-v]\n",
            argv[0]);
    return 2;
  }
  const char* in = argv[1];
  const char* out = argv[2];
  g_raw = default_params();
  int ai = 3;
  if (argc > 3 && argv[3][0] != '-') {
    opt.threads = std::max(1, atoi(argv[3]));
    ai = 4;
  }
  for (; ai < argc; ++ai) {
    string a = argv[ai];
    auto nextv = [&]() -> const char* { return ai + 1 < argc ? argv[++ai] : "0"; };
    if (a == "--cons")
      opt.consistency = atoi(nextv());
    else if (a == "--refine")
      opt.refine = atoi(nextv());
    else if (a == "--temp")
      opt.temp = atof(nextv());
    else if (a == "--gapscale")
      opt.gap_scale = atof(nextv());
    else if (a == "--extscale")
      opt.ext_scale = atof(nextv());
    else if (a == "--cutoff")
      opt.cutoff = atof(nextv());
    else if (a == "--params") {
      const char* pf = nextv();
      if (!load_params(pf, g_raw)) {
        fprintf(stderr, "cannot read params %s\n", pf);
        return 2;
      }
    } else if (a == "--fast")
      opt.force_fast = 1;
    else if (a == "--ens") {
      opt.ens_temp = atof(nextv());
      opt.ens_ext = atof(nextv());
      opt.ens_gap = atof(nextv());
    } else if (a == "--kmertree")
      opt.kmer_tree = 1;
    else if (a == "--weights")
      opt.weights = 1;
    else if (a == "--noweights")
      opt.weights = 0;
    else if (a == "--consweights")
      opt.cons_weights = 1;
    else if (a == "--nnchain")
      opt.nnchain = 1;
    else if (a == "--reps")
      opt.reps = std::max(1, atoi(nextv()));
    else if (a == "-v")
      opt.verbose = 1;
  }
  vector<Seq> seqs = read_fasta(in);
  const int N = (int)seqs.size();
  if (N == 0) {
    FILE* f = fopen(out, "wb");
    if (f) fclose(f);
    return 0;
  }
  Ctx C;
  C.N = N;
  C.seqs = &seqs;
  C.weight.assign(N, 1.0);
  if (N == 1) {
    write_alignment(out, seqs, single(C, 0));
    return 0;
  }
  Model md = make_model();
  double cells = 0;
  {
    double sumL = 0, sumL2 = 0;
    for (int a = 0; a < N; ++a) {
      sumL += C.len(a);
      sumL2 += (double)C.len(a) * C.len(a);
    }
    cells = (sumL * sumL - sumL2) / 2;
  }
  double sumLen = 0;
  for (int a = 0; a < N; ++a) sumLen += C.len(a);
  double memproxy = (double)N * sumLen;
  if (opt.force_fast || N > opt.max_full_n || cells > opt.max_full_cells ||
      memproxy > opt.max_full_mem) {
    if (opt.verbose) fprintf(stderr, "fast mode (N=%d cells=%.3g)\n", N, cells);
    Aln A = fast_align(C, md);
    write_alignment(out, seqs, A);
    return 0;
  }
  vector<std::pair<int, int>> pairs;
  for (int a = 0; a < N; ++a)
    for (int b = a + 1; b < N; ++b) pairs.push_back({a, b});
  // order pairs by cost (largest first) for load balance; results stored by index
  vector<size_t> order(pairs.size());
  for (size_t k = 0; k < order.size(); ++k) order[k] = k;
  std::stable_sort(order.begin(), order.end(), [&](size_t u, size_t v) {
    long cu = (long)C.len(pairs[u].first) * C.len(pairs[u].second);
    long cv = (long)C.len(pairs[v].first) * C.len(pairs[v].second);
    return cu > cv;
  });
  C.P.assign((size_t)N * N, Sparse());
  vector<double> D((size_t)N * N, 0.0);
  int T = std::max(1, opt.threads);
  vector<FBWork> works(T), works2(opt.ens_temp > 0 ? T : 0);
  Model md2 = md;
  if (opt.ens_temp > 0) {
    Options keep = opt;
    opt.temp = opt.ens_temp;
    opt.ext_scale = opt.ens_ext;
    opt.gap_scale = opt.ens_gap;
    md2 = make_model();
    opt = keep;
  }
  // cap concurrency so that dense per-thread posterior buffers stay < ~4 GB
  int saved_threads = opt.threads;
  {
    double maxnm = 1;
    for (auto& pr : pairs) maxnm = std::max(maxnm, (double)C.len(pr.first) * C.len(pr.second));
    int cap = (int)std::max(1.0, 4.0e9 / (maxnm * 4.0 * 2.0));
    opt.threads = std::max(1, std::min(opt.threads, cap));
  }
  parallel_for(order.size(), [&](size_t oi, int t) {
    size_t k = order[oi];
    int a = pairs[k].first, b = pairs[k].second;
    int n = C.len(a), m = C.len(b);
    FBWork& w = works[t];
    pair_posterior(md, seqs[a].code.data(), n, seqs[b].code.data(), m, w);
    if (opt.ens_temp > 0) {
      FBWork& w2 = works2[t];
      pair_posterior(md2, seqs[a].code.data(), n, seqs[b].code.data(), m, w2);
      for (size_t q = 0; q < w.post.size(); ++q) w.post[q] = 0.5f * (w.post[q] + w2.post[q]);
    }
    double ea = 0;
    int mn = std::min(n, m);
    if (mn > 0) ea = mea_score_dense(w.post, n, m) / mn;
    D[(size_t)a * N + b] = D[(size_t)b * N + a] = 1.0 - ea;
    C.P[(size_t)a * N + b] = sparsify(w.post, n, m, (float)opt.cutoff);
  });
  opt.threads = saved_threads;
  works.clear();
  works.shrink_to_fit();
  works2.clear();
  works2.shrink_to_fit();
  for (auto& pr : pairs) C.P[(size_t)pr.second * N + pr.first] = transpose(C.get(pr.first, pr.second));
  auto nnz_report = [&](const char* tag) {
    if (!opt.verbose) return;
    double nz = 0, rows = 0;
    for (auto& pr : pairs) {
      nz += C.get(pr.first, pr.second).col.size();
      rows += C.len(pr.first);
    }
    fprintf(stderr, "%s: mean nnz/row %.2f\n", tag, nz / std::max(1.0, rows));
  };
  nnz_report("posteriors");
  Tree tree;
  if (opt.kmer_tree) {
    vector<float> KD = kmer_distances(C);
    tree = upgma_nnchain(KD, N);
  } else if (opt.nnchain) {
    vector<float> FD(D.begin(), D.end());
    tree = upgma_nnchain(FD, N);
  } else
    tree = upgma(D, N);
  if (opt.weights) C.weight = tree_weights(tree, N);
  double Lavg = 0;
  for (int a = 0; a < N; ++a) Lavg += C.len(a);
  Lavg = std::max(1.0, Lavg / N);
  vector<int> Z;
  {
    double per_z = (double)pairs.size() * Lavg * 64.0;
    long K = (long)(opt.cons_budget / per_z);
    vector<int> lo = leaf_order(tree, N);
    if (K >= N - 2 || N <= 3) {
      for (int z = 0; z < N; ++z) Z.push_back(z);
    } else {
      K = std::max(K, 4L);
      for (long k = 0; k < K; ++k) Z.push_back(lo[(size_t)((k * N + N / 2) / K)]);
      std::sort(Z.begin(), Z.end());
      Z.erase(std::unique(Z.begin(), Z.end()), Z.end());
    }
    if (opt.verbose) fprintf(stderr, "consistency uses %zu intermediate sequences\n", Z.size());
  }
  for (int r = 0; r < opt.consistency && N > 2; ++r) {
    consistency_round(C, pairs, Z);
    nnz_report("consistency");
  }
  if (opt.verbose) fprintf(stderr, "consistency done\n");
  vector<Aln> nodes(2 * N - 1);
  for (int s = 0; s < N; ++s) nodes[s] = single(C, s);
  for (int k = 0; k < N - 1; ++k) {
    nodes[N + k] = align_profiles(C, nodes[tree.left[k]], nodes[tree.right[k]]);
    nodes[tree.left[k]] = Aln();
    nodes[tree.right[k]] = Aln();
  }
  Aln A = std::move(nodes[2 * N - 2]);
  if (opt.verbose) fprintf(stderr, "progressive done\n");
  {
    double per_iter = (double)N * N / 4.0 * Lavg * 8.0 + 1.0;
    long iters = std::min((long)opt.refine, (long)(opt.refine_budget / per_iter));
    if (opt.verbose) fprintf(stderr, "refinement iterations %ld\n", iters);
    A = refine(C, std::move(A), (int)iters);
  }
  write_alignment(out, seqs, A);
  return 0;
}
