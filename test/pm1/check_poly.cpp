// External oracle for the polynomial P-1 stage 2 (src/Stage2Poly.cpp, src/Pm1Poly.h), GMP only; not linked into prpll.
//
//   check_poly acc p B1 B2 D F x.bin acc.bin     acc.bin == the product over the plan's points k of R_k mod 2^p-1, where R_k is taken
//                                                from its meaning and not from the convolution:
//                                                  R_k = x^rhs(k) * prod over u in (0, D) coprime to D of (x^(kD) - x^u) / x^lhs(k)
//                                                (GMP has the inverse that prpll avoids), and every prime of (B1, B2] is kD - u for a
//                                                point k of the plan and such a u
//   check_poly identity p D k0 P seed            the convolution's own formula against that meaning, on a random x:  the symmetric
//                                                coefficients c_t built as prpll builds them (the product of the palindromic
//                                                quadratics, then the scaling), the chirp w_i, and R_k = sum c_t w_(t+k) on a ring of
//                                                F = P + 2m slots, for the P points from k0
//   check_poly plan B1 B2 D F                    the plan's numbers
// (check_stage2 random / stage1 make x.bin, check_stage2 factors tests an accumulator against known factors.)
// Exit status 0 when every check passed.

#include "Pm1Poly.h"
#include "Pm1.h"

#include <gmp.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace std;

static void mersenne(mpz_t N, u64 p) { mpz_set_ui(N, 0); mpz_setbit(N, p); mpz_sub_ui(N, N, 1); }

static void readWords(mpz_t z, const char* name, u64 p) {
  size_t const n = (p - 1) / 32 + 1;
  vector<u32> w(n);
  FILE* f = fopen(name, "rb");
  if (!f || fread(w.data(), 4, n, f) != n) { fprintf(stderr, "can't read %s\n", name); exit(2); }
  fclose(f);
  mpz_import(z, n, -1, 4, 0, 0, w.data());
}

// r mod N for N = 2^p - 1 (a product of two residues, at most 2p bits):  fold the bits above p down, twice, instead of a division
static void modMersenne(mpz_t r, const mpz_t N) {
  mp_bitcnt_t const p = mpz_sizeinbase(N, 2);
  mpz_t hi;
  mpz_init(hi);
  for (int i = 0; i < 2; ++i) {
    mpz_tdiv_q_2exp(hi, r, p);
    mpz_tdiv_r_2exp(r, r, p);
    mpz_add(r, r, hi);
  }
  if (mpz_cmp(r, N) >= 0) { mpz_sub(r, r, N); }
  mpz_clear(hi);
}

// r = b^e mod N, e a 64-bit exponent
static void powU64(mpz_t r, const mpz_t b, u64 e, const mpz_t N) {
  mpz_t z;
  mpz_init(z);
  mpz_import(z, 1, -1, 8, 0, 0, &e);
  mpz_powm(r, b, z, N);
  mpz_clear(z);
}

struct Mpz {
  mpz_t v;
  Mpz() { mpz_init(v); }
  Mpz(const Mpz& o) { mpz_init_set(v, o.v); }
  Mpz& operator=(const Mpz& o) { mpz_set(v, o.v); return *this; }
  ~Mpz() { mpz_clear(v); }
};

// R_k x^lhs from its meaning:  x^rhs * prod (x^(kD) - x^u), with xu[j] = x^u for the n values u, a = x^(kD) and rhsPow = x^rhs.  (The
// caller keeps a and rhsPow by multiplications from point to point and collects the lhs exponents:  one modular inverse at the end
// instead of three exponentiations and an inverse per point, which at 2M bits took most of the oracle's time.)
static void pointByMeaning(mpz_t r, const mpz_t a, const mpz_t rhsPow, const vector<Mpz>& xu, const mpz_t N) {
  mpz_t t;
  mpz_init(t);
  mpz_set_ui(r, 1);
  for (const Mpz& b : xu) {
    mpz_sub(t, a, b.v);
    if (mpz_sgn(t) < 0) { mpz_add(t, t, N); }
    mpz_mul(r, r, t);
    modMersenne(r, N);
  }
  mpz_mul(r, r, rhsPow);
  modMersenne(r, N);
  mpz_clear(t);
}

static vector<Mpz> rootPowers(const mpz_t x, u32 D, const mpz_t N) {
  vector<Mpz> xu;
  mpz_t t;
  mpz_init_set_ui(t, 1);
  for (u32 u = 1; u < D; ++u) {
    mpz_mul(t, t, x);
    modMersenne(t, N);
    if (gcd(u, D) == 1) { xu.emplace_back(); mpz_set(xu.back().v, t); }
  }
  mpz_clear(t);
  return xu;
}

static int accMode(int argc, char** argv) {
  if (argc != 9) { fprintf(stderr, "check_poly acc p B1 B2 D F x.bin acc.bin\n"); return 2; }
  u64 const p = strtoull(argv[2], nullptr, 10), B1 = strtoull(argv[3], nullptr, 10), B2 = strtoull(argv[4], nullptr, 10);
  u32 const D = u32(strtoul(argv[5], nullptr, 10)), F = u32(strtoul(argv[6], nullptr, 10));
  pm1::PolyPlan const plan = pm1::planPoly(B1, B2, D, F);
  mpz_t N, x, acc, want, r;
  mpz_inits(N, x, acc, want, r, nullptr);
  mersenne(N, p);
  readWords(x, argv[7], p);
  readWords(acc, argv[8], p);
  mpz_mod(acc, acc, N);

  // Every prime of (B1, B2] is covered by a point of the plan
  u64 nPrimes = 0, nBad = 0;
  pm1::forEachPrime(B1 + 1, B2, [&](u64 q) {
    ++nPrimes;
    u64 const k = (q + D - 1) / D;      // q in ((k - 1) D, k D)
    u64 const u = k * D - q;
    if (!(k >= plan.kBegin && k < plan.kEnd && u > 0 && u < D && gcd(u, u64(D)) == 1)) { ++nBad; }
  });

  vector<Mpz> const xu = rootPowers(x, D, N);
  if (xu.size() != 2 * plan.m) { printf("FAIL: phi(D) = %zu, the plan has m = %u\n", xu.size(), plan.m); return 1; }
  // acc * x^(sum of the lhs exponents) == prod_k (R_k x^lhs_k):  no modular inverse
  mpz_t lhs, e;
  mpz_inits(lhs, e, nullptr);
  mpz_set_ui(want, 1);
  // a = x^(kD), rhsPow = x^rhs(k) = x^((D/2) (m^2 + k^2 - k)):  rhs(k + 1) - rhs(k) = D k, so rhsPow *= y, y = x^(D k) = a, then a *= x^D
  mpz_t a, rhsPow, xD;
  mpz_inits(a, rhsPow, xD, nullptr);
  powU64(a, x, plan.kBegin * D, N);
  powU64(rhsPow, x, pm1::polyRhsExp(D, plan.m, plan.kBegin), N);
  powU64(xD, x, D, N);
  for (u64 k = plan.kBegin; k < plan.kEnd; ++k) {
    pointByMeaning(r, a, rhsPow, xu, N);
    mpz_mul(want, want, r);
    modMersenne(want, N);
    mpz_mul(rhsPow, rhsPow, a);
    modMersenne(rhsPow, N);
    mpz_mul(a, a, xD);
    modMersenne(a, N);
    u64 const l = pm1::polyLhsExp(D, plan.m, k);
    mpz_import(e, 1, -1, 8, 0, 0, &l);
    mpz_add(lhs, lhs, e);
  }
  mpz_powm(r, x, lhs, N);
  mpz_mul(acc, acc, r);
  modMersenne(acc, N);
  bool const same = mpz_cmp(want, acc) == 0;
  mpz_clears(lhs, e, a, rhsPow, xD, nullptr);
  printf("%s acc p=%" PRIu64 " B1=%" PRIu64 " B2=%" PRIu64 " D=%u F=%u (m=%u P=%u): %" PRIu64 " primes, %" PRIu64 " points, %" PRIu64
         " windows%s%s\n", same && !nBad ? "OK" : "FAIL", p, B1, B2, D, F, plan.m, plan.P, nPrimes, plan.nPoints(), plan.nWindows(),
         same ? "" : ", acc differs from the product of the points", nBad ? ", primes not covered" : "");
  return same && !nBad ? 0 : 1;
}

static int identityMode(int argc, char** argv) {
  if (argc != 7) { fprintf(stderr, "check_poly identity p D k0 P seed\n"); return 2; }
  u64 const p = strtoull(argv[2], nullptr, 10);
  u32 const D = u32(strtoul(argv[3], nullptr, 10));
  u64 const k0 = strtoull(argv[4], nullptr, 10);
  u32 const P = u32(strtoul(argv[5], nullptr, 10));
  u32 const m = pm1::polyM(D), F = P + 2 * m;
  mpz_t N, x, y, sigma, t, s;
  mpz_inits(N, x, y, sigma, t, s, nullptr);
  mersenne(N, p);
  gmp_randstate_t rs;
  gmp_randinit_default(rs);
  gmp_randseed_ui(rs, strtoul(argv[6], nullptr, 10));
  mpz_urandomm(x, rs, N);
  powU64(y, x, D / 2, N);
  powU64(sigma, x, D, N);

  // p_t, t = 0..m (p_(-t) = p_t):  the product of the m factors sigma (X + 1/X) - y (x^u + x^(D-u))
  vector<Mpz> pt(1);
  mpz_set_ui(pt[0].v, 1);
  for (u32 u = 1; u < D / 2; ++u) {
    if (gcd(u, D) != 1) { continue; }
    powU64(s, x, u, N);
    powU64(t, x, D - u, N);
    mpz_add(s, s, t);
    mpz_mul(s, s, y);
    mpz_mod(s, s, N);                       // y (x^u + x^(D-u))
    size_t const d = pt.size() - 1;         // the degree so far
    vector<Mpz> next(d + 2);
    auto const at = [&](long i) -> const mpz_t& { return pt[size_t(labs(i))].v; };
    for (size_t j = 0; j <= d + 1; ++j) {
      // next_j = sigma (p_(j-1) + p_(j+1)) - s p_j, with p_i = 0 beyond the degree
      mpz_set_ui(t, 0);
      if (long(j) - 1 >= -long(d) && j - 1 + 1 <= d + 1 && labs(long(j) - 1) <= long(d)) { mpz_add(t, t, at(long(j) - 1)); }
      if (j + 1 <= d) { mpz_add(t, t, at(long(j) + 1)); }
      mpz_mul(t, t, sigma);
      if (j <= d) { mpz_submul(t, s, pt[j].v); }
      mpz_mod(next[j].v, t, N);
    }
    pt = next;
  }
  if (pt.size() != m + 1) { printf("FAIL: degree %zu, m = %u\n", pt.size() - 1, m); return 1; }
  vector<Mpz> c(m + 1);
  for (u32 i = 0; i <= m; ++i) {
    powU64(t, x, pm1::polyScaleExp(D, m, i), N);
    mpz_mul(c[i].v, pt[i].v, t);
    mpz_mod(c[i].v, c[i].v, N);
  }
  // The ring:  w_i at slot i mod F for the F values i of [k0 - m, k0 + P + m)
  vector<Mpz> ring(F);
  for (i64 i = i64(k0) - m; i < i64(k0) + P + m; ++i) { powU64(ring[size_t(((i % F) + F) % F)].v, x, pm1::polyChirpExp(D, i), N); }
  vector<Mpz> const xu = rootPowers(x, D, N);
  int bad = 0;
  for (u64 k = k0; k < k0 + P; ++k) {
    mpz_set_ui(s, 0);
    for (long tt = -long(m); tt <= long(m); ++tt) {
      mpz_addmul(s, c[size_t(labs(tt))].v, ring[size_t(((i64(k) + tt) % F + F) % F)].v);
    }
    mpz_mod(s, s, N);
    mpz_t a, rhsPow;
    mpz_inits(a, rhsPow, nullptr);
    powU64(a, x, k * D, N);
    powU64(rhsPow, x, pm1::polyRhsExp(D, m, k), N);
    pointByMeaning(t, a, rhsPow, xu, N);        // R_k x^lhs
    powU64(a, x, pm1::polyLhsExp(D, m, k), N);
    mpz_mul(s, s, a);
    mpz_mod(s, s, N);
    mpz_clears(a, rhsPow, nullptr);
    bad += mpz_cmp(s, t) != 0;
  }
  printf("%s identity p=%" PRIu64 " D=%u m=%u k0=%" PRIu64 " P=%u F=%u%s\n", bad ? "FAIL" : "OK", p, D, m, k0, P, F,
         bad ? ": points differ" : "");
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "check_poly acc|identity|plan ...\n"); return 2; }
  string const mode = argv[1];
  if (mode == "acc") { return accMode(argc, argv); }
  if (mode == "identity") { return identityMode(argc, argv); }
  if (mode == "plan" && argc == 6) {
    pm1::PolyPlan const plan = pm1::planPoly(strtoull(argv[2], nullptr, 10), strtoull(argv[3], nullptr, 10), u32(strtoul(argv[4], nullptr, 10)),
                                             u32(strtoul(argv[5], nullptr, 10)));
    printf("D=%u m=%u F=%u P=%u k %" PRIu64 "..%" PRIu64 " points %" PRIu64 " windows %" PRIu64 " slots %u multiplications %" PRIu64 "\n",
           plan.D, plan.m, plan.F, plan.P, plan.kBegin, plan.kEnd - 1, plan.nPoints(), plan.nWindows(), plan.nSlots(), plan.nMul());
    return 0;
  }
  fprintf(stderr, "check_poly acc|identity|plan ...\n");
  return 2;
}
