// Copyright (C) Mihai Preda and George Woltman

#pragma once

// P-1 helpers that need no bignum library:  a prime sieve, the exponent of P-1 stage 1, and the files by which a stage 1
// result is handed to mprime (a Prime95 P-1 savefile and a "Pminus1=" line in mprime's worktodo.add) or to Mlucas (an Mlucas
// savefile and the same line in its worktodo.txt).

#include "common.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace pm1 {

// The odd primes below 64, and for each prime q the masks of its odd multiples in the sieve's 64-bit words:  bit b of word r stands
// for the odd number 2 (64 r + b) + 1, a multiple of q exactly when 64 r + b = (q - 1) / 2 (mod q), which repeats every q words.
// Built at compile time.
inline constexpr std::array<u32, 17> SIEVE_SMALL_PRIMES{3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61};
inline constexpr auto SIEVE_SMALL_MASKS = [] {
  std::array<std::array<u64, 64>, SIEVE_SMALL_PRIMES.size()> masks{};
  for (size_t i = 0; i < SIEVE_SMALL_PRIMES.size(); ++i) {
    u32 const q = SIEVE_SMALL_PRIMES[i];
    for (u32 r = 0; r < q; ++r) {
      for (u32 b = 0; b < 64; ++b) {
        if ((64 * r + b) % q == (q - 1) / 2) { masks[i][r] |= u64(1) << b; }
      }
    }
  }
  return masks;
}();

// Calls fn(q) for every prime q in [lo, hi], in increasing order.  A segmented sieve of the odd numbers, one bit each:  memory is
// about sqrt(hi) / ln(sqrt(hi)) sieving primes plus one segment of 32 KB (kept in the cache), however large hi is.  The primes below
// 64 are sieved a word at a time (SIEVE_SMALL_MASKS), the others a bit at a time from their square on, and the primes are read out
// of each word with std::countr_zero.
template<typename Fn>
void forEachPrime(u64 lo, u64 hi, Fn&& fn) {
  if (hi < 2 || hi < lo) { return; }
  if (lo < 2) { lo = 2; }
  if (lo == 2) { fn(u64(2)); }
  if (hi < 3) { return; }

  u64 root = u64(std::sqrt(double(hi)));
  while (root * root > hi) { --root; }
  while ((root + 1) * (root + 1) <= hi) { ++root; }

  // Bit g stands for the odd number 2g + 1; the odd numbers in [lo, hi] are g in [gLo, gHi]
  u64 const gLo = std::max<u64>(lo, 3) / 2, gHi = (hi - 1) / 2;

  constexpr u64 WORDS = 4096;                           // per segment (32 KB)
  constexpr u64 BITS = 64 * WORDS;
  u64 const w0 = gLo / 64;                               // the first word

  // The odd primes from 64 up to sqrt(hi), each with the bit of its next odd multiple to mark:  from its square on, and at least
  // from the first word
  struct Big { u32 q; u64 next; };
  vector<Big> big;
  {
    vector<bool> composite(root + 1);
    for (u64 i = 3; i <= root; i += 2) {
      if (composite[i]) { continue; }
      for (u64 j = i * i; j <= root; j += 2 * i) { composite[j] = true; }
      if (i < 64) { continue; }
      u64 const start = 2 * (64 * w0) + 1;
      u64 m = std::max(i * i, (start + i - 1) / i * i);
      if (m % 2 == 0) { m += i; }
      big.push_back({u32(i), (m - 1) / 2});
    }
  }

  std::array<u32, SIEVE_SMALL_PRIMES.size()> r{};        // word mod q of each small prime
  for (size_t i = 0; i < r.size(); ++i) { r[i] = u32(w0 % SIEVE_SMALL_PRIMES[i]); }

  vector<u64> composite(WORDS);
  for (u64 gBase = 64 * w0; gBase <= gHi; gBase += BITS) {
    u64 const nWords = std::min(WORDS, (gHi - gBase) / 64 + 1);
    for (u64 w = 0; w < nWords; ++w) {
      u64 c = 0;
      for (size_t i = 0; i < r.size(); ++i) {
        c |= SIEVE_SMALL_MASKS[i][r[i]];
        if (++r[i] == SIEVE_SMALL_PRIMES[i]) { r[i] = 0; }
      }
      composite[w] = c;
    }
    // The small primes themselves are marked by their masks:  unmark them
    for (u32 q : SIEVE_SMALL_PRIMES) {
      if (u64 const g = (q - 1) / 2; g >= gBase && g < gBase + 64 * nWords) { composite[(g - gBase) / 64] &= ~(u64(1) << ((g - gBase) % 64)); }
    }
    u64 const end = 64 * nWords;
    for (Big& b : big) {
      u64 j = b.next - gBase;
      for (; j < end; j += b.q) { composite[j / 64] |= u64(1) << (j % 64); }
      b.next = gBase + j;
    }
    for (u64 w = 0; w < nWords; ++w) {
      u64 primes = ~composite[w];
      u64 const g0 = gBase + 64 * w;
      if (g0 < gLo) { primes &= ~u64(0) << (gLo - g0); }               // only in the first word:  gLo - g0 < 64
      if (gHi - g0 < 63) { primes &= ~u64(0) >> (63 - (gHi - g0)); }   // the last word
      for (; primes; primes &= primes - 1) { fn(2 * (g0 + u64(std::countr_zero(primes))) + 1); }
    }
  }
}

// The exponent of stage 1:  E = 2p * the product, over the primes q <= B1, of the largest power of q that is <= B1 (the same
// definition as Prime95's calc_exp, which includes 2p because the factors of 2^p-1 are 1 mod 2p).  Little-endian 32-bit words,
// no leading zero word.  Built with a balanced product tree, so it takes seconds even for B1 in the hundreds of millions.
vector<u32> stage1Exponent(u64 p, u64 B1);

// stage1Exponent(p, B1), kept in <dir>/B1-<B1>.exp so that a restart does not compute it again (seconds at B1 = 10M, about a
// minute at 50M).  A missing or damaged file is recomputed and written again.
vector<u32> stage1ExponentCached(const fs::path& dir, u64 p, u64 B1);

// Whether a stage 1 GCD of x (the stage 1 residue of B1) already found no factor:  <dir>/B1-<B1>.gcd1 names x by its res64 and CRC.
// stage1GcdMarkNone writes that file after such a GCD, so that a restart (e.g. to run stage 2, or to hand it to mprime) does not run
// the GCD again (minutes at 100M+ bits).  A write that fails only costs the GCD again.
bool stage1GcdFoundNone(const fs::path& dir, u64 p, u64 B1, const vector<u32>& x);
void stage1GcdMarkNone(const fs::path& dir, u64 p, u64 B1, const vector<u32>& x);

u64 bitLength(const vector<u32>& words);
bool testBit(const vector<u32>& words, u64 i);

// acc += the number formed by bits [lo, lo + len) of words.  acc is little-endian 32-bit words and grows as needed.
void addBits(vector<u32>& acc, const vector<u32>& words, u64 lo, u32 len);

// acc >> shift, which must fit in 64 bits.
u64 shiftRight64(const vector<u32>& acc, u32 shift);

// The decimal digits of a number given as little-endian 32-bit words (by repeated division by 10^9: quadratic, meant for factors).
string toDecimal(const vector<u32>& words);

// Whether the number in words (little-endian 32-bit words) is 1.
bool isOne(const vector<u32>& words);

// For a factor found by the GCD:  0 if it is certainly composite, 1 if it is prime or a strong probable prime to the bases 3 .. 53
// (Miller-Rabin; base 2 tells nothing for a divisor of 2^p - 1, where 2^p = 1), -1 if it has more than 126 bits (not tested).
int isProbablePrime(const vector<u32>& words);

// Whether the number in words divides 2^p - 1, i.e. 2^p == 1 (mod words): 1 if it does, 0 if not, -1 if it has more than 2^17 bits (not
// checked).  A factor from the GCD must divide 2^p - 1; this catches a wrong GCD with about log2(p) modular squarings.
int dividesMersenne(const vector<u32>& words, u64 p);

// The factor that a P-1 GCD of stage `stage` found, as a decimal string (empty when the GCD is 1), with its log line.  The gcd can be
// composite:  it is reported whole, as Prime95 does.  Anything that does not divide 2^p - 1 is a GPU error in the GCD:  it is logged
// and not reported (throws).
vector<string> gcdFactor(const vector<u32>& g, int stage, u64 p);

// Prime95 file name of the P-1 savefile of exponent p (commonc.c, tempFileName):  "m<p>" from 80,000,000 up, an encoded name below.
string mprimeSaveName(u64 p);

// Writes <dir>/<mprimeSaveName(p)> as a Prime95 P-1 savefile (version 8) in the state "P-1 done" with B_done = C_done = B1, holding
// x, the stage 1 residue of 2^p-1 as little-endian 32-bit words.  Written to a ".new" file and renamed.
void writeMprimeStage1(const fs::path& dir, u64 p, u64 B1, const vector<u32>& x);

// "Pminus1=[AID,]1,2,p,-1,B1,B2\n"
string mprimePminus1Line(const string& AID, u64 p, u64 B1, u64 B2);

// Appends a line to <dir>/worktodo.add in one write.
void appendMprimeWork(const fs::path& dir, const string& line);

// ---- Hand-off to Mlucas (v21; Mlucas.c read_ppm1_savefiles / write_ppm1_savefiles) ----
// Mlucas resets B1 < 10000 to 10000 (pm1.c pm1_check_bounds) and keeps B1 in 32 bits:  it would then not find the stage 1 product
// file of our B1, and would go on with stage 1 from our residue with its own product.
constexpr u64 MLUCAS_MIN_B1 = 10000;
constexpr u64 MLUCAS_MAX_B1 = 0xffffffffu;

// With both -mprimeDir and -mlucasDir, exponents up to this go to mprime:  Prime95's limit with AVX (gwnum.h MAX_PRIME_AVX), the
// lowest of its limits on any CPU with AVX (FMA3 922668300, AVX-512 1169000000; only SSE2 is lower, 595800000).
constexpr u64 MPRIME_MAX_EXPONENT = 920800000;

// Mlucas's savefile name for 2^p-1:  "p<p>" (its backup copy is "q<p>")
string mlucasSaveName(u64 p);

// The first of Mlucas's files for p in dir that a hand-off must not meet, or "":  p<p> and q<p> (a stage 1 savefile, perhaps of a
// running Mlucas), p<p>.s2 (a stage 2 savefile, which Mlucas would resume) and p<p>.stat (its log:  a "GCD" line in it makes Mlucas
// skip the stage 1 GCD).  A p<p>.s1_prod is only a cache of Mlucas's and is replaced.
string mlucasStaleFile(const fs::path& dir, u64 p);

// Writes <dir>/<mlucasSaveName(p)> as an Mlucas P-1 savefile of a finished stage 1, and <dir>/<mlucasSaveName(p)>.s1_prod as
// Mlucas's stage 1 product file holding E = stage1Exponent(p, B1):  Mlucas takes its stage 1 exponent, and with it the iteration
// count that must match the savefile's, from that file.  The savefile:  test type P-1, nsquares = bitLength(E) - 1, the residue x as
// (p + 7) / 8 little-endian bytes with its Res64, Res35m1 and Res36m1 checksums, FFT length 0 (Mlucas's default), shift 0 and no
// error counts.  Mlucas takes it as "stage 1 already done", runs the stage 1 GCD and then stage 2.  Each file is written to a ".new"
// file and renamed, the savefile last.
void writeMlucasStage1(const fs::path& dir, u64 p, u64 B1, const vector<u32>& E, const vector<u32>& x);

// Appends a line to <dir>/worktodo.txt in one write (Mlucas has no worktodo.add).  The line is mprimePminus1Line's:  Mlucas reads
// the same "Pminus1=[AID,]1,2,p,-1,B1,B2" syntax.
void appendMlucasWork(const fs::path& dir, const string& line);

// ---- Stage 2 (paired "n^2" form, with a table of n^2 for every odd n < M coprime to D) ----
// The table holds B_n = x^(n^2) for the n in S = {n < M : gcd(n, D) = 1} (D even, so every n in S is odd), and the run steps
// A_k = x^((kD)^2).  Since (kD)^2 - n^2 = (kD - n)(kD + n), one accumulator multiplication by A_k - B_n ("an item (k, n)") covers both
// kD - n and kD + n.  For M = D/2 this is the old plan:  every prime q has exactly one (k, n), k = round(q / D).  A larger M lets a
// prime pair with any prime of the opposite class mod 2D at a distance below 2M:  two primes q1 > q2 share an item exactly when
//   q1 + q2 = 0 (mod 2D)  and  q1 - q2 < 2M      (then k = (q1 + q2) / 2D and n = (q1 - q2) / 2, and n is in S: gcd(n, D) =
//                                                  gcd(q1 - kD, D) = 1 as q1 is a prime above every prime of D)
// so the n of a pair may be above D/2:  its two primes are in different D-sections ((k + s)D + r and (k - s)D - r for n = sD + r).
// A prime without a partner is a "single":  item (round(q / D), |q - round(q / D) D|), whose n < D/2 is in S as M >= D/2.
//
// Pairing (planWindow):  the primes q with q = c or q = -c (mod 2D) form a "class pair"; a pair joins the two classes of one class pair.
// Each class pair is a bipartite graph whose edges join the primes of opposite classes at a distance below 2M, i.e. each prime's
// neighbours are an interval of the other class:  matching a new prime with the oldest pending prime of the other class that is still
// in reach (and making a pending prime a single once it is out of reach of every later prime) is a maximum matching (the
// earliest-deadline rule for convex bipartite graphs), so it gives the fewest items.  The sweep runs on windows of kWindow k's,
// independently of each other, so that any window's items can be made again (resume, rollback) without the windows before it; a pair is
// never formed across two windows (window edges cost under 0.1% of the pairs:  a window is at least 512 * 2M wide).
struct Stage2Plan {
  static constexpr u32 VERSION = 2;    // of the pairing:  a savefile of another version is not resumed (version 1 is M = D/2:  the same)

  u64 B1{}, B2{};
  u32 D{}, M{};
  vector<u32> ns;              // S, increasing
  vector<u32> indexOf;         // odd n < M -> its position in ns (at (n - 1) / 2), or u32(-1) when gcd(n, D) > 1
  u64 kBegin{}, kEnd{};        // every item has its k in [kBegin, kEnd)
  u64 kWindow{};               // k per window
  vector<u32> windowNeeded;    // the items of each window
  u64 nPrimes{};               // primes in (B1, B2]
  u64 nPairs{};                // items that cover two primes of (B1, B2]
  u64 nNeeded{};               // items (accumulator multiplications):  nPrimes - nPairs
  u64 nCross{};                // pairs with n > D/2 (their primes are in different D-sections)
  u64 nZero{};                 // items with k = 0 (A_0 = 1)

  [[nodiscard]] u64 nWindows() const { return windowNeeded.size(); }
  [[nodiscard]] u64 windowOf(u64 k) const { return (k - kBegin) / kWindow; }
  [[nodiscard]] u32 nTable() const { return u32(ns.size()); }
};

// The items of one window:  for k in [kLo, kHi) the table indices start[k - kLo] .. start[k - kLo + 1] - 1 of idx
struct Stage2Window {
  u64 w = u64(-1);
  u64 kLo{}, kHi{};
  vector<u32> start;
  vector<u32> idx;
  // Optional counts of planWindow
  u64 nPrimes{}, nPairs{}, nCross{}, nZero{};

  [[nodiscard]] u32 count(u64 k) const { return start[k - kLo + 1] - start[k - kLo]; }
  [[nodiscard]] const u32* items(u64 k) const { return idx.data() + start[k - kLo]; }
};

// The items of window w of the plan (deterministic:  depends on B1, B2, D, M and kWindow only)
void planWindow(const Stage2Plan& plan, u64 w, Stage2Window& out);

// The D for which stage 2 is planned (even, 11-smooth); D can run when every prime factor of D is at most B1 (the stage 1 exponent holds
// them, and a prime of (B1, B2] dividing D could not be covered)
const vector<u32>& stage2Ds();
bool stage2DFits(u32 D, u64 B1);
// |S| for (D, M);  phi(D) / 2 for M = D/2
u32 stage2TableSize(u32 D, u32 M);
// The largest M >= D/2 with stage2TableSize(D, M) <= n (M is then just above an element of S, or D/2), 0 if none
u32 stage2MaxM(u32 D, u64 n);

// Requires B1 >= 3, B1 < B2 <= 2^32 - 8192, D even and stage2DFits, D/2 <= M.  kWindow = 0:  the default (at least 2^22 / D, and
// at least 512 * 2M / D).  Sieves (B1, B2] once (one pass of planWindow over every window).
Stage2Plan planStage2(u64 B1, u64 B2, u32 D, u32 M, u64 kWindow = 0);

}
