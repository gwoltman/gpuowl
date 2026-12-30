// Copyright (C) Mihai Preda and George Woltman

// P-1 stage 2, polynomial form.  The mathematics is in Pm1Poly.h; the convolution kernel in polymult.cl.  Here:  the memory (a block of
// F + m + 1 "slots", each one Low-form buffer, in up to 8 chunk buffers with a sub-buffer view per slot, so that every transform kernel
// sees a slot as an ordinary buffer), the polynomial's build (the leaves from a chain of powers of x, a product tree of symmetric
// polynomials in place, the scaling by a second chain, every coefficient normalised through the carry after each product), the chirp ring
// (a k step's two products, as Stage2's), the windows (one convolution, then each output normalised and multiplied into the accumulator's
// chain), the checks and the savefile.
//
// Values of a residue are in words, in the fftMidIn state ("mid", a tail kernel's first operand) or in Low form (its second operand).
// A convolution's output slot holds, at every element, a sum of 2m + 1 pointwise products:  the transform of a residue that is not yet
// carried, 2m + 1 times the size of an ordinary product's.  It is brought to words by a tail multiplication by the mid state of 1 and
// the carry ("normalised"), then transformed again.  The NTT must have the headroom for those sums (fftFor), which is why stage 2 may
// run on a larger FFT than stage 1's.
//
// Checks (each failure goes back to the last checkpoint):  the polynomial's slot sums (built once, compared at every checkpoint), the
// chirp's d_i words and w_i against Gpu::exponentiate, one point of the last window against a direct product of the n = 2m factors
// (x^(kD) - x^u) with the unit identity of Pm1Poly.h (this covers the polynomial, the ring, the convolution and the normalisation at
// once), acc != 0, and the carries' magnitude (the "ROE" of an NTT carry is |value| / modulus:  0.5 is an overflow), sampled.

#include "Stage2Poly.h"
#include "Pm1Poly.h"
#include "Gpu.h"
#include "Pm1.h"
#include "Memlock.h"
#include "KernelCompiler.h"
#include "Kernel.h"
#include "Saver.h"
#include "Signal.h"
#include "Args.h"
#include "AllocTrac.h"
#include "timeutil.h"
#include "log.h"
#include "File.h"
#include "TrigBufCache.h"

#include <cinttypes>
#include <memory>
#include <cstring>
#include <random>
#include <optional>
#include <limits>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace {

constexpr double CHECKPOINT_SECS = 600;
constexpr double LOG_SECS = 60;
constexpr u32 ROE_FIRST = 16;
constexpr u32 ROE_ONE_IN = 8;
constexpr float MAX_ROE = 0.4f;
constexpr int MAX_RETRIES = 3;
constexpr u32 POLY_G = 256;               // the convolution kernel's workgroup
constexpr u32 MAX_CHUNKS = 8;
constexpr u32 BIG_BUFS = 7;               // Low or mid buffers besides the slots:  one and 1 (mid, Low), d (mid), G (Low), R (Low), two scratch
constexpr u32 WORD_BUFS = 5;              // acc, R, and three scratch (d's words are in the Gpu's bufData, one more scratch in bufCheck)
constexpr size_t ALLOC_GRANULE = size_t(2) << 20;
constexpr size_t MIN_LDS_BYTES = 16384;   // below this local memory no transform of a useful length fits
constexpr u32 MAX_F = 8192;

size_t allocBytes(size_t bytes) { return (bytes + ALLOC_GRANULE - 1) / ALLOC_GRANULE * ALLOC_GRANULE; }
bool isZero(const vector<u32>& w) { return std::ranges::all_of(w, [](u32 x) { return x == 0; }); }

// The headroom in bits per word that the sums of 2m + 1 products need below the FFT's limit:  the limit is set for a product (the sum of
// about N terms of the size of two words' product, which is why it is about log2(N) / 2 bits under the modulus); the convolution sums
// 2m + 1 such products of independent signs, about sqrt(2m + 1) times the size, so log2(2m + 1) / 2 bits on the value and half of that
// on each word, and 0.25 bits of margin (docs/pm1-poly.md, "Headroom").
double headroom(u32 m) { return log2(2.0 * m + 1) / 4 + 0.25; }

// ---- GF(p^2), p = 2^q - 1, on the host:  roots of unity for the twiddle tables, and 1 / L ----

template<u32 Q> struct Fp2 {
  static constexpr u64 P = (u64(1) << Q) - 1;
  u64 x{}, y{};        // x + i y, i^2 = -1 (p = 3 mod 4), as the GPU's GF31 and GF61

  static u64 addp(u64 a, u64 b) { u64 t = a + b; return t >= P ? t - P : t; }
  static u64 subp(u64 a, u64 b) { return a >= b ? a - b : a + P - b; }
  static u64 mulp(u64 a, u64 b) {
    if constexpr (Q == 31) {
      u64 const t = a * b;
      return addp(t & P, t >> 31);
    } else {
      u128 const t = u128(a) * b;
      u64 const lo = u64(t), hi = u64(t >> 64);
      return addp(lo & P, (lo >> 61) | (hi << 3));
    }
  }
  static u64 powp(u64 a, u64 e) { u64 r = 1; for (; e; e >>= 1, a = mulp(a, a)) { if (e & 1) { r = mulp(r, a); } } return r; }
  static u64 invp(u64 a) { return powp(a, P - 2); }

  Fp2 mul(const Fp2& o) const { return {subp(mulp(x, o.x), mulp(y, o.y)), addp(mulp(x, o.y), mulp(y, o.x))}; }
  Fp2 pow(u64 e) const { Fp2 r{1, 0}, b = *this; for (; e; e >>= 1, b = b.mul(b)) { if (e & 1) { r = r.mul(b); } } return r; }
  bool isOne() const { return x == 1 && y == 0; }

  // An element of order exactly n (n divides p^2 - 1):  g^((p^2 - 1) / n) for the first g = (c, 1) for which that has full order
  static Fp2 rootOfUnity(u32 n) {
    // (p^2 - 1) / n = (p - 1) (p + 1) / n:  n = 2^a 3^b 5^c with 2^(a-1) | p + 1 ... keep it simple:  the exponent as the two factors
    // e1 = (p - 1) / gcd and e2 = (p + 1) / rest, taken one after the other (g^(e1 e2))
    u64 const g1 = std::gcd(P - 1, u64(n));
    u64 const rest = n / g1;
    if ((P + 1) % rest) { throw std::runtime_error("no root of unity of order " + std::to_string(n)); }
    u64 const e1 = (P - 1) / g1, e2 = (P + 1) / rest;
    vector<u32> primes;
    for (u32 q : {2u, 3u, 5u}) { if (n % q == 0) { primes.push_back(q); } }
    for (u64 c = 2; c < 10000; ++c) {
      Fp2 const h = Fp2{c, 1}.pow(e1).pow(e2);
      if (!h.pow(n).isOne()) { continue; }
      bool full = true;
      for (u32 q : primes) { if (h.pow(n / q).isOne()) { full = false; break; } }
      if (full) { return h; }
    }
    throw std::runtime_error("no root of unity found");
  }
};

}

// Thrown when the GPU could not hold the slots:  run again with at most `slots`
struct PolyTooLarge { u64 slots; };

// The work of one polynomial stage 2 on one Gpu.  A friend of Gpu (as Stage2Run):  it drives the transform kernels directly.
class Stage2PolyRun {
  Gpu& g;
  const pm1::PolyPlan& plan;
  const vector<u32>& x;
  u32 const m, F, P;
  u32 const nSlots;
  size_t const bufSize;            // doubles of a Low buffer
  size_t const wordSize;           // Words of a residue buffer
  size_t const slotBytes;          // a slot's stride
  u32 const spc;                   // slots per chunk

  vector<Buffer<double>> chunks;
  vector<Buffer<double>> slot;     // views:  slot i is chunk i / spc at (i % spc) * slotBytes
  std::optional<Buffer<u64>> tw31, tw61;
  std::optional<Kernel> conv31, conv61;
  std::optional<Buffer<u64>> sTab31, sTab61;     // the pairs' s (polytangle.cl)
  std::optional<Kernel> tangle31, tangle61;
  u32 sc31{}, scih31{};            // the diagonal form's scaling and its inverse's half (polytangle.cl), from the Low form of 1
  u64 sc61{}, scih61{};
  Kernel negSum;
  Buffer<double> midOne, lowOne, midD, lowG, lowR, lowA, lowU;
  Buffer<Word> acc, wR, wT, wU, wP;
  Buffer<Word>& wD;                // the carry's word buffer for d_i's steps (the Gpu's bufData):  doCarry writes it only with the long
                                   // carry (carryFused keeps the words in midD), so it holds d_i's words only right after fillRing
  Buffer<Word>& wS;                // scratch:  the Gpu's bufCheck
  vector<u64> polySums;
  i64 iNext{};                     // the next chirp value to produce:  w_(iNext - 1) is in its slot, d_(iNext - 1) in midD

  double roeN = 0, roeMax = 0, roeSum = 0, roeSum2 = 0;

  Buffer<double> big(const char* name) { return Buffer<double>{g.profile.make(name), &g.queue, bufSize}; }
  Buffer<Word> words(const char* name) { return Buffer<Word>{g.profile.make(name), &g.queue, wordSize}; }
  Buffer<double>& chunk(u32 i) { return chunks[std::min<size_t>(i, chunks.size() - 1)]; }

  static u32 inv31(u32 L) { return u32(Fp2<31>::invp(L)); }
  static u64 inv61(u32 L) { return Fp2<61>::invp(L); }

  // out := in, fully forward transformed (Low), and with diag in the slots' diagonal form (polytangle.cl)
  void toLow(Buffer<double>& out, Buffer<Word>& in, bool diag = false) {
    g.fftP(g.buf1, in);
    g.fftMidIn(g.buf1);
    g.fftHin(out, g.buf1);
    g.replay();
    if (diag) { tangle(out, false); }
  }

  // A Low buffer to the diagonal form (polytangle.cl) or, with inverse, back.  Runs now:  the recorded transform kernels are replayed first.
  void tangle(Buffer<double>& b, bool inverse) {
    g.replay();
    if (tangle31) { (*tangle31)(b, *sTab31, sc31, scih31, u32(inverse)); }
    if (tangle61) { (*tangle61)(b, *sTab61, sc61, scih61, u32(inverse)); }
  }

  // out := in, forward transformed to the fftMidIn state
  void toMidIn(Buffer<double>& out, Buffer<Word>& in) {
    g.fftP(out, in);
    g.fftMidIn(out);
    g.replay();
  }

  // io *= low
  void mulLow(Buffer<Word>& io, Buffer<double>& low) {
    g.fftP(g.buf1, io);
    g.fftMidIn(g.buf1);
    g.tailMulLow(g.buf1, low);
    g.fftMidOut(g.buf1);
    g.fftW(g.buf3, g.buf1);
    g.carryA(io, g.buf3);
    g.carryB(io);
  }

  // io *= a - b (a, b Low)
  void mulDelta(Buffer<Word>& io, Buffer<double>& a, Buffer<double>& b) {
    g.fftP(g.buf1, io);
    g.fftMidIn(g.buf1);
    g.tailMulDelta(g.buf1, a, b);
    g.fftMidOut(g.buf1);
    g.fftW(g.buf3, g.buf1);
    g.carryA(io, g.buf3);
    g.carryB(io);
  }

  // The words of a slot `in` in the diagonal form (which may be a convolution's sum of products):  to the Low form, through a tail
  // multiplication by 1 and the carry.  With outLow, its Low form again, in the diagonal form when outLow is a slot (outDiag).  `in` is
  // left in the diagonal form (keep) unless it is outLow, overwritten.  Uses buf2 and buf3, not buf1 (the accumulator's chain may be
  // parked there).
  void normalise(Buffer<double>& in, Buffer<Word>& w, Buffer<double>* outLow, bool outDiag, bool keep) {
    tangle(in, true);
    Buffer<double>& t = g.buf2;
    if (g.in_place) {
      t << midOne;
      g.tailMulLow(t, in);
    } else {
      g.tailMulLow(midOne, in);
    }
    g.fftMidOut(t);
    g.fftW(g.buf3, t);
    g.carryA(w, g.buf3);
    g.carryB(w);
    if (keep && outLow != &in) { tangle(in, false); }
    if (outLow) {
      g.fftP(t, w);
      g.fftMidIn(t);
      g.fftHin(*outLow, t);
      g.replay();
      if (outDiag) { tangle(*outLow, false); }
    }
  }

  // The words of a mid-state value
  void midToWords(Buffer<double>& mid, Buffer<Word>& w) {
    g.replay();
    Buffer<double>& t = g.buf2;
    if (g.in_place) {
      t << mid;
      g.tailMulLow(t, lowOne);
    } else {
      g.tailMulLow(mid, lowOne);
    }
    g.fftMidOut(t);
    g.fftW(g.buf3, t);
    g.carryA(w, g.buf3);
    g.carryB(w);
  }

  u64 sumOf(Buffer<double>& buf) {
    g.replay();
    g.bufSumOut.zero();
    g.sum64(g.bufSumOut, u32(bufSize * sizeof(double) / g.fft.WordSize), reinterpret_cast<Buffer<Word>&>(buf));
    return g.bufSumOut.read()[0];
  }

  vector<u32> read(Buffer<Word>& buf) {
    g.replay();
    vector<u32> w = g.readAndCompress(buf);
    if (w.empty()) { w = makeWords(g.E, 0); }
    return w;
  }

  void power(Buffer<Word>& buf, u64 e) {
    g.writeIn(buf, x);
    g.exponentiate(buf, e);
  }

  bool roeOK() {
    auto [roeSq, roeMul] = g.readROE();
    for (const RoeInfo& r : {roeSq, roeMul}) {
      if (r.N) {
        roeN += r.N;
        roeMax = std::max(roeMax, r.max);
        roeSum += r.mean * r.N;
        roeSum2 += (r.sd * r.sd + r.mean * r.mean) * r.N;
      }
    }
    return std::max(roeSq.max, roeMul.max) <= MAX_ROE;
  }

  // The cyclic convolution of length L (polymult.cl):  see polyConv there for the arguments
  void conv(u32 L, u32 aSlot, u32 aLen, bool aSym, u32 bSlot, u32 bDeg, u32 outFirst, u32 outCount, u32 outSlot, u32 dstFirst, u32 outMod) {
    assert(F % L == 0 && pm1::polySizeOK(L, !g.fft.NTT_GF31));
    g.replay();
    if (conv31) {
      (*conv31)(chunk(0), chunk(1), chunk(2), chunk(3), chunk(4), chunk(5), chunk(6), chunk(7), *tw31, inv31(L), L, aSlot, aLen,
                u32(aSym), bSlot, bDeg, outFirst, outCount, outSlot, dstFirst, outMod);
    }
    if (conv61) {
      (*conv61)(chunk(0), chunk(1), chunk(2), chunk(3), chunk(4), chunk(5), chunk(6), chunk(7), *tw61, inv61(L), L, aSlot, aLen,
                u32(aSym), bSlot, bDeg, outFirst, outCount, outSlot, dstFirst, outMod);
    }
  }

  // The smallest transform length dividing F that holds a product of symmetric degrees d1 and d2 without wrap-around
  u32 lengthFor(u32 d1, u32 d2) const {
    u32 const need = 2 * (d1 + d2) + 1;
    u32 best = F;
    for (u32 L = 1; L <= F; ++L) { if (F % L == 0 && L >= need && L < best && pm1::polySizeOK(L, true)) { best = L; } }
    return best;
  }

  // w_(i+1) = w_i * d_i into `out` (a slot, diagonal), d_(i+1) = d_i * G (midD):  Stage2's stepC with this run's buffers.
  // w_i's slot is taken to the Low form for the multiplication and back (an extra two passes per step; a Low copy of w_i would save them)
  void chirpStep(Buffer<double>& low, Buffer<double>& out) {
    tangle(low, true);
    Buffer<double>& t = g.buf2;
    if (g.in_place) {
      t << midD;
      g.tailMulLow(t, low);
    } else {
      g.tailMulLow(midD, low);
    }
    g.fftMidOut(t);
    g.doCarry(t, wT);
    g.fftMidIn(t);
    g.fftHin(out, t);
    g.replay();
    tangle(low, false);
    tangle(out, false);
    g.tailMulLow(midD, lowG);
    g.fftMidOut(midD);
    g.doCarry(midD, wD);
    g.fftMidIn(midD);
    g.replay();
  }

  static u32 slotOf(i64 i, u32 F) { return u32(((i % F) + F) % F); }
  u32 ringSlot(i64 i) const { return slotOf(i, F); }

public:
  static size_t bufDoubles(const Gpu& g) {
    return size_t(TOTAL_DATA_SIZE(g.fft, g.WIDTH, g.fft.shape.middle, g.SMALL_H, g.in_place64, g.in_place32, g.pad_size));
  }
  static size_t wordBytes(const Gpu& g) { return size_t(g.N) * g.fft.WordSize; }
  static double log2N(const Gpu& g) { return log2(double(g.N)); }
  static cl_device_id device(const Gpu& g) { return g.shared.context->deviceId(); }
  static const Args& args(const Gpu& g) { return *g.shared.args; }
  static size_t slotStride(const Gpu& g) {
    size_t const align = std::max<size_t>(256, getSubBufferAlign(g.shared.context->deviceId()));
    return (bufDoubles(g) * sizeof(double) + align - 1) / align * align;
  }
  static u64 npos31(const Gpu& g) { return g.fft.NTT_GF31 ? GF31_DATA_SIZE(g.WIDTH, g.fft.shape.middle, g.SMALL_H, g.in_place32, g.pad_size) : 0; }
  static u64 npos61(const Gpu& g) { return g.fft.NTT_GF61 ? GF61_DATA_SIZE(g.WIDTH, g.fft.shape.middle, g.SMALL_H, g.in_place64, g.pad_size) / 2 : 0; }
  // The local memory a convolution may use
  static u64 ldsBytes(const Gpu& g) { return std::min<u64>(65536, getLocalMemSize(g.shared.context->deviceId())) - 512; }
  // The largest transform length the local memory holds (one element position per workgroup)
  static u32 maxF(const Gpu& g) {
    u64 const lds = ldsBytes(g);
    if (lds + 512 < MIN_LDS_BYTES) { return 0; }
    u32 const elt = g.fft.NTT_GF61 ? 16 : 8;
    return u32(std::min<u64>(MAX_F, lds / (2 * elt)));
  }
  // The element positions one workgroup does at once, for a field of eltBytes
  static u32 positionsPer(const Gpu& g, u32 F, u32 eltBytes) { return std::max<u32>(1, u32(ldsBytes(g) / (2 * u64(F) * eltBytes))); }
  // The defines of polymult.cl's kernels (every kernel of the file is compiled with them:  one program)
  static string defines(Gpu& g, u32 F, u32 spc) {
    char buf[256];
    snprintf(buf, sizeof(buf), "-DPOLY_F=%u -DPOLY_G=%u -DPOLY_SPC=%u -DPOLY_STRIDE=%zu -DPOLY_S31=%u -DPOLY_S61=%u -DPOLY_NPOS31=%" PRIu64
             " -DPOLY_NPOS61=%" PRIu64 " ", F, POLY_G, spc, slotStride(g), positionsPer(g, F, 8), positionsPer(g, F, 16), npos31(g), npos61(g));
    return g.kernelDefines(Gpu::KALL) + buf;
  }

  Stage2PolyRun(Gpu& g, const pm1::PolyPlan& plan, const vector<u32>& x, u32 spc) :
    g{g}, plan{plan}, x{x}, m{plan.m}, F{plan.F}, P{plan.P}, nSlots{plan.nSlots()},
    bufSize{bufDoubles(g)},
    wordSize{g.N * g.fft.WordSize / sizeof(Word)},
    slotBytes{slotStride(g)},
    spc{spc},
    negSum{"polyNegSum", &g.compiler, g.profile.make("polyNegSum"), &g.queue, "polymult.cl", "polyNegSum", 64 * 256, defines(g, plan.F, spc)},
    midOne{big("ppOne")}, lowOne{big("ppLowOne")}, midD{big("ppD")}, lowG{big("ppG")}, lowR{big("ppR")}, lowA{big("ppA")}, lowU{big("ppU")},
    acc{words("ppacc")}, wR{words("ppwR")}, wT{words("ppwT")}, wU{words("ppwU")}, wP{words("ppwP")},
    wD{g.bufData}, wS{g.bufCheck}
  {
    assert(spc && (nSlots + spc - 1) / spc <= MAX_CHUNKS);
    u32 const nChunks = (nSlots + spc - 1) / spc;
    chunks.reserve(nChunks);
    for (u32 c = 0; c < nChunks; ++c) {
      u32 const n = std::min(spc, nSlots - c * spc);
      chunks.push_back(Buffer<double>{g.profile.make("ppSlots"), &g.queue, n * slotBytes / sizeof(double)});
    }
    slot.reserve(nSlots);      // the transform kernels keep pointers to these (recorded arguments):  never reallocated
    for (u32 i = 0; i < nSlots; ++i) {
      slot.emplace_back(Buffer<double>::View{}, chunks[i / spc], size_t(i % spc) * slotBytes, bufSize, g.profile.make("ppSlot"), &g.queue);
    }

    string const defs = defines(g, F, spc);
    u32 const s31 = positionsPer(g, F, 8), s61 = positionsPer(g, F, 16);
    if (g.fft.NTT_GF31) {
      Fp2<31> const w = Fp2<31>::rootOfUnity(F);
      vector<u64> t(F);
      Fp2<31> r{1, 0};
      for (u32 e = 0; e < F; ++e, r = r.mul(w)) { t[e] = r.x | (r.y << 32); }
      tw31.emplace(g.shared.context, std::move(t));
      u64 const groups = (npos31(g) + 1 + s31 - 1) / s31;
      conv31.emplace("polyConvGF31", &g.compiler, g.profile.make("polyConvGF31"), &g.queue, "polymult.cl", "polyConvGF31", groups * POLY_G, defs);
    }
    if (g.fft.NTT_GF61) {
      Fp2<61> const w = Fp2<61>::rootOfUnity(F);
      vector<u64> t(2 * size_t(F));
      Fp2<61> r{1, 0};
      for (u32 e = 0; e < F; ++e, r = r.mul(w)) { t[2 * e] = r.x; t[2 * e + 1] = r.y; }
      tw61.emplace(g.shared.context, std::move(t));
      u64 const groups = (npos61(g) + 1 + s61 - 1) / s61;
      conv61.emplace("polyConvGF61", &g.compiler, g.profile.make("polyConvGF61"), &g.queue, "polymult.cl", "polyConvGF61", groups * POLY_G, defs);
    }
    // The pairs' s for polytangle.cl:  s = w2^(line + H (me + e G_H) + ND/2), w2 the root of order 2 ND whose square is the tail's twiddle
    // root (TrigBufCache.cpp:  root_one(W M H), order ND), for the lines 0 .. H/2, element e of lane me
    u32 const W = g.WIDTH, M = g.fft.shape.middle, SH = g.SMALL_H, NH = g.nH, GH = SH / NH, H = W * M;
    u32 const ND = W * M * SH;
    u64 const entries = u64(H / 2 + 1) * SH;
    if (g.fft.NTT_GF31) {
      uint2 const r = root1GF31(2 * ND, 1);
      Fp2<31> const w2{r.first, r.second};
      Fp2<31> const stepMe = w2.pow(H), stepE = w2.pow(u64(H) * GH);
      vector<u64> t(entries);
      for (u32 line = 0; line <= H / 2; ++line) {
        Fp2<31> rowE = w2.pow(line + ND / 2);
        for (u32 e = 0; e < NH; ++e, rowE = rowE.mul(stepE)) {
          Fp2<31> v = rowE;
          for (u32 me = 0; me < GH; ++me, v = v.mul(stepMe)) { t[u64(line) * SH + u64(e) * GH + me] = v.x | (v.y << 32); }
        }
      }
      sTab31.emplace(g.shared.context, std::move(t));
      tangle31.emplace("polyTangleGF31", &g.compiler, g.profile.make("polyTangleGF31"), &g.queue, "polytangle.cl", "polyTangleGF31",
                       H / 2 * GH, g.kernelDefines(Gpu::K31));           // one field per compile, as the tail kernels (expand.cl)
    }
    if (g.fft.NTT_GF61) {
      ulong2 const r = root1GF61(2 * ND, 1);
      Fp2<61> const w2{r.first, r.second};
      Fp2<61> const stepMe = w2.pow(H), stepE = w2.pow(u64(H) * GH);
      vector<u64> t(2 * entries);
      for (u32 line = 0; line <= H / 2; ++line) {
        Fp2<61> rowE = w2.pow(line + ND / 2);
        for (u32 e = 0; e < NH; ++e, rowE = rowE.mul(stepE)) {
          Fp2<61> v = rowE;
          for (u32 me = 0; me < GH; ++me, v = v.mul(stepMe)) {
            u64 const i = u64(line) * SH + u64(e) * GH + me;
            t[2 * i] = v.x;
            t[2 * i + 1] = v.y;
          }
        }
      }
      sTab61.emplace(g.shared.context, std::move(t));
      tangle61.emplace("polyTangleGF61", &g.compiler, g.profile.make("polyTangleGF61"), &g.queue, "polytangle.cl", "polyTangleGF61",
                       H / 2 * GH, g.kernelDefines(Gpu::K61));
    }
    g.wantROE = ROE_SAMPLES;
  }

  // The scaling of the diagonal form from the Low form of 1 (every element the same c0:  sc = 1 / (2 c0), scih = c0), and the form
  // itself checked:  the diagonal form of 1 must be 1 in every element (the DC pair's two real values both 1) and come back to the Low
  // form.  The device's values are not always fully reduced:  compared modulo p.  False on a failure.
  bool tangleSetup() {
    u32 const ND = g.WIDTH * g.fft.shape.middle * g.SMALL_H;
    size_t const off61 = g.fft.NTT_GF31 ? npos31(g) * 8 : 0;
    auto const elt = [&](const vector<double>& buf, bool is61, u32 i) -> std::pair<u64, u64> {
      const char* bytes = reinterpret_cast<const char*>(buf.data());
      if (is61) {
        u64 v[2];
        memcpy(v, bytes + off61 + 16 * size_t(i), 16);
        for (u64& x : v) { x = (x & Fp2<61>::P) + (x >> 61); if (x >= Fp2<61>::P) { x -= Fp2<61>::P; } }
        return {v[0], v[1]};
      }
      u32 v[2];
      memcpy(v, bytes + 8 * size_t(i), 8);
      for (u32& x : v) { x = (x & Fp2<31>::P) + (x >> 31); if (x >= Fp2<31>::P) { x -= Fp2<31>::P; } }
      return {v[0], v[1]};
    };
    vector<double> const one = lowOne.read();
    for (bool is61 : {false, true}) {
      if (is61 ? !g.fft.NTT_GF61 : !g.fft.NTT_GF31) { continue; }
      u64 const c0 = elt(one, is61, 1).first;
      for (u32 i = 0; i < ND; ++i) {
        auto const [vx, vy] = elt(one, is61, i);
        if (vx != c0 || vy != 0 || !c0) {
          log("EE stage 2: the GF%u Low form of 1 is not constant (element %u: %" PRIu64 " %" PRIu64 ", c0 %" PRIu64 ")\n", is61 ? 61 : 31, i, vx, vy, c0);
          return false;
        }
      }
      if (is61) { sc61 = Fp2<61>::invp(Fp2<61>::addp(c0, c0)); scih61 = c0; }
      else { sc31 = u32(Fp2<31>::invp(Fp2<31>::addp(c0, c0))); scih31 = u32(c0); }
    }
    g.buf2 << lowOne;
    tangle(g.buf2, false);
    vector<double> const d = g.buf2.read();
    tangle(g.buf2, true);
    vector<double> const back = g.buf2.read();
    for (bool is61 : {false, true}) {
      if (is61 ? !g.fft.NTT_GF61 : !g.fft.NTT_GF31) { continue; }
      for (u32 i = 0; i < ND; ++i) {
        auto const [vx, vy] = elt(d, is61, i);
        if (vx != 1 || vy != (i ? 0u : 1u)) {
          log("EE stage 2: the GF%u diagonal form of 1 is not 1 (element %u: %" PRIu64 " %" PRIu64 ")\n", is61 ? 61 : 31, i, vx, vy);
          return false;
        }
        if (elt(back, is61, i) != elt(one, is61, i)) {
          log("EE stage 2: the GF%u diagonal form of 1 does not come back to its Low form (element %u)\n", is61 ? 61 : 31, i);
          return false;
        }
      }
    }
    // With a value that is not constant (x):  the form must come back to the Low form (the pairs' s are roots of unity, 1 / s = conj s),
    // and be the same in a slot (a sub-buffer view) as in a plain buffer
    g.writeIn(wT, x);
    toLow(lowR, wT);
    g.buf2 << lowR;
    tangle(g.buf2, false);
    slot[0] << lowR;
    tangle(slot[0], false);
    vector<double> const dBuf = g.buf2.read(), dSlot = slot[0].read();
    tangle(g.buf2, true);
    vector<double> const backX = g.buf2.read(), lowX = lowR.read();
    for (bool is61 : {false, true}) {
      if (is61 ? !g.fft.NTT_GF61 : !g.fft.NTT_GF31) { continue; }
      for (u32 i = 0; i < ND; ++i) {
        if (elt(backX, is61, i) != elt(lowX, is61, i)) {
          auto const [ax, ay] = elt(backX, is61, i); auto const [bx, by] = elt(lowX, is61, i);
          log("EE stage 2: the GF%u diagonal form of x does not come back to its Low form (element %u: %" PRIu64 " %" PRIu64 " for %" PRIu64 " %" PRIu64 ")\n",
              is61 ? 61 : 31, i, ax, ay, bx, by);
          return false;
        }
        if (elt(dBuf, is61, i) != elt(dSlot, is61, i)) {
          log("EE stage 2: the GF%u diagonal form of x differs between a slot and a buffer (element %u)\n", is61 ? 61 : 31, i);
          return false;
        }
      }
    }
    return true;
  }

  // The diagonal form multiplies element by element:  the convolution of length 1 of D(x) and D(x^3), normalised, must be x^4 (the
  // forms themselves are not compared:  the product's form is that of its raw words, not of the carried words of x^4), and the
  // convolution of length 2 of D(x) + D(x^3) X and D(x^2) (1 + X) must give x^3 + x^5 in both coefficients.  In the ring's slots 0 .. 5
  bool tangleProductOK() {
    g.writeIn(wT, x);
    toLow(slot[0], wT, true);
    power(wT, 3);
    toLow(slot[1], wT, true);
    power(wT, 2);
    toLow(slot[2], wT, true);
    slot[3] << slot[2];
    conv(1, 0, 1, false, 1, 0, 0, 1, 4, 0, 1);
    // The convolution of length 1 against the element-wise product on the host
    {
      u32 const ND = g.WIDTH * g.fft.shape.middle * g.SMALL_H;
      size_t const off61 = g.fft.NTT_GF31 ? npos31(g) * 8 : 0;
      vector<double> const dx = slot[0].read(), dx3 = slot[1].read(), got = slot[4].read();
      vector<double> prod = got;
      for (bool is61 : {false, true}) {
        if (is61 ? !g.fft.NTT_GF61 : !g.fft.NTT_GF31) { continue; }
        u64 const P = is61 ? Fp2<61>::P : Fp2<31>::P;
        u32 bad = 0;
        for (u32 i = 0; i < ND; ++i) {
          size_t const eb = is61 ? 16 : 8, off = (is61 ? off61 : 0) + eb * i;
          u64 a[2], b[2], c[2], e[2];
          auto const get = [&](const vector<double>& v, u64* o) {
            if (is61) { memcpy(o, reinterpret_cast<const char*>(v.data()) + off, 16); }
            else { u32 v32[2]; memcpy(v32, reinterpret_cast<const char*>(v.data()) + off, 8); o[0] = v32[0]; o[1] = v32[1]; }
            o[0] %= P; o[1] %= P;
          };
          get(dx, a); get(dx3, b); get(got, c);
          if (i == 0) { e[0] = u64((u128(a[0]) * b[0]) % P); e[1] = u64((u128(a[1]) * b[1]) % P); }
          else if (is61) { Fp2<61> const r = Fp2<61>{a[0], a[1]}.mul(Fp2<61>{b[0], b[1]}); e[0] = r.x; e[1] = r.y; }
          else { Fp2<31> const r = Fp2<31>{a[0], a[1]}.mul(Fp2<31>{b[0], b[1]}); e[0] = r.x; e[1] = r.y; }
          if (e[0] != c[0] || e[1] != c[1]) { ++bad; }
          if (is61) { memcpy(reinterpret_cast<char*>(prod.data()) + off, e, 16); }
          else { u32 e32[2]{u32(e[0]), u32(e[1])}; memcpy(reinterpret_cast<char*>(prod.data()) + off, e32, 8); }
        }
        if (bad) { log("EE stage 2: the GF%u convolution of length 1 differs from the element-wise product in %u of %u elements\n", is61 ? 61 : 31, bad, ND); }
      }
      slot[5].write(prod);
      normalise(slot[5], wU, nullptr, false, false);
      power(wT, 4);
      if (read(wU) != read(wT)) { log("EE stage 2: the host's element-wise product of the diagonal forms of x and x^3, normalised, is not x^4\n"); }
    }
    normalise(slot[4], wU, nullptr, false, false);
    power(wT, 4);
    if (read(wU) != read(wT)) { log("EE stage 2: the diagonal product x * x^3 is not x^4\n"); return false; }
    conv(2, 0, 2, false, 2, 1, 0, 2, 4, 0, 2);
    vector<u32> w = read(wT);                  // x^4 -> x^2 + 1 on the host
    power(wT, 2);
    w = read(wT);
    for (u32& v : w) { if (++v) { break; } }
    g.writeIn(wU, w);
    toLow(lowA, wU);
    power(wT, 3);
    mulLow(wT, lowA);                          // x^3 (x^2 + 1)
    vector<u32> const want = read(wT);
    for (u32 t = 0; t < 2; ++t) {
      normalise(slot[4 + t], wU, nullptr, false, false);
      if (read(wU) != want) { log("EE stage 2: coefficient %u of the diagonal convolution of length 2 is not x^3 + x^5\n", t); return false; }
    }
    return true;
  }

  static constexpr u32 ROE_SAMPLES = 50'000;
  void sampleROE(bool on) { g.wantROE = on ? ROE_SAMPLES : 0; }
  bool roeFull(u32 n) const { return g.roePos + n + 16 >= ROE_SAMPLES; }

  // Writes a pattern to every slot and reads the sums back:  the first slot that does not hold it, or nSlots
  u32 memoryTest() {
    vector<double> pattern(bufSize);
    for (size_t j = 0; j < bufSize; ++j) {
      u64 const v = (u64(j) + 1) * 0x9E3779B97F4A7C15ull;
      memcpy(&pattern[j], &v, sizeof(v));
    }
    u64 expected = 0;
    const char* bytes = reinterpret_cast<const char*>(pattern.data());
    for (size_t j = 0; j < bufSize * sizeof(double); j += g.fft.WordSize) {
      if (g.fft.WordSize == 4) { i32 w; memcpy(&w, bytes + j, 4); expected += u64(i64(w)); }
      else { i64 w; memcpy(&w, bytes + j, 8); expected += u64(w); }
    }
    lowR.write(pattern);
    for (u32 i = 0; i < nSlots; ++i) { slot[i] << lowR; }
    for (u32 i = 0; i < nSlots; ++i) { if (sumOf(slot[i]) != expected) { return i; } }
    return nSlots;
  }

  // Builds the polynomial into slots F .. F + m (c_0 .. c_m) and its sums, using the ring's slots as scratch.  Returns false when a
  // check failed (a product that did not reproduce when normalised twice is not checked here:  the spot check covers the polynomial).
  bool buildPoly() {
    u32 const D = plan.D;
    Timer timer;
    g.writeIn(wT, makeWords(g.E, 1));
    toMidIn(midOne, wT);
    toLow(lowOne, wT);
    if (!tangleSetup() || !tangleProductOK()) { return false; }
    power(wT, D);
    toLow(lowG, wT);               // sigma = x^D, also the chirp's G
    // The leaves:  leaf j = (q_0, q_1) = (-(x^(D/2 + u_j) + x^(3D/2 - u_j)), sigma) at slots 2j, 2j + 1, from the chain x^v,
    // v = D/2 + 1 .. 3D/2 - 1
    g.writeIn(wT, x);
    toLow(lowR, wT);               // x
    power(wT, D / 2);
    for (u32 v = D / 2 + 1; v < 3 * D / 2; ++v) {
      mulLow(wT, lowR);
      if (v < D) {
        u32 const u = v - D / 2;
        auto it = std::ranges::lower_bound(plan.us, u);
        if (it != plan.us.end() && *it == u) { toLow(slot[2 * u32(it - plan.us.begin())], wT, true); }
      } else if (v > D) {
        u32 const u = 3 * D / 2 - v;
        auto it = std::ranges::lower_bound(plan.us, u);
        if (it != plan.us.end() && *it == u) { toLow(slot[2 * u32(it - plan.us.begin()) + 1], wT, true); }
      }
    }
    g.replay();
    slot[F + m] << lowG;                       // sigma's diagonal form (slot F + m is free until the coefficients arrive)
    tangle(slot[F + m], false);
    for (u32 j = 0; j < m; ++j) {
      negSum(slot[2 * j], slot[2 * j], slot[2 * j + 1]);
      slot[2 * j + 1] << slot[F + m];
    }
    // The product tree, in place:  polys of (position, symmetric degree), each level's outputs packed from slot 0
    struct Poly { u32 pos, deg; };
    vector<Poly> polys;
    for (u32 j = 0; j < m; ++j) { polys.push_back({2 * j, 1}); }
    u32 nConv = 0, nNorm = 0;
    while (polys.size() > 1) {
      vector<Poly> next;
      u32 out = 0;
      for (size_t i = 0; i + 1 < polys.size(); i += 2) {
        Poly const a = polys[i], b = polys[i + 1];
        u32 const deg = a.deg + b.deg;
        conv(lengthFor(a.deg, b.deg), a.pos, a.deg + 1, true, b.pos, b.deg, 0, deg + 1, out, 0, deg + 1);
        ++nConv;
        for (u32 t = 0; t <= deg; ++t) { normalise(slot[out + t], wT, &slot[out + t], true, false); ++nNorm; }
        next.push_back({out, deg});
        out += deg + 1;
      }
      if (polys.size() % 2) {
        Poly const a = polys.back();
        for (u32 t = 0; t <= a.deg; ++t) { if (out + t != a.pos + t) { slot[out + t] << slot[a.pos + t]; } }
        next.push_back({out, a.deg});
      }
      polys = std::move(next);
    }
    assert(polys.size() == 1 && polys[0].deg == m && polys[0].pos == 0);
    for (u32 t = 0; t <= m; ++t) { slot[F + t] << slot[t]; }
    // The scaling c_t = p_t * s_j, j = m - t, s_j = x^((D/2) j (2m - j)):  s_0 = 1, s_(j+1) = s_j * g_j, g_j = x^((D/2) (2m - 2j - 1)),
    // g_(m-1) = x^(D/2) and g_(j-1) = g_j * sigma:  the g_j first (in the ring's slots), then s_j along
    // (the g_j stay in the Low form:  tail operands only, and the ring overwrites them)
    power(wT, D / 2);
    for (u32 j = m; j-- > 0; ) {
      toLow(slot[j], wT);
      if (j) { mulLow(wT, lowG); }
    }
    g.writeIn(wS, makeWords(g.E, 1));          // s_0
    for (u32 j = 1; j <= m; ++j) {
      mulLow(wS, slot[j - 1]);                 // s_j
      u32 const t = m - j;
      wT << wS;
      tangle(slot[F + t], true);
      mulLow(wT, slot[F + t]);
      toLow(slot[F + t], wT, true);
    }
    polySums.clear();
    for (u32 t = 0; t <= m; ++t) { polySums.push_back(sumOf(slot[F + t])); }
    log("Stage 2 polynomial of degree %u built in %.1fs (%u products, %u normalisations)\n", m, timer.at(), nConv, nNorm);
    return true;
  }

  bool polyOK() {
    for (u32 t = 0; t <= m; ++t) {
      if (sumOf(slot[F + t]) != polySums[t]) {
        log("EE stage 2: polynomial coefficient %u changed in memory\n", t);
        return false;
      }
    }
    return true;
  }

  // The ring for the window from k0:  w_i for i in [k0 - m, k0 + P + m) at slot i mod F, by the recurrence from the first i >= 1 (w_i
  // for i <= 0 is w_(1-i), copied), and the chirp state for the next value
  void fillRing(u64 k0) {
    i64 const i0 = i64(k0) - m, iEnd = i64(k0) + P + m;
    i64 const iS = std::max<i64>(i0, 1);
    power(wT, pm1::polyChirpExp(plan.D, iS));
    toLow(slot[ringSlot(iS)], wT, true);
    power(wD, u64(plan.D) * u64(iS));
    toMidIn(midD, wD);
    for (i64 i = iS; i + 1 < iEnd; ++i) { chirpStep(slot[ringSlot(i)], slot[ringSlot(i + 1)]); }
    for (i64 i = i0; i <= 0; ++i) { if (ringSlot(i) != ringSlot(1 - i)) { slot[ringSlot(i)] << slot[ringSlot(1 - i)]; } }
    iNext = iEnd;
  }

  // d_(iNext-1) and w_(iNext-1) against Gpu::exponentiate
  bool chirpOK() {
    i64 const i = iNext - 1;
    power(wT, u64(plan.D) * u64(i));
    midToWords(midD, wU);
    if (read(wU) != read(wT)) { log("EE stage 2: d_%" PRId64 " differs from x^(D i)\n", i); return false; }
    power(wT, pm1::polyChirpExp(plan.D, i));
    normalise(slot[ringSlot(i)], wU, nullptr, false, true);
    if (read(wU) != read(wT)) { log("EE stage 2: w_%" PRId64 " differs from x^(D i (i - 1) / 2)\n", i); return false; }
    return true;
  }

  // R_k's words `r` against the direct product:  R_k x^lhs == x^rhs prod_u (x^(kD) - x^u)
  bool pointOK(u64 k, const vector<u32>& r) {
    u32 const D = plan.D;
    power(wT, k * D);
    toLow(lowA, wT);
    g.writeIn(wT, x);
    toLow(lowR, wT);               // x
    g.writeIn(wU, makeWords(g.E, 1));
    g.writeIn(wP, makeWords(g.E, 1));
    for (u32 u = 1; u < D; ++u) {
      mulLow(wU, lowR);            // x^u
      if (std::gcd(u, D) != 1) { continue; }
      toLow(lowU, wU);
      mulDelta(wP, lowA, lowU);
    }
    power(wT, pm1::polyRhsExp(D, m, k));
    toLow(lowA, wT);
    mulLow(wP, lowA);
    power(wT, pm1::polyLhsExp(D, m, k));
    toLow(lowA, wT);
    g.writeIn(wU, r);
    mulLow(wU, lowA);
    bool const ok = read(wU) == read(wP);
    if (!ok) { log("EE stage 2: point k=%" PRIu64 " differs from the direct product\n", k); }
    return ok;
  }

  void setAcc(const vector<u32>& w) { g.writeIn(acc, w); }
  vector<u32> getAcc() { return read(acc); }

  // One window of n points from k0 (the ring holds [k0 - m, k0 + P + m)):  the convolution, then each point normalised and multiplied
  // into acc's chain, and (chirp) the chirp advanced by one after each so that the ring is ready for the next window.  spot:  the words
  // of the first point are left in `spotWords`.  Returns the multiplications (2 per point, 2 per chirp step, 1 for the chain).
  u64 window(u64 k0, u32 n, bool chirp, vector<u32>* spotWords) {
    assert(n && n <= P && i64(k0) + P + m == iNext);
    conv(F, 0, F, false, F, m, u32(k0 % F), n, 0, ringSlot(i64(k0) - m), F);
    g.fftP(g.buf1, acc);
    g.fftMidIn(g.buf1);
    u64 nMul = 1;
    for (u32 v = 0; v < n; ++v) {
      u32 const s = ringSlot(i64(k0) - m + v);
      normalise(slot[s], wR, &lowR, false, false);
      if (v == 0 && spotWords) { *spotWords = read(wR); }
      g.tailMulLow(g.buf1, lowR);
      g.fftMidOut(g.buf1);
      if (v + 1 == n) {
        g.fftW(g.buf3, g.buf1);
        g.carryA(acc, g.buf3);
        g.carryB(acc);
      } else {
        g.doCarry(g.buf1, acc);
        g.fftMidIn(g.buf1);
      }
      nMul += 2;
      if (chirp) {
        assert(ringSlot(iNext) == s);
        chirpStep(slot[ringSlot(iNext - 1)], slot[s]);
        ++iNext;
        nMul += 2;
      }
    }
    g.replay();
    return nMul;
  }

  void finish() { g.queue.finish(); }
  bool roeCheck() { return roeOK(); }
  void roeReset() { roeOK(); roeN = roeMax = roeSum = roeSum2 = 0; }
  double maxROE() const { return roeMax; }
  RoeInfo roe() const {
    if (!roeN) { return {}; }
    double const mean = roeSum / roeN;
    return {u32(roeN), roeMax, mean, sqrt(std::max(0.0, roeSum2 / roeN - mean * mean))};
  }
};

u32 Stage2Poly::mode(const Args& args) {
  auto it = args.flags.find("STAGE2_POLY");
  return it == args.flags.end() ? 1 : u32(strtoul(it->second.c_str(), nullptr, 10));
}

namespace {

// Whether fft can run a polynomial stage 2 of m coefficients:  a pure NTT type with the headroom
bool qualifies(const FFTConfig& fft, u64 E, u32 m) {
  if (fft.shape.fft_type != FFT61 && fft.shape.fft_type != FFT3161) { return false; }
  if (fft.isPfa()) { return false; }          // polytangle.cl pairs the tail lines of the stock shapes only
  return double(E) / fft.shape.size() + headroom(m) <= fft.maxBpw();
}

// Why fft does not qualify for m coefficients, for the log:  the first of qualifies()'s conditions that fails
std::string whyNot(const FFTConfig& fft, u64 E, u32 m) {
  if (fft.shape.fft_type != FFT61 && fft.shape.fft_type != FFT3161) { return "is not a pure NTT (M61 or M31+M61)"; }
  if (fft.isPfa()) { return "is a PFA shape"; }
  char buf[160];
  snprintf(buf, sizeof(buf), "has %.2f bits per word, above its %.2f less %.2f bits of headroom for %u coefficients",
           double(E) / fft.shape.size(), fft.maxBpw(), headroom(m), m);
  return buf;
}

// The smallest NTT FFT with the headroom for m (M31+M61 before M61 at equal size), or none
std::optional<FFTConfig> fftFor(u64 E, u32 m) {
  std::optional<FFTConfig> best;
  for (const FFTShape& shape : FFTShape::allShapes()) {
    if (shape.fft_type != FFT61 && shape.fft_type != FFT3161) { continue; }
    if (shape.isPfa()) { continue; }
    if (best && shape.size() > best->shape.size()) { continue; }
    for (u32 const v : {101u, 202u}) {
      FFTConfig fft{shape, v, CARRY_AUTO};
      if (qualifies(fft, E, m) && double(E) / shape.size() >= shape.minBpw()) {
        if (!best || shape.size() < best->shape.size() || (shape.size() == best->shape.size() && shape.fft_type == FFT3161 && best->shape.fft_type != FFT3161)) {
          best = fft;
        }
        break;
      }
    }
  }
  return best;
}

struct Room {
  pm1::PolyRoom room;
  double budget{};
  size_t slotBytes{}, bufBytes{}, wordBytes{};
  u32 spc{};
};

// The room on the device of `shared` for slots of a Gpu like g (slotBytes, bufBytes, wordBytes from it)
Room roomFor(const Gpu& g, double budgetBytes, u32 maxF, bool allow5, double mulCost) {
  Room r;
  r.budget = budgetBytes;
  r.slotBytes = Stage2PolyRun::slotStride(g);
  r.bufBytes = allocBytes(Stage2PolyRun::bufDoubles(g) * sizeof(double));
  r.wordBytes = allocBytes(Stage2PolyRun::wordBytes(g));
  double const forSlots = budgetBytes - (BIG_BUFS + 0.5) * r.bufBytes - double(WORD_BUFS) * r.wordBytes - double(16 * MAX_F);
  u64 slots = forSlots > 0 ? u64(forSlots / r.slotBytes) : 0;
  u64 const maxAlloc = getMaxAllocSize(Stage2PolyRun::device(g));
  r.spc = maxAlloc ? u32(std::min<u64>(slots ? slots : 1, std::max<u64>(1, maxAlloc / r.slotBytes))) : u32(std::max<u64>(1, slots));
  const Args& args = Stage2PolyRun::args(g);
  if (auto it = args.flags.find("STAGE2_POLY_SPC"); it != args.flags.end()) {      // a test knob:  forces chunks
    r.spc = std::max<u32>(1, std::min<u32>(r.spc, u32(strtoul(it->second.c_str(), nullptr, 10))));
  }
  slots = std::min<u64>(slots, u64(r.spc) * MAX_CHUNKS);
  r.room = {.slots = slots, .maxF = maxF, .allow5 = allow5, .mulCost = mulCost, .log2N = Stage2PolyRun::log2N(g)};
  return r;
}

}

pm1::PolyRoom Stage2Poly::room(const Gpu& g) {
  if (!mode(*g.shared.args)) { return {}; }
#if defined(METAL_BACKEND)
  return {};
#else
  u32 const maxF = Stage2PolyRun::maxF(g);
  if (!maxF) { return {}; }
  double const budget = Stage2::deviceBudget(g.shared).bytes;
  // The FFT is not known before D is:  g's when it would do for a middling polynomial, else the NTT fftFor would take for one.  Its
  // slots are larger than g's by the ratio of the buffers, and a multiplication on it costs about the ratio of the sizes more (measured
  // on an RTX 4090 and 5090 against stage 1 on FP32+M31+M61:  1.4 for a size ratio of 1.45; the next NTT with the headroom is often
  // a power of two, the sizes in between having PFA middles)
  bool const own = !qualifies(g.fft, g.E, 240);
  double bytesRatio = 1, sizeRatio = 1;
  bool allow5 = !g.fft.NTT_GF31;          // GF(M31^2) has no 5th root of unity
  string ownSpec;
  if (own) {
    if (std::optional<FFTConfig> const f = fftFor(g.E, 240)) {
      bytesRatio = double(TOTAL_DATA_SIZE(*f, f->shape.width, f->shape.middle, f->shape.height, g.in_place64, g.in_place32, g.pad_size))
                 / double(Stage2PolyRun::bufDoubles(g));
      sizeRatio = double(f->shape.size()) / double(g.fft.shape.size());
      ownSpec = f->spec();
      allow5 = !f->NTT_GF31;
    } else {
      bytesRatio = sizeRatio = 1.25;      // none for 240 coefficients:  a smaller polynomial may still find one
    }
  }
  Room r = roomFor(g, budget / bytesRatio, maxF, allow5, sizeRatio);
  string ownNote;
  if (own) {
    char buf[128];
    snprintf(buf, sizeof(buf), "; %s assumed, slots %.2fx and multiplications %.2fx", ownSpec.empty() ? "an NTT" : ownSpec.c_str(),
             bytesRatio, sizeRatio);
    ownNote = " " + whyNot(g.fft, g.E, 240) + buf;
  }
  log("Stage 2 polynomial estimate: %s%s, slots of %.1f MB, room for %" PRIu64 " slots, F up to %u\n", g.fft.spec().c_str(),
      ownNote.c_str(), r.slotBytes * bytesRatio / double(1u << 20), r.room.slots, maxF);
  return r.room;
#endif
}

Stage2Result Stage2Poly::run(Gpu& g1, u64 B1, u64 B2, const vector<u32>& x, u32 D, u32 F) {
#if defined(METAL_BACKEND)
  (void) g1; (void) B1; (void) B2; (void) x; (void) D; (void) F;
  return {.status = Stage2Result::DECLINED, .why = "the polynomial stage 2 needs sub-buffers (not in the Metal build)"};
#else
  GpuCommon const shared = g1.shared;
  const Args& args = *shared.args;
  u64 const E = g1.E;
  u64 const x64 = res64(x);
  if (B1 < 5 || B2 <= B1 || B2 > (u64(1) << 32) - 8192) {
    return {.status = Stage2Result::DECLINED, .why = "stage 2 needs 5 <= B1 < B2 < 2^32 - 8192"};
  }
  if (x.size() != nWords(E) || isZero(x)) { return {.status = Stage2Result::DECLINED, .why = "bad stage 1 residue"}; }
  Memlock memlock{args.masterDir.empty() ? fs::current_path() : args.masterDir, args.uid.empty() ? to_string(args.device) : args.uid};

  auto const clearSamples = [&g1] { try { g1.readROE(); g1.readCarryStats(); } catch (...) {} };
  struct Restore {
    Gpu& g;
    u32 const wantROE;
    decltype(clearSamples)& clear;
    ~Restore() { clear(); g.wantROE = wantROE; }
  } const restore{g1, g1.wantROE, clearSamples};
  clearSamples();

  u32 const maxF = Stage2PolyRun::maxF(g1);
  if (!maxF) { return {.status = Stage2Result::DECLINED, .why = "too little local memory for the polynomial convolution"}; }

  // The savefile
  auto saverPtr = std::make_unique<Saver<P2State>>(E, 1000, 4);
  P2State saved = saverPtr->load();
  bool resume = !saved.acc.empty() && saved.B1 == B1 && saved.B2 == B2 && saved.x64 == x64 && saved.plan == pm1::PolyPlan::VERSION;
  if (!saved.acc.empty() && !resume) {
    log("Stage 2 savefile is for B1=%" PRIu64 " B2=%" PRIu64 " x=%016" PRIx64 " plan %u, not this polynomial stage 2: starting over\n",
        saved.B1, saved.B2, saved.x64, saved.plan);
  }
  if (resume && (!D || D == saved.D) && (!F || F == saved.M)) {
    D = saved.D;
    F = saved.M;
  } else if (resume) {
    log("Stage 2 savefile is for D=%u F=%u, not the D or F asked for: starting over\n", saved.D, saved.M);
    resume = false;
  }
  if (!saved.acc.empty() && !resume) {
    saverPtr.reset();
    Saver<P2State>::clear(E);
    saverPtr = std::make_unique<Saver<P2State>>(E, 1000, 4);
  }
  Saver<P2State>& saver = *saverPtr;

  // The FFT and the plan, together:  the room depends on the FFT's buffer size, the FFT's headroom on the plan's m
  std::unique_ptr<Gpu> own;
  Gpu* gp = &g1;
  pm1::Stage2Choice choice{};
  u64 slotCap = u64(-1);
  Room room;
  double budget0 = Stage2::deviceBudget(shared).bytes;
  bool const asked = D || F;      // D or F came from the caller (else the loop below may keep the D it chose on stage 1's FFT)
  for (int pass = 0; ; ++pass) {
    Gpu& g = *gp;
    room = roomFor(g, std::min(budget0, Stage2::deviceBudget(shared).bytes), maxF, !g.fft.NTT_GF31, 1.0);
    room.room.slots = std::min(room.room.slots, slotCap);
    choice = pm1::choosePoly(B1, B2, room.room, D, F);
    // On its own FFT the room can be smaller than estimated on stage 1's:  then any D that fits (a smaller m needs less headroom)
    if (!choice.D && own && !asked) { choice = pm1::choosePoly(B1, B2, room.room); }
    if (!choice.D) {
      char why[256];
      snprintf(why, sizeof(why), "no polynomial plan fits: %.2f GB of GPU memory allow %" PRIu64 " slots of %.1f MB (F up to %u)%s",
               std::max(0.0, room.budget) / double(1u << 30), room.room.slots, room.slotBytes / double(1u << 20), maxF,
               asked ? " for the D and F asked for" : "");
      log("Stage 2 declined: %s\n", why);
      return {.status = Stage2Result::DECLINED, .why = why};
    }
    u32 const mNow = pm1::polyM(choice.D);
    if (qualifies(g.fft, E, mNow)) { break; }
    if (own || pass > 2) {
      log("Stage 2 declined: FFT %s has no headroom for a polynomial of %u coefficients\n", g.fft.spec().c_str(), mNow);
      return {.status = Stage2Result::DECLINED, .why = "no NTT FFT with the headroom for the polynomial"};
    }
    std::optional<FFTConfig> fft = fftFor(E, mNow);
    if (!fft) {
      log("Stage 2 declined: no NTT FFT has the headroom for a polynomial of %u coefficients at %" PRIu64 "\n", mNow, E);
      return {.status = Stage2Result::DECLINED, .why = "no NTT FFT with the headroom for the polynomial"};
    }
    log("Stage 2 FFT %s (stage 1's %s %s)\n", fft->spec().c_str(), g1.fft.spec().c_str(), whyNot(g1.fft, E, mNow).c_str());
    own = Gpu::make(E, shared, *fft, {}, true, {});
    gp = own.get();
    D = choice.D;       // keep D; F may shrink with the larger slots
  }
  Gpu& g = *gp;
  D = choice.D;
  F = choice.F;
  pm1::PolyPlan const plan = pm1::planPoly(B1, B2, D, F);
  u64 const mulsTotal = plan.nMul() + plan.nWindows();
  log("Stage 2 polynomial B1=%" PRIu64 " B2=%" PRIu64 " on %s: D=%u m=%u F=%u P=%u, %u slots of %.1f MB in %u chunks, k %" PRIu64 "..%"
      PRIu64 " (%" PRIu64 " points, %" PRIu64 " windows), ~%" PRIu64 " multiplications; est. cost %.0f (%.0f per window's convolution)\n",
      B1, B2, g.fft.spec().c_str(), D, plan.m, F, plan.P, plan.nSlots(), room.slotBytes / double(1u << 20),
      (plan.nSlots() + room.spc - 1) / room.spc, plan.kBegin, plan.kEnd - 1, plan.nPoints(), plan.nWindows(), mulsTotal, choice.cost, choice.conv);

  std::optional<AllocTrac::Allowance> allowance;
  if (!args.maxAlloc) { allowance.emplace(shared.context->get(), size_t(std::max(0.0, room.budget)) + Stage2::RESERVE_BYTES); }

  std::unique_ptr<Stage2PolyRun> runPtr;
  try {
    runPtr = std::make_unique<Stage2PolyRun>(g, plan, x, room.spc);
  } catch (const std::bad_alloc&) {
    log("Stage 2 declined: the buffers could not be allocated\n");
    return {.status = Stage2Result::DECLINED, .why = "the buffers could not be allocated"};
  }
  Stage2PolyRun& s2 = *runPtr;
  Timer timer;
  if (u32 const bad = s2.memoryTest(); bad < plan.nSlots()) {
    log("EE stage 2: slot %u of %u is not usable\n", bad, plan.nSlots());
    return {.status = Stage2Result::DECLINED, .why = "a slot buffer does not hold its values"};
  }
  log("Stage 2 memory test of %u slots: %.1fs\n", plan.nSlots(), timer.reset());

  P2State state = resume ? saved : P2State{.exponent = E, .k = plan.kBegin, .B1 = B1, .B2 = B2, .D = D, .M = F,
                                           .plan = pm1::PolyPlan::VERSION, .x64 = x64, .nMul = 0, .acc = makeWords(E, 1), .elapsed = 0};
  if (resume) { log("Stage 2 resuming at k=%" PRIu64 " (%" PRIu64 " multiplications done)\n", state.k, state.nMul); }
  u32 nErrors = state.errors;
  std::mt19937_64 rng{std::random_device{}()};
  u64 const mulsBefore = state.nMul;
  Signal signal;
  int retries = 0;

  while (true) {
    bool ok = s2.buildPoly();
    if (ok) {
      s2.fillRing(state.k);
      s2.setAcc(state.acc);
      s2.roeReset();
      log("Stage 2 set up in %.1fs\n", timer.reset());
    }
    Timer sinceCheckpoint, sinceLog, sinceStart;
    u64 mulsAtLog = state.nMul;
    u64 const mulsAtStart = state.nMul;
    double elapsedAtStart = state.elapsed;
    u64 k = state.k;
    u64 nMul = state.nMul;
    auto const usPerMul = [&]() { return sinceStart.at() * 1e6 / double(std::max<u64>(1, nMul - mulsAtStart)); };
    u64 spotK = 0;
    vector<u32> spotWords;
    double convSecs = 0;
    u64 nConv = 0;

    while (ok) {
      bool const atEnd = k >= plan.kEnd;
      bool const stop = !atEnd && (signal.stopRequested() || (args.iters && nMul - mulsBefore >= u64(args.iters)));
      if (atEnd || stop || sinceCheckpoint.at() > CHECKPOINT_SECS) {
        vector<u32> a = s2.getAcc();
        if (isZero(a)) { log("EE stage 2: the accumulator is zero\n"); ok = false; break; }
        if (!s2.roeCheck()) { log("EE stage 2: ROE %.3f\n", s2.maxROE()); ok = false; break; }
        if (!s2.polyOK()) { ok = false; break; }
        if (!atEnd && !s2.chirpOK()) { ok = false; break; }
        if (!spotWords.empty() && !s2.pointOK(spotK, spotWords)) { ok = false; break; }
        spotWords.clear();
        double const elapsed = elapsedAtStart + sinceCheckpoint.at();
        state = P2State{.exponent = E, .k = k, .B1 = B1, .B2 = B2, .D = D, .M = F, .plan = pm1::PolyPlan::VERSION, .x64 = x64,
                        .nMul = nMul, .acc = a, .elapsed = elapsed, .errors = nErrors};
        saver.save(state);
        elapsedAtStart = elapsed;
        sinceCheckpoint.reset();
        retries = 0;
        if (atEnd) {
          log("Stage 2 done: %" PRIu64 " multiplications, %.0fs, %.1f us/mul, max ROE %.3f, ROE %s, acc %016" PRIx64 ", failed checks %u\n",
              nMul, elapsed, usPerMul(), s2.maxROE(), s2.roe().toString().c_str(), res64(a), nErrors);
          writeProgress(1);
          if (args.profile) { g.logTimeKernels(); }
          return {.status = Stage2Result::DONE, .acc = a, .nMul = nMul, .nErrors = nErrors};
        }
        if (stop) {
          log("Stage 2 stopped at k=%" PRIu64 " (%" PRIu64 " of ~%" PRIu64 " multiplications), %.1f us/mul, max ROE %.3f, ROE %s\n", k, nMul,
              mulsTotal, usPerMul(), s2.maxROE(), s2.roe().toString().c_str());
          if (args.profile) { g.logTimeKernels(); }
          return {.status = Stage2Result::STOPPED, .nMul = nMul, .nErrors = nErrors};
        }
      }
      u32 const n = u32(std::min<u64>(plan.P, plan.kEnd - k));
      u32 const nCarries = 4 * n + 2;
      if (s2.roeFull(nCarries) && !s2.roeCheck()) { log("EE stage 2: ROE %.3f\n", s2.maxROE()); ok = false; break; }
      s2.sampleROE((k - state.k < ROE_FIRST * u64(plan.P) || rng() % ROE_ONE_IN == 0) && !s2.roeFull(nCarries));
      bool const spot = spotWords.empty();
      if (spot) { spotK = k; }
      Timer convTimer;
      nMul += s2.window(k, n, k + n < plan.kEnd, spot ? &spotWords : nullptr);
      k += n;
      if (nConv < 4) { s2.finish(); convSecs += convTimer.at(); ++nConv; }

      if (sinceLog.at() > LOG_SECS) {
        s2.finish();
        double const secs = sinceLog.reset();
        u64 const done = nMul - mulsAtLog;
        mulsAtLog = nMul;
        log("Stage 2 k=%" PRIu64 " %5.2f%% %.0f us/mul, ETA %s, max ROE %.3f\n", k, 100.0 * nMul / mulsTotal,
            secs / std::max<u64>(done, 1) * 1e6, formatETA(secs / std::max<u64>(done, 1) * double(mulsTotal - nMul)).c_str(), s2.maxROE());
        writeProgress(double(nMul) / mulsTotal);
      }
      if (nConv == 4 && convSecs > 0) {
        log("Stage 2 timing: the first %" PRIu64 " windows (convolution + %u points each) took %.3fs each, %.1f us/mul over them\n",
            nConv, n, convSecs / nConv, usPerMul());
        convSecs = -1;
      }
    }

    ++nErrors;
    if (++retries > MAX_RETRIES) { throw "stage 2: too many errors"; }
    log("Stage 2 going back to k=%" PRIu64 " (retry %d)\n", state.k, retries);
  }
#endif
}
