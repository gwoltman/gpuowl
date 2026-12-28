// Copyright (C) Mihai Preda and George Woltman.

#include "Gpu.h"
#include "Proof.h"
#include "TimeInfo.h"
#include "Trig.h"
#include "state.h"
#include "Args.h"
#include "Signal.h"
#include "FFTConfig.h"
#include "Queue.h"
#include "Task.h"
#include "KernelCompiler.h"
#include "Saver.h"
#include "timeutil.h"
#include "TrigBufCache.h"
#include "fs.h"
#include "Sha3Hash.h"

#include <algorithm>
#include <limits>
#include <iomanip>
#include <sstream>
#include <array>
#include <cinttypes>
#include <cstring>

#define _USE_MATH_DEFINES
#include <cmath>
#include <bit>
#include <ranges>
#include <utility>

#ifndef M_PIl
#define M_PIl 3.141592653589793238462643383279502884L
#endif

#ifndef M_PI
#define M_PI 3.141592653589793238462643383279502884
#endif

#ifndef M_LN2l
#define M_LN2l 0.69314718055994530941723212145818L
#endif

#ifndef M_LN2
#define M_LN2 0.69314718055994530941723212145818
#endif

enum {
CARRY_LEN = 8
};

namespace {

u32 kAt(u32 H, u32 line, u32 col) { return (line + col * H) * 2; }

double weight(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return exp2l((long double)(extra(N, E, kAt(H, line, col) + rep)) / N);
}

double invWeight(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return exp2l(-(long double)(extra(N, E, kAt(H, line, col) + rep)) / N);
}

// MSVC does not truly support long double.  Use expm1 rather than exp2 and subtracting one.
double weightM1(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return expm1l(M_LN2l * (long double)(extra(N, E, kAt(H, line, col) + rep)) / N);
}

double invWeightM1(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return expm1l(M_LN2l * - (long double)(extra(N, E, kAt(H, line, col) + rep)) / N);
}

double boundUnderOne(double x) { return std::min(x, nexttoward(1, 0)); }

float weight32(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return float(exp2((double)(extra(N, E, kAt(H, line, col) + rep)) / N));
}

float invWeight32(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return float(exp2(-(double)(extra(N, E, kAt(H, line, col) + rep)) / N));
}

float weightM132(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return float(expm1(M_LN2 * (double)(extra(N, E, kAt(H, line, col) + rep)) / N));
}

float invWeightM132(u32 N, u64 E, u32 H, u32 line, u32 col, u32 rep) {
  return float(expm1(M_LN2 * - (double)(extra(N, E, kAt(H, line, col) + rep)) / N));
}

// A carry thread processes several PFA pairs. Only its initial row and two modular
// counters are variable; subsequent pairs use compile-time forward/backward steps.
// The upstream packed layout has different mode numbers from our integer-only
// NTT_WEIGHT_TABLE. Keep a separate key so saved type1 settings retain their meaning.
static int hybridWeightTableMode(const Args& args, const FFTConfig& fft) {
  const int mode = args.value("HYBRID_WEIGHT_TABLE", 0);
  if (mode < 0 || mode > 3) throw "HYBRID_WEIGHT_TABLE expects 0, 1, 2 or 3";
  return fft.isPfa() && (fft.shape.fft_type == FFT3261 || fft.shape.fft_type == FFT323161) ? mode : 0;
}

// A split weight table is private to carryFused.  Encode each option here
// once so host and kernel always agree, including for MUL3, ROE and LL.

// For j=x*B+b+L*r (mod R*L), r=(line-x*B-b)/L (mod R).
// Split the CRT representative as X(x)+Y(line) so a whole logical
// line shares a single row weight. One wrap removes a factor of two.
struct PfaAxes {
  u32 W,B,L,R,linv;
  PfaAxes(u32 w,u32 h,u32 radix): W(w),B(h/radix),L(W*B),R(radix),linv(1) {
    while (linv < R && u64(linv)*L%R!=1)++linv;
    if (linv>=R)throw "PFA axes require coprime lengths";
  }
  u32 column(u32 x) const {return x*B+L*((R-x*B%R)*linv%R);}
  u32 row(u32 g) const {return g%B+L*((g-g%B)%R*linv%R);}
};
struct H7Layout { int row = 0, crt = 0, weight = 0, axis = 0; };
static H7Layout h7Layout(const Args& args, const FFTConfig& fft) {
  const auto& a = fft.shape;
  int axis=0;
  if (a.width==512 && a.height==512 && hybridWeightTableMode(args,fft) &&
      ((a.fft_type==FFT323161 && (a.middle==6 || a.middle==7)) || (a.fft_type==FFT3261 && a.middle==9)))
    axis=args.value("AXIS_WEIGHT",0);
  if(axis<0 || axis>15)throw "AXIS_WEIGHT expects 0..15";
  if (a.fft_type != FFT323161 || a.width != 512 || (a.middle != 6 && a.middle != 7) || a.height != 512 ||
      hybridWeightTableMode(args, fft) != 3) return {0,0,0,axis};
  const int row = args.value("H7_ROW", 0), crt = args.value("H7_CRT", 0);
  if (row < 0 || row > 4 || crt < 0 || crt > 2) throw "Invalid H7_ROW or H7_CRT";
  int weight = args.value("H7_WEIGHT", 0);
  if (weight < 0 || weight > 7) throw "H7_WEIGHT expects 0..7";
  return {a.middle==7&&!axis?row:0, args.value("CRT_HYBRID_ORDER", 0) == 1 ? crt : 0, a.middle==7&&!axis?weight:0,axis};
}

static int carrySeedMode(const Args& args, const FFTConfig& fft, u32 nW) {
  if (hybridWeightTableMode(args, fft)) return 0; // Packed flags replace the separate seed table.
  const auto& shape = fft.shape;
  if (shape.width != 512 || shape.height != 512 ||
      !((shape.fft_type == FFT323161 && shape.middle == 6) || (shape.fft_type == FFT3261 && shape.middle == 9))) return 0;
  const int mode = args.value("PFA_CARRY_SEED", 0);
  if (mode < 0 || mode > 2) throw "PFA_CARRY_SEED expects 0, 1 or 2";
  return mode == 2 && nW > 8 ? 1 : mode;
}

static string carrySeedOption(const Args& args, const FFTConfig& fft, u32 nW) {
  const int mode = carrySeedMode(args, fft, nW);
  string options = mode ? " -DPFA_CARRY_SEED=" + to_string(mode) + " " : "";
  int table = hybridWeightTableMode(args, fft);
  const auto h7 = h7Layout(args, fft);
  for(auto key:{"CF_IN","CF_OUT"}) {
    const auto seq=args.value(key,0);
    if(seq && !args.value("PDL",0)) options+=" -D"+string(key)+"="+to_string(seq)+" ";
  }
  if (h7.weight) options += " -DH7_WEIGHT=" + to_string(h7.weight) + " ";
  if (h7.axis) options += " -DAXIS_WEIGHT="+to_string(h7.axis)+" ";
  if (h7.row) options += " -DH7_ROW=" + to_string(h7.row) + " ";
  const auto& a = fft.shape;
  if (a.fft_type == FFT323161 && a.width == 512 && a.height == 512 && (a.middle == 7 || a.middle == 6) && args.value("H7_CARRY", 0))
    options += " -DH7_CARRY=" + to_string(args.value("H7_CARRY",0)) + " ";
  if (h7.crt) options += " -DH7_CRT=" + to_string(h7.crt) + " ";
  if (table) options += " -DHYBRID_WEIGHT_TABLE=" + to_string(table) + " ";
  return options;
}

static void appendCarrySeeds(vector<double>& weights, u32 exponentRemainder, u32 width, u32 height, u32 groupWidth, u32 radix, bool storeWraps) {
  const u32 words = 2 * width * height;
  const u32 rowHeight = height / radix;
  const u32 rowLength = width * rowHeight;
  const auto inverse = [](u32 a, u32 modulus) {
    for (u32 k = 1; k < modulus; ++k) if (u64(a) * k % modulus == 1) return k;
    throw "PFA carry seed has no modular inverse";
  };
  const u32 rowInverse = inverse(rowLength % radix, radix);
  const auto shiftStep = [&](u32 q) {
    return u32((u64(words - exponentRemainder) * inverse(words % q, q) + q - 1) % q);
  };
  const u32 step31 = shiftStep(31), step61 = shiftStep(61);
  // Reproduce FRAC_BPW_HI/LO exactly with portable 64-bit division.
  const u64 numerator = u64(exponentRemainder) << 32;
  const u64 fixed = ((numerator / words << 32) | ((numerator % words << 32) / words)) - 1;
  const u32 lo = u32(fixed), hi = u32(fixed >> 32);
  const size_t offset = weights.size();
  weights.resize(offset + size_t(groupWidth) * height);
  for (u32 line = 0; line < height; ++line) {
    for (u32 lane = 0; lane < groupWidth; ++lane) {
      const u32 a = lane * rowHeight + line % rowHeight;
      const u32 row = (line % radix + radix - a % radix) * rowInverse % radix;
      const u32 word = 2 * (a + rowLength * row);
      // comboFracBits(word) - 1 is combined with the low word 0xffffffff.
      const u64 fraction = u64(word) * hi + ((u64(word) * lo) >> 32);
      const u32 quotient = u32((fraction + 0xfffffffeu) >> 32);
      const u64 s31 = (quotient + word % 31 * step31) % 31;
      const u64 s61 = (quotient + word % 61 * step61) % 61;
      u64 packed = u32(fraction - 2) | (s31 << 32) | (s61 << 37) | (u64(row) << 43);
      if (storeWraps) {
        // Bits 48..55 and 56..63 store pfaWeightsOf's two wrap decisions, one bit per pair.
        // The low 48 bits keep the same starting fraction, shifts and PFA row.
        const auto fracBits = [&](u32 k) {
          return u32(u64(k) * hi + ((u64(k) * lo) >> 32) - 1);
        };
        for (u32 i = 0; i < width / groupWidth; ++i) {
          const u32 x = lane + i * groupWidth;
          const u32 columnWord = 2 * x * rowHeight;
          const u32 b = x * rowHeight + line % rowHeight;
          const u32 ri = (line % radix + radix - b % radix) * rowInverse % radix;
          const u32 fp = fracBits(2 * (b + rowLength * ri));
          packed |= u64(fp > fracBits(columnWord)) << (48 + i);
          packed |= u64(u32(fp + hi) > hi) << (56 + i);
        }
      }
      memcpy(&weights[offset + size_t(line) * groupWidth + lane], &packed, sizeof(packed));
    }
  }
}

// Adapted from gwoltman/gpuowl db643c38 (NTT packed-table contribution).
// NTT_WEIGHT_TABLE: carryFused's weight shifts and flags, one u32 per pair of words at line * W + column, laid out as weight.cl
// describes.  mode 3 appends a second table for the second (forward weight) loop.  The FP32 wrap flags and, without PFA, the
// big-word flags repeat the kernels' own frac_bits arithmetic, so the table gives exactly what the kernels would compute.
static vector<u32> hybridWeightTable(FFTConfig fft, u64 E, u32 W, u32 H, u32 nW, bool nvidiaOpenCL, int mode, H7Layout h7) {
  u32 const N = 2u * W * H;
  u32 const groupWidth = W / nW;
  bool const has31 = fft.NTT_GF31, has61 = fft.NTT_GF61, wraps = fft.FFT_FP32;
  u32 const R = fft.shape.isPfa() ? fft.shape.pfaRadix() : 1;
  u32 const BH = H / R, L = W * BH, rem = u32(E % N);
  auto inverse = [](u32 a, u32 q) { for (u32 x = 1; x < q; ++x) { if (u64(a) * x % q == 1) { return x; } } throw "NTT weight inverse missing"; };
  u32 const linv = R == 1 ? 0 : inverse(L % R, R), r31 = inverse(N % 31, 31), r61 = inverse(N % 61, 61);
  u32 const e = std::countr_zero(N / R) + 1;    // carryFused's log2_NWORDS + 1
  auto ceilPart = [&](u32 word) { u64 v = u64(word) * rem; return v / N + (v % N != 0); };
  auto rotation = [&](u32 word, u32 q, u32 inv) { return u32((ceilPart(word) % q + q - u64(word % q) * (rem % q) * inv % q) % q); };
  auto adjust = [](u32 v, u32 q) { return v > q ? v - q : v; };     // adjust_m31/m61_weight_shift

  // FRAC_BPW_HI / FRAC_BPW_LO and fracBits as in clDefines and weight.cl
  u64 const bpw = (u64((u64(E % N) << 32) / N) << 32) + (((u64(E % N) << 32) % N) << 32) / N - 1;
  u32 const hi = u32(bpw >> 32), lo = u32(bpw);
  bool const pow2 = !(N & (N - 1));
  auto fracBits = [&](u32 i) { return pow2 ? i * (hi + 1) - 1 : i * hi + u32((u64(i) * lo) >> 32) - 1; };

  const PfaAxes axes(W,H,R);
  vector<u32> table(mode == 3 ? N : N / 2);
  for (u32 line = 0; line < H; ++line) {
    for (u32 x = 0; x < W; ++x) {
      u32 const a = x * BH + line % BH;
      u32 const pair = R == 1 ? x * H + line : a + L * ((line % R + R - a % R) * linv % R);
      u32 const word = 2 * pair;
      bool big0, big1, wrap = false, wrap1 = false;
      if (R == 1) {
        // carryFused's frac_bits for its i-th pair, then the tests of its two weight loops
        u32 const lowMe = x % groupWidth, i = x / groupWidth;
        u32 const frac = fracBits((lowMe * H + line) * 2) + 0xFFFFFFFF + i * (hi + fracBits(groupWidth * H * 2 - 1));
        u32 const base = fracBits(lowMe * H * 2) +
                         (nvidiaOpenCL ? fracBits(line % 64 * 2) + fracBits(line / 64 * 64 * 2) : fracBits(line * 2));
        big0 = frac + hi <= hi;
        big1 = frac + hi >= -hi;
        if (wraps) { wrap = frac > base; wrap1 = frac + hi > hi; }
      } else {
        big0 = ceilPart(word + 1) > ceilPart(word);
        big1 = ceilPart(word + 2) > ceilPart(word + 1);
        if (wraps) { wrap = fracBits(word) > fracBits(2 * x * BH); wrap1 = fracBits(word) + hi > hi; }
        if (wraps && h7.axis) {
          const u32 X=2*axes.column(x),Y=2*axes.row(line);
          wrap=ceilPart(X)+ceilPart(Y)>ceilPart(X+Y);
          if(h7.axis&2)wrap1=ceilPart(X+1)+ceilPart(Y)>ceilPart(X+Y+1);
        }    // pfaWeightsOf's tests
      }
      // Shifts as shr amounts: the inverse weight (with log2_NWORDS + 1) in the first loop, the weight in the second
      u32 const k31[2] = {has31 ? rotation(word, 31, r31) : 0, has31 ? rotation(word + 1, 31, r31) : 0};
      u32 const k61[2] = {has61 ? rotation(word, 61, r61) : 0, has61 ? rotation(word + 1, 61, r61) : 0};
      u32 inv31[2], fwd31[2], inv61[2], fwd61[2];
      for (u32 w = 0; w < 2; ++w) {
        inv31[w] = has31 ? adjust(k31[w] + e, 31) : 0; fwd31[w] = has31 ? 31 - k31[w] : 0;
        inv61[w] = has61 ? adjust(k61[w] + e, 61) : 0; fwd61[w] = has61 ? 61 - k61[w] : 0;
      }
      // The normal inverse amount is in 1..31.  Rotate one less to
      // multiply this residue by two, only for the reverse CRT formula.
      if (h7.crt) { --inv31[0]; --inv31[1]; }
      // Bits 20..22 are free in both halves of the three-field table.
      const u32 row = (h7.row == 1 || h7.row == 2) ? pair / L : 0;
      // Duplicate the two FP adjustment bits in unused slots. In
      // particular the first one is already aligned with a float exponent.
      u32 const adjustBits = h7.weight ? (u32(wrap)<<23) | (u32(wrap1)<<24) : 0;
      u32 cross=0;
      if((h7.axis&1) && W==512 && H==3072 && has31 && has61){
        const u32 y=line%1024,g=line%3,x0=x*1024;
        const u32 X=2*(x0+524288*((g+3-x0%3)*2%3));
        const u32 Y=2*(y+524288*((3-y%3)*2%3));
        cross=u32(ceilPart(X)+ceilPart(Y)>ceilPart(X+Y))<<21;
      }
      u32 const flags = cross | adjustBits | (row << 20) | (u32(big0) << 10) | (u32(wrap) << 12) | (u32(wrap1) << 13);
      u32 first = inv31[0] | (inv31[1] << 5) | flags | (u32(big1) << 11) | (inv61[0] << 14) | (inv61[1] << 26);
      if (mode != 3 && !has61) { first |= (fwd31[0] << 14) | (fwd31[1] << 27); }
      if (mode != 3 && !has31) { first |= (fwd61[0] << 20) | fwd61[1]; }
      table[line * W + x] = first;
      if (mode == 3) { table[N / 2 + line * W + x] = fwd31[0] | (fwd31[1] << 5) | flags | (fwd61[0] << 14) | (fwd61[1] << 26); }
    }
  }
  return table;
}

Weights genWeights(FFTConfig fft, u64 E, u32 W, u32 H, u32 nW, bool nvidiaGpu, int nttTable, int carrySeeds, int hybridTable, H7Layout h7) {
  if (nttTable < 0 || nttTable > 2) throw "NTT_WEIGHT_TABLE must be 0, 1 or 2";
  u32 const N = 2u * W * H;
  u32 const groupWidth = W / nW;
  if (nttTable && fft.shape.fft_type == FFT3161) {
    Weights result{};
    // Two u32 halves of N/2 entries each, one entry per pair of digits.  The first half is read before the carry
    // wait, the second after it.  With one shared entry the compiler keeps the first loop's decoded shifts live
    // across the wait to reuse them (on ROCm carryFused went from 84 to 172 VGPRs on gfx906); two halves give it
    // nothing to reuse, and each half is stored ready to use, so neither loop adjusts a shift.
    result.weightsIF.resize(nttTable == 2 ? N / 2 : N / 4); // mode1: 2 bytes/word; mode2: 4 bytes/word
    u32 const R=fft.shape.isPfa()?fft.shape.pfaRadix():1;
    u32 const BH=H/R, L=W*BH, rem=u32(E%N);
    auto inverse=[](u32 a,u32 q) { for(u32 x=1;x<q;++x)if(u64(a)*x%q==1)return x;throw "NTT weight inverse missing"; };
    u32 const linv=R==1?0:inverse(L%R,R), r31=inverse(N%31,31), r61=inverse(N%61,61);
    u32 const e=std::countr_zero(N/R)+1;  // carryFused's log2_NWORDS + 1
    auto ceilPart=[&](u32 word) { u64 v=u64(word)*rem;return v/N+(v%N!=0); };
    auto rotation=[&](u32 word,u32 q,u32 inv) { return u32((ceilPart(word)%q+q-u64(word%q)*(rem%q)*inv%q)%q); };
    auto adjust=[](u32 v,u32 q) { return v>q?v-q:v; };  // adjust_m31/m61_weight_shift
    // Preserve the double vector's object representation without type-punning stores.
    auto store=[&](u32 index,u32 value) {
      memcpy(reinterpret_cast<unsigned char*>(result.weightsIF.data())+sizeof(u32)*index,&value,sizeof(value));
    };
    for(u32 line=0;line<H;++line)for(u32 x=0;x<W;++x) {
      u32 const a=x*BH+line%BH;
      u32 const pair=R==1?x*H+line:a+L*((line%R+R-a%R)*linv%R);
      u32 const word=2*pair;
      u32 const k0=rotation(word,31,r31), k1=rotation(word+1,31,r31), m0=rotation(word,61,r61), m1=rotation(word+1,61,r61);
      u32 const b0=ceilPart(word+1)>ceilPart(word), b1=ceilPart(word+2)>ceilPart(word+1);
      // Physical line/column order gives adjacent GPU lanes adjacent 32-bit loads.
      if (nttTable == 1) {
        store(line*W+x,k0|(k1<<5)|(m0<<10)|(m1<<16)|(b0<<22)|(b1<<23));
        continue;
      }
      // First half: the inverse weight shifts with log2_NWORDS + 1 added and adjusted, and both big-word flags.
      store(line*W+x,adjust(k0+e,31)|(adjust(k1+e,31)<<5)|(adjust(m0+e,61)<<10)|(adjust(m1+e,61)<<16)|(b0<<22)|(b1<<23));
      // Second half: the weight shifts as right shifts, shl(x, k) == shr(x, q - k), and the first word's big-word flag.
      store(N/2+line*W+x,(31-k0)|((31-k1)<<5)|((61-m0)<<10)|((61-m1)<<16)|(b0<<22));
    }
    return result;
  }


  vector<double> weightsConstIF;
  vector<double> weightsIF;

  // PFA hybrids (see pfaWeights in weight.cl): the weights of word 2 * x * BH for x < W (scaled as the per-thread weights below),
  // then those of word 2 * (b + L * r) minus one at W + b + BH * r, for the R rows of L = W * BH pairs.  The weight functions take
  // the word number k as "line" k / 2 of column 0.
  bool const pfa = fft.isPfa();
  u32 const pfaR = fft.shape.pfaRadix(), pfaBH = H / pfaR, pfaL = W * pfaBH;
  auto pfaK = [&](u32 i) { return i < W ? i * pfaBH : i - W - (i - W) / pfaBH * pfaBH + (i - W) / pfaBH * pfaL; };  // word k / 2 of entry i

  if (fft.FFT_FP64 && pfa) {
    for (u32 i = 0; i < W; ++i) {
      weightsIF.push_back(2 * boundUnderOne(invWeight(N, E, H, pfaK(i), 0, 0)));
      weightsIF.push_back(2 * weight(N, E, H, pfaK(i), 0, 0));
    }
    for (u32 i = W; i < W + H; ++i) {
      weightsIF.push_back(invWeightM1(N, E, H, pfaK(i), 0, 0));
      weightsIF.push_back(weightM1(N, E, H, pfaK(i), 0, 0));
    }
    // Unused with PFA, but the stock weight code is still compiled and reads it
    if (nvidiaGpu) { weightsConstIF.resize(2 * (64 + H / 64 + 1)); }
  }
  else if (fft.FFT_FP64) {
    // Inverse + Forward
    for (u32 thread = 0; thread < groupWidth; ++thread) {
      auto iw = invWeight(N, E, H, 0, thread, 0);
      auto w = weight(N, E, H, 0, thread, 0);
      weightsIF.push_back(2 * boundUnderOne(iw));
      weightsIF.push_back(2 * w);
    }

    // the group order matches CarryA/M (not fftP/CarryFused).
    for (u32 gy = 0; gy < H; ++gy) {
      weightsIF.push_back(invWeightM1(N, E, H, gy, 0, 0));
      weightsIF.push_back(weightM1(N, E, H, gy, 0, 0));
    }

    // nVidia GPUs have a fast constant cache that only works on buffer sizes less than 64KB.  Create two smaller buffers
    // that can be used to create the large group order buffer with a single multiply.
    if (nvidiaGpu) {
      for (u32 gy = 0; gy < 64; ++gy) {
        weightsConstIF.push_back(invWeightM1(N, E, H, gy, 0, 0));
        weightsConstIF.push_back(weightM1(N, E, H, gy, 0, 0));
      }
      for (u32 gy = 0; gy < H; gy += 64) {
        weightsConstIF.push_back(invWeightM1(N, E, H, gy, 0, 0));
        weightsConstIF.push_back(weightM1(N, E, H, gy, 0, 0));
      }
    }
  }

  else if (fft.FFT_FP32) {
    vector<float> weightsConstIF32;
    vector<float> weightsIF32;
    if (pfa) {
      for (u32 i = 0; i < W; ++i) {
        weightsIF32.push_back(invWeight32(N, E, H, pfaK(i), 0, 0) * 281474976710656.0f);
        weightsIF32.push_back(weight32(N, E, H, pfaK(i), 0, 0) * 0.000000059604644775390625f);
      }
      for (u32 i = W; i < W + H; ++i) {
        weightsIF32.push_back(invWeightM132(N, E, H, pfaK(i), 0, 0));
        weightsIF32.push_back(weightM132(N, E, H, pfaK(i), 0, 0));
      }
    } else {
    // Inverse + Forward
    for (u32 thread = 0; thread < groupWidth; ++thread) {
      auto iw = invWeight32(N, E, H, 0, thread, 0) ;
      auto w = weight32(N, E, H, 0, thread, 0) ;
      // Weights are scaled by 2^-24 and 2^48 so that multiplicaton by 1/epsilon does not generate infinty results (width and height variant 2).
      iw = iw * 281474976710656.0f;
      w = w * 0.000000059604644775390625f;
      weightsIF32.push_back(iw);
      weightsIF32.push_back(w);
    }

    // the group order matches CarryA/M (not fftP/CarryFused).
    for (u32 gy = 0; gy < H; ++gy) {
      weightsIF32.push_back(invWeightM132(N, E, H, gy, 0, 0));
      weightsIF32.push_back(weightM132(N, E, H, gy, 0, 0));
    }
    }

    // nVidia GPUs have a fast constant cache that only works on buffer sizes less than 64KB.  Create two smaller buffers
    // that can be used to create the large group order buffer with a single multiply.
    if (nvidiaGpu) {
      for (u32 gy = 0; gy < 64; ++gy) {
        weightsConstIF32.push_back(invWeightM132(N, E, H, gy, 0, 0));
        weightsConstIF32.push_back(weightM132(N, E, H, gy, 0, 0));
      }
      for (u32 gy = 0; gy < H; gy += 64) {
        weightsConstIF32.push_back(invWeightM132(N, E, H, gy, 0, 0));
        weightsConstIF32.push_back(weightM132(N, E, H, gy, 0, 0));
      }
    }

    // Copy the float vectors to the double vectors
    weightsIF.resize(weightsIF32.size() / 2);
    memcpy((double *) weightsIF.data(), weightsIF32.data(), weightsIF32.size() * sizeof(float));
    weightsConstIF.resize(weightsConstIF32.size() / 2);
    memcpy((double *) weightsConstIF.data(), weightsConstIF32.data(), weightsConstIF32.size() * sizeof(float));
  }

  if (carrySeeds) {
    assert(fft.FFT_FP32 && pfa && weightsIF.size() == W + H);
    appendCarrySeeds(weightsIF, u32(E % N), W, H, groupWidth, pfaR, carrySeeds == 2);
  }
  if (hybridTable) {
    assert(!carrySeeds && fft.FFT_FP32 && pfa && weightsIF.size() == W + H);
    vector<u32> const table = hybridWeightTable(fft, E, W, H, nW, false, hybridTable, h7);
    size_t const start = weightsIF.size();
    weightsIF.resize(start + (table.size() + 1) / 2);
    memcpy(weightsIF.data() + start, table.data(), table.size() * sizeof(u32));
    if (h7.axis) {
      const PfaAxes axes(W,H,pfaR);
      // Preserve the legacy prefix for plain carry, proof and check kernels.
      const auto off=weightsIF.size();
      weightsIF.resize(off+2*W+H);
      auto storeAxis=[&](u32 i, float a,float b){
        float data[2]={a,b};
        memcpy(&weightsIF[off+i],data,sizeof(data));
      };
      for(u32 x=0;x<W;++x)for(u32 j=0;j<2;++j) {
        const u32 a=axes.column(x);
        storeAxis(x+W*j,invWeight32(N,E,H,a,0,j)*0x1p48f,weight32(N,E,H,a,0,j)*0x1p-24f);
      }
      for(u32 line=0;line<H;++line) {
        const u32 b=axes.row(line);
        if(h7.axis&4)storeAxis(2*W+line,invWeight32(N,E,H,b,0,0),weight32(N,E,H,b,0,0));
        else storeAxis(2*W+line,invWeightM132(N,E,H,b,0,0),weightM132(N,E,H,b,0,0));
      }
    }
    if (h7.row == 2 || h7.row == 3) {
      // Seven row factors for the same line fit in one aligned 64-byte
      // region. Preserve the original factors for the other kernels.
      const size_t base = weightsIF.size();
      weightsIF.resize(base + 8 * 512);
      for (u32 b = 0; b < 512; ++b)
        for (u32 r = 0; r < 7; ++r)
          memcpy(&weightsIF[base + 8 * b + r], &weightsIF[W + b + 512 * r], sizeof(double));
    }
  }
  return Weights{.weightsConstIF=weightsConstIF, .weightsIF=weightsIF};
}

string toLiteral(i32 value) { return to_string(value); }
string toLiteral(u32 value) { return to_string(value) + 'u'; }
[[maybe_unused]] string toLiteral(long value) { return to_string(value) + "ll"; }
[[maybe_unused]] string toLiteral(unsigned long value) { return to_string(value) + "ull"; }
[[maybe_unused]] string toLiteral(long long value) { return to_string(value) + "ll"; }
[[maybe_unused]] string toLiteral(unsigned long long value) { return to_string(value) + "ull"; }

template<typename F>
string toLiteral(F value) {
  std::ostringstream ss;
  ss << std::setprecision(numeric_limits<F>::max_digits10) << value;
  if (sizeof(F) == 4) ss << "f";
  string s = std::move(ss).str();

  // verify exact roundtrip
  [[maybe_unused]] F back = 0;
  sscanf(s.c_str(), (sizeof(F) == 4) ? "%f" : "%lf", &back);
  assert(back == value);
  
  return s;
}

template<typename T>
string toLiteral(const vector<T>& v) {
  assert(!v.empty());
  string s = "{";
  for (auto x : v) {
    s += toLiteral(x) + ",";
  }
  s += "}";
  return s;
}

template<typename T, size_t N>
string toLiteral(const std::array<T, N>& v) {
  string s = "{";
  for (T x : v) {
    s += toLiteral(x) + ",";
  }
  s += "}";
  return s;
}

string toLiteral(const string& s) { return s; }

[[maybe_unused]] string toLiteral(float2 cs) { return "U2("s + toLiteral(cs.first) + ',' + toLiteral(cs.second) + ')'; }
[[maybe_unused]] string toLiteral(double2 cs) { return "U2("s + toLiteral(cs.first) + ',' + toLiteral(cs.second) + ')'; }
[[maybe_unused]] string toLiteral(int2 cs) { return "U2("s + toLiteral(cs.first) + ',' + toLiteral(cs.second) + ')'; }
[[maybe_unused]] string toLiteral(uint2 cs) { return "U2("s + toLiteral(cs.first) + ',' + toLiteral(cs.second) + ')'; }
[[maybe_unused]] string toLiteral(ulong2 cs) { return "U2("s + toLiteral(cs.first) + ',' + toLiteral(cs.second) + ')'; }

template<typename T>
string toDefine(const string& k, const T& v) { return " -D"s + k + '=' + toLiteral(v); }

template<typename T>
string toDefine(const T& vect) {
  string s;
  for (const auto& [k, v] : vect) { s += toDefine(k, v); }
  return s;
}

constexpr bool isInList(const string& s, initializer_list<string> list) {
  for (const string& e : list) { if (e == s) { return true; }}
  return false;
}

// Capacity of the ROE and carry statistics sample buffers; passed to the kernels as STATS_SIZE so they stop recording when full.
enum {
ROE_SIZE = 100000,
CARRY_SIZE = 100000
};


// Height controls are compile options of one arithmetic field, not all kernels.
// The unsuffixed setting remains the fallback, including for combined-field carry.
static bool isFieldHeightKey(const string& key) {
  for (const string base : {"HOIST_H", "SHUFL_BYTES_H"})
    for (const string field : {"31", "61", "32", "64"})
      if (key == base + field) return true;
  return false;
}

static string fieldHeightDefines(const Args& args, const string& shape, const string& field) {
  auto config = args.flags;
  if (auto it = args.perFftConfig.find(shape); it != args.perFftConfig.end())
    config.insert(it->second.begin(), it->second.end());
  string options;
  for (const string base : {"HOIST_H", "SHUFL_BYTES_H"}) {
    auto it = field.empty() ? config.end() : config.find(base + field);
    if (it == config.end()) it = config.find(base);
    if (it != config.end()) options += toDefine(base, it->second);
  }
  return options;
}

// Any setting adjusted here for this FFT or device (INPLACE, TAIL_KERNELS, WMUL, LDSPAD_W, L2_STRIPING, MULTI_Q, GRAPHS...) is changed
// only in the local config and in the out-parameters.  args is const: writing such a change back into args.flags would carry it into
// every later Gpu, e.g. once -tune timed a PFA FFT (which turns L2_STRIPING off) every later timing would also run without L2_STRIPING.
string clDefines(const Args& args, cl_device_id id, FFTConfig fft, u32 nW, u32 nH, const vector<KeyVal>& extraConf, u64 E, bool doLog,
                 bool &tail_single_wide, bool &tail_single_kernel, u32 &in_place, u32 &pad_size, u32 &wmul,
                 u32 &multi_q, u32 &fieldQueueLayout, u32 &l2_striping, u32 (&tail_split)[4], u32 &carry_split, bool &graphs, bool &zero_q) {
  map<string, string> config;

  // Highest priority is the requested "extra" conf
  config.insert(extraConf.begin(), extraConf.end());

  // Next, args config
  config.insert(args.flags.begin(), args.flags.end());

  // Lowest priority: the per-FFT config if any
  if (auto it = args.perFftConfig.find(fft.shape.spec()); it != args.perFftConfig.end()) {
    // log("Found %s\n", fft.shape.spec().c_str());
    config.insert(it->second.begin(), it->second.end());
  }

  // Default value for -use options that must also be parsed in C++ code
#ifdef CUDA_BACKEND
  // Early PDL notification with repeated child graphs failed full-residue
  // validation on sm_120. Keep PDL itself, with its original late notification.
  // Apply this to manual settings too, not only candidates generated by -tune.
  auto requestedValue = [&](const char* key, int fallback) {
    auto const it = config.find(key);
    return it == config.end() ? fallback : atoi(it->second.c_str());
  };
  if (requestedValue("PDL", 0)) {
    // Mutable data must use explicit coherent loads while kernels overlap.
    // Default const-pointer loads can become ld.global.nc. These modes failed
    // full-residue checks with PDL on sm_120; .cg/.cs/.lu loads pass. Preserve
    // the three higher digits, which access immutable twiddle tables.
    int loads = requestedValue("LOADS", 0), originalLoads = loads;
    for (int place : {1, 10}) {
      int const mode = (loads / place) % 10;
      if (mode < 2 || mode > 4) loads += (4 - mode) * place;
    }
    config["LOADS"] = to_string(loads);
    if (doLog && loads != originalLoads) log("PDL requires coherent data loads; changing LOADS=%d to %d.\n", originalLoads, loads);
  }
  if (requestedValue("PDL", 0) && requestedValue("PDL_EARLY", 0) &&
      requestedValue("GRAPHS", 1) && requestedValue("GRAPH_BATCH", 1) > 1) {
    config["PDL_EARLY"] = "0";
    if (doLog) log("PDL_EARLY=1 is incompatible with repeated graphs; using PDL_EARLY=0.\n");
  }
#endif
  tail_single_wide = false, tail_single_kernel = true;         // Default tailSquare is double-wide in one kernel
  zero_q = false;
  // Default is in-place: 1 (nVidia friendly layout) for nVidia, 2 (AMD friendly layout) for wave32 AMD (RDNA); not in-place for the others,
  // including wave64 AMD (Radeon VII, where George found nothing as good as INPLACE=0).  Must match base.cl and -tune's default.
  in_place = isNvidiaGpu(id) ? 1 : isAmdGpu(id) && getAmdWavefrontWidth(id) == 32 ? 2 : 0;
  wmul = 2;                                             // Default is carryFused processes two lines at a time
  pad_size = isAmdGpu(id) ? 256 : 0;                    // Default is 256 bytes for AMD, 0 for others

  // Validate -use options.  Keys that act only in the CUDA build are listed here rather than in the list below, so that the
  // OpenCL build can say that they do nothing instead of silently ignoring them.
  initializer_list<string> const cudaOnlyKeys = {
                              "GRAPHS",
                              "GRAPH_PRIORITY", "GRAPH_ORDER", // Host-side repeated-graph scheduling
                              "L1CUDA",
                              "L2PERSIST",              // CUDA: bitmask of buffers to mark for persisting L2 (1=buf1, 2=trig, 4=carryShuttle)
                              "NVRTC_NTT_MIDDLE31", "NVRTC_NTT_MIDDLE61",
                              "NVRTC_NTT_TAIL31", "NVRTC_NTT_TAIL61", "NVRTC_NTT_CARRY",
                              "L2PERSISTPCT",           // CUDA: % (0-100) of device's max persisting L2 cache size to reserve, default 100
                              "PDL",                    // CUDA, sm_90+: programmatic dependent launch
                              "PTX_VERSION",            // CUDA, undocumented: relabel the PTX for an older driver's JIT (see clwrap_cuda.cpp)
                              "SMEM_SPILL"              // CUDA, sm_75+: register limits spill to shared memory
                            };
  // These keys may be undocumented in help because they are either deprecated, experimental, or developer-only.
  initializer_list<string> const hiddenKeys = {
                              "TUNE_PRESETS", "TUNE_REUSE", // Host-only tuner policy control
                              "FIELD_QUEUES",
                              "CARRY_FAST2", "DFT7_DOT31", "DIF61", "WIN9_61", "CF_IN", "CF_OUT", "XBUF31", "XBUF32",
                              "XBUF61", "L2RATIO","L2BASE", "LAYOUT32", "LAYOUT61", "QROT61", "WEAVE32", "WEAVE61",
                              "WIDE_MID", "NINE_MAD", "FASTFP", "EVEN31", "SIX61", "SIX31", "FOLD61_LEA", "GROUP_SYNC",
                              "FASTBITS", "AXIS_WEIGHT", "QR25", "UINT_MUL61", "TW_RAW31", "PFA_LINEAR", "PFA_SLAB", "H7_ROW", "H7_CRT",
                              "H7_WIN31", "H7_WIN61", "H7_X32", "H7_X31", "H7_X61", "H7_CARRY", "H7_WEIGHT", "H7_LINK",
                              "H7_LT", "H7_LO", "H7_STORE32", "H7_STORE31", "H7_STORE61", "H7_SIDE", "H7_SHARED", "PAIR61",
                              "GF61_NARROW", "GF61_SPLIT", "WIDE_SHUFFLE", "DISABLE_MUL64", "ENABLE_ALT_MUL64", "ENABLE_MAD64",
                              "GF61_TW4", "GF31_FSHR", "GF31_CENTER", "GF31_IMAD", "GF31_SQUARE", "GF61_ROT", "GF61_CROSS",
                              "PFA_CARRY_SEED", "HYBRID_WEIGHT_TABLE", "PFA3_FOLD31", "PFA3_FOLD61", "PFA9_FOLD61",
                              "TAIL_MIXED31", "TAIL_FACTORED_PAIR31", "CRT_HYBRID_ORDER", "CARRY_FOLD3261",
                              "SCALE61_DOT7", "VECTORPAD61", "VECTOR_EXCHANGE61",
                              "SCALE31_FOLD",
                              "SCALE31_PFA",
                              "SCALE31_SMALL",
                              "SCALE61_BXLOAD",
                              "FIELD_LOAD31", "FIELD_LOAD61",
                              "PDL_EARLY","GRAPH_TAIL","GRAPH_BATCH","PFA_QLOAD","SCALE61_PFA","BIAS61","SCALE61_FOLD","SCALE61_SMALL","SCALE61_MUL","PFA_TABLE31","PFA_TABLE61","PFA_DEFER61","PFA_TABLE_IN","PFA_TABLE_OUT","NTT_WEIGHT_TABLE","NTT_TRANSPOSE31","NTT_TRANSPOSE61","INPLACE_TILE","INPLACE_TILE31","INPLACE_TILE61","TUNE_EXP","BIGLIT",                 // Deprecated
                              "ENABLE_SUBBARRIER",      // Experimental, nVidia: LDSbar syncs only its sub-workgroup, 1 = each, 2 = four in pairs (see base.cl)
                              "NONTEMPORAL",            // Deprecated
			      "HOIST_W","HOIST_H",
                              "HOIST_H31", "HOIST_H61", "HOIST_H32", "HOIST_H64",
                              "SHUFL_BYTES_H31", "SHUFL_BYTES_H61", "SHUFL_BYTES_H32", "SHUFL_BYTES_H64",
                              "BCAST_SLOT_W","BCAST_SLOT_H",   // Experimental, FFT variant 2: broadcast the f > 1 twiddles through a private LDS slot (see base.cl)
                              "TAIL_RELABEL",           // Experimental, single-wide FP64 tailSquare: the partner line's lanes relabeled instead of reverseLine (see tailsquare.cl)
                              "DD_TRIG",                // Experimental, FP64-only FFTs: tabMul twiddles as hi + lo (see fftbase.cl)
                              "SHUFL_BYTES_W","SHUFL_BYTES_H",   // Bytes per LDS transpose step of fft_WIDTH/fft_HEIGHT (-tune sweeps them)
                              "FUSE_WEIGHT_BUTTERFLY",  // -tune sweeps it
                              "OLD_FENCE",              // -tune sweeps it on nVidia (see the OLD_FENCE check below)
			      "LDSPAD_W","LDSPAD_H",
			      "LDSSWIZ_W","LDSSWIZ_H",
			      "L2_STRIPING",
                              "TAIL_SPLIT",             // Launch each tail kernel as this many dispatches (see Gpu::replay_one)
                              "CARRY_SPLIT",            // Launch carryFused as this many dispatches (see Gpu::runCarryFused)
			      "MIDDLE_CHAIN31",
                              "MIDDLE_CHAIN61",
                              "CS_FENCE",               // Device-scope fences in carryFused's hand-offs (see carryfused.cl).  Required for Intel Arc GPUs.
                              "CS_ATOMIC",              // Experimental: carryFused's carry shuttle accessed with atomics (see carryfused.cl)
                              "CS_RING"                 // Experimental: carryFused's carry shuttle as a ring of this many groups' slots (see carryfused.cl)
                            };
  for (const auto& [k, v] : config) {
    if (isFieldHeightKey(k)) {
      bool const valid = k.starts_with("HOIST_H") ? (v == "0" || v == "1" || v == "2" || v == "3")
                                                 : (v == "4" || v == "8" || v == "16");
      if (!valid) throw k + " has an invalid height-transform setting";
    }
    bool const isCudaOnly = isInList(k, cudaOnlyKeys);
    bool const isHidden = isInList(k, hiddenKeys);
    bool const isValid = isCudaOnly || isHidden || Args::isRegisterKey(k) || Args::isRadixKey(k) || isInList(k, {
                              "FAST_BARRIER",
                              "STATS",
                              "IN_SIZEX",
                              "IN_WG",
                              "OUT_SIZEX",
                              "OUT_WG",
                              "UNROLL_H",
                              "UNROLL_W",
                              "ZEROHACK_H",
                              "ZEROHACK_W",
                              "NO_ASM",
                              "NO_INT128",
                              "DEBUG",
                              "CARRY64",
                              "INPLACE",
                              "PAD",
                              "MIDDLE_IN_LDS_TRANSPOSE",
                              "MIDDLE_OUT_LDS_TRANSPOSE",
                              "TAIL_KERNELS",
                              "TAIL_TRIGS",
                              "TAIL_TRIGS31",
                              "TAIL_TRIGS32",
                              "TAIL_TRIGS61",
                              "TABMUL_CHAIN",
                              "TABMUL_CHAIN31",
                              "TABMUL_CHAIN32",
                              "TABMUL_CHAIN61",
                              "MODM31",
                              "LOADS","STORES",
                              "WMUL",
                              "MULTI_Q",
                              "SLEEP_WAIT"
                            });
    if (k == "TRY_LDS_CARVEOUT") {
      // Not a -use key: the CUDA build reads it from the environment (clwrap_cuda.cpp)
#if CUDA_BACKEND
      log("Warning: TRY_LDS_CARVEOUT is not a -use key; set it as an environment variable instead\n");
#else
      log("Warning: TRY_LDS_CARVEOUT is not a -use key; it is an environment variable of the CUDA build, and has no effect in this OpenCL build\n");
#endif
    } else if (!isValid) {
      log("Warning: unrecognized -use key '%s'\n", k.c_str());
    }
#if !CUDA_BACKEND
    if (isCudaOnly) { log("Note: -use %s has no effect in this OpenCL build (CUDA only)\n", k.c_str()); }
#endif
    // Load/store types 2 and up are PTX cache hints; elsewhere they compile to plain loads and stores (see base.cl, and tune.cpp
    // which does not try them).
    auto const noAsm = config.find("NO_ASM");
    if ((k == "LOADS" || k == "STORES") && (!isNvidiaGpu(id) || (noAsm != config.end() && atoi(noAsm->second.c_str())))) {
      bool hint = false;
      for (char c : v) { hint |= c >= '2' && c <= '9'; }
      if (hint) { log("Note: -use %s=%s: types 2 and up need nVidia PTX, so they are plain %s on this device\n",
                      k.c_str(), v.c_str(), k == "LOADS" ? "loads" : "stores"); }
    }

    // Some -use options are needed in both OpenCL code and C++ initialization code
    // TAIL_KERNELS 11 and 13 are 1 and 3 with the tail*Zero kernels in queues of their own (zero_q, see Gpu::replay_one).  Only the C++
    // code sees the tens digit: the kernels get TAIL_KERNELS % 10 (fixed up after this loop).
    if (k == "TAIL_KERNELS") {
      int const tailKernels = atoi(v.c_str());
      if (tailKernels < 0 || (tailKernels > 3 && tailKernels != 11 && tailKernels != 13)) {
        log("Invalid TAIL_KERNELS=%d, must be 0, 1, 2, 3, 11 or 13\n", tailKernels);
        throw "invalid TAIL_KERNELS";
      }
      tail_single_wide = tailKernels % 10 < 2;
      tail_single_kernel = tailKernels % 2 == 0;
      zero_q = tailKernels >= 10;
    }
    if (k == "INPLACE") in_place = atoi(v.c_str());
    if (k == "WMUL") wmul = atoi(v.c_str());
    if (k == "PAD") {
      // The data buffers are sized from a table keyed on PAD (PAD_ADJUST in Gpu.h) that covers padding up to 512
      // bytes; the padded layouts in middle.cl need more than the table grants beyond that.
      int const pad = atoi(v.c_str());
      if (pad < 0 || pad > 512) {
        log("Invalid PAD=%d, must be 0..512\n", pad);
        throw "invalid PAD";
      }
      pad_size = pad;
    }
    // Read below as a divisor to size WMUL, so an empty, zero or non-numeric value would divide by zero.
    // shufl handles only 4, 8 and 16 bytes.
    if (k == "SHUFL_BYTES_W" && v != "4" && v != "8" && v != "16") {
      log("Invalid -use SHUFL_BYTES_W=%s (must be 4, 8 or 16)\n", v.c_str());
      throw "Invalid SHUFL_BYTES_W";
    }
  }

  // Maximum WMUL is 32KB / (WIDTH * SHUFL_BYTES_W).  If using the 32KB maximum, LDS padding must be disabled.
  // Furthermore, I've seen the CUDA compiler refuse to create a kernel with 1024 threads.  Thus, we limit WMUL to 2 for a 1K width and to 1 for a 4K width.
  // carryFused's workgroup is G_W * WMUL threads, which must not exceed the device's maximum workgroup size.  WMUL must be at
  // least 1, and must divide BIG_HEIGHT (PFA_BH for PFA) so carry rotations occur only at workgroup starts.
  {
    u32 const shufl_bytes_w = config.contains("SHUFL_BYTES_W") ? atoi(config["SHUFL_BYTES_W"].c_str()) : 8;
    u32 const lds_limit = u32(std::min<u64>(32768, getLocalMemSize(id)));
    u32 const big_h = fft.shape.height * fft.shape.middle;
    // PFA rotates the incoming carry at every row boundary. Only the first
    // line in a workgroup reads a rotated carry; its other lines use LDS.
    // Keep every boundary at a workgroup start, including FP64 variant3 PFA.
    u32 const carry_rows = fft.isPfa() ? big_h / fft.shape.pfaRadix() : big_h;
    if (fft.shape.width * shufl_bytes_w > getLocalMemSize(id)) {
      log("SHUFL_BYTES_W=%u needs %u bytes of local memory at width %u, the device has %u\n",
          shufl_bytes_w, fft.shape.width * shufl_bytes_w, fft.shape.width, u32(getLocalMemSize(id)));
      throw "SHUFL_BYTES_W too large";
    }
    // A line narrower than a wavefront (radix 8 at WIDTH 256 is 32 threads) leaves part of every wavefront idle with WMUL=1, and the
    // global WMUL in config.txt is chosen for wider FFTs.  So on 64-lane AMD wavefronts carryFused uses WMUL = WAVEFRONT / G_W.
    if (u32 const wavefront = getAmdWavefrontWidth(id), g_w = fft.shape.width / nW; wavefront && g_w < wavefront && wmul != wavefront / g_w) {
      if (doLog) { log("WMUL=%u changed to %u: a %u-thread line is narrower than a %u-lane wavefront\n", wmul, wavefront / g_w, g_w, wavefront); }
      wmul = wavefront / g_w;
      config["WMUL"] = to_string(wmul);
    }
    u32 max_wmul = lds_limit / (fft.shape.width * shufl_bytes_w);
    if (max_wmul > 2 && fft.shape.width >= 1024) max_wmul = 2;
    if (max_wmul > 1 && fft.shape.width >= 4096) max_wmul = 1;
    max_wmul = std::min(max_wmul, getMaxWorkGroupSize(id) / (fft.shape.width / nW));
    max_wmul = std::max(max_wmul, 1u);
    u32 const requested = wmul;
    if (wmul > max_wmul) wmul = max_wmul;
    if (wmul < 1) wmul = 1;
    while (carry_rows % wmul) --wmul;
    if (wmul != requested) {
      config["WMUL"] = to_string(wmul);
      if (doLog) { log("WMUL=%u is not usable for this FFT on this device.  Changing to WMUL=%u\n", requested, wmul); }
    }
    if (fft.shape.width * shufl_bytes_w * wmul >= lds_limit) {
      if (doLog) { log("Local shared memory limit of %uKB exceeded.  Changing to LDSPAD_W=0\n", lds_limit / 1024); }
      config["LDSPAD_W"] = to_string(0);
    }
  }

  // MULTI_Q is not allowed when profiling with -time
  auto configValue = [&config](const char* key, u32 valNotFound) {
    auto it = config.find(key);
    return it == config.end() ? valNotFound : u32(atoi(it->second.c_str()));
  };
  if (args.profile && configValue("MULTI_Q", 0)) {
    config["MULTI_Q"] = to_string(0);
    if (doLog) { log("MULTI_Q is disabled when profiling with -time.\n"); }     // Not for -tune regs, which profiles every timing
  }
  // The !OLD_FENCE carry hand-off in carryFused coordinates the lanes of a wavefront with sync() and nothing
  // else, from inside a divergent branch, so a workgroup barrier is not a substitute.  sync() is bar.warp.sync
  // on nVidia and free on AMD, where a wavefront really does advance in lock-step.  Anywhere else it compiles
  // to nothing, the hand-off races, and the result is silently wrong: on an Intel iGPU -use OLD_FENCE=0
  // returns a wrong residue inside 400 iterations.  base.cl already defaults OLD_FENCE to 1 off AMD; make
  // that hold when it is asked for explicitly too.
  if (!isAmdGpu(id) && !isNvidiaGpu(id)) {
    if (auto it = config.find("OLD_FENCE"); it != config.end() && atoi(it->second.c_str()) == 0) {
      it->second = to_string(1);
      log("OLD_FENCE=0 needs an AMD or nVidia device; using OLD_FENCE=1.\n");
    }
  }

  // GRAPHS are not allowed when profiling with -time.  GRAPH replays the four bottom-half
  // kernels without per-kernel events, and the events recorded while capturing the graph never execute, so the
  // profile would show those kernels -- most of an iteration -- as one call of ~0 ns.
  // (Only the CUDA build has graphs.  Leave the OpenCL build's flags alone, or the next Gpu would report GRAPHS as having no effect.)
  graphs = configValue("GRAPHS", 1);
  if (zero_q) { config["TAIL_KERNELS"] = to_string(configValue("TAIL_KERNELS", 2) % 10); }
#if CUDA_BACKEND
  if (args.profile && graphs) {
    graphs = false;
    if (doLog) { log("GRAPHS are disabled when profiling with -time.\n"); }
  }
#endif

  // L2_STRIPING's stripe order and special lines assume the stock tail pairing (line with H - line), not PFA's
  if (fft.isPfa() && configValue("L2_STRIPING", 0)) {
    log("L2_STRIPING does not support a non-power-of-two MIDDLE.  Changing to L2_STRIPING=0.\n");
    config["L2_STRIPING"] = to_string(0);
  }


  // L2_STRIPING is not allowed if INPLACE=0.  Maximum L2_STRIPING is WIDTH/64 if MULTI_Q=0 and WIDTH/128 if MULTI_Q=1.
  // Technically, L2_STRIPING of WIDTH/32, MULTI_Q=0 could be allowed but that is just a more complicated way to implement L2_STRIPING=0.
  // Also, WIDTH/64, MULTI_Q=1 could be allowed with some marker/sync code changes but that is very similar to L2_STRIPING=0.
  {
    l2_striping = configValue("L2_STRIPING", 0);
    multi_q = configValue("MULTI_Q", 0);
    if (l2_striping && !in_place) {
      config["L2_STRIPING"] = to_string(0);
      log("L2_STRIPING is only allowed if INPLACE=1.  Changing to L2_STRIPING=0.\n");
    }
    else if (multi_q == 0 && l2_striping > fft.shape.width/64) {
      config["L2_STRIPING"] = to_string(fft.shape.width/64);
      log("Max L2_STRIPING when MULTI_Q=0 exceeded.  Changing to L2_STRIPING=%u.\n", fft.shape.width/64);
    }
    else if (multi_q > 0 && l2_striping > fft.shape.width/128) {
      config["L2_STRIPING"] = to_string(fft.shape.width/128);
      log("Max L2_STRIPING when MULTI_Q=1 exceeded.  Changing to L2_STRIPING=%u.\n", fft.shape.width/128);
    }

    // The striped launches split the WIDTH/16 stripes into groups of L2_STRIPING and pair group i with its
    // Hermitian partner WIDTH - L2_STRIPING*16 - base_lo, so the number of groups must be even (a multiple of
    // four with MULTI_Q, which further splits them across two queues).  Otherwise whole stripes are never
    // transformed and others are squared twice.  WIDTH/16 is a power of two, so round down to one that divides.
    l2_striping = configValue("L2_STRIPING", 0);
    if (l2_striping) {
      u32 const groupsNeeded = multi_q ? 4 : 2;
      u32 valid = l2_striping;
      while (valid && (fft.shape.width / 16) % (groupsNeeded * valid)) { --valid; }
      if (valid != l2_striping) {
        config["L2_STRIPING"] = to_string(valid);
        log("L2_STRIPING must divide WIDTH/%u.  Changing to L2_STRIPING=%u.\n", 16 * groupsNeeded, valid);
      }
    }
  }

  // Read host-side settings with the same precedence as the other per-shape configuration.
  const int layout = configValue("FIELD_QUEUES", 0);
  if (layout < 0 || layout > 4) throw "FIELD_QUEUES expects a layout from 0 through 4";
  fieldQueueLayout = multi_q && !l2_striping && fft.shape.fft_type == FFT323161 ? u32(layout) : 0;
  if (doLog && layout) log("FIELD_QUEUES requested %d, effective %u\n", layout, fieldQueueLayout);

  // TAIL_SPLIT and CARRY_SPLIT: launch each tail kernel and carryFused in this many parts.  With ROCm 7.2.4 on an RX 7900 XTX
  // (gfx1100, which schedules its queues with MES) a dispatch that runs longer than about 1 ms is followed by ~250 us of idle GPU;
  // a split costs a few tens of us (an extra launch and a partly filled last wave).  Unless set, gfx11 and gfx12 split the kernels
  // whose run time on the XTX is above 1 ms into parts of at most 750 us.  carryFused's workgroups hand their carries on in
  // workgroup order, which the parts keep; they are numbered from a global work offset, which the CUDA build does not have.
  // L2_STRIPING already launches the tail in parts.
  {
    string const gfx = isAmdGpu(id) ? getDeviceName(id) : "";
    bool const autoSplit = gfx.starts_with("gfx11") || gfx.starts_with("gfx12");
    auto const parts = [](double us) { return us > 1000 ? u32(std::ceil(us / 750)) : 1u; };
    // RX 7900 XTX microseconds per million words of FFT size: the tail kernel of each number type, carryFused per number type
    double const mwords = fft.shape.size() / double(1 << 20);
    double const tailUs[4] = {0, (fft.FFT_FP64 ? 63 : 11) * mwords, 18 * mwords, 41 * mwords};
    double const carryUs = (fft.FFT_FP64 * 67 + fft.FFT_FP32 * 17 + fft.NTT_GF31 * 18 + fft.NTT_GF61 * 36) * mwords;
    u32 const tailKey = configValue("TAIL_SPLIT", 0), carryKey = configValue("CARRY_SPLIT", 0);
    for (int g = 1; g <= 3; ++g) { tail_split[g] = l2_striping ? 1 : tailKey ? tailKey : autoSplit ? parts(tailUs[g]) : 1; }
    carry_split = carryKey ? carryKey : autoSplit ? parts(carryUs) : 1;
#if CUDA_BACKEND
    if (carry_split > 1) { log("CARRY_SPLIT is not supported in the CUDA build.  Changing to CARRY_SPLIT=1.\n"); carry_split = 1; }
#endif
    // carryfused.cl numbers the workgroups of a part from the global offset only when CARRY_SPLIT > 1
    config.erase("CARRY_SPLIT");
    if (carry_split > 1) { config["CARRY_SPLIT"] = to_string(carry_split); }
    if (!(fft.FFT_FP64 || fft.FFT_FP32)) { tail_split[1] = 1; }
    if (!fft.NTT_GF31) { tail_split[2] = 1; }
    if (!fft.NTT_GF61) { tail_split[3] = 1; }
    if (doLog && (carry_split > 1 || tail_split[1] > 1 || tail_split[2] > 1 || tail_split[3] > 1)) {
      log("Launching carryFused in %u parts, the tail kernels in %u (FP) / %u (GF31) / %u (GF61) parts (CARRY_SPLIT, TAIL_SPLIT)\n",
          carry_split, tail_split[1], tail_split[2], tail_split[3]);
    }
  }

  // The register limits are applied per kernel (numRegisters), not as defines: as defines they would change every kernel's
  // compile options, and so its kernel cache entry, whenever one kernel's limit changed.
  // Nor can the radix keys be defines (a macro name cannot start with a digit); the .cl code sees NW and NH.
  std::erase_if(config, [](const auto& kv) { return kv.first == "TUNE_PRESETS" || kv.first == "TUNE_REUSE" || Args::isRegisterKey(kv.first) || Args::isRadixKey(kv.first) || kv.first == "SMEM_SPILL" || kv.first == "FIELD_QUEUES" || (kv.first.starts_with("NVRTC_NTT_") || kv.first=="CF_IN" || kv.first=="CF_OUT" || kv.first=="XBUF31" || kv.first=="XBUF32" || kv.first=="XBUF61" || kv.first=="AXIS_WEIGHT" || kv.first=="QR25" || kv.first=="H7_LT" || kv.first.starts_with("H7_STORE") || kv.first=="H7_SHARED" || kv.first=="H7_SIDE" || kv.first=="H7_LO" || kv.first=="H7_LINK" || kv.first=="H7_WEIGHT" || kv.first=="H7_CARRY" || kv.first=="PAIR61" || kv.first=="H7_X32" || kv.first=="H7_X31" || kv.first=="H7_X61" || kv.first=="H7_WIN31" || kv.first=="H7_WIN61" || kv.first=="H7_ROW" || kv.first=="H7_CRT" || kv.first=="PFA_CARRY_SEED" || kv.first=="HYBRID_WEIGHT_TABLE" || kv.first=="PFA3_FOLD31" || kv.first=="PFA3_FOLD61" || kv.first=="PFA9_FOLD61") || kv.first == "TAIL_SPLIT"; });
  if (doLog) { log("config: %s\n", toDefine(config).c_str()); }
  // Keep unrelated fields' cache entries independent of each other's settings.
  std::erase_if(config, [](const auto& kv) {
    // These affect queues, graph construction or driver cache policy.
    // They are applied above or through args, never read by device code.
    const auto& k = kv.first;
    if (k == "GRAPHS" || k == "GRAPH_BATCH" || k == "GRAPH_TAIL" || k == "GRAPH_ORDER" ||
        k == "GRAPH_PRIORITY" || k == "L1CUDA" || k == "L2RATIO" || k == "L2BASE" || k == "L2PERSIST" || k == "L2PERSISTPCT" ||
        k == "SLEEP_WAIT") return true;
    return isFieldHeightKey(kv.first) || kv.first == "HOIST_H" || kv.first == "SHUFL_BYTES_H";
  });
  string defines = toDefine(config);

  defines += toDefine("EXP", E);
  defines += toDefine(initializer_list<pair<string, u32>>{
                    {"WIDTH", fft.shape.width},
                    {"SMALL_HEIGHT", fft.shape.height},
                    {"MIDDLE", fft.shape.middle},
                    {"CARRY_LEN", CARRY_LEN},
                    {"NW", nW},
                    {"NH", nH}
                  });

  if (isAmdGpu(id)) {
    defines += toDefine("AMDGPU", 1);
    // WAVEFRONT: query it rather than infer it from a compiler-predefined per-chip macro (defined(__gfx906__)
    // and friends). Those macros turned out not to be defined at all on at least one ROCm version's actual
    // OpenCL compile path (comgr), which silently forced FAST_BARRIER off on every AMD GPU, including gfx906
    // where it's supposed to stay on. CL_DEVICE_WAVEFRONT_WIDTH_AMD is queried live instead, since RDNA
    // supports both 32 and 64 but ROCm's OpenCL compiler always selects 32.
    if (u32 const wavefront = getAmdWavefrontWidth(id)) { defines += toDefine("WAVEFRONT", wavefront); }
    // CDNA2/CDNA3 (gfx90a, gfx94x/gfx95x) are also natively wave64, so WAVEFRONT alone can't tell them apart
    // from gfx906 -- but they have a "back-off" barrier that does not wait for LDS, same as RDNA.
    if (isAmdCdna2Plus(id)) { defines += toDefine("AMD_BARRIER_NO_WAIT", 1); }
  }
  if (isNvidiaGpu(id)) { defines += toDefine("NVIDIAGPU", 1); }
  if (isNvidiaGpu(id)) { defines += toDefine("CC", getNvidiaComputeCapability(id)); }
  if (!hasFP64(id)) { defines += toDefine("NO_FP64", 1); }

  // carryFused's carry width: CARRY32 or CARRY64, or for FFT323161 CARRY64 or CARRY96.  The MUL3 kernels triple the carries, so they
  // need the wider carry at a lower bpw (MUL3_CARRY64, MUL3_CARRY96).  An explicit :0 or :1 picks the narrower or wider carry; :0 limits
  // only the non-MUL3 kernels.
  bool const largeCarry = (fft.carry == CARRY_AUTO && fft.shape.needsLargeCarry(E)) || fft.carry == CARRY_64;
  bool const largeCarryMul3 = fft.carry == CARRY_64 || fft.shape.needsLargeCarry(E, true);
  if (fft.shape.fft_type == FFT323161) {
    if (doLog && largeCarry) { log("Using CARRY96\n"); }
    defines += toDefine(largeCarry ? "CARRY96" : "CARRY64", 1);
    if (largeCarryMul3) { defines += toDefine("MUL3_CARRY96", 1); }
    // Carries below 2^63 - 2^61 - 2^22 (0.42 bits less, so 0.42 bpw) can be subtracted from an i64 in weightAndCarryOne (crtPlusCarry)
    if (!largeCarry && E / double(fft.shape.size()) <= fft.shape.carry64BPW() - 0.42) { defines += toDefine("CARRY_SUB_X", 1); }
  } else {
    if (doLog && largeCarry) { log("Using CARRY64\n"); }
    if (largeCarry) { defines += toDefine("CARRY64", 1); }
    if (largeCarryMul3) { defines += toDefine("MUL3_CARRY64", 1); }
  }

  u32 const N = fft.shape.size();
  defines += toDefine("FFT_VARIANT", fft.variant);
  defines += toDefine("MAXBPW", (u32)(fft.maxBpw() * 100.0f));
  defines += toDefine("STATS_SIZE", u32(std::min<u32>(ROE_SIZE, CARRY_SIZE)));

  if (fft.FFT_FP64 || fft.FFT_FP32) {
    double const weightStep = weightM1(N, E, fft.shape.height * fft.shape.middle, 0, 0, 1);
    double const iweightStep = invWeightM1(N, E, fft.shape.height * fft.shape.middle, 0, 0, 1);
    if (fft.FFT_FP64) {
      defines += toDefine("WEIGHT_STEP", weightStep);
      defines += toDefine("IWEIGHT_STEP", iweightStep);
    } else {
      // FP32 only: pass float literals.  The kernels would round a double literal to float anyway, but on a device without
      // cl_khr_fp64 (e.g. Intel Arc) every double literal is a "double precision constant requires cl_khr_fp64" warning.
      defines += toDefine("WEIGHT_STEP", float(weightStep));
      defines += toDefine("IWEIGHT_STEP", float(iweightStep));
    }
    if (fft.FFT_FP64) defines += toDefine("TAILT", root1Fancy(fft.shape.height * 2, 1));
    else defines += toDefine("TAILT", root1FancyFP32(fft.shape.height * 2, 1));

    if (fft.FFT_FP64) {
      TrigCoefs const coefs = trigCoefs(fft.shape.size() / 4);
      defines += toDefine("TRIG_SCALE", int(coefs.scale));
      defines += toDefine("TRIG_SIN",  coefs.sinCoefs);
      defines += toDefine("TRIG_COS",  coefs.cosCoefs);
    } else {
      TrigCoefsFP32 const coefs = trigCoefsFP32(fft.shape.size() / 4);
      auto lit = [](double v) { char buf[48]; snprintf(buf, sizeof(buf), "%#.9gf", (double) (float) v); return string(buf); };
      string sinCoefs = "{", cosCoefs = "{";
      for (u32 i = 0; i < coefs.sinCoefs.size(); ++i) { sinCoefs += lit(coefs.sinCoefs[i]) + ','; cosCoefs += lit(coefs.cosCoefs[i]) + ','; }
      defines += toDefine("TRIG_SCALE", lit(coefs.scale));
      defines += toDefine("TRIG_SIN", sinCoefs + '}');
      defines += toDefine("TRIG_COS", cosCoefs + '}');
    }
  }
  if (fft.NTT_GF31) {
    defines += toDefine("TAILTGF31", root1GF31(fft.shape.height * 2, 1));
  }
  if (fft.NTT_GF61) {
    defines += toDefine("TAILTGF61", root1GF61(fft.shape.height * 2, 1));
  }
  if (fft.isPfa()) {
    // MIDDLE = R * 2^k as a Good-Thomas transform (see base.cl).  The root of unity of the radix-R comes from pfaRootOfUnity,
    // as the tail trig tables do (TrigBufCache.cpp).
    u32 const R = fft.shape.pfaRadix();
    u32 const rowL = fft.shape.width * fft.shape.height * (fft.shape.middle / R), rowBH = fft.shape.height * (fft.shape.middle / R);
    auto invModR = [R](u32 a) { for (u32 x = 1; x < R; ++x) { if (a % R * x % R == 1) { return x; } } assert(false); return 0u; };
    defines += toDefine("PFA", R);
    defines += toDefine("PFA_LINV", invModR(rowL));
    defines += toDefine("PFA_BHINV", invModR(rowBH));
    // For each prime: R^-1 mod q (weights) and the root w of the radix-R (R^-1 mod p, the normalization, is folded into the middle
    // trig table).  The radix-R DFTs (the GF sections of fftN.cl) hardwire their constants from this same root and #error if
    // PFA_W31 / PFA_W61 differs.
    for (u32 q : {31u, 61u}) {
      if ((q == 31 && !fft.NTT_GF31) || (q == 61 && !fft.NTT_GF61)) { continue; }
      string const suffix = q == 61 ? "ull" : "u";
      defines += toDefine("PFA_RINV" + to_string(q), [&]{ for (u32 x = 1; x < q; ++x) { if (R * x % q == 1) { return x; } } return 0u; }());
      defines += toDefine("PFA_W" + to_string(q), to_string(pfaRootOfUnity(q, R)) + suffix);
    }
    // The FP side of a hybrid needs no constants from here: its radix-PFA is the hand-tuned fftN (fft-middle.cl pfaDftR)
  }

  // Send the FFT/NTT type and booleans that enable/disable code for each possible FP and NTT
  defines += toDefine("FFT_TYPE", (int) fft.shape.fft_type);
  defines += toDefine("WordSize", fft.WordSize);

  // When using multiple NTT primes or hybrid FFT/NTT, each FFT/NTT prime's data buffer and trig values are combined into one buffer.
  // The openCL code needs to know the offset to the data and trig values.  Distances are in "number of double2 values".
  if (fft.FFT_FP64 && fft.NTT_GF31) {
    // GF31 data is located after the FP64 data.  Compute size of the FP64 data and trigs.
    defines += toDefine("DISTGF31",      FP64_DATA_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, in_place, pad_size) / 2);
    defines += toDefine("DISTWTRIGGF31", SMALLTRIG_FP64_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
    defines += toDefine("DISTMTRIGGF31", MIDDLETRIG_FP64_DIST(fft.shape.width, fft.shape.middle, fft.shape.height));
    defines += toDefine("DISTHTRIGGF31", SMALLTRIGCOMBO_FP64_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
  }
  else if (fft.FFT_FP32 && fft.NTT_GF31 && fft.NTT_GF61) {
    // GF31 and GF61 data is located after the FP32 data.  Compute size of the FP32 data and trigs.
    u32 sz1, sz2, sz3, sz4;
    defines += toDefine("DISTGF31",      sz1 = FP32_DATA_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, in_place, pad_size) / 2);
    defines += toDefine("DISTWTRIGGF31", sz2 = SMALLTRIG_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
    defines += toDefine("DISTMTRIGGF31", sz3 = MIDDLETRIG_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height));
    defines += toDefine("DISTHTRIGGF31", sz4 = SMALLTRIGCOMBO_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
    defines += toDefine("DISTGF61",      sz1 + GF31_DATA_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, in_place, pad_size) / 2);
    defines += toDefine("DISTWTRIGGF61", sz2 + SMALLTRIG_GF31_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
    defines += toDefine("DISTMTRIGGF61", sz3 + MIDDLETRIG_GF31_DIST(fft.shape.width, fft.shape.middle, fft.shape.height));
    defines += toDefine("DISTHTRIGGF61", sz4 + SMALLTRIGCOMBO_GF31_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
  }
  else if (fft.FFT_FP32 && fft.NTT_GF31) {
    // GF31 data is located after the FP32 data.  Compute size of the FP32 data and trigs.
    defines += toDefine("DISTGF31",      FP32_DATA_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, in_place, pad_size) / 2);
    defines += toDefine("DISTWTRIGGF31", SMALLTRIG_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
    defines += toDefine("DISTMTRIGGF31", MIDDLETRIG_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height));
    defines += toDefine("DISTHTRIGGF31", SMALLTRIGCOMBO_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
  }
  else if (fft.FFT_FP32 && fft.NTT_GF61) {
    // GF61 data is located after the FP32 data.  Compute size of the FP32 data and trigs.
    defines += toDefine("DISTGF61",      FP32_DATA_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, in_place, pad_size) / 2);
    defines += toDefine("DISTWTRIGGF61", SMALLTRIG_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
    defines += toDefine("DISTMTRIGGF61", MIDDLETRIG_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height));
    defines += toDefine("DISTHTRIGGF61", SMALLTRIGCOMBO_FP32_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
  }
  else if (fft.NTT_GF31 && fft.NTT_GF61) {
    defines += toDefine("DISTGF31",      0);
    defines += toDefine("DISTWTRIGGF31", 0);
    defines += toDefine("DISTMTRIGGF31", 0);
    defines += toDefine("DISTHTRIGGF31", 0);
    // GF61 data is located after the GF31 data.  Compute size of the GF31 data and trigs.
    defines += toDefine("DISTGF61",      GF31_DATA_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, in_place, pad_size) / 2);
    defines += toDefine("DISTWTRIGGF61", SMALLTRIG_GF31_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
    defines += toDefine("DISTMTRIGGF61", MIDDLETRIG_GF31_DIST(fft.shape.width, fft.shape.middle, fft.shape.height));
    defines += toDefine("DISTHTRIGGF61", SMALLTRIGCOMBO_GF31_DIST(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
  }
  else if (fft.NTT_GF31) {
    defines += toDefine("DISTGF31",      0);
    defines += toDefine("DISTWTRIGGF31", 0);
    defines += toDefine("DISTMTRIGGF31", 0);
    defines += toDefine("DISTHTRIGGF31", 0);
  }
  else if (fft.NTT_GF61) {
    defines += toDefine("DISTGF61",      0);
    defines += toDefine("DISTWTRIGGF61", 0);
    defines += toDefine("DISTMTRIGGF61", 0);
    defines += toDefine("DISTHTRIGGF61", 0);
  }

  defines += toDefine("PFA_PRE31_OFFSET", MIDDLETRIG_GF31_BASE(fft.shape.width, fft.shape.middle, fft.shape.height));
  defines += toDefine("PFA_PRE61_OFFSET", MIDDLETRIG_GF61_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height));
  defines += toDefine("SCALE31_WOFFSET", SMALLTRIG_GF31_BASE(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
  defines += toDefine("SCALE31_HOFFSET", SMALLTRIGCOMBO_GF31_BASE(fft.shape.width, fft.shape.middle, fft.shape.height, nH));
  defines += toDefine("SCALE61_WOFFSET", SMALLTRIG_GF61_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, nW, nH));
  defines += toDefine("SCALE61_HOFFSET", SMALLTRIGCOMBO_GF61_SIZE(fft.shape.width, fft.shape.middle, fft.shape.height, nH));

  // Calculate fractional bits-per-word = (E % N) / N * 2^64
  u32 const bpw_hi = (u64(E % N) << 32) / N;
  u32 const bpw_lo = (((u64(E % N) << 32) % N) << 32) / N;
  u64 bpw = (u64(bpw_hi) << 32) + bpw_lo;
  bpw--; // bpw must not be an exact value -- it must be less than exact value to get last biglit value right
  defines += toDefine("FRAC_BPW_HI", (u32) (bpw >> 32));
  defines += toDefine("FRAC_BPW_LO", (u32) bpw);

  return defines;
}

template<typename T>
pair<vector<T>, vector<T>> split(const vector<T>& v, const vector<u32>& select) {
  vector<T> a;
  vector<T> b;
  auto selIt = select.begin();
  u32 selNext = selIt == select.end() ? u32(-1) : *selIt;
  for (u32 i = 0; i < v.size(); ++i) {
    if (i == selNext) {
      b.push_back(v[i]);
      ++selIt;
      selNext = selIt == select.end() ? u32(-1) : *selIt;
    } else {
      a.push_back(v[i]);
    }
  }
  return {a, b};
}

RoeInfo roeStat(const vector<float>& roe) {
  double sumRoe = 0;
  double sum2Roe = 0;
  double maxRoe = 0;

  for (auto xf : roe) {
    double const x = xf;
    assert(x >= 0);
    maxRoe = max(x, maxRoe);
    sumRoe  += x;
    sum2Roe += x * x;
  }
  u32 const n = u32(roe.size());

  double const sdRoe = sqrt(n * sum2Roe - sumRoe * sumRoe) / n;
  double const meanRoe = sumRoe / n;

  return {n, maxRoe, meanRoe, sdRoe};
}

class IterationTimer {
  Timer timer;
  u64 kStart;

public:
  explicit IterationTimer(u64 kStart) : kStart(kStart) { }

  float reset(u64 k) {
    float const secs = float(timer.reset());

    u64 const its = max(u64(1), k - kStart);
    kStart = k;
    return secs / its;
  }
};

// The block sizes baseCheckStep() knows about.  blockSize comes from the savefile, so it must be
// validated on load (see Gpu::loadPRP) -- a bad value here would otherwise produce checkStep == 0
// in a release build, where the assert below is compiled out, and then "k % checkStep" divides by zero.
bool isValidBlockSize(u32 blockSize) {
  return blockSize == 200 || blockSize == 400 || blockSize == 500 || blockSize == 1000;
}

u32 baseCheckStep(u32 blockSize) {
  switch (blockSize) {
    case 200:  return 40'000;
    case 400:  return 160'000;
    case 500:  return 200'000;
    case 1000: return 1'000'000;
    default:
      log("Invalid blockSize %u\n", blockSize);
      throw "invalid blockSize";
  }
}

u32 checkStepForErrors(u32 blockSize, u32 nErrors) {
  u32 const step = baseCheckStep(blockSize);
  return nErrors ? step / 2 : step;
}

string toHex(u32 x) {
  char buf[16];
  snprintf(buf, sizeof(buf), "%08x", x);
  return buf;
}

string toHex(const vector<u32>& v) {
  string s;
  for (auto it = v.rbegin(), end = v.rend(); it != end; ++it) {
    s += toHex(*it);
  }
  return s;
}

string formatSecsPerIter(float secsPerIter) {
  char buf[64];
  float const usecsPerIter = secsPerIter * 1.0e6f;    // Convert to micro-seconds
  if (usecsPerIter > 1000.0f) {
    snprintf(buf, sizeof(buf), "%4.0f", usecsPerIter);
  } else {
    snprintf(buf, sizeof(buf), "%6.1f", usecsPerIter);
  }
  return string(buf);  
}

} // namespace

// --------

// A Gpu's own args: the shared args, then the FFT's tune.txt settings (not over the command line), then extraConf over everything
static Args gpuArgs(const Args& shared, const string& fftSpec, const vector<KeyVal>& fftUses, const vector<KeyVal>& extraConf, bool doLog = true, u64 exponent = 0, cl_device_id device = nullptr) {
  Args ret = shared.withFftUses(fftSpec, fftUses, doLog);
  // One transform may be used at both ends of its range. Only apply the
  // alternate choices where the smaller field has a proved coefficient bound.
  bool active = false;
#ifdef CUDA_BACKEND
  int const mode = ret.value("QR25",0);
  active = (mode==1) && fftSpec=="4:512:6:512:202" &&
      exponent>=144967297 && exponent<=146000000 && device &&
      !ret.value("NO_ASM",0) && getNvidiaComputeCapability(device)==1200;
#endif
  static constexpr const char* keys[] = {
    "AXIS_WEIGHT", "BIAS61", "CF_IN", "CF_OUT", "CRT_HYBRID_ORDER",
    "DIF61", "EVEN31", "FASTFP", "FIELD_LOAD31", "FIELD_LOAD61",
    "FIELD_QUEUES", "FUSE_WEIGHT_BUTTERFLY", "GF31_CENTER", "GF31_FSHR", "GF31_IMAD",
    "GF31_SQUARE", "GRAPHS", "GRAPH_BATCH", "GRAPH_ORDER", "GRAPH_PRIORITY",
    "GRAPH_TAIL", "H7_CARRY", "H7_CRT", "H7_LINK", "H7_LO",
    "H7_LT", "H7_SHARED", "HOIST_H", "HOIST_H31", "HOIST_H32",
    "HOIST_H61", "HYBRID_WEIGHT_TABLE", "INPLACE", "INPLACE_TILE", "INPLACE_TILE31",
    "INPLACE_TILE61", "L1CUDA", "L2BASE", "L2PERSIST", "L2PERSISTPCT",
    "L2RATIO", "LAYOUT32", "LAYOUT61", "LOADS", "MODM31",
    "MULTI_Q", "NOREG", "NTT_TRANSPOSE31", "NTT_TRANSPOSE61", "NTT_WEIGHT_TABLE",
    "NVRTC_NTT_MIDDLE31", "NVRTC_NTT_MIDDLE61", "NVRTC_NTT_TAIL31", "NVRTC_NTT_TAIL61", "PAIR61",
    "PDL", "PDL_EARLY", "PFA3_FOLD31", "PFA3_FOLD61", "PFA_CARRY_SEED",
    "PFA_LINEAR", "PFA_SLAB", "PFA_TABLE61", "QROT61", "REGCF323161",
    "REGMI31", "REGMI32", "REGMI61", "REGMO31", "REGMO32",
    "REGMO61", "REGTS31", "REGTS32", "REGTS61", "SCALE31_FOLD",
    "SCALE31_SMALL", "SCALE61_BXLOAD", "SCALE61_FOLD", "SCALE61_MUL", "SCALE61_SMALL",
    "SHUFL_BYTES_H", "SHUFL_BYTES_H31", "SHUFL_BYTES_H32", "SHUFL_BYTES_H61", "SHUFL_BYTES_W",
    "SIX31", "SIX61", "STORES", "TABMUL_CHAIN32", "TAIL_FACTORED_PAIR31",
    "TAIL_KERNELS", "TAIL_MIXED31", "TAIL_TRIGS31", "TAIL_TRIGS32", "TAIL_TRIGS61",
    "TW_RAW31", "UINT_MUL61", "WEAVE32", "WEAVE61", "WIDE_MID",
    "WMUL", "ZEROHACK_H",
  };
  if (!active) ret.flags.erase("QR25");
  for (auto it=ret.flags.begin(); it!=ret.flags.end();) {
    if (!it->first.starts_with("Q25_")) { ++it; continue; }
    string const key=it->first.substr(4);
    if (active && !ret.isCommandLineUse(key) && std::ranges::find(keys,key)!=std::end(keys))
      ret.flags[key]=it->second;
    it=ret.flags.erase(it);
  }
  for (const auto& [key, val] : extraConf) { ret.flags[key] = val; }
  return ret;
}

unique_ptr<Gpu> Gpu::make(u64 E, GpuCommon shared, FFTConfig fftConfig, const vector<KeyVal>& extraConf, bool logFftSize,
                          const vector<KeyVal>& fftUses) {
  if (fftConfig.FFT_FP64 && !hasFP64(shared.context->deviceId())) {
    log("FFT %s needs FP64, which this device does not support.  Use an FFT type without FP64 (e.g. 1 = M31+M61).\n", fftConfig.spec().c_str());
    throw "FP64 not supported";
  }
  // Without the builtins (AMD) or new enough shfl.sync support (nVidia), base.cl compiles variant 0 as variant 1
  // (with a warning from every .cl file).  Make that switch here instead, with one log line, so that the FFT spec
  // and its max exponent describe the FFT that actually runs.
  u32 const v = fftConfig.variant;
  cl_device_id const id = shared.context->deviceId();
  bool const missingVariant0Support = (isAmdGpu(id) && !hasAmdBcastBuiltins(shared.context->get(), id))
                                    || (isNvidiaGpu(id) && getNvidiaComputeCapability(id) < 300);
  if (fftConfig.FFT_FP64 && (variant_W(v) == 0 || variant_H(v) == 0) && missingVariant0Support) {
    FFTConfig const fallback{fftConfig.shape, variant_WMH(max(variant_W(v), 1u), variant_M(v), max(variant_H(v), 1u)), fftConfig.carry};
    log("%s: this OpenCL compiler lacks what FFT variant 0 needs, using %s\n", fftConfig.spec().c_str(), fallback.spec().c_str());
    fftConfig = fallback;
  }
  // Middle variant 3 (PFA) is only for FFT64 with a MIDDLE of 3, 5, 7, 9, 11 or 15 times 1, 2 or 4.  Elsewhere it is middle variant 1.
  if (variant_M(fftConfig.variant) == 3 && !fftConfig.shape.hasVariant3M()) {
    FFTConfig const fallback{fftConfig.shape, fftConfig.variant - 20, fftConfig.carry};
    log("%s: there is no middle variant 3 for this FFT, using %s\n", fftConfig.spec().c_str(), fallback.spec().c_str());
    fftConfig = fallback;
  }
  // No variant 0 for radix 8 at 256: an explicit one (with -use 256RADIX8_W on the command line, say) becomes variant 1
  if (fftConfig.FFT_FP64) {
    Args const args = gpuArgs(*shared.args, fftConfig.spec(), fftUses, extraConf, false);
    string const shapeSpec = fftConfig.shape.spec();
    u32 const vw = variant_W(fftConfig.variant), vh = variant_H(fftConfig.variant);
    bool const noW0 = vw == 0 && !fftConfig.shape.hasVariant0W(args.radix8At256(shapeSpec, false));
    bool const noH0 = vh == 0 && !fftConfig.shape.hasVariant0H(args.radix8At256(shapeSpec, true));
    if (noW0 || noH0) {
      FFTConfig const fallback{fftConfig.shape, variant_WMH(noW0 ? 1 : vw, variant_M(fftConfig.variant), noH0 ? 1 : vh), fftConfig.carry};
      log("%s: there is no variant 0 for radix 8 at 256, using %s\n", fftConfig.spec().c_str(), fallback.spec().c_str());
      fftConfig = fallback;
    }
  }
  return make_unique<Gpu>(shared, fftConfig, E, extraConf, logFftSize, fftUses);
}

Gpu::~Gpu() {
  // Background tasks may have captured *this*, so wait until those are complete before destruction
  background->waitEmpty();
}

// Each important kernel's register usage can be limited with a REGxxxx -use option, normally set per FFT on its tune.txt line.
// Kernel register usage is critical for maximizing GPU occupancy.  Unless a REGxxxx option is given, the compiler chooses.
// On CUDA this sets a maximum register count (or launch bounds).  On AMD the same REGxxxx options select waves per SIMD or a VGPR count, see amdRegisterOption below.
// Most kernels have occupancy limited by register usage.  For reference, the following guidelines dictate where an "uptick" in occupancy occurs.
//
// CUDA: the register file is 65536 32-bit regs/SM, split into 4 independent 16384-reg partitions (true from Volta through at least
// Ada/Hopper).  Crossovers below are verified on TITAN V (Volta, sm_70), later architectures should match but not verified.
//   If kernel threads=256, register crossovers are at 128, 80, 64, 48, 40
//   If kernel threads=128 or 64, register crossovers are at 128, 96, 80, 72, 64, 56, 48, 40
//   How far up this list is actually reachable depends on the chip's max warps/SM (below that many registers, occupancy is capped
//   by warp slots, not by the register file, so lower entries do nothing).
//     sm_70/80/90  (Volta, Ampere-A100, Hopper): 64 warps/SM, full list applies
//     sm_86/89     (Ampere-consumer, Ada):       48 warps/SM, full list applies
//     sm_75        (Turing):                     32 warps/SM, list truncates below 64
//
// AMD GCN (gfx803 Fiji/GCN3 through gfx906 Vega/GCN5): 256 VGPRs/lane, 4-register allocation granule, max 10 wavefronts/SIMD.
// This does NOT depend on kernel thread count (a workgroup just spans SIMDs, there's no per-block partitioning like on CUDA), so
// there is a single table, unlike CUDA's three.
//   max VGPRs for 1..10 waves/SIMD = 256, 128, 84, 64, 48, 40, 36, 32, 28, 24
//
// AMD CDNA2 (MI200, gfx90a): 4 EUs/CU, max 8 wavefronts/EU (32/CU total, vs GCN's 10/SIMD).
// Table taken from AMD's own article (rocm.blogs.amd.com/software-tools-optimization/register-pressure):
//   max VGPRs for 1..8 waves/EU = 512, 256, 168, 128, 96, 80, 72, 64
// The REGxxxx option that limits a kernel's registers.  It's needed on AMD too (see amdRegisterOption).
string Gpu::regKey(enum WHICH_KERNEL which_kernel) const {
  string fftTypeName;
  switch (fft.shape.fft_type) {
  case FFT64:     fftTypeName = "64"; break;
  case FFT3161:   fftTypeName = "3161"; break;
  case FFT3261:   fftTypeName = "3261"; break;
  case FFT61:     fftTypeName = "61"; break;
  case FFT323161: fftTypeName = "323161"; break;
  case FFT3231:   fftTypeName = "3231"; break;
  case FFT6431:   fftTypeName = "6431"; break;
  case FFT31:     fftTypeName = "31"; break;
  case FFT32:     fftTypeName = "32"; break;
  }
  string const fpName = fft.FFT_FP64 ? "64" : "32";
  switch (which_kernel) {
  case CARRYFUSED: return "REGCF" + fftTypeName;   // Register usage depends on NW, WMUL, the FFT/NTT type, and perhaps the long carry setting
  case MIDIN:      return "REGMI" + fpName;        // Register usage depends on MIDDLE, PFA, and FP32/FP64
  case MIDIN31:    return "REGMI31";
  case MIDIN61:    return "REGMI61";
  case TAIL:       return "REGTS" + fpName;        // Register usage depends on NH and FP32/FP64
  case TAIL31:     return "REGTS31";
  case TAIL61:     return "REGTS61";
  case MIDOUT:     return "REGMO" + fpName;
  case MIDOUT31:   return "REGMO31";
  case MIDOUT61:   return "REGMO61";
  }
  return "";
}

// An NVRTC compile option belongs in the individual kernel's compileArgs
// (included in both cache keys). Register limits remain post-cache PTX options.
static string pair61Option(const Args& args, const FFTConfig& fft) {
  const auto& a = fft.shape;
  if (a.width != 512 || a.height != 512 ||
      !((a.fft_type == FFT323161 && (a.middle == 7 || a.middle == 6)) || (a.fft_type == FFT3161 && a.middle == 8) ||
        (a.fft_type == FFT3261 && a.middle == 9))) return {};
  const int mode=args.value("PAIR61",0);
  if (mode < 0 || mode > 3) throw "PAIR61 expects 0..3";
  return mode ? " -DPAIR61=" + to_string(mode) + " " : string{};
}

static string h7Direct(const Args& args, const FFTConfig& fft, int direction, int field) {
  const auto& a=fft.shape;
  if (a.width!=512 || a.height!=512 || !(args.value("H7_SIDE",3)&direction)) return {};
  if (!((a.fft_type==FFT323161 && (a.middle==7 || a.middle==6)) || (a.fft_type==FFT3161 && a.middle==8) ||
        (a.fft_type==FFT3261 && a.middle==9))) return {};
  string def;
  for(int q : {31,32,61}) if(field==q || (field==0 && q!=61)) {
    const string buffers="XBUF"+to_string(q);
    const int count=args.value(buffers,0);
    if(count<0 || count>9) throw "Bad transpose buffer count";
    if(count>1) def+=" -D"+buffers+"="+to_string(count)+" ";
    string key="H7_STORE"+to_string(q);
    int mode=args.value(key,0);
    if(mode && !(mode>=1 && mode<=13 && (mode&7)>=1 && (mode&7)<=5)) throw "Invalid H7_STORE";
    if(mode) def+=" -D"+key+"="+to_string(mode)+" ";
  }
  return def;
}

static string h7Transpose(const Args& args, const FFTConfig& fft, const char* key, int limit) {
  const auto& a = fft.shape;
  if (a.width != 512 || a.height != 512 ||
      !((a.fft_type == FFT323161 && a.middle == 7) || (a.fft_type == FFT3161 && a.middle == 8) ||
        (a.fft_type == FFT3261 && a.middle == 9))) return {};
  const int mode = args.value(key, 0);
  if (mode < 0 || mode > limit) throw string("Invalid ") + key;
  return mode ? " -D" + string(key) + "=" + to_string(mode) + " " : string{};
}

static string oddMiddleFold(const Args& args,const FFTConfig& fft,bool gf61) {
  const auto m=fft.shape.middle;
  if (m==7 && fft.shape.fft_type==FFT323161 && fft.shape.width==512 && fft.shape.height==512) {
    const char* key=gf61 ? "H7_WIN61" : "H7_WIN31";
    const int mode=args.value(key,0);
    if (mode<0 || mode>(gf61 ? 4 : 1)) throw string("Invalid ")+key;
    return mode ? " -D"+string(key)+"="+to_string(mode)+" " : string{};
  }
  if (m!=3 && m!=6 && !(gf61 && m==9)) return {};
  const char* key=gf61 ? "PFA3_FOLD61" : "PFA3_FOLD31";
  const int mode=args.value(key,0);
  if (mode<0 || mode>2) throw string(key)+" expects 0, 1 or 2";
  string options=mode ? " -D"+string(key)+"="+to_string(mode)+" " : string{};
  if (gf61 && m==9) {
    const int nine=args.value("PFA9_FOLD61",0);
    if (nine<0 || nine>1) throw string("PFA9_FOLD61 expects 0 or 1");
    if (nine) options+=" -DPFA9_FOLD61=1 ";
  }
  return options;
}

static string nttCompileOption([[maybe_unused]] const Args& args, [[maybe_unused]] const char* key) {
#ifdef CUDA_BACKEND
  int const mode=args.value(key,0);
  if (mode<0 || mode>2) throw std::string(key)+" expects 0, 1 or 2";
  if (mode && cudaHasNttCompileModes()) return mode==1 ? " --Ofast-compile=min " : " --Ofast-compile=mid ";
#endif
  return {};
}

string Gpu::numRegisters(enum WHICH_KERNEL which_kernel) {
  // Allow command line to prefer the compiler's default number of registers
  if (args.value("NOREG", 0)) return string("");
  string const use_override = regKey(which_kernel);
#if CUDA_BACKEND
  // 0 or -1 = compiler default, 1..20 = launch bounds minimum blocks per SM, more than 20 = maximum register count (REG_MAX_OCCUPANCY).
  // These are not NVRTC options: KernelCompiler applies them to the compiled PTX (see cudaSetKernelRegLimit).
  int const regs = args.value(use_override, -1);
  if (regs <= 0) return string("");
  // SMEM_SPILL=1: the registers the limit spills go to shared memory (sm_75 and up), see cudaSetKernelRegLimit.  Off by default
  // until its effect is understood: spilling is extra work, which may cost more than it saves when queues overlap (MULTI_Q).
  bool const smemSpill = args.value("SMEM_SPILL", 0) && getNvidiaComputeCapability(shared.context->deviceId()) >= 750;
  return string(regs <= REG_MAX_OCCUPANCY ? "--minblocks=" : "--maxrregcount=") + to_string(regs) + (smemSpill ? " --smemspill " : " ");
#else
  return amdRegisterOption(which_kernel, args.value(use_override, 0));
#endif
}

vector<Gpu::RegTunable> Gpu::regTunables() {
  vector<RegTunable> ret;
  for (auto [which, kernel] : initializer_list<pair<WHICH_KERNEL, const Kernel*>>{
         {CARRYFUSED, &kCarryFused},
         {MIDIN, &kfftMidIn}, {MIDIN31, &kfftMidInGF31}, {MIDIN61, &kfftMidInGF61},
         {TAIL, &ktailSquare}, {TAIL31, &ktailSquareGF31}, {TAIL61, &ktailSquareGF61},
         {MIDOUT, &kfftMidOut}, {MIDOUT31, &kfftMidOutGF31}, {MIDOUT61, &kfftMidOutGF61}}) {
    const TimeInfo* t = kernel->getTimeInfo();
    if (!kernel->isLoaded() || !t->n) { continue; }
#ifdef CUDA_BACKEND
    ret.push_back({regKey(which), t->name, t->times[2] * 1e-3 / t->n, cudaKernelResources(kernel->handle()), false});
#else
    ret.push_back({regKey(which), t->name, t->times[2] * 1e-3 / t->n, amdKernelResources(kernel->handle(), shared.context->deviceId()),
                   !amdRegisterOption(which, 0).empty()});
#endif
  }
  return ret;
}

// AMD analog of the CUDA register cap, driven by the same REGxxxx options.  override_regs is the value of the kernel's option:
//    0 = not specified (use the default below),  -1 = compiler default (no cap),
//    1..20 = minimum waves per SIMD (like CUDA's launch bounds; GCN allows 10, RDNA up to 20), more than 20 = explicit VGPR count.
// A minimum-waves request caps VGPR usage.  On gfx9 (256 VGPRs per lane, allocated in units of 4) the occupancy crossovers are:
// 128 VGPRs for 2 waves, 84 for 3, 64 for 4, 48 for 5.  A kernel a few VGPRs above the 128 boundary runs with one wave per SIMD;
// capping it costs a few spills but doubles occupancy.  Only that one-wave cliff is worth a default: on a Radeon VII / MI50 the in-place
// fftMiddleIn / fftMiddleOut kernels use 133 VGPRs, and requiring 2 waves per SIMD recovers most of their slowdown.  The out-of-place FP64
// fftMiddleIn at MIDDLE 16 sits on the same cliff (129-133 VGPRs, ROCm 7.2.4): asking for 2 waves gives 127 VGPRs with no spill and otherwise
// the same code.  Smaller FP64 middles and the NTT middles are left alone: they already fit 2 waves, and the request can let the compiler use
// more registers there (e.g. 256:14:256 fftMiddleIn 81 -> 85 VGPRs, 3 -> 2 waves).  Capping to reach 3 or more
// waves, or capping tailSquare / carryFused, was measured slower.  An explicit VGPR count makes rocm generate its usual code and then spill to fit.
string Gpu::amdRegisterOption([[maybe_unused]] enum WHICH_KERNEL which_kernel, int override_regs) {
  cl_device_id const id = shared.context->deviceId();
  if (!isAmdGpu(id)) return string("");
  if (override_regs < 0) return string("");
  if (override_regs > REG_MAX_OCCUPANCY) return string("-DAMD_NUM_VGPR=") + to_string(override_regs) + " ";
  if (override_regs > 0) return string("-DAMD_WAVES_PER_EU=") + to_string(override_regs) + " ";
  // Default: 2 waves per SIMD for the in-place middle kernels, and the FP64 middle kernels from MIDDLE 16 up, on Vega class GPUs
  // (gfx900/902/904/906/909/90c: 256 VGPRs per lane).  Other architectures are untested.
  bool const is_middle = which_kernel == MIDIN || which_kernel == MIDIN31 || which_kernel == MIDIN61 ||
                         which_kernel == MIDOUT || which_kernel == MIDOUT31 || which_kernel == MIDOUT61;
  bool const big_fp64_middle = (which_kernel == MIDIN || which_kernel == MIDOUT) && fft.FFT_FP64 && fft.shape.middle >= 16;
  string const name = getDeviceName(id);
  bool const vega = name.rfind("gfx90", 0) == 0 && name.size() > 5 && string("02469c").find(name[5]) != string::npos;
  if (((in_place && is_middle) || big_fp64_middle) && vega) return string("-DAMD_WAVES_PER_EU=2 ");
  // RDNA3 with 1536 VGPRs per SIMD (gfx1100, gfx1101): left alone, the GF61 middle kernels at MIDDLE 16 can take 197-256 VGPRs (5-7 waves
  // per SIMD, and 92 bytes of scratch in-place) for no fewer instructions.  Asking for 8 waves gives 91-126 VGPRs, no scratch, and about
  // 0.3 % more VALU work; on an RX 7900 XTX 1:, 2: and 3:512:16:512 got 1.4-2.7 % faster (4-7 % with INPLACE=2).  Where these kernels
  // already fit 8 waves the request changes nothing (more than 8 waves measured no faster there).
  bool const rdna3_big_vgpr_file = name.rfind("gfx1100", 0) == 0 || name.rfind("gfx1101", 0) == 0;
  bool const gf61_middle = which_kernel == MIDIN61 || which_kernel == MIDOUT61;
  if (rdna3_big_vgpr_file && gf61_middle && fft.shape.middle >= 16) return string("-DAMD_WAVES_PER_EU=8 ");
  return string("");
}

// Kernels are compiled one at a time, but OpenCL source files contain multiple kernels.  This routine set the #defines necessary so that only one kernel is compiled.
// While not strictly necessary, startup speed will be a bit faster if we do less compilations.
string Gpu::kernelDefines(enum WHICH_KERNEL_TYPE which_kernel) {
  string defines;
  // Determine the kernel specific #defines
  switch (which_kernel) {
  case KLINK:
    defines += toDefine("FFT_FP64", 0);
    defines += toDefine("FFT_FP32", 1);
    defines += toDefine("NTT_GF31", 1);
    defines += toDefine("NTT_GF61", 0);

    break;
  case KFP:         // FP64 or FP32 kernel
    defines += toDefine("FFT_FP64", (int) fft.FFT_FP64);
    defines += toDefine("FFT_FP32", (int) fft.FFT_FP32);
    defines += toDefine("NTT_GF31", 0);
    defines += toDefine("NTT_GF61", 0);
    break;
  case K31:         // GF1 kernel
    defines += toDefine("FFT_FP64", 0);
    defines += toDefine("FFT_FP32", 0);
    defines += toDefine("NTT_GF31", (int) fft.NTT_GF31);
    defines += toDefine("NTT_GF61", 0);
    break;
  case K61:         // GF61 kernel
    defines += toDefine("FFT_FP64", 0);
    defines += toDefine("FFT_FP32", 0);
    defines += toDefine("NTT_GF31", 0);
    defines += toDefine("NTT_GF61", (int) fft.NTT_GF61);
    break;
  case KALL:        // Kernels, like carryFused, that need all defines set properly
    defines += toDefine("FFT_FP64", (int) fft.FFT_FP64);
    defines += toDefine("FFT_FP32", (int) fft.FFT_FP32);
    defines += toDefine("NTT_GF31", (int) fft.NTT_GF31);
    defines += toDefine("NTT_GF61", (int) fft.NTT_GF61);
    break;
  }
  string const field = which_kernel == K31 ? "31" : which_kernel == K61 ? "61" :
                       which_kernel == KFP ? (fft.FFT_FP64 ? "64" : "32") : "";
  defines += fieldHeightDefines(args, fft.shape.spec(), field);
  return defines + " ";
}



// Auxiliary field for the 512 x 6 x 512 PRP square. The ordinary fields
// are still used by the Gerbicz check, general products and on-disk state.
namespace Small25 {
constexpr u32 q = 39845887, g = 13192195, omega = 1036246;
constexpr u32 words = 3u << 20, R = (1ULL << 32) % q;
constexpr u32 dwBase = 393216;
struct Val { u32 x, y; };
static_assert(sizeof(Val) == sizeof(double));

static u32 power(u64 a, u32 n) {
  u64 b = 1;
  while (n) {
    if (n & 1) b = b * a % q;
    a = a * a % q;
    n >>= 1;
  }
  return u32(b);
}

static vector<double> tables(bool enabled, u64 exp) {
  if (!enabled) return vector<double>(2);
  vector<Val> data(dwBase + 3072);
  auto rep = [](u64 a) { return u32(a > q / 2 ? a - q : a); };
  auto put = [&](u32 i, u64 a, u64 b) {
    data.at(i) = {rep(a), rep(b)};
  };
  auto mul = [](Val a, Val b) {
    return Val{u32((u64(a.x)*b.x + u64(q-a.y)*b.y) % q),
               u32((u64(a.x)*b.y + u64(a.y)*b.x) % q)};
  };

  // Unit-norm root with order 2^19 in F_q[i], i^2 = -1.
  constexpr Val root{31402802, 28623562};
  vector<Val> w(1u << 19);
  w[0] = {R, 0};
  for (u32 i = 1; i < w.size(); ++i) w[i] = mul(w[i-1], root);
  if (w[1<<17].x || w[1<<17].y != R || power(g, words) != 2 ||
      power(omega, 3) != 1 || omega == 1) throw "Invalid small-field root";
  auto tw = [&](u32 dest, u32 pos, u64 scale = 1) {
    auto a = w[pos & 524287u];
    put(dest, a.x * scale % q, a.y * scale % q);
  };
  for (u32 i=1; i<8; ++i)
    for (u32 k=0; k<64; ++k) tw((i-1)*64+k, i*k*1024);
  for (u32 k=0; k<512; ++k) tw(512+k, k*512);

  // The paired complex square carries a factor 1/4, canceled in the inverse.
  const u64 quarter = power(4, q-2);
  for (u32 row=0; row<3; ++row) {
    const u64 b = power(omega, row) * quarter % q;
    for (u32 x=0; x<=512; ++x) {
      for (u32 side=0; side<2; ++side) {
        const u32 u = side ? (x ? 1024-x : 512) : x;
        for (u32 t=0; t<64; ++t) tw(4096+(row*513+x)*128+64*side+t, u+1024*t, b);
      }
    }
  }

  const u32 rem = u32(exp % words);
  auto weight = [rem](u32 i) {
    const u32 r = u32(u64(i)*rem % words);
    return u64(power(g, r ? words-r : 0));
  };
  auto inv = [](u64 a) { return u64(power(a, q-2)); };
  const u64 fw = power(R, 3);
  const u64 iv = 4 * inv(((1ULL<<61)-1) % q * (2*words) % q) % q;
  // Split the DWT factor into a column/ternary-row term, a line term,
  // and at most one wrap. Adjacent words differ by g^(-p) and one bit.
  for (u32 row=0; row<3; ++row) {
    for (u32 x=0; x<512; ++x) {
      const u32 a = x*1024, b = a+524288*((row+3-a%3)*2%3);
      const u64 z = weight(2*b), v = z * inv(power(g, rem)) % q;
      const u64 F = fw*((q+1)/2) % q, D = iv*((q+1)/2) % q;
      put(dwBase+512*row+x, z*F%q, v*F%q);
      put(dwBase+1536+512*row+x, inv(z)*iv%q, inv(v)*D%q);
    }
  }

  // Factor w^(xy) at x = 16h + l. Each direction stores the table
  // in its own load order. The other half-line needs just one bit.
  auto lineWeight = [&](u32 y) { return weight(2*(y+524288*((3-y%3)*2%3))); };
  const u64 shift = lineWeight(512);
  for (u32 y=0; y<512; ++y) {
    const u64 z = lineWeight(y), v = inv(z);
    for (u32 j=0; j<16; ++j) {
      tw(270336+y*16+j, j*y, z);
      tw(286720+j*1024+y, j*y, v);
    }
    for (u32 j=0; j<32; ++j) {
      tw(303104+y*32+j, 16*j*y);
      tw(335872+j*1024+y, 16*j*y);
    }
    const u64 step = lineWeight(y+512)*v%q;
    const u32 half = step != shift;
    if (step*(1+half)%q != shift) throw "Invalid small-field half-line";
    data[368640+y] = {half, half};
  }
  for (u32 x=0; x<512; ++x) {
    for (u32 j=0; j<2; ++j) {
      const u64 d = shift * inv(j+1) % q;
      tw(369152+512*j+x, x*512, d);
      tw(370176+512*j+x, x*512, inv(d));
    }
  }

  vector<double> buf(data.size());
  std::memcpy(buf.data(), data.data(), data.size()*sizeof(Val));
  return buf;
}
}

Gpu::Gpu(GpuCommon s, FFTConfig fft, u64 E, const vector<KeyVal>& extraConf, bool logFftSize, const vector<KeyVal>& fftUses) :
  shared(s),
  background{shared.background},
  args{gpuArgs(*shared.args, fft.spec(), fftUses, extraConf, true, E, shared.context->deviceId())},
  E(E),
  N(fft.shape.size()),
  fft(fft),
  WIDTH(fft.shape.width),
  SMALL_H(fft.shape.height),
  BIG_H(SMALL_H * fft.shape.middle),
  hN(N / 2),
  nW(fft.shape.nW(args.radix8At256(fft.shape.spec(), false))),
  nH(fft.shape.nH(args.radix8At256(fft.shape.spec(), true))),
  useLongCarry{args.carry == CARRY_64},
  queue{*shared.context, args.profile, false, args.value("SLEEP_WAIT", -1)},
      
  compiler{args, shared.context, clDefines(args, shared.context->deviceId(), fft, nW, nH, extraConf, E, logFftSize, tail_single_wide, tail_single_kernel, in_place, pad_size, wmul,
                               multi_q, fieldQueueLayout, l2_striping, tail_split, carry_split, graphs, zero_q)},

#define K(name, ...) name(#name, &compiler, profile.make(#name), &queue, __VA_ARGS__)

  small25(fft.shape.fft_type==FFT323161 && WIDTH==512 && SMALL_H==512 && BIG_H==3072 &&
           E>=144967297 && E<=146000000 && nH==8 && nW==8 && in_place==1 &&
           tail_single_kernel && !tail_single_wide && multi_q && !l2_striping &&
           fieldQueueLayout==0 && args.value("H7_LINK",0)>=1 && args.value("H7_LINK",0)<=8 && !args.value("PDL",0) &&
           args.value("PFA_LINEAR",0)==1 && args.value("HYBRID_WEIGHT_TABLE",0)==3 &&
           (args.value("FASTFP",0)&1) && args.value("H7_CRT",0)==1 &&
           args.value("H7_CARRY",0)==3 && args.value("CRT_HYBRID_ORDER",0)==1 &&
           args.value("INPLACE_TILE",16)==16 && args.value("INPLACE_TILE31",16)==16 &&
           !args.value("H7_ROW",0) && !args.value("FASTBITS",0) &&
           args.value("H7_LT",3)>=1 && args.value("H7_LT",3)<=8 &&
           args.value("H7_LO",3)>=1 && args.value("H7_LO",3)<=8 &&
           args.value("AXIS_WEIGHT",0)==5 && !args.value("NTT_TRANSPOSE31",0) && !useLongCarry ? args.value("QR25",0):0),
#define DUALSH(key) (kernelDefines(key)+toDefine("QR25",small25)+" ")
  K(kSmallIn,   "fftmiddlein.cl", "fftMiddleInGF31",2*hN/(BIG_H/SMALL_H),DUALSH(KLINK)+toDefine("H7_LINK",args.value("H7_LINK",0))+" "+numRegisters(MIDIN31) + h7Direct(args,fft,1,0)),
  K(kSmallTail, "tailsquare.cl","tailSquareGF31",2*hN/nH,DUALSH(KLINK)+toDefine("H7_LINK",args.value("H7_LT",args.value("H7_LINK",0)))+toDefine("H7_SHARED",args.value("H7_SHARED",0))+" "+numRegisters(TAIL31)),
  K(kSmallOut, "fftmiddleout.cl","fftMiddleOutGF31",2*hN/(BIG_H/SMALL_H),DUALSH(KLINK)+toDefine("H7_LINK",args.value("H7_LO",args.value("H7_LINK",0)))+" "+numRegisters(MIDOUT31) + h7Direct(args,fft,2,0)),
  K(kSmallCarry,"carryfused.cl","carryFused",WIDTH*(BIG_H+wmul)/nW,DUALSH(KALL)+numRegisters(CARRYFUSED)+carrySeedOption(args,fft,nW)),
  K(kSmallCarryROE,"carryfused.cl","carryFused",WIDTH*(BIG_H+wmul)/nW,DUALSH(KALL)+numRegisters(CARRYFUSED)+carrySeedOption(args,fft,nW)+"-DROE=1"),
  K(kSmallConvert,"carryfused.cl","dualConvert",hN/nW,DUALSH(KALL)+carrySeedOption(args,fft,nW)+toDefine("QR25_CONVERT",1)),
#undef DUALSH
  K(kLinkIn,   "fftmiddlein.cl", "fftMiddleInGF31", 2*hN/(BIG_H/SMALL_H), kernelDefines(KLINK)+toDefine("H7_LINK",args.value("H7_LINK",0))+" "+numRegisters(MIDIN31) + h7Direct(args,fft,1,0)),
  K(kLinkTail, "tailsquare.cl", "tailSquareGF31", 2*hN/nH, kernelDefines(KLINK)+toDefine("H7_LINK",args.value("H7_LT",args.value("H7_LINK",0)))+toDefine("H7_SHARED",args.value("H7_SHARED",0))+" "+numRegisters(TAIL31)),
  K(kLinkOut,  "fftmiddleout.cl", "fftMiddleOutGF31", 2*hN/(BIG_H/SMALL_H), kernelDefines(KLINK)+toDefine("H7_LINK",args.value("H7_LO",args.value("H7_LINK",0)))+" "+numRegisters(MIDOUT31) + h7Direct(args,fft,2,0)),
  K(kfftMidIn,             "fftmiddlein.cl",  "fftMiddleIn",  hN / (BIG_H / SMALL_H), kernelDefines(KFP) + numRegisters(MIDIN) + h7Transpose(args,fft,"H7_X32",2) + h7Direct(args,fft,1,32)),
// With PFA every row frequency has its own pair of self-paired tail lines, see tailSquareZero
#define PFA_ROWS (fft.isPfa() ? fft.shape.pfaRadix() : 1u)
// The FP side of a PFA hybrid pairs the tail rows k3 and R - k3 (see base.cl): tailSquareZero does 2 + (R - 1) / 2 workgroups, the
// two-kernel tailSquare PFA_FP_TAIL_PAIRS pairs of lines
#define PFA_FP (fft.isPfa() && (fft.FFT_FP64 || fft.FFT_FP32))
#define PFA_FP2 (PFA_FP && !tail_single_kernel)      // The two-kernel FP tail; with one kernel the stock H/2 pairs apply
#define PFA_FP_TW (WIDTH * (fft.shape.middle / fft.shape.pfaRadix()))
#define PFA_FP_ZERO_THREADS (SMALL_H / nH * (2 + (fft.shape.pfaRadix() - 1) / 2))
#define PFA_FP_MAIN_THREADS (SMALL_H / nH * (tail_single_wide ? 1 : 2) * (PFA_FP_TW / 2 - 1 + (fft.shape.pfaRadix() - 1) / 2 * (PFA_FP_TW - 1)))
  K(kfftHin,               "ffthin.cl",  "fftHin",  hN / nH, kernelDefines(KFP)),
  K(ktailSquareZero,       "tailsquare.cl", "tailSquareZero", PFA_FP ? PFA_FP_ZERO_THREADS : SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(KFP)),
  K(ktailSquare,           "tailsquare.cl", "tailSquare",
                                               PFA_FP2 ? PFA_FP_MAIN_THREADS :
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailSquare with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailSquare with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailSquare with two kernels
                                               hN / nH / 2, kernelDefines(KFP) + numRegisters(TAIL)),              // Single-wide tailSquare with one kernel
  K(ktailMulZero,          "tailmul.cl", "tailMulZero", PFA_FP ? PFA_FP_ZERO_THREADS : SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(KFP)),
  K(ktailMulLowZero,       "tailmul.cl", "tailMulZero", PFA_FP ? PFA_FP_ZERO_THREADS : SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(KFP) + "-DMUL_LOW=1"),
  K(ktailMul,              "tailmul.cl", "tailMul",
                                               PFA_FP2 ? PFA_FP_MAIN_THREADS :
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailMul with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailMul with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailMul with two kernels
                                               hN / nH / 2, kernelDefines(KFP)),                                       // Single-wide tailMul with one kernel
  K(ktailMulLow,           "tailmul.cl", "tailMul",
                                               PFA_FP2 ? PFA_FP_MAIN_THREADS :
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailMul with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailMul with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailMul with two kernels
                                               hN / nH / 2, kernelDefines(KFP) + "-DMUL_LOW=1"),                       // Single-wide tailMul with one kernel
  K(kfftMidOut,            "fftmiddleout.cl", "fftMiddleOut", hN / (BIG_H / SMALL_H), kernelDefines(KFP) + numRegisters(MIDOUT) + h7Transpose(args,fft,"H7_X32",2) + h7Direct(args,fft,2,32)),
  K(kfftW,                 "fftw.cl", "fftW", hN / nW, kernelDefines(KFP)),

  K(kfftMidInGF31,         "fftmiddlein.cl",  "fftMiddleInGF31",  hN / (BIG_H / SMALL_H), kernelDefines(K31) + numRegisters(MIDIN31) + h7Transpose(args,fft,"H7_X31",1) + nttCompileOption(args,"NVRTC_NTT_MIDDLE31") + oddMiddleFold(args,fft,false) + h7Direct(args,fft,1,31)),
  K(kfftHinGF31,           "ffthin.cl",  "fftHinGF31",  hN / nH, kernelDefines(K31)),
  K(ktailSquareZeroGF31,   "tailsquare.cl", "tailSquareZeroGF31", SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(K31)),
  K(ktailSquareGF31,       "tailsquare.cl", "tailSquareGF31",
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailSquare with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailSquare with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailSquare with two kernels
                                               hN / nH / 2, kernelDefines(K31) + numRegisters(TAIL31) + nttCompileOption(args,"NVRTC_NTT_TAIL31")),            // Single-wide tailSquare with one kernel
  K(ktailMulZeroGF31,      "tailmul.cl", "tailMulZeroGF31", SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(K31)),
  K(ktailMulLowZeroGF31,   "tailmul.cl", "tailMulZeroGF31", SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(K31) + "-DMUL_LOW=1"),
  K(ktailMulGF31,          "tailmul.cl", "tailMulGF31",
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailMul with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailMul with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailMul with two kernels
                                               hN / nH / 2, kernelDefines(K31)),                                       // Single-wide tailMul with one kernel
  K(ktailMulLowGF31,       "tailmul.cl", "tailMulGF31",
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailMul with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailMul with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailMul with two kernels
                                               hN / nH / 2, kernelDefines(K31) + "-DMUL_LOW=1"),                       // Single-wide tailMul with one kernel
  K(kfftMidOutGF31,        "fftmiddleout.cl", "fftMiddleOutGF31", hN / (BIG_H / SMALL_H), kernelDefines(K31) + numRegisters(MIDOUT31) + h7Transpose(args,fft,"H7_X31",1) + nttCompileOption(args,"NVRTC_NTT_MIDDLE31") + oddMiddleFold(args,fft,false) + h7Direct(args,fft,2,31)),
  K(kfftWGF31,             "fftw.cl", "fftWGF31", hN / nW, kernelDefines(K31)),

  K(kfftMidInGF61,         "fftmiddlein.cl",  "fftMiddleInGF61",  hN / (BIG_H / SMALL_H), kernelDefines(K61) + numRegisters(MIDIN61) + h7Transpose(args,fft,"H7_X61",1) + nttCompileOption(args,"NVRTC_NTT_MIDDLE61") + oddMiddleFold(args,fft,true) + h7Direct(args,fft,1,61)),
  K(kfftHinGF61,           "ffthin.cl",  "fftHinGF61",  hN / nH, kernelDefines(K61)),
  K(ktailSquareZeroGF61,   "tailsquare.cl", "tailSquareZeroGF61", SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(K61) + pair61Option(args,fft)),
  K(ktailSquareGF61,       "tailsquare.cl", "tailSquareGF61",
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailSquare with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailSquare with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailSquare with two kernels
                                               hN / nH / 2, kernelDefines(K61) + numRegisters(TAIL61) + pair61Option(args,fft) + nttCompileOption(args,"NVRTC_NTT_TAIL61")),            // Single-wide tailSquare with one kernel
  K(ktailMulZeroGF61,      "tailmul.cl", "tailMulZeroGF61", SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(K61)),
  K(ktailMulLowZeroGF61,   "tailmul.cl", "tailMulZeroGF61", SMALL_H / nH * 2 * PFA_ROWS, kernelDefines(K61) + "-DMUL_LOW=1"),
  K(ktailMulGF61,          "tailmul.cl", "tailMulGF61",
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailMul with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailMul with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailMul with two kernels
                                               hN / nH / 2, kernelDefines(K61)),                                       // Single-wide tailMul with one kernel
  K(ktailMulLowGF61,       "tailmul.cl", "tailMulGF61",
                                               !tail_single_wide && !tail_single_kernel ? hN / nH - SMALL_H / nH * 2 * PFA_ROWS : // Double-wide tailMul with two kernels
                                               !tail_single_wide ? hN / nH :                                           // Double-wide tailMul with one kernel
                                               !tail_single_kernel ? hN / nH / 2 - SMALL_H / nH * PFA_ROWS :                      // Single-wide tailMul with two kernels
                                               hN / nH / 2, kernelDefines(K61) + "-DMUL_LOW=1"),                       // Single-wide tailMul with one kernel
  K(kfftMidOutGF61,        "fftmiddleout.cl", "fftMiddleOutGF61", hN / (BIG_H / SMALL_H), kernelDefines(K61) + numRegisters(MIDOUT61) + h7Transpose(args,fft,"H7_X61",1) + nttCompileOption(args,"NVRTC_NTT_MIDDLE61") + oddMiddleFold(args,fft,true) + h7Direct(args,fft,2,61)),
  K(kfftWGF61,             "fftw.cl", "fftWGF61", hN / nW, kernelDefines(K61)),

  K(kfftP,                 "fftp.cl", "fftP", hN / nW, kernelDefines(KALL)),
  K(kCarryA,               "carry.cl", "carry", hN / CARRY_LEN, kernelDefines(KALL)),
  K(kCarryAROE,            "carry.cl", "carry", hN / CARRY_LEN, kernelDefines(KALL) + "-DROE=1"),
  K(kCarryM,               "carry.cl", "carry", hN / CARRY_LEN, kernelDefines(KALL) + "-DMUL3=1"),
  K(kCarryMROE,            "carry.cl", "carry", hN / CARRY_LEN, kernelDefines(KALL) + "-DMUL3=1 -DROE=1"),
  K(kCarryLL,              "carry.cl", "carry", hN / CARRY_LEN, kernelDefines(KALL) + "-DLL=1"),
  K(kCarryFused,           "carryfused.cl", "carryFused", WIDTH * (BIG_H + wmul) / nW, kernelDefines(KALL) + numRegisters(CARRYFUSED) + carrySeedOption(args, fft, nW) + (fft.shape.fft_type==FFT3161 ? nttCompileOption(args,"NVRTC_NTT_CARRY") : string{})),
  K(kCarryFusedROE,        "carryfused.cl", "carryFused", WIDTH * (BIG_H + wmul) / nW, kernelDefines(KALL) + numRegisters(CARRYFUSED) + carrySeedOption(args, fft, nW) + (fft.shape.fft_type==FFT3161 ? nttCompileOption(args,"NVRTC_NTT_CARRY") : string{}) + "-DROE=1"),
  K(kCarryFusedMul,        "carryfused.cl", "carryFused", WIDTH * (BIG_H + wmul) / nW, kernelDefines(KALL) + numRegisters(CARRYFUSED) + carrySeedOption(args, fft, nW) + (fft.shape.fft_type==FFT3161 ? nttCompileOption(args,"NVRTC_NTT_CARRY") : string{}) + "-DMUL3=1"),
  K(kCarryFusedMulROE,     "carryfused.cl", "carryFused", WIDTH * (BIG_H + wmul) / nW, kernelDefines(KALL) + numRegisters(CARRYFUSED) + carrySeedOption(args, fft, nW) + (fft.shape.fft_type==FFT3161 ? nttCompileOption(args,"NVRTC_NTT_CARRY") : string{}) + "-DMUL3=1 -DROE=1"),
  K(kCarryFusedLL,         "carryfused.cl", "carryFused", WIDTH * (BIG_H + wmul) / nW, kernelDefines(KALL) + numRegisters(CARRYFUSED) + carrySeedOption(args, fft, nW) + (fft.shape.fft_type==FFT3161 ? nttCompileOption(args,"NVRTC_NTT_CARRY") : string{}) + "-DLL=1"),

  K(carryB,                "carryb.cl", "carryB",   hN / CARRY_LEN, kernelDefines(KALL)),

  // 64
  K(transpIn,  "transpose.cl", "transposeIn",  hN / 64),
  K(transpOut, "transpose.cl", "transposeOut", hN / 64),

  K(readResidue, "etc.cl", "readResidue", 32, "-DREADRESIDUE=1"),

  // 256
  K(kernIsEqual, "etc.cl", "isEqual", 256 * 256, "-DISEQUAL=1"),
  K(sum64,       "etc.cl", "sum64",   256 * 256, "-DSUM64=1"),

  K(testTrig, "selftest.cl", "testTrig", 256 * 256),
  K(testFFT4, "selftest.cl", "testFFT4", 256),
  K(testFFT14, "selftest.cl", "testFFT14", 256),
  K(testFFT15, "selftest.cl", "testFFT15", 256),
  K(testFFT, "selftest.cl", "testFFT", 256),
  K(testTime, "selftest.cl", "testTime", 4096 * 64),

#undef K

  bufTrigH{shared.bufCache->smallTrigCombo(&args, fft, WIDTH, fft.shape.middle, SMALL_H, nH, tail_single_wide)},
  bufTrigM{shared.bufCache->middleTrig(&args, fft, SMALL_H, BIG_H / SMALL_H, WIDTH)},
  bufTrigW{shared.bufCache->smallTrig(&args, fft, WIDTH, nW, fft.shape.middle, SMALL_H, nH, tail_single_wide)},

  weights{genWeights(fft, E, WIDTH, BIG_H, nW, isNvidiaGpu(shared.context->deviceId()), args.value("NTT_WEIGHT_TABLE",0), carrySeedMode(args, fft, nW), hybridWeightTableMode(args, fft), h7Layout(args, fft))},
  bufConstWeights{shared.context, std::move(weights.weightsConstIF)},
  bufWeights{shared.context,      std::move(weights.weightsIF)},
  bufSmall25{shared.context,Small25::tables(small25,E)},

#define BUF(name, ...) name{profile.make(#name), &queue, __VA_ARGS__}

  // GPU Buffers containing integer data.  Since this buffer is type i64, if fft.WordSize < 8 then we need less memory allocated.
  BUF(bufData, N * fft.WordSize / sizeof(Word)),
  BUF(bufAux, N * fft.WordSize / sizeof(Word)),
  BUF(bufCheck, N * fft.WordSize / sizeof(Word)),
  // Every double-word (i.e. N/2) produces one carry. In addition we may have one extra group thus WIDTH more carries.
  // FFT323161's 96-bit carries add a second plane of i32s (see csStore in carryfused.cl)
  BUF(bufCarry, (N / 2 + WIDTH) * (fft.shape.fft_type == FFT323161 ? 3 : 2) / 2),
  BUF(bufReady, (N / 2 + WIDTH) / 32), // Every wavefront (32 or 64 lanes) needs to signal "carry is ready"

  BUF(bufSmallOut, 256),
  BUF(bufSumOut,     1),
  BUF(bufTrue,       1),
  BUF(bufROE, ROE_SIZE + 2),
  BUF(bufStatsCarry, CARRY_SIZE + 2),

  BUF(buf1, TOTAL_DATA_SIZE(fft, WIDTH, fft.shape.middle, SMALL_H, in_place, pad_size)),
  BUF(buf2, TOTAL_DATA_SIZE(fft, WIDTH, fft.shape.middle, SMALL_H, in_place, pad_size)),
  BUF(buf3, TOTAL_DATA_SIZE(fft, WIDTH, fft.shape.middle, SMALL_H, in_place, pad_size)),
#undef BUF

  statsBits{u32(args.value("STATS", 0))},
  timeBufVect{profile.make("proofBufVect")},

  recorded_kernels{},
  recorded_kernel_args{},

  use_graphs{},
  graph_square{}
{    
  float const bitsPerWord = E / float(N);
  if (logFftSize) {
    log("FFT: %s %s (%.2f bpw)\n", numberK(N).c_str(), fft.spec().c_str(), bitsPerWord);

    // Sometimes we do want to run a FFT beyond a reasonable BPW (e.g. during -ztune), and these situations
    // coincide with logFftSize == false
    if (fft.maxExp() < E) {
      log("Warning: %s (max %" PRIu64 ") may be too small for %" PRIu64 "\n", fft.spec().c_str(), fft.maxExp(), E);
    }
  }

  if (bitsPerWord < fft.minBpw()) {
    log("FFT size too large for exponent (%.2f bits/word < %.2f bits/word).\n", bitsPerWord, fft.minBpw());
    throw "FFT size too large";
  }

  // carryFused computes each pair's carry-out before it knows the carry-in from the previous line, then adds the carry-in to
  // the pair's low word and leaves that word's excess, about sqrt(N) in size, unnormalized in the high word.  When 2^bpw is not
  // well above sqrt(N) the inflated words make the next squaring's outputs larger, which inflates the words further, until the
  // convolution overflows.  On a Titan V this failed up to bpw = log2(N)/2 - 0.2 and showed inflated carries up to
  // log2(N)/2 - 0.1; a model of the carry scheme (tools/fused_carry_model.py) is back to long carry's magnitudes by log2(N)/2 + 0.5.
  useLongCarry = useLongCarry || (bitsPerWord < std::max(10.0, 0.5 * log2(double(N)) + 0.5));

  if (useLongCarry) { log("Using long carry!\n"); }

  if (fft.FFT_FP64 || fft.FFT_FP32) {
    kfftMidIn.setFixedArgs(3, bufTrigM);
    kfftHin.setFixedArgs(3, bufTrigH);
    ktailSquareZero.setFixedArgs(2, bufTrigH);
    ktailSquare.setFixedArgs(3, bufTrigH);
    ktailMulZero.setFixedArgs(3, bufTrigH);
    ktailMulLowZero.setFixedArgs(3, bufTrigH);
    ktailMulLow.setFixedArgs(4, bufTrigH);
    ktailMul.setFixedArgs(4, bufTrigH);
    kfftMidOut.setFixedArgs(3, bufTrigM);
    kfftW.setFixedArgs(2, bufTrigW);
  }

  if (fft.NTT_GF31) {
    kfftMidInGF31.setFixedArgs(3, bufTrigM);
    kLinkIn.setFixedArgs(3,bufTrigM);
    kLinkTail.setFixedArgs(3,bufTrigH);
    kLinkOut.setFixedArgs(3,bufTrigM);
    kfftHinGF31.setFixedArgs(3, bufTrigH);
    ktailSquareZeroGF31.setFixedArgs(2, bufTrigH);
    ktailSquareGF31.setFixedArgs(3, bufTrigH);
    ktailMulZeroGF31.setFixedArgs(3, bufTrigH);
    ktailMulLowZeroGF31.setFixedArgs(3, bufTrigH);
    ktailMulLowGF31.setFixedArgs(4, bufTrigH);
    ktailMulGF31.setFixedArgs(4, bufTrigH);
    kfftMidOutGF31.setFixedArgs(3, bufTrigM);
    kfftWGF31.setFixedArgs(2, bufTrigW);
  }

  if (fft.NTT_GF61) {
    kfftMidInGF61.setFixedArgs(3, bufTrigM);
    kfftHinGF61.setFixedArgs(3, bufTrigH);
    ktailSquareZeroGF61.setFixedArgs(2, bufTrigH);
    ktailSquareGF61.setFixedArgs(3, bufTrigH);
    ktailMulZeroGF61.setFixedArgs(3, bufTrigH);
    ktailMulLowZeroGF61.setFixedArgs(3, bufTrigH);
    ktailMulLowGF61.setFixedArgs(4, bufTrigH);
    ktailMulGF61.setFixedArgs(4, bufTrigH);
    kfftMidOutGF61.setFixedArgs(3, bufTrigM);
    kfftWGF61.setFixedArgs(2, bufTrigW);
  }

  if (fft.FFT_FP64 || fft.FFT_FP32) {                         // The FP versions take bufWeight arguments
    kfftP.setFixedArgs(2, bufTrigW, bufWeights);
    for (Kernel* k : {&kCarryA, &kCarryAROE, &kCarryM, &kCarryMROE, &kCarryLL}) { k->setFixedArgs(3, bufCarry, bufWeights); }
    for (Kernel* k : {&kCarryA, &kCarryM, &kCarryLL}) { k->setFixedArgs(5, bufStatsCarry); }
    for (Kernel* k : {&kCarryAROE, &kCarryMROE})      { k->setFixedArgs(5, bufROE); }
    for (Kernel* k : {&kCarryFused, &kCarryFusedROE, &kCarryFusedMul, &kCarryFusedMulROE, &kCarryFusedLL}) {
      k->setFixedArgs(3, bufCarry, bufReady, bufTrigW, bufConstWeights, bufWeights);
    }
    for (Kernel* k : {&kCarryFusedROE, &kCarryFusedMulROE})           { k->setFixedArgs(8, bufROE); }
    for (Kernel* k : {&kCarryFused, &kCarryFusedMul, &kCarryFusedLL}) { k->setFixedArgs(8, bufStatsCarry); }
  } else {
    kfftP.setFixedArgs(2, bufTrigW);
    for (Kernel* k : {&kCarryA, &kCarryAROE, &kCarryM, &kCarryMROE, &kCarryLL}) { k->setFixedArgs(3, bufCarry); }
    for (Kernel* k : {&kCarryA, &kCarryM, &kCarryLL}) { k->setFixedArgs(4, bufStatsCarry); }
    for (Kernel* k : {&kCarryAROE, &kCarryMROE})      { k->setFixedArgs(4, bufROE); }
    for (Kernel* k : {&kCarryFused, &kCarryFusedROE, &kCarryFusedMul, &kCarryFusedMulROE, &kCarryFusedLL}) {
      k->setFixedArgs(3, bufCarry, bufReady, bufTrigW);
    }
    for (Kernel* k : {&kCarryFusedROE, &kCarryFusedMulROE}) { k->setFixedArgs(6, bufROE); }
    for (Kernel* k : {&kCarryFused, &kCarryFusedMul, &kCarryFusedLL}) { k->setFixedArgs(6, bufStatsCarry); }
  }

  if (fft.shape.fft_type == FFT3161 && args.value("NTT_WEIGHT_TABLE",0)) {
    for (Kernel* k : {&kCarryFused, &kCarryFusedROE, &kCarryFusedMul, &kCarryFusedMulROE, &kCarryFusedLL}) k->setFixedArgs(7, bufWeights);
  }

  if (small25) {
    kSmallIn.setFixedArgs(3,bufTrigM,bufSmall25);
    kSmallTail.setFixedArgs(3,bufTrigH,bufSmall25);
    kSmallOut.setFixedArgs(3,bufTrigM,bufSmall25);
    for(Kernel* k:{&kSmallCarry,&kSmallCarryROE})k->setFixedArgs(3,bufCarry,bufReady,bufTrigW,bufConstWeights,bufWeights);
    kSmallCarry.setFixedArgs(8,bufStatsCarry,bufSmall25);
    kSmallCarryROE.setFixedArgs(8,bufROE,bufSmall25);
    kSmallConvert.setFixedArgs(2,bufTrigW,bufWeights,bufSmall25);
    log("Small-25 PRP inner loop (q=39845887). Normal checks use the original fields.\n");
  }
  carryB.setFixedArgs(1, bufCarry);

  kernIsEqual.setFixedArgs(2, bufTrue);

  bufReady.zero();
  bufROE.zero();
  bufStatsCarry.zero();
  bufTrue.write({1});

  if (args.verbose >= 99) {
    selftestTrig();
  }

  if (multi_q) {
    const bool threeQueues = fieldQueueLayout == 1 || fieldQueueLayout == 4;
    auxQueues.reserve(threeQueues ? 2 : 1);
    auxQueues.emplace_back(*shared.context, args.profile, true);
    if (threeQueues) auxQueues.emplace_back(*shared.context, args.profile, true);
    fieldQueues[1] = &queue;
    fieldQueues[2] = (fft.shape.fft_type == FFT323161 || fft.shape.fft_type == FFT3161) ? &queue : &auxQueues[0];
    fieldQueues[3] = &auxQueues[0];
    if (threeQueues) {
      fieldQueues[2] = &auxQueues[1];
    } else if (fieldQueueLayout == 2 || fieldQueueLayout == 3) {
      fieldQueues[2] = &auxQueues[0];
      if (fieldQueueLayout == 2) fieldQueues[3] = &queue;
    }
  }
  if (zero_q) {
    for (size_t i = 0; i <= auxQueues.size(); ++i) { zeroQueues.push_back(Queue{*shared.context, args.profile, true}); }
  }

  // Set flag indicating we're going to use CUDA graphs.
  use_graphs = graph_square[0].isSupported(shared.context->deviceId()) && graphs;

  // Set L1 cache configuration.  Really we should only do this once rather than once per worker.
  // However, the current way PRPLL is organized would then make this option hard to tune.
#if CUDA_BACKEND
    cudaSetL1Config(args.value("L1CUDA", 0));

    // Optionally mark some "hot" buffers for persisting L2 treatment (Volta+, needs CUDA_VERSION >= 11000).
    // Bitmask: 1=buf1 (the hot middle/tail buffer), 2=trig tables, 4=carryShuttle (bufCarry+bufReady).
    if (u32 const l2persist = args.value("L2PERSIST", 0)) {
      // Reserve a fraction of the device's max persisting L2 cache size for this context; without
      // this the driver's own (usually much smaller) default caps how much of the access-policy
      // window below actually gets persisting treatment. Percent of max, default 100.
      cudaSetL2PersistLimit(args.value("L2PERSISTPCT", 100));

      std::vector<cl_mem> l2bufs;
      if (l2persist & 1) { l2bufs.push_back(buf1.get()); }
      if (l2persist & 2) { l2bufs.push_back(bufTrigH->get()); l2bufs.push_back(bufTrigM->get()); l2bufs.push_back(bufTrigW->get()); }
      if (l2persist & 4) { l2bufs.push_back(bufCarry.get()); l2bufs.push_back(bufReady.get()); }

      // The access-policy window is a per-STREAM setting. With MULTI_Q, GF61 work (the larger
      // share of buf1's data) runs on auxQueues[0], a separate stream from the main queue -- so
      // it must get the same window too, or its buf1 traffic gets no persisting treatment at all.
      const auto l2ratio=args.value("L2RATIO",0),l2base=args.value("L2BASE",0);
      if(l2ratio < -100 || l2ratio > 100 || l2base < 0 || l2base > 4)throw "Invalid window";
      cudaSetL2Persistent(queue.get(), l2bufs,l2ratio,l2base);
      for (auto& auxQueue : auxQueues) { cudaSetL2Persistent(auxQueue.get(), l2bufs,l2ratio,l2base); }
      for (auto& zeroQueue : zeroQueues) { cudaSetL2Persistent(zeroQueue.get(), l2bufs,l2ratio,l2base); }
    }
#endif

  // Process the queue.  I don't know if this is really needed.
  queue.finish();
}

// Optionallly split some of the MiddleIn/Tail/MiddleOut kernels off of executing on the main queue to run on an auxiliary queue.
// This will increase GPU occupancy but will negatively impact L2 cache coherency.
// If the L2 cache is large enough so that all FFT data fits in the cache, this ought to be a win.
// If the L2 cache is small enough such that L2 cache hits are very low anyway, this might be a win.
void Gpu::splitQueue() {
  // Queue a sync event in the main queue.  Have all auxiliary queues wait on the event.
  EventHolder event = queue.createSyncEvent();
  for (auto & auxQueue : auxQueues) {
    auxQueue.waitForSyncEvent(&event);
  }
}

void Gpu::mergeQueue() {
  // Queue a sync event in each auxiliary queue(s).  Wait on the event(s) in the main queue.
  for (auto & auxQueue : auxQueues) {
    EventHolder event = auxQueue.createSyncEvent();
    queue.waitForSyncEvent(&event);
  }
}

// We've finished the "bottom half" of a squaring or multiply.  Replay the recorded bottom half kernel calls.
void Gpu::endBottomHalf() {
  replay();
  // Increment the squaring count.  The queue's squarings/multiplies count determines how long to sleep when the queue is full.
  // We only do this for the main command queue.  Auxiliary queues are not allowed to cause a CPU sleep.
  queue.incSquareCount();
}

// Replay the recorded bottom half kernels in a cache friendly order.  We support several options here using multiple openCl command queues.
void Gpu::replay() {
  // If there are no recorded kernels to replay, we're done
  if (recorded_kernels.size() == 0) return;
#ifdef CUDA_BACKEND
  const auto link=args.value("H7_LINK",0);
  const auto lt=args.value("H7_LT",link), lo=args.value("H7_LO",link);
  if (lt>=1 && lt<=8 && lo>=1 && lo<=8 && link<=8 && link>0 && fft.shape.fft_type==FFT323161 &&
      fft.shape.width==512 && fft.shape.height==512 && (fft.shape.middle==7 || fft.shape.middle==6) &&
      nH==8 && nW==8 && in_place && tail_single_kernel && !tail_single_wide &&
      !l2_striping && multi_q && fieldQueueLayout==0 && !args.value("PDL",0) &&
      args.value("INPLACE_TILE",16)==args.value("INPLACE_TILE31",args.value("INPLACE_TILE",16)) &&
      recorded_kernels.size()==3 && recorded_kernel_args.size()==3 &&
      recorded_kernels[0]==KMIDIN && recorded_kernels[1]==KTAILSQUARE && recorded_kernels[2]==KMIDOUT &&
      recorded_kernel_args[0]==recorded_kernel_args[1] && recorded_kernel_args[1]==recorded_kernel_args[2]) {
    auto& buf=*recorded_kernel_args[0];
    splitQueue();
    if (small25Square) {
      kSmallIn(buf,buf,0u); kSmallTail(buf,buf,0u); kSmallOut(buf,buf,0u);
    } else {
    kLinkIn(buf,buf,0u);
    kLinkTail(buf,buf,0u);
    kLinkOut(buf,buf,0u);
    }
    for(int i=0;i<3;i++) replay_one(recorded_kernels[i],3,i,fieldQueues[3]);
    mergeQueue();
    static thread_local bool reported=false;
    if(!reported){reported=true; log("Linked FP32/GF31 grid %d/%d/%d\n",link,lt,lo);}
    recorded_kernels.clear();recorded_kernel_args.clear();
    return;
  }
  if (small25Square) throw "Dual square requires linked grids";
#endif

  // MULTI_Q and L2_STRIPING settings are this Gpu's (see clDefines), not args'

  // In the simplest case, we use one command queue and process one data type at a time.  By processing one data type at a time, we reduce maximum L2 cache used.
  // For example, a 4M GF61+GF31 NTT needs just 32MB L2 cache during GF61 processing of fftMiddleIn, tailSquare, and fftMiddleOut (and only 16MB duing GF31 processing).
  // Without MULTI_Q, PRPLL needs 32MB + 16MB of L2 cache by processing both fftMiddleIns, then both tailSquares, then both fftMiddleOuts.

  if ((!multi_q || fft.shape.fft_type == FFT64 || fft.shape.fft_type == FFT61 || fft.shape.fft_type == FFT31 || fft.shape.fft_type == FFT32) && !l2_striping) {
    for (int cache_group = 1; cache_group <= NUM_CACHE_GROUPS; ++cache_group) {
      // Check for irrelevant cache group
      if (cache_group == 1 && !(fft.FFT_FP64 || fft.FFT_FP32)) continue;
      if (cache_group == 2 && !fft.NTT_GF31) continue;
      if (cache_group == 3 && !fft.NTT_GF61) continue;

      // Iterate over the recorded kernels.  Execute each.
      int arg = 0;
      for (auto kern : recorded_kernels) {
        replay_one(kern, cache_group, arg);
        arg = replay_next_arg(kern, arg);
      }
    }
  }

  // The next simple case, we use two command queues and process one data type in each queue.  This works well for large L2 caches where all FFT data fits in the cache.
  // The extra command queue can hide the latency in starting up kernels for each data type.  Also occupancy may benefit as the queue may be executing kernels with different
  // workgroup size, register usage, and local memory usage.  This case requires an FFT using at least two data types.

  else if (multi_q && !l2_striping) {
    // Split all active field queues from the main stream.
    splitQueue();
    for (int pass = 1; pass <= NUM_CACHE_GROUPS; ++pass) {
      // Layout 4 submits the longest field first, using the same independent streams as layout 1.
      const int cache_group = fieldQueueLayout == 4 ? NUM_CACHE_GROUPS + 1 - pass : pass;
      // Check for irrelevant cache group
      if (cache_group == 1 && !(fft.FFT_FP64 || fft.FFT_FP32)) continue;
      if (cache_group == 2 && !fft.NTT_GF31) continue;
      if (cache_group == 3 && !fft.NTT_GF61) continue;

      Queue* const q = fieldQueues[cache_group];

      // Iterate over the recorded kernels.  Execute each.
      int arg = 0;
      for (auto kern : recorded_kernels) {
        replay_one(kern, cache_group, arg, q);
        arg = replay_next_arg(kern, arg);
      }
    }
    // Using multiple command queues, go back to a single command queue
    mergeQueue();
  }

  // The next case is L2 striping in one command queue.  The hope is two stripe groups plus one stripe are small enough to fit in the L2 caches
  // for the fftMiddleIn, tailSquare, and fftMiddleOut kernels.
  // Sadly, testing thusfar shows the extra overhead of more kernel launches and events/syncs outweighs the benefit of more L2 cache hits.
#ifdef ORIGINAL_VERSION         // Very readable, replaced by version below which merges the teo base_lo and base_hi kernel calls into one combined kernel call
  else if (!multi_q && l2_striping) {
    for (int cache_group = 1; cache_group <= NUM_CACHE_GROUPS; ++cache_group) {
      // Check for irrelevant cache group
      if (cache_group == 1 && !(fft.FFT_FP64 || fft.FFT_FP32)) continue;
      if (cache_group == 2 && !fft.NTT_GF31) continue;
      if (cache_group == 3 && !fft.NTT_GF61) continue;

      // Allow larger caches to do several L2 stripes in a single "stripe group" at a time (increases occupancy, reduces kernel launch costs).
      u32 stripe_group_size = l2_striping;

//For now, only support INPLACE with its 16x16 transpose      

      // Loop over all the stripes for this data type.  Let's define a stripe as one "column" of data processed by fftMiddleIn producing 16*MIDDLE tailSquare lines.
      // Since tailSquare operates on Hermetian pairs of lines, fftMiddleIn alternates operating on low stripes and high stripes.
      u32 num_stripes = fft.shape.width / 16;
      u32 num_stripe_groups = num_stripes / stripe_group_size;
      for (u32 i = 0; i < num_stripe_groups / 2; ++i) {
        // Base_lo refers to the starting fftMiddleIn column number (x coordinate).  When fftMiddleIn uses a 16x16 transpose, base_lo advances 16 at a time.
        // Base_hi refers to the fftMiddleIn column number that outputs the lines needed for Hermetian matching in tailSquare.
        u32 base_lo = i * stripe_group_size * 16;
        u32 base_hi = (num_stripe_groups - 1 - i) * stripe_group_size * 16;
        bool last_block = (base_hi == fft.shape.width / 2);

        // Iterate over the recorded kernels.  Execute each.
        int arg = 0;
        for (auto kern : recorded_kernels) {

          if (kern == KMIDIN) {
            u32 oneStripeKernelsToExecute = fft.shape.height / 16;
            // If MIDDLE is odd, the first fftMiddleIn call must be preceeded by a fftMiddleIn call to produce the special N/2 tailSquare line from the WIDTH/2 column.
            if (base_lo == 0 && (fft.shape.middle & 1)) {
              replay_one(kern, cache_group, arg, &queue, fft.shape.width / 2, oneStripeKernelsToExecute);
            }

            // Produce one stripe group.  The last base value must take into account that the N/2 stripe has already been done if MIDDLE is odd.
            u32 kernelsToExecute = stripe_group_size * oneStripeKernelsToExecute;
            replay_one(kern, cache_group, arg, &queue, base_lo, kernelsToExecute);

            u32 base = base_hi;                                                                                   // Read full base_hi stripe groups (usually)
            if (last_block && (fft.shape.middle & 1)) base += 16, kernelsToExecute -= oneStripeKernelsToExecute;  // Skip first stripe for last block if MIDDLE is odd
            if (kernelsToExecute) replay_one(kern, cache_group, arg, &queue, base, kernelsToExecute);
          }

          else if (kern == KFFTHIN) {
            // fftMiddleIn produces 16 * MIDDLE lines
            replay_one(kern, cache_group, arg, &queue, base_lo, stripe_group_size * 16 * fft.shape.middle);
            replay_one(kern, cache_group, arg, &queue, base_hi, stripe_group_size * 16 * fft.shape.middle);
          }
 
          else if (kern == KTAILSQUARE || kern == KTAILMUL || kern == KTAILMULLOW) {
            // fftMiddleIn produces 16 * MIDDLE lines in base_lo and base_hi.  tailSquare kernel processes 2 lines linked by Hermetian symmetry.
            // Tail kernels use two dimensions, the X coordinate bumps line number by one, the Y coordinate bumps line number by WIDTH.
            u32 kernelsToExecuteX = stripe_group_size * 16;
            u32 kernelsToExecuteY = (fft.shape.middle + 1) / 2;  // For base_lo, round odd middles up.

            // We can now completely process lines from the lower half of the base_lo stripe group (Hermetian mates are mostly in upper half of base_hi stripe group)
            replay_one(kern, cache_group, arg, &queue, base_lo, kernelsToExecuteX, kernelsToExecuteY);

            // We can process most lines from the lower half of the base_hi stripe group (Hermetian mates are mostly in upper half of base_lo stripe group)
            // The first line in the stripe group is the only line that is not ready for base_hi tail processing.
            u32 base = base_hi + 1;                                           // Skip first line in base_hi (usually)
            if (base_lo == 0) kernelsToExecuteX--;                            // Do one fewer line for the first tail call.
            if (base_hi == fft.shape.width / 2) base--, kernelsToExecuteX++;  // Last tail call does not skip first line
            if (fft.shape.middle & 1) kernelsToExecuteY--;                    // For base_hi, round odd middles down.
            replay_one(kern, cache_group, arg, &queue, base, kernelsToExecuteX, kernelsToExecuteY);
          }

          else if (kern == KMIDOUT) {
            u32 oneStripeKernelsToExecute = fft.shape.height / 16;
            u32 kernelsToExecute = stripe_group_size * oneStripeKernelsToExecute;

            // We've completely processed lines from the base_lo stripe group
            replay_one(kern, cache_group, arg, &queue, base_lo, kernelsToExecute);

            // The first stripe in the base_hi stripe group is not ready for output.
            u32 base = base_hi + 16;                                                                        // Skip first stripe in base_hi (usually)
            if (base_lo == 0) kernelsToExecute -= oneStripeKernelsToExecute;                                // Do one fewer stripe for the first midOut call.
            if (base_hi == fft.shape.width / 2) base -= 16, kernelsToExecute += oneStripeKernelsToExecute;  // Last midOut call does not skip first stripe
            if (kernelsToExecute) replay_one(kern, cache_group, arg, &queue, base, kernelsToExecute);
          }

          // Skip other kernels (KFFTW)
          else;

          // Advance argument index
          arg = replay_next_arg(kern, arg);
        }
      }

      // Iterate over the recorded kernels.  Execute any not already executed (KFFTW).
      // FFTW cannot benefit from L2 striping, it can only benefit from datatype grouping.
      int arg = 0;
      for (auto kern : recorded_kernels) {
        if (kern == KFFTW) replay_one(kern, cache_group, arg, &queue);
        arg = replay_next_arg(kern, arg);
      }
    }
  }
#endif

  // The next case is L2 striping in one command queue.  The hope is two stripe groups plus one stripe are small enough to fit in the L2 caches
  // for the fftMiddleIn, tailSquare, and fftMiddleOut kernels.
  // Sadly, testing thusfar shows the extra overhead of more kernel launches and events/syncs outweighs the benefit of more L2 cache hits.

  else if (!multi_q && l2_striping) {
    for (int cache_group = 1; cache_group <= NUM_CACHE_GROUPS; ++cache_group) {
      // Check for irrelevant cache group
      if (cache_group == 1 && !(fft.FFT_FP64 || fft.FFT_FP32)) continue;
      if (cache_group == 2 && !fft.NTT_GF31) continue;
      if (cache_group == 3 && !fft.NTT_GF61) continue;

      // Allow larger caches to do several L2 stripes in a single "stripe group" at a time (increases occupancy, reduces kernel launch costs).
      u32 stripe_group_size = l2_striping;

//For now, only support INPLACE with its 16x16 transpose      

      // Loop over all the stripes for this data type.  Let's define a stripe as one "column" of data processed by fftMiddleIn producing 16*MIDDLE tailSquare lines.
      // Since tailSquare operates on Hermetian pairs of lines, fftMiddleIn alternates operating on low stripes and high stripes.
      u32 num_stripes = fft.shape.width / 16;
      u32 num_stripe_groups = num_stripes / stripe_group_size;
      for (u32 i = 0; i < num_stripe_groups / 2; ++i) {
        bool last_block = (i == num_stripe_groups / 2 - 1);
        // Base_lo refers to the starting fftMiddleIn column number (x coordinate).  When fftMiddleIn uses a 16x16 transpose, base_lo advances 16 at a time.
        // Base_hi refers to the fftMiddleIn column number that outputs the lines needed for Hermetian matching in tailSquare.
        u32 base_lo = i * stripe_group_size * 16;
        // u32 base_hi = (num_stripe_groups - 1 - i) * stripe_group_size * 16;

        // Iterate over the recorded kernels.  Execute each.
        int arg = 0;
        for (auto kern : recorded_kernels) {

          if (kern == KMIDIN) {
            // Do midIn on base_lo and base_hi.  If MIDDLE is odd, the first midIn call must be preceeded by a midIn call to produce the special N/2 tailSquare
            // line from the WIDTH/2 column.  The last base pair must take into account that the N/2 stripe has already been done if MIDDLE is odd.
            u32 oneStripeKernelsToExecute = fft.shape.height / 16;
            u32 kernelsToExecute = 2 * stripe_group_size * oneStripeKernelsToExecute;
            if (base_lo == 0 && (fft.shape.middle & 1)) kernelsToExecute += oneStripeKernelsToExecute;
            if (last_block && (fft.shape.middle & 1)) kernelsToExecute -= oneStripeKernelsToExecute;
            replay_one(kern, cache_group, arg, &queue, base_lo, kernelsToExecute);
          }

          else if (kern == KFFTHIN) {
            // fftMiddleIn produces 2 * stripe_group_size * 16 * MIDDLE lines
            replay_one(kern, cache_group, arg, &queue, base_lo, 2 * stripe_group_size * 16 * fft.shape.middle);
          }
 
          else if (kern == KTAILSQUARE || kern == KTAILMUL || kern == KTAILMULLOW) {
            // We can now completely process lines from the lower half of the base_lo stripe group (Hermetian mates are mostly in upper half of base_hi stripe group)
            u32 half_size = (fft.shape.middle + 1) / 2;  // For base_lo, round odd middles up.
            u32 stripeGroupLines = stripe_group_size * 16;
            u32 kernelsToExecute = half_size * stripeGroupLines;
            // We can process most lines from the lower half of the base_hi stripe group (Hermetian mates are mostly in upper half of base_lo stripe group)
            // The first line in the stripe group is the only line that is not ready for base_hi tail processing.
            if (base_lo == 0) stripeGroupLines--;               // Do one fewer line for the first tail call.
            if (last_block) stripeGroupLines++;                 // Last tail call does not skip first line
            if (fft.shape.middle & 1) half_size--;              // For base_hi, round odd middles down.
            kernelsToExecute += half_size * stripeGroupLines;
            // Call the kernel
            replay_one(kern, cache_group, arg, &queue, base_lo, kernelsToExecute);
          }

          else if (kern == KMIDOUT) {
            u32 oneStripeKernelsToExecute = fft.shape.height / 16;
            u32 kernelsToExecute = 2 * stripe_group_size * oneStripeKernelsToExecute;
            // We've completely processed lines from the base_lo stripe group.
            // The first stripe in the base_hi stripe group is not ready for output.
            // The last stripe group will does an extra stripe.
            if (base_lo == 0) kernelsToExecute -= oneStripeKernelsToExecute;  // Do one fewer stripe for the first midOut call
            if (last_block) kernelsToExecute += oneStripeKernelsToExecute;    // Last midOut call does not skip first stripe
            replay_one(kern, cache_group, arg, &queue, base_lo, kernelsToExecute);
          }

          // Skip other kernels (KFFTW)
          else {}

          // Advance argument index
          arg = replay_next_arg(kern, arg);
        }
      }

      // Iterate over the recorded kernels.  Execute any not already executed (KFFTW).
      // FFTW cannot benefit from L2 striping, it can only benefit from datatype grouping.
      int arg = 0;
      for (auto kern : recorded_kernels) {
        if (kern == KFFTW) replay_one(kern, cache_group, arg, &queue);
        arg = replay_next_arg(kern, arg);
      }
    }
  }

  // The last case is L2 striping in two command queues.  The hope is four stripe groups plus two stripes are small enough to fit in the L2 caches for the
  // fftMiddleIn, tailSquare, and fftMiddleOut kernels.  The hope also is the dual queue approach hides the overhead introduced by more kernel launches.
  // Sadly, testing thusfar shows the extra overhead of more kernel launches and events/syncs outweighs the benefit of more L2 cache hits.

  else if (multi_q && l2_striping) {
    Queue *queues[2] = {&queue, &auxQueues[0]};
    EventHolder midInEvents[2];
    EventHolder tailEvents[2];

    splitQueue();
    for (int cache_group = 1; cache_group <= NUM_CACHE_GROUPS; ++cache_group) {
      bool has_unexecuted_kernels = false;

      // Check for irrelevant cache group
      if (cache_group == 1 && !(fft.FFT_FP64 || fft.FFT_FP32)) continue;
      if (cache_group == 2 && !fft.NTT_GF31) continue;
      if (cache_group == 3 && !fft.NTT_GF61) continue;

      // Allow larger caches to do several L2 stripes at a time (increases occupancy, reduces kernel launch costs).
      u32 stripe_group_size = l2_striping;

//For now, only support INPLACE with its 16x16 transpose      

      // Loop over all the stripes for this data type.  Let's define a stripe as one "column" of data processed by fftMiddleIn producing 16*MIDDLE tailSquare lines.
      // Since tailSquare operates on Hermetian pairs of lines, fftMiddleIn alternates operating on low stripes and high stripes.
      u32 num_stripes = fft.shape.width / 16;
      u32 num_stripe_groups = num_stripes / stripe_group_size;
      for (u32 i = 0; i < num_stripe_groups / 2; ++i) {
        int q = (i & 1);               // Index into which command queue to use
        u32 i_within_queue = i >> 1;
        bool last_i_within_queue = (i_within_queue == num_stripe_groups / 4 - 1);
        // Base_lo refers to the starting fftMiddleIn column number (x coordinate).  When fftMiddleIn uses a 16x16 transpose, base_lo advances 16 at a time.
        // Base_hi refers to the fftMiddleIn column number that outputs the lines needed for Hermetian matching in tailSquare.
        u32 base_lo = (i_within_queue + q * num_stripe_groups / 4) * stripe_group_size * 16;
        //u32 base_hi = fft.shape.width - stripe_group_size * 16 - base_lo;

        // Iterate over the recorded kernels.  Execute each.
        int arg = 0;
        for (auto kern : recorded_kernels) {

          if (kern == KMIDIN) {
            // Do midIn on base_lo and base_hi.  If MIDDLE is odd, the first midIn call must be preceeded by a midIn call to produce the special N/2 tailSquare
            // line from the WIDTH/2 column.  The first midIn call in the second command queue also must be preceeded by a midIn call to produce one L2 stripe.
            // The last base_hi in each queue must take into account pre-read stripes in the other queue.
#define q_requires_preread(q) (((q) == 0 && fft.shape.middle & 1) || ((q) == 1))
            u32 oneStripeKernelsToExecute = fft.shape.height / 16;
            u32 kernelsToExecute = 2 * stripe_group_size * oneStripeKernelsToExecute;
            if (i_within_queue == 0 && q_requires_preread(q)) kernelsToExecute += oneStripeKernelsToExecute;
            if (last_i_within_queue && q_requires_preread(!q)) kernelsToExecute -= oneStripeKernelsToExecute;
            replay_one(kern, cache_group, arg, queues[q], base_lo, kernelsToExecute);
            if (i_within_queue == 0 && q_requires_preread(q)) midInEvents[q] = queues[q]->createSyncEvent();
            // The last block must sync with a pre-read from the other command queue
            // BUG - if block is both i_within_queue == 0 and last_block_in_queue, then midInEvents[1] does not exist!
            // Sanity checking L2_STRIPING setting to a max of WIDTH/128 at startup eliminates this bug.
            if (last_i_within_queue && q_requires_preread(!q)) queues[q]->waitForSyncEvent(&midInEvents[!q]);
          }

          else if (kern == KFFTHIN) {
            // fftMiddleIn produces 2 * stripe_group_size * 16 * MIDDLE lines
            replay_one(kern, cache_group, arg, queues[q], base_lo, 2 * stripe_group_size * 16 * fft.shape.middle);
          }

          else if (kern == KTAILSQUARE || kern == KTAILMUL || kern == KTAILMULLOW) {
            // We can now completely process lines from the lower half of the base_lo stripe group (Hermetian mates are mostly in upper half of base_hi stripe group)
            u32 half_size = (fft.shape.middle + 1) / 2;    // For base_lo, round odd middles up.
            u32 stripeGroupLines = stripe_group_size * 16;
            u32 kernelsToExecute = half_size * stripeGroupLines;
            // We can process most lines from the lower half of the base_hi stripe group (Hermetian mates are mostly in upper half of base_lo stripe group)
            // The first line in the stripe group is the only line that is not ready for base_hi tail processing.
            if (i == 0) stripeGroupLines--;                         // Do one fewer line for the first tail call.
            if (last_i_within_queue && q == 1) stripeGroupLines++;  // Last tail call does not skip first line
            half_size = fft.shape.middle / 2;                       // For base_hi, round odd middles down.
            kernelsToExecute += half_size * stripeGroupLines;
            // Call the kernel
            replay_one(kern, cache_group, arg, queues[q], base_lo, kernelsToExecute);
            if (i_within_queue == 0 && q_requires_preread(q)) tailEvents[q] = queues[q]->createSyncEvent();
// We could eliminate two events and syncs by having the last midIn wait on the first tailsquare.  It exposes a little less parallellism, but perhaps that is irrelevant.
// For even middles, we only save one event and sync.
            // The last block must sync with the first tailSquare in the other command queue
            // BUG - if block is both i_within_queue == 0 and last_block_in_queue, then tailEvents[1] does not exist!
            // Sanity checking L2_STRIPING setting to a max of WIDTH/128 at startup eliminates this bug.
            if (last_i_within_queue && q_requires_preread(!q)) queues[q]->waitForSyncEvent(&tailEvents[!q]);
          }

          else if (kern == KMIDOUT) {
            u32 oneStripeKernelsToExecute = fft.shape.height / 16;
            u32 kernelsToExecute = 2 * stripe_group_size * oneStripeKernelsToExecute;
            // We've completely processed lines from the base_lo stripe group.
            // The first stripe in the base_hi stripe group is not ready for output.
            // The last stripe group does an extra stripe.
            if (i_within_queue == 0) kernelsToExecute -= oneStripeKernelsToExecute;  // Do one fewer stripe for the first midOut call
            if (last_i_within_queue) kernelsToExecute += oneStripeKernelsToExecute;  // Last midOut call does not skip first stripe
            replay_one(kern, cache_group, arg, queues[q], base_lo, kernelsToExecute);
          }

          // Skip other kernels (KFFTW)
          else
            has_unexecuted_kernels = true;

          // Advance argument index
          arg = replay_next_arg(kern, arg);
        }
      }

      // Iterate over the recorded kernels again.  Execute any not already executed (KFFTW).
      // FFTW cannot benefit from L2 striping, it can only benefit from datatype grouping.
      if (has_unexecuted_kernels) {
        int arg = 0;
        mergeQueue();
        for (auto kern : recorded_kernels) {
          if (kern == KFFTW) replay_one(kern, cache_group, arg, &queue);
          arg = replay_next_arg(kern, arg);
        }
        splitQueue();
      }
    }
    mergeQueue();
  }

  // Empty the recorded kernels queue
  recorded_kernels.clear();
  recorded_kernel_args.clear();
}

Queue* Gpu::zeroQueueFor(const Queue* q) {
  for (size_t i = 0; i < auxQueues.size(); ++i) { if (q == &auxQueues[i]) { return &zeroQueues[1 + i]; } }
  return &zeroQueues[0];
}

// Replay one recorded kernel on the specified queue, with specified base and kernelsToExecute.  Two dimensional work groups are supported for some kernels.
// A kernelsToExecuteX of zero is permitted - used for the default kernelsToExecute (a.k.a. workSize) set at kernel creation that operates on all the FFT data.
void Gpu::replay_one(enum BOTTOM_HALF_KERNELS kern, int cache_group, int arg, Queue *q, int base, int kernelsToExecuteX, int kernelsToExecuteY) {
  Queue* const tailQ = q ? q : &queue;

  // Launch a tail kernel, in tail_split parts of consecutive workgroups (TAIL_SPLIT) unless L2 striping has already sized it.
  // launch(b) runs the kernel with base b, the first workgroup of the part.
  auto tailLaunch = [&](Kernel& k, Queue* tq, auto launch) {
    k.setQueue(tq);
    u32 const split = tail_split[cache_group];
    if (split <= 1) { k.setKernelsToExecute(kernelsToExecuteX, kernelsToExecuteY); launch(base); return; }
    u32 const groups = k.defaultGroups();
    for (u32 i = 0, first = 0; i < split; ++i) {
      u32 const end = u32(u64(groups) * (i + 1) / split);
      if (end == first) { continue; }
      k.setKernelsToExecute(end - first);
      launch(first);
      first = end;
    }
  };

  // The tail kernels: with two tail kernels (TAIL_KERNELS 1 or 3) the tail*Zero kernel does the self-paired lines.  With 11 or 13 it runs
  // in its own queue, forked from the tail queue and joined back before the next kernel there, and the tail kernel, which has more work,
  // is queued first.  Measured 2-7% faster for NTTs on a TITAN V but 3% slower for FP64, and 60-70% slower on a Radeon VII (ROCm).
  auto tailWithZero = [&](auto runTail, auto runZero) {
    if (tail_single_kernel || base != 0) { runTail(tailQ); return; }
    if (kernelsToExecuteX) kernelsToExecuteX--;
    if (!zero_q) { runZero(tailQ); runTail(tailQ); return; }
    Queue* const zeroQ = zeroQueueFor(tailQ);
    EventHolder ready = tailQ->createSyncEvent();
    zeroQ->waitForSyncEvent(&ready);
    runTail(tailQ);
    runZero(zeroQ);
    EventHolder done = zeroQ->createSyncEvent();
    tailQ->waitForSyncEvent(&done);
  };

  // Call the appropriate kernel
  if (kern == KMIDIN) {
    Buffer<double> const *buf = recorded_kernel_args[arg++];
    // If not in place, the input is from the scratch buffer
    Buffer<double> const *in = in_place ? buf : &buf3;
    Buffer<double> const *out = buf;
    if (cache_group == 1) { kfftMidIn.setQueue(q); kfftMidIn.setKernelsToExecute(kernelsToExecuteX); kfftMidIn(*out, *in, base); }
    if (cache_group == 2) { kfftMidInGF31.setQueue(q); kfftMidInGF31.setKernelsToExecute(kernelsToExecuteX); kfftMidInGF31(*out, *in, base); }
    if (cache_group == 3) { kfftMidInGF61.setQueue(q); kfftMidInGF61.setKernelsToExecute(kernelsToExecuteX); kfftMidInGF61(*out, *in, base); }
  }

  if (kern == KFFTHIN) {
    Buffer<double> const *out = recorded_kernel_args[arg++];
    Buffer<double> const *in = recorded_kernel_args[arg++];
    if (cache_group == 1) { kfftHin.setQueue(q); kfftHin.setKernelsToExecute(kernelsToExecuteX); kfftHin(*out, *in, base); }
    if (cache_group == 2) { kfftHinGF31.setQueue(q); kfftHinGF31.setKernelsToExecute(kernelsToExecuteX); kfftHinGF31(*out, *in, base); }
    if (cache_group == 3) { kfftHinGF61.setQueue(q); kfftHinGF61.setKernelsToExecute(kernelsToExecuteX); kfftHinGF61(*out, *in, base); }
  }

  if (kern == KTAILSQUARE) {
    Buffer<double> const *buf = recorded_kernel_args[arg++];
    // If not in place, the output is to the scratch buffer
    Buffer<double> const *in = buf;
    Buffer<double> const *out = in_place ? buf : &buf3;
    tailWithZero([&](Queue* tq) {
      if (cache_group == 1) { tailLaunch(ktailSquare, tq, [&](u32 b) { ktailSquare(*out, *in, b); }); }
      if (cache_group == 2) { tailLaunch(ktailSquareGF31, tq, [&](u32 b) { ktailSquareGF31(*out, *in, b); }); }
      if (cache_group == 3) { tailLaunch(ktailSquareGF61, tq, [&](u32 b) { ktailSquareGF61(*out, *in, b); }); }
    }, [&](Queue* zq) {
      if (cache_group == 1) { ktailSquareZero.setQueue(zq); ktailSquareZero(*out, *in); }
      if (cache_group == 2) { ktailSquareZeroGF31.setQueue(zq); ktailSquareZeroGF31(*out, *in); }
      if (cache_group == 3) { ktailSquareZeroGF61.setQueue(zq); ktailSquareZeroGF61(*out, *in); }
    });
  }

  if (kern == KTAILMUL) {
    Buffer<double> const *buf = recorded_kernel_args[arg++];
    Buffer<double> const *in2 = recorded_kernel_args[arg++];
    // If not in place, the output is to the scratch buffer
    Buffer<double> const *in1 = buf;
    Buffer<double> const *out = in_place ? buf : &buf3;
    tailWithZero([&](Queue* tq) {
      if (cache_group == 1) { tailLaunch(ktailMul, tq, [&](u32 b) { ktailMul(*out, *in1, *in2, b); }); }
      if (cache_group == 2) { tailLaunch(ktailMulGF31, tq, [&](u32 b) { ktailMulGF31(*out, *in1, *in2, b); }); }
      if (cache_group == 3) { tailLaunch(ktailMulGF61, tq, [&](u32 b) { ktailMulGF61(*out, *in1, *in2, b); }); }
    }, [&](Queue* zq) {
      if (cache_group == 1) { ktailMulZero.setQueue(zq); ktailMulZero(*out, *in1, *in2); }
      if (cache_group == 2) { ktailMulZeroGF31.setQueue(zq); ktailMulZeroGF31(*out, *in1, *in2); }
      if (cache_group == 3) { ktailMulZeroGF61.setQueue(zq); ktailMulZeroGF61(*out, *in1, *in2); }
    });
  }

  if (kern == KTAILMULLOW) {
    Buffer<double> const *buf = recorded_kernel_args[arg++];
    Buffer<double> const *in2 = recorded_kernel_args[arg++];
    // If not in place, the output is to the scratch buffer
    Buffer<double> const *in1 = buf;
    Buffer<double> const *out = in_place ? buf : &buf3;
    tailWithZero([&](Queue* tq) {
      if (cache_group == 1) { tailLaunch(ktailMulLow, tq, [&](u32 b) { ktailMulLow(*out, *in1, *in2, b); }); }
      if (cache_group == 2) { tailLaunch(ktailMulLowGF31, tq, [&](u32 b) { ktailMulLowGF31(*out, *in1, *in2, b); }); }
      if (cache_group == 3) { tailLaunch(ktailMulLowGF61, tq, [&](u32 b) { ktailMulLowGF61(*out, *in1, *in2, b); }); }
    }, [&](Queue* zq) {
      if (cache_group == 1) { ktailMulLowZero.setQueue(zq); ktailMulLowZero(*out, *in1, *in2); }
      if (cache_group == 2) { ktailMulLowZeroGF31.setQueue(zq); ktailMulLowZeroGF31(*out, *in1, *in2); }
      if (cache_group == 3) { ktailMulLowZeroGF61.setQueue(zq); ktailMulLowZeroGF61(*out, *in1, *in2); }
    });
  }

  if (kern == KMIDOUT) {
    Buffer<double> const *buf = recorded_kernel_args[arg++];
    // If not in place, the input is from the scratch buffer
    Buffer<double> const *in = in_place ? buf : &buf3;
    Buffer<double> const *out = buf;
    if (cache_group == 1) { kfftMidOut.setQueue(q); kfftMidOut.setKernelsToExecute(kernelsToExecuteX); kfftMidOut(*out, *in, base); }
    if (cache_group == 2) { kfftMidOutGF31.setQueue(q); kfftMidOutGF31.setKernelsToExecute(kernelsToExecuteX); kfftMidOutGF31(*out, *in, base); }
    if (cache_group == 3) { kfftMidOutGF61.setQueue(q); kfftMidOutGF61.setKernelsToExecute(kernelsToExecuteX); kfftMidOutGF61(*out, *in, base); }
  }

  if (kern == KFFTW) {
    Buffer<double> const *out = recorded_kernel_args[arg++];
    Buffer<double> const *in = recorded_kernel_args[arg++];
    if (cache_group == 1) { kfftW.setQueue(q); kfftW(*out, *in); }
    if (cache_group == 2) { kfftWGF31.setQueue(q); kfftWGF31(*out, *in); }
    if (cache_group == 3) { kfftWGF61.setQueue(q); kfftWGF61(*out, *in); }
  }
}

// Advance the index into the array of kernel arguments
int Gpu::replay_next_arg(enum BOTTOM_HALF_KERNELS kern, int arg) {

  if (kern == KMIDIN || kern == KTAILSQUARE || kern == KMIDOUT) {
    return arg + 1;
  }

  else { //if (kern == KFFTHIN || kern == KTAILMUL || kern == KTAILMULLOW || kern == KFFTW) {
    return arg + 2;
  }
}

// Call the appropriate kernels to support hybrid FFTs and NTTs

void Gpu::fftP(Buffer<double>& buf, Buffer<Word>& in) {
  // Work around a troublesome oddball case.  ModMul calls fftP and fftMidIn on one multiplication argument.  If !in_place, fftP writes to buf3, and fftMidIn is queued.
  // Modmul then calls fftP on the other multiplication argument.  If we don't replay now, fftP overwrite buf3.
  replay();  
  // If not in place, instead write the output to the scratch buffer
  Buffer<double>  const*out = in_place ? &buf : &buf3;
  kfftP(*out, in);
}

void Gpu::fftMidIn(Buffer<double>& buf) {
  // Record this call for later playback
  recorded_kernels.push_back(KMIDIN);
  recorded_kernel_args.push_back(&buf);
}

void Gpu::fftHin(Buffer<double>& out, Buffer<double>& in) {
  // Record this call for later playback
  recorded_kernels.push_back(KFFTHIN);
  recorded_kernel_args.push_back(&out);
  recorded_kernel_args.push_back(&in);
}

void Gpu::tailSquare(Buffer<double>& buf) {
  // Record this call for later playback
  recorded_kernels.push_back(KTAILSQUARE);
  recorded_kernel_args.push_back(&buf);
}

void Gpu::tailMul(Buffer<double>& buf, Buffer<double>& in2) {
  // Record this call for later playback
  recorded_kernels.push_back(KTAILMUL);
  recorded_kernel_args.push_back(&buf);
  recorded_kernel_args.push_back(&in2);
}

void Gpu::tailMulLow(Buffer<double>& buf, Buffer<double>& in2) {
  // Record this call for later playback
  recorded_kernels.push_back(KTAILMULLOW);
  recorded_kernel_args.push_back(&buf);
  recorded_kernel_args.push_back(&in2);
}

void Gpu::fftMidOut(Buffer<double>& buf) {
  // Record this call for later playback
  recorded_kernels.push_back(KMIDOUT);
  recorded_kernel_args.push_back(&buf);
}

void Gpu::fftW(Buffer<double>& out, Buffer<double>& in) {
  // Record this call for later playback
  recorded_kernels.push_back(KFFTW);
  recorded_kernel_args.push_back(&out);
  recorded_kernel_args.push_back(&in);
  // This kernel always ends the "bottom half".  Replay the recorded kernel calls.
  endBottomHalf();
}

void Gpu::carryA(Buffer<Word>& out, Buffer<double>& in) {
  assert(roePos <= ROE_SIZE);
  roePos < wantROE ? kCarryAROE(out, in, roePos++)
                   : kCarryA(out, in, updateCarryPos(1 << 2));
}

void Gpu::carryM(Buffer<Word>& out, Buffer<double>& in) {
  assert(roePos <= ROE_SIZE);
  roePos < wantROE ? kCarryMROE(out, in, roePos++)
                   : kCarryM(out, in, updateCarryPos(1 << 3));
}

void Gpu::carryLL(Buffer<Word>& out, Buffer<double>& in) {
  kCarryLL(out, in, updateCarryPos(1 << 2));
}

// Launch a carryFused kernel, in carry_split parts of consecutive workgroups (CARRY_SPLIT).  The parts are queued in order, so every
// workgroup still finds the carries of the one before it ready, and the last one finds group 0 done with the lines it rewrites.
template<typename... A> void Gpu::runCarryFused(Kernel& k, const A&... args) {
  if (carry_split <= 1) { k(args...); return; }
  u32 const groups = k.defaultGroups();
  for (u32 i = 0, first = 0; i < carry_split; ++i) {
    u32 const end = u32(u64(groups) * (i + 1) / carry_split);
    if (end == first) { continue; }
    k.setGroupOffset(first);
    k.setKernelsToExecute(end - first);
    k(args...);
    first = end;
  }
  k.setGroupOffset(0);
  k.setKernelsToExecute(groups);
}

void Gpu::carryFused(Buffer<double>& buf) {
  // This kernel always ends the "bottom half".  Replay the recorded kernel calls.
  endBottomHalf();
  // Like fftP, if not in place write the output to the scratch buffer
  Buffer<double> const *in = &buf;
  Buffer<double> const *out = in_place ? &buf : &buf3;
  assert(roePos <= ROE_SIZE);
  if(small25Square) {
    if(roePos<wantROE)runCarryFused(kSmallCarryROE,*out,*in,roePos++);
    else runCarryFused(kSmallCarry,*out,*in,updateCarryPos(1<<0));
    return;
  }
  roePos < wantROE ? runCarryFused(kCarryFusedROE, *out, *in, roePos++)
                   : runCarryFused(kCarryFused, *out, *in, updateCarryPos(1 << 0));
}

void Gpu::carryFusedMul(Buffer<double>& buf) {
  // This kernel always ends the "bottom half".  Replay the recorded kernel calls.
  endBottomHalf();
  // Like fftP, if not in place write the output to the scratch buffer
  Buffer<double> const *in = &buf;
  Buffer<double> const *out = in_place ? &buf : &buf3;
  assert(roePos <= ROE_SIZE);
  roePos < wantROE ? runCarryFused(kCarryFusedMulROE, *out, *in, roePos++)
                   : runCarryFused(kCarryFusedMul, *out, *in, updateCarryPos(1 << 1));
}

void Gpu::carryFusedLL(Buffer<double>& buf) {
  // This kernel always ends the "bottom half".  Replay the recorded kernel calls.
  endBottomHalf();
  // Like fftP, if not in place write the output to the scratch buffer
  Buffer<double> const *in = &buf;
  Buffer<double> const *out = in_place ? &buf : &buf3;
  runCarryFused(kCarryFusedLL, *out, *in, updateCarryPos(1 << 0));
}


#if 0
void Gpu::measureTransferSpeed() {
  u32 SIZE_MB = 16;
  vector<double> data(SIZE_MB * 1024 * 1024, 1);
  Buffer<double> buf{profile.make("DMA"), &queue, SIZE};

  Timer t;
  for (int i = 0; i < 4; ++i) {
    buf.write(data);
    log("buffer Write : %f GB/s\n", double(SIZE / 1024 / 1024) * sizeof(double) / (1024 * t.reset()));
  }

  for (int i = 0; i < 4; ++i) {
    buf.read(data);
    // queue.finish();
    log("buffer READ : %f GB/s\n", double(SIZE / 1024 / 1024) * sizeof(double) / (1024 * t.reset()));
  }

  queue.finish();
}
#endif

u32 Gpu::updateCarryPos(u32 bit) {
  return (statsBits & bit) && (carryPos < CARRY_SIZE) ? carryPos++ : carryPos;
}

vector<Buffer<Word>> Gpu::makeBufVector(u32 size) {
  vector<Buffer<Word>> r;
  r.reserve(size);
for (u32 i = 0; i < size; ++i) { r.emplace_back(timeBufVect, &queue, N); }
  return r;
}

pair<RoeInfo, RoeInfo> Gpu::readROE() {
  assert(roePos <= ROE_SIZE);
  if (roePos) {
    vector<float> roe = bufROE.read(roePos + 2);
    assert(roe.size() == roePos + 2);
    // Split the roe buffer into two.  One for squarings and one for multiplications.  This is likely overkill as the multiplication ROE is not used - though
    // it could be useful for debugging (in which case we could support getting roe for squarings or multipplications, but not both).
    auto [squareRoe, mulRoe] = split(roe, mulRoePos);
    // Delete first two used to calculate roePos on the GPU.  Do this after splitting the vector (mulRoePos recorded indices in "+ 2" format).
    // They are not samples: left in, they add two near-zero values that inflate the spread and drag Z down.
    squareRoe.erase(squareRoe.begin(), squareRoe.begin() + 2);
    // Clear the ROE buffer and mulRoePos vector
    bufROE.zero(roePos + 2);
    roePos = 0;
    mulRoePos.clear();
    return {roeStat(squareRoe), roeStat(mulRoe)};
  } else {
    mulRoePos.clear();   // indices recorded while ROE sampling was off must not tag the next window
    return {};
  }
}

RoeInfo Gpu::readCarryStats() {
  assert(carryPos <= CARRY_SIZE);
  if (carryPos == 0) { return {}; }
  vector<float> carry = bufStatsCarry.read(carryPos + 2);
  assert(carry.size() == carryPos + 2);
  // Delete first two used to calculate carryPos on the GPU.
  carry[0] = carry[carryPos];
  carry[1] = carry[carryPos+1];
  carry.resize(carryPos);
  // Clear the GPU buffer
  bufStatsCarry.zero(carryPos + 2);
  carryPos = 0;

  RoeInfo ret = roeStat(carry);

#if 0
  log("%s\n", ret.toString().c_str());

  std::sort(carry.begin(), carry.end());
  File fo = File::openAppend("carry.txt");
  auto it = carry.begin();
  u32 n = carry.size();
  u32 c = 0;
  for (int i=0; i < 500; ++i) {
    double y = 0.23 + (0.48 - 0.23) / 500 * i;
    while (it < carry.end() && *it < y) {
      ++c;
      ++it;
    }
    fo.printf("%f %f\n", y, c / double(n));
  }

  // for (auto x : carry) { fo.printf("%f\n", x); }
  fo.printf("\n\n");
#endif

  return ret;
}

template<typename T>
static bool isAllZero(vector<T> v) { return std::all_of(v.begin(), v.end(), [](T x) { return x == 0;}); }

// Read from GPU, verifying the transfer with a sum, and retry on failure.
vector<Word> Gpu::readChecked(Buffer<Word>& buf) {
  for (int nRetry = 0; nRetry < 3; ++nRetry) {
    bufSumOut.zero();
    sum64(bufSumOut, N, buf);
    vector<u64> expectedVect(1);
    bufSumOut.readAsync(expectedVect);

    vector<Word> data = readOut(buf);
    u64 hostSum = 0;
    for (auto it = data.begin(), end = data.end(); it < end; ++it) hostSum += u64(*it);

    u64 const gpuSum = expectedVect[0];
    if (hostSum == gpuSum) {
      // A buffer containing all-zero is exceptional, so mark that through the empty vector.
      if (gpuSum == 0 && isAllZero(data)) {
        log("Read ZERO\n");
        return {};
      }
      return data;
    }

    log("GPU read failed: %016" PRIx64 " (gpu) != %016" PRIx64 " (host)\n", gpuSum, hostSum);
  }
  throw "GPU persistent read errors";
}

Words Gpu::readAndCompress(Buffer<Word>& buf)  { return compactBits(readChecked(buf), E); }
vector<u32> Gpu::readCheck() { return readAndCompress(bufCheck); }
vector<u32> Gpu::readData() { return readAndCompress(bufData); }

// ioA := ioA * inB; inB must be the output of fftMidIn; inB is preserved
void Gpu::mul(Buffer<Word>& ioA, Buffer<double>& inB, Buffer<double>& tmp1, bool mul3) {
  fftP(tmp1, ioA);
  fftMidIn(tmp1);
  tailMul(tmp1, inB);
  fftMidOut(tmp1);
  fftW(buf3, tmp1);

  // Register the current ROE pos as multiplication (vs. a squaring)
  // mulRoePos holds indices in the "+ 2" format of the raw bufROE vector, so compare in that format too.
  if (mulRoePos.empty() || mulRoePos.back() != roePos + 2) { mulRoePos.push_back(roePos + 2); }

  if (mul3) { carryM(ioA, buf3); } else { carryA(ioA, buf3); }
  carryB(ioA);
}

// ioA := ioA * inB; inB will end up in buf1 in the LEAD_MIDDLE state
void Gpu::modMul(Buffer<Word>& ioA, Buffer<Word>& inB, bool mul3) {
  modMul(ioA, inB, LEAD_NONE, mul3);
};

// ioA := ioA * inB; inB will end up in buf1 in the LEAD_MIDDLE state
void Gpu::modMul(Buffer<Word>& ioA, Buffer<Word>& inB, enum LEAD_TYPE leadInB, bool mul3) {
  if(small25Active && leadInB==LEAD_WIDTH){kSmallConvert(buf1,0u);small25Active=false;}
  if (leadInB == LEAD_NONE) fftP(buf1, inB);
  if (leadInB != LEAD_MIDDLE) fftMidIn(buf1);
  mul(ioA, buf1, buf2, mul3);
};

void Gpu::writeState(u64 k, const vector<u32>& check, u32 blockSize) {
  assert(blockSize > 0);
  writeIn(bufCheck, check);

  bufData << bufCheck;
  bufAux  << bufCheck;

  if (k) {  // Only verify bufData that was read in from a save file
    u32 n;
    for (n = 1; blockSize % (2 * n) == 0; n *= 2) {
      squareLoop(bufData, 0, n);
      modMul(bufData, bufAux);
      bufAux << bufData;
    }

    assert((n & (n - 1)) == 0);
    assert(blockSize % n == 0);

    blockSize /= n;
    assert(blockSize >= 2);

    for (u32 i = 0; i < blockSize - 2; ++i) {
      squareLoop(bufData, 0, n);
      modMul(bufData, bufAux);
    }

    squareLoop(bufData, 0, n);
  }
  modMul(bufData, bufAux, true);
}

bool Gpu::doCheck(u32 blockSize) {
  squareLoop(bufAux, bufCheck, 0, blockSize, true);
  modMul(bufCheck, bufData);
  return isEqual(bufCheck, bufAux);
}

void Gpu::logTimeKernels() {
  auto prof = profile.get();
  u64 total = 0;
  for (const TimeInfo* p : prof) { total += p->times[2]; }
  if (!total) { return; } // no profile
  
  char buf[256];
  // snprintf(buf, sizeof(buf), "Profile:\n ");

  string s = "Profile:\n";
  for (const TimeInfo* p : prof) {
    u32 const n = p->n;
    assert(n);
    double const f = 1e-3 / n;
    double const percent = 100.0 / total * p->times[2];
    if ((args.verbose == 0 || args.verbose == 10) && percent < 0.2) { break; }
    snprintf(buf, sizeof(buf),
             args.verbose ? "%s %5.2f%% %-18s : %6.1f us/call x %5d calls  (%.3f %.0f)\n"
                          : "%s %5.2f%% %-18s %6.1f x%6d  %.3f %.0f\n",
             logContext().c_str(),
             percent, p->name.c_str(), p->times[2] * f, n, p->times[0] * (f * 1e-3), p->times[1] * (f * 1e-3));
    s += buf;
  }
  log("%s", s.c_str());
  // log("Total time %.3fs\n", total * 1e-9);
  profile.reset();
}

vector<Word> Gpu::readWords(Buffer<Word> &buf) {
  // GPU is returning either 4-byte or 8-byte integers.  C++ code is expecting 8-byte integers.  Handle the "no conversion" case.
  if (fft.WordSize == 8) return buf.read();
  // Convert 32-bit GPU Words into 64-bit C++ Words
  vector<Word> GPUdata = buf.read();
  vector<Word> CPUdata;
  CPUdata.resize(GPUdata.size() * 2);
  for (u32 i = 0; i < GPUdata.size(); ++i) {
    CPUdata[2*i] = (i32) GPUdata[i];
    CPUdata[2*i+1] = (GPUdata[i] >> 32);
  }
  return CPUdata;
}

void Gpu::writeWords(Buffer<Word>& buf, vector<Word> &words) {
  // GPU is expecting either 4-byte or 8-byte integers.  C++ code is using 8-byte integers.  Handle the "no conversion" case.
  if (fft.WordSize == 8) buf.write(words);
  // Convert 64-bit C++ Words into 32-bit GPU Words
  else {
    vector<Word> GPUdata;
    GPUdata.resize(words.size() / 2);
    assert((words.size() & 1) == 0);
    for (u32 i = 0; i < words.size(); i += 2) {
      GPUdata[i/2] = ((i64) words[i+1] << 32) | (u32) words[i];
    }
    buf.write(GPUdata);
  }
}

// With PFA (an NTT with an odd MIDDLE factor, see base.cl) the pair transposeOut puts at x * BIG_HEIGHT + line is logical pair pfaPair(x, line).
// Return, for each such position, the logical pair it holds.
static vector<u32> pfaPairMap(const FFTShape& shape) {
  u32 const R = shape.pfaRadix(), W = shape.width, BH = shape.height * shape.middle, RBH = BH / R, L = W * RBH;   // RBH: PFA_BH
  u32 linv = 1;
  while (L % R * linv % R != 1) { ++linv; }
  vector<u32> map(W * BH);
  for (u32 x = 0; x < W; ++x) {
    for (u32 g = 0; g < BH; ++g) {
      u32 const q = x * RBH + g % RBH;
      map[x * BH + g] = q + L * ((g % R + R - q % R) * linv % R);
    }
  }
  return map;
}

vector<Word> Gpu::readOut(Buffer<Word> &buf) {
  transpOut(bufAux, buf);
  vector<Word> words = readWords(bufAux);
  if (fft.isPfa()) {
    vector<u32> const map = pfaPairMap(fft.shape);
    vector<Word> logical(words.size());
    for (u32 i = 0; i < map.size(); ++i) { logical[2 * map[i]] = words[2 * i]; logical[2 * map[i] + 1] = words[2 * i + 1]; }
    words = std::move(logical);
  }
  return words;
}

void Gpu::writeIn(Buffer<Word>& buf, const vector<u32>& words) { writeIn(buf, expandBits(words, N, E)); }

void Gpu::writeIn(Buffer<Word>& buf, vector<Word>&& words) {
  if (fft.isPfa()) {
    vector<u32> const map = pfaPairMap(fft.shape);
    vector<Word> stock(words.size());
    for (u32 i = 0; i < map.size(); ++i) { stock[2 * i] = words[2 * map[i]]; stock[2 * i + 1] = words[2 * map[i] + 1]; }
    words = std::move(stock);
  }
  writeWords(bufAux, words);
  transpIn(buf, bufAux);
}

Words Gpu::expExp2(const Words& A, u32 n) {
  u32 const logStep   = 10000;
  u32 const blockSize = 100;
  
  writeIn(bufData, A);
  IterationTimer timer{0};
  u32 k = 0;
  while (k < n) {
    u32 const its = std::min(blockSize, n - k);
    squareLoop(bufData, 0, its);
    k += its;
    queue.finish();
    if (k % logStep == 0) {
      float const secsPerIt = timer.reset(k);
      log("%u / %u, %s us/it\n", k, n, formatSecsPerIter(secsPerIt).c_str());
    }
  }
  return readData();
}

// A:= A^h * B
void Gpu::expMul(Buffer<Word>& A, u64 h, Buffer<Word>& B) {
  exponentiate(A, h);
  modMul(A, B);
}

// return A^x * B
Words Gpu::expMul(const Words& A, u64 h, const Words& B, bool doSquareB) {
  writeIn(bufCheck, B);
  if (doSquareB) { square(bufCheck); }

  writeIn(bufData, A);
  expMul(bufData, h, bufCheck);
  return readData();
}

static bool testBit(u64 x, int bit) { return x & (u64(1) << bit); }

// See "left-to-right binary exponentiation" on wikipedia
void Gpu::exponentiate(Buffer<Word>& bufInOut, u64 exp) {
  if (exp == 0) {
    bufInOut.set(1);
  } else if (exp > 1) {
    fftP(buf1, bufInOut);
    fftMidIn(buf1);
    fftHin(buf2, buf1); // save fully FFTed "base" to buf2
    if (l2_striping) { replay(); }
    bool midInAlreadyDone = true;

    int p = 63;
    while (!testBit(exp, p)) { --p; }

    for (--p; ; --p) {
      if (!midInAlreadyDone) fftMidIn(buf1);
      tailSquare(buf1);
      fftMidOut(buf1);
      midInAlreadyDone = false;

      if (testBit(exp, p)) {
        doCarry(buf1, bufInOut);
        fftMidIn(buf1);
        tailMulLow(buf1, buf2);
        fftMidOut(buf1);
      }

      if (!p) { break; }

      doCarry(buf1, bufInOut);
    }

    fftW(buf3, buf1);
    carryA(bufInOut, buf3);
    carryB(bufInOut);
  }
}

// does either carryFused() or the expanded version depending on useLongCarry
void Gpu::doCarry(Buffer<double>& in, Buffer<Word>& wordBuf) {
  if (useLongCarry) {
    fftW(buf3, in);
    carryA(wordBuf, buf3);
    carryB(wordBuf);
    fftP(in, wordBuf);
  } else {
    carryFused(in);
  }
}

// Use buf1 (and buf23 if not in place) to do a single squaring.
void Gpu::square(Buffer<Word>& out, Buffer<Word>& in, enum LEAD_TYPE leadIn, enum LEAD_TYPE leadOut, bool doMul3, bool doLL) {
  // leadOut = LEAD_MIDDLE is not supported (slower than LEAD_WIDTH)
  assert(leadOut != LEAD_MIDDLE);
  // LL does not do Mul3
  assert(!(doMul3 && doLL));

  // Use CUDA graphs for some common squarings
  // NOTE: assumes that if doLL is set, it will always be set
  const bool privateOutput=small25 && !doLL && !doMul3 && leadOut==LEAD_WIDTH;
  const bool privateSquare=privateOutput && leadIn==LEAD_WIDTH;
  // Keep the private field only for successive PRP squares. Enter and
  // leave at the width boundary. Never expose it to external products,
  // an LL subtraction, a multiply-by-three, or a saved residue.
  if (small25) {
    if(leadIn!=LEAD_WIDTH)small25Active=false;
    if(small25Active!=privateSquare) {
      kSmallConvert(buf1,privateSquare?1u:0u);
      small25Active=privateSquare;
    }
  }
  bool graph_recording = false;
  Graph *graph = NULL;
  if (use_graphs && (&out == &bufData || &out == &bufAux) && &in == &out && leadIn == LEAD_WIDTH && leadOut == LEAD_WIDTH && !doMul3) {
    // We have one graph for ROE and one for no-ROE and one for bufData and one for bufAux
    bool roe = (roePos < wantROE);
    bool srcData = (&out == &bufData);
    graph = &graph_square[2 * roe + srcData];
    // Execute an already recorded graph
    if (graph->isRecorded()) {
      graph->launch(&queue);
      queue.incSquareCount();
      // Keep the host's sample counts in step with the kernels' (carryFused below): the GPU records a sample on every launch
      if (roe) { roePos++; } else { updateCarryPos(1 << 0); }   // WARNING: If we ever graph Gpu::Mul, we'll need to also maintain mulRoePos vector.
      return;
    }
    // Otherwise, record a new graph
    graph->beginRecording(&queue);
    graph_recording = true;
  }

  // In place FFTs use buf1.  Not in place FFTs also use buf3.
  // If leadIn is LEAD_NONE, in contains the input data, squaring starts at fftP
  // If leadIn is LEAD_WIDTH, buf1 (or buf3 if not in place) contains the input data, squaring starts at fftMidIn
  // If leadIn is LEAD_MIDDLE, buf1 contains the input data, squaring starts at tailSquare
  // If leadOut is LEAD_WIDTH, then buf1 (or buf3 if not in place) will contain the output of carryFused -- to be used as input to the next squaring.
  small25Square=privateSquare;
  if (leadIn == LEAD_NONE) fftP(buf1, in);
  if (leadIn != LEAD_MIDDLE) fftMidIn(buf1);
  tailSquare(buf1);
  fftMidOut(buf1);

  // If leadOut is not allowed then we cannot use the faster carryFused kernel
  if (leadOut == LEAD_NONE) {
    fftW(buf3, buf1);
    if (!doLL && !doMul3) {
      carryA(out, buf3);
    } else if (doLL) {
      carryLL(out, buf3);
    } else {
      carryM(out, buf3);
    }
    carryB(out);
  }

  // Use CarryFused
  else {
    assert(!useLongCarry);
    if (doLL) {
      carryFusedLL(buf1);
    } else if (doMul3) {
      carryFusedMul(buf1);
    } else {
      carryFused(buf1);
    }
  }

  // End CUDA graph recording (and execute the just recorded graph)
  small25Square=false;
  if (privateOutput && !small25Active) {
    kSmallConvert(buf1,1u);
    small25Active=true;
  }
  if (graph_recording) {
    graph->endRecording(&queue);
    graph->launch(&queue);
  }
}

u64 Gpu::squareLoop(Buffer<Word>& out, Buffer<Word>& in, u64 from, u64 to, bool doTailMul3) {
  assert(from < to);
  enum LEAD_TYPE leadIn = LEAD_NONE;
  for (u64 k = from; k < to; ++k) {
    enum LEAD_TYPE const leadOut = useLongCarry || (k == to - 1) ? LEAD_NONE : LEAD_WIDTH;
    square(out, (k==from) ? in : out, leadIn, leadOut, doTailMul3 && (k == to - 1));
    leadIn = leadOut;
  }
  return to;
}

bool Gpu::isEqual(Buffer<Word>& in1, Buffer<Word>& in2) {
  kernIsEqual(in1, in2);
  int isEq = 0;
  bufTrue.read(&isEq, 1);
  if (!isEq) { bufTrue.write({1}); }
  return isEq;
}

u64 Gpu::bufResidue(Buffer<Word> &buf) {
  readResidue(bufSmallOut, buf);
  vector<Word> words = readWords(bufSmallOut);

  int carry = 0;
  for (int i = 0; i < 32; ++i) {
    u32 const len = bitlen(N, E, N - 32 + i);
    i64 const w = (i64) words[i] + carry;
    carry = (int) (w >> len);
  }

  u64 res = 0;
  int hasBits = 0;
  for (int k = 0; k < 32 && hasBits < 64; ++k) {
    u32 const len = bitlen(N, E, k);
    i64 const tmp = (i64) words[32 + k] + carry;
    carry = (int) (tmp >> len);
    u64 const w = tmp - ((i64) carry << len);
    assert(w < (1ULL << len));
    res += w << hasBits;
    hasBits += len;
  }
  return res;
}

static string formatETA(u32 secs) {
  u32 const etaMins = (secs + 30) / 60;
  int const days  = etaMins / (24 * 60);
  int const hours = etaMins / 60 % 24;
  int const mins  = etaMins % 60;
  char buf[64];
  if (days) {
    snprintf(buf, sizeof(buf), "%dd %02d:%02d", days, hours, mins);
  } else {
    snprintf(buf, sizeof(buf), "%02d:%02d", hours, mins);
  }
  return string(buf);  
}

static string getETA(u64 step, u64 total, float secsPerStep) {
  u32 const etaSecs = max(0u, u32((total - step) * secsPerStep));
  return formatETA(etaSecs);
}

string RoeInfo::toString() const {
  if (!N) { return {}; }

  char buf[256];
  snprintf(buf, sizeof(buf), "Z(%u)=%.1f Max %f mean %f sd %f (%f, %f)",
           N, z(.5f), max, mean, sd, gumbelMiu, gumbelBeta);
  return buf;
}

static string makeLogStr(const string& status, u64 k, u64 res, float secsPerIt, u64 nIters) {
  char buf[256];
  
  snprintf(buf, sizeof(buf), "%2s %9" PRIu64 " %016" PRIx64 " %s ETA %s; ",
           status.c_str(), k, res, /* k / float(nIters) * 100, */
           formatSecsPerIter(secsPerIt).c_str(), getETA(k, nIters, secsPerIt).c_str());
  return buf;
}

void Gpu::doBigLog(u64 k, u64 res, bool checkOK, float secsPerIt, u64 nIters, u32 nErrors) {
  auto [roeSq, roeMul] = readROE();
  double const z = roeSq.z();
  zAvg.update(z, roeSq.N);
  if (roeSq.max > 0.005)
    log("%sZ=%.0f (avg %.1f), ROEmax=%.3f, ROEavg=%.3f. %s\n", makeLogStr(checkOK ? "OK" : "EE", k, res, secsPerIt, nIters).c_str(),
        z, zAvg.avg(), roeSq.max, roeSq.mean, (nErrors ? " "s + to_string(nErrors) + " errors"s : ""s).c_str());
  else
    log("%sZ=%.0f (avg %.1f) %s\n", makeLogStr(checkOK ? "OK" : "EE", k, res, secsPerIt, nIters).c_str(),
        z, zAvg.avg(), (nErrors ? " "s + to_string(nErrors) + " errors"s : ""s).c_str());

  if (roeSq.N > 2 && (z < 6 || (fft.shape.fft_type == FFT64 && z < 20))) {
    log("Danger ROE! Z=%.1f is too small, increase precision or FFT size!\n", z);
  }

  // Unless ROE log is not explicitly requested, measure only a few iterations to minimize overhead
  wantROE = args.logROE ? ROE_SIZE : 400;

  RoeInfo const carryStats = readCarryStats();
  if (carryStats.N > 2) {
    u32 const m = u32(ldexp(carryStats.max, 32));
    double const z = carryStats.z();
    log("Carry: %x Z(%u)=%.1f\n", m, carryStats.N, z);
  }
}

bool Gpu::equals9(const Words& a) {
  if (a[0] != 9) { return false; }
  for (auto it = next(a.begin()); it != a.end(); ++it) { if (*it) { return false; }}
  return true;
}

[[maybe_unused]] static int ulps(double a, double b) {
  if (a == 0 && b == 0) { return 0; }

  u64 const aa = as<u64>(a);
  u64 const bb = as<u64>(b);
  bool const sameSign = (aa >> 63) == (bb >> 63);
  int const delta = int(sameSign ? bb - aa : bb + aa);
  return delta;
}

[[maybe_unused]] static double trigNorm(double c, double s) {
  double const c2 = c * c;
  double const err = fma(c, c, -c2);
  double const norm = c2 + fma(s, s, err);
  return norm;
}

void Gpu::selftestTrig() {

#if FFT_FP64
  const u32 n = hN / 8;
  testTrig(buf1);
  vector<double> trig = buf1.read(n * 2);
  int sup = 0, sdown = 0;
  int cup = 0, cdown = 0;
  int oneUp = 0, oneDown = 0;
  for (u32 k = 0; k < n; ++k) {
    double c = trig[2*k];
    double s = trig[2*k + 1];

#if 0
    auto [refCos, refSin] = root1(hN, k);
#else
    long double angle = M_PIl * k / (hN/2);
    double refSin = sinl(angle);
    double refCos = cosl(angle);
#endif

    if (s > refSin) { ++sup; }
    if (s < refSin) { ++sdown; }
    if (c > refCos) { ++cup; }
    if (c < refCos) { ++cdown; }
    
    double norm = trigNorm(c, s);

    if (norm < 1.0) { ++oneDown; }
    if (norm > 1.0) { ++oneUp; }
  }

  log("TRIG sin(): imperfect %d / %d (%.2f%%), balance %d\n",
      sup + sdown, n, (sup + sdown) * 100.0 / n, sup - sdown);
  log("TRIG cos(): imperfect %d / %d (%.2f%%), balance %d\n",
      cup + cdown, n, (cup + cdown) * 100.0 / n, cup - cdown);
  log("TRIG norm: up %d, down %d\n", oneUp, oneDown);
#endif

  if (isAmdGpu(shared.context->deviceId())) {
    vector<string> WHATS {"V_NOP", "V_ADD_I32", "V_FMA_F32", "V_ADD_F64", "V_FMA_F64", "V_MUL_F64", "V_MAD_U64_U32"};
    for (int w = 0; std::cmp_less(w, WHATS.size()); ++w) {
      const int what = w;
      testTime(what, bufCarry);
      vector<i64> const times = bufCarry.read(4096 * 2);
      [[maybe_unused]] i64 const prev = 0;
      u64 min = -1;
      u64 sum = 0;
      for (i64 const x : times) {
        
#if 0
        if (x != prev) {
          log("%4d : %ld\n", i, x);
          prev = x;
        }
#endif
        if (x > 0 && std::cmp_less(x, min)) { min = x; }
        if (x > 0) { sum += x; }
      }
      log("%-15s : %.2f cycles latency; time min: %d; avg %.0f\n",
          WHATS[w].c_str(), double(min - 40) / 48, int(min), double(sum) / times.size());
    }
  }
}

static u32 mod3(const std::vector<u32> &words) {
  u32 r = 0;
  // uses the fact that 2**32 % 3 == 1.
  for (u32 const w : words) { r += w % 3; }
  return r % 3;
}

static void doDiv3(u64 E, Words& words) {
  u32 r = (3 - mod3(words)) % 3;
  assert(r < 3);
  int const topBits = E % 32;
  assert(topBits > 0 && topBits < 32);
  {
    u64 const w = (u64(r) << topBits) + words.back();
    words.back() = u32(w / 3);
    r = w % 3;
  }
  for (auto it = words.rbegin() + 1, end = words.rend(); it != end; ++it) {
    u64 const w = (u64(r) << 32) + *it;
    *it = u32(w / 3);
    r = w % 3;
  }
}

void Gpu::doDiv9(u64 E, Words& words) {
  doDiv3(E, words);
  doDiv3(E, words);
}

// Generating and verifying a proof can fail for transient reasons: a hardware error during the verification squarings (which
// have no Gerbicz check), a bad GPU read, a file error.  So try hard before giving up: the initial power twice, then each lower
// power down to 5, all verified (subject to -autoverify), and finally power 4 (or the initial power if lower) without verification.
// Any failure moves on to the next attempt.
// If every attempt fails, a file error (missing or corrupt proof residues, which a restart cannot fix) throws to the caller,
// which reports the result without a proof.  Any other failure is most likely the GPU: e.g. a CUDA "sticky" error leaves the
// context unusable for the rest of the process.  Then stop every worker without reporting the result.  The worktodo entry,
// savefiles and proof residues are all kept, so a restart redoes the iterations since the last savefile and makes the proof.
fs::path Gpu::saveProof(const Args& args, ProofSet& proofSet) {
  u32 const initialPower = proofSet.power;
  vector<pair<u32, bool>> attempts{{initialPower, true}, {initialPower, true}};      // {power, verify}
  for (u32 p = initialPower; p-- > 5; ) { attempts.push_back({p, true}); }
  attempts.push_back({min(initialPower, 4u), false});

  bool fileError = false;      // whether the most recent attempt failed on a file error
  for (auto [power, verify] : attempts) {
    while (proofSet.power > power) { proofSet.reducePower(); }
    fs::path tmpFile;
    string why;
    fileError = false;
    try {
      auto [proof, hashes] = proofSet.computeProof(this);
      tmpFile = proof.file(args.proofToVerifyDir);
      proof.save(tmpFile);

      fs::path proofFile = proof.file(args.proofResultDir);

      // Self-verification costs about E/2^power iterations and must finish in this same run, which is too
      // expensive at low proof powers in time-limited environments; -autoverify sets the power it kicks in at.
      bool ok = true;
      if (!verify) {
        log("Proof '%s' verification skipped (last resort)\n", tmpFile.string().c_str());
      } else if (proofSet.power >= args.proofVerify) {
        ok = Proof::load(tmpFile).verify(this, hashes);
        log("Proof '%s' verification %s\n", tmpFile.string().c_str(), ok ? "OK" : "FAILED");
      } else {
        log("Proof '%s' verification skipped (proof power %u below -autoverify %u)\n",
            tmpFile.string().c_str(), proofSet.power, args.proofVerify);
      }
      if (ok) {
        fancyRename(tmpFile, proofFile);
        log("Proof '%s' generated\n", proofFile.string().c_str());
        return proofFile;
      }
      why = "verification failed";
    } catch (const FileError& e) {
      why = e.what();
      fileError = true;
    } catch (const char* mes) {
      why = mes;
    } catch (const string& mes) {
      why = mes;
    } catch (const std::exception& e) {
      why = e.what();
    }
    if (Signal::stopRequested()) { throw "stop requested"; }
    log("Proof of power %u failed (%s)\n", proofSet.power, why.c_str());
  }
  if (fileError) { throw "bad proof generation"; }
  log("Proof generation failed, most likely a GPU error.  Stopping without reporting the result; restart to make the proof.\n");
  Signal::requestStop();
  throw "GPU error during proof generation";
}

PRPState Gpu::loadPRP(Saver<PRPState>& saver) {
  for (int nTries = 0; nTries < 2; ++nTries) {
    if (nTries) {
      saver.dropMostRecent();    // Try an earlier savefile
    }

    PRPState state = saver.load();

    // blockSize is read straight out of the savefile, and the v12 CRC covers the check data but not
    // the header.  Reject an out-of-range value the same way a residue mismatch is rejected, so an
    // earlier savefile gets a chance, rather than letting it reach baseCheckStep().
    if (!isValidBlockSize(state.blockSize)) {
      log("EE %9" PRIu64 " on-load: invalid blockSize %u\n", state.k, state.blockSize);
      if (!state.k) { break; }
      continue;
    }

    writeState(state.k, state.check, state.blockSize);
    u64 const res = dataResidue();

    if (res == state.res64) {
      log("OK %9" PRIu64 " on-load: blockSize %d, %016" PRIx64 "\n", state.k, state.blockSize, res);
      return state;
      // return {loaded.k, loaded.blockSize, loaded.nErrors};
    }

    log("EE %9" PRIu64 " on-load: %016" PRIx64 " vs. %016" PRIx64 "\n", state.k, res, state.res64);

    if (!state.k) { break; }  // We failed on PRP start
  }

  throw "Error on load";
}

u32 Gpu::getProofPower(u64 k) {
  u32 const power = ProofSet::effectivePower(E, args.getProofPow(E), k);

  if (power != args.getProofPow(E)) {
    log("Proof using power %u (vs %u)\n", power, args.getProofPow(E));
  }

  if (!power) {
    log("Proof generation disabled!\n");
  } else {
    log("Proof of power %u requires about %.1fGB of disk space\n", power, ProofSet::diskUsageGB(E, power));
  }
  return power;
}

// mul3: measure the MUL3 carries (carryFusedMul, STATS bit 1) by tripling every squaring.  The result is then not a PRP
// residue, so the returned ok is only meaningful without mul3.
tuple<bool, RoeInfo> Gpu::measureCarry(bool mul3) {
  u32 blockSize{}, iters{}, warmup{};

  blockSize = 200;
  iters = 2000;
  warmup = 50;

  assert(iters % blockSize == 0);

  u32 k = 0;
  PRPState const state{.exponent=E, .k=0, .blockSize=blockSize, .res64=3, .check=makeWords(E, 1), .nErrors=0};
  writeState(state.k, state.check, state.blockSize);
  {
    u64 const res = dataResidue();
    if (res != state.res64) {
      log("residue expected %016" PRIx64 " found %016" PRIx64 "\n", state.res64, res);
    }
    assert(res == state.res64);
  }

  enum LEAD_TYPE leadIn = LEAD_NONE;
  modMul(bufCheck, bufData, leadIn);
  leadIn = LEAD_MIDDLE;

  enum LEAD_TYPE const leadOut = useLongCarry ? LEAD_NONE : LEAD_WIDTH;
  square(bufData, bufData, leadIn, leadOut, mul3);
  leadIn = leadOut;
  ++k;

  while (k < warmup) {
    square(bufData, bufData, leadIn, leadOut, mul3);
    leadIn = leadOut;
    ++k;
  }

  readCarryStats(); // ignore the warm-up iterations

  if (Signal::stopRequested()) { throw "stop requested"; }

  while (true) {
    while (k % blockSize < blockSize-1) {
      square(bufData, bufData, leadIn, leadOut, mul3);
      leadIn = leadOut;
      ++k;
    }
    square(bufData, bufData, leadIn, LEAD_NONE, mul3);
    leadIn = LEAD_NONE;
    ++k;

    if (k >= iters) { break; }

    modMul(bufCheck, bufData, leadIn);
    leadIn = LEAD_MIDDLE;
    if (Signal::stopRequested()) { throw "stop requested"; }
  }

  [[maybe_unused]] u64 const res = dataResidue();
  if (Signal::stopRequested()) { throw "stop requested"; }

  bool const ok = mul3 || doCheck(blockSize);
  auto stats = readCarryStats();

  // log("%s %016" PRIx64 " %s\n", ok ? "OK" : "EE", res, roe.toString(statsBits).c_str());
  return {ok, stats};
}

tuple<bool, u64, RoeInfo, RoeInfo> Gpu::measureROE(bool  /*quick*/) {
  u32 blockSize{}, iters{}, warmup{};

  {
    blockSize = 200;
    iters = 2000;
    warmup = 50;
  }

  assert(iters % blockSize == 0);

  wantROE = ROE_SIZE; // should be large enough to capture fully this measureROE()

  u32 k = 0;
  PRPState const state{.exponent=E, .k=0, .blockSize=blockSize, .res64=3, .check=makeWords(E, 1), .nErrors=0};
  writeState(state.k, state.check, state.blockSize);
  {
    u64 const res = dataResidue();
    if (res != state.res64) {
      log("residue expected %016" PRIx64 " found %016" PRIx64 "\n", state.res64, res);
    }
    assert(res == state.res64);
  }

  enum LEAD_TYPE leadIn = LEAD_NONE;
  modMul(bufCheck, bufData, leadIn);
  leadIn = LEAD_MIDDLE;

  enum LEAD_TYPE const leadOut = useLongCarry ? LEAD_NONE : LEAD_WIDTH;
  square(bufData, bufData, leadIn, leadOut);
  leadIn = leadOut;
  ++k;

  while (k < warmup) {
    square(bufData, bufData, leadIn, leadOut);
    leadIn = leadOut;
    ++k;
  }

  readROE(); // ignore the warm-up iterations

  if (Signal::stopRequested()) { throw "stop requested"; }

  while (true) {
    while (k % blockSize < blockSize-1) {
      square(bufData, bufData, leadIn, leadOut);
      leadIn = leadOut;
      ++k;
    }
    square(bufData, bufData, leadIn, LEAD_NONE);
    leadIn = LEAD_NONE;
    ++k;

    if (k >= iters) { break; }

    modMul(bufCheck, bufData, leadIn);
    leadIn = LEAD_MIDDLE;
    if (Signal::stopRequested()) { throw "stop requested"; }
  }

  [[maybe_unused]] u64 const res = dataResidue();
  if (Signal::stopRequested()) { throw "stop requested"; }

  bool const ok = doCheck(blockSize);
  auto roes = readROE();

  wantROE = 0;
  // log("%s %016" PRIx64 " %s\n", ok ? "OK" : "EE", res, roe.toString(statsBits).c_str());
  return {ok, res, roes.first, roes.second};
}

double Gpu::timePRP(int quick) {        // Quick varies from 1 (slowest, longest) to 10 (quickest, shortest)
  u32 blockSize{}, iters{}, warmup{};
  u32 const graphBatch = std::clamp(args.value("GRAPH_BATCH", 1), 1, 256);
  bool const graphTail = args.value("GRAPH_TAIL", 0);
  int const graphPriority = args.value("GRAPH_PRIORITY", -1);
  int const graphOrder = args.value("GRAPH_ORDER", -1);

  if (quick == 10)     iters =   400, blockSize = 200;
  else if (quick == 9) iters =   600, blockSize = 300;
  else if (quick == 8) iters =   900, blockSize = 300;
  else if (quick == 7) iters =  1200, blockSize = 400;
  else if (quick == 6) iters =  1800, blockSize = 600;
  else if (quick == 5) iters =  3000, blockSize = 1000;
  else if (quick == 4) iters =  5000, blockSize = 1000;
  else if (quick == 3) iters =  8000, blockSize = 1000;
  else if (quick == 2) iters = 12000, blockSize = 1000;
  else if (quick == 1) iters = 20000, blockSize = 1000;
  warmup = 20;

  assert(iters % blockSize == 0);

  u32 k = 0;
  PRPState const state{.exponent=E, .k=0, .blockSize=blockSize, .res64=3, .check=makeWords(E, 1), .nErrors=0};
  writeState(state.k, state.check, state.blockSize);
  // A setting that computes wrongly on this GPU (or driver) can already fail here, on the first modMul.  Treat it like a failed check
  // at the end: the timing never wins, and -tune moves on instead of aborting.
  if (u64 const res = dataResidue(); res != state.res64) {
    log("Error on load: %016" PRIx64 " vs. %016" PRIx64 "\n", res, state.res64);
    return std::numeric_limits<double>::infinity();
  }

  enum LEAD_TYPE leadIn = LEAD_NONE;
  modMul(bufCheck, bufData, leadIn);
  leadIn = LEAD_MIDDLE;

  enum LEAD_TYPE const leadOut = useLongCarry ? LEAD_NONE : LEAD_WIDTH;
  square(bufData, bufData, leadIn, leadOut);
  leadIn = leadOut;
  ++k;

  while (k < warmup) {
    square(bufData, bufData, leadIn, leadOut);
    leadIn = leadOut;
    ++k;
  }
  queue.finish();
  if (Signal::stopRequested()) { throw "stop requested"; }
  // Time the same serial graph batches used by PRP. Graph construction is a
  // one-time setup cost, like kernel compilation, so prepare before the timer.
  bool const batch = graphBatch > 1 && use_graphs && !useLongCarry && !args.profile &&
                     !(statsBits & 1) && graph_square[1].isRecorded();
  if (batch) {
    for (u32 n = graphBatch; n > 1; n = graphTail ? n / 2 : 1) graph_square[1].prepareRepeated(n, graphPriority, graphOrder);
  }
  // Per-kernel times (with profiling, as -tune regs uses) count only the timed iterations: the warmup holds each kernel's first launch,
  // whose one-time costs would otherwise add several percent to a short timing
  profile.reset();

  Timer t;
  queue.setSquareTime(0);     // Busy wait on nVidia to get the most accurate timings while tuning
  while (true) {
    while (k % blockSize < blockSize-1) {
      if (batch && leadIn == LEAD_WIDTH) {
        u32 count = graphBatch;
        u32 const remaining = blockSize - 1 - k % blockSize;
        if (graphTail) while (count > remaining) count /= 2;
        if (count > 1 && count <= remaining) {
          graph_square[1].launchRepeated(&queue, count, graphPriority, graphOrder);
          queue.incSquareCount(count);
          k += count;
          continue;
        }
      }
      square(bufData, bufData, leadIn, leadOut);
      leadIn = leadOut;
      ++k;
    }
    // Production passes a width-transformed residue directly to the next
    // block's check-product update. Only the final residue must be in words.
    LEAD_TYPE const boundaryOut = k + 1 == iters ? LEAD_NONE : leadOut;
    square(bufData, bufData, leadIn, boundaryOut);
    leadIn = boundaryOut;
    ++k;

    if (k >= iters) { break; }

    modMul(bufCheck, bufData, leadIn);
    leadIn = LEAD_MIDDLE;
    if (Signal::stopRequested()) { throw "stop requested"; }
  }
  queue.finish();
  double secsPerIt = t.reset() / (iters - warmup);

  if (Signal::stopRequested()) { throw "stop requested"; }

  u64 const res = dataResidue();
  bool const ok = doCheck(blockSize);
  if (!ok) {
    log("Error %016" PRIx64 "\n", res);
    return std::numeric_limits<double>::infinity();  // mark the error: never a real timing, never wins a comparison
  }
  return secsPerIt * 1e6;
}

PRPResult Gpu::isPrimePRP([[maybe_unused]] const Task& task) {
  assert(E == task.exponent);

  // This timer is used to measure total elapsed time to be written to the savefile.
  Timer elapsedTimer;

  u32 nErrors = 0;
  int nSeqErrors = 0;
  u64 lastFailedRes64 = 0;
  u32 const logStep = args.logStep;

 reload:
  elapsedTimer.reset();
  u32 blockSize{};
  u64 k{};
  double elapsedBefore = 0;

  {
    PRPState const state = loadPRP(*getSaver());
    nErrors = std::max(nErrors, state.nErrors);
    blockSize = state.blockSize;
    k = state.k;
    elapsedBefore = state.elapsed;
  }

  assert(blockSize > 0 && logStep % blockSize == 0);

  u32 checkStep = checkStepForErrors(blockSize, nErrors);

  // A verified savefile is only written when k % checkStep == 0; every other check writes the single
  // rolling "unverified" savefile instead.  When checkStep exceeds the exponent that condition is
  // never met, so the only durable savefile is the one from the very first check at k = 2 * blockSize
  // and one error costs the whole run.  Scale the step down so a short run still gets several
  // checkpoints.  It stays on a multiple of logStep, so a multiple of blockSize (logStep % blockSize == 0 was asserted just above).
  // checkStep need not be a multiple of logStep: after an error it is halved (e.g. 500000 with -log 1000000), and a check that is
  // not at a log point still logs and writes its verified savefile.
  if (checkStep > E / 8) {
    checkStep = std::max(logStep, u32(std::min<u64>(checkStep, E / 8) / logStep) * logStep);
  }

  assert(checkStep % blockSize == 0);

  u32 const power = getProofPower(k);

  // power == 0 means "proof generation disabled" (no complete set of residues can be built from here on).  ProofSet does
  // not accept 0, so only construct one when there is a proof to make.
  std::optional<ProofSet> proofSet;
  if (power) { proofSet.emplace(E, power); }

  bool isPrime = false;

  u64 finalRes64 = 0;
  vector<u32> res2048;

  // We extract the res64 at kEnd.
  // For M=2^E-1, residue "type-3" == 3^(M+1), and residue "type-1" == type-3 / 9,
  // See http://www.mersenneforum.org/showpost.php?p=468378&postcount=209
  // For both type-1 and type-3 we need to do E squarings (as M+1==2^E).
  const u64 kEnd = E;
  assert(k < kEnd);

  // We continue beyound kEnd: to the next multiple of blockSize, to do a check there
  u64 const kEndEnd = roundUp(kEnd, blockSize);

  bool skipNextCheckUpdate = false;

  u64 persistK = proofSet ? proofSet->next(k) : u64(-1);
  enum LEAD_TYPE leadIn = LEAD_NONE;

  assert(k % blockSize == 0);
  assert(checkStep % blockSize == 0);

  const u64 startK = k;
  u32 const graphBatch = std::clamp(args.value("GRAPH_BATCH", 1), 1, 256);
  bool const graphTail = args.value("GRAPH_TAIL", 0);
  int const graphPriority = args.value("GRAPH_PRIORITY", -1);
  int const graphOrder = args.value("GRAPH_ORDER", -1);
  IterationTimer iterationTimer{k};

  wantROE = 0; // skip the initial iterations

  while (true) {
    assert(k < kEndEnd);

    if (!wantROE && k - startK > 30) { wantROE = args.logROE ? ROE_SIZE : 2'000; }

    // Batch only unsampled, already-captured squarings on bufData. Stop strictly
    // before every block/check/log, proof residue, final residue and requested
    // iteration boundary. All boundary operations retain their original path.
    u32 repeat = graphBatch;
    if (graphTail && repeat > 1) {
      u64 boundary = std::min({roundUp(k + 1, blockSize), persistK, kEnd});
      if (args.iters) boundary = std::min(boundary, startK + args.iters);
      // A geometric family bounds the graph cache while batching the remainder.
      // Leave the boundary itself to the original single-iteration path.
      if (boundary <= k + 1) repeat = 0;
      else while (repeat > boundary - k - 1) repeat /= 2;
    }
    if (repeat > 1 && use_graphs && !useLongCarry && !args.profile &&
        leadIn == LEAD_WIDTH && !skipNextCheckUpdate && wantROE && roePos >= wantROE &&
        !(statsBits & 1) && graph_square[1].isRecorded() && !Signal::stopRequested() &&
        k % blockSize && k + repeat < roundUp(k + 1, blockSize) &&
        k + repeat < persistK && k + repeat < kEnd &&
        (!args.iters || k + repeat - startK < args.iters)) {
      graph_square[1].launchRepeated(&queue, repeat, graphPriority, graphOrder);
      queue.incSquareCount(repeat);
      k += repeat;
      continue;
    }

    if (skipNextCheckUpdate) {
      skipNextCheckUpdate = false;
    } else if (k % blockSize == 0) {
      modMul(bufCheck, bufData, leadIn);
      leadIn = LEAD_MIDDLE;
    }

    ++k; // !! early inc

    bool const doStop = (k % blockSize == 0) && (Signal::stopRequested() || (args.iters && k - startK >= args.iters));
    bool const doCheck = doStop || (k % checkStep == 0) || (k >= kEndEnd) || (k - startK == 2 * blockSize);
    bool const doLog = k % logStep == 0;
    enum LEAD_TYPE const leadOut = doCheck || doLog || k == persistK || k == kEnd || useLongCarry ? LEAD_NONE : LEAD_WIDTH;

    if (doStop) { log("Stopping, please wait..\n"); }

    square(bufData, bufData, leadIn, leadOut, false);
    leadIn = leadOut;

    if (k == persistK) {
      vector<Word> rawData = readChecked(bufData);
      if (rawData.empty()) {
        log("Data error ZERO\n");
        ++nErrors;
        goto reload;
      }
      (*background)([=, this, rawData = std::move(rawData)] {
        try {
          ProofSet::save(E, power, k, compactBits(rawData, E));
        } catch (const FileError&) {
          proofSaveFailed = true;
        }
      });
      persistK = proofSet->next(k);
    }

    if (k == kEnd) {
      Words words = readData();
      isPrime = equals9(words);
      doDiv9(E, words);
      finalRes64 = residue(words);
      res2048.clear();
      assert(words.size() >= 64);
      res2048.insert(res2048.end(), words.begin(), std::next(words.begin(), 64));
      log("%s %8" PRIu64 " / %" PRIu64 ", %s\n", isPrime ? "PP" : "CC", kEnd, E, hex(finalRes64).c_str());
    }

    if (!doCheck && !doLog) continue;

    u64 const res = dataResidue();
    float const secsPerIt = iterationTimer.reset(k);
    queue.setSquareTime((int) (secsPerIt * 1'000'000));

    vector<Word> rawCheck = readChecked(bufCheck);
    if (rawCheck.empty()) {
      ++nErrors;
      log("%9" PRIu64 " %016" PRIx64 " read NULL check\n", k, res);
      if (++nSeqErrors > 2) { throw "sequential errors"; }
      goto reload;
    }

    // Once a proof residue could not be written, no checkpoint may be written past it (the background thread runs
    // the queued saves in order, so this is checked when each save runs) and the test stops.
    if (proofSaveFailed) { throw "proof residue write failed"; }

    if (!doCheck) {
      (*background)([=, this, rawCheck = std::move(rawCheck)] {
        if (proofSaveFailed) { return; }
        getSaver()->saveUnverified({.exponent=E, .k=k, .blockSize=blockSize, .res64=res, .check=compactBits(rawCheck, E), .nErrors=nErrors,
                                    .elapsed=elapsedBefore + elapsedTimer.at()});
      });

      log("   %9" PRIu64 " %016" PRIx64 " %s\n", k, res, formatSecsPerIter(secsPerIt).c_str());
      RoeInfo const carryStats = readCarryStats();
      if (carryStats.N) {
        u32 const m = u32(ldexp(carryStats.max, 32));
        double const z = carryStats.z();
        log("Carry: %x Z(%u)=%.1f\n", m, carryStats.N, z);
      }
    } else {
      bool const ok = this->doCheck(blockSize);
      [[maybe_unused]] float const secsCheck = iterationTimer.reset(k);

      if (ok) {
        nSeqErrors = 0;
        // lastFailedRes64 = 0;
        skipNextCheckUpdate = true;

        if (k < kEnd) {
          (*background)([=, this, rawCheck = std::move(rawCheck)] {
            if (proofSaveFailed) { return; }
            getSaver()->save({.exponent=E, .k=k, .blockSize=blockSize, .res64=res, .check=compactBits(rawCheck, E), .nErrors=nErrors, .elapsed=elapsedBefore + elapsedTimer.at()});
          });
        }

        doBigLog(k, res, ok, secsPerIt, kEndEnd, nErrors);

        if (k >= kEndEnd) {
          // The test is complete; nothing after this point may lose the result.  Make sure the final proof residue,
          // written by the background thread at k == E, is on disk before computeProof reads it back, and if the proof
          // cannot be generated report the result without one rather than throw it away.
          fs::path proofFile;
          if (proofSet) {
            background->waitEmpty();
            if (proofSaveFailed) { throw "proof residue write failed"; }
            try {
              proofFile = saveProof(args, *proofSet);
            } catch (...) {
              if (Signal::stopRequested()) { throw; }     // including saveProof's stop after a GPU error
              log("Proof generation failed; reporting the result without a proof\n");
            }
          }
          return {.isPrime=isPrime, .res64=finalRes64, .nErrors=nErrors, .proofPath=proofFile.string(), .res2048=toHex(res2048)};
        }
      } else {
        ++nErrors;
        doBigLog(k, res, ok, secsPerIt, kEndEnd, nErrors);
        if (++nSeqErrors > 2) {
          log("%d sequential errors, will stop.\n", nSeqErrors);
          throw "too many errors";
        }
        if (res == lastFailedRes64) {
          log("Consistent error %016" PRIx64 ", will stop.\n", res);
          throw "consistent error";
        }
        lastFailedRes64 = res;
        if (!doStop) { goto reload; }
      }

      logTimeKernels();

      if (doStop) {
        queue.finish();
        throw "stop requested";
      }

      iterationTimer.reset(k);
    }
  }
}

LLResult Gpu::isPrimeLL([[maybe_unused]] const Task& task) {
  assert(E == task.exponent);
  wantROE = 0;

  Timer elapsedTimer;

  Saver<LLState> saver{E, 1000, args.nSavefiles};

  reload:
  elapsedTimer.reset();

  u64 startK = 0;
  double elapsedBefore = 0;
  {
    LLState state = saver.load();

    elapsedBefore = state.elapsed;
    startK = state.k;
    u64 const expectedRes = (u64(state.data[1]) << 32) | state.data[0];
    writeIn(bufData, state.data);
    u64 const res = dataResidue();
    if (res != expectedRes) { throw "Invalid savefile (res64)"; }
    assert(res == expectedRes);
    log("LL loaded @ %" PRIu64 " : %016" PRIx64 "\n", startK, res);
  }

  IterationTimer iterationTimer{startK};

  u64 k = startK;
  u64 const kEnd = E - 2;
  enum LEAD_TYPE leadIn = LEAD_NONE;

  while (true) {
    ++k;
    bool doStop = (k >= kEnd) || (args.iters && k - startK >= args.iters);

    if (Signal::stopRequested()) {
      doStop = true;
      log("Stopping, please wait..\n");
    }

    bool const doLog = (k % args.logStep == 0) || doStop;
    enum LEAD_TYPE const leadOut = doLog || useLongCarry ? LEAD_NONE : LEAD_WIDTH;

    squareLL(bufData, leadIn, leadOut);
    leadIn = leadOut;

    if (!doLog) continue;

    u64 res64 = 0;
    auto data = readData();
    bool const isAllZero = data.empty();

    if (isAllZero) {
      if (k < kEnd) {
        log("Error: early ZERO @ %" PRIu64 "\n", k);
        if (doStop) {
          throw "stop requested";
        } 
          goto reload;
       
      }
      res64 = 0;
    } else {
      assert(data.size() >= 2);
      res64 = (u64(data[1]) << 32) | data[0];
      saver.save({.exponent=E, .k=k, .data=std::move(data), .elapsed=elapsedBefore + elapsedTimer.at()});
    }

    float const secsPerIt = iterationTimer.reset(k);
    queue.setSquareTime((int) (secsPerIt * 1'000'000));
    log("%9" PRIu64 " %016" PRIx64 " %s ETA %s\n", k, res64, formatSecsPerIter(secsPerIt).c_str(), getETA(k, kEnd, secsPerIt).c_str());

    if (k >= kEnd) { return {.isPrime=isAllZero, .res64=res64}; }

    if (doStop) { throw "stop requested"; }
  }
}

array<u64, 4> Gpu::isCERT(const Task& task) {
  assert(E == task.exponent);
  wantROE = 0;

  // Get CERT start value
  char fname[32];
  sprintf(fname, "M%" PRIu64 ".cert", E);

// AutoPrimenet.py does not add the cert entry to worktodo.txt until it has successfully downloaded the .cert file.

  // Resume from a checkpoint if there is one for this assignment; otherwise start from the .cert file.
  Saver<CERTState> saver{E, 1000, args.nSavefiles};
  CERTState state = saver.load();
  if (!state.data.empty() && state.squarings != task.squarings) {
    log("CERT checkpoint is for %" PRIu64 " squarings, assignment says %u; starting over\n", state.squarings, task.squarings);
    state = CERTState{.exponent=E, .k=0, .squarings=0, .data={}, .elapsed=0};
  }

  if (!state.data.empty()) {
    writeIn(bufData, state.data);
    log("CERT loaded @ %" PRIu64 "\n", state.k);
  } else { // Enclosing this code in braces ensures the file will be closed by the File destructor.  The later file deletion requires the file be closed in Windows.
    File fi = File::openReadThrow(fname);
    u32 const nBytes = u32((E - 1) / 8 + 1);
    Words const B = fi.readBytesLE(nBytes);
    writeIn(bufData, B);
  }

  double const elapsedBefore = state.elapsed;
  Timer elapsedTimer;

  elapsedTimer.reset();

  u32 const startK = u32(state.k);

  IterationTimer iterationTimer{startK};

  u32 k = startK;
  u32 const kEnd = task.squarings;
  enum LEAD_TYPE leadIn = LEAD_NONE;

  while (true) {
    ++k;
    bool doStop = (k >= kEnd);

    if (Signal::stopRequested()) {
      doStop = true;
      log("Stopping, please wait..\n");
    }

    bool const doLog = (k % args.logStep == 0) || doStop;   // same cadence as LL; every log point is also a checkpoint
    enum LEAD_TYPE const leadOut = doLog || useLongCarry ? LEAD_NONE : LEAD_WIDTH;

    squareCERT(bufData, leadIn, leadOut);
    leadIn = leadOut;

    if (!doLog) continue;

    Words data = readData();
    assert(data.size() >= 2);
    u64 const res64 = (u64(data[1]) << 32) | data[0];

    float const secsPerIt = iterationTimer.reset(k);
    queue.setSquareTime((int) (secsPerIt * 1'000'000));
    log("%7u / %7u %016" PRIx64 " %s ETA %s\n", k, kEnd, res64, formatSecsPerIter(secsPerIt).c_str(), getETA(k, kEnd, secsPerIt).c_str());

    if (k >= kEnd) {
      fs::remove (fname);
      Saver<CERTState>::clear(E);
      return std::move(SHA3{}.update(data.data(), u32((E-1)/8+1))).finish();
    }

    saver.save({.exponent=E, .k=k, .squarings=kEnd, .data=std::move(data), .elapsed=elapsedBefore + elapsedTimer.at()});

    if (doStop) { throw "stop requested"; }
  }
}


void Gpu::clear(bool isPRP) {
  if (isPRP) {
    Saver<PRPState>::clear(E);
  } else {
    Saver<LLState>::clear(E);
  }
}

Saver<PRPState> *Gpu::getSaver() {
  if (!saver) { saver = make_unique<Saver<PRPState>>(E, args.blockSize, args.nSavefiles); }
  return saver.get();
}
