// Copyright (C) Mihai Preda and George Woltman

#pragma once

#include "common.h"

#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include <array>
#include <algorithm>

// We pre-calculate the maximum BPW for a number of fft specs.  From these entries we can either look up or interpolate to get the
// maximum BPW for all variants of an FFT spec.  The variants for which maximum bpw are precomputed are 000, 101, 202, 010, 111, 212,
// 303, 404, 505, 313, 414, 515.  Rows with just the first six repeat their 202 and 212 values for the others.
enum {
NUM_BPW_ENTRIES = 12
};
// The entry for middle variant vM with variant v for both the width and the height
constexpr unsigned bpwEntry(unsigned vM, unsigned v) { return v < 3 ? vM * 3 + v : 6 + vM * 3 + v - 3; }

class Args;

// Format 'n' with a K or M suffix if multiple of 1024 or 1024*1024
string numberK(u64 n);

using KeyVal = std::pair<std::string, std::string>;

enum FFT_TYPES {FFT64=0, FFT3161=1, FFT3261=2, FFT61=3, FFT323161=4, FFT3231=50, FFT6431=51, FFT31=52, FFT32=53};

class FFTShape {
public:
  // withFp32M31 adds the FFT3231 shapes, which the PRP lists leave out
  static std::vector<FFTShape> allShapes(u32 from=0, u32 to = -1, bool withFp32M31 = false);

  static vector<FFTShape> multiSpec(const string& spec);

  enum FFT_TYPES fft_type;
  u32 width  = 0;
  u32 middle = 0;
  u32 height = 0;
  array<float, NUM_BPW_ENTRIES> bpw;

  FFTShape(enum FFT_TYPES t = FFT64, u32 w = 1, u32 m = 1, u32 h = 1);
  FFTShape(enum FFT_TYPES t, const string& w, const string& m, const string& h);
  explicit FFTShape(const string& spec);

  [[nodiscard]] u32 size() const { return width * height * middle * 2; }
  // Radix 8, except radix 4 at 256 unless radix8At256 (-use 256RADIX8_W / 256RADIX8_H, see Args::radix8At256) selects the 4 * 8 * 8
  // radix-8 code.  Radix 8 at 256 (32 threads per line) does less math.  It is faster for FP64 on Radeon VII and TitanV and for GF61 on
  // Radeon VII, but slower for the NTT types on TitanV (more registers, fewer warps, more instruction fetch stalls).
  [[nodiscard]] u32 nW(bool radix8At256) const { return width == 256 && !radix8At256 ? 4 : 8; }
  [[nodiscard]] u32 nH(bool radix8At256) const { return height == 256 && !radix8At256 ? 4 : 8; }
  // Variant 0 (BCAST) is implemented for sizes up to 1K, but not for radix 8 at 256
  [[nodiscard]] bool hasVariant0W(bool radix8At256) const { return width <= 1024 && !(width == 256 && radix8At256); }
  [[nodiscard]] bool hasVariant0H(bool radix8At256) const { return height <= 1024 && !(height == 256 && radix8At256); }

  // Variant 2 runs variant 1's code at 2K, and at 256 with radix 8
  [[nodiscard]] bool hasVariant2W(bool radix8At256) const { return width != 2048 && !(width == 256 && radix8At256); }
  [[nodiscard]] bool hasVariant2H(bool radix8At256) const { return height != 2048 && !(height == 256 && radix8At256); }

  // Variant 5 (4 trig values for each radix-8 step) is variant 4 (2 values) for a radix-4 step, which needs only 2
  [[nodiscard]] bool hasVariant5W(bool radix8At256) const { return width != 256 || radix8At256; }
  [[nodiscard]] bool hasVariant5H(bool radix8At256) const { return height != 256 || radix8At256; }

  // The digit of FP32's accurate variant
  [[nodiscard]] u32 accurateFP32W() const { return hasVariant5W(bpwRadix8W) ? 5 : 4; }
  [[nodiscard]] u32 accurateFP32H() const { return hasVariant5H(bpwRadix8H) ? 5 : 4; }

  // The -use 256RADIX8_W and 256RADIX8_H settings, for FFTConfig::maxBpw:  radix 8 is less accurate for some variants.  Args::parse and -tune
  // set them.  A tune.txt line's own 256RADIX8 setting is not seen here.
  static inline bool bpwRadix8W = false, bpwRadix8H = false;

  [[nodiscard]] float minBpw() const { return fft_type != FFT32 ? 3.0f : 1.0f; }
  [[nodiscard]] float maxBpw() const { return *std::ranges::max_element(bpw); }
  [[nodiscard]] u64 maxExp() const { return u64(maxBpw() * size()); }
  [[nodiscard]] std::string spec() const { return (fft_type ? to_string(fft_type) + ':' : "") + numberK(width) + ':' + numberK(middle) + ':' + numberK(height); }

  // The highest bpw for 32-bit carries in carryFused; mul3: in its MUL3 version
  [[nodiscard]] float carry32BPW(bool mul3 = false) const;
  // The same for FFT323161's 64-bit carries (its wider carry is 96 bits)
  [[nodiscard]] float carry64BPW(bool mul3 = false) const;
  // The highest bpw for this FFT type's narrower carry (32 bits, or 64 bits for FFT323161)
  [[nodiscard]] float narrowCarryBPW(bool mul3 = false) const { return fft_type == FFT323161 ? carry64BPW(mul3) : carry32BPW(mul3); }
  // True if the exponent needs the wider carry (64 bits, or 96 bits for FFT323161)
  [[nodiscard]] bool needsLargeCarry(u64 E, bool mul3 = false) const;
  [[nodiscard]] bool isFavoredShape() const;
  // A MIDDLE with an odd factor R times a power of two on an NTT or hybrid FFT/NTT type is done as a Good-Thomas prime-factor
  // transform: R rows of a power-of-two transform, the radix-R in fftMiddleIn/Out uses only an R-th root of unity (in Z/pZ for M31
  // and M61, complex for the FP part of a hybrid) and no twiddles.  R = 3, 7, 9 and 11 divide both M31 - 1 and M61 - 1.  R = 5 and 15
  // divide only M61 - 1 (GF(M31^2) has no 5th roots of unity), so they are for the types with GF61 and without GF31.  The pure FP
  // types use ordinary odd radices.
  [[nodiscard]] static bool pfaType(enum FFT_TYPES t) { return t != FFT64 && t != FFT32; }
  [[nodiscard]] static u32 pfaRadix(u32 m) { return m / (m & (~m + 1)); }     // The odd part of m
  [[nodiscard]] static bool pfaMiddle(u32 m, enum FFT_TYPES t) {
    u32 const r = pfaRadix(m);
    return r == 3 || r == 7 || r == 9 || r == 11 || ((r == 5 || r == 15) && (t == FFT61 || t == FFT3261));
  }
  [[nodiscard]] u32 pfaRadix() const { return pfaRadix(middle); }
  [[nodiscard]] bool isPfa() const { return pfaMiddle(middle, fft_type) && pfaType(fft_type); }
  // FFT64's middle variant 1 does a MIDDLE that is not a power of two (an odd factor times 1, 2 or 4) as a Good-Thomas transform, as the
  // FP part of FFT6431 does
  [[nodiscard]] bool hasPfa64() const {
    u32 const r = pfaRadix();
    return fft_type == FFT64 && (r == 3 || r == 5 || r == 7 || r == 9 || r == 11 || r == 13 || r == 15);
  }
};

static const u32 N_VARIANT_W = 6;
static const u32 N_VARIANT_M = 2;
static const u32 N_VARIANT_H = 6;
static const u32 LAST_VARIANT = (N_VARIANT_W - 1) * 100 + (N_VARIANT_M - 1) * 10 + N_VARIANT_H - 1;
static const u32 DEFAULT_VARIANT = 212;         // For an FFT spec without a variant
inline u32 variant_WMH(u32 v_W, u32 v_M, u32 v_H) { return v_W * 100 + v_M * 10 + v_H; }
inline u32 variant_W(u32 v) { return v / 100; }
inline u32 variant_M(u32 v) { return v % 100 / 10; }
inline u32 variant_H(u32 v) { return v % 10; }
inline u32 next_variant(u32 v) {
  u32 new_v = v + 1; if (variant_H (new_v) < N_VARIANT_H) return (new_v);
  new_v = (v / 10 + 1) * 10; if (variant_M (new_v) < N_VARIANT_M) return (new_v);
  new_v = (v / 100 + 1) * 100; return (new_v);
}

enum CARRY_KIND {CARRY_32=0, CARRY_64=1, CARRY_AUTO=2};

struct FFTConfig {
public:
  // uses, if given, receives the -use settings from the chosen FFT's tune.txt line
  // errorChecked:  the work catches its own errors (PRP's Gerbicz check, proof verification), so an -fft that is too small for E is used anyway
  static FFTConfig bestFit(const Args& args, u64 E, const std::string& spec, vector<KeyVal>* uses = nullptr, bool errorChecked = true);
  // The same choice as a list:  one FFT for an -fft spec or a tune.txt line, else the untuned candidates in order of preference
  // (Task::execute tries the next when a GPU can't be built for one).  Throws "No FFT" if none can handle E.
  static vector<FFTConfig> bestFits(const Args& args, u64 E, const std::string& spec, vector<KeyVal>* uses = nullptr, bool errorChecked = true);
  // bestFits' untuned list (no -fft, no tune.txt line):  the smallest fitting FFT of up to six types, FP64 then M31+M61 first at equal size
  static vector<FFTConfig> untunedFits(const Args& args, u64 E);

  // An NTT and no FP64 part:  M61, FP32+M31, FP32+M61, M31+M61, FP32+M31+M61
  [[nodiscard]] static bool nttType(enum FFT_TYPES t) {
    return t == FFT61 || t == FFT3231 || t == FFT3261 || t == FFT3161 || t == FFT323161;
  }

  // Which FP and NTT primes are involved in the FFT
  bool FFT_FP64;
  bool FFT_FP32;
  bool NTT_GF31;
  bool NTT_GF61;
  // bool NTT_NCW;	// Nick Craig-Wood prime not supported (yet?)

  // Size (in bytes) of integer data passed to FFTs/NTTs on the GPU
  u32 WordSize;

  FFTShape shape;
  u32 variant;
  enum CARRY_KIND carry;

  explicit FFTConfig(const string& spec);
  FFTConfig(FFTShape shape, u32 variant, enum CARRY_KIND carry);

  [[nodiscard]] std::string spec() const;
  [[nodiscard]] u32 size() const { return shape.size(); }
  [[nodiscard]] u64 maxExp() const { return u64(maxBpw() * shape.size()); }   // this config's variant and carry, not the shape's best

  [[nodiscard]] float minBpw() const { return shape.minBpw(); }
  [[nodiscard]] float maxBpw() const;
  // A Good-Thomas MIDDLE:  the NTT and hybrid types' PFA shapes, and FFT64's middle variant 1 of a MIDDLE that is not a power of two
  [[nodiscard]] bool isPfa() const { return shape.isPfa() || (variant_M(variant) == 1 && shape.hasPfa64()); }
};

// A P-1 FFT choice, its -use settings (from the FFT's tune.txt line) and where the choice came from
struct Pm1Fft {
  enum Source {SPEC, TUNED, UNTUNED};
  FFTConfig fft;
  vector<KeyVal> uses;
  Source source = UNTUNED;

  [[nodiscard]] const char* sourceName() const { return source == SPEC ? "-fft" : source == TUNED ? "tune.txt" : "untuned"; }
};

// The FFTs for P-1 stage 1, in order of preference (stage 2 runs on stage 1's FFT, see Stage2::run).  A type is used only if E fits
// its limit (times -od, as for PRP:  stage 1 is Gerbicz-checked), and it is not too large for E.
// - An -fft spec:  its FFTs that fit, in the spec's order, and nothing else.  If none fits, one log line says why and it throws (the user
//   may be testing that FFT:  P-1 never substitutes another one).
// - Otherwise the fastest fitting tune.txt line (PRP's tuned choice), then PRP's untuned list (FFTConfig::untunedFits).
vector<Pm1Fft> pm1Ffts(const Args& args, u64 E);

// The FFT to retry a PRP test of E on after a repeatable error on cur:  the next tune.txt entry after cur's that handles E with a larger
// max exponent (the entries are in order of cost:  the next is the more accurate), else the best guess, the smallest FFT of cur's type
// with a larger max exponent.  None with an -fft spec, or when no FFT is more accurate.
std::optional<Pm1Fft> nextFit(const Args& args, u64 E, const FFTConfig& cur);
