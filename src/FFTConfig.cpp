// Copyright (C) Mihai Preda.

#include "FFTConfig.h"
#include "Args.h"
#include "common.h"
#include "log.h"
#include "TuneEntry.h"
#include "clwrap.h"

#include <cmath>
#include <cassert>
#include <vector>
#include <algorithm>
#include <string>
#include <cstdio>
#include <array>
#include <map>
#include <cinttypes>
#include <optional>
#include <initializer_list>

using namespace std;

// A row of fftbpw.h:  all the entries, or only those of variants 0 to 2
struct BpwRow : array<float, NUM_BPW_ENTRIES> {
  BpwRow(std::initializer_list<float> v) {
    assert(v.size() == 6 || v.size() == NUM_BPW_ENTRIES);
    std::ranges::copy(v, begin());
    if (v.size() == 6) { for (u32 j = 6; j < NUM_BPW_ENTRIES; ++j) { (*this)[j] = (*this)[j < 9 ? 2 : 5]; } }
  }
};

static map<string, BpwRow> BPW {
#include "fftbpw.h"
};

namespace {

u32 parseInt(const string& s) {
  // if (s.empty()) { return 1; }
  assert(!s.empty());
  char const c = s.back();
  u32 const multiple = c == 'k' || c == 'K' ? 1024 : c == 'm' || c == 'M' ? 1024 * 1024 : 1;
  return u32(strtod(s.c_str(), nullptr) * multiple);
}

// The max bpw of an FFT32 shape fftbpw.h does not list, from the rows it does list:  FFT32's limit depends mostly on the size.
// Interpolates in log2(size) between the nearest smaller and larger listed sizes, taking the lowest row of each size.  Checked
// against the listed rows with a non power of two middle:  53:256:3:256, :5:256 and :6:256 come within 0.02 of the interpolation
// from the power of two sizes around them, 53:256:7:256 0.08 below it.  Returns false if the size is outside the listed range.
bool fft32TableBpw(u32 size, float* bpw) {
  float loBpw = 0, hiBpw = 0;
  u32 loSize = 0, hiSize = 0;
  for (const auto& [spec, b] : BPW) {
    vector<string> const v = split(spec, ':');
    if (v.size() != 4 || parseInt(v[0]) != 53) { continue; }
    u32 const n = parseInt(v[1]) * parseInt(v[2]) * parseInt(v[3]) * 2;
    if (n <= size && (n > loSize || (n == loSize && b[0] < loBpw))) { loSize = n; loBpw = b[0]; }
    if (n >= size && (!hiSize || n < hiSize || (n == hiSize && b[0] < hiBpw))) { hiSize = n; hiBpw = b[0]; }
  }
  if (!loSize || !hiSize) { return false; }
  float const f = hiSize == loSize ? 0.0f : float(log2(double(size) / loSize) / log2(double(hiSize) / loSize));
  *bpw = loBpw + f * (hiBpw - loBpw);
  return true;
}

} // namespace

// Accepts:
// - a prefix indicating FFT_type (if not specified, default is FP64)
// - a single config: 1K:13:256
// - a size: 6.5M
// - a range of sizes: 6.5M-7M
// - a list: 6M-7M,1K:13:256
vector<FFTShape> FFTShape::multiSpec(const string& iniSpec) {
  if (iniSpec.empty()) { return allShapes(); }

  vector<FFTShape> ret;

  for (const string &spec : split(iniSpec, ',')) {
    enum FFT_TYPES fft_type = FFT64;
    bool hasTypePrefix = false;
    auto parts = split(spec, ':');
    if (parseInt(parts[0]) < 60) {      // Look for a prefix specifying the FFT type
      fft_type = (enum FFT_TYPES) parseInt(parts[0]);
      parts = vector(next(parts.begin()), parts.end());
      hasTypePrefix = true;
    }
    assert(parts.size() <= 3);
    if (parts.size() == 3) {
      u32 const width = parseInt(parts[0]);
      u32 const middle = parseInt(parts[1]);
      u32 const height = parseInt(parts[2]);
      ret.emplace_back(fft_type, width, middle, height);
      continue;
    }
    assert(parts.size() == 1);

    // Parse the size range from the part after the type prefix (splitting the whole spec would read "1:8M" as 1).
    auto range = split(parts[0], '-');
    assert(!range.empty() && range.size() <= 2);
    u32 const sizeFrom = parseInt(range[0]);
    u32 const sizeTo = range.size() == 2 ? parseInt(range[1]) : sizeFrom;
    auto shapes = allShapes(sizeFrom, sizeTo);
    // allShapes() enumerates every FFT type; an explicit prefix asks for one of them.
    if (hasTypePrefix) { std::erase_if(shapes, [fft_type](const FFTShape& sh) { return sh.fft_type != fft_type; }); }
    if (shapes.empty()) {
      log("Could not find a FFT config for '%s'\n", spec.c_str());
      throw "Invalid FFT spec";
    }
    ret.insert(ret.end(), shapes.begin(), shapes.end());
  }
  return ret;
}

vector<FFTShape> FFTShape::allShapes(u32 sizeFrom, u32 sizeTo, bool withFp32M31) {
  vector<FFTShape> configs;
  vector<FFT_TYPES> types{FFT64, FFT6431, FFT3161, FFT3261, FFT61, FFT323161};
  if (withFp32M31) { types.push_back(FFT3231); }
  for (enum FFT_TYPES const type : types) {
    for (u32 const width : {256, 512, 1024, 2048, 4096}) {
      for (u32 const height : {256, 512, 1024, 2048}) {
        for (u32 const middle : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
          if (middle == 1 && (width != 256 || height != 256)) continue;  // MIDDLE=1 only for the 128K FFT; larger sizes are better with MIDDLE > 1
          if (type != FFT64 && type != FFT32 && (middle & (middle - 1)) && !(pfaMiddle(middle, type) && pfaType(type))) continue;  // Reject unsupported middles in NTTs and hybrid FFTs
          u32 const sz = width * height * middle * 2;
          if (sizeFrom <= sz && sz <= sizeTo) {
            configs.emplace_back(type, width, middle, height);
          }
        }
      }
    }
  }
  std::ranges::sort(configs,
            [](const FFTShape &a, const FFTShape &b) {
              if (a.size() != b.size()) { return (a.size() < b.size()); }
              if (a.width != b.width) {
                if (a.width == 1024 || b.width == 1024) { return a.width == 1024; }
                return a.width < b.width;
              }
              return a.height < b.height;
            });
  return configs;
}

FFTShape::FFTShape(const string& spec) {
  assert(!spec.empty());
  enum FFT_TYPES fft_type = FFT64;
  vector<string> v = split(spec, ':');
  if (parseInt(v[0]) < 60) {      // Look for a prefix specifying the FFT type
    fft_type = (enum FFT_TYPES) parseInt(v[0]);
    for (u32 i = 1; i < v.size(); ++i) v[i-1] = v[i];
    v.resize(v.size() - 1);
  }
  assert(v.size() == 3);
  *this = FFTShape{fft_type, v.at(0), v.at(1), v.at(2)};
}

FFTShape::FFTShape(enum FFT_TYPES t, const string& w, const string& m, const string& h) :
  FFTShape{t, parseInt(w), parseInt(m), parseInt(h)}
{}

// How much higher the max bpw of an FP32 type is with variant 5 (4 for a radix-4 step) for both the width and the height than with variant 1.
static float fp32AccurateGain(u32 w, u32 h) {
  auto const side = [](u32 n) { return n == 2048 ? 0.0f : n == 256 ? 0.06f : 0.09f; };     // 2K variant 1 already reads half its twiddles from a table
  return side(w) + side(h);
}

FFTShape::FFTShape(enum FFT_TYPES t, u32 w, u32 m, u32 h) :
  fft_type{t}, width{w}, middle{m}, height{h} {
  assert(w && m && h);

  // Un-initialized shape, don't set BPW
  if (w == 1 && m == 1 && h == 1) { return; }

  // Same limits FFTConfig applies to a full spec.  Shapes can also arrive here from -tune / -info / size ranges, and a
  // too-small one (e.g. 128:2:128) drives middle to 0 in the fallback below and then loops forever.
  if ((w != 256 && w != 512 && w != 1024 && w != 2048 && w != 4096) || m < 1 || m > 16 || (h != 256 && h != 512 && h != 1024 && h != 2048)) {
    log("Invalid FFT shape %u:%u:%u (width 256/512/1024/2048/4096, middle 1..16, height 256/512/1024/2048)\n", w, m, h);
    throw "Invalid FFT shape";
  }

  string const s = spec();
  if (auto it = BPW.find(s); it != BPW.end()) {
    bpw = it->second;
    // FFT6431's table was measured with variant 202 alone and repeats that value for every variant (see fftbpw.h).  The round-off
    // of its FP64 part depends on the variant as FFT64's does (variant 0, for one, computes its trig values less accurately), so
    // adjust each variant by FFT64's difference from 202 for the same shape.  Without this variant 000 fails at its max exponent.
    // A middle variant 0 is only ever lowered.  A middle variant 1 (entries 3..5) also gets FFT64's gain: on a TITAN V
    // 51:512:8:512:111 and 212 had the round-off of 202 (ROEmax 0.35) at the max exponents this gives.
    if (t == FFT6431) {
      if (auto it64 = BPW.find(s.substr(s.find(':') + 1)); it64 != BPW.end()) {
        auto const& b64 = it64->second;
        for (u32 j = 0; j < NUM_BPW_ENTRIES; ++j) { bpw[j] += j < 3 ? std::min(0.0f, b64[j] - b64[2]) : b64[j] - b64[2]; }
        // Variants 3 to 5 change the round-off by the same factor as FFT64's (measured on a TITAN V)
      }
    }
    // The FP32 types' tables are for variant 1
    if (t == FFT3261 || t == FFT323161 || t == FFT3231 || t == FFT32) {
      for (u32 vM : {0, 1}) { for (u32 v : {4, 5}) { bpw[bpwEntry(vM, v)] += fp32AccurateGain(w, h); } }
    }
  } else if (isPfa()) {
    // Interpolate in log2(size) between the W:M0:H and W:2*M0:H shapes of the same type, M0 the largest power of two below MIDDLE.
    u32 m0 = 1;
    while (2 * m0 < m) m0 *= 2;
    FFTShape const lo{t, w, m0, h}, hi{t, w, 2 * m0, h};
    float const f = float(log2(double(m) / m0));
    for (u32 j = 0; j < NUM_BPW_ENTRIES; ++j) bpw[j] = lo.bpw[j] + f * (hi.bpw[j] - lo.bpw[j]);
    // FFT6431's variants 3 to 5 differ from 2 as they do for FFT64's Good-Thomas middle (middle variant 1).  With the power of two middles'
    // differences variant 3's limit is 0.15 too high (51:512:9:512).
    if (t == FFT6431) {
      FFTShape const s64{FFT64, w, m, h};
      for (u32 vM : {0, 1}) {
        for (u32 v : {3, 4, 5}) { bpw[bpwEntry(vM, v)] = bpw[bpwEntry(vM, 2)] + s64.bpw[bpwEntry(1, v)] - s64.bpw[bpwEntry(1, 2)]; }
      }
    }
  } else if (float b; t == FFT32 && fft32TableBpw(size(), &b)) {
    // Assume this fft spec is worse than measured fft specs (as below), an odd middle more so (53:256:7:256 above)
    b -= (middle % 2) ? 0.10f : 0.05f;
    bpw.fill(b);
    log("BPW info for %s not found, using %.2f from the listed sizes around it.\n", s.c_str(), double(b));
  } else {
    if (height > width) {
      bpw = FFTShape{t, h, m, w}.bpw;
    } else {
      // Manipulate the shape into something that was likely pre-computed
      u32 const orig_w = w;
      u32 const orig_m = m;
      u32 const orig_h = h;
      while (m < 9) { m *= 2; w /= 2; }
      while (w >= 4*h) { w /= 2; h *= 2; }
      while (w < h || w < 256) { w *= 2; h /= 2; }
      while (h < 256) { h *= 2; m /= 2; }
      if (m < 2) m = 2;

      // Make up some defaults (should only happen for experimental FFT types (t >= 52)
      if (w == orig_w && m == orig_m && h == orig_h && (t == FFT31 || t == FFT32)) {
        // At or below the measured rows of fftbpw.h, which depend mostly on the size.  FFT31's limit drops by ~0.28 bpw per
        // doubling, FFT32's (zero-mean words) by ~0.3, from 5.54 at 128K words to 2.35 at 256M (odd middles a little lower).
        double const log2N = log2(double(size()));
        float const b = t == FFT31 ? float(9.9 - 0.28 * (log2N - 18))
                      : std::max(minBpw(), float(5.40 - 0.31 * (log2N - 17)));
        bpw.fill(b);
        log("BPW info for %s not found, using an estimate of %.2f.\n", s.c_str(), double(b));
      } else if (w == orig_w && m == orig_m && h == orig_h) {
        bpw.fill(18.1f);
        log("ERROR: BPW info for %s not found, using default of 18.1.\n", s.c_str());
      }

      // Try the modified shape
      else {
        bpw = FFTShape{t, w, m, h}.bpw;
        for (u32 j = 0; j < NUM_BPW_ENTRIES; ++j) bpw[j] -= 0.05f;   // Assume this fft spec is worse than measured fft specs
        if (this->isFavoredShape()) {  // Don't output this warning message for non-favored shapes (we expect the BPW info to be missing)
          printf("BPW info for %s not found, defaults={", s.c_str());
          for (u32 j = 0; j < NUM_BPW_ENTRIES; ++j) printf("%s%.2f", j ? ", " : "", (double) bpw[j]);
          printf("}\n");
        }
      }
    }
  }
}

float FFTShape::carry32BPW(bool mul3) const {
  // The formula below was validated empirically with -carryTune

  // We observe that FFT 6.5M (1024:13:256) has safe carry32 up to 18.35 BPW
  // while the 0.5*log2() models the impact of FFT size changes.
  // We model carry with a Gumbel distrib similar to the one used for ROE, and measure carry with
  // -use STATS=1. See -carryTune

  // The 20.0 cap is a hard limit of the CARRY32 code, not an empirical one, which is why the formula
  // above must be clamped for the smaller FFTs.
  //
  // In the CARRY32 case weightAndCarryOne() returns the raw bits of RNDVAL + value rather than stripping
  // RNDVAL off, so bits 52+ hold the exponent (at 19 bpw it flips bit 51, making it the value's sign bit).
  // carryStep(i64, i32*) then takes the carry as xtract32(x, nBits), i.e. bits [nBits, nBits+32).  That
  // window must stay below bit 52, so nBits <= 20, and since a big word has nBits = EXP / NWORDS + 1 that
  // means EXP / NWORDS <= 19, i.e. bpw < 20.0.
  //
  // MUL3 triples the value before the carry is split off.  At a given FFT size the carries double with each
  // bpw, so the MUL3 kernels run out of 32-bit carry log2(3) bpw sooner.
  double const bpw = 18.35 + 0.5 * (log2(13 * 1024 * 512) - log2(size())) - (mul3 ? log2(3.0) : 0.0);
  return float(std::min(bpw, 20.0));
}

float FFTShape::carry64BPW(bool mul3) const {
  // FFT323161's 64-bit carries, measured with -carryTune (STATS: 2^63 maps to 0.5) for the same Z as carry32BPW() (Z ~27 at 4M, 8M
  // and 16M words).  FFT323161 never uses sloppy signed carries, which would make the carries up to 2.8x larger (1.5 bpw).
  // MUL3 triples the carries (log2(3) bpw).
  double const plain = 50.2 - 0.5 * (log2(size()) - 23);
  return float(mul3 ? plain - log2(3.0) : plain);
}

bool FFTShape::needsLargeCarry(u64 E, bool mul3) const {
  if (fft_type == FFT323161) { return E / double(size()) > carry64BPW(mul3); }
  // carry32BPW() caps at 20.0 and the comparison below is a strict >, so E == 20 * size() would still
  // select CARRY32 with EXP / NWORDS == 20, which the CARRY32 code cannot handle (see carry32BPW()).
  // Test the kernel's own EXP / NWORDS expression to close that off-by-one.
  if (E / size() >= 20) { return true; }
  return E / double(size()) > carry32BPW(mul3);
}

// Return TRUE for "favored" shapes.  That is, those that are most likely to be useful.  To save time in generating bpw data, only these favored
// shapes have their bpw data pre-computed.  Bpw for non-favored shapes is guessed from the bpw data we do have.  Also. -tune will normally only
// time favored shapes.  These are the rules for deciding favored shapes:
//      WIDTH=4K:  HEIGHT>=1K, MIDDLE>=9        (2*8 combos)
//      WIDTH=2K:  HEIGHT>=1K, MIDDLE>=9        (2*8 combos)
//      WIDTH=1K:  MIDDLE>=5                    (3*12 combos)
//      WIDTH=512: MIDDLE>=4                    (2*13 combos)
//      WIDTH=256: MIDDLE>=1                    (16 combos)
bool FFTShape::isFavoredShape() const {
  return ((width == 4096 && height >= 1024 && middle >= 9) ||
          (width == 2048 && height >= 1024 && middle >= 9) ||
          (width == 1024 && middle >= 5) ||
          (width == 512 && middle >= 4) ||
          (width == 256 && middle >= 1));
}

FFTConfig::FFTConfig(const string& spec) {
  auto v = split(spec, ':');

  enum FFT_TYPES fft_type = FFT64;
  if (parseInt(v[0]) < 60) {      // Look for a prefix specifying the FFT type
    fft_type = (enum FFT_TYPES) parseInt(v[0]);
    for (u32 i = 1; i < v.size(); ++i) v[i-1] = v[i];
    v.resize(v.size() - 1);
  }

  // Sanity check the spec
  if (v.size() >= 3) {
    u32 const w = parseInt(v[0]);
    u32 const m = parseInt(v[1]);
    u32 const h = parseInt(v[2]);
    if (w != 256 && w != 512 && w != 1024 && w != 2048 && w != 4096) {
      log("Width must be 256, 512, 1024, 2048, or 4096.\n");
      throw "Invalid FFT spec";
    }
    if (m < 1 || m > 16) {
      log("Middle must be between 1 and 16.\n");
      throw "Invalid FFT spec";
    }
    if (h != 256 && h != 512 && h != 1024 && h != 2048) {
      log("Height must be 256, 512, 1024, or 2048.\n");
      throw "Invalid FFT spec";
    }
    if (fft_type != FFT64 && fft_type != FFT32 && (m & (m - 1)) && !(FFTShape::pfaMiddle(m, fft_type) && FFTShape::pfaType(fft_type))) {
      log("NTT and hybrid FFT middle must be 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 14 or 16 (also 5, 10 and 15 for the types with GF61 but no GF31).\n");
      throw "Invalid FFT spec";
    }
  }
  
  if (v.size() == 1) {
    // A bare size ("8M") means an FFT of that size of the requested type -- FP64 unless a prefix says otherwise.
    // multiSpec() returns every type for an unprefixed size, sorted without regard to type, so pick ours explicitly.
    auto shapes = FFTShape::multiSpec(spec);
    std::erase_if(shapes, [fft_type](const FFTShape& sh) { return sh.fft_type != fft_type; });
    if (shapes.empty()) {
      log("No FFT of type %d with size '%s'\n", int(fft_type), v[0].c_str());
      throw "Invalid FFT spec";
    }
    *this = {shapes.front(), DEFAULT_VARIANT, CARRY_AUTO};
  } else if (v.size() == 3) {
    *this = {FFTShape{fft_type, v[0], v[1], v[2]}, DEFAULT_VARIANT, CARRY_AUTO};
  } else if (v.size() == 4) {
    *this = {FFTShape{fft_type, v[0], v[1], v[2]}, parseInt(v[3]), CARRY_AUTO};
  } else if (v.size() == 5) {
    int const c = parseInt(v[4]);
    assert(c == 0 || c == 1);
    *this = {FFTShape{fft_type, v[0], v[1], v[2]}, parseInt(v[3]), c == 0 ? CARRY_32 : CARRY_64};
  } else {
    throw "FFT spec";
  }
}

FFTConfig::FFTConfig(FFTShape shape, u32 variant, enum CARRY_KIND carry) :
  shape{shape},
  variant{variant},
  carry{carry}
{
  // Checked at runtime, not only asserted: an out-of-range digit indexes past bpw[] in maxBpw() and selects kernel
  // variants that do not exist (a tune.txt written before the 3-digit variant encoding can have such rows).
  if (variant_W(variant) >= N_VARIANT_W || variant_M(variant) >= N_VARIANT_M || variant_H(variant) >= N_VARIANT_H) {
    log("Invalid FFT variant %u for %s (digits must be < %u%u%u)\n", variant, shape.spec().c_str(), N_VARIANT_W, N_VARIANT_M, N_VARIANT_H);
    throw "Invalid FFT variant";
  }

  if      (shape.fft_type == FFT64)     FFT_FP64 = true, FFT_FP32 = false, NTT_GF31 = false, NTT_GF61 = false, WordSize = 4;
  else if (shape.fft_type == FFT3161)   FFT_FP64 = false, FFT_FP32 = false, NTT_GF31 = true, NTT_GF61 = true, WordSize = 8;
  else if (shape.fft_type == FFT3261)   FFT_FP64 = false, FFT_FP32 = true, NTT_GF31 = false, NTT_GF61 = true, WordSize = 8;
  else if (shape.fft_type == FFT61)     FFT_FP64 = false, FFT_FP32 = false, NTT_GF31 = false, NTT_GF61 = true, WordSize = 4;
  else if (shape.fft_type == FFT323161) FFT_FP64 = false, FFT_FP32 = true, NTT_GF31 = true, NTT_GF61 = true, WordSize = 8;
  else if (shape.fft_type == FFT3231)   FFT_FP64 = false, FFT_FP32 = true, NTT_GF31 = true, NTT_GF61 = false, WordSize = 4;
  else if (shape.fft_type == FFT6431)   FFT_FP64 = true, FFT_FP32 = false, NTT_GF31 = true, NTT_GF61 = false, WordSize = 8;
  else if (shape.fft_type == FFT31)     FFT_FP64 = false, FFT_FP32 = false, NTT_GF31 = true, NTT_GF61 = false, WordSize = 4;
  else if (shape.fft_type == FFT32)     FFT_FP64 = false, FFT_FP32 = true, NTT_GF31 = false, NTT_GF61 = false, WordSize = 4;
  else throw "FFT type";

  // FP32 has two versions of its width and height FFTs:  variant 1, and the more accurate variant 5, called 4 for a 256 done in radix-4 steps as it is
  // for FP64.  Any other digit (tune.txt lines had 202) is a 1.
  if (FFT_FP32) {
    u32 const w = variant_W(variant) < 4 ? 1 : shape.accurateFP32W(), h = variant_H(variant) < 4 ? 1 : shape.accurateFP32H();
    this->variant = variant_WMH(w, variant_M(variant), h);
  }
}

string FFTConfig::spec() const {
  string const s = shape.spec() + ":" + to_string(variant_W(variant)) + to_string(variant_M(variant)) + to_string(variant_H(variant));
  return carry == CARRY_AUTO ? s : (s + (carry == CARRY_32 ? ":0" : ":1"));
}

// How much of the difference between the squared round-off errors of variants vvv and 222 comes from the width.  Half, but a 256 side has fewer
// steps than a longer one and adds less, except for its variant 0.  Measured with all or most combinations of variants on 512:8:256, 512:11:256,
// 1K:12:256, 512:9:512, 1K:9:512, 1K:8:1K and others on a TITAN V.
static float widthShare(const FFTShape& shape, u32 v) {
  u32 const lo = std::min(shape.width, shape.height), hi = std::max(shape.width, shape.height);
  if (lo != 256 || hi == 256) { return 0.5f; }
  float const share = v == 0 ? 0.3f : hi == 512 ? 0.7f : 0.85f;       // of the longer side
  return shape.width == hi ? share : 1 - share;
}

// What radix 8 rather than radix 4 at 256 (see FFTShape::nW) costs one side's variant.  Measured on 256:4:256, 256:9:256, 512:8:256, 512:11:256
// and 1K:12:256 on a TITAN V, rounded up.  Variant 2 runs variant 1's code.
static float radix8Loss(u32 v) {
  static const float loss[N_VARIANT_W] = {0.07f, 0.07f, 0.10f, 0.125f, 0.085f, 0.01f};
  return loss[v];
}

float FFTConfig::maxBpw() const {
  // Look up the pre-computed maximum bpw.  The lookup table contains data for the variants with the same digit for the width and the height
  // (see bpwEntry).  For 4K width, variants 100 and 110 are in the place of 000 and 010 since BCAST only works for width <= 1024.
  // For FFT64 a MIDDLE that is not a power of two is a Good-Thomas (PFA) middle in middle variant 1, see FFTShape::hasPfa64.
  u32 const vW = variant_W(variant), vM = variant_M(variant), vH = variant_H(variant);
  auto const entry = [&](u32 v) { return shape.bpw[bpwEntry(vM, v)]; };
  float b;
  if (vW == vH || (shape.width > 1024 && vW == 1 && vH == 0)) {
    b = entry(vH);
  } else {
    // The squares of the width's and the height's round-off errors add up.  ln(ROEavg) has a slope of 1.36/bpw (see fftbpw.h), so at a given
    // exponent the squared error is proportional to exp(-2.72 * bpw limit).  Relative to variant 2's:
    float const b2 = entry(2);
    auto const extra = [&](u32 v) { return std::exp(2.72f * (b2 - entry(v))) - 1; };
    b = b2 - std::log(1 + widthShare(shape, vW) * extra(vW) + (1 - widthShare(shape, vH)) * extra(vH)) / 2.72f;
  }
  if (FFT_FP64) {
    if (shape.width == 256 && FFTShape::bpwRadix8W) { b -= radix8Loss(vW); }
    if (shape.height == 256 && FFTShape::bpwRadix8H) { b -= radix8Loss(vH); }
  }
  // Only some FFTs support both 32 and 64 bit carries.
  // Only some FFTs support two carry widths (FFT64, FFT3231: 32 or 64 bits; FFT323161: 64 or 96 bits)
  bool const twoWidths = shape.fft_type == FFT64 || shape.fft_type == FFT3231 || shape.fft_type == FFT323161;
  return (carry == CARRY_32 && twoWidths) ? std::min(shape.narrowCarryBPW(), b) : b;
}

FFTConfig FFTConfig::bestFit(const Args& args, u64 E, const string& spec, vector<KeyVal>* uses, bool errorChecked) {
  return bestFits(args, E, spec, uses, errorChecked).front();
}

// The FFTs of an -fft spec in order:  a list is split at the commas, a size range gives all its shapes smallest first
// (FP64 only unless a type prefix says otherwise, as for a bare size), anything else is one FFT.
static vector<FFTConfig> specFfts(const string& spec) {
  vector<FFTConfig> ret;
  for (const string& s : split(spec, ',')) {
    if (s.find('-') == string::npos) { ret.emplace_back(s); continue; }
    auto shapes = FFTShape::multiSpec(s);
    if (split(s, ':').size() == 1) { std::erase_if(shapes, [](const FFTShape& sh) { return sh.fft_type != FFT64; }); }
    for (const FFTShape& shape : shapes) { ret.emplace_back(shape, DEFAULT_VARIANT, CARRY_AUTO); }
  }
  return ret;
}

vector<FFTConfig> FFTConfig::bestFits(const Args& args, u64 E, const string& spec, vector<KeyVal>* uses, bool errorChecked) {
  if (uses) { uses->clear(); }

  // An FFT that can't handle E (above maxExp, extended by -od) or too large for it (below minBpw: the Gpu constructor would throw
  // "FFT size too large").
  auto const tooSmall = [&](const FFTConfig& fft) { return fft.maxExp() * args.fftOverdrive < E; };
  auto const tooLarge = [&](const FFTConfig& fft) { return E / float(fft.size()) < fft.minBpw(); };
  auto const fits = [&](const FFTConfig& fft) { return !tooSmall(fft) && !tooLarge(fft); };

  // A FFT-spec was given:  take the first FFT from the spec that can handle E.  If none can, a too small FFT is still used for
  // error-checked work (PRP's Gerbicz check catches the errors, and -fft with -prp/-iters is a quick way to time an FFT), but for
  // LL and CERT, which have no error check and would silently produce a wrong result, and for a too large FFT the FFT is chosen
  // as if there were no -fft.
  if (!spec.empty()) {
    vector<FFTConfig> const ffts = specFfts(spec);
    auto it = std::ranges::find_if(ffts, fits);
    if (it == ffts.end() && errorChecked) { it = std::ranges::find_if(ffts, [&](const FFTConfig& fft) { return !tooLarge(fft); }); }
    if (it != ffts.end()) {
      if (tooSmall(*it)) { log("Warning: %s (max %" PRIu64 ") may be too small for %" PRIu64 "\n", it->spec().c_str(), it->maxExp(), E); }
      if (uses) { *uses = TuneEntry::usesFor(args, *it); }
      return {*it};
    }
    log("-fft %s can't handle %" PRIu64 " (%s); choosing the FFT as without -fft\n", spec.c_str(), E,
        std::ranges::any_of(ffts, tooSmall) ? (errorChecked ? "too small" : "too small for work without an error check; -od extends the range")
                                            : "too large");
  }

  // Devices without FP64 can only use the FFT types that have no FP64 data
  bool const fp64 = hasFP64(getDevice(args.device));

  // No FFT-spec given, so choose from tune.txt the fastest FFT that can handle E

  vector<TuneEntry> const tunes = TuneEntry::readTuneFile(args);
  for (const TuneEntry& e : tunes) {
    // The first acceptable is the best as they're sorted by cost
    if (fits(e.fft) && (fp64 || !e.fft.FFT_FP64)) {
      if (uses) { *uses = e.uses; }
      return {e.fft};
    }
  }

  log("No FFTs found in tune.txt that can handle %" PRIu64 ". Consider tuning with -tune\n", E);

  vector<FFTConfig> candidates = untunedFits(args, E);
  if (!candidates.empty()) { return candidates; }

  log("No FFT found for %" PRIu64 "\n", E);
  throw "No FFT";
}

vector<FFTConfig> FFTConfig::untunedFits(const Args& args, u64 E) {
  auto const tooSmall = [&](const FFTConfig& fft) { return fft.maxExp() * args.fftOverdrive < E; };
  auto const tooLarge = [&](const FFTConfig& fft) { return E / float(fft.size()) < fft.minBpw(); };
  auto const fits = [&](const FFTConfig& fft) { return !tooSmall(fft) && !tooLarge(fft); };
  bool const fp64 = hasFP64(getDevice(args.device));

  // Untuned:  the smallest FFT of any type that can handle E, FP64 then M31+M61 then the others at equal size.  The FP32 hybrids are
  // often the smallest (e.g. FP32+M31+M61 2M against M31+M61 2.25M) and usually the fastest on consumer GPUs, but some OpenCL compilers
  // can't build the FP32 code, so the smallest fitting FFT of up to six types is returned in this order:  Task::execute moves on to the next when
  // a GPU can't be built for one.
  auto const rank = [](const FFTShape& s) { return s.fft_type == FFT64 ? 0 : s.fft_type == FFT3161 ? 1 : 2; };
  vector<FFTShape> shapes = FFTShape::allShapes();
  std::ranges::stable_sort(shapes, [&](const FFTShape& a, const FFTShape& b) {
    if (a.size() != b.size()) { return a.size() < b.size(); }
    return rank(a) < rank(b);
  });
  vector<FFTConfig> candidates;
  for (const FFTShape& shape : shapes) {
    if (std::ranges::any_of(candidates, [&](const FFTConfig& c) { return c.shape.fft_type == shape.fft_type; })) { continue; }
    for (u32 const v : {101, 202}) {
      if (FFTConfig fft{shape, v, CARRY_AUTO}; fits(fft) && (fp64 || !fft.FFT_FP64)) { candidates.push_back(fft); break; }
    }
    if (candidates.size() == 6) { break; }     // enough fallbacks
  }
  return candidates;
}


vector<Pm1Fft> pm1Ffts(const Args& args, u64 E) {
  auto const tooLarge = [&](const FFTConfig& fft) { return E / float(fft.size()) < fft.minBpw(); };
  auto const limit = [&](const FFTConfig& fft) { return fft.maxExp() * args.fftOverdrive; };
  auto const fits = [&](const FFTConfig& fft) { return !tooLarge(fft) && limit(fft) >= double(E); };

  vector<Pm1Fft> ret;
  if (!args.fftSpec.empty()) {
    string why;
    for (const FFTConfig& fft : specFfts(args.fftSpec)) {
      if (fits(fft)) {
        ret.push_back({fft, TuneEntry::usesFor(args, fft), Pm1Fft::SPEC});
      } else {
        char buf[200];
        if (tooLarge(fft)) {
          snprintf(buf, sizeof(buf), "%s%s is too large (%.2f bits per word, at least %.1f)", why.empty() ? "" : "; ", fft.spec().c_str(),
                   E / double(fft.size()), fft.minBpw());
        } else {
          snprintf(buf, sizeof(buf), "%s%s handles up to %.0f", why.empty() ? "" : "; ", fft.spec().c_str(), limit(fft));
        }
        why += buf;
      }
    }
    if (ret.empty()) {
      log("P-1 of %" PRIu64 " can't run on the -fft given, and P-1 does not replace it: %s\n", E, why.c_str());
      throw "P-1: the -fft given can't handle the exponent";
    }
    return ret;
  }

  bool const fp64 = hasFP64(getDevice(args.device));
  auto const has = [&](const FFTConfig& fft) { return std::ranges::any_of(ret, [&](const Pm1Fft& r) { return r.fft.spec() == fft.spec(); }); };
  for (const TuneEntry& e : TuneEntry::readTuneFile(args)) {
    if (fits(e.fft) && (fp64 || !e.fft.FFT_FP64)) {
      ret.push_back({e.fft, e.uses, Pm1Fft::TUNED});
      break;
    }
  }

  // Untuned:  PRP's untuned choice (FFTConfig::untunedFits, the smallest fitting FFTs)
  for (const FFTConfig& fft : FFTConfig::untunedFits(args, E)) {
    if (fits(fft) && !has(fft)) { ret.push_back({fft, {}, Pm1Fft::UNTUNED}); }
  }
  if (ret.empty()) {
    log("No FFT can run P-1 of %" PRIu64 "\n", E);
    throw "No FFT";
  }
  return ret;
}

string numberK(u64 n) {
  u32 const K = 1024;
  u32 const M = K * K;

  if (n % M == 0) { return to_string(n / M) + 'M'; }

  char buf[64];
  if (n >= M && (n * u64(100)) % M == 0) {
    snprintf(buf, sizeof(buf), "%.2f", float(n) / M);
    return string(buf) + 'M';
  } if (n >= K) {
    snprintf(buf, sizeof(buf), "%g", float(n) / K);
    return string(buf) + 'K';
  } 
    return to_string(n);
 
}

std::optional<Pm1Fft> nextFit(const Args& args, u64 E, const FFTConfig& cur) {
  if (!args.fftSpec.empty()) { return {}; }
  auto const fits = [&](const FFTConfig& fft) {
    return fft.maxExp() * args.fftOverdrive >= E && E / float(fft.size()) >= fft.minBpw() && fft.maxExp() > cur.maxExp()
        && (hasFP64(getDevice(args.device)) || !fft.FFT_FP64);
  };

  vector<TuneEntry> const tunes = TuneEntry::readTuneFile(args);
  auto it = std::ranges::find_if(tunes, [&](const TuneEntry& e) { return e.fft.spec() == cur.spec(); });
  if (it != tunes.end()) {
    for (++it; it != tunes.end(); ++it) {
      if (fits(it->fft)) { return Pm1Fft{it->fft, it->uses, Pm1Fft::TUNED}; }
    }
  }

  std::optional<FFTConfig> best;
  for (const FFTShape& shape : FFTShape::allShapes()) {
    if (shape.fft_type != cur.shape.fft_type) { continue; }
    for (u32 const v : {101, 202}) {
      FFTConfig const fft{shape, v, CARRY_AUTO};
      if (fits(fft) && (!best || fft.size() < best->size() || (fft.size() == best->size() && fft.maxExp() > best->maxExp()))) { best = fft; }
    }
  }
  if (best) { return Pm1Fft{*best, TuneEntry::usesFor(args, *best), Pm1Fft::UNTUNED}; }
  return {};
}
