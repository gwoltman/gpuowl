// Copyright (C) Mihai Preda

#include "tune.h"
#include "Args.h"
#include "FFTConfig.h"
#include "Gpu.h"
#include "GpuCommon.h"
#include "Primes.h"
#include "log.h"
#include "timeutil.h"
#include "File.h"
#include "CycleFile.h"
#include "TrigBufCache.h"
#include "TuneEntry.h"
#include "Signal.h"

#include <algorithm>
#include <functional>
#include <future>
#include <latch>
#include <limits>
#include <optional>
#include <map>
#include <memory>
#include <set>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include <cassert>
#include <cinttypes>
#include <climits>
#include <cmath>


using namespace std;

vector<string> split(const string& s, char delim) {
  vector<string> ret;
  size_t start = 0;
  while (true) {
    size_t const p = s.find(delim, start);
    if (p == string::npos) {
      ret.push_back(s.substr(start));
      break;
    } 
      ret.push_back(s.substr(start, p - start));
   
    start = p + 1;
  }
  return ret;
}

namespace {

// The device's occupancy limits for register tuning: per SM on CUDA, per SIMD on AMD (defined with the register tuning below)
RegLimits regLimits(cl_device_id id);

// Set once any candidate has been built and run.  Until then, a candidate that fails to build or run raises the question whether the GPU
// can run anything at all (e.g. an NVRTC that cannot compile for this GPU); checkGpuCanRun answers it once rather than letting -tune grind
// through hundreds of candidates that all cost infinity.
bool anyCandidateRan = false;

// Whether every timing ends with the error check.  The fast tune only checks its final entries (Tune::checkedEntry):  most of the kernels
// to compile are the check's.
bool checkTimings = true;

struct CheckTimings {
  bool const old = checkTimings;
  explicit CheckTimings(bool on) { checkTimings = on; }
  ~CheckTimings() { checkTimings = old; }
  CheckTimings(const CheckTimings&) = delete;
  CheckTimings& operator=(const CheckTimings&) = delete;
};

// AMD:  a kernel's waves per SIMD plus one, if its registers are at most REG_NEAR too many for that, else 0.  On a Radeon VII asking for
// one more wave than the compiler's default won 12 of 31 times with up to 3 VGPRs too many, 2 of 34 with 4 to 8 and never with more.
// Always 0 on CUDA.
constexpr int REG_NEAR = 4;
int nearbyWaves(const KernelResources& res, const RegLimits& sm);

// The timings timeConfig has run so far and the seconds they took (building the Gpu, which is mostly compiling its kernels, and timing
// it), for the estimates of how long the rest of a tune will take
u32 timingsRun = 0;
double timingSecs = 0;

// After a failed candidate, before any candidate has run:  build the FFT with no tune overrides (only the user's own -use settings).
// If that fails too, run the smallest FFT of the same type:  a shape too big for the GPU (out of resources or memory) fails on its own,
// and the tune goes on to the next shape as it does after a warmup.  If the smallest FFT fails too, stop the tune with an explanation.
void checkGpuCanRun(u64 exponent, GpuCommon shared, FFTConfig fft, bool candidateWasDefault) {
  if (anyCandidateRan) { return; }
  if (!candidateWasDefault) {
    try {
      Gpu::make(exponent, shared, fft, {}, false, {});
      anyCandidateRan = true;     // the GPU can run this FFT; failures from now on are the candidates' own
      return;
    } catch (const std::exception& e) {
      log("%s with no tune overrides failed: %s\n", fft.spec().c_str(), e.what());
    } catch (const string& mes) {
      log("%s with no tune overrides failed: %s\n", fft.spec().c_str(), mes.c_str());
    }
  }
  FFTShape smallest = fft.shape;
  for (const FFTShape& sh : FFTShape::allShapes(0, u32(-1), true)) {
    if (sh.fft_type == smallest.fft_type && sh.size() < smallest.size()) { smallest = sh; }
  }
  FFTConfig const small{smallest, 202, CARRY_AUTO};
  if (small.size() < fft.size()) {
    try {
      Gpu::make(Primes{}.prevPrime(small.maxExp()), shared, small, {}, false, {})->timePRP(10);
      anyCandidateRan = true;     // as after a warmup:  the GPU can run this FFT type, so the failure was the candidate's own
      return;
    } catch (const std::exception& e) {
      log("%s failed: %s\n", small.spec().c_str(), e.what());
    } catch (const string& mes) {
      log("%s failed: %s\n", small.spec().c_str(), mes.c_str());
    }
  }
  throw "the GPU cannot run "s + fft.spec() + (small.size() < fft.size() ? " or " + small.spec() : "") +
        " even with no tune overrides, so -tune would only time failures (see the errors above;"
        " e.g. a CUDA/NVRTC version that no longer supports this GPU, or a bad -use setting)";
}

// Time one tune candidate.  A candidate the GPU can't run (a kernel that fails to compile or link, an
// out-of-memory or out-of-resources error) is logged and costs infinity, so it never wins and the tune
// moves on to the next candidate instead of aborting.  Deliberate stops ("stop requested") still propagate, and a stop is checked before
// each candidate:  when every candidate fails before timePRP (e.g. an NVRTC that cannot compile for this GPU), nothing else would see it.
// usedWmul, if given, receives the WMUL the candidate actually ran with (clDefines lowers one the FFT or device cannot use).
// fftUses are the FFT's tune.txt settings (see Gpu::make).
// kernels, if given, receives the FFT's main kernels with their time per call, by REGxxxx key.  The timing then runs as with -time (without
// MULTI_Q and graphs), so its cost can't be compared with one without kernels.
using KernelTimes = map<string, Gpu::RegTunable>;
double timeConfig(u64 exponent, GpuCommon shared, FFTConfig fft, const vector<KeyVal>& config, int quick = 7, u32* usedWmul = nullptr,
                  const vector<KeyVal>& fftUses = {}, KernelTimes* kernels = nullptr) {
  int const requestedExponent = shared.args->value("TUNE_EXP", 0);
  if (requestedExponent > 0) {
    if ((u64)requestedExponent > fft.maxExp()) return numeric_limits<double>::infinity();
    exponent = requestedExponent;
    static bool logged = false;
    if (!logged) { log("TUNE_EXP: measuring at exponent %llu\n", (unsigned long long)exponent); logged = true; }
  }
  if (Signal::stopRequested()) { throw "stop requested"; }
  struct ProfileScope {
    bool& profile;
    bool const old;
    ProfileScope(bool& p, bool on) : profile{p}, old{p} { profile = profile || on; }
    ~ProfileScope() { profile = old; }
  } const profileScope{shared.args->profile, kernels != nullptr};
  if (kernels) { kernels->clear(); }
  Timer const timer;
  try {
#ifdef CUDA_BACKEND
    cudaResetL2ForTune();
#endif
    auto gpu = Gpu::make(exponent, shared, fft, config, false, fftUses);
    if (usedWmul) { *usedWmul = gpu->effectiveWmul(); }
    double const cost = gpu->timePRP(quick, checkTimings);
    if (kernels && std::isfinite(cost)) { for (const Gpu::RegTunable& t : gpu->regTunables()) { kernels->insert_or_assign(t.key, t); } }
    anyCandidateRan = true;
    ++timingsRun;
    timingSecs += timer.at();
    return cost;
  } catch (const std::exception& e) {
    log("%s failed: %s\n", fft.spec().c_str(), e.what());
  } catch (const string& mes) {
    log("%s failed: %s\n", fft.spec().c_str(), mes.c_str());
  }
  checkGpuCanRun(exponent, shared, fft, config.empty() && fftUses.empty());
  return numeric_limits<double>::infinity();
}

// The time per iteration of the kernels whose REGxxxx key starts with one of these, 0 if none ran
double kernelUs(const KernelTimes& kernels, initializer_list<const char*> prefixes) {
  double us = 0;
  for (const auto& kernel : kernels) {        // No structured binding:  clang 14 cannot capture one in a lambda
    if (std::ranges::any_of(prefixes, [&](const char* p) { return kernel.first.starts_with(p); })) { us += kernel.second.usPerCall; }
  }
  return us;
}

// An exponent that every variant of the shape handles with a 32-bit carry.  Variant 3 is the least accurate of the FP64 variants.
u64 commonExp(const FFTShape& shape) {
  u64 e = FFTConfig{shape, shape.width <= 1024 ? 0u : 100u, CARRY_32}.maxExp();
  if (FFTConfig const v3{shape, 303, CARRY_32}; v3.FFT_FP64) { e = std::min(e, v3.maxExp()); }
  return e;
}

// The exponent to time an FFT at:  the same for all the variants of its shape, as each exponent needs kernels of its own
u64 timingExp(const Primes& primes, const FFTConfig& fft) { return primes.prevPrime(std::min(commonExp(fft.shape), fft.maxExp())); }

// quick adjusted for an exponent:  the iterations of large exponents take longer
u32 quickFor(u64 exponent, int quick) {
  return std::clamp(exponent < 50000000 ? quick - 1 : exponent < 170000000 ? quick : exponent < 350000000 ? quick + 1 : quick + 2, 1, 10);
}

// A tune.txt line's settings, for the log
string settingsText(const vector<KeyVal>& uses) {
  string s;
  for (const auto& [key, val] : uses) { s += (s.empty() ? "" : " ") + key + '=' + val; }
  return s.empty() ? "none" : s;
}

string listText(const vector<u32>& values) {
  string s;
  for (u32 const v : values) { s += (s.empty() ? "" : ", ") + to_string(v); }
  return s;
}

// The fastest variant of widthTimes / heightTimes
u32 fastestOf(const map<u32, double>& times) {
  return std::ranges::min_element(times, {}, [](const auto& t) { return t.second; })->first;
}

// The estimates of how long a tune takes start from what one took on an RTX 5080 in an old PC (Skylake-X) and on a Radeon VII:  the
// seconds of a config.txt option timing, of an FFT timing (larger FFTs, more kernels to compile), and of tuning one tune.txt entry's
// register usage.  Nearly all of a timing is compiling its kernels, so the CPU matters as much as the GPU.  Once some timings have
// run, the time they took scales these.
constexpr double OPTION_SECS = 18, FFT_SECS = 40, REG_SECS_NVIDIA = 120, REG_SECS_AMD = 60;
constexpr u32 VARIANTS_PER_ENTRY = 13;          // about how many timings the variants of an FP64 entry's shape take,
constexpr u32 ENTRIES_PER_VARIANTS = 7;         // and how many of them earn an entry
constexpr u32 WMUL_TIMINGS = 3;                 // of an FFT type and width
constexpr double NEAR_TIE = 0.01;               // an NTT that missed a tune.txt entry by at most this gets its own settings too

// The spec of a shape's mirror, its width and height swapped (which may not be a valid shape:  heights only go up to 2K)
string mirrorSpec(const FFTShape& shape) {
  vector<string> v = split(shape.spec(), ':');
  std::swap(v[v.size() - 3], v.back());
  string ret;
  for (const string& part : v) { ret += (ret.empty() ? "" : ":") + part; }
  return ret;
}

string minutesText(double minutes) {
  u32 const m = u32(std::max(1.0, minutes / 5 < 1 ? std::round(minutes) : std::round(minutes / 5) * 5));
  if (m < 60) { return to_string(m) + (m == 1 ? " minute" : " minutes"); }
  u32 const h = m / 60, rest = m % 60;
  return to_string(h) + (h == 1 ? " hour" : " hours") + (rest ? " " + to_string(rest) + " minutes" : "");
}

// An exponent as -tune exp= takes it:  150M rather than 150000000
string expText(u64 e) { return e % 1000000 == 0 ? to_string(e / 1000000) + 'M' : to_string(e); }

const char* tuneLevelText(const string& level) {
  return level == "minimal"  ? "the config.txt settings that matter most, one FFT family, no register tuning"
       : level == "adequate" ? "all the config.txt settings and FFTs, no register tuning or other FP64 variants (easily upgraded to Robust)"
       : level == "robust"   ? "all the config.txt settings and FFTs, the register usage, and the more accurate FP64 variants (recommended)"
       : "";
}

// Whether the GPU is probably faster with FP64 FFTs than with integer NTTs:  AMD's wave64 GPUs (Radeon VII, Instinct) and nVidia's
// x.0 compute capabilities (P100, V100 and TITAN V, A100, H100).  Only for the estimates:  -tune times both to decide.
bool likelyFp64(cl_device_id id) {
  if (!hasFP64(id)) { return false; }
  if (isAmdGpu(id)) { return getAmdWavefrontWidth(id) == 64; }
  if (isNvidiaGpu(id)) { u32 const cc = getNvidiaComputeCapability(id); return cc >= 600 && cc % 100 == 0; }
  return false;
}

// What the FFT phase of Tune::tune times
struct FftPlan {
  bool fp64, ntt, fp6431, fp32, k1k256, m61, pfa, minimal, variant0;
  u64 minExp, maxExp;
};

// About how many timings the FFT phase of Tune::tune makes:  its filters of the shapes, one variant of each FP64 shape (two where the
// 64-bit carry reaches further), the ranking of the variants of each width and height, and WMUL of each type and width.  Only about:  the
// phase skips variants by their timings.
u32 fftPhaseTimings(const FftPlan& p) {
  vector<FFTShape> const shapes = FFTShape::allShapes();
  set<string> specs;
  for (const FFTShape& shape : shapes) { specs.insert(shape.spec()); }
  set<u32> sizes;
  set<pair<int, u32>> wmulWidths;
  u32 n = 0;
  for (const FFTShape& shape : shapes) {
    enum FFT_TYPES const t = shape.fft_type;
    bool const hasFp32 = t == FFT3261 || t == FFT323161 || t == FFT3231 || t == FFT32;
    if ((t == FFT64 && !p.fp64) || (t == FFT6431 && !p.fp6431) || (t != FFT64 && t != FFT6431 && !p.ntt) || (hasFp32 && !p.fp32)) { continue; }
    if ((t == FFT61 && !p.m61) || (((shape.width == 256 && shape.height == 1024) || (shape.width == 1024 && shape.height == 256)) && !p.k1k256)) { continue; }
    FFTConfig const any{shape, 202, CARRY_AUTO};
    if (shape.isPfa() && (any.FFT_FP64 || any.FFT_FP32) && !p.pfa) { continue; }
    if (p.minimal && (t == FFT3261 || (shape.width > shape.height && specs.contains(mirrorSpec(shape))))) { continue; }
    if (!shape.isFavoredShape()) { continue; }
    if ((shape.width == 2048 || shape.height == 2048) && (shape.width == 256 || shape.height == 256 || shape.width == 512 || shape.height == 512)) { continue; }
    FFTConfig const fft{shape, any.FFT_FP64 ? 404u : 202u, any.FFT_FP64 ? CARRY_32 : CARRY_AUTO};
    if (fft.maxExp() < p.minExp || fft.maxExp() > 1.2 * p.maxExp) { continue; }
    if (!p.minimal && wmulWidths.insert({t, shape.width}).second) { n += WMUL_TIMINGS; }
    if (!any.FFT_FP64) { n += hasFp32 ? 2 : 1; continue; }
    n += t == FFT64 && FFTConfig{shape, 404, CARRY_64}.maxBpw() > fft.maxBpw() ? 2 : 1;
    for (u32 const size : {shape.width, shape.height}) { if (sizes.insert(size).second) { n += 3 + p.variant0 + (size != 2048) + (size != 256); } }
  }
  return n;
}

// The seconds the FFT phase and what follows it take:  nFft FFT timings, the register tuning of nRegEntries entries, and (variants) the
// more accurate variants of those entries.  scale:  the time of a timing in this tune over OPTION_SECS.
double fftPhaseSecs(u32 nFft, u32 nRegEntries, bool variants, bool amd, double scale) {
  double const regSecs = amd ? REG_SECS_AMD : REG_SECS_NVIDIA;
  u32 const nEntries = std::max(1u, nFft / 3);
  return scale * (nFft * FFT_SECS + nRegEntries * regSecs + (variants ? nEntries * (VARIANTS_PER_ENTRY * FFT_SECS + ENTRIES_PER_VARIANTS * regSecs / 2) : 0));
}

// Log how long the rest of a tune will take, from the time of the timings run so far
void logRemaining(u32 nFft, u32 nRegEntries, bool variants, bool amd) {
  double const scale = timingsRun >= 5 ? timingSecs / timingsRun / OPTION_SECS : 1;
  log("About %u FFT timings to go%s%s:  roughly %s more%s\n", nFft, nRegEntries ? ", then the register tuning" : "",
      variants ? " and the FP64 variants" : "", minutesText(fftPhaseSecs(nFft, nRegEntries, variants, amd, scale) / 60).c_str(),
      timingsRun >= 5 ? (", from the " + to_string(lround(timingSecs / timingsRun)) + " seconds per timing so far").c_str() : "");
}

} // namespace

double Tune::estimateMinutes(const string& level, u64 minExp, u64 maxExp, cl_device_id id) {
  bool const amd = isAmdGpu(id), nvidia = isNvidiaGpu(id);
  bool const fp64 = likelyFp64(id), ntt = !fp64;
  bool const hints = nvidia, notInplace = !nvidia;
#ifdef CUDA_BACKEND
  bool const cuda = true;
#else
  bool const cuda = false;
#endif
  bool const minimal = level == "minimal";
  // The option timings, as Tune::tune times them:  2 to choose FP64 or NTT, then each setting's values
  u32 nOptions = 0;
  if (minimal) {
    nOptions = 2 + 2 + 2 + (hints ? 2 : 0) + (notInplace ? 2 : 0) + (cuda ? 2 : 0) + (ntt ? 8 + (cuda ? 4 : 2) : 0) + 3;
  } else {
    nOptions = 2 + (hints ? 28 : 10) + (notInplace ? 4 + 9 + 9 + 5 + 2 + 2 : 0) + (cuda ? 0 : 2) + (fp64 ? 3 : 2)
             + (ntt ? 2 + 3 + 2 + 2 + 4 + 4 + (cuda ? 4 : 2) : 0) + 2 + 2 + (cuda ? 3 + 7 + (getNvidiaComputeCapability(id) >= 900 ? 2 : 0) : 0) + 6;
  }
  u32 const nFft = fftPhaseTimings({.fp64 = fp64, .ntt = ntt, .fp6431 = false, .fp32 = true, .k1k256 = false, .m61 = false, .pfa = true,
                                    .minimal = minimal, .variant0 = amd, .minExp = minExp, .maxExp = maxExp});
  bool const noRegs = minimal || level == "adequate";
  return (15 + nOptions * OPTION_SECS + fftPhaseSecs(nFft, noRegs ? 0 : nFft / 3, level == "robust" && fp64, amd, 1)) / 60;
}

float Tune::maxBpw(FFTConfig fft) {

//  float bpw = oldBpw;

  const float TARGET = 28;
  const u32 sample_size = 5;

  // Estimate how much bpw needs to change to increase/decrease Z by 1.
  // This doesn't need to be a very accurate estimate.
  // This estimate comes from analyzing a 4M FFT and a 7.5M FFT.
  // The 4M FFT needed a .015 step, the 7.5M FFT needed a .012 step.
  float bpw_step = float(.015 + (log2(fft.size()) - log2(4.0*1024*1024)) / (log2(7.5*1024*1024) - log2(4.0*1024*1024)) * (.012 - .015));

  // Pick a bpw that might be close to Z=34, it is best to err on the high side of Z=34
  float bpw1 = fft.maxBpw() - 9 * bpw_step;                                      // Old bpw gave Z=28, we want Z=34 (or more)

// The code below was used when building the maxBpw table from scratch
//  u32   non_best_width = N_VARIANT_W - 1 - variant_W(fft.variant);              // Number of notches below best-Z width variant
//  u32   non_best_middle = N_VARIANT_M - 1 - variant_M(fft.variant);             // Number of notches below best-Z middle variant
//  float bpw1 = 18.3 - 0.275 * (log2(fft.size()) - log2(256 * 13 * 1024 * 2)) - // Default max bpw from an old gpuowl version
//              9 * bpw_step -                                                    // Default above should give Z=28, we want Z=34 (or more)
//                (.08/.012 * bpw_step) * non_best_width -                        // 7.5M FFT has ~.08 bpw difference for each width variant below best variant
//                (.06 + .04 * (fft.shape.middle - 4) / 11) * non_best_middle;    // Assume .1 bpw difference MIDDLE=15 and .06 for MIDDLE=4
//Above fails for FFTs below 512K.  Perhaps we should ditch the above and read from the existing fftbpw.h data to get our starting guess.
//if (fft.size() < 512000) bpw1 = 19, bpw_step = .02;

  // Fine tune our estimate for Z=34
  float z1 = zForBpw(bpw1, fft, 1);
printf ("Guess bpw for %s is %.2f first Z34 is %.2f\n", fft.spec().c_str(), bpw1, z1);
  while (z1 < 31.0f || z1 > 37.0f) {
    float const prev_bpw1 = bpw1;
    float const prev_z1 = z1;
    bpw1 = bpw1 + (z1 - 34.0f) * bpw_step;
    z1 = zForBpw(bpw1, fft, 1);
printf ("Reguess bpw for %s is %.2f first Z34 is %.2f\n", fft.spec().c_str(), bpw1, z1);
    bpw_step = - (bpw1 - prev_bpw1) / (z1 - prev_z1);
    bpw_step = std::max(bpw_step, 0.005f);
    bpw_step = std::min(bpw_step, 0.025f);
  }

  // Get more samples for this bpw -- average in the sample we already have
  z1 = (z1 + (sample_size - 1) * zForBpw(bpw1, fft, sample_size - 1)) / sample_size;

  // Pick a bpw somewhere near Z=22 then fine tune the guess
  float bpw2 = bpw1 + (z1 - 22.0f) * bpw_step;
  float z2 = zForBpw(bpw2, fft, 1);
printf ("Guess bpw for %s is %.2f first Z22 is %.2f\n", fft.spec().c_str(), bpw2, z2);
  while (z2 < 20.0f || z2 > 25.0f) {
    float const prev_bpw2 = bpw2;
    float const prev_z2 = z2;
//    bool error_recovery = (z2 <= 0.0);
//    if (error_recovery) bpw2 -= bpw_step; else
    bpw2 = bpw2 + (z2 - 21.0f) * bpw_step;
    z2 = zForBpw(bpw2, fft, 1);
printf ("Reguess bpw for %s is %.2f first Z22 is %.2f\n", fft.spec().c_str(), bpw2, z2);
//  if (error_recovery) { if (z2 >= 20.0) break; else continue; }
    bpw_step = - (bpw2 - prev_bpw2) / (z2 - prev_z2);
    bpw_step = std::max(bpw_step, 0.005f);
    bpw_step = std::min(bpw_step, 0.025f);
  }

  // Get more samples for this bpw -- average in the sample we already have
  z2 = (z2 + (sample_size - 1) * zForBpw(bpw2, fft, sample_size - 1)) / sample_size;

  // Interpolate for the TARGET Z value
  return bpw2 + (bpw1 - bpw2) * (TARGET - z2) / (z1 - z2);
}

float Tune::zForBpw(float bpw, FFTConfig fft, u32 count) {
  u64 exponent = (count == 1) ? primes.prevPrime(u64(fft.size() * bpw)) : primes.nextPrime(u64(fft.size() * bpw));
  float total_z = 0.0f;
  for (u32 i = 0; i < count; i++, exponent = primes.nextPrime (exponent + 1)) {
    auto [ok, res, roeSq, roeMul] = Gpu::make(exponent, shared, fft, {}, false)->measureROE(true);
    float const z = float(roeSq.z());
    total_z += z;
log("Zforbpw %.2f (z %.2f) : %s\n", bpw, z, fft.spec().c_str());
    if (!ok) { log("Error at bpw %.2f (z %.2f) : %s\n", bpw, z, fft.spec().c_str()); continue; }
  }
//printf ("Out zForBpw %s %.2f avg %.2f\n", fft.spec().c_str(), bpw, total_z / count);
  return total_z / count;
}

void Tune::ztune() {
  File const ztune = File::openAppend("ztune.txt");
  ztune.printf("\n// %s\n\n", shortTimeStr().c_str());

  // Study a specific shape and variant
  if (false) {
    FFTShape const shape = FFTShape(FFT64, 512, 15, 512);
    u32 const variant = 202;
    u32 const sample_size = 5;
    FFTConfig const fft{shape, variant, CARRY_AUTO};
    for (float bpw = 18.18f; bpw < 18.305f; bpw += 0.02f) {
      float const z = zForBpw(bpw, fft, sample_size);
      log ("Avg zForBpw %s %.2f %.2f\n", fft.spec().c_str(), bpw, z);
    }
  }

  // Generate a decent-sized sample that correlates bpw and Z in a range that is close to the target Z value of 28.
  // For no particularly good reason, I strive to find the bpw for Z values near 35 and 21.
  // Over this narrow Z range, linear curve fit should work well.  The Z data is noisy, so more samples is better.

  auto configs = FFTShape::multiSpec(shared.args->fftSpec);
  for (FFTShape const shape : configs) {

    // 4K widths store data on variants 100, 101, 202, 110, 111, 212, 303, ...
    u32 bpw_variants[NUM_BPW_ENTRIES] = {000, 101, 202, 10, 111, 212, 303, 404, 505, 313, 414, 515};
    if (shape.width > 1024) bpw_variants[0] = 100, bpw_variants[3] = 110;

    // Copy the existing bpw array (in case we're replacing only some of the entries)
    array<float, NUM_BPW_ENTRIES> bpw;
    bpw = shape.bpw;

    // Not all shapes have their maximum bpw per-computed.  But one can work on a non-favored shape by specifying it on the command line.
    if (configs.size() > 1) {
      if (!shape.isFavoredShape()) { log ("Skipping %s\n", shape.spec().c_str()); continue; }
    }

    // Test specific variants needed for the maximum bpw table in fftbpw.h
    for (u32 j = 0; j < NUM_BPW_ENTRIES; ++j) {
      FFTConfig const fft{shape, bpw_variants[j], CARRY_AUTO};
      bpw[j] = maxBpw(fft);
    }
    string const s = "\""s + shape.spec() + "\"";
//    ztune.printf("{%12s, {%.3f, %.3f, %.3f, %.3f, %.3f, %.3f}},\n", s.c_str(), bpw[0], bpw[1], bpw[2], bpw[3], bpw[4], bpw[5]);
    ztune.printf("{%12s, {", s.c_str());
    for (u32 j = 0; j < NUM_BPW_ENTRIES; ++j) ztune.printf("%s%.3f", j ? ", " : "", bpw[j]);
    ztune.printf("}},\n");
  }
}

void Tune::carryTune() {
  File const fo = File::openAppend("carrytune.txt");
  fo.printf("\n// %s\n\n", shortTimeStr().c_str());
  u32 prevSize = 0;
  for (FFTShape const shape : FFTShape::multiSpec(shared.args->fftSpec)) {
    FFTConfig const fft{shape, DEFAULT_VARIANT, CARRY_AUTO};
    if (prevSize == fft.size()) { continue; }
    prevSize = fft.size();

    // Measure the plain carryFused (STATS bit 0) and its MUL3 version (STATS bit 1), each at its own 32-bit carry limit
    for (bool const mul3 : {false, true}) {
      shared.args->flags["STATS"] = mul3 ? "2" : "1";
      vector<float> zv;
      double m = 0;
      const float mid = fft.shape.narrowCarryBPW(mul3);
      for (float const bpw : {mid - 0.05f, mid + 0.05f}) {
        u64 const exponent = primes.nearestPrime(u64(fft.size() * bpw));
        auto [ok, carry] = Gpu::make(exponent, shared, fft, {}, false)->measureCarry(mul3);
        m = carry.max;
        if (!ok) { log("Error %s at %f\n", fft.spec().c_str(), bpw); }
        zv.push_back(float(carry.z()));
      }

      float const avg = (zv[0] + zv[1]) / 2;
      u64 const exponent = u64(mid * fft.size());
      double const pErr100 = -expm1(-exp(-avg) * exponent * 100);
      log("%14s%s %.3f : %.3f (%.3f %.3f) %f %.0f%%\n", fft.spec().c_str(), mul3 ? " MUL3" : "", mid, avg, zv[0], zv[1], m, pErr100 * 100);
      fo.printf("%f %f%s\n", log2(fft.size()), avg, mul3 ? " MUL3" : "");
    }
  }
}

// config.txt as it was when -tune began timing the options, while it times them
static optional<string> configBeforeOptions;

// -tune level=minimal:  the settings it does not time, set to the values expected to be best for this GPU (see Tune::tune).  Written
// to config.txt in their own group, so that a later full -tune can tell them from timed ones.
static vector<pair<string,int>> untimedConfigKeyVals;

static void writeUntimed(File& config, const char* indent) {
  if (untimedConfigKeyVals.empty()) { return; }
  config.write("\n# Not timed (a Minimal tune):  the values expected to be best for this GPU.  LOADS and STORES:  only their FFT data"
               "\n# digit was timed.  A full -tune times them all.");
  for (u32 i = 0; i < untimedConfigKeyVals.size(); ++i) {
    config.write(i == 0 ? indent : ",");
    config.printf("%s=%u", untimedConfigKeyVals[i].first.c_str(), untimedConfigKeyVals[i].second);
  }
  config.write("\n");
}

// Rewrite config.txt as it was before the option timings plus the settings chosen so far, so that a -tune that is stopped (or crashes, or
// hangs and is killed) before the end of the timings keeps them.  The end of the timings writes config.txt again with all the settings.
static void savePartialConfig(const vector<pair<string,int>> &newConfigKeyVals, const vector<pair<string,int>> &suggestedConfigKeyVals) {
  if (!configBeforeOptions) return;
  CycleFile config{"config.txt"};
  if (!configBeforeOptions->empty()) { config->write(*configBeforeOptions); }   // File::write of 0 bytes is a WriteError
  config->write("\n# Settings chosen so far by a -tune run that had not finished timing the options when this was written.");
  for (u32 i = 0; i < newConfigKeyVals.size(); ++i) {
    config->write(i == 0 ? "\n   -use " : ",");
    config->printf("%s=%u", newConfigKeyVals[i].first.c_str(), newConfigKeyVals[i].second);
  }
  for (u32 i = 0; i < suggestedConfigKeyVals.size(); ++i) {
    config->write(i == 0 ? "\n# Slightly faster, to be timed over a longer duration:\n#  -use " : ",");
    config->printf("%s=%u", suggestedConfigKeyVals[i].first.c_str(), suggestedConfigKeyVals[i].second);
  }
  config->write("\n");
  writeUntimed(*config, "\n   -use ");
}

// Add better -use settings to list of changes to be made to config.txt.  A current_cost below 0 is a current setting that was not timed
// (a Minimal tune times fewer values):  the best one timed is then a new setting.
static void configsUpdate(double current_cost, double best_cost, double threshold, const char *key, u32 value, vector<pair<string,int>> &newConfigKeyVals, vector<pair<string,int>> &suggestedConfigKeyVals) {
  if (best_cost == current_cost) return;
  if (!std::isfinite(best_cost)) return;     // every setting failed its check (Gpu::timePRP returned infinity)
  if (current_cost < 0) {
    newConfigKeyVals.emplace_back(key, value);
    savePartialConfig(newConfigKeyVals, suggestedConfigKeyVals);
    return;
  }
  // If best cost is better than current cost by a substantial margin (the threshold) then add the key value pair to suggestedConfigKeyVals
  if (best_cost < (1.0 - threshold) * current_cost)
    newConfigKeyVals.emplace_back(key, value);
  // Otherwise, add the key value pair to newConfigKeyVals
  else
    suggestedConfigKeyVals.emplace_back(key, value);
  savePartialConfig(newConfigKeyVals, suggestedConfigKeyVals);
}

// Times one -use option setting.  With -tune workers=N, N identical timing runs share the GPU concurrently (as with -workers N)
// and the result is the time per iteration of their combined throughput, so options are chosen for a multi-worker setup.
// The FFT runs with the WMUL found for its type and width (config, if given, overrides it).
// clock:  time the option by one kernel (see KernelClock).  The result is the time of the kernel plus the same rest of the iteration for all
// of the option's values.  With several workers the others' kernels would be in the kernel's time, so it is the whole iteration.
double Tune::timeOption(u64 exponent, FFTConfig fft, int quick, u32* usedWmul, KernelClock* clock, const vector<KeyVal>& config,
                        const vector<KeyVal>& uses) {
  vector<KeyVal> const conf = config.empty() ? knownWmul(fft) : config;
  if (workers == 1 && clock) {
    KernelTimes kernels;
    double const cost = timeConfig(exponent, shared, fft, conf, quick, usedWmul, uses, &kernels);
    double const us = kernelUs(kernels, {clock->key.c_str()});
    if (!std::isfinite(cost) || us <= 0) { return cost; }
    if (clock->rest < 0) { clock->rest = cost - us; }
    return clock->rest + us;
  }
  if (workers == 1) { return timeConfig(exponent, shared, fft, conf, quick, usedWmul, uses); }

  // Same error handling as timeConfig: a worker that can't be built or run makes the option a failure
  if (Signal::stopRequested()) { throw "stop requested"; }
  try {
    vector<unique_ptr<Gpu>> gpus;
    for (int i = 0; i < workers; ++i) { gpus.push_back(Gpu::make(exponent, shared, fft, conf, false, uses)); }
    // The workers are identical, so they all lowered an unusable WMUL the same way
    if (usedWmul) { *usedWmul = gpus.front()->effectiveWmul(); }
    LogLink const link = logLink();
    std::latch start{workers};
    vector<future<double>> costs;
    for (auto& gpu : gpus) {
      costs.push_back(async(launch::async, [&link, &start, gpu = gpu.get(), quick] {
        LogLinkScope const logScope{link};
        start.arrive_and_wait();
        return gpu->timePRP(quick);
      }));
    }
    double worst = 0, rate = 0;
    for (auto& cost : costs) {
      double const c = cost.get();
      worst = std::max(worst, c);
      rate += 1 / c;
    }
    anyCandidateRan = true;
    // timePRP marks a failed check with infinity; don't let the other workers' rates hide it
    return std::isinf(worst) ? worst : 1 / rate;
  } catch (const std::exception& e) {
    log("%s failed: %s\n", fft.spec().c_str(), e.what());
  } catch (const string& mes) {
    log("%s failed: %s\n", fft.spec().c_str(), mes.c_str());
  }
  checkGpuCanRun(exponent, shared, fft, true);
  return numeric_limits<double>::infinity();
}

vector<u32> Tune::variantsOf(const FFTShape& shape, bool height) const {
  bool const radix8 = shared.args->radix8At256(height);
  vector<u32> ret;
  for (u32 v = 0; v < (height ? N_VARIANT_H : N_VARIANT_W); ++v) {
    if (v == 0 && (!variant0 || !(height ? shape.hasVariant0H(radix8) : shape.hasVariant0W(radix8)))) { continue; }
    // Not implemented for every size:  without it the FFT would run as variant 1 (2) or 4 (5), which is timed anyway
    if (v == 2 && !(height ? shape.hasVariant2H(radix8) : shape.hasVariant2W(radix8))) { continue; }
    if (v == 5 && !(height ? shape.hasVariant5H(radix8) : shape.hasVariant5W(radix8))) { continue; }
    ret.push_back(v);
  }
  return ret;
}

vector<u32> Tune::usefulVariants(const FFTShape& shape, bool height) const {
  map<u32, double> const& times = height ? heightTimes.at(shape.height) : widthTimes.at(shape.width);
  auto const bpw = [&](u32 v) { return FFTConfig{shape, height ? variant_WMH(3, 0, v) : variant_WMH(v, 0, 3), CARRY_64}.maxBpw(); };
  vector<u32> ret;
  for (const auto& [v, us] : times) {
    // The times are from another middle, where the order of two variants within 1% may be different
    bool const beaten = !std::isfinite(us) || std::ranges::any_of(times, [&, v = v, us = us](const auto& t) {
      return t.first != v && t.second * 1.01 < us && bpw(t.first) >= bpw(v); });
    if (!beaten) { ret.push_back(v); }
  }
  return ret.empty() ? vector{fastestOf(times)} : ret;
}

// The width variant only changes carryFused (of the kernels that run in every iteration) and the height variant only tailSquare.  So one
// timing of the kernels ranks a width and a height variant, and the time of any combination follows from the times of the two kernels:  on a
// TITAN V, 512:9:512 and 512:16:512, within 0.1% of its own timing.
void Tune::rankOn(const FFTShape& test, int quick) {
  bool const needW = !widthTimes.contains(test.width), needH = !heightTimes.contains(test.height);
  vector<u32> const ws = needW ? variantsOf(test, false) : vector{fastestOf(widthTimes.at(test.width))};
  vector<u32> const hs = needH ? variantsOf(test, true) : vector{fastestOf(heightTimes.at(test.height))};
  // WMUL first, on the variant that is the fastest for another width:  with the wrong one the ranking can be far off (Radeon Pro VII, width
  // 1K, WMUL=2:  carryFused took 525 us with variant 3 and 627 with variant 4, which are as fast as each other with WMUL=1)
  u32 wmul = 0;
  if (needW) {
    u32 w = widthTimes.empty() ? 4 : fastestOf(widthTimes.begin()->second);
    if (std::ranges::find(ws, w) == ws.end()) { w = 4; }          // not implemented for this width
    wmul = test.width >= 4096 ? 1 : bestWmul(FFTConfig{test, variant_WMH(w, 0, hs.front()), CARRY_32}, quick);
  }
  u64 const exponent = primes.prevPrime(commonExp(test));
  map<u32, double> wUs, hUs;
  auto const time = [&](u32 w, u32 h) {
    FFTConfig const fft{test, variant_WMH(w, 0, h), CARRY_32};
    KernelTimes kernels;
    double const cost = timeConfig(exponent, shared, fft, knownWmul(fft), quickFor(exponent, quick), nullptr, {}, &kernels);
    if (!std::isfinite(cost)) { return false; }
    // Without the times of the kernels (carryFused does not run), the whole iteration's
    double const cf = kernelUs(kernels, {"REGCF"}), ts = kernelUs(kernels, {"REGTS"});
    auto const record = [](map<u32, double>& times, u32 v, double us) { times[v] = times.contains(v) ? std::min(times[v], us) : us; };
    record(wUs, w, cf > 0 ? cf : cost);
    record(hUs, h, ts > 0 ? ts : cost);
    log("Variants of %12s: carryFused %6.1f us, tailSquare %6.1f us\n", fft.spec().c_str(), cf, ts);
    return true;
  };
  for (size_t i = 0; i < std::max(ws.size(), hs.size()); ++i) {
    u32 const w = ws[std::min(i, ws.size() - 1)], h = hs[std::min(i, hs.size() - 1)];
    // One of the two may be what fails
    if (!time(w, h) && needW && needH) { time(w, 1); time(1, h); }
  }
  for (u32 w : ws) { if (!wUs.contains(w)) { wUs[w] = numeric_limits<double>::infinity(); } }
  for (u32 h : hs) { if (!hUs.contains(h)) { hUs[h] = numeric_limits<double>::infinity(); } }
  if (needW) { widthTimes[test.width] = wUs; }
  if (needH) { heightTimes[test.height] = hUs; }

  // The times are in the lines above.  The variant is as in an FFT spec, width and height, or the one digit where only one was ranked.
  string const w = to_string(test.width), h = to_string(test.height);
  string const size = !needH ? "Width=" + w : !needW ? "Height=" + h : test.width == test.height ? "Width/Height=" + w : "Width=" + w + ", Height=" + h;
  string const variant = !needH ? to_string(fastestOf(wUs)) : !needW ? to_string(fastestOf(hUs)) : to_string(fastestOf(wUs)) + "0" + to_string(fastestOf(hUs));
  log("Fastest %s is %svariant %s\n", size.c_str(), needW ? ("WMUL=" + to_string(wmul) + ", ").c_str() : "", variant.c_str());
}

void Tune::rankVariants(const FFTShape& shape, int quick) {
  // A shape with the same width and height ranks both in the same timings, and most sizes are used for both.  2K and 4K are used by few
  // (large) shapes:  the shape itself will do.
  auto const testFor = [&](u32 size) {
    return size == shape.width && size == shape.height ? FFTShape(FFT64, size, shape.middle, size)
         : size <= 1024                                ? FFTShape(FFT64, size, size == 1024 ? 8 : 12, size)
                                                       : FFTShape(FFT64, shape.width, shape.middle, shape.height);
  };
  if (!widthTimes.contains(shape.width) && shape.width <= 1024) { rankOn(testFor(shape.width), quick); }
  if (!heightTimes.contains(shape.height)) { rankOn(testFor(shape.height), quick); }
  if (!widthTimes.contains(shape.width)) { rankOn(testFor(shape.width), quick); }
}

u32 Tune::fastestVariant(const FFTShape& shape, int quick) {
  rankVariants(shape, quick);
  return variant_WMH(fastestOf(widthTimes.at(shape.width)), 0, fastestOf(heightTimes.at(shape.height)));
}

u32 Tune::bestWmul(FFTConfig fft, int quick, const vector<KeyVal>& uses) {
  Args const& args = *shared.args;
  u32 const without = args.value("WMUL", 2);
  int const type = fft.shape.fft_type;
  pair<int, u32> const key{type, fft.shape.width};
  if (args.usedOnCommandLine("WMUL") || fft.shape.width >= 4096) { return without; }     // width 4K always runs with 1
  if (auto it = wmuls.find(key); it != wmuls.end()) { return it->second; }
  if (oneWmulPerType) { if (auto it = wmuls.lower_bound({type, 0}); it != wmuls.end() && it->first.first == type) { return it->second; } }

  u64 const exponent = timingExp(primes, fft);
  KernelClock clock{"REGCF"};
  map<u32, double> costs;           // by the WMUL that ran:  one the FFT or device cannot use is changed (see clDefines)
  map<u32, u32> ranAs;              // the WMUL that ran for each one asked for
  auto const time = [&](u32 wmul) {
    if (costs.contains(wmul)) { return; }
    u32 used = wmul;
    // The register limits in uses were for another WMUL
    double const cost = timeOption(exponent, fft, quickFor(exponent, quick), &used, &clock, {{"WMUL", to_string(wmul)}, {"NOREG", "1"}}, uses);
    ranAs[wmul] = used;
    costs.try_emplace(used, cost);
  };
  // All of them:  4 being faster than 2 does not rule out 1 (Radeon VII, 256:12:256, carryFused:  61 us with 1, 67 with 2, 66 with 4)
  time(2);
  if (fft.shape.width < 1024) { time(4); }
  time(1);
  u32 best = fastestOf(costs);
  if (!std::isfinite(costs.at(best))) { return without; }
  // Where the setting there already is runs as the best one, tune.txt needs none
  if (auto const it = ranAs.find(without); it != ranAs.end() && it->second == best) { best = without; }
  wmuls[key] = best;
  // The kernel's own time.  The whole iteration was profiled, without MULTI_Q and graphs, so its time is not like those of the other settings.
  bool const kernelOnly = clock.rest >= 0;
  string text;
  for (const auto& [wmul, cost] : costs) {
    char buf[48];
    snprintf(buf, sizeof(buf), "%s%u: %.1f", text.empty() ? "" : ", ", wmul, kernelOnly ? cost - clock.rest : cost);
    text += buf;
  }
  log("WMUL for FFT type %d, width %u (%s):  %s %s.  Best is %u\n", type, fft.shape.width, fft.spec().c_str(), text.c_str(),
      kernelOnly ? "us for carryFused alone" : "us/iter", best);
  return best;
}

vector<KeyVal> Tune::wmulUses(FFTConfig fft, int quick) {
  u32 const wmul = bestWmul(fft, quick);
  return wmul == u32(shared.args->value("WMUL", 2)) ? vector<KeyVal>{} : vector<KeyVal>{{"WMUL", to_string(wmul)}};
}

vector<KeyVal> Tune::knownWmul(const FFTConfig& fft) const {
  if (shared.args->usedOnCommandLine("WMUL")) { return {}; }
  auto it = wmuls.find({fft.shape.fft_type, fft.shape.width});
  if (it == wmuls.end()) { it = std::ranges::find_if(wmuls, [&](const auto& w) { return w.first.first == int(fft.shape.fft_type); }); }
  if (it == wmuls.end()) {
    auto const isFp64 = [](int type) { return type == FFT64 || type == FFT6431; };
    it = std::ranges::find_if(wmuls, [&](const auto& w) { return isFp64(w.first.first) == isFp64(fft.shape.fft_type); });
  }
  return it == wmuls.end() ? vector<KeyVal>{} : vector<KeyVal>{{"WMUL", to_string(it->second)}};
}

void Tune::tune() {
  Timer const tuneTimer;
  Args *args = shared.args;
  vector<FFTShape> shapes = FFTShape::multiSpec(args->fftSpec);

  // There are some options and variants that are different based on GPU manufacturer
  bool const AMDGPU = isAmdGpu(shared.context->deviceId());
  bool const NVIDIAGPU = isNvidiaGpu(shared.context->deviceId());
  int const NO_ASM = args->value("NO_ASM", 0);
  // FP64 variant zero (BCAST) needs either an AMD GPU whose OpenCL compiler has the amdgcn builtins, or an nVidia GPU
  // new enough for shfl.sync (sm_30+; Gpu::make otherwise runs it as variant one).  Have NO_ASM bypass variant zero.
  bool const hasVariant0 = !NO_ASM
    && ((AMDGPU && hasAmdBcastBuiltins(shared.context->get(), shared.context->deviceId()))
        || (NVIDIAGPU && getNvidiaComputeCapability(shared.context->deviceId()) >= 300));

  bool tune_config = true;
  bool regs_only = false;
  retune = Args::retuneKeys("short").value();   // -tune adds FFTs with the short retune, -tune regs=<val> chooses
  bool variants_only = false;
  optional<bool> variants;                      // -tune variants=0|1:  time the other FP64 variants of the shapes that earn an entry
  int time_variant0 = AMDGPU;                   // On nVidia variant 0 was never the fastest (TITAN V)
  double fine_pct = 0;                          // -tune fine: FFTs within this percent of earning a tune.txt entry get their register limits tuned
  bool time_FFTs = false;
  bool time_NTTs = false;
  u32 time_FP32 = 1;                            // FFTs with an FP32 part, an optional group (fp32=0 is the old nofp32)
  u32 time_FFT6431 = 0;                         // FP64+M31 FFTs, an optional group like the ones below
  // Optional groups of FFTs: 0 = don't time them, 1 = time them, 2 = time only the groups set to 2.  A bare name means 1.
  u32 time_1K_256 = 0;                          // 1K:256 and 256:1K shapes (512:512 is almost always better)
  u32 time_M61 = 0;                             // Type 3, M61-only NTTs
  u32 time_PFA = 1;                             // Hybrid FFT/NTTs (an FP32 or FP64 part) with a non-power-of-two middle.  Timed by default.
  bool time_inplace_only = NVIDIAGPU;           // Default is nVidia is better off with INPLACE=1, AMD GPUs need to time extra options used when INPLACE=0
  int quick = 7;                                // Run config from slowest (quick=1) to fastest (quick=10)
  u64 min_exponent = 75000000;
  u64 max_exponent = 350000000;
  if (!args->fftSpec.empty()) { min_exponent = 0; max_exponent = 1000000000000ull; }
  bool range_given = false;                     // minexp= or maxexp= was given
  u32 warmup_secs = 15;                         // Seconds the GPU runs before the first timing (warmup=)
  // -tune level=minimal|adequate|robust (what -setup runs):  minimal times the config.txt settings that matter most and sets the others
  // to their expected best values (untimedConfigKeyVals), times one FFT family without type 2 or the mirrored shapes, and does not tune
  // the register usage.  adequate is -tune without the register tuning and the FP64 variants; robust is -tune.
  string level;
  bool full = false;                            // -tune full:  without the shortcuts

  // Parse input args
  for (const string& s : split(args->tune, ',')) {
    if (s.empty()) continue;
    if (s == "noconfig") tune_config = false;
    if (s == "regs") regs_only = true;
    if (s == "variants") variants_only = true;
    if (s == "variants=0") variants = false;
    if (s == "variants=1") variants = true;
    if (s == "variant0=0") time_variant0 = 0;
    if (s == "variant0=1") time_variant0 = 1;
    if (s == "sharedregs=0") shareRegs = false;
    if (s == "full") full = true;
    if (s == "fine") fine_pct = 2;
    if (s == "fp64") time_FFTs = true;
    if (s == "ntt") time_NTTs = true;
    if (s == "fp6431") time_FFT6431 = 1;         // It is rare to have a GPU good at both FP64 and integer ops.  TitanV is one.  Allow tuning FFT6431.
    if (s == "nofp32") time_FP32 = 0;            // Workaround bug in some openCL compilers that cannot compile our FP32 openCL code.  Same as fp32=0.
    if (s == "fp32") time_FP32 = 1;
    if (s == "inplace") time_inplace_only = true;
    if (s == "1k256") time_1K_256 = 1;
    if (s == "m61") time_M61 = 1;
    if (s == "pfa") time_PFA = 1;
    auto keyVal = split(s, '=');
    if (keyVal.size() == 2) {
      if (keyVal.front() == "quick") quick = stoi(keyVal.back());
      if (keyVal.front() == "warmup") warmup_secs = stoi(keyVal.back());
      // Args checked these up front (checkTuneOptions)
      if (keyVal.front() == "minexp") { min_exponent = Args::parseExponent(keyVal.back()).value(); range_given = true; }
      if (keyVal.front() == "maxexp") { max_exponent = Args::parseExponent(keyVal.back()).value(); range_given = true; }
      if (keyVal.front() == "exp") {
        auto const range = split(keyVal.back(), '-');
        min_exponent = Args::parseExponent(range.front()).value();
        max_exponent = Args::parseExponent(range.back()).value();
        range_given = true;
      }
      if (keyVal.front() == "1k256") time_1K_256 = stoi(keyVal.back());
      if (keyVal.front() == "m61") time_M61 = stoi(keyVal.back());
      if (keyVal.front() == "pfa") time_PFA = stoi(keyVal.back());
      if (keyVal.front() == "fp6431") time_FFT6431 = stoi(keyVal.back());
      if (keyVal.front() == "fp32") time_FP32 = stoi(keyVal.back());
      if (keyVal.front() == "fine") fine_pct = stod(keyVal.back());
      if (keyVal.front() == "regs") { regs_only = true; retune = Args::retuneKeys(keyVal.back()).value(); }
      if (keyVal.front() == "workers") workers = std::clamp(stoi(keyVal.back()), 1, 4);
      if (keyVal.front() == "level") level = keyVal.back();
    }
  }
  bool const minimal = level == "minimal";
  bool const noRegs = minimal || level == "adequate";
  bool const time_variants = fine_pct == 0 && variants.value_or(level.empty() || level == "robust");
  variant0 = hasVariant0 && time_variant0;
  oneWmulPerType = minimal;
  untimedConfigKeyVals.clear();
  if (!level.empty()) { log("Tune level %s:  %s\n", level.c_str(), tuneLevelText(level)); }
  quick = std::max(quick, 1);
  quick = std::min(quick, 10);
  inplaceOnly = time_inplace_only;
  fast = !full && fine_pct == 0;
  if (full) { log("Full tune:  every setting is timed for every FFT, and every timing is checked for errors\n"); }

  // A GPU slows down for minutes as it heats up (clock boost, then the fan and the power limit catch up), and every option is timed
  // once, one after the other:  timed cold, the first options look faster than the later ones.  So run the GPU until it is hot.
  if (warmup_secs > 0) {
    bool const useSpec = !shapes.empty() && (hasFP64(shared.context->deviceId()) || !FFTConfig{shapes[0], 202, CARRY_AUTO}.FFT_FP64);
    FFTConfig const fft{useSpec ? shapes[0] : FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO};
    u64 const exponent = primes.prevPrime(fft.maxExp());
    log("Warming up the GPU for %u seconds before timing (-tune warmup=<secs> to change, warmup=0 to skip)\n", warmup_secs);
    Timer timer;
    while (timer.at() < warmup_secs) { timeConfig(exponent, shared, fft, {}, quick); }
  }

  // Only retune the settings of the existing tune.txt entries -- those of the -fft shapes, if given, and those used for the
  // exponents between minexp and maxexp, if either is given
  if (regs_only) {
    CheckTimings const checks{!fast};
    regTune(quick, args->fftSpec.empty() ? vector<FFTShape>{} : shapes, nullptr,
            range_given ? min_exponent : 0, range_given ? max_exponent : UINT64_MAX / 2);
    return;
  }


  // -tune fine looks for FFTs that earn a tune.txt entry once their register limits are tuned.  The config.txt settings are left alone.
  if (fine_pct > 0) {
    tune_config = false;
    if (!canTuneRegs()) {
      log("-tune fine: register limits are only tuned in the CUDA build and on AMD.  Timing FFTs as -tune does.\n");
      fine_pct = 0;
    }
  }

  // Giving only one of minexp=/maxexp= leaves the other at its default (75M/350M), so e.g. "-tune maxexp=50000000"
  // alone leaves min_exponent at 75M above it.  The FFT-selection loop below (fft.maxExp() < min_exponent /
  // fft.maxExp() > 1.25*max_exponent) would then silently time nothing useful instead of the small-exponent FFTs the
  // user asked for.  Fail loudly instead of leaving the user staring at an empty tune.txt.
  if (min_exponent > max_exponent) {
    log("-tune: minexp=%" PRIu64 " is greater than maxexp=%" PRIu64 "; give both minexp= and maxexp= to tune a "
        "narrow range, e.g. -tune exp=10M-20M for a small exponent such as PRP-CF at 18M\n",
        min_exponent, max_exponent);
    throw "-tune minexp/maxexp range";
  }

  // Only add the more accurate variants of the existing tune.txt entries -- those of the -fft shapes, if given, and for the exponents
  // between minexp and maxexp if either is given (otherwise all of tune.txt).
  if (variants_only) {
    CheckTimings const checks{!fast};
    set<string> const added = variantTune(quick, args->fftSpec.empty() ? vector<FFTShape>{} : shapes,
                                          range_given ? min_exponent : 0, range_given ? max_exponent : UINT64_MAX / 2);
    // The variants were timed with the compiler's default registers, as -tune does.  Now tune the registers of those that earned an entry.
    if (!added.empty()) { regTune(quick, {}, &added); }
    return;
  }

  // Devices without FP64 (e.g. Mesa rusticl on AMD) can only run the FFT types that have no FP64 data
  if (!hasFP64(shared.context->deviceId())) {
    log("This device does not support FP64.  Only FFT types without FP64 data will be tuned.\n");
    std::erase_if(shapes, [](const FFTShape& sh) { return FFTConfig{sh, 202, CARRY_AUTO}.FFT_FP64; });
    if (shapes.empty()) { log("No FFT without FP64 in '%s'\n", args->fftSpec.c_str()); throw "No FFT"; }
    time_FFTs = false;
    time_FFT6431 = 0;
    time_NTTs = true;
  }

  // A group set to 2 asks to time only those FFTs, e.g. fp6431=2 to add FFT6431 to a tune.txt made with -tune fp64.  The config.txt
  // settings are left as they are.
  bool const onlyGroups = time_1K_256 == 2 || time_M61 == 2 || time_PFA == 2 || time_FFT6431 == 2 || time_FP32 == 2;
  // A group set to 2 must not be left out by the FFT types timed: the FFTs with an FP32 part are NTT hybrids, and the PFA hybrids
  // are FP32 (NTT) or FP64+M31 FFTs
  if (time_FP32 == 2 || time_PFA == 2) { time_NTTs = true; }
  if (time_PFA == 2 && !time_FFT6431 && hasFP64(shared.context->deviceId())) { time_FFT6431 = 1; }
  if (onlyGroups && tune_config) {
    log("Only timing the FFTs of the groups set to 2.  The config.txt settings are not tuned.\n");
    tune_config = false;
  }

  // Look for best settings of various options.  Append best settings to config.txt.
  if (tune_config) {
    if (workers > 1) { log("Timing each option with %d concurrent workers.  Times are microseconds per iteration of their combined throughput.\n", workers); }
    vector<pair<string,int>> newConfigKeyVals;
    vector<pair<string,int>> suggestedConfigKeyVals;

    // Select/init the default FFTshape(s) and FFTConfig(s) for optimal -use options testing
    FFTShape defaultFFTShape, defaultNTTShape, *defaultShape;

    // If user gave us an fft-spec, use that to time options
    if (!args->fftSpec.empty()) {
      defaultShape = shapes.data();
      if (shapes[0].fft_type == FFT64) {
        defaultFFTShape = shapes[0];
        time_FFTs = true;
      } else {
        defaultNTTShape = shapes[0];
        time_NTTs = true;
      }
    }
    // If user specified FP64-timings, time a wavefront exponent using an 7.5M FFT
    // If user specified NTT-timings, time a wavefront exponent using a 3.5M M31+M61 NTT (PFA 7, so the PFA kernels are tuned too)
    else if (time_FFTs || time_NTTs) {
      if (time_FFTs) {
        defaultFFTShape = FFTShape(FFT64, 512, 15, 512);
        defaultShape = &defaultFFTShape;
      }
      if (time_NTTs) {
        defaultNTTShape = FFTShape(FFT3161, 512, 7, 512);
        defaultShape = &defaultNTTShape;
      }
    }
    // No user specifications.  Time an FP64 FFT and a GF31*GF61 NTT to see if the GPU is more suited for FP64 work or NTT work.
    else {
      log("Checking whether this GPU is better suited for double-precision FFTs or integer NTTs.\n");
      defaultFFTShape = FFTShape(FFT64, 512, 16, 512);
      defaultNTTShape = FFTShape(FFT3161, 512, 7, 512);
      FFTConfig fft{defaultFFTShape, 404, CARRY_32};         // 404:  within 1% of the fastest on a TITAN V and a Radeon Pro VII, 3% on a Radeon VII
      FFTConfig ntt{defaultNTTShape, 202, CARRY_AUTO};
      u64 probe_exponent = 141000001;
      // An exponent range without 141M (e.g. exp=10M-20M) is decided in the middle of the range, with the smallest FP64 FFT and
      // M31*M61 NTT that handle it:  smaller FFTs fit in the caches differently and are more bound by kernel launches.
      if (range_given && (probe_exponent < min_exponent || probe_exponent > max_exponent)) {
        probe_exponent = primes.prevPrime(min_exponent / 2 + max_exponent / 2);
        vector<FFTShape> sizes = FFTShape::allShapes();
        std::ranges::stable_sort(sizes, [](const FFTShape& a, const FFTShape& b) { return a.size() < b.size(); });
        auto const smallest = [&](enum FFT_TYPES type, u32 variant, FFTConfig current) {
          for (const FFTShape& shape : sizes) {
            FFTConfig const c{shape, variant, CARRY_AUTO};
            if (shape.fft_type == type && shape.isFavoredShape() && c.maxExp() >= probe_exponent) { return c; }
          }
          return current;
        };
        fft = smallest(FFT64, 404, fft);
        ntt = smallest(FFT3161, 202, ntt);
        log("Timing them at %" PRIu64 ", the middle of the exponent range\n", probe_exponent);
      }
      double const fp64_time = timeOption(probe_exponent, fft, quick);
      log("Time for FP64 FFT %12s is %6.1f\n", fft.spec().c_str(), fp64_time);
      double const ntt_time = timeOption(probe_exponent, ntt, quick);
      log("Time for M31*M61 NTT %12s is %6.1f\n", ntt.spec().c_str(), ntt_time);
      if (fp64_time < ntt_time) {
        defaultShape = &defaultFFTShape;
        time_FFTs = true;
        if (fp64_time < 0.80 * ntt_time) {
          log("FP64 FFTs are significantly faster than integer NTTs.  No NTT tuning will be performed.\n");
        } else {
          log("FP64 FFTs are not significantly faster than integer NTTs.  NTT tuning will be performed.\n");
          time_NTTs = true;
        }
      } else {
        defaultShape = &defaultNTTShape;
        time_NTTs = true;
        if (fp64_time > 1.20 * ntt_time) {
          log("FP64 FFTs are significantly slower than integer NTTs.  No FP64 tuning will be performed.\n");
        } else {
          log("FP64 FFTs are not significantly slower than integer NTTs.  FP64 tuning will be performed.\n");
          time_FFTs = true;
        }
      }
      if (minimal && time_FFTs && time_NTTs) {
        bool const fp64 = defaultShape == &defaultFFTShape;
        log("A Minimal tune times only the faster family, the %s.\n", fp64 ? "FP64 FFTs" : "integer NTTs");
        (fp64 ? time_NTTs : time_FFTs) = false;
      }
    }

    // Without -fft, an exponent range without 141M (e.g. minexp=330M,maxexp=336M) has its options timed on the FFTs that handle its
    // middle, as the probe above chose them:  the smallest favored shape of each type, not the 141M wavefront shapes.
    u64 const range_exponent = args->fftSpec.empty() && range_given && (141000001 < min_exponent || 141000001 > max_exponent)
                               ? primes.prevPrime(min_exponent / 2 + max_exponent / 2) : 0;
    auto const rangeShape = [&](enum FFT_TYPES type, u32 variant, FFTShape fallback) {
      if (range_exponent == 0) { return fallback; }
      vector<FFTShape> sizes = FFTShape::allShapes();
      std::ranges::stable_sort(sizes, [](const FFTShape& a, const FFTShape& b) { return a.size() < b.size(); });
      for (const FFTShape& shape : sizes) {
        if (shape.fft_type == type && shape.isFavoredShape() && FFTConfig{shape, variant, CARRY_AUTO}.maxExp() >= range_exponent) { return shape; }
      }
      return fallback;
    };
    if (time_FFTs) { defaultFFTShape = rangeShape(FFT64, 101, defaultFFTShape); }
    if (time_NTTs) { defaultNTTShape = rangeShape(FFT3161, 202, defaultNTTShape); }

    log("\n");
    log("Beginning timing of various options.  These settings will be appended to config.txt.\n");
    log("Please read config.txt after -tune completes.\n");
    log("\n");

    // Each option is timed on the FFT type that is the most sensitive to it.  For those that all types have that is an NTT, if NTTs are
    // tuned:  on a TITAN V an FP64 FFT ran at nearly the same speed with all the LOADS and GRAPH_BATCH values tried, so timing them on it chose
    // at random, and what it chose cost M31+M61 NTTs 5% and 2%.  WMUL, where they disagree (4 for NTTs, 2 for FP64), goes on the lines of tune.txt.
    if (args->fftSpec.empty()) {
      defaultShape = time_NTTs ? &defaultNTTShape : &defaultFFTShape;
    } else {
      defaultShape = shapes[0].fft_type == FFT64 ? &defaultFFTShape : &defaultNTTShape;
    }
    // FP64 variant 404 is close to the fastest on every GPU tried.  The fastest is found after the options that all types have:  those change
    // which one it is (on a Radeon Pro VII they made tailSquare 12% faster, and height variant 4 faster than 3).
    u32 const variant = defaultShape == &defaultFFTShape ? 404 : 202;
    log("Timing the options on %s%s\n", FFTConfig{*defaultShape, variant, CARRY_AUTO}.spec().c_str(),
        time_FFTs && defaultShape == &defaultNTTShape ? (", then the FP64 options on " + defaultFFTShape.spec()).c_str() : "");
    if (File f = File::openRead("config.txt")) { configBeforeOptions = f.readAll(); } else { configBeforeOptions = ""; }

    // Find best MULTI_Q setting (FFTs with more than one number type), first:  it changes what the kernels leave in the L2 cache, the launch
    // overhead (GRAPH_BATCH only made a difference with MULTI_Q=1 on a TITAN V) and how much of a kernel's time another one hides.  In the CUDA
    // build with L2PERSIST, on a GPU with persisting L2:  they interact.  retuneEntry finds the best for each tune.txt entry, as it depends on
    // the FFT's size, but without this one the FFTs would be compared without it.
    {
      auto const types = [](const FFTConfig& c) { return int(c.FFT_FP64) + int(c.FFT_FP32) + int(c.NTT_GF31) + int(c.NTT_GF61); };
      FFTConfig fft{*defaultShape, 202, CARRY_AUTO};
      if (types(fft) < 2 && time_FFT6431) { fft = FFTConfig{rangeShape(FFT6431, 202, FFTShape(FFT6431, 512, 8, 512)), 202, CARRY_AUTO}; }
      if (types(fft) >= 2) {
        u64 const exponent = primes.prevPrime(fft.maxExp());
        vector<u32> l2Values{u32(args->value("L2PERSIST", 0))};
#ifdef CUDA_BACKEND
        if (canTuneRegs() && regLimits(shared.context->deviceId()).maxPersistingL2 > 0) { l2Values = {0, 1}; }
#endif
        bool const withL2 = l2Values.size() > 1;
        u32 const current_mq = args->value("MULTI_Q", 0), current_l2 = args->value("L2PERSIST", 0);
        u32 best_mq = 0, best_l2 = l2Values.front();
        double best_cost = -1.0;
        double current_cost = -1.0;
        for (u32 const mq : {0, 1}) {
          for (u32 const l2 : l2Values) {
            args->flags["MULTI_Q"] = to_string(mq);
            if (withL2) { args->flags["L2PERSIST"] = to_string(l2); }
            double const cost = timeOption(exponent, fft, quick);
            string const l2Text = withL2 ? ", L2PERSIST=" + to_string(l2) : "";
            log("Time for %12s using MULTI_Q=%u%s is %6.1f\n", fft.spec().c_str(), mq, l2Text.c_str(), cost);
            if (mq == current_mq && l2 == current_l2) { current_cost = cost; }
            if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_mq = mq; best_l2 = l2; }
          }
        }
        string const bestL2Text = withL2 ? ", L2PERSIST " + to_string(best_l2) : "";
        log("Best MULTI_Q is %u%s.  Default MULTI_Q is 0.  The best setting may be different for other FFT lengths.\n", best_mq, bestL2Text.c_str());
        if (best_mq != current_mq) { configsUpdate(current_cost, best_cost, 0.000, "MULTI_Q", best_mq, newConfigKeyVals, suggestedConfigKeyVals); }
        if (best_l2 != current_l2) { configsUpdate(current_cost, best_cost, 0.000, "L2PERSIST", best_l2, newConfigKeyVals, suggestedConfigKeyVals); }
        args->flags["MULTI_Q"] = to_string(best_mq);
        if (withL2) { args->flags["L2PERSIST"] = to_string(best_l2); }
      }
    }

    if (time_NTTs) { bestWmul(FFTConfig{defaultNTTShape, 202, CARRY_AUTO}, quick); }

    // IN_WG/SIZEX, OUT_WG/SIZEX, PAD, MIDDLE_IN/OUT_LDS_TRANSPOSE apply only if INPLACE=0
    u32 const default_inplace = Gpu::defaultInplace(shared.context->deviceId());
    u32 const current_inplace = args->value("INPLACE", default_inplace);
    args->flags["INPLACE"] = to_string(0);
    // A WEAVE would replace every INPLACE timed here.  It is tuned for each FFT (retuneEntry).
    if (args->value("WEAVE", 0)) {
      args->flags["WEAVE"] = to_string(0);
      newConfigKeyVals.emplace_back("WEAVE", 0);
    }

    // Find best IN_WG,IN_SIZEX,OUT_WG,OUT_SIZEX settings (a Minimal tune keeps the defaults of these and of the next three)
    if (!time_inplace_only && !minimal) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_in_wg = 0;
      u32 best_in_sizex = 0;
      u32 const current_in_wg = args->value("IN_WG", 128);
      u32 const current_in_sizex = args->value("IN_SIZEX", 16);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const in_wg : {64, 128, 256}) {
        for (u32 const in_sizex : {8, 16, 32}) {
          args->flags["IN_WG"] = to_string(in_wg);
          args->flags["IN_SIZEX"] = to_string(in_sizex);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using IN_WG=%u, IN_SIZEX=%u is %6.1f\n", fft.spec().c_str(), in_wg, in_sizex, cost);
          if (in_wg == current_in_wg && in_sizex == current_in_sizex) current_cost = cost;
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_in_wg = in_wg; best_in_sizex = in_sizex; }
        }
      }
      log("Best IN_WG, IN_SIZEX is %u, %u.  Default is 128, 16.\n", best_in_wg, best_in_sizex);
      configsUpdate(current_cost, best_cost, 0.003, "IN_WG", best_in_wg, newConfigKeyVals, suggestedConfigKeyVals);
      configsUpdate(current_cost, best_cost, 0.003, "IN_SIZEX", best_in_sizex, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["IN_WG"] = to_string(best_in_wg);
      args->flags["IN_SIZEX"] = to_string(best_in_sizex);

      u32 best_out_wg = 0;
      u32 best_out_sizex = 0;
      u32 const current_out_wg = args->value("OUT_WG", 128);
      u32 const current_out_sizex = args->value("OUT_SIZEX", 16);
      best_cost = -1.0;
      current_cost = -1.0;
      for (u32 const out_wg : {64, 128, 256}) {
        for (u32 const out_sizex : {8, 16, 32}) {
          args->flags["OUT_WG"] = to_string(out_wg);
          args->flags["OUT_SIZEX"] = to_string(out_sizex);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using OUT_WG=%u, OUT_SIZEX=%u is %6.1f\n", fft.spec().c_str(), out_wg, out_sizex, cost);
          if (out_wg == current_out_wg && out_sizex == current_out_sizex) current_cost = cost;
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_out_wg = out_wg; best_out_sizex = out_sizex; }
        }
      }
      log("Best OUT_WG, OUT_SIZEX is %u, %u.  Default is 128, 16.\n", best_out_wg, best_out_sizex);
      configsUpdate(current_cost, best_cost, 0.003, "OUT_WG", best_out_wg, newConfigKeyVals, suggestedConfigKeyVals);
      configsUpdate(current_cost, best_cost, 0.003, "OUT_SIZEX", best_out_sizex, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["OUT_WG"] = to_string(best_out_wg);
      args->flags["OUT_SIZEX"] = to_string(best_out_sizex);
    }

    // Find best PAD setting.  Default is 256 bytes for AMD, 0 for all others.
    if (!time_inplace_only && !minimal) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_pad = 0;
      u32 const current_pad = args->value("PAD", AMDGPU ? 256 : 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const pad : {0, 64, 128, 256, 512}) {
        args->flags["PAD"] = to_string(pad);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using PAD=%u is %6.1f\n", fft.spec().c_str(), pad, cost);
        if (pad == current_pad) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_pad = pad; }
      }
      log("Best PAD is %u bytes.  Default PAD is %u bytes.\n", best_pad, AMDGPU ? 256 : 0);
      configsUpdate(current_cost, best_cost, 0.000, "PAD", best_pad, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["PAD"] = to_string(best_pad);
    }

    // Find best MIDDLE_IN_LDS_TRANSPOSE setting
    if (!time_inplace_only && !minimal) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_middle_in_lds_transpose = 0;
      u32 const current_middle_in_lds_transpose = args->value("MIDDLE_IN_LDS_TRANSPOSE", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const middle_in_lds_transpose : {0, 1}) {
        args->flags["MIDDLE_IN_LDS_TRANSPOSE"] = to_string(middle_in_lds_transpose);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using MIDDLE_IN_LDS_TRANSPOSE=%u is %6.1f\n", fft.spec().c_str(), middle_in_lds_transpose, cost);
        if (middle_in_lds_transpose == current_middle_in_lds_transpose) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_middle_in_lds_transpose = middle_in_lds_transpose; }
      }
      log("Best MIDDLE_IN_LDS_TRANSPOSE is %u.  Default MIDDLE_IN_LDS_TRANSPOSE is 1.\n", best_middle_in_lds_transpose);
      configsUpdate(current_cost, best_cost, 0.000, "MIDDLE_IN_LDS_TRANSPOSE", best_middle_in_lds_transpose, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["MIDDLE_IN_LDS_TRANSPOSE"] = to_string(best_middle_in_lds_transpose);
    }

    // Find best MIDDLE_OUT_LDS_TRANSPOSE setting
    if (!time_inplace_only && !minimal) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_middle_out_lds_transpose = 0;
      u32 const current_middle_out_lds_transpose = args->value("MIDDLE_OUT_LDS_TRANSPOSE", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const middle_out_lds_transpose : {0, 1}) {
        args->flags["MIDDLE_OUT_LDS_TRANSPOSE"] = to_string(middle_out_lds_transpose);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using MIDDLE_OUT_LDS_TRANSPOSE=%u is %6.1f\n", fft.spec().c_str(), middle_out_lds_transpose, cost);
        if (middle_out_lds_transpose == current_middle_out_lds_transpose) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_middle_out_lds_transpose = middle_out_lds_transpose; }
      }
      log("Best MIDDLE_OUT_LDS_TRANSPOSE is %u.  Default MIDDLE_OUT_LDS_TRANSPOSE is 1.\n", best_middle_out_lds_transpose);
      configsUpdate(current_cost, best_cost, 0.000, "MIDDLE_OUT_LDS_TRANSPOSE", best_middle_out_lds_transpose, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["MIDDLE_OUT_LDS_TRANSPOSE"] = to_string(best_middle_out_lds_transpose);
    }

    // If only timing INPLACE=1 options, then set INPLACE
    if (time_inplace_only) {
      args->flags["INPLACE"] = to_string(1);
      newConfigKeyVals.emplace_back("INPLACE", 1);
      savePartialConfig(newConfigKeyVals, suggestedConfigKeyVals);
    }
    // Find best INPLACE setting
    else {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_inplace = 0;
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const inplace : {0, 1, 2, 3}) {     // 1 = nVidia friendly layout, 2 = AMD friendly layout, 3 = padded layout
        if (minimal && (inplace == 1 || inplace == 2)) { continue; }     // Minimal:  not in place (default IN/OUT/PAD settings) or padded
        args->flags["INPLACE"] = to_string(inplace);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using INPLACE=%u is %6.1f\n", fft.spec().c_str(), inplace, cost);
        if (inplace == current_inplace) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_inplace = inplace; }
      }
      log("Best INPLACE is %u.  Default INPLACE is %u.  Best INPLACE setting may be different for other FFT lengths.\n", best_inplace, default_inplace);
      configsUpdate(current_cost, best_cost, 0.002, "INPLACE", best_inplace, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["INPLACE"] = to_string(best_inplace);
    }

    // Find best LOADS/STORES settings
    if (true) {
      u32 loads = args->value("LOADS", 0);
      u32 stores = args->value("STORES", 0);

      // A Minimal tune sets the other digits to the values expected to be best.  Data used once is loaded and stored nontemporally (the
      // carry shuttle, the trig data used once), trig data used more than once temporally.  With the PTX hints the carry shuttle is
      // loaded as its last use and stored to L2.  These are what a full -tune found on a Radeon VII (LOADS=10011, STORES=11) and an RTX
      // 5080 (carry shuttle 4/2, trig loads 0).
      if (minimal) {
        bool const hints = NVIDIAGPU && !NO_ASM;
        u32 const cs_load = hints ? 4 : 1, cs_store = hints ? 2 : 1, once_load = hints ? 0 : 1;
        loads = once_load * 10000 + cs_load * 10 + loads % 10;      // trig several uses and frequently used:  0
        stores = stores / 100 * 100 + cs_store * 10 + stores % 10;
        args->flags["LOADS"] = to_string(loads);
        args->flags["STORES"] = to_string(stores);
        log("Minimal tune:  LOADS=%u, STORES=%u except for the FFT data digit, which is timed\n", loads, stores);
      }

      // With the PTX hints, also start from all the data that is used once loaded and stored evict first (3; the carry shuttle 4/2).  Then the
      // L2 keeps the data that is used again.  Data of any one kind at the normal priority spoils this, so the digits below, timed one at a
      // time from 0, never show it:  on a TITAN V M31+M61 NTTs were 3 to 6% faster with all of them than with any one of them different.
      bool evictFirst = false;
      if (NVIDIAGPU && !NO_ASM) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        double best_cost = -1.0;
        u32 best_loads = loads, best_stores = stores;
        for (auto [l, s] : initializer_list<pair<u32, u32>>{{loads, stores}, {33043, stores / 100 * 100 + 23}}) {
          if (best_cost >= 0.0 && l == loads && s == stores) { continue; }     // the current settings are this set
          args->flags["LOADS"] = to_string(l);
          args->flags["STORES"] = to_string(s);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using LOADS=%u, STORES=%u is %6.1f\n", fft.spec().c_str(), l, s, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_loads = l; best_stores = s; }
        }
        evictFirst = best_loads == 33043;
        loads = best_loads;
        stores = best_stores;
        args->flags["LOADS"] = to_string(loads);
        args->flags["STORES"] = to_string(stores);
        log("Best starting point is LOADS=%u, STORES=%u\n", loads, stores);
      }

      // Find best FFT data LOADS setting
      if (!minimal || !evictFirst) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_fft_load = 0;
        double best_cost = -1.0;
        for (u32 const fft_load : {0, 1, 2, 3, 4}) {
          if (fft_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          // Minimal:  temporal or not.  With the PTX hints that is last use (4), which won on an RTX 5080.
          if (minimal && fft_load != 0 && fft_load != (NVIDIAGPU && !NO_ASM ? 4u : 1u)) continue;
          args->flags["LOADS"] = to_string(loads / 10 * 10 + fft_load);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using FFT load=%u is %6.1f\n", fft.spec().c_str(), fft_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_fft_load = fft_load; }
        }
        log("Best FFT load is %u.  Default is 0.\n", best_fft_load);
        loads = loads / 10 * 10 + best_fft_load;
        args->flags["LOADS"] = to_string(loads);
      }

      // Find best FFT data STORES setting
      if (!minimal || !evictFirst) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_fft_store = 0;
        double best_cost = -1.0;
        for (u32 const fft_store : {0, 1, 2, 3}) {
          if (fft_store >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          if (minimal && fft_store >= 2) continue;     // Minimal:  temporal or not
          args->flags["STORES"] = to_string(stores / 10 * 10 + fft_store);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using FFT store=%u is %6.1f\n", fft.spec().c_str(), fft_store, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_fft_store = fft_store; }
        }
        log("Best FFT store is %u.  Default is 0.\n", best_fft_store);
        stores = stores / 10 * 10 + best_fft_store;
        args->flags["STORES"] = to_string(stores);
      }

      // Find best carryShuttle LOADS/STORES settings
      if (!minimal) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_cs_load = 0, best_cs_store = 0;
        double best_cost = -1.0;
        for (u32 const cs : {0, 1, 2}) {   // Test three combinations:  Default load/store, non-temporal, last-use load with L2 store
          if (cs >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          u32 const cs_load = cs == 0 ? 0 : cs == 1 ? 1 : 4;
          u32 const cs_store = cs == 0 ? 0 : cs == 1 ? 1 : 2;
          args->flags["LOADS"] = to_string(loads / 100 * 100 + cs_load * 10 + loads % 10);
          args->flags["STORES"] = to_string(stores / 100 * 100 + cs_store * 10 + stores % 10);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using carry shuttle load=%u, store=%u is %6.1f\n", fft.spec().c_str(), cs_load, cs_store, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_cs_load = cs_load; best_cs_store = cs_store; }
        }
        log("Best carry shuttle load/store is %u/%u.  Default is 0/0.\n", best_cs_load, best_cs_store);
        loads = loads / 100 * 100 + best_cs_load * 10 + loads % 10;
        stores = stores / 100 * 100 + best_cs_store * 10 + stores % 10;
        args->flags["LOADS" ] = to_string(loads);
        args->flags["STORES"] = to_string(stores);
      }

      // Find best TRIG frequently used data LOADS setting.  Only the PTX hints have a value worth timing against 0.  Nontemporal (1) is wrong
      // for data that is reused:  on a Radeon VII it made 512:15:512:202 10% slower.
      if (!NVIDIAGPU || NO_ASM) {
        loads = loads / 1000 * 1000 + loads % 100;
        args->flags["LOADS"] = to_string(loads);
      } else if (!minimal) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_trig_load = 0;
        double best_cost = -1.0;
        for (u32 const trig_load : {0, 5}) {
          args->flags["LOADS"] = to_string(loads / 1000 * 1000 + trig_load * 100 + loads % 100);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using Trig frequently used load=%u is %6.1f\n", fft.spec().c_str(), trig_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_trig_load = trig_load; }
        }
        log("Best Trig frequently used load is %u.  Default is 0.\n", best_trig_load);
        loads = loads / 1000 * 1000 + best_trig_load * 100 + loads % 100;
        args->flags["LOADS" ] = to_string(loads);
      }

      // Find best TRIG several uses data LOADS setting
      if (!minimal) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_trig_load = 0;
        double best_cost = -1.0;
        for (u32 const trig_load : {0, 1, 2, 3, 4, 5}) {
          if (trig_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["LOADS"] = to_string(loads / 10000 * 10000 + trig_load * 1000 + loads % 1000);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using Trig several uses load=%u is %6.1f\n", fft.spec().c_str(), trig_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_trig_load = trig_load; }
        }
        log("Best Trig several uses load is %u.  Default is 0.\n", best_trig_load);
        loads = loads / 10000 * 10000 + best_trig_load * 1000 + loads % 1000;
        args->flags["LOADS" ] = to_string(loads);
      }

      // Find best TRIG used once data LOADS setting
      if (!minimal) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_trig_load = 0;
        double best_cost = -1.0;
        for (u32 const trig_load : {0, 1, 2, 3, 4, 5}) {
          if (trig_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["LOADS"] = to_string(trig_load * 10000 + loads % 10000);
          double const cost = timeOption(exponent, fft, quick);
          log("Time for %12s using Trig used once load=%u is %6.1f\n", fft.spec().c_str(), trig_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_trig_load = trig_load; }
        }
        log("Best Trig used once load is %u.  Default is 0.\n", best_trig_load);
        loads = best_trig_load * 10000 + loads % 10000;
        args->flags["LOADS" ] = to_string(loads);
      }

      // Write accumulated LOADS/STORES settings
      if (minimal) {
        untimedConfigKeyVals.emplace_back("LOADS", loads);
        untimedConfigKeyVals.emplace_back("STORES", stores);
        savePartialConfig(newConfigKeyVals, suggestedConfigKeyVals);
      } else {
        configsUpdate(1.000, 0.000, 0.000, "LOADS", loads, newConfigKeyVals, suggestedConfigKeyVals);
        configsUpdate(1.000, 0.000, 0.000, "STORES", stores, newConfigKeyVals, suggestedConfigKeyVals);
      }
      args->flags["LOADS"] = to_string(loads);
      args->flags["STORES"] = to_string(stores);
    }

#if !defined(CUDA_BACKEND) && !defined(METAL_BACKEND)
    // Find best FAST_BARRIER setting.  Skip it where it provably can't do anything: base.cl forces it off
    // whenever the compiled wavefront isn't 64 (RDNA under ROCm's OpenCL compiler always picks 32) or the
    // device is CDNA2/CDNA3 (gfx90a, gfx94x/gfx95x -- wave64 too, but with the same non-waiting barrier as
    // RDNA), so testing FAST_BARRIER=1 there would just repeat the FAST_BARRIER=0 timing.
    if (!minimal && !amdFastBarrierUnsafe(shared.context->deviceId())) {     // FAST_BARRIER now works for nVidia GPUs too (from what I've seen)
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_fast_barrier = 0;
      u32 const current_fast_barrier = args->value("FAST_BARRIER", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const fast_barrier : {0, 1}) {
        args->flags["FAST_BARRIER"] = to_string(fast_barrier);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using FAST_BARRIER=%u is %6.1f\n", fft.spec().c_str(), fast_barrier, cost);
        if (fast_barrier == current_fast_barrier) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_fast_barrier = fast_barrier; }
      }
      log("Best FAST_BARRIER is %u.  Default FAST_BARRIER is 0.\n", best_fast_barrier);
      configsUpdate(current_cost, best_cost, 0.000, "FAST_BARRIER", best_fast_barrier, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["FAST_BARRIER"] = to_string(best_fast_barrier);
    }
#endif

    // A Minimal tune leaves the settings from here to CMUL61WHERE, the unrolls, 256RADIX8 and PDL at their defaults:  on an RTX 5080 and a
    // Radeon VII they made 0.5% or less.
    // Find best TAIL_TRIGS31 setting
    if (time_NTTs && !minimal) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF31) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS31", 0);
      KernelClock clock{"REGTS31"};
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1}) {
        args->flags["TAIL_TRIGS31"] = to_string(tail_trigs);
        double const cost = timeOption(exponent, fft, quick, nullptr, &clock);
        log("Time for %12s using TAIL_TRIGS31=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS31 is %u.  Default TAIL_TRIGS31 is 0.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS31", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS31"] = to_string(best_tail_trigs);
    }

    // Find best TAIL_TRIGS32 setting
    if (time_NTTs && time_FP32 && !minimal) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.FFT_FP32) fft = FFTConfig(rangeShape(FFT3261, 202, FFTShape(FFT3261, 512, 8, 512)), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(u64(fft.maxBpw() * 0.95 * fft.shape.size()));   // Back off the maxExp as different settings will have different maxBpw
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS32", 2);
      KernelClock clock{"REGTS32"};
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1, 2}) {
        args->flags["TAIL_TRIGS32"] = to_string(tail_trigs);
        double const cost = timeOption(exponent, fft, quick, nullptr, &clock);
        log("Time for %12s using TAIL_TRIGS32=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS32 is %u.  Default TAIL_TRIGS32 is 2.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS32", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS32"] = to_string(best_tail_trigs);
    }

    // Find best TAIL_TRIGS61 setting
    if (time_NTTs && !minimal) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF61) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS61", 0);
      KernelClock clock{"REGTS61"};
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1}) {
        args->flags["TAIL_TRIGS61"] = to_string(tail_trigs);
        double const cost = timeOption(exponent, fft, quick, nullptr, &clock);
        log("Time for %12s using TAIL_TRIGS61=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS61 is %u.  Default TAIL_TRIGS61 is 0.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS61", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS61"] = to_string(best_tail_trigs);
    }

    // Find best CMUL61WHERE setting:  time 0 and each table's digit alone (1, 10, 100).  Taking the digits as independent, the best setting
    // is the sum of those that beat 0, and a setting's cost is 0's cost plus each of its digits' gains.
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF61) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 const current_where = args->value("CMUL61WHERE", cmul61WhereDefault(isAmdGpu(shared.context->deviceId())));
      auto timeWhere = [&](u32 where) {
        args->flags["CMUL61WHERE"] = to_string(where);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using CMUL61WHERE=%u is %6.1f\n", fft.spec().c_str(), where, cost);
        return cost;
      };
      double const cost0 = timeWhere(0);
      double gain[3];
      u32 best_where = 0;
      for (u32 d = 0, place = 1; d < 3; ++d, place *= 10) {
        gain[d] = timeWhere(place) - cost0;
        if (gain[d] < 0) best_where += place;
      }
      auto estimate = [&](u32 where) {
        double cost = cost0;
        for (u32 d = 0, place = 1; d < 3; ++d, place *= 10) { if (where / place % 10) cost += gain[d]; }
        return cost;
      };
      log("Best CMUL61WHERE is %u.  Default CMUL61WHERE is %u.\n", best_where, current_where);
      configsUpdate(estimate(current_where), estimate(best_where), 0.0, "CMUL61WHERE", best_where, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["CMUL61WHERE"] = to_string(best_where);
    }

    // Find best MODM31 setting
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF31) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 const defaultModM31 = AMDGPU && getAmdWavefrontWidth(shared.context->deviceId()) == 32 ? 3 : 0;   // as base.cl
      u32 best_modm31 = 0;
      u32 const current_modm31 = args->value("MODM31", defaultModM31);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const modm31 : {0, 1, 2, 3}) {
        args->flags["MODM31"] = to_string(modm31);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using MODM31=%u is %6.1f\n", fft.spec().c_str(), modm31, cost);
        if (modm31 == current_modm31) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_modm31 = modm31; }
      }
      log("Best MODM31 is %u.  Default MODM31 is %u.\n", best_modm31, defaultModM31);
      configsUpdate(current_cost, best_cost, 0.000, "MODM31", best_modm31, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["MODM31"] = to_string(best_modm31);
    }

    // Find the best value, 0 or 1, of an option that has a setting for the width and one for the height.  The width's only changes carryFused
    // and the height's only tailSquare, so the same two timings serve both.
    auto timePair = [&](const char* name, u32 dflt, FFTConfig fft, u64 exponent, bool doW, bool doH, const std::function<void()>& changed = {}) {
      array<string, 2> const keys{name + "_W"s, name + "_H"s};
      array<bool, 2> const doIt{doW, doH};
      array<const char*, 2> const kernelKeys{"REGCF", "REGTS"};
      array<array<double, 2>, 2> cost{};         // by width / height and value
      array<u32, 2> current{};
      auto const set = [&](u32 k, u32 value) {
        args->flags[keys[k]] = to_string(value);
        if (changed) { changed(); }
      };
      for (u32 const k : {0, 1}) { current[k] = args->value(keys[k], dflt); }
      bool together = doW && doH && workers == 1;
      if (together) {
        array<KernelTimes, 2> kernels;
        array<double, 2> whole{};
        for (u32 const v : {0, 1}) {
          for (u32 const k : {0, 1}) { set(k, v); }
          whole[v] = timeConfig(exponent, shared, fft, knownWmul(fft), quick, nullptr, {}, &kernels[v]);
        }
        for (u32 const k : {0, 1}) {
          double const us0 = kernelUs(kernels[0], {kernelKeys[k]}), us1 = kernelUs(kernels[1], {kernelKeys[k]});
          if (!std::isfinite(whole[0]) || !std::isfinite(whole[1]) || us0 <= 0 || us1 <= 0) { together = false; }
          cost[k] = {whole[0], whole[0] - us0 + us1};
          set(k, current[k]);
        }
      }
      for (u32 const k : {0, 1}) {
        if (!doIt[k]) { continue; }
        KernelClock clock{kernelKeys[k]};
        for (u32 const v : {0, 1}) {
          if (!together) {
            set(k, v);
            cost[k][v] = timeOption(exponent, fft, quick, nullptr, &clock);
          }
          log("Time for %12s using %s=%u is %6.1f\n", fft.spec().c_str(), keys[k].c_str(), v, cost[k][v]);
        }
        u32 const best = cost[k][1] < cost[k][0];
        log("Best %s is %u.  Default %s is %u.\n", keys[k].c_str(), best, keys[k].c_str(), dflt);
        configsUpdate(cost[k][current[k] != 0], cost[k][best], 0.003, keys[k].c_str(), best, newConfigKeyVals, suggestedConfigKeyVals);
        set(k, best);
      }
    };

    // Find best 256RADIX8_W and 256RADIX8_H settings.  They only matter at a width / height of 256, so time the default shape with those.
    // FP64:  variant 4, which both radixes have and which is close to the fastest.  Radix 8 has a lower max exponent for some variants.
    if (!minimal) {
      FFTConfig const fft{FFTShape(defaultShape->fft_type, 256, defaultShape->middle, 256), variant, CARRY_AUTO};
      timePair("256RADIX8", 0, fft, primes.prevPrime(u64(fft.maxExp() * 0.98)), true, true, [&] { args->setBpwRadix8(); });
    }

    // A Minimal tune sets ZEROHACK_W, ZEROHACK_H, L1CUDA and TAIL_KERNELS to the values expected to be best
    auto untimed = [&](const char* key, u32 value) {
      args->flags[key] = to_string(value);
      untimedConfigKeyVals.emplace_back(key, value);
      savePartialConfig(newConfigKeyVals, suggestedConfigKeyVals);
    };
    if (minimal) {
      untimed("ZEROHACK_W", 1);
      untimed("ZEROHACK_H", 1);
    }

    // Find best CUDA compiler options
#if CUDA_BACKEND
    // Find best L1CUDA setting.  L1CUDA=2 has never won (on an RTX 5080 it took 2.5 times as long), so it is not timed.
    if (minimal) { untimed("L1CUDA", 3); }
    if (!minimal) {
      FFTConfig fft{*defaultShape, variant, CARRY_AUTO};
      u64 exponent = primes.prevPrime(fft.maxExp());
      u32 best_l1cuda = 0;
      u32 current_l1cuda = args->value("L1CUDA", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 l1cuda : {0, 1, 3}) {
        args->flags["L1CUDA"] = to_string(l1cuda);
        double cost = timeOption(exponent, fft, quick);
        log("Time for %12s using L1CUDA=%u is %6.1f\n", fft.spec().c_str(), l1cuda, cost);
        if (l1cuda == current_l1cuda) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_l1cuda = l1cuda; }
      }
      log("Best L1CUDA is %u.  Default L1CUDA is 0.\n", best_l1cuda);
      configsUpdate(current_cost, best_cost, 0.000, "L1CUDA", best_l1cuda, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["L1CUDA"] = to_string(best_l1cuda);
    }

    // Find best GRAPHS and GRAPH_BATCH settings, together: GRAPH_BATCH (squarings per graph launch) only applies to GRAPHS=1.  Require a
    // clear advantage to override the default GRAPHS setting.  GRAPHS=1 will use less CPU time.
    if (true) {
      FFTConfig fft{*defaultShape, variant, CARRY_AUTO};
      u64 exponent = primes.prevPrime(fft.maxExp());
      u32 best_graphs = 0, best_batch = 1;
      u32 const current_graphs = args->value("GRAPHS", 1);
      u32 const current_batch = current_graphs ? args->value("GRAPH_BATCH", 1) : 1;
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (auto [graphs, batch] : initializer_list<pair<u32, u32>>{{0, 1}, {1, 1}, {1, 4}, {1, 16}, {1, 64}, {1, 128}, {1, 256}}) {
        if (minimal && !(graphs == 0 || batch == 128)) { continue; }      // Minimal:  no graphs, or batches of 128
        args->flags["GRAPHS"] = to_string(graphs);
        args->flags["GRAPH_BATCH"] = to_string(batch);
        double cost = timeOption(exponent, fft, quick);
        string const batchText = graphs ? ", GRAPH_BATCH=" + to_string(batch) : "";    // GRAPH_BATCH means nothing without graphs
        log("Time for %12s using GRAPHS=%u%s is %6.1f\n", fft.spec().c_str(), graphs, batchText.c_str(), cost);
        if (graphs == current_graphs && batch == current_batch) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_graphs = graphs; best_batch = batch; }
      }
      string const bestBatchText = best_graphs ? ", GRAPH_BATCH " + to_string(best_batch) : "";
      log("Best GRAPHS is %u%s.  Default GRAPHS is 1, GRAPH_BATCH 1.\n", best_graphs, bestBatchText.c_str());
      if (best_graphs != current_graphs) configsUpdate(current_cost, best_cost, 0.003, "GRAPHS", best_graphs, newConfigKeyVals, suggestedConfigKeyVals);
      if (best_batch != current_batch) configsUpdate(current_cost, best_cost, 0.003, "GRAPH_BATCH", best_batch, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["GRAPHS"] = to_string(best_graphs);
      args->flags["GRAPH_BATCH"] = to_string(best_batch);
    }

    // Find best PDL setting (programmatic dependent launch, sm_90 and up), after GRAPHS: it changes how the kernels of a graph start
    if (!minimal && getNvidiaComputeCapability(shared.context->deviceId()) >= 900) {
      FFTConfig fft{*defaultShape, variant, CARRY_AUTO};
      u64 exponent = primes.prevPrime(fft.maxExp());
      u32 best_pdl = 0;
      u32 const current_pdl = args->value("PDL", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 pdl : {0, 1}) {
        args->flags["PDL"] = to_string(pdl);
        double cost = timeOption(exponent, fft, quick);
        log("Time for %12s using PDL=%u is %6.1f\n", fft.spec().c_str(), pdl, cost);
        if (pdl == current_pdl) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_pdl = pdl; }
      }
      log("Best PDL is %u.  Default PDL is 0.\n", best_pdl);
      configsUpdate(current_cost, best_cost, 0.003, "PDL", best_pdl, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["PDL"] = to_string(best_pdl);
    }

#endif

    // Find best TAIL_KERNELS setting.  After GRAPHS: 11 and 13 add queues (one per tail queue, see Gpu::replay_one), whose cost depends on
    // the queues already in use (MULTI_Q, here config.txt's:  retuneEntry tunes it per tune.txt line) and on whether graphs hide the extra
    // kernel launches.  On a Radeon VII (ROCm) every extra queue costs dearly; on nVidia 13 matched 2 for a PFA NTT.
    if (minimal) { untimed("TAIL_KERNELS", 2); }
    if (!minimal) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_kernels = 0;
      u32 const current_tail_kernels = args->value("TAIL_KERNELS", 2);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_kernels : {0, 1, 11, 2, 3, 13}) {
        args->flags["TAIL_KERNELS"] = to_string(tail_kernels);
        double const cost = timeOption(exponent, fft, quick);
        log("Time for %12s using TAIL_KERNELS=%u is %6.1f\n", fft.spec().c_str(), tail_kernels, cost);
        if (tail_kernels == current_tail_kernels) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_kernels = tail_kernels; }
      }
      if (best_tail_kernels % 2 || workers > 1)
        log("Best TAIL_KERNELS is %u.  Default TAIL_KERNELS is 2.\n", best_tail_kernels);
      else
        log("Best TAIL_KERNELS is %u (but best may be %u when running two workers on one GPU).  Default TAIL_KERNELS is 2.\n", best_tail_kernels, best_tail_kernels + 1);
      configsUpdate(current_cost, best_cost, 0.000, "TAIL_KERNELS", best_tail_kernels, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_KERNELS"] = to_string(best_tail_kernels);
    }

    // The FP64 options.  First the fastest variants, with ZEROHACK on, which is faster nearly everywhere (without it variant 304 was 7%
    // slower on a Radeon Pro VII).
    u32 fp64Variant = 404;
    if (time_FFTs && !minimal) {
      map<string, int> current;
      for (const char* key : {"ZEROHACK_W", "ZEROHACK_H"}) {
        current[key] = args->value(key, 1);
        args->flags[key] = "1";
      }
      fp64Variant = fastestVariant(defaultFFTShape, quick);
      for (const auto& [key, value] : current) { args->flags[key] = to_string(value); }
      log("Timing the FP64 options on %s\n", FFTConfig{defaultFFTShape, fp64Variant, CARRY_AUTO}.spec().c_str());
    }

    // Find best ZEROHACK_W and ZEROHACK_H settings, on an FP64 FFT if there are any:  an NTT ran at the same speed with and without
    if (!minimal) {
      FFTConfig const fft = time_FFTs ? FFTConfig{defaultFFTShape, fp64Variant, CARRY_AUTO} : FFTConfig{defaultNTTShape, 202, CARRY_AUTO};
      timePair("ZEROHACK", 1, fft, primes.prevPrime(fft.maxExp()), true, true);
    }

    // Find best UNROLL_W and UNROLL_H settings.  The FP64 variants above 1 have no loop to unroll.
    if (!minimal) {
      bool const ntt = defaultShape == &defaultNTTShape;
      FFTConfig const fft{*defaultShape, ntt ? 202 : fp64Variant, CARRY_AUTO};
      bool const doW = ntt || variant_W(fp64Variant) <= 1, doH = ntt || variant_H(fp64Variant) <= 1;
      if (doW || doH) { timePair("UNROLL", 1, fft, primes.prevPrime(fft.maxExp()), doW, doH); }
    }

    // Find best TAIL_TRIGS setting
    if (time_FFTs && !minimal) {
      FFTConfig const fft{defaultFFTShape, fp64Variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS", 2);
      KernelClock clock{"REGTS64"};
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1, 2}) {
        args->flags["TAIL_TRIGS"] = to_string(tail_trigs);
        double const cost = timeOption(exponent, fft, quick, nullptr, &clock);
        log("Time for %12s using TAIL_TRIGS=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS is %u.  Default TAIL_TRIGS is 2.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS"] = to_string(best_tail_trigs);
    }

    // Output new settings to config.txt
    CycleFile configFile{"config.txt"};   // replaces the settings saved so far (savePartialConfig) when done
    File& config = *configFile;
    if (!configBeforeOptions->empty()) { config.write(*configBeforeOptions); }
    configBeforeOptions.reset();
    if (!newConfigKeyVals.empty()) {
      config.write("\n# New settings based on a -tune run.");
      for (u32 i = 0; i < newConfigKeyVals.size(); ++i) {
        config.write(i == 0 ? "\n   -use " : ",");
        config.printf("%s=%u", newConfigKeyVals[i].first.c_str(), newConfigKeyVals[i].second);
      }
      config.write("\n");
    }
    if (!suggestedConfigKeyVals.empty()) {
      config.write("\n# These settings were slightly faster in a -tune run.");
      config.write("\n# It is suggested that each setting be timed over a longer duration to see if the setting really is faster.");
      for (u32 i = 0; i < suggestedConfigKeyVals.size(); ++i) {
        config.write(i == 0 ? "\n#  -use " : ",");
        config.printf("%s=%u", suggestedConfigKeyVals[i].first.c_str(), suggestedConfigKeyVals[i].second);
      }
      config.write("\n");
    }
    writeUntimed(config, "\n   -use ");
    if (args->logStep < 100000) {
      config.write("\n# Less frequent save file creation improves throughput.");
      config.write("\n  -log 1000000\n");
    }
    if (workers > 1) {
      config.printf("\n# The settings above were timed with %d workers running concurrently.  AutoPrimeNet will need to create more worktodo files (use --num-workers %d).", workers, workers);
      config.printf("\n#  -workers %d\n", workers);
    } else if (args->workers < 2) {
      config.write("\n# Running two workers sometimes gives better throughput.  AutoPrimeNet will need to create a second worktodo file (use --num-workers 2).");
      config.write("\n#  -workers 2\n");
// Recent change (October 2026) to tailSquare's reverseLine may make TAIL_KERNELS=3 obsolete
//      config.write("\n# Changing TAIL_KERNELS to 3 when running two workers may be better.");
//      config.write("\n#  -use TAIL_KERNELS=3\n");
    }
  }

  // Flags that prune the amount of shapes and variants to time.
  // These should be computed automatically and saved in the tune.txt or config.txt file.
  // Tune.txt file should have a version number.

  // The width = height = 512 FFT shape is so good, we probably don't need to time the width = 1024, height = 256 shape.  Even more true for 2K and 256!
  bool skip_2K_256 = true;
  bool skip_2K_512 = true;

  vector<TuneEntry> results = TuneEntry::readTuneFile(*args);
  set<string> oldSpecs;
  for (const TuneEntry& e : results) { oldSpecs.insert(e.fft.spec()); }
  set<string> addedSpecs;                       // the entries this run added (the register limits are tuned for these)

  // The config.txt settings above were timed with the error check
  CheckTimings const checks{!fast};
  RegLimits const sm = regLimits(shared.context->deviceId());
  vector<TuneEntry> sweptNtts;      // every NTT timed below, for the near ties

  // Time FFT shapes smallest-to-largest exponent handled
  std::ranges::stable_sort(shapes, [](const FFTShape& a, const FFTShape& b) { return a.maxExp() < b.maxExp(); });

  // A Minimal tune times only one of a shape and its mirror (width and height swapped):  the one with the smaller width, which was the
  // faster in every pair on an RTX 5080 and a Radeon VII
  set<string> shapeSpecs;
  for (const FFTShape& shape : shapes) { shapeSpecs.insert(shape.spec()); }
  auto const minimalSkips = [&](const FFTShape& shape) {
    return minimal && shapes.size() > 1
        && (shape.fft_type == FFT3261      // FP32+M61:  never the fastest on an RTX 5080
            || (shape.width > shape.height && shapeSpecs.contains(mirrorSpec(shape))));
  };

  if (!level.empty()) {
    u32 const n = fftPhaseTimings({.fp64 = time_FFTs, .ntt = time_NTTs, .fp6431 = time_FFT6431 != 0, .fp32 = time_FP32 != 0,
                                   .k1k256 = time_1K_256 != 0, .m61 = time_M61 != 0, .pfa = time_PFA != 0, .minimal = minimal,
                                   .variant0 = variant0, .minExp = min_exponent, .maxExp = max_exponent});
    logRemaining(n, noRegs ? 0 : n / 3, time_variants && (time_FFTs || time_FFT6431), isAmdGpu(shared.context->deviceId()));
  }

  // Loop through all possible FFT shapes
  for (const FFTShape& shape : shapes) {

    // Skip some FFTs and NTTs
    if (shape.fft_type == FFT64 && !time_FFTs) continue;
    if (shape.fft_type == FFT6431 && !time_FFT6431) continue;
    if (shape.fft_type != FFT64 && shape.fft_type != FFT6431 && !time_NTTs) continue;
    if ((shape.fft_type == FFT3261 || shape.fft_type == FFT323161 || shape.fft_type == FFT3231 || shape.fft_type == FFT32) && !time_FP32) continue;
    if (minimalSkips(shape)) continue;

    // Skip the optional groups that are not wanted (a single -fft shape is always timed).  A shape in a group set to 0 is
    // skipped.  If any group is set to 2, only shapes in a group set to 2 are timed.
    if (shapes.size() > 1) {
      FFTConfig const anyVariant{shape, 202, CARRY_AUTO};
      bool skip = false, inOnlyGroup = false;
      for (auto [inGroup, setting] : {pair{(shape.width == 256 && shape.height == 1024) || (shape.width == 1024 && shape.height == 256), time_1K_256},
                                      pair{shape.fft_type == FFT61, time_M61},
                                      pair{shape.fft_type == FFT6431, time_FFT6431},
                                      pair{shape.fft_type == FFT3261 || shape.fft_type == FFT323161 || shape.fft_type == FFT3231 || shape.fft_type == FFT32, time_FP32},
                                      pair{shape.isPfa() && (anyVariant.FFT_FP64 || anyVariant.FFT_FP32), time_PFA}}) {
        if (!inGroup) continue;
        if (setting == 0) skip = true;
        if (setting == 2) inOnlyGroup = true;
      }
      if (skip || (onlyGroups && !inOnlyGroup)) continue;
    }

    // Time an exponent that's good for all variants and carry-config.
    u64 const exponent = primes.prevPrime(commonExp(shape));

    // Reject shapes that won't be used to test exponents in the user's desired range.
    // We need to test significantly higher than max_exponent in search of a favored FFT shape that produces the best timing.
    auto const inRange = [&](const FFTConfig& fft) { return fft.maxExp() >= min_exponent && fft.maxExp() <= 1.2 * max_exponent; };
    bool const isFp64 = FFTConfig{shape, 202, CARRY_AUTO}.FFT_FP64;
    if (!inRange(FFTConfig{shape, 505, CARRY_AUTO}) && !inRange(FFTConfig{shape, isFp64 ? 303u : 202u, CARRY_AUTO})) { continue; }

    // If only one shape was specified on the command line, time it.  This lets the user time any shape, including non-favored ones.
    if (shapes.size() > 1) {
      // Skip less-favored shapes
      if (!shape.isFavoredShape()) continue;

      // Skip some combinations that are unlikely to be fruitful
      if (shape.width == 256 && shape.height == 2048 && skip_2K_256) continue;
      if (shape.width == 2048 && shape.height == 256 && skip_2K_256) continue;
      if (shape.width == 512 && shape.height == 2048 && skip_2K_512) continue;
      if (shape.width == 2048 && shape.height == 512 && skip_2K_512) continue;
    }

    // Only FP64 code has many variants.  Here an FP64 shape is timed with the fastest variants for its width and height.  The others, among
    // them middle variant 1 (more accurate, slower), are timed after this sweep, only for the shapes that earned an entry.
    u32 const variant = isFp64 ? fastestVariant(shape, quick) : 202;
    if (isFp64 && !inRange(FFTConfig{shape, variant, CARRY_AUTO})) { continue; }
    vector<KeyVal> const uses = wmulUses(FFTConfig{shape, variant, CARRY_AUTO}, quick);

    // FP32's accurate variant has a higher max exponent than its variant 1, and is up to 3% slower
    vector<FFTConfig> toTime{{shape, variant, shape.fft_type == FFT64 ? CARRY_32 : CARRY_AUTO}};
    if (toTime[0].FFT_FP32) { toTime.emplace_back(shape, 505, CARRY_AUTO); }
    if (shape.fft_type == FFT64) {
      // We need to test both carry-32 and carry-64 only when the carry transition is within the BPW range.
      if (FFTConfig{shape, variant, CARRY_64}.maxBpw() > FFTConfig{shape, variant, CARRY_32}.maxBpw()) {
        toTime.emplace_back(shape, variant, CARRY_64);
      }
    }

    double cost1 = 0;     // FP32 variant 1's time
    for (const FFTConfig& fft : toTime) {
      // Not when a larger FFT is faster than about what the accurate variant will take
      if (fft.FFT_FP32 && cost1 != 0 && !(std::isfinite(cost1) && TuneEntry{cost1 * 0.98, fft, uses}.willUpdate(results))) { continue; }
      double const cost = timeConfig(exponent, shared, fft, {}, quick, nullptr, uses);
      if (fft.FFT_FP32 && cost1 == 0) { cost1 = cost; }
      TuneEntry entry{cost, fft, uses};
      // -tune fine: an FFT that earns a tune.txt entry, or comes within fine_pct of one, gets its best register limits.  Then it
      // has to earn the entry with them.
      if (fine_pct > 0 && std::isfinite(cost) && TuneEntry{cost * (1 - fine_pct / 100), fft, {}}.willUpdate(results)) {
        log("~ %6.1f %12s %9" PRIu64 " is within %g%% of a tune.txt entry: tuning its register limits\n", cost, fft.spec().c_str(), fft.maxExp(), fine_pct);
        entry = retuneEntry(entry, quick, sm, true);
      }
      if (!fft.FFT_FP64 && std::isfinite(cost)) { sweptNtts.push_back(entry); }
      bool const isUseful = std::isfinite(entry.cost) && entry.update(results);
      log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', entry.cost, fft.spec().c_str(), fft.maxExp());
      if (isUseful) {
        TuneEntry::writeTuneFile(results);
        addedSpecs.insert(fft.spec());
      }
    }
  }

  // FFTs up to 20% above max_exponent were timed to find the cheapest that handles max_exponent.  Of the new entries above
  // max_exponent only that one is kept.  (The entries tune.txt had before are kept, they may come from tuning a higher range.)
  auto pruneAbove = [&]() {
    if (!args->fftSpec.empty()) { return; }
    vector<TuneEntry> kept;
    bool haveAbove = false;
    for (const TuneEntry& e : results) {      // in increasing max exponent
      bool const above = e.fft.maxExp() >= max_exponent;
      if (!above || !haveAbove || oldSpecs.contains(e.fft.spec())) { kept.push_back(e); }
      haveAbove = haveAbove || above;
    }
    if (kept.size() < results.size()) {
      log("Removed %u new tune.txt entries above maxexp=%" PRIu64 ", one entry handles it\n", u32(results.size() - kept.size()), max_exponent);
      results = std::move(kept);
      TuneEntry::writeTuneFile(results);
    }
  };
  pruneAbove();

  // The NTTs that missed an entry by so little that their own settings (NTT_WEIGHT_TABLE, TILE64, MULTI_Q=2 ...) may win it, which are worth
  // up to 10%.  On an RTX 5080 4:512:6:512 lost to 4:256:12:512 by 0.4% here and was 4% faster once both were tuned.
  vector<TuneEntry> nearTies;
  if (fine_pct == 0 && !noRegs) {
    for (const TuneEntry& t : sweptNtts) {
      bool const has = std::ranges::any_of(results, [&](const TuneEntry& e) { return e.fft.spec() == t.fft.spec(); });
      TuneEntry const better{t.cost * (1 - NEAR_TIE), t.fft, t.uses};
      if (has || !better.willUpdate(results)) { continue; }
      // Above max_exponent only one entry is kept:  this one has to beat it
      if (!results.empty() && results.back().fft.maxExp() >= max_exponent && t.fft.maxExp() > results.back().fft.maxExp()
          && better.cost >= results.back().cost) { continue; }
      nearTies.push_back(t);
    }
  }

  // Middle variant 1 handles a slightly higher max exponent than middle variant 0, usually at a small cost (on a TITAN V about 1%
  // in the middle kernels).  Time it for the middle variant 0 FFTs below max_exponent that earned an entry above: it may earn the
  // next one.  (With the variants, below, it is one of them.)
  if (!time_variants) {
    vector<FFTConfig> m1;
    for (const TuneEntry& e : results) {
      FFTConfig const& fft = e.fft;
      if (!addedSpecs.contains(fft.spec()) || !fft.FFT_FP64 || variant_M(fft.variant) != 0 || fft.maxExp() >= max_exponent) { continue; }
      FFTConfig const next{fft.shape, fft.variant + 10, fft.carry};
      if (oldSpecs.contains(next.spec()) || addedSpecs.contains(next.spec()) || next.maxExp() <= fft.maxExp()) { continue; }
      m1.push_back(next);
    }
    if (!m1.empty()) { log("Timing middle variant 1 of the %u new tune.txt entries with middle variant 0\n", u32(m1.size())); }
    for (const FFTConfig& fft : m1) {
      u64 const exponent = primes.prevPrime(commonExp(fft.shape));
      vector<KeyVal> const uses = wmulUses(fft, quick);
      double const cost = timeConfig(exponent, shared, fft, {}, quickFor(exponent, quick), nullptr, uses);
      bool const isUseful = std::isfinite(cost) && TuneEntry{cost, fft, uses}.update(results);
      log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', cost, fft.spec().c_str(), fft.maxExp());
      if (isUseful) {
        TuneEntry::writeTuneFile(results);
        addedSpecs.insert(fft.spec());
      }
    }
  }
  pruneAbove();      // a middle variant 1 may now be the cheapest above max_exponent

  // The other variants of the FP64 shapes that earned an entry.  Again up to 20% above max_exponent, as one of them may be the cheapest that
  // handles it.
  if (time_variants) {
    vector<FFTShape> fp64Shapes;
    for (const TuneEntry& e : results) {
      if (addedSpecs.contains(e.fft.spec()) && e.fft.FFT_FP64
          && std::ranges::none_of(fp64Shapes, [&](const FFTShape& s) { return s.spec() == e.fft.shape.spec(); })) { fp64Shapes.push_back(e.fft.shape); }
    }
    if (!fp64Shapes.empty()) {
      addedSpecs.merge(variantTune(quick, fp64Shapes, min_exponent, max_exponent + max_exponent / 5, addedSpecs));
      results = TuneEntry::readTuneFile(*args);
      pruneAbove();
    }
  }

  // The FFTs were timed with the compiler's default registers.  Now find the best register limits for the entries this run
  // added.  The other entries keep theirs (-tune regs retunes them).  -tune fine has already done this for every FFT that earned an entry.
  // The Minimal and Adequate levels leave them for a later -tune regs.
  if (fine_pct == 0 && !noRegs) { regTune(quick, args->fftSpec.empty() ? vector<FFTShape>{} : shapes, &addedSpecs); }

  // Then the near ties, which have to earn their entry with their best settings
  if (!nearTies.empty() && !retune.empty()) {
    log("\n");
    log("Tuning %u FFTs that missed a tune.txt entry by at most %g%%\n", u32(nearTies.size()), NEAR_TIE * 100);
    results = TuneEntry::readTuneFile(*args);
    for (const TuneEntry& t : nearTies) {
      TuneEntry const entry = checkedEntry(retuneEntry(t, quick, sm, true), quick, sm);
      bool const isUseful = std::isfinite(entry.cost) && entry.update(results);
      log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', entry.cost, entry.fft.spec().c_str(), entry.fft.maxExp());
      if (isUseful) { TuneEntry::writeTuneFile(results); addedSpecs.insert(entry.fft.spec()); }
    }
    pruneAbove();
  }

  // regTune checked the entries it tuned.  Without it they are as the sweep left them.
  if (fast && (noRegs || retune.empty())) {
    vector<TuneEntry> kept;
    for (const TuneEntry& e : TuneEntry::readTuneFile(*args)) {
      TuneEntry const c = addedSpecs.contains(e.fft.spec()) ? checkedEntry(e, quick, sm) : e;
      if (std::isfinite(c.cost)) { c.update(kept); }
    }
    results = std::move(kept);
    TuneEntry::writeTuneFile(results);
  }

  bool const fp64Entries = std::ranges::any_of(results, [](const TuneEntry& e) { return e.fft.FFT_FP64; });

  if (!level.empty()) {
    string const range = range_given ? ",exp="s + expText(min_exponent) + '-' + expText(max_exponent) : "";
    if (minimal) {
      log("This was a Minimal tune.  For a Robust one, the recommended tune, run prpll -setup again and choose Robust.\n");
    } else if (level == "adequate") {
      log("This was an Adequate tune.  To upgrade it to a Robust tune, the recommended tune, run:\n");
      log("  prpll -tune regs%s\n", range.c_str());
      if (fp64Entries) { log("  prpll -tune variants%s\n", range.c_str()); }
    }
  }
  log("Tuning finished in %s\n", minutesText(tuneTimer.at() / 60).c_str());
}

set<string> Tune::variantTune(int quick, const vector<FFTShape>& onlyShapes, u64 minExp, u64 maxExp, const set<string>& timedSpecs) {
  vector<TuneEntry> results = TuneEntry::readTuneFile(*shared.args);
  if (results.empty()) {
    log("-tune variants: tune.txt has no entries\n");
    return {};
  }
  vector<TuneEntry> const initial = results;
  vector<FFTShape> shapes;            // the shapes to time the variants of, once each
  for (const TuneEntry& e : initial) {
    FFTShape const& shape = e.fft.shape;
    if (!e.fft.FFT_FP64) { continue; }      // Only FP64 code supports variants
    if (!onlyShapes.empty() && std::ranges::none_of(onlyShapes, [&](const FFTShape& s) { return s.spec() == shape.spec(); })) { continue; }
    if (std::ranges::none_of(shapes, [&](const FFTShape& s) { return s.spec() == shape.spec(); })) { shapes.push_back(shape); }
  }
  log("Timing the variants of %u FP64 FFT shapes in tune.txt\n", u32(shapes.size()));

  set<string> added;
  for (const FFTShape& shape : shapes) {
    auto const inRange = [&](const FFTConfig& fft) { return fft.maxExp() >= minExp && fft.maxExp() <= maxExp; };
    u32 const base = fastestVariant(shape, quick);
    vector<u32> const ws = usefulVariants(shape, false), hs = usefulVariants(shape, true);
    struct Candidate { FFTConfig fft; double cost; };
    vector<Candidate> candidates;
    bool anyM1 = false, any64 = false;
    for (u32 const w : ws) {
      for (u32 const m : {0, 1}) {
        for (u32 const h : hs) {
          u32 const variant = variant_WMH(w, m, h);
          vector carries{CARRY_AUTO};
          if (shape.fft_type == FFT64) {
            carries = {CARRY_32};
            if (FFTConfig{shape, variant, CARRY_64}.maxBpw() > FFTConfig{shape, variant, CARRY_32}.maxBpw()) { carries.push_back(CARRY_64); }
          }
          for (auto const carry : carries) {
            FFTConfig const fft{shape, variant, carry};
            if (!inRange(fft)) { continue; }
            // Skip middle = 1, CARRY_32 if maximum exponent would be the same as middle = 0, CARRY_32
            if (m > 0 && carry == CARRY_32 && fft.maxExp() <= FFTConfig{shape, variant - 10, CARRY_32}.maxExp()) { continue; }
            candidates.push_back({fft, 0});
            anyM1 = anyM1 || m;
            any64 = any64 || carry == CARRY_64;
          }
        }
      }
    }
    if (candidates.empty()) { continue; }
    log("\nVariants of %s:  width %s, height %s\n", shape.spec().c_str(), listText(ws).c_str(), listText(hs).c_str());

    // The settings of the shape's fastest entry, which its other variants share except for the register limits of the kernels they change.
    // From the initial entries:  the variants of another shape may have pushed out all of this one's.
    vector<TuneEntry> old;
    for (const TuneEntry& e : initial) { if (e.fft.shape.spec() == shape.spec()) { old.push_back(e); } }
    vector<KeyVal> uses = wmulUses(FFTConfig{shape, base, CARRY_AUTO}, quick);
    for (const KeyVal& kv : old.front().uses) {
      if (kv.first != "WMUL" && !kv.first.starts_with("REGCF") && !kv.first.starts_with("REGTS")) { uses.push_back(kv); }
    }

    // The times of the kernels:  each width variant's carryFused and each height variant's tailSquare, for middle variants 0 and 1 apart, as
    // most middles' variant 1 is a Good-Thomas transform, which changes both (on a Radeon VII tailSquare is 17 to 20% slower with it at height
    // 1K, 3% at 512), then what the 64-bit carry adds to carryFused.  On AMD a kernel with a few registers too many for one more wave per
    // SIMD is timed with that wave too:  such a kernel can be 20% slower than it has to be, and its variant would never get as far as
    // having its registers tuned (Radeon VII, 512:15:1K:515, 86 VGPRs:  tailSquare takes 769 us with 2 waves, 650 with 3).
    u64 const exponent = primes.prevPrime(commonExp(shape));
    u32 const adjustedQuick = quickFor(exponent, quick);
    struct Best { double us; int reg; };             // the kernel's fastest time, and the REGxxxx value it had (0:  the compiler's default)
    map<pair<u32, u32>, Best> cf, ts;                // by middle and width / height variant
    array<double, 2> sumRest{}, n{};                 // the rest of the iteration, by middle variant
    double add64 = 0;
    bool const tryRegs = canTuneRegs() && retune.contains("REGS");
    RegLimits const sm = tryRegs ? regLimits(shared.context->deviceId()) : RegLimits{};
    // One timing of the kernels, and on AMD one with another wave for those of the two that are close to it.
    auto const time = [&](u32 variant, enum CARRY_KIND carry, Best& c, Best& t, double& rest) {
      FFTConfig const fft{shape, variant, carry};
      vector<KeyVal> regs;
      for (int pass = 0; pass < 2; ++pass) {
        KernelTimes kernels;
        double const cost = timeConfig(exponent, shared, fft, regs, adjustedQuick, nullptr, uses, &kernels);
        double const cUs = kernelUs(kernels, {"REGCF"}), tUs = kernelUs(kernels, {"REGTS64"});
        if (!std::isfinite(cost) || cUs <= 0) { return pass > 0; }
        string asked;
        for (const auto& [k, v] : regs) { asked += (asked.empty() ? "  with " : ",") + k + '=' + v; }
        log("%12s: carryFused %6.1f us, tailSquare %6.1f us, middle %6.1f us%s\n", fft.spec().c_str(), cUs, tUs, kernelUs(kernels, {"REGMI", "REGMO"}),
            asked.c_str());
        auto const regOf = [&](const char* prefix) {
          for (const auto& [k, v] : regs) { if (k.starts_with(prefix)) { return atoi(v.c_str()); } }
          return 0;
        };
        if (pass == 0) {
          c = {cUs, 0};
          t = {tUs, 0};
          rest = cost - cUs - tUs;
          if (!tryRegs) { break; }
          for (const auto& [key, k] : kernels) {
            if (!key.starts_with("REGCF") && key != "REGTS64") { continue; }
            if (int const waves = nearbyWaves(k.res, sm)) { regs.emplace_back(key, to_string(waves)); }
          }
          if (regs.empty()) { break; }
        } else {
          if (regOf("REGCF") && cUs < c.us) { c = {cUs, regOf("REGCF")}; }
          if (regOf("REGTS") && tUs < t.us) { t = {tUs, regOf("REGTS")}; }
        }
      }
      return true;
    };
    auto const record = [](map<pair<u32, u32>, Best>& times, u32 m, u32 v, const Best& b) {
      // A variant timed more than once (the lists differ in length):  its fastest time
      auto const [it, isNew] = times.try_emplace({m, v}, b);
      if (!isNew && b.us < it->second.us) { it->second = b; }
    };
    enum CARRY_KIND const carry0 = shape.fft_type == FFT64 ? CARRY_32 : CARRY_AUTO;
    for (u32 m = 0; m < (anyM1 ? 2 : 1); ++m) {
      for (size_t i = 0; i < std::max(ws.size(), hs.size()); ++i) {
        u32 const w = ws[std::min(i, ws.size() - 1)], h = hs[std::min(i, hs.size() - 1)];
        Best c{}, t{};
        double rest = 0;
        if (!time(variant_WMH(w, m, h), carry0, c, t, rest)) { continue; }
        record(cf, m, w, c);
        record(ts, m, h, t);
        sumRest[m] += rest;
        ++n[m];
      }
    }
    if (cf.empty()) { continue; }
    if (any64) {
      auto const [mw, fastest] = *std::ranges::min_element(cf, {}, [](const auto& x) { return x.second.us; });
      auto const h = std::ranges::find_if(ts, [&, m = mw.first](const auto& x) { return x.first.first == m; })->first.second;
      Best c{}, t{};
      double rest = 0;
      add64 = time(variant_WMH(mw.second, mw.first, h), CARRY_64, c, t, rest) ? std::max(0.0, c.us - fastest.us) : numeric_limits<double>::infinity();
    }

    // Predict every combination.  Only one that no other beats, with a higher max exponent than all the faster ones, can earn an entry.
    for (Candidate& c : candidates) {
      u32 const m = variant_M(c.fft.variant);
      auto const itW = cf.find({m, variant_W(c.fft.variant)}), itH = ts.find({m, variant_H(c.fft.variant)});
      c.cost = itW == cf.end() || itH == ts.end() ? numeric_limits<double>::infinity()
             : sumRest[m] / n[m] + itW->second.us + itH->second.us + (c.fft.carry == CARRY_64 ? add64 : 0);
    }
    std::erase_if(candidates, [](const Candidate& c) { return !std::isfinite(c.cost); });
    std::ranges::stable_sort(candidates, [](const Candidate& a, const Candidate& b) { return a.cost < b.cost; });
    vector<Candidate> front;
    for (const Candidate& c : candidates) { if (front.empty() || c.fft.maxExp() > front.back().fft.maxExp()) { front.push_back(c); } }

    // Time them.  The shape's old entries are timed again too, unless this run just did:  their times may be from another version.
    vector<TuneEntry> updated = results;
    std::erase_if(updated, [&](const TuneEntry& e) { return e.fft.shape.spec() == shape.spec(); });
    bool anyTimed = false;
    optional<double> offset;          // the predictions are times with -time, which are higher
    set<string> seen;
    // A combination's settings:  the shape's, with the registers its carryFused and tailSquare were the fastest with
    auto const usesOf = [&](const FFTConfig& fft) {
      vector<KeyVal> ret = uses;
      u32 const m = variant_M(fft.variant);
      if (int const reg = cf.at({m, variant_W(fft.variant)}).reg; reg && fft.carry != CARRY_64) { ret.emplace_back("REGCF64", to_string(reg)); }
      if (int const reg = ts.at({m, variant_H(fft.variant)}).reg) { ret.emplace_back("REGTS64", to_string(reg)); }
      return ret;
    };
    // -tune variants alone:  the old entries it times again are not checked later
    CheckTimings const checks{checkTimings || timedSpecs.empty()};
    auto const timeEntry = [&](const FFTConfig& fft, const vector<KeyVal>& fftUses) {
      seen.insert(fft.spec());
      double const cost = timeConfig(exponent, shared, fft, {}, adjustedQuick, nullptr, fftUses);
      bool const isUseful = std::isfinite(cost) && TuneEntry{cost, fft, fftUses}.update(updated);
      anyTimed = anyTimed || std::isfinite(cost);
      log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', cost, fft.spec().c_str(), fft.maxExp());
      return cost;
    };
    for (const Candidate& c : front) {
      auto const it = std::ranges::find_if(old, [&](const TuneEntry& e) { return e.fft.spec() == c.fft.spec(); });
      // Not one that an FFT of another shape beats anyway
      if (it == old.end() && offset && !TuneEntry{(c.cost + *offset) * 0.99, c.fft, {}}.willUpdate(updated)) {
        log("  %6.1f %12s %9" PRIu64 " (predicted) would not earn an entry\n", c.cost + *offset, c.fft.spec().c_str(), c.fft.maxExp());
        continue;
      }
      // An entry from before this run keeps its settings
      double const cost = timeEntry(c.fft, it == old.end() || timedSpecs.contains(c.fft.spec()) ? usesOf(c.fft) : it->uses);
      if (!offset && std::isfinite(cost)) { offset = cost - c.cost; }
    }
    for (const TuneEntry& e : old) {
      if (seen.contains(e.fft.spec())) { continue; }
      if (timedSpecs.contains(e.fft.spec())) { e.update(updated); } else { timeEntry(e.fft, e.uses); }
    }
    if (!anyTimed) { continue; }
    results = std::move(updated);
    TuneEntry::writeTuneFile(results);
    for (const Candidate& c : front) {
      string const spec = c.fft.spec();
      if (std::ranges::none_of(old, [&](const TuneEntry& e) { return e.fft.spec() == spec; })) { added.insert(spec); }
    }
  }
  // Those that later shapes did not push out
  std::erase_if(added, [&](const string& spec) { return std::ranges::none_of(results, [&](const TuneEntry& e) { return e.fft.spec() == spec; }); });
  return added;
}

bool Tune::canTuneRegs() {
#ifdef CUDA_BACKEND
  return true;
#else
  cl_device_id const id = shared.context->deviceId();
  return isAmdGpu(id) && amdHasKernelInfo(id) && amdHonorsRegisterLimits(shared.context->get(), id);
#endif
}

void Tune::regTune(int quick, const vector<FFTShape>& onlyShapes, const set<string>* onlySpecs, u64 minExp, u64 maxExp) {
  // Where the register limits can't be tuned, the settings timed with the default registers still are (retuneEntry:  INPLACE,
  // NTT_WEIGHT_TABLE, TILE64/TILE32, WEAVE, MULTI_Q, WMUL);  the register limits and what is tuned together with them (TAIL_KERNELS) are not
  bool const canRegs = canTuneRegs();
  if (!canRegs) {
    // Only -tune regs says so
    if (!onlySpecs) { log("-tune regs: register limits are only tuned in the CUDA build and on AMD GPUs whose runtime reports VGPRs and whose compiler "
                            "applies amdgpu_waves_per_eu\n"); }
    for (const char* k : {"REGS", "TAIL_KERNELS"}) { retune.erase(k); }
    if (retune.empty()) { return; }
  }
  vector<TuneEntry> const entries = TuneEntry::readTuneFile(*shared.args);
  if (entries.empty()) {
    log("-tune regs: tune.txt has no entries to tune\n");
    return;
  }
  RegLimits const sm = canRegs ? regLimits(shared.context->deviceId()) : RegLimits{};
  if (!isNvidiaGpu(shared.context->deviceId())) { retune.erase("WEAVE"); }
  // Leave out what this build and GPU never tune:  L1CUDA and L2PERSIST are CUDA only and L2PERSIST needs persisting L2
#ifdef CUDA_BACKEND
  if (sm.maxPersistingL2 <= 0) { retune.erase("L2PERSIST"); }
#else
  retune.erase("L2PERSIST");
  retune.erase("L1CUDA");
#endif
  if (retune.empty()) {
    log("-tune regs: none of the selected settings are tuned on this GPU\n");
    return;
  }
  log("\n");
  if (!canRegs) {
    log("Tuning the settings of %stune.txt entries (not their register limits).\n", onlySpecs ? "new " : "");
  } else {
#ifdef CUDA_BACKEND
    log("Tuning register usage of %stune.txt entries.  Per SM: %d registers, %d threads, %d blocks, %d bytes shared memory.\n",
        onlySpecs ? "new " : "", sm.regsPerSM, sm.maxThreadsPerSM, sm.maxBlocksPerSM, sm.sharedPerSM);
#else
    log("Tuning register usage of %stune.txt entries.  Per SIMD: %d VGPRs (allocated by %d), %d waves; %d bytes LDS per CU.\n",
        onlySpecs ? "new " : "", sm.vgprs, sm.granule, sm.maxWaves, sm.ldsPerCU);
#endif
  }
  string keys;
  for (const string& k : retune) { keys += (keys.empty() ? "" : ", ") + k; }
  log("Retuning %s\n", keys.c_str());

  vector<TuneEntry> done;
  for (u32 i = 0; i < entries.size(); ++i) {
    const TuneEntry& e = entries[i];
    // The entries are sorted by max exponent, and each is used for the exponents above the max exponent of the one before it
    u64 const lowestExp = i ? entries[i - 1].fft.maxExp() + 1 : 0;
    bool const selected = (onlyShapes.empty() || std::ranges::any_of(onlyShapes, [&](const FFTShape& s) { return s.spec() == e.fft.shape.spec(); }))
                          && (!onlySpecs || onlySpecs->contains(e.fft.spec()))
                          && e.fft.maxExp() >= minExp && lowestExp <= maxExp;
    TuneEntry const entry = selected ? checkedEntry(retuneEntry(e, quick, sm, onlySpecs != nullptr), quick, sm) : e;
    if (std::isfinite(entry.cost)) {
      done.push_back(entry);
    } else if (onlySpecs) {
      log("%s fails its error check, removed from tune.txt\n", e.fft.spec().c_str());
    } else {
      log("%s fails its error check, its tune.txt entry is left as it was\n", e.fft.spec().c_str());
      done.push_back(e);
    }

    // Rewrite tune.txt after each entry: the entries done so far, and the rest as they were
    vector<TuneEntry> results;
    for (const TuneEntry& d : done) { d.update(results); }
    for (u32 j = i + 1; j < entries.size(); ++j) { entries[j].update(results); }
    TuneEntry::writeTuneFile(results);
  }
}

namespace {

// A kernel's occupancy as its registers set it.
// CUDA: the registers of a block are allocated per warp in units of 256, and occupancy changes where the blocks that fit in the SM's
// register file change.  k0 is the blocks per SM with the compiler's default registers, maxBlocks the most that the other limits
// (blocks, threads, shared memory per SM) allow.
// AMD: occupancy is in waves per SIMD, set by the VGPRs (allocated by the granule) and capped by the LDS the CU's workgroups need.
// k0 is the waves per SIMD with the compiler's default registers, maxBlocks the most waves the LDS and the SIMD allow.
struct Occupancy {
  int k0{};
  int maxBlocks{};
  int warps{};
  int maxRegs{};
  int regsPerSM{};
  int granule{};       // AMD only, 0 on CUDA

  // The most registers a thread can use with this many blocks per SM (AMD: waves per SIMD)
  [[nodiscard]] int regsFor(int blocks) const {
    if (granule) { return std::min(maxRegs, regsPerSM / blocks / granule * granule); }
    return std::min(maxRegs, regsPerSM / (blocks * warps) / 256 * 256 / 32);
  }

  // The blocks per SM (AMD: waves per SIMD) a kernel using this many registers gets
  [[nodiscard]] int blocksFor(int regs) const {
    if (granule) { return std::min(maxBlocks, regsPerSM / ((regs + granule - 1) / granule * granule)); }
    return std::min(maxBlocks, regsPerSM / ((regs * 32 + 255) / 256 * 256 * warps));
  }

  // Whether launch bounds of this many blocks can be tried.  One block per SM below the default occupancy was always slower.
  // REGxxxx values up to Gpu::REG_MAX_OCCUPANCY are launch bounds.
  // AMD: only more waves than the default (a minimum can't lower the occupancy); REGxxxx values up to REG_MAX_OCCUPANCY are waves per SIMD.
  [[nodiscard]] bool canTry(int blocks) const {
    int const most = std::min(maxBlocks, Gpu::REG_MAX_OCCUPANCY);
    if (granule) { return blocks > k0 && blocks <= most && regsFor(blocks) >= 32; }
    return blocks >= 1 && (blocks >= 2 || blocks == k0) && blocks <= most && regsFor(blocks) >= 24;
  }
};

#ifdef CUDA_BACKEND
RegLimits regLimits(cl_device_id) { return cudaSmLimits(); }

Occupancy occupancy(const KernelResources& r, const CudaSmLimits& sm) {
  Occupancy o{};
  if (r.threads <= 0 || r.regs <= 0) { return o; }
  o.warps = (r.threads + 31) / 32;
  o.maxRegs = std::min(255, sm.regsPerBlock / r.threads);
  o.regsPerSM = sm.regsPerSM;
  o.maxBlocks = std::min(sm.maxBlocksPerSM, sm.maxThreadsPerSM / r.threads);
  if (r.sharedBytes) { o.maxBlocks = std::min(o.maxBlocks, sm.sharedPerSM / (r.sharedBytes + sm.reservedSharedPerBlock)); }
  o.k0 = std::min(sm.regsPerSM / ((r.regs * 32 + 255) / 256 * 256 * o.warps), o.maxBlocks);
  return o;
}
#else
RegLimits regLimits(cl_device_id id) { return amdSimdLimits(id); }

Occupancy occupancy(const KernelResources& r, const AmdSimdLimits& l) {
  Occupancy o{};
  if (r.threads <= 0 || r.regs <= 0 || l.simdPerCU <= 0 || l.waveSize <= 0) { return o; }
  o.warps = (r.threads + l.waveSize - 1) / l.waveSize;
  o.maxRegs = l.maxRegs;
  o.regsPerSM = l.vgprs;
  o.granule = l.granule;
  o.maxBlocks = l.maxWaves;
  // The workgroups whose LDS fits in a CU, as waves per SIMD (e.g. 7 workgroups of 2 waves over 4 SIMDs: 3.5, so 3)
  if (r.sharedBytes) { o.maxBlocks = std::min(o.maxBlocks, l.ldsPerCU / r.sharedBytes * o.warps / l.simdPerCU); }
  o.k0 = std::min(l.vgprs / ((r.regs + l.granule - 1) / l.granule * l.granule), l.maxWaves);
  return o;
}
#endif

// The search for one kernel's best register limit.
// CUDA: launch bounds come first, as minimum blocks per SM: k0 (the default occupancy, which still compiles differently), k0 - 1 (more
// registers), k0 + 1 (less), and k0 + 2 if k0 + 1 was faster than k0.  Then, the maximum register count of the fastest of those
// occupancies (or of k0 if the default was fastest): a maximum register count compiles differently from launch bounds of the same
// occupancy, sometimes better.
// AMD: minimum waves per SIMD of k0 + 1, and k0 + 2 if k0 + 1 was faster.  On a Radeon VII fewer waves (amdgpu_waves_per_eu with a
// maximum) and an explicit VGPR count were slower, and so was more waves where LDS keeps the occupancy down: the compiler then only spills.
struct KernelSearch {
  Gpu::RegTunable base;
  Occupancy occ;
  int step = 0;
  map<int, double> us;              // the time of each candidate tried, by REGxxxx value
  int fwd = 0;                      // forwarded mode (fwdDir != 0, see Tune::regTuneEntry): the other TAIL_KERNELS choice's best occupancy
  int fwdDir = 0;
  optional<int> known{};            // the best setting of the same kernel in an earlier entry (see regId):  tried first
  bool knownTried = false, knownFailed = false;
  int within = INT_MAX;             // AMD: only try more waves where the kernel has at most this many registers too many for them (REG_NEAR)

  [[nodiscard]] bool amd() const { return occ.granule != 0; }

  // Whether more blocks (AMD: waves) than the default can be tried
  [[nodiscard]] bool canTryMore(int blocks) const { return occ.canTry(blocks) && (!amd() || base.res.regs - occ.regsFor(blocks) <= within); }

  // A forwarded candidate: two kernels (fwdDir > 0) look for more occupancy, so nothing below this kernel's own default
  [[nodiscard]] bool fwdOk(int blocks) const { return blocks >= 1 && occ.canTry(blocks) && (fwdDir < 0 || blocks >= occ.k0); }

  [[nodiscard]] double usOf(int v) const { auto it = us.find(v); return it == us.end() ? numeric_limits<double>::infinity() : it->second; }

  // The blocks per SM of the fastest launch bounds, or k0 if none beat the default
  [[nodiscard]] int bestBlocks() const {
    int best = occ.k0;
    double bestUs = base.usPerCall;
    for (auto [v, t] : us) { if (v <= Gpu::REG_MAX_OCCUPANCY && t < bestUs) { bestUs = t; best = v; } }
    return best;
  }

  // Whether the known setting can be tried.  On AMD one that can't be is an occupancy that the default already has.
  [[nodiscard]] bool canTryKnown() const { return *known && (*known > Gpu::REG_MAX_OCCUPANCY || occ.canTry(*known)); }

  // The next candidate to time, 0 when the search is done
  int next() {
    if (known && !fwdDir && !knownFailed) {
      if (!knownTried) {
        knownTried = true;
        if (canTryKnown()) { return *known; }
        if (*known == 0 || amd()) { return 0; }
      } else if (!canTryKnown() && (*known == 0 || amd())) {
        return 0;
      } else if (usOf(*known) < base.usPerCall * 1.003) {
        return 0;                   // a gain, or no difference beyond the noise
      }
      knownFailed = true;           // it is slower here (e.g. it spills):  the full search
    }
    int v;
    do { v = nextOfSearch(); } while (v && us.contains(v));
    return v;
  }

  int nextOfSearch() {
    if (fwdDir) {
      while (step < 3) {
        switch (step++) {
        case 0: if (fwdOk(fwd)) { return fwd; } break;
        case 1: if (fwdOk(fwd + fwdDir)) { return fwd + fwdDir; } break;
        case 2: if (fwdOk(fwd + 2 * fwdDir) && usOf(fwd + fwdDir) < std::min(usOf(fwd), base.usPerCall)) { return fwd + 2 * fwdDir; } break;
        }
      }
      return 0;
    }
    int const k0 = occ.k0;
    while (step < 5) {
      switch (step++) {
      case 0: if (!amd() && occ.canTry(k0)) { return k0; } break;
      case 1: if (!amd() && occ.canTry(k0 - 1)) { return k0 - 1; } break;
      case 2: if (canTryMore(k0 + 1)) { return k0 + 1; } break;
      case 3: if (canTryMore(k0 + 2) && usOf(k0 + 1) < std::min(usOf(k0), base.usPerCall)) { return k0 + 2; } break;
      case 4: if (int const regs = occ.regsFor(bestBlocks()); !amd() && regs > Gpu::REG_MAX_OCCUPANCY && !us.contains(regs)) { return regs; } break;
      }
    }
    return 0;
  }

  // What will be tried, for the log.  Empty if nothing.
  [[nodiscard]] string plan() const {
    int const k0 = occ.k0;
    string s;
    if (known && !fwdDir) {
      if (canTryKnown()) { return to_string(*known) + (*known > Gpu::REG_MAX_OCCUPANCY ? " registers" : amd() ? " waves" : " blocks") + ", the best for this kernel before"; }
      if (*known == 0 || amd()) { return ""; }
    }
    if (fwdDir) {
      for (int k : {fwd, fwd + fwdDir}) { if (fwdOk(k)) { s += (s.empty() ? "" : ", ") + to_string(k); } }
      if (s.empty()) { return ""; }
      if (fwdOk(fwd + 2 * fwdDir)) { s += " (" + to_string(fwd + 2 * fwdDir) + ")"; }
      return s + (amd() ? " waves" : " blocks");
    }
    if (amd()) {
      if (!canTryMore(k0 + 1)) { return ""; }
      s = to_string(k0 + 1);
      if (canTryMore(k0 + 2)) { s += " (" + to_string(k0 + 2) + ")"; }
      return s + " waves";
    }
    for (int k : {k0 - 1, k0, k0 + 1}) { if (occ.canTry(k)) { s += (s.empty() ? "" : ", ") + to_string(k); } }
    if (occ.canTry(k0 + 2)) { s += (s.empty() ? "(" : " (") + to_string(k0 + 2) + ")"; }
    if (!s.empty()) { s += " blocks"; }
    s += s.empty() ? "a register limit" : ", then a register limit";
    return s;
  }
};

int nearbyWaves([[maybe_unused]] const KernelResources& res, [[maybe_unused]] const RegLimits& sm) {
#ifdef CUDA_BACKEND
  return 0;
#else
  Occupancy const o = occupancy(res, sm);
  return o.k0 && o.canTry(o.k0 + 1) && res.regs - o.regsFor(o.k0 + 1) <= REG_NEAR ? o.k0 + 1 : 0;
#endif
}

// A candidate as "R regs ", "K blocks" or "W waves ", all 9 characters for lining up the log
string regValueName(int v, bool amd) {
  char buf[32];
  snprintf(buf, sizeof(buf), amd ? "%2d waves " : v <= Gpu::REG_MAX_OCCUPANCY ? "%2d blocks" : "%3d regs ", v);
  return buf;
}

} // namespace

// The settings selected by retune, in the order they depend on each other.  First MULTI_Q with (CUDA) L2PERSIST, then (CUDA) L1CUDA, with
// the default registers if those are tuned below.  Then those that change the kernels whose register limits are tuned: WMUL (as found for the
// type and width), INPLACE (the tiles apply to its in-place transforms), NTT_WEIGHT_TABLE, TILE64 and TILE32 (the in-place middle kernels'
// threads per block), WEAVE (nVidia: in-place layouts that replace the best INPLACE and tiles if faster), and LDSSWIZ_W/H (regs=long, and only where the device's local-memory limit drops LDSPAD), each timed with the
// compiler's default registers.  Then the register limits with TAIL_KERNELS and WMUL=1 (regTuneEntry), also when one of the first changed the
// kernels: the line's limits were tuned for the old ones.
// A setting not selected keeps its value on the line.  A setting is written to the line only where it differs from what the FFT gets without it
// (config.txt or the default), so that a later change of the default reaches the line.
TuneEntry Tune::retuneEntry(const TuneEntry& e, int quick, const RegLimits& sm, bool isNew) {
  Args* args = shared.args;
  int const requestedExponent = args->value("TUNE_EXP", 0);
  if (requestedExponent > 0 && (u64)requestedExponent > e.fft.maxExp()) { return e; }
  u64 const exponent = timingExp(primes, e.fft);              // timeConfig measures at TUNE_EXP, if given
  string const spec = e.fft.spec();
  TuneEntry out = e;

  auto lineValue = [&](const string& key) -> optional<int> {
    for (const KeyVal& kv : out.uses) { if (kv.first == key) { return atoi(kv.second.c_str()); } }
    return {};
  };
  auto setOnLine = [&](const string& key, int value, int without) {
    std::erase_if(out.uses, [&](const KeyVal& kv) { return kv.first == key; });
    if (value != without) { out.uses.emplace_back(key, to_string(value)); }
  };
  // The line's settings other than key
  auto usesBut = [&](const string& key) {
    vector<KeyVal> uses;
    for (const KeyVal& kv : out.uses) { if (kv.first != key) { uses.push_back(kv); } }
    return uses;
  };

#ifdef CUDA_BACKEND
  bool const isNvidiaBuild = true;
#else
  bool const isNvidiaBuild = false;
#endif
  // A new value of a setting that changes the kernels must win again with register limits (kernelsChanged below)
  bool kernelsChanged = false;
  // Some settings hardly depend on the variant of an FP64 shape:  the first variant that is tuned decides for the others (shapeSettings), each
  // of which still keeps its old line if that is faster (kernelsChanged).  L1CUDA and NTT_WEIGHT_TABLE (the NTTs' weights in carryFused) are
  // shared by all the variants.  The layout settings (INPLACE, the tiles, WEAVE) are about the middle kernels, so only by those with the same
  // middle variant:  on a TITAN V the WEAVE=4 of 512:9:1K:403 made 315, 414, 415 and 515 0.6% slower than their TILE64=16.
  string const shapeKey = e.fft.shape.spec(), layoutKey = shapeKey + ':' + to_string(variant_M(e.fft.variant));
  auto const isLayout = [](const string& key) { return key != "L1CUDA" && key != "NTT_WEIGHT_TABLE"; };
  // changesKernels:  false for a setting that only the host uses.  Without a register tune to follow such a value is timed with the line's
  // register limits.
  bool const oddWmul = isNvidiaBuild && retune.contains("WMUL");       // regTuneEntry tries WMUL=1 for an odd number of blocks
  bool const regs = retune.contains("REGS") || oddWmul || retune.contains("TAIL_KERNELS");
  // The times of the last search's values, empty if they were not timed
  map<int, double> searched;
  auto search = [&](const string& key, int builtIn, const vector<int>& values, const char* retuneKey = nullptr, bool changesKernels = true) {
    searched.clear();
    if (!retune.contains(retuneKey ? retuneKey : key)) { return; }
    int const without = args->value(key, builtIn);
    bool const defaultRegs = changesKernels || regs;
    if (shareRegs && e.fft.FFT_FP64) {
      if (auto it = shapeSettings.find(isLayout(key) ? layoutKey : shapeKey); it != shapeSettings.end() && it->second.contains(key)) {
        int const fromShape = it->second.at(key), old = lineValue(key).value_or(without);
        log("%-18s %s=%d, as for the shape's other variants%s\n", spec.c_str(), key.c_str(), fromShape,
            isLayout(key) ? " with this middle digit" : "");
        setOnLine(key, fromShape, without);
        // As for a value timed here, the new kernels have to beat the line's old ones (WEAVE:  see below where it is tuned)
        if (fromShape != old && changesKernels) { kernelsChanged = true; }
        if (!defaultRegs && fromShape != old) {
          double const cost = timeConfig(exponent, shared, e.fft, {}, quick, nullptr, out.uses);
          if (std::isfinite(cost)) { out.cost = cost; }
        }
        return;
      }
    }
    // WEAVE was taken off the line to tune INPLACE and the tiles (below):  the one it had
    int current = lineValue(key).value_or(without);
    if (key == "WEAVE") {
      current = without;
      for (const KeyVal& kv : e.uses) { if (kv.first == key) { current = atoi(kv.second.c_str()); } }
    }
    vector<KeyVal> const uses = usesBut(key);
    double bestCost = numeric_limits<double>::infinity();
    int best = current;
    string times;
    for (int v : values) {
      vector<KeyVal> with{{key, to_string(v)}};
      if (defaultRegs) { with.emplace_back("NOREG", "1"); }
      double const cost = timeConfig(exponent, shared, e.fft, with, quick, nullptr, uses);
      char buf[48];
      snprintf(buf, sizeof(buf), "%s%d: %.1f", times.empty() ? "" : ", ", v, cost);
      times += buf;
      searched[v] = cost;
      if (cost < bestCost) { bestCost = cost; best = v; }
    }
    log("%-18s %s %s us/iter%s: %s=%d%s\n", spec.c_str(), key.c_str(), times.c_str(), defaultRegs ? " (default registers)" : "", key.c_str(),
        best, best != current ? ", changed" : "");
    if (best != current && changesKernels) { kernelsChanged = true; }
    if (!defaultRegs && std::isfinite(bestCost)) { out.cost = bestCost; }
    setOnLine(key, best, without);
  };

  log("\n");
  TuneEntry const original = e;
  // MULTI_Q (FFTs with more than one number type) and, in the CUDA build on a GPU with persisting L2, L2PERSIST (0 or 1, the main data
  // buffer).  Both are about what stays in the L2 cache, and they interact (RTX 5080, type 1 512:7:512: MULTI_Q=1 was only faster with
  // L2PERSIST=1), so all their combinations are timed.  First, as the settings below and the register limits depend on MULTI_Q:  it changes the
  // kernel that runs before each one and what that leaves in the L2 (TITAN V, type 1 512:8:512: TILE32=8 was 1.2% slower with MULTI_Q=1, 0.2%
  // without).  FP32+M31+M61 (three number types) where MULTI_Q=1 won is timed once more
  // with MULTI_Q=2 (a queue for each number type, see the Gpu constructor) and the winner's L2PERSIST:  2 adds to what 1 does, so it
  // is not tried where 0 won (RTX 5080, 4:512:6:512: MULTI_Q=1 224.6 us/iter, 2 220.9, both with L2PERSIST=1).  The winner of an FFT
  // whose data (FFT size times 4 to 16 bytes) is well under (at most half) or well over (at least twice) the L2 is remembered for the
  // rest of the tune and used untimed for the FFTs on the same side (one number type apart from more), except that an FFT at twice the
  // remembered ratio over the L2 or more is timed again (a TITAN V, far over its L2, wants MULTI_Q=1; a 5080 at 1.5 times its L2
  // wants 0).  The FFTs with two and three number types share what is remembered (both split their data evenly by bytes over two
  // queues with MULTI_Q=1:  one type each, or FP32 and GF31 against GF61), with a 2 kept as 1, and whether 2 beat 1 is remembered
  // for FP32+M31+M61 on its own (thirdQueueChoices):  one that uses a remembered 1 before that is known times 1 and 2.
  {
    u32 types = 0, bytesPerWord = 0;
    if (e.fft.FFT_FP64) { ++types; bytesPerWord += 8; }
    if (e.fft.FFT_FP32) { ++types; bytesPerWord += 4; }
    if (e.fft.NTT_GF61) { ++types; bytesPerWord += 8; }
    if (e.fft.NTT_GF31) { ++types; bytesPerWord += 4; }
    bool const multiPart = types > 1;
    vector<int> const mqValues = multiPart && retune.contains("MULTI_Q") ? vector{0, 1} : vector<int>{};
    vector<int> l2Values;
#ifdef CUDA_BACKEND
    if (retune.contains("L2PERSIST") && sm.maxPersistingL2 > 0) { l2Values = {0, 1}; }
#endif
    if (!mqValues.empty() || !l2Values.empty()) {
      int const mqWithout = args->value("MULTI_Q", 0), l2Without = args->value("L2PERSIST", 0);
      int const mqCurrent = lineValue("MULTI_Q").value_or(mqWithout), l2Current = lineValue("L2PERSIST").value_or(l2Without);
      u64 const l2Size = getL2CacheSize(shared.context->deviceId());
      double const ratio = l2Size ? double(e.fft.size()) * bytesPerWord / l2Size : 0;
      bool const under = l2Size && ratio <= 0.5, over = l2Size && ratio >= 2;
      auto const known = l2Choices.find({multiPart, over});
      // The line's other settings
      vector<KeyVal> uses;
      for (const KeyVal& kv : out.uses) { if (kv.first != "MULTI_Q" && kv.first != "L2PERSIST") { uses.push_back(kv); } }
      int mq = mqCurrent, l2 = l2Current;
      // The keys timed, for the log
      bool const bothKeys = !mqValues.empty() && !l2Values.empty();
      auto const names = [&] { return bothKeys ? string("MULTI_Q/L2PERSIST") : mqValues.empty() ? string("L2PERSIST") : string("MULTI_Q"); };
      auto const chosen = [&] {
        return (mqValues.empty() ? string() : "MULTI_Q=" + to_string(mq)) + (bothKeys ? " " : "")
               + (l2Values.empty() ? string() : "L2PERSIST=" + to_string(l2));
      };
      if ((under || over) && known != l2Choices.end() && (under || ratio < 2 * known->second.ratio)) {
        if (!mqValues.empty()) { mq = known->second.multiQ; }
        if (!l2Values.empty()) { l2 = known->second.l2persist; }
        bool timed = false;
        // FP32+M31+M61 where 1 is remembered:  2 if it beat 1 for one on the same side, else 1 and 2 are timed
        if (types == 3 && !mqValues.empty() && mq == 1) {
          auto const third = thirdQueueChoices.find(over);
          if (third != thirdQueueChoices.end() && (under || ratio < 2 * third->second.ratio)) {
            if (third->second.wins) { mq = 2; }
          } else {
            double bestCost = numeric_limits<double>::infinity();
            string times;
            for (int m : {1, 2}) {
              vector<KeyVal> with{{"MULTI_Q", to_string(m)}, {"L2PERSIST", to_string(l2)}};
              if (regs) { with.emplace_back("NOREG", "1"); }
              double const cost = timeConfig(exponent, shared, e.fft, with, quick, nullptr, uses);
              char buf[48];
              snprintf(buf, sizeof(buf), "%s%d: %.1f", times.empty() ? "" : ", ", m, cost);
              times += buf;
              if (cost < bestCost) { bestCost = cost; mq = m; }
            }
            log("%-18s MULTI_Q %s us/iter%s: MULTI_Q=%d\n", spec.c_str(), times.c_str(), regs ? " (default registers)" : "", mq);
            if (std::isfinite(bestCost)) {
              thirdQueueChoices[over] = {mq == 2, ratio};
              if (!regs) { out.cost = bestCost; }
              timed = true;
            }
          }
        }
        log("%-18s data %.2f times the L2: %s, as the FFT %s the L2 at %.2f\n", spec.c_str(), ratio, chosen().c_str(),
            under ? "under" : "over", known->second.ratio);
        // The line's cost was for its old settings:  without a register tune to follow, time the new ones
        if (!regs && !timed) {
          double const cost = timeConfig(exponent, shared, e.fft, {{"MULTI_Q", to_string(mq)}, {"L2PERSIST", to_string(l2)}}, quick, nullptr,
                                         uses);
          if (std::isfinite(cost)) { out.cost = cost; }
        }
      } else {
        vector<int> const mqs = mqValues.empty() ? vector{mqCurrent} : mqValues, l2s = l2Values.empty() ? vector{l2Current} : l2Values;
        double bestCost = numeric_limits<double>::infinity();
        string times;
        for (int m : mqs) {
          for (int p : l2s) {
            // Default registers when they are tuned next, else the line's
            vector<KeyVal> with{{"MULTI_Q", to_string(m)}, {"L2PERSIST", to_string(p)}};
            if (regs) { with.emplace_back("NOREG", "1"); }
            double const cost = timeConfig(exponent, shared, e.fft, with, quick, nullptr, uses);
            char buf[64];
            if (bothKeys) {
              snprintf(buf, sizeof(buf), "%s%d/%d: %.1f", times.empty() ? "" : ", ", m, p, cost);
            } else {
              snprintf(buf, sizeof(buf), "%s%d: %.1f", times.empty() ? "" : ", ", mqValues.empty() ? p : m, cost);
            }
            times += buf;
            if (cost < bestCost) { bestCost = cost; mq = m; l2 = p; }
          }
        }
        // FP32+M31+M61 where MULTI_Q=1 won:  MULTI_Q=2, with the winner's L2PERSIST
        if (types == 3 && !mqValues.empty() && mq == 1) {
          vector<KeyVal> with{{"MULTI_Q", "2"}, {"L2PERSIST", to_string(l2)}};
          if (regs) { with.emplace_back("NOREG", "1"); }
          double const cost = timeConfig(exponent, shared, e.fft, with, quick, nullptr, uses);
          char buf[64];
          if (bothKeys) {
            snprintf(buf, sizeof(buf), ", 2/%d: %.1f", l2, cost);
          } else {
            snprintf(buf, sizeof(buf), ", 2: %.1f", cost);
          }
          times += buf;
          bool const wins = cost < bestCost;
          if (wins) { bestCost = cost; mq = 2; }
          if ((under || over) && std::isfinite(cost)) { thirdQueueChoices[over] = {wins, ratio}; }
        }
        char size[48];
        snprintf(size, sizeof(size), l2Size ? "data %.2f times the L2" : "L2 size unknown", ratio);
        log("%-18s %s; %s %s us/iter%s: %s\n", spec.c_str(), size, names().c_str(), times.c_str(), regs ? " (default registers)" : "",
            chosen().c_str());
        if (std::isfinite(bestCost)) {
          if (under || over) { l2Choices[{multiPart, over}] = {std::min(mq, 1), l2, ratio}; }
          if (!regs) { out.cost = bestCost; }
        }
      }
      if (!mqValues.empty()) { setOnLine("MULTI_Q", mq, mqWithout); }
      if (!l2Values.empty()) { setOnLine("L2PERSIST", l2, l2Without); }
    }
  }

  // The best one depends on the FFT:  on an RTX 5080 3 was 1 to 2% faster than 0 for 4:512:6:512, and 1.5% slower for 1:512:7:512
  search("L1CUDA", 0, {0, 1, 3}, nullptr, false);
  if (retune.contains("WMUL") && !args->usedOnCommandLine("WMUL")) {
    int const without = args->value("WMUL", 2), current = lineValue("WMUL").value_or(without), best = bestWmul(e.fft, quick, out.uses);
    // An entry that was just timed has it already.  Widths of 1K and 4K run with at most 2 and 1.
    int const most = e.fft.shape.width >= 4096 ? 1 : e.fft.shape.width >= 1024 ? 2 : 4;
    if (std::min(best, most) != std::min(current, most)) {
      log("%-18s WMUL=%d, was %d\n", spec.c_str(), best, current);
      setOnLine("WMUL", best, without);
      // regTuneEntry tries 1 in place of 2 anyway
      kernelsChanged = !(isNvidiaBuild && best == 2 && current == 1);
    }
  }
  int const defaultInPlace = int(Gpu::defaultInplace(shared.context->deviceId()));
  // WEAVE replaces INPLACE and the tiles.  So if it is tuned, they are tuned without it and then it is timed against the best of them.
  // If it is not tuned but on, they have no effect and are not tuned.
  bool const cmdlineLayout = std::ranges::any_of(std::initializer_list<const char*>{"WEAVE", "INPLACE", "INPLACE64", "INPLACE32", "TILE64", "TILE32"},
                                                 [&](const char* key) { return args->usedOnCommandLine(key); });
  bool const tuneWeave = retune.contains("WEAVE") && isNvidiaGpu(shared.context->deviceId()) && !cmdlineLayout
                         && !args->value("L2_STRIPING", 0) && !args->value("MSPLIT", 0);
  int const weaveWithout = args->value("WEAVE", 0), oldWeave = lineValue("WEAVE").value_or(weaveWithout);
  int const oldWeightTable = lineValue("NTT_WEIGHT_TABLE").value_or(args->value("NTT_WEIGHT_TABLE", 0));
  bool const changedBefore = kernelsChanged;
  if (tuneWeave) { setOnLine("WEAVE", 0, weaveWithout); }
  bool const tuneInplace = tuneWeave || !oldWeave;
  if (tuneInplace) {
    search("INPLACE", defaultInPlace, valuesToTime(e.fft, "INPLACE"));
    recordLosses(e.fft, "INPLACE", searched);
  }
  bool const inPlace = lineValue("INPLACE").value_or(args->value("INPLACE", defaultInPlace)) != 0;
  if (!inPlace) { std::erase_if(out.uses, [](const KeyVal& kv) { return kv.first == "TILE64" || kv.first == "TILE32"; }); }
  if (e.fft.NTT_GF31 || e.fft.NTT_GF61) { search("NTT_WEIGHT_TABLE", 0, {0, 1, 2}); }
  // The larger tile wins for all but the smallest FFTs on AMD, and for most types on nVidia.  Once it has won a few times in a row for an FFT type
  // it is used untimed for the larger FFTs of that type.  The smaller one winning says nothing about larger FFTs (Radeon VII, FP64:  8 won
  // the first five, up to 256:5:256, and then never again, 16 being up to 10% faster).
  bool const amd = isAmdGpu(shared.context->deviceId());
  auto const searchTile = [&](const string& key, int builtIn) {
    if (!retune.contains(key)) { return; }
    int& wins = tileWins[key + ':' + to_string(int(e.fft.shape.fft_type))];
    if (fast && wins >= (amd ? 2 : 3)) {
      int const without = args->value(key, builtIn);
      if (lineValue(key).value_or(without) != 16) { kernelsChanged = true; }
      setOnLine(key, 16, without);
      return;
    }
    search(key, builtIn, {8, 16});
    if (searched.size() == 2) { wins = searched.at(16) < searched.at(8) ? wins + 1 : 0; }
    if (fast && wins == (amd ? 2 : 3)) { log("%-18s %s=16 won %d times in a row, using it for the larger FFTs of this type\n", "", key.c_str(), wins); }
  };
  if (tuneInplace && inPlace && (e.fft.FFT_FP64 || e.fft.NTT_GF61)) { searchTile("TILE64", amd ? 16 : 8); }     // the defaults as base.cl
  if (tuneInplace && inPlace && (e.fft.FFT_FP32 || e.fft.NTT_GF31)) { searchTile("TILE32", 16); }
  if (tuneWeave) {
    search("WEAVE", 0, valuesToTime(e.fft, "WEAVE"));
    recordLosses(e.fft, "WEAVE", searched);
    int const weave = lineValue("WEAVE").value_or(weaveWithout);
    if (weave) { std::erase_if(out.uses, [](const KeyVal& kv) { return Args::isLayoutKey(kv.first); }); }
    // Each search compared with a line without its WEAVE
    if (oldWeave) {
      kernelsChanged = changedBefore || weave != oldWeave
                       || lineValue("NTT_WEIGHT_TABLE").value_or(args->value("NTT_WEIGHT_TABLE", 0)) != oldWeightTable;
    }
  }
  if (retune.contains("LDSSWIZ")) {
    Gpu::LdsSwizzleEligible const swiz = Gpu::ldsSwizzleEligible(*args, shared.context->deviceId(), e.fft, out.uses);
    if (swiz.w) { search("LDSSWIZ_W", 0, {0, 1}, "LDSSWIZ"); }
    if (swiz.h) { search("LDSSWIZ_H", 0, {0, 1}, "LDSSWIZ"); }
  }

  // The new kernels won with the compiler's default registers, which flatters a setting that saves registers (on a TITAN V
  // NTT_WEIGHT_TABLE=1 was 7% faster so, but no faster once the limits were tuned).  So new settings with their own register limits have to
  // beat the old ones with theirs: the line's, or for new kernels retuned if the register limits are selected.  So do new register limits
  // alone:  they were only compared with the compiler's default registers.
  // Where the register limits can't be tuned (see regTune), both sides are timed with the default registers.  The fast tune times the
  // old settings with the registers the line has.
  bool const canRegs = canTuneRegs();
  TuneEntry changed = out;
  bool const tuned = kernelsChanged ? canRegs : regs;
  if (tuned) { changed = regTuneEntry(out, quick, sm); }
  auto const sorted = [](vector<KeyVal> uses) { std::ranges::sort(uses); return uses; };
  bool const sameLine = sorted(changed.uses) == sorted(original.uses);
  if (kernelsChanged || (!isNew && !sameLine)) {
    if (!tuned) { changed.cost = timeConfig(exponent, shared, e.fft, {}, quick, nullptr, changed.uses); }
    TuneEntry kept = original;
    if (kernelsChanged && regs && canRegs && !fast) {
      kept = regTuneEntry(original, quick, sm);
    } else {
      kept.cost = timeConfig(exponent, shared, e.fft, {}, quick, nullptr, original.uses);
    }
    bool const change = std::isfinite(changed.cost) && !(kept.cost <= changed.cost);
    // An entry that this run added has no old settings to speak of, only those it was first timed with
    if (!isNew) {
      log("%-18s Comparing to current tune.txt entry: %s\n", spec.c_str(), settingsText(original.uses).c_str());
      log("%-18s %.1f us/iter with the new settings, %.1f with the old: %s\n", spec.c_str(), changed.cost, kept.cost,
          change ? "changed to new settings" : "kept old settings");
    } else if (!change) {
      log("%-18s %.1f us/iter with these settings, %.1f without: not used\n", spec.c_str(), changed.cost, kept.cost);
    }
    out = change ? changed : kept;
  } else {
    if (!isNew) { log("%-18s The same settings as the current tune.txt entry\n", spec.c_str()); }
    out = changed;
  }
  if (shareRegs && e.fft.FFT_FP64) {
    for (auto [key, builtIn] : {pair{"INPLACE", defaultInPlace}, pair{"TILE64", isAmdGpu(shared.context->deviceId()) ? 16 : 8}, pair{"TILE32", 16},
                                pair{"WEAVE", 0}, pair{"NTT_WEIGHT_TABLE", 0}, pair{"L1CUDA", 0}}) {
      // Only the first variant's:  a later one that kept its old line does not change them
      if (retune.contains(key)) {
        shapeSettings[isLayout(key) ? layoutKey : shapeKey].try_emplace(key, lineValue(key).value_or(args->value(key, builtIn)));
      }
    }
  }

  return out;
}

// The INPLACE and WEAVE values are tracked by FFT type and height, and middle 16 apart from the others:  on a Radeon Pro VII INPLACE=0 is 5 to 6%
// slower than 3 for 512:15:512, and 10 to 11% faster for 512:16:512.  In the logs of a Radeon VII (72 FFTs), a Radeon Pro VII, a TITAN V and an
// RTX 5080 the height said more about which one wins than the width did, and there are too few FFTs of each width and height to track both.
// A value that was at least INPLACE_LOSS slower than the best INPLACE_LOSSES times in a row is no longer timed, but at least two are, and always
// WEAVE=0 (the best INPLACE and tiles).
constexpr double INPLACE_LOSS = 0.03;
constexpr int INPLACE_LOSSES = 3;

map<int, int>& Tune::lossesOf(const FFTConfig& fft, const string& setting) {
  string const key = setting + ':' + to_string(int(fft.shape.fft_type)) + ':' + to_string(fft.shape.height) + (fft.shape.middle == 16 ? ":16" : "");
  auto const [it, isNew] = losses.try_emplace(key);
  if (isNew && setting == "INPLACE") {
    // The usual losers need to lose only once:  1 and 2 on wave64 AMD, 2 on nVidia
    cl_device_id const id = shared.context->deviceId();
    if (isNvidiaGpu(id)) { it->second = {{2, INPLACE_LOSSES - 1}}; }
    if (isAmdGpu(id) && getAmdWavefrontWidth(id) == 64) { it->second = {{1, INPLACE_LOSSES - 1}, {2, INPLACE_LOSSES - 1}}; }
  }
  return it->second;
}

vector<int> Tune::valuesToTime(const FFTConfig& fft, const string& setting) {
  bool const weave = setting == "WEAVE";
  vector<int> const all = weave ? vector{0, 1, 2, 3, 4} : inplaceOnly ? vector{1, 2, 3} : vector{0, 1, 2, 3};
  if (!fast) { return all; }
  map<int, int>& losses = lossesOf(fft, setting);
  vector<int> order = all;
  std::ranges::stable_sort(order, {}, [&](int v) { return losses[v]; });
  vector<int> ret;
  for (int const v : all) { if (losses[v] < INPLACE_LOSSES || v == order[0] || v == order[1] || (weave && v == 0)) { ret.push_back(v); } }
  return ret;
}

void Tune::recordLosses(const FFTConfig& fft, const string& setting, const map<int, double>& costs) {
  double best = numeric_limits<double>::infinity();
  for (const auto& [v, cost] : costs) { best = std::min(best, cost); }
  if (!fast || !std::isfinite(best)) { return; }
  map<int, int>& losses = lossesOf(fft, setting);
  for (const auto& [v, cost] : costs) {
    if (setting == "WEAVE" && v == 0) { continue; }
    int& n = losses[v];
    n = cost < best * (1 + INPLACE_LOSS) ? 0 : n + 1;
    if (n == INPLACE_LOSSES) { log("%-18s %s=%d keeps losing by %g%% or more, no longer timing it for FFTs like this\n", "", setting.c_str(), v, INPLACE_LOSS * 100); }
  }
}

// The fast tune times without the error check (see checkTimings), so the entry it arrives at is timed once more with it, which gives the cost for
// tune.txt.  Settings that fail it (they compute wrongly on this GPU or driver) are tuned again from the start with every timing checked.
// The cost is infinite if the FFT fails that too.
TuneEntry Tune::checkedEntry(const TuneEntry& e, int quick, const RegLimits& sm) {
  if (!fast || checkTimings) { return e; }
  CheckTimings const checks{true};
  auto const check = [&](TuneEntry x) {
    x.cost = timeConfig(timingExp(primes, x.fft), shared, x.fft, {}, quick, nullptr, x.uses);
    return x;
  };
  TuneEntry const ret = check(e);
  if (std::isfinite(ret.cost)) {
    log("%-18s %.1f us/iter, checked\n", e.fft.spec().c_str(), ret.cost);
    return ret;
  }
  log("%s fails its error check with these settings.  Tuning it again, checking every timing.\n", e.fft.spec().c_str());
  TuneEntry plain{e.cost, e.fft, wmulUses(e.fft, quick)};
  if (retune.empty()) { return check(plain); }
  // Nothing remembered from unchecked timings
  fast = false;
  knownRegs.clear();
  shapeSettings.clear();
  TuneEntry const again = retuneEntry(plain, quick, sm, true);
  fast = true;
  return check(again);
}

TuneEntry Tune::regTuneEntry(const TuneEntry& e, int quick, const RegLimits& sm, bool tailOnly, const map<string, int>* fwdOcc, int fwdDir) {
  Args* args = shared.args;
  int const requestedExponent = args->value("TUNE_EXP", 0);
  if (requestedExponent > 0 && (u64)requestedExponent > e.fft.maxExp()) return e;
  u64 const exponent = requestedExponent > 0 ? (u64)requestedExponent : timingExp(primes, e.fft);
  string const spec = e.fft.spec();

#ifdef CUDA_BACKEND
  bool const amd = false;
#else
  bool const amd = true;
#endif

  // The line's settings other than the register limits apply to every timing.  On CUDA WMUL=1 may replace WMUL=2 (see below).
  // tailOnly keeps WMUL and the other kernels' register limits (fixed) and searches only the tail kernels'.
  vector<KeyVal> uses;
  map<string, string> fixed;
  for (const KeyVal& kv : e.uses) {
    if (!Args::isRegisterKey(kv.first)) {
      uses.push_back(kv);
    } else if (tailOnly && !kv.first.starts_with("REGTS")) {
      fixed[kv.first] = kv.second;
    }
  }
  // The register settings a kernel has when not searched or not won: the compiler's default, or with tailOnly the fixed ones
  auto defaultOf = [&](const string& key) { auto it = fixed.find(key); return it == fixed.end() ? string("-1") : it->second; };
  // The baseline: the compiler's default registers, or with tailOnly the fixed ones and the tail kernels at the compiler's default
  vector<KeyVal> baseConf{{"NOREG", "1"}};
  if (tailOnly) {
    baseConf = {{"NOREG", "0"}, {"REGTS64", "-1"}, {"REGTS32", "-1"}, {"REGTS31", "-1"}, {"REGTS61", "-1"}};
    baseConf.insert(baseConf.end(), fixed.begin(), fixed.end());
  }

  // One timing with per-kernel profiling.  Empty if the GPU can't run it.  wmul, if given, receives the WMUL it ran with.
  auto timeKernels = [&](const vector<KeyVal>& regConf, u32* wmul = nullptr) -> vector<Gpu::RegTunable> {
    if (Signal::stopRequested()) { throw "stop requested"; }     // as in timeConfig
    try {
      auto gpu = Gpu::make(exponent, shared, e.fft, regConf, false, uses);
      if (wmul) { *wmul = gpu->effectiveWmul(); }
      bool const ok = std::isfinite(gpu->timePRP(quick, checkTimings));
      anyCandidateRan = true;
      if (!ok) { return {}; }
      return gpu->regTunables();
    } catch (const std::exception& ex) {
      log("%s failed: %s\n", spec.c_str(), ex.what());
    } catch (const string& mes) {
      log("%s failed: %s\n", spec.c_str(), mes.c_str());
    }
    checkGpuCanRun(exponent, shared, e.fft, regConf.empty() && uses.empty());
    return {};
  };

  log("\n");
  if (tailOnly) {
    string tk;
    for (const KeyVal& kv : uses) { if (kv.first == "TAIL_KERNELS") { tk = kv.second; } }
    int const tkv = atoi(tk.c_str());
    if (tkv % 2) { tk += '/' + to_string(tkv + 10); }      // the search with 1 or 3 serves 11 or 13 too
    log("Tuning %s with TAIL_KERNELS=%s (tail kernels only)\n", spec.c_str(), tk.c_str());
  } else {
    log("Tuning %s\n", spec.c_str());
  }
  bool const oldProfile = args->profile;
  args->profile = true;
  vector<KernelSearch> searches;
  vector<string> allKeys;             // every kernel's key: those not searched stay at the compiler's default
  vector<string> defaultCapKeys;      // AMD: the kernels that have a cap of their own without a REGxxxx value
  map<string, int> tailOcc;           // each tail kernel's occupancy with its best setting, for the other TAIL_KERNELS choices
  // What determines a kernel's code and how it runs, so that entries with the same can share its register limit.  The FP64 variants 3 to 5
  // differ only in how many of their trig values they load, and count as the same on nVidia.  On AMD that changes the registers they use by enough
  // to change the occupancy (Radeon VII, carryFused of width 512:  49 to 77 VGPRs), as does a Good-Thomas middle, by middle.
  auto const useValue = [&](const string& key, int dflt) {
    for (const KeyVal& kv : uses) { if (kv.first == key) { return atoi(kv.second.c_str()); } }
    return args->value(key, dflt);
  };
  u32 wmul = 0;
  auto const regId = [&](const string& key) {
    FFTShape const& shape = e.fft.shape;
    auto const same = [&](u32 variant) { return !e.fft.FFT_FP64 ? 0 : amd ? int(variant) : int(std::min(variant, 3u)); };
    string id = key + ':' + to_string(int(shape.fft_type)) + ':' + to_string(useValue("MULTI_Q", 0)) + ':' + to_string(shape.isPfa());
    auto const add = [&](int v) { id += ':' + to_string(v); };
    if (amd) { add(e.fft.isPfa() ? int(shape.middle) : 0); add(useValue("INPLACE", -1)); }
    if (key.starts_with("REGCF")) {
      for (int v : {int(shape.width), same(variant_W(e.fft.variant)), int(e.fft.carry), int(wmul), int(args->radix8At256(false))}) { add(v); }
    } else if (key.starts_with("REGTS")) {
      for (int v : {int(shape.height), key == "REGTS64" ? same(variant_H(e.fft.variant)) : 0, useValue("TAIL_KERNELS", 2), int(args->radix8At256(true))}) { add(v); }
    } else {
      for (int v : {int(shape.width), int(shape.middle), int(shape.height), int(variant_M(e.fft.variant)), useValue("INPLACE", -1), useValue("TILE64", -1),
                    useValue("TILE32", -1), useValue("WEAVE", 0)}) { add(v); }
    }
    return id;
  };
  for (const Gpu::RegTunable& t : timeKernels(baseConf, &wmul)) {
    if (tailOnly && !t.key.starts_with("REGTS")) { allKeys.push_back(t.key); continue; }
    allKeys.push_back(t.key);
    if (t.defaultCap) { defaultCapKeys.push_back(t.key); }
    KernelSearch k{t, occupancy(t.res, sm), 0, {}};
    if (fast) { k.within = REG_NEAR; }
    if (t.key.starts_with("REGTS")) { tailOcc[t.key] = k.occ.k0; }
    if (fwdOcc && fwdDir) {
      auto const it = fwdOcc->find(t.key);
      if (it == fwdOcc->end()) { continue; }
      k.fwd = it->second;
      k.fwdDir = fwdDir;
    }
    if (shareRegs && !tailOnly) { if (auto const it = knownRegs.find(regId(t.key)); it != knownRegs.end()) { k.known = it->second; } }
    string const plan = k.occ.k0 ? k.plan() : "";
    if (amd) {
      log("%-18s%3d VGPRs, %d waves, %d threads, %d bytes LDS:%6.1f us.  %s%s\n", t.kernelName.c_str(), t.res.regs, k.occ.k0,
          t.res.threads, t.res.sharedBytes, t.usPerCall, plan.empty() ? "Nothing to try" : "Will try ", plan.c_str());
    } else {
      log("%-18s%3d regs, %d threads, %d bytes shared:%6.1f us.  %s%s\n", t.kernelName.c_str(), t.res.regs, t.res.threads,
          t.res.sharedBytes, t.usPerCall, plan.empty() ? "Nothing to try" : "Will try ", plan.c_str());
    }
    // carryFused stays for WMUL=1, which its known setting says nothing about
    if (!plan.empty() || (k.known && !amd && t.key.starts_with("REGCF"))) { searches.push_back(std::move(k)); }
  }

  // Each pass times every kernel's next candidate, those whose search is done at the compiler's default
  while (true) {
    map<string, string> m{{"NOREG", "0"}};
    for (const string& key : allKeys) { m[key] = defaultOf(key); }
    vector<int> trying(searches.size());
    for (size_t i = 0; i < searches.size(); ++i) {
      trying[i] = searches[i].next();
      if (trying[i]) { m[searches[i].base.key] = to_string(trying[i]); }
    }
    vector<KeyVal> const conf(m.begin(), m.end());
    if (std::ranges::all_of(trying, [](int v) { return v == 0; })) { break; }

    vector<Gpu::RegTunable> const times = timeKernels(conf);
    for (size_t i = 0; i < searches.size(); ++i) {
      if (!trying[i]) { continue; }
      for (const Gpu::RegTunable& t : times) {
        if (t.key != searches[i].base.key) { continue; }
        searches[i].us[trying[i]] = t.usPerCall;
        char got[32];
        snprintf(got, sizeof(got), "%3d regs%s:", t.res.regs, t.res.localBytes ? " (spills)" : "");
        log("%-18s Trying %s -> got %-19s %6.1f us\n", t.kernelName.c_str(), regValueName(trying[i], amd).c_str(), got, t.usPerCall);
      }
    }
  }
  // Each kernel's best: any improvement in its time wins.  0 is the compiler's default.
  vector<int> bestValue(searches.size(), 0);
  vector<double> bestUs(searches.size());
  for (size_t i = 0; i < searches.size(); ++i) {
    bestUs[i] = searches[i].base.usPerCall;
    for (auto [v, t] : searches[i].us) { if (t < bestUs[i]) { bestUs[i] = t; bestValue[i] = v; } }
    const KernelSearch& k = searches[i];
    if (k.base.key.starts_with("REGTS")) {
      int const v = bestValue[i];
      tailOcc[k.base.key] = v == 0 ? k.occ.k0 : v <= Gpu::REG_MAX_OCCUPANCY ? v : k.occ.blocksFor(v);
    }
  }

  // WMUL=1 halves carryFused's threads per block, so it can run an odd number of blocks per SM: an occupancy WMUL=2 can't have.
  // (bestWmul found WMUL=2 to be the best for this width, but with the compiler's default registers.)
  // Try launch bounds of 2 * lbcf + 1 blocks with WMUL=1, lbcf being the best blocks per SM with WMUL=2.  A failure is remembered for
  // the rest of the tune, for the FFTs with the same carryFused (FFT type, width, width variant, carry) and the same lbcf: on the
  // TITAN V most fail, and this saves their pass.  A success is timed again for each FFT, the decision needs its per-kernel time.
  bool wmul1Wins = false;
  int wmul1Blocks = 0;
  double wmul1Us = 0;
  size_t const cf = std::ranges::find_if(searches, [](const KernelSearch& k) { return k.base.key.starts_with("REGCF"); }) - searches.begin();
  if (!amd && !tailOnly && retune.contains("WMUL") && wmul == 2 && cf < searches.size()) {
    const KernelSearch& k = searches[cf];
    int const lbcf = k.bestBlocks();
    wmul1Blocks = 2 * lbcf + 1;
    KernelResources half = k.base.res;
    half.threads /= 2;
    half.sharedBytes /= 2;
    Occupancy const occ1 = occupancy(half, sm);
    string const key = to_string(int(e.fft.shape.fft_type)) + ':' + to_string(e.fft.shape.width) + ':' + to_string(variant_W(e.fft.variant))
                       + ':' + to_string(int(e.fft.carry)) + ':' + to_string(lbcf);
    auto const known = wmul1Results.find(key);
    if (!occ1.k0 || wmul1Blocks > std::min(occ1.maxBlocks, Gpu::REG_MAX_OCCUPANCY) || occ1.regsFor(wmul1Blocks) < 24) {
      log("%-18s WMUL=1 can't run %d blocks per SM\n", k.base.kernelName.c_str(), wmul1Blocks);
    } else if (known != wmul1Results.end() && !known->second) {
      log("%-18s WMUL=1 with %d blocks was slower for an earlier FFT with this carryFused, not trying it\n", k.base.kernelName.c_str(), wmul1Blocks);
    } else {
      vector<KeyVal> conf{{"NOREG", "0"}, {"WMUL", "1"}};
      for (size_t i = 0; i < searches.size(); ++i) {
        conf.emplace_back(searches[i].base.key, to_string(i == cf ? wmul1Blocks : bestValue[i] ? bestValue[i] : -1));
      }
      for (const Gpu::RegTunable& t : timeKernels(conf)) {
        if (t.key != k.base.key) { continue; }
        wmul1Us = t.usPerCall;
        wmul1Wins = wmul1Us < bestUs[cf];
        char got[32];
        snprintf(got, sizeof(got), "%3d regs%s:", t.res.regs, t.res.localBytes ? " (spills)" : "");
        log("%-18s Trying %s -> got %-19s %6.1f us, WMUL=1\n", t.kernelName.c_str(), regValueName(wmul1Blocks, amd).c_str(), got, t.usPerCall);
      }
      wmul1Results[key] = wmul1Wins;
    }
  }
  args->profile = oldProfile;

  // Each kernel's improved setting, with the saving per iteration its per-kernel time predicts
  struct Win {
    string kernelName;
    vector<KeyVal> settings;
    double saving;
  };
  vector<Win> wins;
  for (size_t i = 0; i < searches.size(); ++i) {
    const KernelSearch& k = searches[i];
    if (i == cf && wmul1Wins) {
      string const setting = k.base.key + '=' + to_string(wmul1Blocks) + ':';
      log("%-18s best is WMUL=1, %-12s%6.1f us vs %.1f us (%.1f%%)\n", k.base.kernelName.c_str(), setting.c_str(), wmul1Us,
          k.base.usPerCall, 100.0 * (wmul1Us / k.base.usPerCall - 1));
      wins.push_back({k.base.kernelName, {{"WMUL", "1"}, {k.base.key, to_string(wmul1Blocks)}}, k.base.usPerCall - wmul1Us});
    } else if (!bestValue[i]) {
      log("%-18s best is the compiler's default\n", k.base.kernelName.c_str());
    } else {
      string const setting = k.base.key + '=' + to_string(bestValue[i]) + ':';
      log("%-18s best is %-12s%6.1f us vs %.1f us (%.1f%%)\n", k.base.kernelName.c_str(), setting.c_str(), bestUs[i],
          k.base.usPerCall, 100.0 * (bestUs[i] / k.base.usPerCall - 1));
      wins.push_back({k.base.kernelName, {{k.base.key, to_string(bestValue[i])}}, k.base.usPerCall - bestUs[i]});
    }
  }

  // The settings for a timing: every kernel at the compiler's default, except for these wins
  auto confOf = [&](const vector<const Win*>& with) {
    map<string, string> m{{"NOREG", "0"}};
    for (const string& key : allKeys) { m[key] = defaultOf(key); }
    for (const Win* w : with) { for (const auto& [key, val] : w->settings) { m[key] = val; } }
    return vector<KeyVal>(m.begin(), m.end());
  };
  vector<const Win*> accepted;
  for (const Win& w : wins) { accepted.push_back(&w); }
  if (!tailOnly) { for (size_t i = 0; i < searches.size(); ++i) { knownRegs[regId(searches[i].base.key)] = bestValue[i]; } }

  // tune.txt costs are whole iterations without profiling
  double baseCost = timeConfig(exponent, shared, e.fft, baseConf, quick, nullptr, uses);
  double tunedCost = baseCost;

  // When the kernels of two queues overlap (MULTI_Q on an FFT with two or more number types), a kernel's time alone does not say
  // how it does next to the other queue's kernels: e.g. more registers can leave less room for them.  Add the kernels' settings
  // one at a time, largest predicted saving first, and keep each only if the whole iteration gets faster.
  int const multiQ = [&] { for (const KeyVal& kv : uses) { if (kv.first == "MULTI_Q") { return atoi(kv.second.c_str()); } } return args->value("MULTI_Q", 0); }();
  bool const overlap = multiQ && int(e.fft.FFT_FP64) + int(e.fft.FFT_FP32) + int(e.fft.NTT_GF31) + int(e.fft.NTT_GF61) >= 2;
  if (overlap && wins.size() >= 2 && std::isfinite(baseCost)) {
    log("%-18s The queues overlap (MULTI_Q): adding the kernels' settings one at a time\n", "");
    vector<const Win*> order = accepted;
    std::ranges::sort(order, [](const Win* a, const Win* b) { return a->saving > b->saving; });
    accepted.clear();
    for (const Win* w : order) {
      vector<const Win*> trial = accepted;
      trial.push_back(w);
      double const cost = timeConfig(exponent, shared, e.fft, confOf(trial), quick, nullptr, uses);
      bool const keep = cost < tunedCost;
      string settings;
      for (const auto& [key, val] : w->settings) { settings += (settings.empty() ? "" : ",") + key + '=' + val; }
      log("%-18s %-22s %.1f us/iter vs %.1f: %s\n", w->kernelName.c_str(), settings.c_str(), cost, tunedCost, keep ? "kept" : "dropped");
      if (keep) {
        accepted = std::move(trial);
        tunedCost = cost;
      } else if (!tailOnly) {
        for (const auto& [key, val] : w->settings) { if (Args::isRegisterKey(key)) { knownRegs[regId(key)] = 0; } }
      }
    }
  } else if (!wins.empty()) {
    tunedCost = timeConfig(exponent, shared, e.fft, confOf(accepted), quick, nullptr, uses);
  }
  if (!std::isfinite(baseCost) && !std::isfinite(tunedCost)) {
    log("%s: timing failed, tune.txt entry left as it was\n", spec.c_str());
    return e;
  }

  vector<KeyVal> const tunedConf = confOf(accepted);
  vector<KeyVal> winners;
  double predicted = 0;               // the saving per iteration the per-kernel times predict
  for (const Win* w : accepted) {
    winners.insert(winners.end(), w->settings.begin(), w->settings.end());
    predicted += w->saving;
  }

  // A whole iteration timing varies about 1% from one Gpu to the next.  When the per-kernel times predict a clear saving that the
  // whole iteration doesn't show, time both again and decide on the averages.
  if (!winners.empty() && tunedCost >= baseCost && std::isfinite(tunedCost) && predicted > 0.005 * baseCost) {
    log("%-18s %.1f us/iter with the compiler's default registers, %.1f tuned, but the kernels predict %.1f%% less.  Timing again.\n",
        "", baseCost, tunedCost, 100.0 * predicted / baseCost);
    double const baseCost2 = timeConfig(exponent, shared, e.fft, baseConf, quick, nullptr, uses);
    double const tunedCost2 = timeConfig(exponent, shared, e.fft, tunedConf, quick, nullptr, uses);
    if (std::isfinite(baseCost2) && std::isfinite(tunedCost2)) {
      baseCost = (baseCost + baseCost2) / 2;
      tunedCost = (tunedCost + tunedCost2) / 2;
    }
  }

  TuneEntry out{baseCost, e.fft, uses};
  out.uses.insert(out.uses.end(), fixed.begin(), fixed.end());
  if (tunedCost < baseCost) {
    out.cost = tunedCost;
    std::erase_if(out.uses, [&](const KeyVal& kv) { return std::ranges::any_of(winners, [&](const KeyVal& w) { return w.first == kv.first; }); });
    out.uses.insert(out.uses.end(), winners.begin(), winners.end());
  }
  // AMD: a kernel left at the compiler's default that would otherwise get a cap of its own (see Gpu::amdRegisterOption) says so
  for (const string& key : defaultCapKeys) {
    if (std::ranges::none_of(out.uses, [&](const KeyVal& kv) { return kv.first == key; })) { out.uses.emplace_back(key, "-1"); }
  }
  log("%-18s %.1f us/iter with the compiler's default registers, %.1f tuned.  Settings: %s\n", "Final result:", baseCost, tunedCost,
      settingsText(out.uses).c_str());
  if (tailOnly) { return out; }

  // The other TAIL_KERNELS choices of the same width (0, 1, 11 or 2, 3, 13).  Two kernels (1, 3) leave tailSquare without its special
  // case, so it may get by with fewer registers and more occupancy; one kernel saves a launch.  11 and 13 are 1 and 3 with the second kernel
  // in a queue of their own: the same kernels, so one register search (with 1 or 3) serves both, and each is then timed once.  The search
  // only tries the occupancy the entry's tail kernels have and one or two steps toward what the other choice is after (fwdDir).  For the
  // rest of the tune, for this FFT type, a choice is no longer tried once it has lost to the entry's choice by more than 5% twice, or four
  // times, without ever winning (on a Radeon VII 11 and 13 cost 60-70%), or once it has lost to its sibling (3 vs 13) twice without ever
  // beating it.
  if (!retune.contains("TAIL_KERNELS")) { return out; }
  int const tk0 = [&] { for (const KeyVal& kv : out.uses) { if (kv.first == "TAIL_KERNELS") { return atoi(kv.second.c_str()); } } return args->value("TAIL_KERNELS", 2); }();
  int const one = tk0 % 10 < 2 ? 0 : 2;                 // the one-kernel choice of this width
  auto recOf = [&](int tk) -> TailAltRecord& { return tailAltResults[to_string(int(e.fft.shape.fft_type)) + ':' + to_string(tk)]; };
  auto skipped = [&](int tk) {
    const TailAltRecord& r = recOf(tk);
    bool const skip = (r.wins == 0 && (r.badLosses >= 2 || r.losses >= 4)) || (r.beatSibling == 0 && r.lostToSibling >= 2);
    if (skip) { log("%-18s TAIL_KERNELS=%d keeps losing for this FFT type, not trying it\n", "", tk); }
    return skip;
  };
  auto withTk = [](TuneEntry x, int tk, bool dropTailRegs) {
    std::erase_if(x.uses, [&](const KeyVal& kv) { return kv.first == "TAIL_KERNELS" || (dropTailRegs && kv.first.starts_with("REGTS")); });
    x.uses.emplace_back("TAIL_KERNELS", to_string(tk));
    return x;
  };
  // One whole-iteration timing of x with TAIL_KERNELS=tk and x's register limits
  auto timeAs = [&](const TuneEntry& x, int tk) {
    TuneEntry y = withTk(x, tk, false);
    y.cost = timeConfig(exponent, shared, e.fft, {}, quick, nullptr, y.uses);
    return y;
  };
  TuneEntry best = out;
  auto consider = [&](const TuneEntry& r, int tk) {
    bool const win = std::isfinite(r.cost) && r.cost < best.cost;
    log("%-18s TAIL_KERNELS=%d: %.1f us/iter vs %.1f with TAIL_KERNELS=%d%s\n", "", tk, r.cost, out.cost, tk0, win ? ", better" : "");
    TailAltRecord& rec = recOf(tk);
    if (std::isfinite(r.cost) && r.cost < out.cost) {
      ++rec.wins;
    } else {
      ++rec.losses;
      if (!std::isfinite(r.cost) || r.cost > 1.05 * out.cost) { ++rec.badLosses; }
    }
    if (win) { best = r; }
  };
  auto siblings = [&](int winner, int loser) { ++recOf(winner).beatSibling; ++recOf(loser).lostToSibling; };

  if (tk0 == one) {
    // One kernel now: two kernels, at the tail kernels' occupancy and one or two more.  The register search runs without the extra queue
    // (1 or 3): with it, the profiled times of the overlapping tail kernels are inflated.  Its result is the timing of 1 or 3; 11 or 13
    // is then timed once with the same register limits.
    bool const tryTwo = !skipped(one + 1), tryTwoQ = !skipped(one + 11);
    if (tryTwo || tryTwoQ) {
      TuneEntry const r = regTuneEntry(withTk(out, one + 1, true), quick, sm, true, &tailOcc, +1);
      if (tryTwo) { consider(r, one + 1); }
      if (tryTwoQ && std::isfinite(r.cost)) {
        TuneEntry const r2 = timeAs(r, one + 11);
        consider(r2, one + 11);
        if (tryTwo && std::isfinite(r2.cost)) { r2.cost < r.cost ? siblings(one + 11, one + 1) : siblings(one + 1, one + 11); }
      }
    }
  } else {
    // Two kernels now: the sibling with the same register limits, then one kernel at the tail kernels' occupancy and one or two fewer
    int const sibling = tk0 >= 10 ? tk0 - 10 : tk0 + 10;
    if (!skipped(sibling)) {
      TuneEntry const r = timeAs(out, sibling);
      consider(r, sibling);
      if (std::isfinite(r.cost)) { r.cost < out.cost ? siblings(sibling, tk0) : siblings(tk0, sibling); }
    }
    if (!skipped(one)) { consider(regTuneEntry(withTk(out, one, true), quick, sm, true, &tailOcc, -1), one); }
  }
  return best;
}

// ---- -setup, and a first run ----

#include <ctime>
#include <filesystem>
#include <iostream>
#ifdef _WIN32
#include <io.h>
#define PRPLL_ISATTY(fd) _isatty(fd)
#else
#include <unistd.h>
#define PRPLL_ISATTY(fd) isatty(fd)
#endif

namespace setup {

namespace {

constexpr const char* AUTOPRIMENET_TEXT =
   "Use AutoPrimeNet to get work and report results.  Download AutoPrimeNet from https://download.mersenne.ca/AutoPrimeNet/ and then on Windows run \"autoprimenet.exe --setup\", otherwise on Linux run \"python3 autoprimenet.py --setup\".";

bool haveTerminal() { return PRPLL_ISATTY(0) && PRPLL_ISATTY(1); }

// One answer, trimmed and lower case.  End of input is a quit.
optional<string> answer(const char* prompt) {
  printf("%s", prompt);
  fflush(stdout);
  string line;
  if (!std::getline(std::cin, line)) { printf("\n"); return {}; }
  size_t const b = line.find_first_not_of(" \t\r"), e = line.find_last_not_of(" \t\r");
  line = b == string::npos ? "" : line.substr(b, e - b + 1);
  for (char& c : line) { c = char(tolower((unsigned char) c)); }
  return line;
}

// A menu choice from 1 to n, the default for an empty answer.  0:  quit.
u32 choose(u32 n, u32 dflt) {
  while (true) {
    auto const a = answer(("Choice [" + to_string(dflt) + "]: ").c_str());
    if (!a || *a == "q" || *a == "quit") { return 0; }
    if (a->empty()) { return dflt; }
    if (a->size() == 1 && (*a)[0] >= '1' && u32((*a)[0] - '0') <= n) { return u32((*a)[0] - '0'); }
    printf("Please answer 1 to %u, or q to quit.\n", n);
  }
}

// The GPU's name as -h shows it:  the board name where there is one (AMD's device name is the chip, e.g. gfx906)
string gpuName(cl_device_id id) {
  string const board = getBoardName(id);
  return board.empty() ? getDeviceName(id) : board;
}

bool isGpuKey(const string& key) { return key == "-device" || key == "-d" || key == "-uid" || key == "-pci"; }

// The GPU selection (-device, -uid, -pci) of an argument line
vector<KeyVal> gpuSelection(const string& line) {
  vector<KeyVal> ret;
  for (const KeyVal& kv : Args::splitArgLine(line)) { if (isGpuKey(kv.first)) { ret.push_back(kv); } }
  return ret;
}

// The GPU selection of config.txt
vector<KeyVal> configGpuSelection() {
  vector<KeyVal> ret;
  if (File f = File::openRead("config.txt")) {
    for (const string& line : split(f.readAll(), '\n')) {
      if (line.empty() || line[0] == '#') { continue; }
      for (const KeyVal& kv : gpuSelection(line)) { ret.push_back(kv); }
    }
  }
  return ret;
}

} // namespace

bool wanted(bool setupGiven, const string& mainLine) {
  if (setupGiven) {
    if (!haveTerminal()) {
      log("-setup asks what to tune for, so it needs a terminal.  Without one, use -tune (see prpll -h).\n");
      throw "-setup needs a terminal";
    }
    return true;
  }
  // A first run:  no arguments other than a GPU selection and -dir
  auto const args = Args::splitArgLine(mainLine);
  bool const onlyGpu = std::ranges::all_of(args, [](const KeyVal& kv) { return isGpuKey(kv.first) || kv.first == "-dir"; });
  return onlyGpu && haveTerminal() && !std::filesystem::exists("config.txt") && !std::filesystem::exists("tune.txt");
}

optional<Choice> ask(bool setupGiven, const string& mainLine, int device) {
  Choice choice;
  if (setupGiven) {
    printf("\nPRPLL setup:  tune PRPLL for this GPU again.\n\n"
           "Once tuning starts, the current config.txt and tune.txt are kept under\n"
           "dated names and new ones are written.  The GPU selection (-device, -uid\n"
           "or -pci) is kept; copy any other settings you want from the old file.\n\n");
  } else {
    printf("\nWelcome to PRPLL.\n\n"
           "This folder has no config.txt and no tune.txt yet.  PRPLL runs fastest once\n"
           "it has timed its settings and FFTs on this GPU, and it saves what it finds\n"
           "in config.txt and tune.txt.  This takes a while, but only needs doing once\n"
           "(prpll -setup does it again, e.g. after a new GPU driver or PRPLL version).\n\n");
  }

  // The GPU:  as the command line or config.txt selects it, else the user's choice when there is more than one.  The new config.txt
  // selects it, so that later runs use the GPU that was tuned.
  // The GPU, which the new config.txt selects so that later runs use the GPU that was tuned.  -setup keeps the selection of the command
  // line, else of config.txt, as it is.  A first run writes -d:  of the command line's selection, else of the user's choice when there is
  // more than one GPU, else -d 0.
  vector<KeyVal> const given = gpuSelection(mainLine);
  if (setupGiven && !given.empty()) {
    choice.gpu = given;
    choice.gpuFrom = "the command line";
  } else if (setupGiven) {
    choice.gpu = configGpuSelection();
    choice.gpuFrom = "config.txt";
  } else if (!given.empty()) {
    choice.gpu = {{"-d", to_string(device)}};
    choice.gpuFrom = "the command line";
  }
  vector<cl_device_id> const devices = getAllDeviceIDs();
  if (choice.gpu.empty() && devices.size() > 1) {
    printf("Which GPU should be set up?  (Each GPU needs a folder of its own: run\n"
           "prpll -setup in another folder, or with -dir <folder>, for the others.)\n");
    for (u32 i = 0; i < devices.size() && i < 9; ++i) {
      string const bdf = getBdfFromDevice(devices[i]);
      float const ram = getGpuRamGB(devices[i]);
      printf("  %u. %-32s%s%s\n", i + 1, gpuName(devices[i]).c_str(), bdf.empty() ? "" : ("  PCI " + bdf).c_str(),
             ram > 0 ? ("  " + to_string(lround(ram)) + " GB").c_str() : "");
    }
    printf("  q. Quit\n");
    u32 const n = choose(std::min<u32>(devices.size(), 9), 1);
    if (!n) { return {}; }
    device = int(n - 1);
    choice.gpu = {{"-d", to_string(device)}};
    choice.gpuFrom = "the choice above";
    printf("\n");
  } else if (choice.gpu.empty()) {
    choice.gpu = {{"-d", to_string(device)}};
    choice.gpuFrom = "the only GPU";
  }
  cl_device_id const id = getDevice(device);
  printf("GPU:  %s\n\n", gpuName(id).c_str());

  printf("What will this GPU test?\n"
         "  1. First-time PRP tests     136M to 200M\n"
         "  2. Double checks             84M to 112M\n"
         "  3. 100M-digit tests         332M to 345M\n"
         "  4. My own exponent range\n"
         "  q. Quit\n");
  u64 minExp = 0, maxExp = 0;
  switch (choose(4, 1)) {
    case 0: return {};
    case 1: minExp = 136'000'000; maxExp = 200'000'000; break;
    case 2: minExp = 84'000'000; maxExp = 112'000'000; break;
    case 3: minExp = 332'000'000; maxExp = 345'000'000; break;
    case 4:
      while (true) {
        auto const a = answer("Exponent range, e.g. 120M-140M: ");
        if (!a || *a == "q" || *a == "quit") { return {}; }
        size_t const dash = a->find('-');
        auto const lo = dash == string::npos ? std::nullopt : Args::parseExponent(a->substr(0, dash));
        auto const hi = dash == string::npos ? std::nullopt : Args::parseExponent(a->substr(dash + 1));
        if (lo && hi && *lo >= 1'000'000 && *lo < *hi) { minExp = *lo; maxExp = *hi; break; }
        printf("Please give two exponents, the smaller first and at least 1M,\n"
               "e.g. 120M-140M or 120000000-140000000.\n");
      }
      break;
  }

  printf("\nHow thorough should the tuning be?  The times are rough: most of each\n"
         "timing is compiling GPU code, so a slow CPU takes longer.\n");
  const char* const levels[] = {"minimal", "adequate", "robust"};
  const char* const names[] = {"Minimal", "Adequate [Easily upgraded to Robust]", "Robust [Recommended]"};
  for (u32 i = 0; i < 3; ++i) {
    printf("  %u. %-38s about %s\n", i + 1, names[i], minutesText(Tune::estimateMinutes(levels[i], minExp, maxExp, id)).c_str());
  }
  printf("  q. Quit\n");
  u32 const level = choose(3, 3);
  if (!level) { return {}; }
  printf("\nTuning starts now.  It writes its progress to gpuowl-0.log too.\n"
         "Ctrl+C stops it; prpll -setup starts over.\n\n");
  // quick=4:  each timing is mostly compiling, so timing 5000 iterations rather than -tune's 1200 costs little and is more accurate
  choice.tune = "level="s + levels[level - 1] + ",exp=" + expText(minExp) + '-' + expText(maxExp) + ",quick=4,workers=1";
  return choice;
}

vector<string> renameOldFiles(const Choice& choice) {
  vector<string> said;
  char stamp[32];
  time_t const now = time(nullptr);
  strftime(stamp, sizeof stamp, "%Y%m%d-%H%M", localtime(&now));
  string gpuFrom = choice.gpuFrom;
  for (string const name : {"config.txt", "tune.txt"}) {
    if (!std::filesystem::exists(name)) { continue; }
    string const stem = name.substr(0, name.size() - 4);
    string to = stem + '-' + stamp + ".txt";
    for (u32 i = 2; std::filesystem::exists(to); ++i) { to = stem + '-' + stamp + '-' + to_string(i) + ".txt"; }
    if (name == "config.txt" && gpuFrom == "config.txt") { gpuFrom = to; }
    std::filesystem::rename(name, to);
    said.push_back("Renamed " + name + " to " + to);
  }
  if (!choice.gpu.empty()) {
    File f = File::openWrite("config.txt");
    f.printf("# The GPU this folder is set up for (from %s)\n", gpuFrom.c_str());
    for (const auto& [k, v] : choice.gpu) { f.printf("%s %s\n", k.c_str(), v.c_str()); }
    said.push_back("The new config.txt selects the GPU (from " + gpuFrom + ")");
  }
  return said;
}

void printClosing() {
  log("\n");
  log("PRPLL is set up for this GPU.  Next, give it work:\n");
  log("  %s\n", AUTOPRIMENET_TEXT);
  log("  Or add lines such as PRP=<exponent> to worktodo-0.txt (prpll -h shows the formats), then run prpll.\n");
}

} // namespace setup
