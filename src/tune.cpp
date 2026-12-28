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
#include "TuneEntry.h"
#include "TuneCandidatePool.h"
#include "TuneTiming.h"
#ifdef CUDA_BACKEND
#include "TuneHybrid7.h"
#endif
#include "CycleFile.h"
#include "Signal.h"

#include <algorithm>
#include <limits>
#include <map>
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

vector<TuneConfig> permute(const vector<pair<string, vector<string>>>& params) {
  vector<TuneConfig> configs;

  int const n = int(params.size());
  vector<int> vpos(n);
  while (true) {
    TuneConfig config;
    for (int i = 0; i < n; ++i) {
      config.emplace_back(params[i].first, params[i].second[vpos[i]]);
    }
    configs.push_back(config);

    int i;
    for (i = n-1; i >= 0; --i) {
      if (vpos[i] < int(params[i].second.size()) - 1) {
        ++vpos[i];
        break;
      } 
        vpos[i] = 0;
     
    }

    if (i < 0) { return configs; }
  }
}

vector<TuneConfig> getTuneConfigs(const string& tune) {
  vector<pair<string, vector<string>>> params;
  for (auto& part : split(tune, ';')) {
    auto keyVal = split(part, '=');
    assert(keyVal.size() == 2);
    string const& key = keyVal.front();
    const string& val = keyVal.back();
    params.emplace_back(key, split(val, ','));
  }
  return permute(params);
}

string toString(const TuneConfig& config) {
  string s{};
  for (const auto& [k, v] : config) { s += k + '=' + v + ','; }
  s.pop_back();
  return s;
}

struct Entry {
  FFTShape shape;
  TuneConfig config;
  double cost;
};

string formatEntry(const Entry& e) {
  char buf[256];
  snprintf(buf, sizeof(buf), "! %s %s # %.0f\n",
           e.shape.spec().c_str(), toString(e.config).c_str(), e.cost);
  return buf;
}

string formatConfigResults(const vector<Entry>& results) {
  string s;
  for (const Entry& e : results) { if (e.shape.width) { s += formatEntry(e); } }
  return s;
}

// Set once any candidate has been built and run.  Until then, a candidate that fails to build or run raises the question whether the GPU
// can run anything at all (e.g. an NVRTC that cannot compile for this GPU); checkGpuCanRun answers it once rather than letting -tune grind
// through hundreds of candidates that all cost infinity.
bool anyCandidateRan = false;

// After a failed candidate, before any candidate has run:  build the FFT with no tune overrides (only the user's own -use settings).
// If that fails too, stop the tune with an explanation.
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
  throw "the GPU cannot run "s + fft.spec() + " even with no tune overrides, so -tune would only time failures (see the errors above;"
        " e.g. a CUDA/NVRTC version that no longer supports this GPU, or a bad -use setting)";
}

// Time one tune candidate.  A candidate the GPU can't run (a kernel that fails to compile or link, an
// out-of-memory or out-of-resources error) is logged and costs infinity, so it never wins and the tune
// moves on to the next candidate instead of aborting.  Deliberate stops ("stop requested") still propagate, and a stop is checked before
// each candidate:  when every candidate fails before timePRP (e.g. an NVRTC that cannot compile for this GPU), nothing else would see it.
// usedWmul, if given, receives the WMUL the candidate actually ran with (clDefines lowers one the FFT or device cannot use).
// fftUses are the FFT's tune.txt settings (see Gpu::make).
double timeConfig(u64 exponent, GpuCommon shared, FFTConfig fft, const vector<KeyVal>& config, int quick = 7, u32* usedWmul = nullptr,
                  const vector<KeyVal>& fftUses = {}) {
  int const requestedExponent = shared.args->value("TUNE_EXP", 0);
  if (requestedExponent > 0) {
    if ((u64)requestedExponent > fft.maxExp()) return numeric_limits<double>::infinity();
    exponent = requestedExponent;
    static bool logged = false;
    if (!logged) { log("TUNE_EXP: measuring at exponent %llu\n", (unsigned long long)exponent); logged = true; }
  }
  if (Signal::stopRequested()) { throw "stop requested"; }
  try {
#ifdef CUDA_BACKEND
    cudaResetL2ForTune();
#endif
    auto gpu = Gpu::make(exponent, shared, fft, config, false, fftUses);
    if (usedWmul) { *usedWmul = gpu->effectiveWmul(); }
    double const cost = gpu->timePRP(quick);
    anyCandidateRan = true;
    return cost;
  } catch (const std::exception& e) {
    log("%s failed: %s\n", fft.spec().c_str(), e.what());
  } catch (const string& mes) {
    log("%s failed: %s\n", fft.spec().c_str(), mes.c_str());
  }
  checkGpuCanRun(exponent, shared, fft, config.empty() && fftUses.empty());
  return numeric_limits<double>::infinity();
}

// The sweeps of -tune change one key at a time on top of the earlier winners, and keep winners too small to save in the flags for the
// sweeps that follow.  So the combination that goes to config.txt (only the winners above their thresholds) is never timed.  Time it against
// the settings the tune started with, A B B A to cancel clock drift, and save it only if it is faster by minGain.  If it is not, the new
// settings become suggestions.  Leaves in the flags what a restart will use:  the started-with settings plus the saved ones.
bool confirmNewSettings(u64 exponent, GpuCommon shared, FFTConfig fft, int quick, const map<string, string>& originalFlags, const map<string, vector<KeyVal>>& originalPerFft,
                        vector<pair<string, int>>& newConfigKeyVals, vector<pair<string, int>>& suggestedConfigKeyVals, double minGain = 0.001) {
  Args *args = shared.args;
  auto const writtenPerFft = args->perFftConfig;
  if (newConfigKeyVals.empty() && writtenPerFft == originalPerFft) { return true; }
  auto written = originalFlags;
  for (auto const& [key, value] : newConfigKeyVals) { written[key] = to_string(value); }
  auto const timeWith = [&](const map<string, string>& flags, const map<string, vector<KeyVal>>& perFft) {
    args->flags = flags;
    args->perFftConfig = perFft;
    return timeConfig(exponent, shared, fft, {}, std::min(quick, 3));
  };
  double const a1 = timeWith(originalFlags, originalPerFft), b1 = timeWith(written, writtenPerFft),
               b2 = timeWith(written, writtenPerFft), a2 = timeWith(originalFlags, originalPerFft);
  double const before = (a1 + a2) / 2, after = (b1 + b2) / 2;
  bool const faster = std::isfinite(after) && (!std::isfinite(before) || after < (1.0 - minGain) * before);
  log("Time for %12s with the settings -tune started with is %6.1f (%.1f, %.1f), with the new settings %6.1f (%.1f, %.1f)\n",
      fft.spec().c_str(), before, a1, a2, after, b1, b2);
  if (faster) {
    args->flags = written;
    args->perFftConfig = writtenPerFft;
    return true;
  }
  log("The new settings are not faster than the settings -tune started with.  They are not saved to config.txt.\n");
  suggestedConfigKeyVals.insert(suggestedConfigKeyVals.begin(), newConfigKeyVals.begin(), newConfigKeyVals.end());
  newConfigKeyVals.clear();
  args->flags = originalFlags;
  args->perFftConfig = originalPerFft;
  return false;
}

// In the representative-FFT pass, save the mixed NTT's 512:7:512 tables
// per shape. The hybrid table choices are saved in tune.txt per entry.
bool shapeExecutionKey(const string& key) {
  return key == "PFA_TABLE31" || key == "PFA_TABLE61" || key == "PFA_TABLE_IN" ||
         key == "PFA_TABLE_OUT" || key == "PFA_DEFER61" || key == "PFA_QLOAD" ||
         key == "SCALE31_PFA" || key == "SCALE61_PFA" ||
         key == "VECTORPAD61" || key == "VECTOR_EXCHANGE61";
}

TuneConfig saveShapeExecution(Args& args, const FFTConfig& fft, const TuneConfig& selected, bool persist = true) {
  TuneConfig global;
  auto scoped = args.perFftConfig[fft.shape.spec()];
  bool changed = false;
  for (auto const& [key, value] : selected) {
    if (!shapeExecutionKey(key)) { global.emplace_back(key, value); continue; }
    std::erase_if(scoped, [&](auto const& kv) { return kv.first == key; });
    scoped.emplace_back(key, value);
    changed = true;
  }
  if (changed) {
    // Preserve unrelated options: the parser replaces a whole ! line, not
    // individual keys. The same merged settings must apply later in this run.
    args.perFftConfig[fft.shape.spec()] = scoped;
    if (persist) {
      File config = File::openAppend("config.txt");
      config.write("\n# Shape-specific integer settings selected by -tune.\n! " +
                   fft.shape.spec() + " " + toString(scoped) + "\n");
    }
  }
  return global;
}

} // namespace

// Host execution settings interact: batching can change which PDL/cache choice
// wins. Search groups twice, then confirm the winner against the starting
// configuration in ABBA order. Every timing includes a Gerbicz check.
TuneConfig Tune::tuneExecution(FFTConfig fft, int quick, const vector<KeyVal>& fftUses, [[maybe_unused]] bool perEntry) {
  // Per-kernel profiling disables batching. Always compare real batch execution
  // here, even when the caller requested profiling elsewhere in the tune run.
  Args executionArgs = shared.args->withFftUses(fft.spec(), fftUses, false);
  executionArgs.profile = false;
  GpuCommon executionShared = shared;
  executionShared.args = &executionArgs;
  Args* args = &executionArgs;
  // clDefines gives ordinary flags precedence over the matching ! line.
  // Include that line when obtaining the starting values as well.
  if (auto it = args->perFftConfig.find(fft.shape.spec()); it != args->perFftConfig.end())
    for (auto const& [key, value] : it->second) args->flags.try_emplace(key, value);
  bool const mixed = fft.shape.fft_type == FFT3161;
  bool const tableShape = mixed && fft.shape.width == 512 && fft.shape.middle == 7 && fft.shape.height == 512;
  bool const ptx = isNvidiaGpu(shared.context->deviceId()) && !args->value("NO_ASM", 0);
  u64 const exponent = primes.prevPrime(fft.maxExp());
  map<string, string> current;
  auto add = [&](const char* key, int fallback) { current[key] = to_string(args->value(key, fallback)); };
#ifdef CUDA_BACKEND
  add("GRAPHS", 1);
  add("GRAPH_BATCH", 1); add("GRAPH_TAIL", 0);
  add("L2PERSIST", 0); add("L2PERSISTPCT", 100);
  add("PDL", 0); add("PDL_EARLY", 0);
  add("GRAPH_PRIORITY", 0); add("GRAPH_ORDER", 0);
  add("L1CUDA", 0);
  bool const pdlSupported = getNvidiaComputeCapability(shared.context->deviceId()) >= 900;
  vector<string> nttCompileKeys;
  if (ptx && cudaHasNttCompileModes()) {
    if (fft.NTT_GF31) { nttCompileKeys.emplace_back("NVRTC_NTT_MIDDLE31"); nttCompileKeys.emplace_back("NVRTC_NTT_TAIL31"); }
    if (fft.NTT_GF61) { nttCompileKeys.emplace_back("NVRTC_NTT_MIDDLE61"); nttCompileKeys.emplace_back("NVRTC_NTT_TAIL61"); }
    if (mixed) nttCompileKeys.emplace_back("NVRTC_NTT_CARRY");
    for (const auto& k:nttCompileKeys) add(k.c_str(),0);
  }
  if (!pdlSupported) current["PDL"] = current["PDL_EARLY"] = "0";
#endif
  add("LOADS", 0); add("STORES", 0);
  if (fft.shape.fft_type == FFT3161) {
    add("NTT_WEIGHT_TABLE", 0);
    add("INPLACE_TILE31", args->value("INPLACE_TILE", 16));
    add("INPLACE_TILE61", args->value("INPLACE_TILE", 16));
    add("NTT_TRANSPOSE31", 0); add("NTT_TRANSPOSE61", 0);
    add("SCALE31_SMALL", 0); add("SCALE31_FOLD", 0);
    add("SCALE61_SMALL", 0); add("SCALE61_FOLD", 0); add("SCALE61_MUL", 0);
    add("SCALE61_DOT7", 0); add("SCALE61_BXLOAD", 0); add("BIAS61", 0);
    add("FIELD_LOAD31", 0); add("FIELD_LOAD61", 0);
    add("TAIL_TRIGS31", 0); add("MODM31", 0);
    if (ptx) {
      add("INPLACE", 1); // Match the NVIDIA runtime default; preserve an explicit starting value.
    }
    if (tableShape && ptx) {
      add("VECTORPAD61", 0); add("VECTOR_EXCHANGE61", 0);
    }
    if (tableShape) {
      for (const char* key : {"PFA_TABLE31", "PFA_TABLE61", "PFA_DEFER61", "PFA_QLOAD", "SCALE31_PFA", "SCALE61_PFA"}) add(key, 0);
      add("PFA_TABLE_IN", 1); add("PFA_TABLE_OUT", 1);
    }
  }
  // Shared finite-field kernels are also used by FP32/NTT hybrids and
  // single-field NTTs. Do not give them the mixed-NTT carry table or the
  // specialized 512:7:512 PFA tables globally. The CUDA hybrid opts in below.
  if (!mixed) {
    if (ptx) add("INPLACE", 1);
    if (fft.NTT_GF31) {
      add("INPLACE_TILE31", args->value("INPLACE_TILE", 16));
      add("NTT_TRANSPOSE31", 0);
      add("SCALE31_SMALL", 0); add("SCALE31_FOLD", 0);
      add("FIELD_LOAD31", 0); add("TAIL_TRIGS31", 0); add("MODM31", 0);
    }
    if (fft.NTT_GF61) {
      add("INPLACE_TILE61", args->value("INPLACE_TILE", 16));
      add("NTT_TRANSPOSE61", 0);
      add("SCALE61_SMALL", 0); add("SCALE61_FOLD", 0); add("SCALE61_MUL", 0);
      add("SCALE61_BXLOAD", 0); add("BIAS61", 0); add("FIELD_LOAD61", 0);
    }
  }
  vector<string> heightFields;
  if (fft.NTT_GF31) heightFields.emplace_back("31");
  if (fft.NTT_GF61) heightFields.emplace_back("61");
  if (fft.FFT_FP32) heightFields.emplace_back("32");
  if (fft.FFT_FP64) heightFields.emplace_back("64");
  for (const string& field : heightFields) {
    add(("HOIST_H" + field).c_str(), args->value("HOIST_H", 0));
    add(("SHUFL_BYTES_H" + field).c_str(), args->value("SHUFL_BYTES_H", 8));
  }
  if (fft.NTT_GF31) {
    add("TAIL_MIXED31", 0);
    add("TAIL_FACTORED_PAIR31", 0);
#ifdef CUDA_BACKEND
    if (!args->value("NOREG", 0)) add("REGTS31", -1);
#endif
  }
  if (fft.shape.fft_type == FFT323161) add("CRT_HYBRID_ORDER", 0);
  if (fft.shape.fft_type == FFT3261 && exponent / fft.size() >= 32) add("CARRY_FOLD3261", 0);
  const bool radix3 = fft.shape.middle==3 || fft.shape.middle==6;
  const bool radix9 = fft.shape.middle==9 && fft.NTT_GF61;
  if (radix3 && fft.NTT_GF31) add("PFA3_FOLD31",0);
  if ((radix3 || radix9) && fft.NTT_GF61) add("PFA3_FOLD61",0);
  if (radix9) add("PFA9_FOLD61",0);
  const bool wavefrontHybrid = fft.shape.width == 512 && fft.shape.height == 512 &&
      ((fft.shape.fft_type == FFT323161 && fft.shape.middle == 6) || (fft.shape.fft_type == FFT3261 && fft.shape.middle == 9));
  if (wavefrontHybrid) add("PFA_CARRY_SEED", 0);
  const bool packedHybrid = fft.isPfa() &&
      (fft.shape.fft_type == FFT3261 || fft.shape.fft_type == FFT323161);
  if (packedHybrid) add("HYBRID_WEIGHT_TABLE", 0);
  const unsigned fieldCount = unsigned(fft.FFT_FP64) + unsigned(fft.FFT_FP32) +
      unsigned(fft.NTT_GF31) + unsigned(fft.NTT_GF61);
  const bool twoFields = fieldCount == 2 && !args->value("L2_STRIPING", 0);
  const bool threeFields = fft.shape.fft_type == FFT323161 && !args->value("L2_STRIPING", 0);
  if (twoFields || threeFields) add("MULTI_Q", 0);
  if (threeFields) add("FIELD_QUEUES", 0);
#ifdef CUDA_BACKEND
  // Never export these keys through the representative FFT's global config.
  bool const tuneHybrid7 = hybrid7::eligible(perEntry, ptx, fft.shape);
  if (tuneHybrid7) hybrid7::initialize(add);
#endif
  if (current.empty()) {
    log("No execution settings to tune for this backend and transform.\n");
    return {};
  }
  auto compatible = [&](map<string, string>& values) {
    if (tableShape) {
      if (values["SCALE31_PFA"] != "0" || values["SCALE61_PFA"] != "0")
        values["PFA_TABLE_IN"] = values["PFA_TABLE_OUT"] = "1";
      if (values["SCALE31_PFA"] != "0") values["PFA_TABLE31"] = "1";
      if (values["SCALE61_PFA"] != "0") values["PFA_TABLE61"] = "1";
    }
#ifdef CUDA_BACKEND
    if (values["PDL"] != "0") {
      // Match clDefines: timing and persistence must use the same coherent
      // data-load modes when programmatic launches overlap.
      int loads = stoi(values["LOADS"]);
      for (int place : {1, 10}) {
        int const mode = (loads / place) % 10;
        if (mode < 2 || mode > 4) loads += (4 - mode) * place;
      }
      values["LOADS"] = to_string(loads);
    }
    if (values["PDL"] != "0" && values["GRAPHS"] != "0" && stoi(values["GRAPH_BATCH"]) > 1)
      values["PDL_EARLY"] = "0";
#else
    (void)values;
#endif
  };
  compatible(current);
  auto const initial = current;
  int const screenQuick = min(quick, 3); // >=8000 iterations; production's 1000-iteration check blocks
  // Local to this FFT/exponent/context. Never reuse a sample for confirmation.
  bool const reuse = args->value("TUNE_REUSE", 1) != 0;
  TuneTimingCache timings;
  Timer timingClock;
  auto identity = [&](const map<string, string>& values) {
#ifdef CUDA_BACKEND
    return tuneTimingIdentity(values, true, fft.shape.middle);
#else
    return tuneTimingIdentity(values, false, fft.shape.middle);
#endif
  };
  auto time = [&](const map<string, string>& values, int q, bool fresh = false) {
    if (Signal::stopRequested()) throw "stop requested";
    TuneConfig config(values.begin(), values.end());
    return timings.time(identity(values), q, fresh, reuse,
      [&] { return timingClock.at(); }, [&] {
        double cost = timeConfig(exponent, executionShared, fft, config, q, nullptr, fftUses);
        if (args->verbose) log("Execution tune %s: %.2f us/iter (%s)\n", fft.spec().c_str(), cost, toString(config).c_str());
        return cost;
      });
  };
  bool passChanged = false;
  unsigned duplicates = 0;
  auto search = [&](const char* label, const vector<TuneConfig>& candidates) {
    unsigned const m0 = timings.measured, r0 = timings.reused;
    unsigned skipped = 0;
    vector<map<string, string>> unique;
    set<map<string, string>> seen{identity(current)};
    for (auto const& overrides : candidates) {
      auto candidate = current;
      for (auto const& [key, value] : overrides) candidate[key] = value;
      compatible(candidate);
      if (candidate == current || (reuse && !seen.insert(identity(candidate)).second)) {
        ++skipped;
        continue;
      }
      unique.push_back(std::move(candidate));
    }
    duplicates += skipped;
    if (reuse && unique.empty()) {
      log("Execution tune: %s: no distinct active configuration (%u duplicates)\n", label, skipped);
      return;
    }
    log("Execution tune: %s (%u alternatives)\n", label, u32(unique.size()));
    auto best = current;
    double bestCost = time(current, screenQuick);
    for (auto const& candidate : unique) {
      double const cost = time(candidate, screenQuick);
      if (isfinite(cost) && cost < bestCost * 0.997) { best = candidate; bestCost = cost; }
    }
    TuneConfig changed;
    for (auto const& [key, value] : best)
      if (!current.contains(key) || current.at(key) != value) changed.emplace_back(key, value);
    passChanged |= best != current;
    current = std::move(best);
    log("Execution group: %s: %.2f us/iter; %u measured, %u reused, %u duplicates; %s\n",
        label, bestCost, timings.measured-m0, timings.reused-r0, skipped,
        changed.empty() ? "unchanged" : toString(changed).c_str());
  };
  log("Tuning execution settings supported by this backend; setup is outside the timed interval.\n");
  for (int pass = 0; pass < 2; ++pass) {
    passChanged = false;
    // Queue overlap depends on the shape and cache footprint. The global
    // config's representative FFT need not choose the best schedule here.
    // Repeat after the first pass's cache/graph choices, before its final
    // complete-profile confirmation. Striped layouts retain their own rules.
    if (twoFields)
      search("Two-field command queues", {{{"MULTI_Q","0"}}, {{"MULTI_Q","1"}}});
    if (fft.shape.fft_type == FFT3161 && pass == 0) {
      search("NTT weight layout (0=calculated, 1=compact, 2=split)", {{{"NTT_WEIGHT_TABLE", "0"}}, {{"NTT_WEIGHT_TABLE", "1"}}, {{"NTT_WEIGHT_TABLE", "2"}}});
      vector<TuneConfig> layouts;
      for (int tile31 : {8, 16}) for (int tile61 : {8, 16}) for (int transpose : {0, 1})
        layouts.push_back({{"INPLACE_TILE31", to_string(tile31)}, {"INPLACE_TILE61", to_string(tile61)},
                           {"NTT_TRANSPOSE31", to_string(transpose)}, {"NTT_TRANSPOSE61", to_string(transpose)}});
      search("NTT tiles and transposes", layouts);
    }
    if (!mixed && pass == 0) {
      // These address-layout choices also affect hybrids and single-field
      // transforms. Keep them in each entry's profile rather than inheriting
      // the representative mixed NTT's tile forever.
      for (const string field : {"31", "61"}) {
        string const tileKey = "INPLACE_TILE" + field;
        string const transposeKey = "NTT_TRANSPOSE" + field;
        if (!current.contains(tileKey)) continue;
        vector<TuneConfig> layouts;
        vector<int> modes{0};
        if (fft.shape.middle == 7) modes.push_back(1);
        if (wavefrontHybrid) {
          modes.insert(modes.end(), {3, 4});
          if (fft.shape.fft_type == FFT323161) modes.push_back(5);
        }
        for (int tile : {8, 16}) {
          for (int transpose : modes) {
            if (transpose >= 3) {
              const u64 complexBytes = field == "31" ? 8 : 16;
              const u64 bytes = u64(tile) * tile * fft.shape.middle * complexBytes / (transpose == 3 ? 1 : 2);
              if (bytes > getLocalMemSize(shared.context->deviceId())) continue;
            }
            layouts.push_back({{tileKey, to_string(tile)}, {transposeKey, to_string(transpose)}});
          }
        }
        string const label = "GF" + field + " tiles and transpose";
        search(label.c_str(), layouts);
      }
    }
    if (tableShape && ptx && pass == 0) {
      // Only the complete-barrier exchange mode is eligible for automatic use.
      // Other research modes deliberately omit barriers and are not candidates.
      search("GF61 vector layout and exchange", {
        {{"VECTORPAD61", "0"}, {"VECTOR_EXCHANGE61", "0"}},
        {{"VECTORPAD61", "3"}, {"VECTOR_EXCHANGE61", "14"}}});
    }
    if (mixed && pass == 0) {
      // Joint arithmetic seeds avoid rejecting a useful combination because
      // a single switch is slower without its matching fold/table settings.
      // They are candidates, not a GPU-model preset or unconditional default.
      vector<TuneConfig> arithmetic;
      for (int small : {0, 3}) for (int fold : (ptx ? vector<int>{0, 1} : vector<int>{0}))
        arithmetic.push_back({{"SCALE31_SMALL", to_string(small)}, {"SCALE61_SMALL", to_string(small)},
                              {"SCALE31_FOLD", to_string(fold)}, {"SCALE61_FOLD", to_string(fold)},
                              {"SCALE61_DOT7", to_string(small != 0)}, {"BIAS61", to_string(small != 0)}});
      search("scaled integer arithmetic", arithmetic);
      auto one = [&](const char* key, const vector<int>& choices) {
        vector<TuneConfig> candidates;
        for (int n : choices) candidates.push_back({{key, to_string(n)}});
        search(key, candidates);
      };
      one("SCALE31_SMALL", {0, 1, 2, 3}); one("SCALE61_SMALL", {0, 1, 2, 3});
      one("SCALE31_FOLD", ptx ? vector<int>{0, 1, 2} : vector<int>{0});
      one("SCALE61_FOLD", ptx ? vector<int>{0, 1, 2} : vector<int>{0});
      one("SCALE61_MUL", {0, 1}); // mode 2 is explicitly invalid for full-range products
      one("SCALE61_DOT7", {0, 1}); one("BIAS61", {0, 1});
      one("SCALE61_BXLOAD", {0, 1, 2});
      one("TAIL_TRIGS31", {0, 1}); one("MODM31", {0, 1, 2, 3});
      if (tableShape) {
        vector<TuneConfig> tables;
        for (int a : {0, 1, 3}) for (int b : {0, 1, 2, 3})
          tables.push_back({{"PFA_TABLE31", to_string(a)}, {"PFA_TABLE61", to_string(b)},
                            {"SCALE31_PFA", "0"}, {"SCALE61_PFA", "0"},
                            {"PFA_TABLE_IN", "1"}, {"PFA_TABLE_OUT", "1"}});
        search("PFA coefficient tables", tables);
        one("SCALE31_PFA", {0, 1, 2, 3}); one("SCALE61_PFA", {0, 1, 2, 3});
        one("PFA_DEFER61", {0, 1});
        // Small individual gains can fall below the screen's acceptance margin
        // while their combination wins. Retain a joint full-table comparison.
        vector<TuneConfig> pfaCombined;
        for (int scale31 : {0, 3}) for (int defer61 : {0, 1})
          pfaCombined.push_back({{"PFA_TABLE31", "1"}, {"PFA_TABLE61", "1"},
            {"PFA_TABLE_IN", "1"}, {"PFA_TABLE_OUT", "1"},
            {"SCALE31_PFA", to_string(scale31)}, {"SCALE61_PFA", "0"},
            {"PFA_DEFER61", to_string(defer61)}});
        search("PFA prescaling and coefficient scheduling", pfaCombined);
        if (current["PFA_TABLE61"] == "3") one("PFA_QLOAD", {0, 1, 2});
      }
    }
    if (!mixed && pass == 0) {
      auto one = [&](const char* key, const vector<int>& choices) {
        vector<TuneConfig> candidates;
        for (int n : choices) candidates.push_back({{key, to_string(n)}});
        search(key, candidates);
      };
      // A prescaling choice can lose without its matching arithmetic fold.
      // Include a small joint grid for each present field, as for mixed NTTs.
      for (const char* field : {"31", "61"}) {
        string const smallKey = "SCALE" + string(field) + "_SMALL";
        string const foldKey = "SCALE" + string(field) + "_FOLD";
        if (!current.contains(smallKey)) continue;
        vector<TuneConfig> paired;
        for (int small : {0, 3}) for (int fold : (ptx ? vector<int>{0, 1} : vector<int>{0})) {
          for (int bias = 0; bias <= (string(field) == "61" ? 1 : 0); ++bias) {
            TuneConfig option{{smallKey, to_string(small)}, {foldKey, to_string(fold)}};
            if (string(field) == "61") option.emplace_back("BIAS61", to_string(bias));
            paired.push_back(std::move(option));
          }
        }
        string const label = "paired scaling and fold for field " + string(field);
        search(label.c_str(), paired);
      }
      if (fft.NTT_GF31) {
        one("SCALE31_SMALL", {0, 1, 2, 3});
        one("SCALE31_FOLD", ptx ? vector<int>{0, 1, 2} : vector<int>{0});
        one("TAIL_TRIGS31", {0, 1}); one("MODM31", {0, 1, 2, 3});
      }
      if (fft.NTT_GF61) {
        one("SCALE61_SMALL", {0, 1, 2, 3});
        one("SCALE61_FOLD", ptx ? vector<int>{0, 1, 2} : vector<int>{0});
        one("SCALE61_MUL", {0, 1}); one("BIAS61", {0, 1});
        one("SCALE61_BXLOAD", {0, 1, 2});
      }
    }
    if (ptx) {
      // Pitch and dot-product folding interact: neither single switch needs
      // to win on its own. Compare their combinations and repeat after the
      // first pass has selected graph/PDL/cache settings. Current INPLACE=0,
      // if supplied, remains eligible as the measured starting configuration.
      vector<TuneConfig> pitchAndFold;
      for (int inplace : {1, 2}) {
        if (tableShape) {
          for (int dot7 : {0, 1})
            pitchAndFold.push_back({{"INPLACE", to_string(inplace)}, {"SCALE61_DOT7", to_string(dot7)}});
        } else {
          pitchAndFold.push_back({{"INPLACE", to_string(inplace)}});
        }
      }
      search(tableShape ? "in-place pitch and seven-point fold" : "in-place pitch", pitchAndFold);
    }
    if (ptx) {
      // Field load modes are independent of the older packed LOADS search.
      // Retest after graph/PDL selection as these choices interact.
      for (const char* key : {"FIELD_LOAD31", "FIELD_LOAD61"}) {
        if (!current.contains(key)) continue;
        vector<TuneConfig> candidates;
        for (int n : {0, 2, 3, 4}) candidates.push_back({{key, to_string(n)}});
        search(key, candidates);
      }
    }
#ifdef CUDA_BACKEND
    vector<TuneConfig> batches{{{"GRAPHS", "0"}, {"GRAPH_BATCH", "1"}, {"GRAPH_TAIL", "0"}}};
    for (int batch : {1, 4, 16, 64, 128, 199, 256}) for (int tail : {0, 1}) {
      if (batch == 1 && tail) continue;
      batches.push_back({{"GRAPHS", "1"}, {"GRAPH_BATCH", to_string(batch)}, {"GRAPH_TAIL", to_string(tail)}});
    }
    search("graph batch and remainder handling", batches);
    vector<TuneConfig> pdl{{{"PDL", "0"}, {"PDL_EARLY", "0"}}};
    if (pdlSupported) {
      pdl.push_back({{"PDL", "1"}, {"PDL_EARLY", "0"}});
      // Early notification is only eligible without repeated child graphs.
      pdl.push_back({{"PDL", "1"}, {"PDL_EARLY", "1"}, {"GRAPH_BATCH", "1"}, {"GRAPH_TAIL", "0"}});
    }
    search("programmatic dependent launch", pdl);
    if (mixed && pdlSupported && current["PDL"] != "0" &&
        current["GRAPHS"] != "0" && stoi(current["GRAPH_BATCH"]) > 1) {
      vector<TuneConfig> priorities, orders;
      for (int priority : {0, 1, 2, 3, 4, 5})
        priorities.push_back({{"GRAPH_PRIORITY", to_string(priority)}});
      search("graph kernel priorities", priorities);
      for (int order : {0, 1, 2, 3}) orders.push_back({{"GRAPH_ORDER", to_string(order)}});
      search("graph node creation order", orders);
    }
    vector<TuneConfig> cache;
    for (int mask = 0; mask < 8; ++mask)
      cache.push_back({{"L2PERSIST", to_string(mask)}, {"L2PERSISTPCT", "100"}});
    search("persisting L2 buffers", cache);
    if (current["L2PERSIST"] != "0") {
      vector<TuneConfig> limits;
      for (int pct : {25, 50, 75, 100}) limits.push_back({{"L2PERSISTPCT", to_string(pct)}});
      search("persisting L2 reservation", limits);
    }
#else
    break; // OpenCL has no CUDA graph, PDL or persisting-cache controls.
#endif
    if (reuse && !passChanged) {
      log("Execution pass unchanged; skipping the repeated coordinate pass.\n");
      break;
    }
  }
  if (fft.NTT_GF31) {
    // Test the mixed square after selecting the transform and its execution settings.
    vector<TuneConfig> squares;
    for (int mode : {0, 1, 2, 3}) squares.push_back({{"TAIL_MIXED31", to_string(mode)}});
    search("GF31 tail square with an addend", squares);
    vector<TuneConfig> products;
    for (int mode : {0, 1, 2, 3}) {
      TuneConfig choice{{"TAIL_FACTORED_PAIR31", to_string(mode)}};
      products.push_back(choice);
#ifdef CUDA_BACKEND
      // Different arithmetic has a different natural register allocation.
      // Do not test every choice under the previous arithmetic's register cap.
      if (current.contains("REGTS31")) for (int cap : {-1, 6}) {
        auto coupled = choice;
        coupled.emplace_back("REGTS31", to_string(cap));
        products.push_back(std::move(coupled));
      }
#endif
    }
    search("GF31 shared correction and register allocation", products);
  }
  // A changed carry expression may lose under the old expression's cap.
  // Include the compiler's native allocation as a joint candidate. The
  // device-derived register search below refines an accepted profile.
  auto carryChoices = [&](const char* modeKey, const char* regKey, int modes) {
    vector<TuneConfig> choices;
    bool const native = canTuneRegs() && !args->value("NOREG", 0);
    for (int mode = 0; mode < modes; ++mode) {
      TuneConfig choice{{modeKey, to_string(mode)}};
      choices.push_back(choice);
      if (native) {
        choice.emplace_back(regKey, "-1");
        choices.push_back(std::move(choice));
      }
    }
    return choices;
  };
  if (fft.shape.fft_type == FFT323161) {
    search("Three-field CRT reconstruction order",
           carryChoices("CRT_HYBRID_ORDER", "REGCF323161", 3));
  }
  if (fft.shape.fft_type == FFT3261 && exponent / fft.size() >= 32) {
    search("Two-field coefficient and incoming carry",
           carryChoices("CARRY_FOLD3261", "REGCF3261", 2));
  }
  // Each field can prefer a different LDS transpose width and twiddle lifetime.
  // Persist these choices in this FFT's entry, using full iteration timing.
  for (const string& field : heightFields) {
    vector<TuneConfig> layouts;
    int const maxHoist = variant_H(fft.variant) == 2 ? 3 : 2;
    for (int hoist = 0; hoist <= maxHoist; ++hoist) for (int bytes : {4, 8, 16})
      layouts.push_back({{"HOIST_H" + field, to_string(hoist)},
                         {"SHUFL_BYTES_H" + field, to_string(bytes)}});
    string const label = "height transform for field " + field;
    search(label.c_str(), layouts);
  }
#ifdef CUDA_BACKEND
  for (const auto& key:nttCompileKeys) {
    vector<TuneConfig> options;
    for (int mode : {0,1,2}) options.push_back({{key,to_string(mode)}});
    search(key.c_str(),options);
  }
#endif
  if (radix3 && fft.NTT_GF31) {
    search("GF31 radix-three product", {{{"PFA3_FOLD31","0"}}, {{"PFA3_FOLD31","1"}}, {{"PFA3_FOLD31","2"}}});
  }
  if ((radix3 || radix9) && fft.NTT_GF61) {
    vector<TuneConfig> choices;
    for (int cube : {0,1,2}) {
      for (int ninth=0; ninth<=(radix9 ? 1 : 0); ++ninth) {
        TuneConfig item={{"PFA3_FOLD61",to_string(cube)}};
        if (radix9) item.emplace_back("PFA9_FOLD61",to_string(ninth));
        choices.push_back(item);
      }
    }
    search("GF61 radix-three and radix-nine products", choices);
  }
  if (wavefrontHybrid) search("PFA initial carry weights", {{{"PFA_CARRY_SEED","0"}}, {{"PFA_CARRY_SEED","1"}}, {{"PFA_CARRY_SEED","2"}}});
  // Packed layouts change which shifts remain live over the carry wait.
  // Compare each under the retained cap and the compiler's native allocation;
  // the device-derived register pass below refines an accepted profile.
  if (packedHybrid) search("Hybrid packed weight layout and carry registers (0=seed/calculated, 1=kept, 2=reload, 3=split)",
      carryChoices("HYBRID_WEIGHT_TABLE",
                   fft.shape.fft_type == FFT323161 ? "REGCF323161" : "REGCF3261", 4));
  if (threeFields) {
    vector<TuneConfig> layouts;
    for (int layout = 0; layout <= 4; ++layout) {
      layouts.push_back({{"MULTI_Q","1"}, {"FIELD_QUEUES",to_string(layout)}});
    }
    search("Three-field command queues", layouts);
  }
  // Earlier global memory choices predate the selected arithmetic, layout,
  // field queues and register limits. Revisit their small existing option
  // sets in this final profile; compatibility() still enforces PDL coherence.
#ifdef CUDA_BACKEND
  search("L1/shared-memory preference in final profile",
         {{{"L1CUDA","0"}}, {{"L1CUDA","1"}}, {{"L1CUDA","2"}}, {{"L1CUDA","3"}}});
#endif
  auto memoryDigit = [&](const char* key, int place, const vector<int>& modes) {
    vector<TuneConfig> choices;
    int const value = stoi(current.at(key));
    int const without = value - ((value / place) % 10) * place;
    for (int mode : modes) choices.push_back({{key, to_string(without + mode * place)}});
    string const label = string(key) + " digit " + to_string(place) + " in final profile";
    search(label.c_str(), choices);
  };
  memoryDigit("LOADS", 1, ptx ? vector<int>{0,1,2,3,4} : vector<int>{0,1});
  memoryDigit("STORES", 1, ptx ? vector<int>{0,1,2,3} : vector<int>{0,1});
  // The old global search tests only 0/0, 1/1 and 4/2. These are independent
  // coherent helpers: include all supported pairs, such as last-use/default.
  {
    vector<TuneConfig> shuttle;
    int const loads = stoi(current.at("LOADS")), stores = stoi(current.at("STORES"));
    int const loadBase = loads - ((loads / 10) % 10) * 10;
    int const storeBase = stores - ((stores / 10) % 10) * 10;
    for (int read : (ptx ? vector<int>{0,1,2,3,4} : vector<int>{0,1}))
      for (int write : (ptx ? vector<int>{0,1,2,3} : vector<int>{0,1}))
        shuttle.push_back({{"LOADS",to_string(loadBase + 10 * read)},
                           {"STORES",to_string(storeBase + 10 * write)}});
    search("independent carry-shuttle load/store policies", shuttle);
  }
  // Trig data are immutable; their read-only cache option does not apply to
  // the mutable FFT or carry data above.
  memoryDigit("LOADS", 100, ptx ? vector<int>{0,5} : vector<int>{0});
  memoryDigit("LOADS", 1000, ptx ? vector<int>{0,1,2,3,4,5} : vector<int>{0,1});
  memoryDigit("LOADS", 10000, ptx ? vector<int>{0,1,2,3,4,5} : vector<int>{0,1});
#ifdef CUDA_BACKEND
  if (tuneHybrid7) hybrid7::refine(*args, current, tkOption, search);
#endif
  // A short screen can pick clock drift. Recheck both configurations over 20k
  // iterations per sample, and do not save an unverified or slower candidate.
  double const a1 = time(initial, 1, true);
  double const b1 = time(current, 1, true);
  double const b2 = time(current, 1, true);
  double const a2 = time(initial, 1, true);
  double const a = (a1 + a2) / 2, b = (b1 + b2) / 2;
  bool const accept = isfinite(b) && (!isfinite(a) || b < a * 0.997);
  log("Execution tune confirmation: start %.2f, candidate %.2f us/iter; %s\n",
      a, b, accept ? "keeping candidate" : "keeping starting settings");
  if (!accept) current = initial;
  if (!isfinite(accept ? b : a)) throw "no verified execution configuration";
  TuneConfig result(current.begin(), current.end());
  log("Execution search total: %u measured, %u reused, %u duplicates.\n", timings.measured, timings.reused, duplicates);
  if (args->verbose) log("Selected execution settings: %s\n", toString(result).c_str());
  return result;
}

// Graph/cache/layout choices depend on transform size as well as the device.
// Store them on each tune.txt entry: withFftUses applies these to both host
// execution and kernel defines, above config.txt but below command-line -use.
// Keep global and per-shape config.txt settings unchanged in this final pass.
TuneEntry Tune::refineExecutionEntry(TuneEntry e, int quick) {
  Args executionArgs{*shared.args};
  executionArgs.profile = false;
  GpuCommon executionShared = shared;
  executionShared.args = &executionArgs;
  auto const selectedUses = tuneExecution(e.fft, quick, e.uses, true);
  if (!selectedUses.empty()) {
    map<string, string> uses(e.uses.begin(), e.uses.end());
    for (auto const& [key, value] : selectedUses) uses[key] = value;
    vector<KeyVal> const merged(uses.begin(), uses.end());
    // Measure the actual persisted combination, including its register
    // limits. A failed candidate must not replace the usable old entry.
    double const cost = timeConfig(primes.prevPrime(e.fft.maxExp()), executionShared, e.fft,
                                   {}, 1, nullptr, merged);
    if (std::isfinite(cost)) {
      map<string, string> const previous(e.uses.begin(), e.uses.end());
      e.uses = merged;
      e.cost = cost;
      // The preceding register pass measured the old arithmetic, layouts
      // and queue settings. Their compiled resources may have changed.
      // Start a fresh device-derived register search for this profile;
      // negative WMUL/TAIL_KERNELS results from other profiles are stale.
      Args const profileArgs = shared.args->withFftUses(e.fft.spec(), merged, false);
      if (previous != uses && canTuneRegs() && !profileArgs.value("NOREG", 0)) {
        log("Retuning registers after execution settings changed: %s\n", e.fft.spec().c_str());
        wmul1Results.clear();
        tailAltResults.clear();
        TuneEntry const candidate = regTuneEntry(e, quick, regLimits(shared.context->deviceId()));
        wmul1Results.clear();
        tailAltResults.clear();
        map<string, string> const refined(candidate.uses.begin(), candidate.uses.end());
        if (refined != uses) {
          // regTuneEntry can replace the existing caps with native values.
          // Compare its actual persisted profile against the verified one
          // above, not just against its own compiler-default baseline.
          // Profiling is disabled so graph batching and queue overlap run.
          auto measure = [&](const TuneEntry& entry) {
            return timeConfig(primes.prevPrime(entry.fft.maxExp()), executionShared,
                              entry.fft, {}, 1, nullptr, entry.uses);
          };
          double const a1 = measure(e), b1 = measure(candidate);
          double const b2 = measure(candidate), a2 = measure(e);
          double const a = (a1 + a2) / 2, b = (b1 + b2) / 2;
          bool const keep = std::isfinite(b) &&
              (!std::isfinite(a) || (b1 < a1 && b2 < a2 && b < a * 0.999));
          log("Execution/register confirmation: previous %.3f, candidate %.3f us/iter; %s\n",
              a, b, keep ? "keeping retuned registers" : "keeping previous registers");
          if (keep) { e = candidate; e.cost = b; }
          else if (std::isfinite(a)) { e.cost = a; }
        } else {
          log("Execution/register search retained the same settings\n");
        }
      }
      log("Saved execution profile %s: %.3f us/iter (%u settings; see tune.txt/tune-candidates.txt)\n",
          e.fft.spec().c_str(), e.cost, u32(e.uses.size()));
      if (shared.args->verbose) log("Saved settings: %s\n", toString(e.uses).c_str());
    } else {
      log("Execution profile %s failed persistence verification; keeping its previous settings\n",
          e.fft.spec().c_str());
    }
  }
  return e;
}

#ifdef CUDA_BACKEND
// Whole profiles preserve the dependencies between the execution graph,
// tile sizes, field-specific twiddles and launch bounds. Only try them on
// the variants they were built for. All timings come from the local GPU.
static bool waveProfileDevice(const GpuCommon& s) {
  return getNvidiaComputeCapability(s.context->deviceId()) == 1200 &&
      !s.args->value("NO_ASM",0) && s.args->value("TUNE_PRESETS",1) != 0;
}
static bool waveProfileShape(const FFTShape& f) {
  return f.width == 512 && f.height == 512 &&
      ((f.fft_type == FFT3261 && f.middle == 9) ||
       (f.fft_type == FFT3161 && f.middle == 8) ||
       (f.fft_type == FFT323161 && (f.middle == 6 || f.middle == 7)));
}

static bool waveProfile(GpuCommon s, u64 exponent, TuneEntry& e, bool small = false) {
  if (!waveProfileDevice(s) || !waveProfileShape(e.fft.shape)) return false;
  const string spec = e.fft.spec();
  if (!spec.ends_with(":202")) return false;
  Args local{*s.args};
  local.profile=false;
  s.args=&local;
  using Settings = map<string,string>;
  struct Option {
    string name;
    vector<KeyVal> values;
    vector<double> times;
    double median = numeric_limits<double>::infinity();
  };
  vector<Option> options;
  set<Settings> seen;
  auto offer = [&](string name, Settings m) {
    // Preserve command-line precedence on reload too. Avoid timing a
    // conflicting preset with a subset of its interdependent keys.
    for (const auto& [k,v] : m)
      if (local.isCommandLineUse(k) && local.flags.at(k)!=v) return;
    if (seen.insert(m).second)
      options.push_back({name, vector<KeyVal>(m.begin(),m.end()), {}});
  };
  Settings core;
  auto add = [&](string name, const char* csv) {
    auto entries=Args::splitUses(csv);
    core=Settings(entries.begin(),entries.end());
    offer(name,core);
  };
  auto amend = [&](string name,const char* csv) {
    auto m=core;
    for(const auto& [k,v]: Args::splitUses(csv)) m[k]=v;
    offer(name,m);
  };
  Settings current(e.uses.begin(), e.uses.end());
  for(auto it=current.begin(); it!=current.end();) {
    if (local.isCommandLineUse(it->first) || it->first=="QR25" || it->first.starts_with("Q25_"))
      it=current.erase(it);
    else ++it;
  }
  offer("current",current);
  if (small) {
    // The full-range profile stays valid up to the transform's ordinary limit.
    // Save only the differences for low exponents, under an independent prefix.
    auto lowRange = [&](string name, const char* csv) {
      Settings merged=current;
      for (const auto& [k,v] : Args::splitUses(csv)) {
        if (local.isCommandLineUse(k) && local.flags.at(k)!=v) return;
        if (auto it = current.find(k); it == current.end() || it->second != v)
          merged[k=="QR25" ? k : "Q25_"+k] = v;
      }
      offer(name, merged);
    };
    lowRange("compact-25",
        "AXIS_WEIGHT=5,BIAS61=0,CF_IN=3,CF_OUT=0,CRT_HYBRID_ORDER=1,DIF61=5,EVEN31=19,FASTFP=5,"
        "FIELD_LOAD31=0,FIELD_LOAD61=2,FIELD_QUEUES=0,FUSE_WEIGHT_BUTTERFLY=1,GF31_CENTER=3,GF31_FSHR=1,"
        "GF31_IMAD=1,GF31_SQUARE=7,GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=12,GRAPH_TAIL=0,"
        "H7_CARRY=3,H7_CRT=1,H7_LINK=3,H7_LO=3,H7_LT=3,H7_SHARED=1,HOIST_H=0,HOIST_H31=0,HOIST_H32=0,"
        "HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,INPLACE=1,INPLACE_TILE=16,INPLACE_TILE31=16,INPLACE_TILE61=16,"
        "L1CUDA=3,L2BASE=3,L2PERSIST=1,L2PERSISTPCT=60,L2RATIO=100,LAYOUT32=8,LAYOUT61=8,LOADS=41542,"
        "MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=1,NVRTC_NTT_MIDDLE31=0,"
        "NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,NVRTC_NTT_TAIL61=0,PAIR61=0,PDL=0,PDL_EARLY=0,"
        "PFA3_FOLD31=2,PFA3_FOLD61=2,PFA_CARRY_SEED=2,PFA_LINEAR=1,PFA_SLAB=2,PFA_TABLE61=1,QR25=1,"
        "QROT61=19,REGCF323161=168,REGMI31=-1,REGMI32=59,REGMI61=80,REGMO31=-1,REGMO32=5,REGMO61=80,"
        "REGTS31=-1,REGTS32=74,REGTS61=168,SCALE31_FOLD=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_FOLD=2,"
        "SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H=8,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,"
        "SHUFL_BYTES_W=16,SIX31=9,SIX61=6,STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=1,TAIL_KERNELS=2,"
        "TAIL_MIXED31=1,TAIL_TRIGS31=1,TAIL_TRIGS32=1,TAIL_TRIGS61=0,TW_RAW31=5,UINT_MUL61=0,WEAVE32=10,"
        "WEAVE61=10,WIDE_MID=6,WMUL=2,ZEROHACK_H=0");
    lowRange("compact-25-limbs",
        "AXIS_WEIGHT=5,BIAS61=0,CF_IN=3,CF_OUT=0,CRT_HYBRID_ORDER=1,DIF61=5,EVEN31=19,FASTFP=5,"
        "FIELD_LOAD31=0,FIELD_LOAD61=2,FIELD_QUEUES=0,FUSE_WEIGHT_BUTTERFLY=1,GF31_CENTER=3,GF31_FSHR=1,"
        "GF31_IMAD=1,GF31_SQUARE=7,GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=12,GRAPH_TAIL=0,"
        "H7_CARRY=3,H7_CRT=1,H7_LINK=3,H7_LO=3,H7_LT=3,H7_SHARED=1,HOIST_H=0,HOIST_H31=0,HOIST_H32=0,"
        "HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,INPLACE=1,INPLACE_TILE=16,INPLACE_TILE31=16,INPLACE_TILE61=16,"
        "L1CUDA=3,L2BASE=3,L2PERSIST=1,L2PERSISTPCT=60,L2RATIO=100,LAYOUT32=8,LAYOUT61=8,LOADS=41542,"
        "MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=1,NVRTC_NTT_MIDDLE31=0,"
        "NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,NVRTC_NTT_TAIL61=0,PAIR61=0,PDL=0,PDL_EARLY=0,"
        "PFA3_FOLD31=2,PFA3_FOLD61=2,PFA_CARRY_SEED=2,PFA_LINEAR=1,PFA_SLAB=2,PFA_TABLE61=1,QR25=1,"
        "QROT61=19,REGCF323161=168,REGMI31=-1,REGMI32=59,REGMI61=80,REGMO31=-1,REGMO32=5,REGMO61=80,"
        "REGTS31=-1,REGTS32=74,REGTS61=168,SCALE31_FOLD=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_FOLD=2,"
        "SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H=8,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,"
        "SHUFL_BYTES_W=16,SIX31=9,SIX61=7,STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=1,TAIL_KERNELS=2,"
        "TAIL_MIXED31=1,TAIL_TRIGS31=1,TAIL_TRIGS32=1,TAIL_TRIGS61=0,TW_RAW31=5,UINT_MUL61=16,"
        "WEAVE32=10,WEAVE61=10,WIDE_MID=6,WMUL=2,ZEROHACK_H=0");
  } else {
  if (spec == "2:512:9:512:202") {
    add("native",
        "BIAS61=0,CARRY_FOLD3261=1,CRT_HYBRID_ORDER=1,FIELD_LOAD31=0,FIELD_LOAD61=2,GRAPHS=1,"
        "GRAPH_BATCH=16,GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=0,HOIST_H31=0,HOIST_H32=0,"
        "HOIST_H61=0,HYBRID_WEIGHT_TABLE=2,INPLACE=1,INPLACE_TILE31=16,INPLACE_TILE61=8,"
        "L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=100,LOADS=51501,MODM31=1,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,"
        "NTT_TRANSPOSE61=3,NTT_WEIGHT_TABLE=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL61=0,PDL=0,"
        "PDL_EARLY=0,PFA3_FOLD61=1,PFA9_FOLD61=0,PFA_CARRY_SEED=0,REGCF3261=4,REGMI32=5,"
        "REGMI61=116,REGMO32=6,REGMO61=8,REGTS32=50,REGTS61=122,SCALE31_FOLD=1,SCALE31_SMALL=3,"
        "SCALE61_BXLOAD=2,SCALE61_DOT7=1,SCALE61_FOLD=1,SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H31=8,"
        "SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=8,SHUFL_BYTES_W=16,STORES=20,TABMUL_CHAIN32=1,"
        "TAIL_FACTORED_PAIR31=0,TAIL_MIXED31=1,TAIL_TRIGS31=1");
    add("paired-61",
        "BIAS61=0,CARRY_FOLD3261=0,CRT_HYBRID_ORDER=1,FIELD_LOAD31=0,FIELD_LOAD61=2,GRAPHS=1,"
        "GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=0,H7_X61=1,HOIST_H31=0,"
        "HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=2,INPLACE=1,INPLACE_TILE31=16,INPLACE_TILE61=8,"
        "L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=100,LOADS=51501,MODM31=1,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,"
        "NTT_TRANSPOSE61=4,NTT_WEIGHT_TABLE=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL61=0,PAIR61=1,"
        "PDL=0,PDL_EARLY=0,PFA3_FOLD61=1,PFA9_FOLD61=0,PFA_CARRY_SEED=0,REGCF3261=4,REGMI32=5,"
        "REGMI61=116,REGMO32=6,REGMO61=8,REGTS32=50,REGTS61=122,SCALE31_FOLD=1,SCALE31_SMALL=3,"
        "SCALE61_BXLOAD=2,SCALE61_DOT7=1,SCALE61_FOLD=1,SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H31=8,"
        "SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=8,SHUFL_BYTES_W=16,STORES=20,TABMUL_CHAIN32=1,"
        "TAIL_FACTORED_PAIR31=0,TAIL_MIXED31=1,TAIL_TRIGS31=1");
  }
  if (spec == "1:512:8:512:202") {
    add("native",
        "BIAS61=1,CRT_HYBRID_ORDER=1,FIELD_LOAD31=3,FIELD_LOAD61=2,GRAPHS=1,GRAPH_BATCH=16,"
        "GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=0,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,"
        "INPLACE=1,INPLACE_TILE31=16,INPLACE_TILE61=8,L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=100,"
        "LOADS=50504,MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=1,"
        "NVRTC_NTT_CARRY=0,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,"
        "NVRTC_NTT_TAIL61=0,PDL=0,PDL_EARLY=0,REGCF3161=3,REGMI31=48,REGMI61=3,REGMO31=4,"
        "REGMO61=3,REGTS31=88,REGTS61=4,SCALE31_FOLD=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,"
        "SCALE61_DOT7=1,SCALE61_FOLD=2,SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=4,"
        "SHUFL_BYTES_H61=16,SHUFL_BYTES_W=16,STORES=3,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=0,"
        "TAIL_MIXED31=3,TAIL_TRIGS31=0");
    add("paired-31",
        "BIAS61=1,CRT_HYBRID_ORDER=1,FIELD_LOAD31=3,FIELD_LOAD61=2,GRAPHS=1,GRAPH_BATCH=16,"
        "GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=0,H7_X61=1,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,"
        "INPLACE=1,INPLACE_TILE31=16,INPLACE_TILE61=8,L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=100,"
        "LOADS=50504,MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=3,NTT_TRANSPOSE61=4,NTT_WEIGHT_TABLE=1,"
        "NVRTC_NTT_CARRY=0,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,"
        "NVRTC_NTT_TAIL61=0,PDL=0,PDL_EARLY=0,REGCF3161=3,REGMI31=48,REGMI61=3,REGMO31=4,"
        "REGMO61=3,REGTS31=88,REGTS61=4,SCALE31_FOLD=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,"
        "SCALE61_DOT7=1,SCALE61_FOLD=2,SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=4,"
        "SHUFL_BYTES_H61=16,SHUFL_BYTES_W=16,STORES=3,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=1,"
        "TAIL_MIXED31=3,TAIL_TRIGS31=0");
  }
  if (spec == "4:512:7:512:202") {
    add("native",
        "BIAS61=0,CRT_HYBRID_ORDER=1,FIELD_LOAD31=0,FIELD_LOAD61=4,FIELD_QUEUES=4,GRAPHS=1,"
        "GRAPH_BATCH=128,GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=1,HOIST_H31=0,HOIST_H32=0,"
        "HOIST_H61=0,HYBRID_WEIGHT_TABLE=2,INPLACE=1,INPLACE_TILE31=16,INPLACE_TILE61=8,"
        "L1CUDA=0,L2PERSIST=1,L2PERSISTPCT=100,LOADS=20522,MODM31=1,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=1,"
        "NTT_TRANSPOSE61=0,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,"
        "NVRTC_NTT_TAIL61=0,PDL=0,PDL_EARLY=0,REGCF323161=137,REGMI31=6,REGMI32=42,REGMI61=69,"
        "REGMO31=53,REGMO32=48,REGMO61=88,REGTS31=72,REGTS32=63,REGTS61=96,SCALE31_FOLD=1,"
        "SCALE31_SMALL=3,SCALE61_BXLOAD=0,SCALE61_FOLD=2,SCALE61_MUL=0,SCALE61_SMALL=0,SHUFL_BYTES_H=16,"
        "SHUFL_BYTES_H31=16,SHUFL_BYTES_H32=16,SHUFL_BYTES_H61=16,STORES=0,TABMUL_CHAIN32=1,"
        "TAIL_FACTORED_PAIR31=0,TAIL_MIXED31=2,TAIL_TRIGS31=0");
    add("linked",
        "BIAS61=1,CRT_HYBRID_ORDER=1,DISABLE_MUL64=0,ENABLE_ALT_MUL64=0,ENABLE_MAD64=0,FIELD_LOAD31=4,"
        "FIELD_LOAD61=4,FIELD_QUEUES=0,FUSE_WEIGHT_BUTTERFLY=1,GF31_CENTER=7,GF31_FSHR=1,"
        "GF31_IMAD=1,GF31_SQUARE=7,GF61_NARROW=0,GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,"
        "GRAPH_PRIORITY=0,GRAPH_TAIL=0,H7_CARRY=1,H7_LINK=3,H7_X31=0,H7_X32=0,HOIST_H=0,"
        "HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,INPLACE=1,INPLACE_TILE=16,"
        "INPLACE_TILE31=16,INPLACE_TILE61=16,L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=65,LOADS=41542,"
        "MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=0,"
        "NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,NVRTC_NTT_TAIL61=0,"
        "PAIR61=1,PDL=0,PDL_EARLY=0,PFA_DEFER61=1,PFA_QLOAD=0,PFA_TABLE31=1,PFA_TABLE61=1,"
        "PFA_TABLE_IN=1,PFA_TABLE_OUT=1,REGCF323161=-1,REGMI31=-1,REGMI32=-1,REGMI61=-1,"
        "REGMO31=-1,REGMO32=-1,REGMO61=-1,REGTS31=-1,REGTS32=-1,REGTS61=-1,SCALE31_FOLD=1,"
        "SCALE31_PFA=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_DOT7=1,SCALE61_FOLD=2,SCALE61_MUL=0,"
        "SCALE61_PFA=0,SCALE61_SMALL=3,SHUFL_BYTES_H=8,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,"
        "SHUFL_BYTES_H61=16,SHUFL_BYTES_W=8,STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=0,"
        "TAIL_KERNELS=2,TAIL_MIXED31=0,TAIL_TRIGS31=0,TAIL_TRIGS32=0,TAIL_TRIGS61=1,ZEROHACK_H=0");
    amend("radix-seven",
        "H7_WIN61=3,PFA_DEFER61=0");
    amend("shared",
        "H7_SHARED=1,REGTS31=80");
    amend("shared-3",
        "H7_SHARED=1,REGTS31=80,REGTS61=3");
    amend("shared-3-radix-seven",
        "H7_SHARED=1,H7_WIN61=3,PFA_DEFER61=0,REGTS31=80,REGTS61=3");
  }
  // Measure complete, coupled settings. The current profile is always the control.
  if (spec == "4:512:6:512:202") {
    add("split-weights",
        "AXIS_WEIGHT=1,BIAS61=0,CF_IN=3,CF_OUT=1,CRT_HYBRID_ORDER=1,DIF61=5,EVEN31=19,FASTFP=5,"
        "FIELD_LOAD31=0,FIELD_LOAD61=2,FIELD_QUEUES=0,GF31_CENTER=3,GF31_FSHR=1,GF31_IMAD=1,GF31_SQUARE=7,"
        "GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=12,GRAPH_TAIL=0,H7_CARRY=3,H7_CRT=1,"
        "H7_LINK=3,H7_SHARED=1,HOIST_H=0,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,"
        "INPLACE=1,INPLACE_TILE=16,INPLACE_TILE31=16,INPLACE_TILE61=16,L1CUDA=3,L2BASE=3,L2PERSIST=1,"
        "L2PERSISTPCT=60,L2RATIO=100,LAYOUT32=8,LAYOUT61=8,LOADS=41542,MODM31=2,MULTI_Q=1,NOREG=0,"
        "NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=1,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,"
        "NVRTC_NTT_TAIL31=0,NVRTC_NTT_TAIL61=0,PAIR61=1,PDL=0,PDL_EARLY=0,PFA3_FOLD31=2,PFA3_FOLD61=2,"
        "PFA_CARRY_SEED=2,PFA_LINEAR=1,PFA_SLAB=2,PFA_TABLE61=1,QROT61=19,REGCF323161=136,REGMI31=40,"
        "REGMI32=59,REGMI61=80,REGMO31=40,REGMO32=5,REGMO61=80,REGTS31=80,REGTS32=74,REGTS61=168,"
        "SCALE31_FOLD=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_FOLD=2,SCALE61_MUL=0,SCALE61_SMALL=3,"
        "SHUFL_BYTES_H=8,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,SHUFL_BYTES_W=16,"
        "SIX31=9,SIX61=6,STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=1,TAIL_KERNELS=2,TAIL_MIXED31=1,"
        "TAIL_TRIGS31=1,TAIL_TRIGS32=1,TAIL_TRIGS61=1,TW_RAW31=5,WEAVE32=10,WEAVE61=10,WIDE_MID=6,"
        "WMUL=2,ZEROHACK_H=0");
    add("packed",
        "BIAS61=0,CF_IN=3,CF_OUT=1,CRT_HYBRID_ORDER=1,DIF61=5,EVEN31=19,FASTFP=5,FIELD_LOAD31=0,"
        "FIELD_LOAD61=2,FIELD_QUEUES=0,GF31_CENTER=3,GF31_FSHR=1,GF31_IMAD=1,GF31_SQUARE=7,GRAPHS=1,"
        "GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=12,GRAPH_TAIL=0,H7_CARRY=3,H7_CRT=1,H7_LINK=3,"
        "H7_SHARED=1,HOIST_H=0,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,INPLACE=1,"
        "INPLACE_TILE=16,INPLACE_TILE31=16,INPLACE_TILE61=16,L1CUDA=3,L2BASE=3,L2PERSIST=1,L2PERSISTPCT=60,"
        "L2RATIO=100,LAYOUT32=8,LAYOUT61=8,LOADS=41542,MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,"
        "NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=1,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,"
        "NVRTC_NTT_TAIL61=0,PAIR61=1,PDL=0,PDL_EARLY=0,PFA3_FOLD31=2,PFA3_FOLD61=2,PFA_CARRY_SEED=2,"
        "PFA_LINEAR=1,PFA_SLAB=2,PFA_TABLE61=1,QROT61=19,REGCF323161=136,REGMI31=40,REGMI32=59,"
        "REGMI61=80,REGMO31=40,REGMO32=5,REGMO61=80,REGTS31=80,REGTS32=74,REGTS61=168,SCALE31_FOLD=1,"
        "SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_FOLD=2,SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H=8,"
        "SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,SHUFL_BYTES_W=16,SIX31=9,SIX61=6,"
        "STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=1,TAIL_KERNELS=2,TAIL_MIXED31=1,TAIL_TRIGS31=1,"
        "TAIL_TRIGS32=1,TAIL_TRIGS61=1,TW_RAW31=5,WEAVE32=10,WEAVE61=10,WIDE_MID=6,WMUL=2,ZEROHACK_H=0");
  }
  if (spec == "2:512:9:512:202") {
    add("split-weights",
        "AXIS_WEIGHT=5,BIAS61=0,CARRY_FAST2=1,CARRY_FOLD3261=1,CF_IN=0,CF_OUT=0,CRT_HYBRID_ORDER=1,"
        "DIF61=0,FASTFP=2,FIELD_LOAD31=0,FIELD_LOAD61=2,GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,"
        "GRAPH_PRIORITY=0,GRAPH_TAIL=0,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=2,"
        "INPLACE=1,INPLACE_TILE31=16,INPLACE_TILE61=8,L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=65,LAYOUT32=1,"
        "LAYOUT61=1,LOADS=51501,MODM31=1,MULTI_Q=1,NINE_MAD=24,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,"
        "NTT_WEIGHT_TABLE=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL61=0,PAIR61=1,PDL=0,PDL_EARLY=0,"
        "PFA3_FOLD61=1,PFA9_FOLD61=0,PFA_CARRY_SEED=0,PFA_LINEAR=1,PFA_SLAB=1,PFA_TABLE61=1,QROT61=0,"
        "REGCF3261=4,REGMI32=5,REGMI61=104,REGMO32=6,REGMO61=8,REGTS32=50,REGTS61=120,SCALE31_FOLD=1,"
        "SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_DOT7=1,SCALE61_FOLD=1,SCALE61_MUL=0,SCALE61_SMALL=3,"
        "SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,SHUFL_BYTES_W=16,STORES=20,TABMUL_CHAIN32=1,"
        "TAIL_FACTORED_PAIR31=0,TAIL_MIXED31=1,TAIL_TRIGS31=1,TAIL_TRIGS61=1,WEAVE32=277,WEAVE61=277,"
        "WIN9_61=5,XBUF61=2");
    add("packed",
        "BIAS61=0,CARRY_FAST2=1,CARRY_FOLD3261=1,CF_IN=0,CF_OUT=0,CRT_HYBRID_ORDER=1,DIF61=0,FASTFP=3,"
        "FIELD_LOAD31=0,FIELD_LOAD61=2,GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=0,"
        "GRAPH_TAIL=0,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=2,INPLACE=1,INPLACE_TILE31=16,"
        "INPLACE_TILE61=8,L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=65,LAYOUT32=1,LAYOUT61=1,LOADS=51501,"
        "MODM31=1,MULTI_Q=1,NINE_MAD=24,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=0,"
        "NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL61=0,PAIR61=1,PDL=0,PDL_EARLY=0,PFA3_FOLD61=1,PFA9_FOLD61=0,"
        "PFA_CARRY_SEED=0,PFA_LINEAR=1,PFA_SLAB=1,PFA_TABLE61=1,QROT61=0,REGCF3261=4,REGMI32=5,"
        "REGMI61=104,REGMO32=6,REGMO61=8,REGTS32=50,REGTS61=120,SCALE31_FOLD=1,SCALE31_SMALL=3,"
        "SCALE61_BXLOAD=2,SCALE61_DOT7=1,SCALE61_FOLD=1,SCALE61_MUL=0,SCALE61_SMALL=3,SHUFL_BYTES_H31=8,"
        "SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,SHUFL_BYTES_W=16,STORES=20,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=0,"
        "TAIL_MIXED31=1,TAIL_TRIGS31=1,TAIL_TRIGS61=1,WEAVE32=277,WEAVE61=277,WIN9_61=5,XBUF61=2");
  }
  if (spec == "4:512:7:512:202") {
    add("split-weights",
        "AXIS_WEIGHT=5,BIAS61=1,CF_IN=0,CF_OUT=0,CRT_HYBRID_ORDER=1,DFT7_DOT31=5,DIF61=10,DISABLE_MUL64=0,"
        "ENABLE_ALT_MUL64=0,ENABLE_MAD64=0,EVEN31=3,FASTFP=5,FIELD_LOAD31=4,FIELD_LOAD61=4,FIELD_QUEUES=0,"
        "FUSE_WEIGHT_BUTTERFLY=1,GF31_CENTER=7,GF31_FSHR=1,GF31_IMAD=1,GF31_SQUARE=7,GF61_NARROW=0,"
        "GRAPHS=1,GRAPH_BATCH=199,GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=0,H7_CARRY=2,H7_CRT=1,"
        "H7_LINK=3,H7_SHARED=1,H7_WIN61=3,H7_X31=0,H7_X32=0,HOIST_H=0,HOIST_H31=0,HOIST_H32=0,"
        "HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,INPLACE=1,INPLACE_TILE=16,INPLACE_TILE31=16,INPLACE_TILE61=16,"
        "L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=65,LAYOUT32=36,LAYOUT61=13,LOADS=41542,MODM31=2,MULTI_Q=1,"
        "NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,NTT_WEIGHT_TABLE=0,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,"
        "NVRTC_NTT_TAIL31=0,NVRTC_NTT_TAIL61=0,PAIR61=1,PDL=0,PDL_EARLY=0,PFA_DEFER61=0,PFA_LINEAR=1,"
        "PFA_QLOAD=0,PFA_SLAB=3,PFA_TABLE31=1,PFA_TABLE61=1,PFA_TABLE_IN=1,PFA_TABLE_OUT=1,QROT61=19,"
        "REGCF323161=-1,REGMI31=-1,REGMI32=-1,REGMI61=-1,REGMO31=-1,REGMO32=-1,REGMO61=-1,REGTS31=80,"
        "REGTS32=-1,REGTS61=3,SCALE31_FOLD=1,SCALE31_PFA=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_DOT7=1,"
        "SCALE61_FOLD=2,SCALE61_MUL=0,SCALE61_PFA=0,SCALE61_SMALL=3,SHUFL_BYTES_H=8,SHUFL_BYTES_H31=8,"
        "SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,SHUFL_BYTES_W=8,STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=0,"
        "TAIL_KERNELS=2,TAIL_MIXED31=0,TAIL_TRIGS31=0,TAIL_TRIGS32=0,TAIL_TRIGS61=1,TW_RAW31=1,"
        "WEAVE32=10,WEAVE61=10,WIDE_MID=6,ZEROHACK_H=0");
    add("packed",
        "BIAS61=1,CF_IN=0,CF_OUT=0,CRT_HYBRID_ORDER=1,DFT7_DOT31=5,DIF61=10,DISABLE_MUL64=0,ENABLE_ALT_MUL64=0,"
        "ENABLE_MAD64=0,EVEN31=3,FASTFP=7,FIELD_LOAD31=4,FIELD_LOAD61=4,FIELD_QUEUES=0,FUSE_WEIGHT_BUTTERFLY=1,"
        "GF31_CENTER=7,GF31_FSHR=1,GF31_IMAD=1,GF31_SQUARE=7,GF61_NARROW=0,GRAPHS=1,GRAPH_BATCH=199,"
        "GRAPH_ORDER=0,GRAPH_PRIORITY=0,GRAPH_TAIL=0,H7_CARRY=2,H7_CRT=1,H7_LINK=3,H7_SHARED=1,"
        "H7_WIN61=3,H7_X31=0,H7_X32=0,HOIST_H=0,HOIST_H31=0,HOIST_H32=0,HOIST_H61=0,HYBRID_WEIGHT_TABLE=3,"
        "INPLACE=1,INPLACE_TILE=16,INPLACE_TILE31=16,INPLACE_TILE61=16,L1CUDA=3,L2PERSIST=1,L2PERSISTPCT=65,"
        "LAYOUT32=36,LAYOUT61=13,LOADS=41542,MODM31=2,MULTI_Q=1,NOREG=0,NTT_TRANSPOSE31=0,NTT_TRANSPOSE61=0,"
        "NTT_WEIGHT_TABLE=0,NVRTC_NTT_MIDDLE31=0,NVRTC_NTT_MIDDLE61=0,NVRTC_NTT_TAIL31=0,NVRTC_NTT_TAIL61=0,"
        "PAIR61=1,PDL=0,PDL_EARLY=0,PFA_DEFER61=0,PFA_LINEAR=1,PFA_QLOAD=0,PFA_SLAB=3,PFA_TABLE31=1,"
        "PFA_TABLE61=1,PFA_TABLE_IN=1,PFA_TABLE_OUT=1,QROT61=19,REGCF323161=-1,REGMI31=-1,REGMI32=-1,"
        "REGMI61=-1,REGMO31=-1,REGMO32=-1,REGMO61=-1,REGTS31=80,REGTS32=-1,REGTS61=3,SCALE31_FOLD=1,"
        "SCALE31_PFA=1,SCALE31_SMALL=3,SCALE61_BXLOAD=2,SCALE61_DOT7=1,SCALE61_FOLD=2,SCALE61_MUL=0,"
        "SCALE61_PFA=0,SCALE61_SMALL=3,SHUFL_BYTES_H=8,SHUFL_BYTES_H31=8,SHUFL_BYTES_H32=8,SHUFL_BYTES_H61=16,"
        "SHUFL_BYTES_W=8,STORES=0,TABMUL_CHAIN32=1,TAIL_FACTORED_PAIR31=0,TAIL_KERNELS=2,TAIL_MIXED31=0,"
        "TAIL_TRIGS31=0,TAIL_TRIGS32=0,TAIL_TRIGS61=1,TW_RAW31=1,WEAVE32=10,WEAVE61=10,WIDE_MID=6,"
        "ZEROHACK_H=0");
  }
  }
  if(options.size()<2) return false;
  auto timing = [&](const Option& o, int quick) {
    return timeConfig(exponent,s,e.fft,{},quick,nullptr,o.values);
  };
  // Compile and check all options before timing. A compilation pause can
  // cool the GPU and bias a single first result by several percent.
  log("CUDA profiles for %s, %u complete settings\n",spec.c_str(),u32(options.size()));
  for(auto& o: options)
    if(!std::isfinite(timing(o,5))) o.times.push_back(numeric_limits<double>::infinity());
  size_t n=options.size();
  // Warm the compiled kernels before scoring. Use the production 1000-step
  // Gerbicz block with fresh timings, in forward, reverse and offset order.
  for (auto& o : options) if(o.times.empty())
    if(!std::isfinite(timing(o,2))) o.times.push_back(numeric_limits<double>::infinity());
  for(size_t r=0;r<3;++r) {
    for(size_t j=0;j<n;++j) {
      auto& o=options[r==0 ? j : r==1 ? n-1-j : (j+(n+1)/2)%n];
      if(o.times.size()!=r || (!o.times.empty()&&!std::isfinite(o.times.back()))) continue;
      o.times.push_back(timing(o,1));
    }
  }
  for (auto& o: options) {
    if(o.times.size()!=3 || !std::ranges::all_of(o.times,[](double x){return std::isfinite(x);})) continue;
    auto v=o.times;
    std::sort(v.begin(),v.end());
    o.median=v[1];
    log("  %s  %.3f, %.3f, %.3f  median %.3f us/iter\n",
        o.name.c_str(),o.times[0],o.times[1],o.times[2],o.median);
  }
  auto& initial=options.front();
  auto* best=&initial;
  for(auto& o: options) if(o.median < best->median) best=&o;
  if(!std::isfinite(best->median)) return false;
  if(best!=&initial && std::isfinite(initial.median)) {
    unsigned wins=0;
    for(unsigned j=0;j<3;++j) wins+=best->times[j]<initial.times[j];
    if(wins<2 || best->median>=initial.median*0.999) best=&initial;
  }
  // Recreate the selected profile. The score is the measured median.
  if(!std::isfinite(timing(*best,2))) return false;
  e.uses=best->values;
  if (small) {
    log("Verified low-exponent profile %s for %s, %.3f us/iter, %u keys\n",
        best->name.c_str(),spec.c_str(),best->median,u32(e.uses.size()));
    return true;
  }
  e.cost=best->median;
  log("Verified CUDA profile %s for %s, %.3f us/iter, %u keys\n",
      best->name.c_str(),spec.c_str(),e.cost,u32(e.uses.size()));
  // Do not replace the full-range selection cost with a lower-exponent time.
  int const requested = local.value("TUNE_EXP",0);
  if (spec=="4:512:6:512:202" && !local.isCommandLineUse("QR25") &&
      (!requested || (requested >= 144967297 && requested <= 146000000)))
    waveProfile(s, requested ? u64(requested) : 145158329ull, e, true);
  return true;
}
#endif

void Tune::refineCandidates(const vector<TuneEntry>& candidates, int quick, bool registers, bool execution) {
  TuneCandidatePool<TuneEntry> pool;
  for (const auto& e : candidates) pool.add(e);
  if (pool.entries().empty()) return;
  vector<TuneEntry> const previous = TuneEntry::readTuneFile(*shared.args);
  log("Refining all %u eligible candidates before final cost/capacity pruning.\n", u32(pool.entries().size()));
  auto refine = [&](TuneEntry e, size_t i, size_t count) {
    log("Candidate profile %u/%u: %s, screened %.3f us/iter, max exponent %" PRIu64 "\n",
        u32(i + 1), u32(count), e.fft.spec().c_str(), e.cost, e.fft.maxExp());
    // Negative results from another shape or another execution profile are not a pruning rule here.
    wmul1Results.clear();
    tailAltResults.clear();
#ifdef CUDA_BACKEND
    if (execution && waveProfileDevice(shared) && waveProfileShape(e.fft.shape) &&
        waveProfile(shared, primes.prevPrime(e.fft.maxExp()),e)) return e;
#endif
    Args const profileArgs = shared.args->withFftUses(e.fft.spec(), e.uses, false);
    if (registers && canTuneRegs() && !profileArgs.value("NOREG", 0)) {
      e = regTuneEntry(e, quick, regLimits(shared.context->deviceId()));
    }
    if (execution) e = refineExecutionEntry(std::move(e), quick);
    return e;
  };
  auto save = [&](const auto& state) {
    // This file is deliberately unpruned, and is never read for production FFT selection.
    // It records progress; it is not an automatically reusable cross-device timing cache.
    CycleFile file{"tune-candidates.txt"};
    file->printf("# Unpruned candidate profiles: %u/%u refined; tune.txt is the provisional production frontier.\n",
                 u32(state.completed()), u32(state.entries().size()));
    for (size_t i = 0; i < state.entries().size(); ++i) {
      auto const& e = state.entries()[i];
      file->printf("# %s\n%9.4f %s # %" PRIu64, i < state.completed() ? "refined" : "pending",
                   e.cost, e.fft.spec().c_str(), e.fft.maxExp());
      for (auto const& [key, value] : e.uses) file->printf(", %s=%s", key.c_str(), value.c_str());
      file->write("\n");
    }
    TuneEntry::writeTuneFile(state.frontier(previous));
  };
  pool.refineAll(refine, save);
}

void Tune::tuneEntryExecution(int quick, const vector<FFTShape>& onlyShapes, u64 minExp, u64 maxExp) {
  vector<TuneEntry> const entries = TuneEntry::readTuneFile(*shared.args);
  vector<TuneEntry> candidates;
  for (u32 i = 0; i < entries.size(); ++i) {
    auto const& e = entries[i];
    u64 const lowestExp = i ? entries[i - 1].fft.maxExp() + 1 : 0;
    if ((onlyShapes.empty() || std::ranges::any_of(onlyShapes, [&](const FFTShape& s) {
          return s.spec() == e.fft.shape.spec();
        })) && e.fft.maxExp() >= minExp && lowestExp <= maxExp) candidates.push_back(e);
  }
  refineCandidates(candidates, quick, false, true);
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

    // 4K widths store data on variants 100, 101, 202, 110, 111, 212
    u32 bpw_variants[NUM_BPW_ENTRIES] = {000, 101, 202, 10, 111, 212};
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

template<typename T>
static void add(vector<T>& a, const vector<T>& b) {
  a.insert(a.end(), b.begin(), b.end());
}

void Tune::ctune() {
  Args  const*args = shared.args;

  vector<string> ctune = args->ctune;
  if (ctune.empty()) { ctune.emplace_back("IN_WG=256,128,64;IN_SIZEX=32,16,8;OUT_WG=256,128,64;OUT_SIZEX=32,16,8"); }

  vector<vector<TuneConfig>> configsVect;
  configsVect.reserve(ctune.size());
for (const string& s : ctune) {
    configsVect.push_back(getTuneConfigs(s));
  }

  vector<Entry> results;

  auto shapes = FFTShape::multiSpec(args->fftSpec);
  {
    string str;
    for (const auto& s : shapes) { str += s.spec() + ','; }
    if (!str.empty()) { str.pop_back(); }
    log("FFTs: %s\n", str.c_str());
  }

  for (FFTShape const shape : shapes) {
    FFTConfig const fft{shape, 101, CARRY_32};
    u64 const exponent = primes.prevPrime(fft.maxExp());
    // log("tuning %10s with exponent %" PRIu64 "\n", fft.shape.spec().c_str(), exponent);

    vector<int> bestPos(configsVect.size());
    Entry best{.shape={}, .config={}, .cost=1e9};

    for (u32 i = 0; i < configsVect.size(); ++i) {
      for (u32 pos = i ? 1 : 0; pos < configsVect[i].size(); ++pos) {
        vector<KeyVal> c;

        for (u32 k = 0; k < i; ++k) {
          add(c, configsVect[k][bestPos[k]]);
        }
        add(c, configsVect[i][pos]);
        for (u32 k = i + 1; k < configsVect.size(); ++k) {
          add(c, configsVect[k][bestPos[k]]);
        }
        auto cost = timeConfig(exponent, shared, fft, c);

        bool const isBest = (cost < best.cost);
        if (isBest) {
          bestPos[i] = pos;
          best = {.shape=shape, .config=c, .cost=cost};
        }
        log("%c %6.0f : %s %s\n",
            isBest ? '*' : ' ', cost, shape.spec().c_str(), toString(c).c_str());
      }
    }
    results.push_back(best);
    log("%s", formatEntry(best).c_str());
  }
  log("\nBest configs (lines can be copied to config.txt):\n%s", formatConfigResults(results).c_str());
}

// Add better -use settings to list of changes to be made to config.txt
static void configsUpdate(double current_cost, double best_cost, double threshold, const char *key, u32 value, vector<pair<string,int>> &newConfigKeyVals, vector<pair<string,int>> &suggestedConfigKeyVals) {
  if (best_cost == current_cost) return;
  if (!std::isfinite(best_cost)) return;     // every setting failed its check (Gpu::timePRP returned infinity)
  // If best cost is better than current cost by a substantial margin (the threshold) then add the key value pair to suggestedConfigKeyVals
  if (best_cost < (1.0 - threshold) * current_cost)
    newConfigKeyVals.emplace_back(key, value);
  // Otherwise, add the key value pair to newConfigKeyVals
  else
    suggestedConfigKeyVals.emplace_back(key, value);
}

void Tune::tune() {
  Args *args = shared.args;
  vector<FFTShape> shapes = FFTShape::multiSpec(args->fftSpec);

  // There are some options and variants that are different based on GPU manufacturer
  bool const AMDGPU = isAmdGpu(shared.context->deviceId());
  bool const NVIDIAGPU = isNvidiaGpu(shared.context->deviceId());
  int const NO_ASM = args->value("NO_ASM", 0);
  // Variant zero (BCAST) needs either an AMD GPU whose OpenCL compiler has the amdgcn builtins, or an nVidia GPU
  // new enough for shfl.sync (sm_30+; Gpu::make otherwise runs it as variant one).  Have NO_ASM bypass variant zero.
  bool const VARIANT0 = !NO_ASM
    && ((AMDGPU && hasAmdBcastBuiltins(shared.context->get(), shared.context->deviceId()))
        || (NVIDIAGPU && getNvidiaComputeCapability(shared.context->deviceId()) >= 300));

  bool tune_config = true;
  bool execution_only = false;
  bool regs_only = false;
  bool variants_only = false;
  double fine_pct = 0;                          // -tune fine: FFTs within this percent of earning a tune.txt entry get their register limits tuned
  bool time_FFTs = false;
  bool time_NTTs = false;
  u32 time_FP32 = 1;                            // FFTs with an FP32 part, an optional group (fp32=0 is the old nofp32)
  u32 time_FFT6431 = 0;                         // FP64+M31 FFTs, an optional group like the ones below
  // Optional groups of FFTs: 0 = don't time them, 1 = time them, 2 = time only the groups set to 2.  A bare name means 1.
  u32 time_1K_256 = 0;                          // 1K:256 and 256:1K shapes (512:512 is almost always better)
  u32 time_4K = 0;                              // The 4K-wide shapes that are not favored (height < 1K or middle < 9)
  u32 time_M61 = 0;                             // Type 3, M61-only NTTs
  u32 time_PFA = 1;                             // Hybrid FFT/NTTs (an FP32 or FP64 part) with a non-power-of-two middle.  Timed by default.
  bool time_inplace_only = NVIDIAGPU;           // Default is nVidia is better off with INPLACE=1, AMD GPUs need to time extra options used when INPLACE=0
  int quick = 7;                                // Run config from slowest (quick=1) to fastest (quick=10)
  u64 min_exponent = 75000000;
  u64 max_exponent = 350000000;
  if (!args->fftSpec.empty()) { min_exponent = 0; max_exponent = 1000000000000ull; }
  bool range_given = false;                     // minexp= or maxexp= was given
  u32 warmup_secs = 300;                        // Seconds the GPU runs before the first timing (warmup=)

  // Parse input args
  for (const string& s : split(args->tune, ',')) {
    if (s.empty()) continue;
    if (s == "noconfig") tune_config = false;
    if (s == "execution") execution_only = true;
    if (s == "regs") regs_only = true;
    if (s == "variants") variants_only = true;
    if (s == "fine") fine_pct = 2;
    if (s == "fp64") time_FFTs = true;
    if (s == "ntt") time_NTTs = true;
    if (s == "fp6431") time_FFT6431 = 1;         // It is rare to have a GPU good at both FP64 and integer ops.  TitanV is one.  Allow tuning FFT6431.
    if (s == "nofp32") time_FP32 = 0;            // Workaround bug in some openCL compilers that cannot compile our FP32 openCL code.  Same as fp32=0.
    if (s == "fp32") time_FP32 = 1;
    if (s == "inplace") time_inplace_only = true;
    if (s == "1k256") time_1K_256 = 1;
    if (s == "4k") time_4K = 1;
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
      if (keyVal.front() == "4k") time_4K = stoi(keyVal.back());
      if (keyVal.front() == "m61") time_M61 = stoi(keyVal.back());
      if (keyVal.front() == "pfa") time_PFA = stoi(keyVal.back());
      if (keyVal.front() == "fp6431") time_FFT6431 = stoi(keyVal.back());
      if (keyVal.front() == "fp32") time_FP32 = stoi(keyVal.back());
      if (keyVal.front() == "fine") fine_pct = stod(keyVal.back());
      if (keyVal.front() == "tk") tkOption = keyVal.back() == "auto" ? -1 : stoi(keyVal.back());
    }
  }
  quick = std::max(quick, 1);
  quick = std::min(quick, 10);
  bool waveDefault = false;
#ifdef CUDA_BACKEND
  // An explicit list of supported geometries can bypass the global
  // coordinate search. Preserve special tuning modes and group filters.
  bool simpleRequest=true;
  for(const auto& x: split(args->tune,',')) {
    if(!x.empty() && x!="execution" && !x.starts_with("warmup=") &&
       !x.starts_with("quick=") && !x.starts_with("workers=")) simpleRequest=false;
  }
  waveDefault = args->fftSpec.empty() && args->tune.empty() &&
      waveProfileDevice(shared) && shared.args->value("TUNE_PRESETS",2)==2;
  if (waveDefault) {
    shapes = FFTShape::multiSpec("4:512:6:512,2:512:9:512,1:512:8:512,4:512:7:512");
    log("Wavefront profile scan on CUDA SM 12.0. Use -use TUNE_PRESETS=1 for the general range.\n");
  }
  if((waveDefault || !args->fftSpec.empty()) && !shapes.empty() && simpleRequest &&
     waveProfileDevice(shared) && ranges::all_of(shapes,waveProfileShape)) {
    execution_only=true;
    if(args->tune.find("warmup=")==string::npos) warmup_secs=20;
    log("Measuring CUDA profiles for all %u requested geometries before selection\n",u32(shapes.size()));
  }
#endif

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

  if (execution_only) {
    if (!tune_config || regs_only || variants_only || fine_pct > 0) throw "-tune execution cannot be combined with noconfig, regs, variants or fine";
    auto entries = TuneEntry::readTuneFile(*args);
    auto requested = (args->fftSpec.empty() && !waveDefault) ? vector<FFTShape>{} : shapes;
    if (requested.empty() && entries.empty()) requested.push_back(FFTShape(FFT3161, 512, 7, 512));
    for (auto const& shape : requested) {
      if (std::ranges::any_of(entries, [&](auto const& e) { return e.fft.shape.spec() == shape.spec(); })) continue;
      FFTConfig const fft{shape, shape.fft_type == FFT64 ? 101u : 202u, CARRY_AUTO};
      auto const uses = TuneEntry::usesFor(*args, fft);
      double const cost = timeConfig(primes.prevPrime(fft.maxExp()), shared, fft, {}, 1, nullptr, uses);
      if (!std::isfinite(cost)) throw "no verified initial execution profile";
      entries.push_back(TuneEntry{cost, fft, uses});
    }
    if (requested.empty()) {
      tuneEntryExecution(quick, {}, range_given ? min_exponent : 0,
                         range_given ? max_exponent : UINT64_MAX / 2);
    } else {
      vector<TuneEntry> candidates;
      for (const auto& e : entries) {
        if (std::ranges::any_of(requested, [&](const FFTShape& shape) { return shape.spec() == e.fft.shape.spec(); })
            && (!range_given || (e.fft.maxExp() >= min_exponent && e.fft.maxExp() <= 1.3 * max_exponent))) {
          candidates.push_back(e);
        }
      }
      refineCandidates(candidates, quick, false, true);
    }
    return;
  }

  // Only (re)tune the register limits of the existing tune.txt entries -- those of the -fft shapes, if given, and those used for the
  // exponents between minexp and maxexp, if either is given
  if (regs_only) {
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
    variantTune(quick, VARIANT0, args->fftSpec.empty() ? vector<FFTShape>{} : shapes,
                range_given ? min_exponent : 0, range_given ? max_exponent : UINT64_MAX / 2);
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
  bool const onlyGroups = time_1K_256 == 2 || time_4K == 2 || time_M61 == 2 || time_PFA == 2 || time_FFT6431 == 2 || time_FP32 == 2;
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
    auto const originalFlags = args->flags;
    auto const originalPerFft = args->perFftConfig;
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
      FFTConfig fft{defaultFFTShape, 101, CARRY_32};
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
        fft = smallest(FFT64, 101, fft);
        ntt = smallest(FFT3161, 202, ntt);
        log("Timing them at %" PRIu64 ", the middle of the exponent range\n", probe_exponent);
      }
      double const fp64_time = timeConfig(probe_exponent, shared, fft, {}, quick);
      log("Time for FP64 FFT %12s is %6.1f\n", fft.spec().c_str(), fp64_time);
      double const ntt_time = timeConfig(probe_exponent, shared, ntt, {}, quick);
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
    }

    log("\n");
    log("Beginning timing of various options.  These settings will be appended to config.txt.\n");
    log("Please read config.txt after -tune completes.\n");
    log("\n");

    u32 const variant = (defaultShape == &defaultFFTShape) ? 101 : 202;
//GW: if fft spec on the command line specifies a variant then we should use that variant (I get some interesting results with 000 vs 101 vs 201 vs 202 likely due to rocm optimizer)

    // IN_WG/SIZEX, OUT_WG/SIZEX, PAD, MIDDLE_IN/OUT_LDS_TRANSPOSE apply only if INPLACE=0
    // The default INPLACE, as in clDefines (Gpu.cpp): 1 on nVidia, 2 on wave32 AMD, 0 otherwise
    u32 const default_inplace = NVIDIAGPU ? 1 : AMDGPU && getAmdWavefrontWidth(shared.context->deviceId()) == 32 ? 2 : 0;
    u32 const current_inplace = args->value("INPLACE", default_inplace);
    args->flags["INPLACE"] = to_string(0);

    // Find best IN_WG,IN_SIZEX,OUT_WG,OUT_SIZEX settings
    if (!time_inplace_only) {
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
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using IN_WG=%u, IN_SIZEX=%u is %6.1f\n", fft.spec().c_str(), in_wg, in_sizex, cost);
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
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using OUT_WG=%u, OUT_SIZEX=%u is %6.1f\n", fft.spec().c_str(), out_wg, out_sizex, cost);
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
    if (!time_inplace_only) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_pad = 0;
      u32 const current_pad = args->value("PAD", AMDGPU ? 256 : 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const pad : {0, 64, 128, 256, 512}) {
        args->flags["PAD"] = to_string(pad);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using PAD=%u is %6.1f\n", fft.spec().c_str(), pad, cost);
        if (pad == current_pad) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_pad = pad; }
      }
      log("Best PAD is %u bytes.  Default PAD is %u bytes.\n", best_pad, AMDGPU ? 256 : 0);
      configsUpdate(current_cost, best_cost, 0.000, "PAD", best_pad, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["PAD"] = to_string(best_pad);
    }

    // Find best MIDDLE_IN_LDS_TRANSPOSE setting
    if (!time_inplace_only) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_middle_in_lds_transpose = 0;
      u32 const current_middle_in_lds_transpose = args->value("MIDDLE_IN_LDS_TRANSPOSE", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const middle_in_lds_transpose : {0, 1}) {
        args->flags["MIDDLE_IN_LDS_TRANSPOSE"] = to_string(middle_in_lds_transpose);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using MIDDLE_IN_LDS_TRANSPOSE=%u is %6.1f\n", fft.spec().c_str(), middle_in_lds_transpose, cost);
        if (middle_in_lds_transpose == current_middle_in_lds_transpose) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_middle_in_lds_transpose = middle_in_lds_transpose; }
      }
      log("Best MIDDLE_IN_LDS_TRANSPOSE is %u.  Default MIDDLE_IN_LDS_TRANSPOSE is 1.\n", best_middle_in_lds_transpose);
      configsUpdate(current_cost, best_cost, 0.000, "MIDDLE_IN_LDS_TRANSPOSE", best_middle_in_lds_transpose, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["MIDDLE_IN_LDS_TRANSPOSE"] = to_string(best_middle_in_lds_transpose);
    }

    // Find best MIDDLE_OUT_LDS_TRANSPOSE setting
    if (!time_inplace_only) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_middle_out_lds_transpose = 0;
      u32 const current_middle_out_lds_transpose = args->value("MIDDLE_OUT_LDS_TRANSPOSE", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const middle_out_lds_transpose : {0, 1}) {
        args->flags["MIDDLE_OUT_LDS_TRANSPOSE"] = to_string(middle_out_lds_transpose);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using MIDDLE_OUT_LDS_TRANSPOSE=%u is %6.1f\n", fft.spec().c_str(), middle_out_lds_transpose, cost);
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
    }
    // Find best INPLACE setting
    else {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_inplace = 0;
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const inplace : {0, 1, 2}) {        // 1 = nVidia friendly layout, 2 = AMD friendly layout
        args->flags["INPLACE"] = to_string(inplace);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using INPLACE=%u is %6.1f\n", fft.spec().c_str(), inplace, cost);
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

      // Find best FFT data LOADS setting
      if (true) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_fft_load = 0;
        double best_cost = -1.0;
        for (u32 const fft_load : {0, 1, 2, 3, 4}) {
          if (fft_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["LOADS"] = to_string(loads / 10 * 10 + fft_load);
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using FFT load=%u is %6.1f\n", fft.spec().c_str(), fft_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_fft_load = fft_load; }
        }
        log("Best FFT load is %u.  Default is 0.\n", best_fft_load);
        loads = loads / 10 * 10 + best_fft_load;
        args->flags["LOADS"] = to_string(loads);
      }

      // Find best FFT data STORES setting
      if (true) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_fft_store = 0;
        double best_cost = -1.0;
        for (u32 const fft_store : {0, 1, 2, 3}) {
          if (fft_store >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["STORES"] = to_string(stores / 10 * 10 + fft_store);
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using FFT store=%u is %6.1f\n", fft.spec().c_str(), fft_store, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_fft_store = fft_store; }
        }
        log("Best FFT store is %u.  Default is 0.\n", best_fft_store);
        stores = stores / 10 * 10 + best_fft_store;
        args->flags["STORES"] = to_string(stores);
      }

      // Find best carryShuttle LOADS/STORES settings
      if (true) {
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
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using carry shuttle load=%u, store=%u is %6.1f\n", fft.spec().c_str(), cs_load, cs_store, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_cs_load = cs_load; best_cs_store = cs_store; }
        }
        log("Best carry shuttle load/store is %u/%u.  Default is 0/0.\n", best_cs_load, best_cs_store);
        loads = loads / 100 * 100 + best_cs_load * 10 + loads % 10;
        stores = stores / 100 * 100 + best_cs_store * 10 + stores % 10;
        args->flags["LOADS" ] = to_string(loads);
        args->flags["STORES"] = to_string(stores);
      }

      // Find best TRIG frequently used data LOADS setting
      if (true) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_trig_load = 0;
        double best_cost = -1.0;
        for (u32 const trig_load : {0, 5}) {
          if (trig_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["LOADS"] = to_string(loads / 1000 * 1000 + trig_load * 100 + loads % 100);
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using Trig frequently used load=%u is %6.1f\n", fft.spec().c_str(), trig_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_trig_load = trig_load; }
        }
        log("Best Trig frequently used load is %u.  Default is 0.\n", best_trig_load);
        loads = loads / 1000 * 1000 + best_trig_load * 100 + loads % 100;
        args->flags["LOADS" ] = to_string(loads);
      }

      // Find best TRIG several uses data LOADS setting
      if (true) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_trig_load = 0;
        double best_cost = -1.0;
        for (u32 const trig_load : {0, 1, 2, 3, 4, 5}) {
          if (trig_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["LOADS"] = to_string(loads / 10000 * 10000 + trig_load * 1000 + loads % 1000);
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using Trig several uses load=%u is %6.1f\n", fft.spec().c_str(), trig_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_trig_load = trig_load; }
        }
        log("Best Trig several uses load is %u.  Default is 0.\n", best_trig_load);
        loads = loads / 10000 * 10000 + best_trig_load * 1000 + loads % 1000;
        args->flags["LOADS" ] = to_string(loads);
      }

      // Find best TRIG used once data LOADS setting
      if (true) {
        FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
        u64 const exponent = primes.prevPrime(fft.maxExp());
        u32 best_trig_load = 0;
        double best_cost = -1.0;
        for (u32 const trig_load : {0, 1, 2, 3, 4, 5}) {
          if (trig_load >= 2 && (!NVIDIAGPU || NO_ASM)) continue;
          args->flags["LOADS"] = to_string(trig_load * 10000 + loads % 10000);
          double const cost = timeConfig(exponent, shared, fft, {}, quick);
          if (args->verbose) log("Time for %12s using Trig used once load=%u is %6.1f\n", fft.spec().c_str(), trig_load, cost);
          if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_trig_load = trig_load; }
        }
        log("Best Trig used once load is %u.  Default is 0.\n", best_trig_load);
        loads = best_trig_load * 10000 + loads % 10000;
        args->flags["LOADS" ] = to_string(loads);
      }

      // Write accumulated LOADS/STORES settings
      configsUpdate(1.000, 0.000, 0.000, "LOADS", loads, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["LOADS"] = to_string(loads);
      configsUpdate(1.000, 0.000, 0.000, "STORES", stores, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["STORES"] = to_string(stores);
    }

#ifndef CUDA_BACKEND
    // Find best FAST_BARRIER setting.  Skip it where it provably can't do anything: base.cl forces it off
    // whenever the compiled wavefront isn't 64 (RDNA under ROCm's OpenCL compiler always picks 32) or the
    // device is CDNA2/CDNA3 (gfx90a, gfx94x/gfx95x -- wave64 too, but with the same non-waiting barrier as
    // RDNA), so testing FAST_BARRIER=1 there would just repeat the FAST_BARRIER=0 timing.
    if (!amdFastBarrierUnsafe(shared.context->deviceId())) {                 // FAST_BARRIER now works for nVidia GPUs too (from what I've seen)
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_fast_barrier = 0;
      u32 const current_fast_barrier = args->value("FAST_BARRIER", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const fast_barrier : {0, 1}) {
        args->flags["FAST_BARRIER"] = to_string(fast_barrier);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using FAST_BARRIER=%u is %6.1f\n", fft.spec().c_str(), fast_barrier, cost);
        if (fast_barrier == current_fast_barrier) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_fast_barrier = fast_barrier; }
      }
      log("Best FAST_BARRIER is %u.  Default FAST_BARRIER is 0.\n", best_fast_barrier);
      configsUpdate(current_cost, best_cost, 0.000, "FAST_BARRIER", best_fast_barrier, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["FAST_BARRIER"] = to_string(best_fast_barrier);
    }
#endif

    // Find best TAIL_TRIGS setting
    if (time_FFTs) {
      FFTConfig const fft{defaultFFTShape, 101, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS", 2);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1, 2}) {
        args->flags["TAIL_TRIGS"] = to_string(tail_trigs);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TAIL_TRIGS=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS is %u.  Default TAIL_TRIGS is 2.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS"] = to_string(best_tail_trigs);
    }

    // Find best TAIL_TRIGS31 setting
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF31) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS31", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1}) {
        args->flags["TAIL_TRIGS31"] = to_string(tail_trigs);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TAIL_TRIGS31=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS31 is %u.  Default TAIL_TRIGS31 is 0.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS31", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS31"] = to_string(best_tail_trigs);
    }

    // Find best TAIL_TRIGS32 setting
    if (time_NTTs && time_FP32) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.FFT_FP32) fft = FFTConfig(FFTShape(FFT3261, 512, 8, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(u64(fft.maxBpw() * 0.95 * fft.shape.size()));   // Back off the maxExp as different settings will have different maxBpw
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS32", 2);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1, 2}) {
        args->flags["TAIL_TRIGS32"] = to_string(tail_trigs);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TAIL_TRIGS32=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS32 is %u.  Default TAIL_TRIGS32 is 2.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS32", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS32"] = to_string(best_tail_trigs);
    }

    // Find best TAIL_TRIGS61 setting
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF61) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_trigs = 0;
      u32 const current_tail_trigs = args->value("TAIL_TRIGS61", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_trigs : {0, 1}) {
        args->flags["TAIL_TRIGS61"] = to_string(tail_trigs);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TAIL_TRIGS61=%u is %6.1f\n", fft.spec().c_str(), tail_trigs, cost);
        if (tail_trigs == current_tail_trigs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_trigs = tail_trigs; }
      }
      log("Best TAIL_TRIGS61 is %u.  Default TAIL_TRIGS61 is 0.\n", best_tail_trigs);
      configsUpdate(current_cost, best_cost, 0.003, "TAIL_TRIGS61", best_tail_trigs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_TRIGS61"] = to_string(best_tail_trigs);
    }

    // Find best TABMUL_CHAIN setting
    if (time_FFTs) {
      FFTConfig const fft{defaultFFTShape, 101, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tabmul_chain = 0;
      u32 const current_tabmul_chain = args->value("TABMUL_CHAIN", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tabmul_chain : {0, 1}) {
        args->flags["TABMUL_CHAIN"] = to_string(tabmul_chain);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TABMUL_CHAIN=%u is %6.1f\n", fft.spec().c_str(), tabmul_chain, cost);
        if (tabmul_chain == current_tabmul_chain) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tabmul_chain = tabmul_chain; }
      }
      log("Best TABMUL_CHAIN is %u.  Default TABMUL_CHAIN is 0.\n", best_tabmul_chain);
      configsUpdate(current_cost, best_cost, 0.003, "TABMUL_CHAIN", best_tabmul_chain, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TABMUL_CHAIN"] = to_string(best_tabmul_chain);
    }

    // Find best TABMUL_CHAIN31 setting
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF31) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tabmul_chain = 0;
      u32 const current_tabmul_chain = args->value("TABMUL_CHAIN31", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tabmul_chain : {0, 1}) {
        args->flags["TABMUL_CHAIN31"] = to_string(tabmul_chain);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TABMUL_CHAIN31=%u is %6.1f\n", fft.spec().c_str(), tabmul_chain, cost);
        if (tabmul_chain == current_tabmul_chain) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tabmul_chain = tabmul_chain; }
      }
      log("Best TABMUL_CHAIN31 is %u.  Default TABMUL_CHAIN31 is 0.\n", best_tabmul_chain);
      configsUpdate(current_cost, best_cost, 0.003, "TABMUL_CHAIN31", best_tabmul_chain, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TABMUL_CHAIN31"] = to_string(best_tabmul_chain);
    }

    // Find best TABMUL_CHAIN32 setting
    if (time_NTTs && time_FP32) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.FFT_FP32) fft = FFTConfig(FFTShape(FFT3261, 512, 8, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(u64(fft.maxBpw() * 0.95 * fft.shape.size()));   // Back off the maxExp as different settings will have different maxBpw
      u32 best_tabmul_chain = 0;
      u32 const current_tabmul_chain = args->value("TABMUL_CHAIN32", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tabmul_chain : {0, 1}) {
        args->flags["TABMUL_CHAIN32"] = to_string(tabmul_chain);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TABMUL_CHAIN32=%u is %6.1f\n", fft.spec().c_str(), tabmul_chain, cost);
        if (tabmul_chain == current_tabmul_chain) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tabmul_chain = tabmul_chain; }
      }
      log("Best TABMUL_CHAIN32 is %u.  Default TABMUL_CHAIN32 is 0.\n", best_tabmul_chain);
      configsUpdate(current_cost, best_cost, 0.003, "TABMUL_CHAIN32", best_tabmul_chain, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TABMUL_CHAIN32"] = to_string(best_tabmul_chain);
    }

    // Find best TABMUL_CHAIN61 setting
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF61) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tabmul_chain = 0;
      u32 const current_tabmul_chain = args->value("TABMUL_CHAIN61", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tabmul_chain : {0, 1}) {
        args->flags["TABMUL_CHAIN61"] = to_string(tabmul_chain);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TABMUL_CHAIN61=%u is %6.1f\n", fft.spec().c_str(), tabmul_chain, cost);
        if (tabmul_chain == current_tabmul_chain) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tabmul_chain = tabmul_chain; }
      }
      log("Best TABMUL_CHAIN61 is %u.  Default TABMUL_CHAIN61 is 0.\n", best_tabmul_chain);
      configsUpdate(current_cost, best_cost, 0.003, "TABMUL_CHAIN61", best_tabmul_chain, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TABMUL_CHAIN61"] = to_string(best_tabmul_chain);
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
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using MODM31=%u is %6.1f\n", fft.spec().c_str(), modm31, cost);
        if (modm31 == current_modm31) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_modm31 = modm31; }
      }
      log("Best MODM31 is %u.  Default MODM31 is %u.\n", best_modm31, defaultModM31);
      configsUpdate(current_cost, best_cost, 0.000, "MODM31", best_modm31, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["MODM31"] = to_string(best_modm31);
    }

    // Find best UNROLL_W setting
    if (true) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_unroll_w = 0;
      u32 const current_unroll_w = args->value("UNROLL_W", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const unroll_w : {0, 1}) {
        args->flags["UNROLL_W"] = to_string(unroll_w);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using UNROLL_W=%u is %6.1f\n", fft.spec().c_str(), unroll_w, cost);
        if (unroll_w == current_unroll_w) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_unroll_w = unroll_w; }
      }
      log("Best UNROLL_W is %u.  Default UNROLL_W is 1.\n", best_unroll_w);
      configsUpdate(current_cost, best_cost, 0.003, "UNROLL_W", best_unroll_w, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["UNROLL_W"] = to_string(best_unroll_w);
    }

    // Find best UNROLL_H setting
    if (true) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_unroll_h = 0;
      u32 const current_unroll_h = args->value("UNROLL_H", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const unroll_h : {0, 1}) {
        args->flags["UNROLL_H"] = to_string(unroll_h);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using UNROLL_H=%u is %6.1f\n", fft.spec().c_str(), unroll_h, cost);
        if (unroll_h == current_unroll_h) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_unroll_h = unroll_h; }
      }
      log("Best UNROLL_H is %u.  Default UNROLL_H is 1.\n", best_unroll_h);
      configsUpdate(current_cost, best_cost, 0.003, "UNROLL_H", best_unroll_h, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["UNROLL_H"] = to_string(best_unroll_h);
    }

    // Find best 256RADIX8_W setting.  It only matters at a width of 256, so time the default shape with width and height 256.
    if (true) {
      FFTConfig const fft{FFTShape(defaultShape->fft_type, 256, defaultShape->middle, 256), variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_radix8_w = 0;
      u32 const current_radix8_w = args->value("256RADIX8_W", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const radix8_w : {0, 1}) {
        args->flags["256RADIX8_W"] = to_string(radix8_w);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using 256RADIX8_W=%u is %6.1f\n", fft.spec().c_str(), radix8_w, cost);
        if (radix8_w == current_radix8_w) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_radix8_w = radix8_w; }
      }
      log("Best 256RADIX8_W is %u.  Default 256RADIX8_W is 0.\n", best_radix8_w);
      configsUpdate(current_cost, best_cost, 0.003, "256RADIX8_W", best_radix8_w, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["256RADIX8_W"] = to_string(best_radix8_w);
    }

    // Find best 256RADIX8_H setting.  It only matters at a height of 256, so time the default shape with height and width 256.
    if (true) {
      FFTConfig const fft{FFTShape(defaultShape->fft_type, 256, defaultShape->middle, 256), variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_radix8_h = 0;
      u32 const current_radix8_h = args->value("256RADIX8_H", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const radix8_h : {0, 1}) {
        args->flags["256RADIX8_H"] = to_string(radix8_h);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using 256RADIX8_H=%u is %6.1f\n", fft.spec().c_str(), radix8_h, cost);
        if (radix8_h == current_radix8_h) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_radix8_h = radix8_h; }
      }
      log("Best 256RADIX8_H is %u.  Default 256RADIX8_H is 0.\n", best_radix8_h);
      configsUpdate(current_cost, best_cost, 0.003, "256RADIX8_H", best_radix8_h, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["256RADIX8_H"] = to_string(best_radix8_h);
    }

    // Gpu.cpp turns LDSPAD_W off when width * SHUFL_BYTES_W * WMUL reaches the LDS limit.  The sweeps of SHUFL_BYTES_W and WMUL skip a
    // value that would do that, so that no timing or saved setting silently carries an untested LDSPAD_W=0.
    auto const ldsKeepsPadding = [&](u32 shufl_bytes_w, u32 wmul) {
      u64 const lds_limit = std::min<u64>(32768, getLocalMemSize(shared.context->deviceId()));
      return u64(defaultShape->width) * shufl_bytes_w * wmul < lds_limit;
    };

    // Time a key's values on the default shape, as the blocks above, and keep the fastest.  These keys move the time by well under
    // 1 % on the GPUs measured so far, about the noise of one timing, so only a 1 % gain is written to config.txt (the rest are suggested).
    auto const tuneKey = [&](const char *key, initializer_list<u32> values, u32 deflt) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_value = deflt;
      u32 const current_value = args->value(key, deflt);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const value : values) {
        if (value != current_value && string(key) == "SHUFL_BYTES_W" && !ldsKeepsPadding(value, args->value("WMUL", 2))) { continue; }
        args->flags[key] = to_string(value);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using %s=%u is %6.1f\n", fft.spec().c_str(), key, value, cost);
        if (value == current_value) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_value = value; }
      }
      log("Best %s is %u.  Default %s is %u.\n", key, best_value, key, deflt);
      configsUpdate(current_cost, best_cost, 0.01, key, best_value, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags[key] = to_string(best_value);
    };

    // Find best SHUFL_BYTES_W/H settings: the bytes moved per LDS transpose step of fft_WIDTH/fft_HEIGHT (more LDS, fewer barriers)
    tuneKey("SHUFL_BYTES_W", {4, 8, 16}, 8);
    tuneKey("SHUFL_BYTES_H", {4, 8, 16}, 8);

    // Find best HOIST_W/H settings (3 is for variant 2 only, see base.cl)
    tuneKey("HOIST_W", variant_W(variant) == 2 ? initializer_list<u32>{0, 1, 2, 3} : initializer_list<u32>{0, 1, 2}, 0);
    tuneKey("HOIST_H", variant_H(variant) == 2 ? initializer_list<u32>{0, 1, 2, 3} : initializer_list<u32>{0, 1, 2}, 0);

    // Find best FUSE_WEIGHT_BUTTERFLY setting.  Only the FP64 and FP32 parts have weights to fuse (see base.cl).
    if (FFTConfig{*defaultShape, variant, CARRY_AUTO}.FFT_FP64 || FFTConfig{*defaultShape, variant, CARRY_AUTO}.FFT_FP32) {
      tuneKey("FUSE_WEIGHT_BUTTERFLY", {0, 1}, AMDGPU ? 1 : 0);
    }

    // Find best OLD_FENCE setting (two fewer full barriers per carryFused group without it).  CUDA build only: off AMD and nVidia
    // OLD_FENCE=0 is not safe (see Gpu.cpp), on AMD, where 0 is the default, OLD_FENCE=1 measured no faster (7900 XTX), and nVidia's
    // OpenCL fails to link OLD_FENCE=0's atomic_store on a global atomic_uint (RTX 4070 SUPER).
#if CUDA_BACKEND
    if (NVIDIAGPU) {
      tuneKey("OLD_FENCE", {1, 0}, 1);
    }
#endif

    // Find best ZEROHACK_W setting
    if (true) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_zerohack_w = 0;
      u32 const current_zerohack_w = args->value("ZEROHACK_W", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const zerohack_w : {0, 1}) {
        args->flags["ZEROHACK_W"] = to_string(zerohack_w);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using ZEROHACK_W=%u is %6.1f\n", fft.spec().c_str(), zerohack_w, cost);
        if (zerohack_w == current_zerohack_w) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_zerohack_w = zerohack_w; }
      }
      log("Best ZEROHACK_W is %u.  Default ZEROHACK_W is 1.\n", best_zerohack_w);
      configsUpdate(current_cost, best_cost, 0.003, "ZEROHACK_W", best_zerohack_w, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["ZEROHACK_W"] = to_string(best_zerohack_w);
    }

    // Find best ZEROHACK_H setting
    if (true) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_zerohack_h = 0;
      u32 const current_zerohack_h = args->value("ZEROHACK_H", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const zerohack_h : {0, 1}) {
        args->flags["ZEROHACK_H"] = to_string(zerohack_h);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using ZEROHACK_H=%u is %6.1f\n", fft.spec().c_str(), zerohack_h, cost);
        if (zerohack_h == current_zerohack_h) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_zerohack_h = zerohack_h; }
      }
      log("Best ZEROHACK_H is %u.  Default ZEROHACK_H is 1.\n", best_zerohack_h);
      configsUpdate(current_cost, best_cost, 0.003, "ZEROHACK_H", best_zerohack_h, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["ZEROHACK_H"] = to_string(best_zerohack_h);
    }

    // Find best WMUL setting
    if (true && defaultShape->width != 4096) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_wmul = 0;
      u32 const current_wmul = args->value("WMUL", 2);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const wmul : {1, 2, 4}) {
        if (wmul != current_wmul && !ldsKeepsPadding(args->value("SHUFL_BYTES_W", 8), wmul)) { continue; }
        args->flags["WMUL"] = to_string(wmul);
        // A WMUL this FFT or device cannot use is lowered (e.g. 4 to 2 for a 1K width).  Score and save the value that ran.
        u32 used = wmul;
        double const cost = timeConfig(exponent, shared, fft, {}, quick, &used);
        if (args->verbose) log("Time for %12s using WMUL=%u is %6.1f\n", fft.spec().c_str(), used, cost);
        if (wmul == current_wmul) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_wmul = used; }
      }
      log("Best WMUL is %u.  Default WMUL is 2.\n", best_wmul);
      configsUpdate(current_cost, best_cost, 0.000, "WMUL", best_wmul, newConfigKeyVals, suggestedConfigKeyVals);
      if (best_wmul) { args->flags["WMUL"] = to_string(best_wmul); }       // 0: every WMUL was skipped (ldsKeepsPadding)
    }

    // Find best MULTI_Q setting (MULTI_Q can only be advantageous when using multiple data types such as FFT3161, FFT6431, etc).
    // Since FFT6431 is rarely used and FFT3161 is very common, we case off the time_NTTs boolean.
    if (time_NTTs) {
      FFTConfig fft{defaultNTTShape, 202, CARRY_AUTO};
      if (!fft.NTT_GF61) fft = FFTConfig(FFTShape(FFT3161, 512, 7, 512), 202, CARRY_AUTO);
      u64 exponent = primes.prevPrime(fft.maxExp());
      u32 best_multi_q = 0;
      u32 current_multi_q = args->value("MULTI_Q", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 multi_q : {0, 1}) {
        args->flags["MULTI_Q"] = to_string(multi_q);
        double cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using MULTI_Q=%u is %6.1f\n", fft.spec().c_str(), multi_q, cost);
        if (multi_q == current_multi_q) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_multi_q = multi_q; }
      }
      log("Best MULTI_Q is %u.  Default MULTI_Q is 0.\n", best_multi_q);
      configsUpdate(current_cost, best_cost, 0.000, "MULTI_Q", best_multi_q, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["MULTI_Q"] = to_string(best_multi_q);
    }

    // Find best CUDA compiler options
#if CUDA_BACKEND
    // Find best L1CUDA setting.
    if (true) {
      FFTConfig fft{*defaultShape, variant, CARRY_AUTO};
      u64 exponent = primes.prevPrime(fft.maxExp());
      u32 best_l1cuda = 0;
      u32 current_l1cuda = args->value("L1CUDA", 0);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 l1cuda : {0, 1, 2, 3}) {
        args->flags["L1CUDA"] = to_string(l1cuda);
        double cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using L1CUDA=%u is %6.1f\n", fft.spec().c_str(), l1cuda, cost);
        if (l1cuda == current_l1cuda) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_l1cuda = l1cuda; }
      }
      log("Best L1CUDA is %u.  Default L1CUDA is 0.\n", best_l1cuda);
      configsUpdate(current_cost, best_cost, 0.000, "L1CUDA", best_l1cuda, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["L1CUDA"] = to_string(best_l1cuda);
    }

    // Find best GRAPHS setting.  Require a clear advantage to override the default GRAPHS setting.  GRAPHS=1 will use less CPU time.
    if (true) {
      FFTConfig fft{*defaultShape, variant, CARRY_AUTO};
      u64 exponent = primes.prevPrime(fft.maxExp());
      u32 best_graphs = 0;
      u32 current_graphs = args->value("GRAPHS", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 graphs : {0, 1}) {
        args->flags["GRAPHS"] = to_string(graphs);
        double cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using GRAPHS=%u is %6.1f\n", fft.spec().c_str(), graphs, cost);
        if (graphs == current_graphs) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_graphs = graphs; }
      }
      log("Best GRAPHS is %u.  Default GRAPHS is 1.\n", best_graphs);
      configsUpdate(current_cost, best_cost, 0.003, "GRAPHS", best_graphs, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["GRAPHS"] = to_string(best_graphs);
    }

#endif

    // Find best TAIL_KERNELS setting.  After MULTI_Q and GRAPHS: 11 and 13 add queues (one per tail queue, see Gpu::replay_one), whose cost
    // depends on the queues already in use and on whether graphs hide the extra kernel launches.  On a Radeon VII (ROCm) every extra
    // queue costs dearly; on nVidia 13 matched 2 for a PFA NTT.
    if (true) {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_tail_kernels = 0;
      u32 const current_tail_kernels = args->value("TAIL_KERNELS", 2);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const tail_kernels : {0, 1, 11, 2, 3, 13}) {
        args->flags["TAIL_KERNELS"] = to_string(tail_kernels);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using TAIL_KERNELS=%u is %6.1f\n", fft.spec().c_str(), tail_kernels, cost);
        if (tail_kernels == current_tail_kernels) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_tail_kernels = tail_kernels; }
      }
      if (best_tail_kernels % 2)
        log("Best TAIL_KERNELS is %u.  Default TAIL_KERNELS is 2.\n", best_tail_kernels);
      else
        log("Best TAIL_KERNELS is %u (but best may be %u when running two workers on one GPU).  Default TAIL_KERNELS is 2.\n", best_tail_kernels, best_tail_kernels + 1);
      configsUpdate(current_cost, best_cost, 0.000, "TAIL_KERNELS", best_tail_kernels, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["TAIL_KERNELS"] = to_string(best_tail_kernels);
    }

    // Find best BIGLIT setting
    if (false && time_FFTs) {        // Deprecated
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      u64 const exponent = primes.prevPrime(fft.maxExp());
      u32 best_biglit = 0;
      u32 const current_biglit = args->value("BIGLIT", 1);
      double best_cost = -1.0;
      double current_cost = -1.0;
      for (u32 const biglit : {0, 1}) {
        args->flags["BIGLIT"] = to_string(biglit);
        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        if (args->verbose) log("Time for %12s using BIGLIT=%u is %6.1f\n", fft.spec().c_str(), biglit, cost);
        if (biglit == current_biglit) current_cost = cost;
        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; best_biglit = biglit; }
      }
      log("Best BIGLIT is %u.  Default BIGLIT is 1.  The BIGLIT=0 option will probably be deprecated.\n", best_biglit);
      configsUpdate(current_cost, best_cost, 0.003, "BIGLIT", best_biglit, newConfigKeyVals, suggestedConfigKeyVals);
      args->flags["BIGLIT"] = to_string(best_biglit);
    }

    // These are enabled by an ordinary -tune, including on a fresh machine.
    // Persist explicit off values too, so a rerun replaces old machine settings.
    // Earlier searches also keep tentative sub-threshold winners in args, but
    // only suggest them in comments. Time the configuration a restart will use.
    args->flags = originalFlags;
    for (auto const& [key, value] : newConfigKeyVals) args->flags[key] = to_string(value);
    FFTConfig const executionFFT{*defaultShape, variant, CARRY_AUTO};
    auto const selectedExecution = tuneExecution(executionFFT, quick);
    auto const execution = saveShapeExecution(*args, executionFFT, selectedExecution, false);
    for (auto const& [key, value] : execution) {
      std::erase_if(newConfigKeyVals, [&](auto const& kv) { return kv.first == key; });
      std::erase_if(suggestedConfigKeyVals, [&](auto const& kv) { return kv.first == key; });
      newConfigKeyVals.emplace_back(key, stoi(value));
      args->flags[key] = value;
    }

    // The combination that goes to config.txt was never timed (see confirmNewSettings)
    {
      FFTConfig const fft{*defaultShape, variant, CARRY_AUTO};
      if (confirmNewSettings(primes.prevPrime(fft.maxExp()), shared, fft, quick, originalFlags, originalPerFft,
                             newConfigKeyVals, suggestedConfigKeyVals)) {
        saveShapeExecution(*args, executionFFT, selectedExecution);
      }
    }

    // Output new settings to config.txt
    File config = File::openAppend("config.txt");
    if (!newConfigKeyVals.empty()) {
      config.write("\n# New settings based on a -tune run.");
      for (u32 i = 0; i < newConfigKeyVals.size(); ++i) {
        config.write(i == 0 ? "\n   -use " : ",");
        config.printf("%s=%d", newConfigKeyVals[i].first.c_str(), newConfigKeyVals[i].second);
      }
      config.write("\n");
    }
    if (!suggestedConfigKeyVals.empty()) {
      config.write("\n# These settings were slightly faster in a -tune run.");
      config.write("\n# It is suggested that each setting be timed over a longer duration to see if the setting really is faster.");
      for (u32 i = 0; i < suggestedConfigKeyVals.size(); ++i) {
        config.write(i == 0 ? "\n#  -use " : ",");
        config.printf("%s=%d", suggestedConfigKeyVals[i].first.c_str(), suggestedConfigKeyVals[i].second);
      }
      config.write("\n");
    }
    if (args->logStep < 100000) {
      config.write("\n# Less frequent save file creation improves throughput.");
      config.write("\n  -log 1000000\n");
    }
    if (args->workers < 2) {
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

  // A command line option to run more combinations (higher number skips more combos)
  int skip_some_WH_variants = 1;                // 0 = skip nothing, 1 = skip slower widths/heights unless they have better Z, 2 = only run fastest widths/heights

  // The width = height = 512 FFT shape is so good, we probably don't need to time the width = 1024, height = 256 shape.  Even more true for 2K and 256!
  bool skip_2K_256 = true;
  bool skip_2K_512 = true;

// make command line args for this? 
skip_some_WH_variants = 2;   // should default be 1??

  // For each width, time the 001, 101, and 201 FP64 variants to find the fastest width variant.
  // In an ideal world we'd use the -time feature and look at the kCarryFused timing.  Then we'd save this info in config.txt or tune.txt.
  map<int, u32> fastest_width_variants;

  // For each height, time the 100, 101, and 102 FP64 variants to find the fastest height variant.
  // In an ideal world we'd use the -time feature and look at the tailSquare timing.  Then we'd save this info in config.txt or tune.txt.
  map<int, u32> fastest_height_variants;

  vector<TuneEntry> results = TuneEntry::readTuneFile(*args);
  set<string> oldSpecs;
  for (const TuneEntry& e : results) { oldSpecs.insert(e.fft.spec()); }
  set<string> addedSpecs;                       // the entries this run added (the register limits are tuned for these)
  vector<TuneEntry> candidates;                // finite screenings, before cost/capacity pruning

  RegLimits const sm = regLimits(shared.context->deviceId());

  // Time FFT shapes smallest-to-largest exponent handled
  std::ranges::stable_sort(shapes, [](const FFTShape& a, const FFTShape& b) { return a.maxExp() < b.maxExp(); });

  // Loop through all possible FFT shapes
  for (const FFTShape& shape : shapes) {

    // Skip some FFTs and NTTs
    if (shape.fft_type == FFT64 && !time_FFTs) continue;
    if (shape.fft_type == FFT6431 && !time_FFT6431) continue;
    if (shape.fft_type != FFT64 && shape.fft_type != FFT6431 && !time_NTTs) continue;
    if ((shape.fft_type == FFT3261 || shape.fft_type == FFT323161 || shape.fft_type == FFT3231 || shape.fft_type == FFT32) && !time_FP32) continue;

    // Skip the optional groups that are not wanted (a single -fft shape is always timed).  A shape in a group set to 0 is
    // skipped.  If any group is set to 2, only shapes in a group set to 2 are timed.
    if (shapes.size() > 1) {
      FFTConfig const anyVariant{shape, 202, CARRY_AUTO};
      bool skip = false, inOnlyGroup = false;
      for (auto [inGroup, setting] : {pair{(shape.width == 256 && shape.height == 1024) || (shape.width == 1024 && shape.height == 256), time_1K_256},
                                      pair{shape.width == 4096 && !shape.isFavoredShape(), time_4K},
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
    u64 const exponent = primes.prevPrime(FFTConfig{shape, shape.width <= 1024 ? 0u : 100u, CARRY_32}.maxExp());
    u32 adjusted_quick = (exponent < 50000000) ? quick - 1 : (exponent < 170000000) ? quick : (exponent < 350000000) ? quick + 1 : quick + 2;
    adjusted_quick = std::max<u32>(adjusted_quick, 1);
    adjusted_quick = std::min<u32>(adjusted_quick, 10);

    // Loop through all possible variants
    for (u32 variant = 0; variant <= LAST_VARIANT; variant = next_variant (variant)) {

      // Only FP64 code supports variants.  Middle variant 1 (more accurate, slower) is timed after this sweep, only for the variants
      // that earned an entry.  Middle variant 2 (as accurate as 1, fewer FP64 ops, more table reads) only by -tune variants.
      if (variant != 202 && !FFTConfig{shape, variant, CARRY_AUTO}.FFT_FP64) continue;
      if (variant_M(variant) == 1 || variant_M(variant) == 2) continue;
      if (variant_M(variant) == 3) continue;            // PFA FFT64 has no bpw entries of its own yet:  only with an explicit -fft

      // Only AMD GPUs profitably support variant zero (BCAST) and only if width <= 1024.  CLANG doesn't support builtins.  Have NO_ASM bypass variant zero.
      // nVidia now supports variant zero, but is slower on TitanV
      if (variant_W(variant) == 0) {
        if (!VARIANT0) continue;
        if (!shape.hasVariant0W(shared.args->radix8At256(shape.spec(), false))) continue;
      }

      // Only AMD GPUs profitably support variant zero (BCAST) and only if height <= 1024.
      // nVidia now supports variant zero, but is slower on TitanV
      if (variant_H(variant) == 0) {
        if (!VARIANT0) continue;
        if (!shape.hasVariant0H(shared.args->radix8At256(shape.spec(), true))) continue;
      }

      // Reject shapes that won't be used to test exponents in the user's desired range.
      // We need to test significantly higher than max_exponent in search of a favored FFT shape that produces the best timing.
      {
        FFTConfig const fft{shape, variant, CARRY_AUTO};
        if (fft.maxExp() < min_exponent) continue;
        if (fft.maxExp() > 1.3*max_exponent) continue;
        if (shape.fft_type == FFT64 && fft.maxExp() > 1.2*max_exponent) continue;
      }

      // If only one shape was specified on the command line, time it.  This lets the user time any shape, including non-favored ones.
      if (shapes.size() > 1) {

        // Skip less-favored shapes (the 4k group asks for those of width 4K)
        if (!shape.isFavoredShape() && !(time_4K && shape.width == 4096)) continue;

        // Skip some combinations that are unlikely to be fruitful
        if (shape.width == 256 && shape.height == 2048 && skip_2K_256) continue;
        if (shape.width == 2048 && shape.height == 256 && skip_2K_256) continue;
        if (shape.width == 512 && shape.height == 2048 && skip_2K_512) continue;
        if (shape.width == 2048 && shape.height == 512 && skip_2K_512) continue;

        // Skip variants where width or height are not using the fastest variant.
        // NOTE: We ought to offer a tune=option where we also test more accurate variants to extend the FFT's max exponent.
        if (skip_some_WH_variants && FFTConfig{shape, variant, CARRY_AUTO}.FFT_FP64) {
          u32 fastest_width = 1;
          if (auto it = fastest_width_variants.find(shape.width); it != fastest_width_variants.end()) {
            fastest_width = it->second;
          } else {
            FFTShape const test = FFTShape(FFT64, shape.width, 12, 256);
            double cost, min_cost = -1.0;
            for (u32 w = 0; w < N_VARIANT_W; w++) {
              if (w == 0 && !VARIANT0) continue;
              if (w == 0 && !test.hasVariant0W(shared.args->radix8At256(test.spec(), false))) continue;
              FFTConfig const fft{test, variant_WMH (w, 0, 1), CARRY_32};
              cost = timeConfig(primes.prevPrime(fft.maxExp()), shared, fft, {}, adjusted_quick);
              log("Fast width search %6.1f %12s\n", cost, fft.spec().c_str());
              if (min_cost < 0.0 || cost < min_cost) { min_cost = cost; fastest_width = w; }
            }
            fastest_width_variants[shape.width] = fastest_width;
          }
          if (skip_some_WH_variants == 2 && variant_W(variant) != fastest_width) continue;
          if (skip_some_WH_variants == 1 &&
              FFTConfig{shape, variant, CARRY_32}.maxBpw() <
                  FFTConfig{shape, variant_WMH (fastest_width, variant_M(variant), variant_H(variant)), CARRY_32}.maxBpw()) continue;
        }
        if (skip_some_WH_variants && FFTConfig{shape, variant, CARRY_AUTO}.FFT_FP64) {
          u32 fastest_height = 1;
          if (auto it = fastest_height_variants.find(shape.height); it != fastest_height_variants.end()) {
            fastest_height = it->second;
          } else {
            FFTShape const test = FFTShape(FFT64, shape.height, 12, shape.height);
            double cost, min_cost = -1.0;
            for (u32 h = 0; h < N_VARIANT_H; h++) {
              if (h == 0 && !VARIANT0) continue;
              if (h == 0 && !test.hasVariant0H(shared.args->radix8At256(test.spec(), true))) continue;
              FFTConfig const fft{test, variant_WMH (1, 0, h), CARRY_32};
              cost = timeConfig(primes.prevPrime(fft.maxExp()), shared, fft, {}, quick);
              log("Fast height search %6.1f %12s\n", cost, fft.spec().c_str());
              if (min_cost < 0.0 || cost < min_cost) { min_cost = cost; fastest_height = h; }
            }
            fastest_height_variants[shape.height] = fastest_height;
          }
          if (skip_some_WH_variants == 2 && variant_H(variant) != fastest_height) continue;
          if (skip_some_WH_variants == 1 &&
              FFTConfig{shape, variant, CARRY_32}.maxBpw() <
                  FFTConfig{shape, variant_WMH (variant_W(variant), variant_M(variant), fastest_height), CARRY_32}.maxBpw()) continue;
        }
      }

//GW: If variant is specified on command line, time it (and only it)??  Or an option to only time one variant number??

      vector carryToTest{CARRY_AUTO};
      if (shape.fft_type == FFT64) {
        carryToTest[0] = CARRY_32;
        // We need to test both carry-32 and carry-64 only when the carry transition is within the BPW range.
        if (FFTConfig{shape, variant, CARRY_64}.maxBpw() > FFTConfig{shape, variant, CARRY_32}.maxBpw()) {
          carryToTest.push_back(CARRY_64);
        }
      }

      for (auto carry : carryToTest) {
        FFTConfig const fft{shape, variant, carry};

        // Skip middle = 1, CARRY_32 if maximum exponent would be the same as middle = 0, CARRY_32.  Middle 2 is not about accuracy.
        if (variant_M(variant) == 1 && carry == CARRY_32 && fft.maxExp() <= FFTConfig{shape, variant - 10, CARRY_32}.maxExp()) continue;

        double const cost = timeConfig(exponent, shared, fft, {}, quick);
        TuneEntry entry{cost, fft, {}};
        if (fine_pct == 0 && std::isfinite(cost)) candidates.push_back(entry);
        // -tune fine: an FFT that earns a tune.txt entry, or comes within fine_pct of one, gets its best register limits.  Then it
        // has to earn the entry with them.
        if (fine_pct > 0 && std::isfinite(cost) && TuneEntry{cost * (1 - fine_pct / 100), fft, {}}.willUpdate(results)) {
          log("~ %6.1f %12s %9" PRIu64 " is within %g%% of a tune.txt entry: tuning its register limits\n", cost, fft.spec().c_str(), fft.maxExp(), fine_pct);
          entry = regTuneEntry(entry, quick, sm);
        }
        bool const isUseful = std::isfinite(entry.cost) && entry.update(results);
        log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', entry.cost, fft.spec().c_str(), fft.maxExp());
        if (isUseful) {
          TuneEntry::writeTuneFile(results);
          addedSpecs.insert(fft.spec());
        }
      }
    }
  }

  // FFTs up to 30% above max_exponent were timed to find the cheapest that handles max_exponent.  Of the new entries above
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

  // Middle variant 1 handles a slightly higher max exponent than middle variant 0, usually at a small cost (on a TITAN V about 1%
  // in the middle kernels).  Time it for the middle variant 0 FFTs below max_exponent that earned an entry above: it may earn the
  // next one.
  {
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
      u64 const exponent = primes.prevPrime(FFTConfig{fft.shape, fft.shape.width <= 1024 ? 0u : 100u, CARRY_32}.maxExp());
      u32 adjusted_quick = (exponent < 50000000) ? quick - 1 : (exponent < 170000000) ? quick : (exponent < 350000000) ? quick + 1 : quick + 2;
      adjusted_quick = std::clamp<u32>(adjusted_quick, 1, 10);
      double const cost = timeConfig(exponent, shared, fft, {}, adjusted_quick);
      if (fine_pct == 0 && std::isfinite(cost)) candidates.push_back(TuneEntry{cost, fft, {}});
      bool const isUseful = std::isfinite(cost) && TuneEntry{cost, fft, {}}.update(results);
      log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', cost, fft.spec().c_str(), fft.maxExp());
      if (isUseful) {
        TuneEntry::writeTuneFile(results);
        addedSpecs.insert(fft.spec());
      }
    }
  }
  pruneAbove();      // a middle variant 1 may now be the cheapest above max_exponent

  // Normal -tune refines every finite screened candidate, including ones absent from tune.txt.
  // A faster larger shape must not discard a smaller shape before its own registers/layouts are tuned.
  // An explicit -tune fine retains its documented near-frontier heuristic.
  if (fine_pct == 0) {
    refineCandidates(candidates, quick, true, tune_config);
    results = TuneEntry::readTuneFile(*args);
    pruneAbove();
  }
}

void Tune::variantTune(int quick, bool variant0, const vector<FFTShape>& onlyShapes, u64 minExp, u64 maxExp) {
  vector<TuneEntry> results = TuneEntry::readTuneFile(*shared.args);
  if (results.empty()) {
    log("-tune variants: tune.txt has no entries\n");
    return;
  }
  set<string> specs;                  // the FFTs in tune.txt, which are not timed again
  vector<FFTShape> shapes;            // the shapes to time the variants of, once each
  for (const TuneEntry& e : results) {
    specs.insert(e.fft.spec());
    FFTShape const& shape = e.fft.shape;
    if (!e.fft.FFT_FP64) { continue; }      // Only FP64 code supports variants
    if (!onlyShapes.empty() && std::ranges::none_of(onlyShapes, [&](const FFTShape& s) { return s.spec() == shape.spec(); })) { continue; }
    if (std::ranges::none_of(shapes, [&](const FFTShape& s) { return s.spec() == shape.spec(); })) { shapes.push_back(shape); }
  }
  // As -tune times an FFT shape, but every variant: middle variant 1 too, and the width/height variants -tune skips as slower
  vector<vector<FFTConfig>> candidates(shapes.size());
  for (size_t i = 0; i < shapes.size(); ++i) {
    FFTShape const& shape = shapes[i];
    for (u32 variant = 0; variant <= LAST_VARIANT; variant = next_variant(variant)) {
      if (variant_W(variant) == 0 && (!variant0 || !shape.hasVariant0W(shared.args->radix8At256(shape.spec(), false)))) { continue; }
      if (variant_H(variant) == 0 && (!variant0 || !shape.hasVariant0H(shared.args->radix8At256(shape.spec(), true)))) { continue; }
      if (variant_M(variant) == 2 && !shape.hasVariant2M()) { continue; }
      if (variant_M(variant) == 3) { continue; }        // only with an explicit -fft, see above
      vector carries{CARRY_AUTO};
      if (shape.fft_type == FFT64) {
        carries = {CARRY_32};
        if (FFTConfig{shape, variant, CARRY_64}.maxBpw() > FFTConfig{shape, variant, CARRY_32}.maxBpw()) { carries.push_back(CARRY_64); }
      }
      for (auto carry : carries) {
        FFTConfig const fft{shape, variant, carry};
        if (specs.contains(fft.spec())) { continue; }
        // Unlike -tune, nothing above maxExp: tune.txt already has the entry that handles maxExp
        if (fft.maxExp() < minExp || fft.maxExp() > maxExp) { continue; }
        // Skip middle = 1, CARRY_32 if maximum exponent would be the same as middle = 0, CARRY_32.  Middle 2 is not about accuracy.
        if (variant_M(variant) == 1 && carry == CARRY_32 && fft.maxExp() <= FFTConfig{shape, variant - 10, CARRY_32}.maxExp()) { continue; }
        candidates[i].push_back(fft);
      }
    }
  }
  u32 const nShapes = std::ranges::count_if(candidates, [](const auto& c) { return !c.empty(); });
  log("Timing the other variants of %u FFT shapes in tune.txt, as -tune does.  Then the register usage of those that earn\n", nShapes);
  log("a tune.txt entry is tuned.\n");

  set<string> addedSpecs;
  for (size_t i = 0; i < shapes.size(); ++i) {
    if (candidates[i].empty()) { continue; }
    FFTShape const& shape = shapes[i];
    u64 const exponent = primes.prevPrime(FFTConfig{shape, shape.width <= 1024 ? 0u : 100u, CARRY_32}.maxExp());
    u32 adjusted_quick = (exponent < 50000000) ? quick - 1 : (exponent < 170000000) ? quick : (exponent < 350000000) ? quick + 1 : quick + 2;
    adjusted_quick = std::clamp<u32>(adjusted_quick, 1, 10);
    for (const FFTConfig& fft : candidates[i]) {
      double const cost = timeConfig(exponent, shared, fft, {}, adjusted_quick);
      bool const isUseful = std::isfinite(cost) && TuneEntry{cost, fft, {}}.update(results);
      log("%c %6.1f %12s %9" PRIu64 "\n", isUseful ? '*' : ' ', cost, fft.spec().c_str(), fft.maxExp());
      if (isUseful) {
        TuneEntry::writeTuneFile(results);
        addedSpecs.insert(fft.spec());
      }
    }
  }

  // The variants were timed with the compiler's default registers, as -tune does.  Now tune the registers of those that earned an entry.
  regTune(quick, {}, &addedSpecs);
}

bool Tune::canTuneRegs() {
#ifdef CUDA_BACKEND
  return true;
#else
  cl_device_id const id = shared.context->deviceId();
  return isAmdGpu(id) && amdHasKernelInfo(id);
#endif
}

void Tune::regTune(int quick, const vector<FFTShape>& onlyShapes, const set<string>* onlySpecs, u64 minExp, u64 maxExp) {
  if (!canTuneRegs()) {
    // Only -tune regs says so: after -tune, on such a device, there is nothing to do
    if (!onlySpecs) { log("-tune regs: register limits are only tuned in the CUDA build and on AMD GPUs whose runtime reports VGPRs\n"); }
    return;
  }
  vector<TuneEntry> const entries = TuneEntry::readTuneFile(*shared.args);
  if (entries.empty()) {
    log("-tune regs: tune.txt has no entries to tune\n");
    return;
  }
  RegLimits const sm = regLimits(shared.context->deviceId());
  log("\n");
#ifdef CUDA_BACKEND
  log("Tuning register usage of %stune.txt entries.  Per SM: %d registers, %d threads, %d blocks, %d bytes shared memory.\n",
      onlySpecs ? "new " : "", sm.regsPerSM, sm.maxThreadsPerSM, sm.maxBlocksPerSM, sm.sharedPerSM);
#else
  log("Tuning register usage of %stune.txt entries.  Per SIMD: %d VGPRs (allocated by %d), %d waves; %d bytes LDS per CU.\n",
      onlySpecs ? "new " : "", sm.vgprs, sm.granule, sm.maxWaves, sm.ldsPerCU);
#endif

  vector<TuneEntry> done;
  for (u32 i = 0; i < entries.size(); ++i) {
    const TuneEntry& e = entries[i];
    // The entries are sorted by max exponent, and each is used for the exponents above the max exponent of the one before it
    u64 const lowestExp = i ? entries[i - 1].fft.maxExp() + 1 : 0;
    bool const selected = (onlyShapes.empty() || std::ranges::any_of(onlyShapes, [&](const FFTShape& s) { return s.spec() == e.fft.shape.spec(); }))
                          && (!onlySpecs || onlySpecs->contains(e.fft.spec()))
                          && e.fft.maxExp() >= minExp && lowestExp <= maxExp;
    done.push_back(selected ? regTuneEntry(e, quick, sm) : e);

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

  [[nodiscard]] bool amd() const { return occ.granule != 0; }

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

  // The next candidate to time, 0 when the search is done
  int next() {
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
      case 2: if (occ.canTry(k0 + 1)) { return k0 + 1; } break;
      case 3: if (occ.canTry(k0 + 2) && usOf(k0 + 1) < std::min(usOf(k0), base.usPerCall)) { return k0 + 2; } break;
      case 4: if (int const regs = occ.regsFor(bestBlocks()); !amd() && regs > Gpu::REG_MAX_OCCUPANCY && !us.contains(regs)) { return regs; } break;
      }
    }
    return 0;
  }

  // Full-iteration refinement also tries explicit caps at neighboring
  // occupancy boundaries. A cap and launch bounds can generate different code;
  // neither needs to win its isolated-kernel timing to be eligible here.
  [[nodiscard]] vector<int> iterationCandidates() const {
    set<int> values{-1}; // Explicit compiler default, including when config.txt has REG keys.
    for (int blocks = occ.k0 - 2; blocks <= occ.k0 + 2; ++blocks) {
      if (!occ.canTry(blocks)) continue;
      values.insert(blocks);
      int const cap = occ.regsFor(blocks);
      if (!amd() && cap > Gpu::REG_MAX_OCCUPANCY) values.insert(cap);
    }
    if (!amd() && occ.k0 > 0) {
      // Equal occupancy does not imply equal compiled instruction scheduling.
      // Also sample eight-register increments near the native allocation, up
      // to 50% more registers. Do not infer speed from occupancy alone.
      int const center = occ.regsFor(occ.k0);
      int const high = std::min(occ.maxRegs, center + center / 2);
      for (int cap = std::max(24, center - 16); cap <= high; cap += 8)
        if (cap > Gpu::REG_MAX_OCCUPANCY) values.insert(cap);
    }
    for (const auto& [value, cost] : us) if (std::isfinite(cost)) values.insert(value);
    return {values.begin(), values.end()};
  }

  // CUDA register caps need not be occupancy boundaries. Probe the seven
  // neighboring counts on either side of the coarse winner, including counts
  // between the eight-register allocation steps. Occupancy values 1..20 must
  // first be translated to a cap; they are not register counts.
  [[nodiscard]] vector<int> fineIterationCandidates(int selected) const {
    if (amd() || occ.k0 <= 0 || occ.maxRegs < 24) return {};
    int const center = selected > Gpu::REG_MAX_OCCUPANCY ? selected
                     : selected > 0 ? occ.regsFor(selected) : base.res.regs;
    vector<int> values;
    for (int cap = std::max(24, center - 7); cap <= std::min(occ.maxRegs, center + 7); ++cap)
      values.push_back(cap);
    return values;
  }

  // What will be tried, for the log.  Empty if nothing.
  [[nodiscard]] string plan() const {
    int const k0 = occ.k0;
    string s;
    if (fwdDir) {
      for (int k : {fwd, fwd + fwdDir}) { if (fwdOk(k)) { s += (s.empty() ? "" : ", ") + to_string(k); } }
      if (s.empty()) { return ""; }
      if (fwdOk(fwd + 2 * fwdDir)) { s += " (" + to_string(fwd + 2 * fwdDir) + ")"; }
      return s + (amd() ? " waves" : " blocks");
    }
    if (amd()) {
      if (!occ.canTry(k0 + 1)) { return ""; }
      s = to_string(k0 + 1);
      if (occ.canTry(k0 + 2)) { s += " (" + to_string(k0 + 2) + ")"; }
      return s + " waves";
    }
    for (int k : {k0 - 1, k0, k0 + 1}) { if (occ.canTry(k)) { s += (s.empty() ? "" : ", ") + to_string(k); } }
    if (occ.canTry(k0 + 2)) { s += (s.empty() ? "(" : " (") + to_string(k0 + 2) + ")"; }
    if (!s.empty()) { s += " blocks"; }
    s += s.empty() ? "a register limit" : ", then a register limit";
    return s;
  }
};

// A candidate as "R regs ", "K blocks" or "W waves ", all 9 characters for lining up the log
string regValueName(int v, bool amd) {
  char buf[32];
  snprintf(buf, sizeof(buf), amd ? "%2d waves " : v <= Gpu::REG_MAX_OCCUPANCY ? "%2d blocks" : "%3d regs ", v);
  return buf;
}

} // namespace

TuneEntry Tune::regTuneEntry(const TuneEntry& e, int quick, const RegLimits& sm, bool tailOnly, const map<string, int>* fwdOcc, int fwdDir) {
  Args* args = shared.args;
  int const requestedExponent = args->value("TUNE_EXP", 0);
  if (requestedExponent > 0 && (u64)requestedExponent > e.fft.maxExp()) return e;
  u64 const exponent = requestedExponent > 0 ? (u64)requestedExponent : primes.prevPrime(e.fft.maxExp());
  string const spec = e.fft.spec();

#ifdef CUDA_BACKEND
  bool const amd = false;
#else
  bool const amd = true;
#endif

  // The line's settings other than the register limits apply to every timing.  On CUDA WMUL is decided here too (see below).
  // tailOnly keeps WMUL and the other kernels' register limits (fixed) and searches only the tail kernels'.
  vector<KeyVal> uses;
  map<string, string> fixed;
  for (const KeyVal& kv : e.uses) {
    if (!Args::isRegisterKey(kv.first)) {
      if (amd || tailOnly || kv.first != "WMUL") { uses.push_back(kv); }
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
      bool const ok = std::isfinite(gpu->timePRP(quick));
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
  u32 wmul = 0;
  for (const Gpu::RegTunable& t : timeKernels(baseConf, &wmul)) {
    if (tailOnly && !t.key.starts_with("REGTS")) { allKeys.push_back(t.key); continue; }
    allKeys.push_back(t.key);
    if (t.defaultCap) { defaultCapKeys.push_back(t.key); }
    KernelSearch k{t, occupancy(t.res, sm), 0, {}};
    if (t.key.starts_with("REGTS")) { tailOcc[t.key] = k.occ.k0; }
    if (fwdOcc && fwdDir) {
      auto const it = fwdOcc->find(t.key);
      if (it == fwdOcc->end()) { continue; }
      k.fwd = it->second;
      k.fwdDir = fwdDir;
    }
    string const plan = k.occ.k0 ? k.plan() : "";
    if (amd) {
      log("%-18s%3d VGPRs, %d waves, %d threads, %d bytes LDS:%6.1f us.  %s%s\n", t.kernelName.c_str(), t.res.regs, k.occ.k0,
          t.res.threads, t.res.sharedBytes, t.usPerCall, plan.empty() ? "Nothing to try" : "Will try ", plan.c_str());
    } else {
      log("%-18s%3d regs, %d threads, %d bytes shared:%6.1f us.  %s%s\n", t.kernelName.c_str(), t.res.regs, t.res.threads,
          t.res.sharedBytes, t.usPerCall, plan.empty() ? "Nothing to try" : "Will try ", plan.c_str());
    }
    if (!plan.empty()) { searches.push_back(std::move(k)); }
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
        if (args->verbose) log("%-18s Trying %s -> got %-19s %6.1f us\n", t.kernelName.c_str(), regValueName(trying[i], amd).c_str(), got, t.usPerCall);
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
  // Try launch bounds of 2 * lbcf + 1 blocks with WMUL=1, lbcf being the best blocks per SM with WMUL=2.  A failure is remembered for
  // the rest of the tune, for the FFTs with the same carryFused (FFT type, width, width variant, carry) and the same lbcf: on the
  // TITAN V most fail, and this saves their pass.  A success is timed again for each FFT, the decision needs its per-kernel time.
  bool wmul1Wins = false;
  int wmul1Blocks = 0;
  double wmul1Us = 0;
  size_t const cf = std::ranges::find_if(searches, [](const KernelSearch& k) { return k.base.key.starts_with("REGCF"); }) - searches.begin();
  if (!amd && !tailOnly && wmul == 2 && cf < searches.size()) {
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
        if (args->verbose) log("%-18s Trying %s -> got %-19s %6.1f us, WMUL=1\n", t.kernelName.c_str(), regValueName(wmul1Blocks, amd).c_str(), got, t.usPerCall);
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
    out.uses.insert(out.uses.end(), winners.begin(), winners.end());
  }
  // AMD: a kernel left at the compiler's default that would otherwise get a cap of its own (see Gpu::amdRegisterOption) says so
  for (const string& key : defaultCapKeys) {
    if (std::ranges::none_of(out.uses, [&](const KeyVal& kv) { return kv.first == key; })) { out.uses.emplace_back(key, "-1"); }
  }
  string settings;
  for (const KeyVal& kv : out.uses) { if (Args::isRegisterKey(kv.first) || kv.first == "WMUL") { settings += ' ' + kv.first + '=' + kv.second; } }
  log("%-18s %.1f us/iter with the compiler's default registers, %.1f tuned.  tune.txt:%s\n", "Final result:", baseCost, tunedCost,
      settings.empty() ? " default registers" : settings.c_str());
  if (tailOnly) { return out; }

  // The isolated-kernel winner can miss a useful register setting when
  // transform components execute concurrently. Refine middle, tail and carry
  // kernels against complete, unprofiled iterations.
  // Candidates are derived from the device limits and compiled resources,
  // rather than a preset for a particular GPU model.
  auto refineIterationRegisters = [&](TuneEntry input) {
#ifdef CUDA_BACKEND
    if (!overlap) return input;
    Args executionArgs{*args};
    executionArgs.profile = false;
    GpuCommon executionShared = shared;
    executionShared.args = &executionArgs;
    map<string, string> current{{"NOREG", "0"}};
    for (const string& key : allKeys) current[key] = "-1";
    for (const auto& [key, value] : input.uses)
      if (Args::isRegisterKey(key)) current[key] = value;
    int const screenQuick = std::min(quick, 3);
    bool const reuse = args->value("TUNE_REUSE", 1) != 0;
    TuneTimingCache timings;
    Timer timingClock;
    auto measure = [&](const map<string, string>& values, int q, bool fresh = false) {
      if (Signal::stopRequested()) throw "stop requested";
      return timings.time(values, q, fresh, reuse,
        [&] { return timingClock.at(); }, [&] {
          vector<KeyVal> conf(values.begin(), values.end());
          double cost = timeConfig(exponent, executionShared, e.fft, conf, q, nullptr, input.uses);
          if (args->verbose) log("Register iteration tune %s: %.3f us/iter (%s)\n", spec.c_str(), cost, toString(conf).c_str());
          return cost;
        });
    };
    // TAIL_KERNELS and WMUL may have changed above. Probe their actual kernel
    // resources before deriving caps; the original per-kernel search's thread
    // count and shared-memory allocation can now be stale.
    vector<KernelSearch> resourceSearches;
    try {
      Args resourceArgs{executionArgs};
      resourceArgs.profile = true;
      GpuCommon resourceShared = executionShared;
      resourceShared.args = &resourceArgs;
      auto gpu = Gpu::make(exponent, resourceShared, e.fft, {{"NOREG", "1"}}, false, input.uses);
      if (!std::isfinite(gpu->timePRP(7))) {
        log("Register resource probe did not verify; keeping previous settings\n");
        return input;
      }
      for (auto const& t : gpu->regTunables()) {
        if (!(t.key.starts_with("REGMI") || t.key.starts_with("REGMO") ||
              t.key.starts_with("REGTS") || t.key.starts_with("REGCF"))) continue;
        auto const occ = occupancy(t.res, sm);
        if (!occ.k0) continue;
        resourceSearches.push_back({t, occ, 0, {}});
        current.try_emplace(t.key, "-1");
      }
    } catch (const std::exception& ex) {
      log("Register resource probe failed: %s\n", ex.what());
      return input;
    } catch (const string& ex) {
      log("Register resource probe failed: %s\n", ex.c_str());
      return input;
    }
    vector<const KernelSearch*> kernels;
    for (auto const& k : resourceSearches) kernels.push_back(&k);
    if (kernels.empty()) return input;
    // Re-entering this search after an execution-profile change must not
    // discard useful inherited limits merely because isolated kernel timing
    // picked another starting point. Compare those limits under this input's
    // actual arithmetic, WMUL and tail-kernel settings before refining them.
    auto inherited = current;
    for (const auto& [key, value] : e.uses) {
      if (key != "NOREG" && Args::isRegisterKey(key) && inherited.contains(key))
        inherited[key] = value;
    }
    if (inherited != current) {
      double const a1 = measure(current, 1, true), b1 = measure(inherited, 1, true);
      double const b2 = measure(inherited, 1, true), a2 = measure(current, 1, true);
      double const a = (a1 + a2) / 2, b = (b1 + b2) / 2;
      bool const keep = std::isfinite(b) &&
          (!std::isfinite(a) || (b1 < a1 && b2 < a2 && b < a * 0.999));
      log("Register seed confirmation: isolated %.3f, inherited %.3f us/iter; %s\n",
          a, b, keep ? "starting from inherited limits" : "starting from isolated limits");
      if (keep) current = std::move(inherited);
    }
    auto const initial = current;
    for (int pass = 0; pass < 2; ++pass) {
      bool passChanged = false;
      if (pass) std::reverse(kernels.begin(), kernels.end());
      for (const KernelSearch* k : kernels) {
        // Middle kernels retain both coordinate passes. Tail/carry get one
        // coarse pass and the fine pass below to bound tuning time.
        if (pass && !(k->base.key.starts_with("REGMI") || k->base.key.starts_with("REGMO"))) continue;
        log("Register iteration tune: pass %d, %s, native occupancy %d\n",
            pass + 1, k->base.key.c_str(), k->occ.k0);
        unsigned const m0 = timings.measured, r0 = timings.reused;
        auto best = current;
        double bestCost = measure(current, screenQuick);
        auto candidates = k->iterationCandidates();
        if (pass) std::reverse(candidates.begin(), candidates.end());
        for (int value : candidates) {
          auto trial = current;
          trial[k->base.key] = to_string(value);
          if (trial == current) continue;
          double const cost = measure(trial, screenQuick);
          if (std::isfinite(cost) && cost < bestCost * 0.999) {
            best = std::move(trial);
            bestCost = cost;
          }
        }
        passChanged |= best != current;
        current = std::move(best);
        log("Register group: %s=%s, %.3f us/iter; %u measured, %u reused\n",
            k->base.key.c_str(), current.at(k->base.key).c_str(), bestCost, timings.measured-m0, timings.reused-r0);
      }
      if (reuse && !passChanged) {
        log("Register pass unchanged; skipping the repeated coarse pass (fine neighbors remain).\n");
        break;
      }
    }
    for (const KernelSearch* k : kernels) {
      log("Register fine tune: %s, starting value %s\n", k->base.key.c_str(), current.at(k->base.key).c_str());
      unsigned const m0 = timings.measured, r0 = timings.reused;
      auto best = current;
      double bestCost = measure(current, screenQuick);
      for (int value : k->fineIterationCandidates(stoi(current.at(k->base.key)))) {
        auto trial = current;
        trial[k->base.key] = to_string(value);
        if (trial == current) continue;
        double const cost = measure(trial, screenQuick);
        if (std::isfinite(cost) && cost < bestCost * 0.999) {
          best = std::move(trial);
          bestCost = cost;
        }
      }
      current = std::move(best);
      log("Register fine group: %s=%s, %.3f us/iter; %u measured, %u reused\n",
          k->base.key.c_str(), current.at(k->base.key).c_str(), bestCost, timings.measured-m0, timings.reused-r0);
    }
    // A second, reversed comparison rejects a screen winner caused by drift.
    // Every sample contains complete Gerbicz checks, with batching enabled.
    double const a1 = measure(initial, 1, true), b1 = measure(current, 1, true);
    double const b2 = measure(current, 1, true), a2 = measure(initial, 1, true);
    double const a = (a1 + a2) / 2, b = (b1 + b2) / 2;
    bool const keep = std::isfinite(b) && (!std::isfinite(a) || b < a * 0.999);
    log("Register iteration confirmation: start %.3f, candidate %.3f us/iter; %s\n",
        a, b, keep ? "keeping candidate" : "keeping starting registers");
    if (!std::isfinite(keep ? b : a)) return input;
    if (!keep) current = initial;
    std::erase_if(input.uses, [](const KeyVal& kv) {
      return Args::isRegisterKey(kv.first) || kv.first == "NOREG";
    });
    input.uses.insert(input.uses.end(), current.begin(), current.end());
    input.cost = keep ? b : a;
    log("Register search total: %u measured, %u reused.\n", timings.measured, timings.reused);
    if (args->verbose) log("Selected iteration registers: %s\n", toString(vector<KeyVal>(current.begin(), current.end())).c_str());
#endif
    return input;
  };

  // The other TAIL_KERNELS choices of the same width (0, 1, 11 or 2, 3, 13).  Two kernels (1, 3) leave tailSquare without its special
  // case, so it may get by with fewer registers and more occupancy; one kernel saves a launch.  11 and 13 are 1 and 3 with the second kernel
  // in a queue of their own: the same kernels, so one register search (with 1 or 3) serves both, and each is then timed once.  The search
  // only tries the occupancy the entry's tail kernels have and one or two steps toward what the other choice is after (fwdDir).  For the
  // rest of the tune, for this FFT type, a choice is no longer tried once it has lost to the entry's choice by more than 5% twice, or four
  // times, without ever winning (on a Radeon VII 11 and 13 cost 60-70%), or once it has lost to its sibling (3 vs 13) twice without ever
  // beating it.
  if (tkOption == 0) { return refineIterationRegisters(out); }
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

  if (tkOption > 0) {
    if (tkOption != tk0) { consider(timeAs(out, tkOption), tkOption); }
  } else if (tk0 == one) {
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
  return refineIterationRegisters(best);
}
