// Additional candidates for the CUDA hybrid radix-seven transform.
// The 512 x 7 x 512 coefficient tables are built for each present field
// by genMiddleTrig(), including when the FP32 field is also present.
#pragma once
#include "Args.h"
#include "TuneTiming.h"
#include <utility>

namespace hybrid7 {
using Options = std::vector<KeyVal>;
using Choices = std::vector<Options>;

inline bool eligible(bool perEntry, bool ptx, const FFTShape& s) {
  return perEntry && ptx && s.fft_type == FFT323161 &&
         s.width == 512 && s.middle == 7 && s.height == 512;
}

// Record the effective starting values so that a rejected trial, the timing
// cache and the final A/B/B/A test all refer to the same complete profile.
template<class Add>
void initialize(Add add) {
  for (auto key : {"SCALE61_DOT7", "PFA_TABLE31", "PFA_TABLE61", "SCALE31_PFA",
                   "SCALE61_PFA", "PFA_DEFER61", "VECTORPAD61", "VECTOR_EXCHANGE61"})
    add(key, 0);
  for (auto key : {"PFA_TABLE_IN", "PFA_TABLE_OUT", "ZEROHACK_H"}) add(key, 1);
  add("TAIL_KERNELS", 2);
}

// The normal search callback deduplicates the effective settings, measures
// whole PRP iterations, and updates current in place between these groups.
template<class Search>
void refine(const Args& args, const TuneTimingConfig& current, int tkOption, Search search) {
  auto group = [&](const char* label, Choices options) {
    // extraConf overrides all flags when timing. Avoid measuring an override
    // that withFftUses() would ignore when reading this profile at runtime.
    std::erase_if(options, [&](const Options& option) {
      for (auto const& [key, v] : option)
        if (args.isCommandLineUse(key) && args.flags.at(key) != v) return true;
      return false;
    });
    if (!options.empty()) search(label, options);
  };
  group("Hybrid radix-7 GF61 dot products", {
    {{"SCALE61_DOT7","0"}}, {{"SCALE61_DOT7","1"}},
    {{"SCALE61_DOT7","1"},{"SCALE61_FOLD","1"}}});

  // Each preset fully specifies both multiplier paths. Never feed a scaled
  // multiplier an uninitialized or quarter-wave coefficient table.
  Choices tables;
  auto preset = [&](int t31, int t61, int scale31, int scale61, int defer) {
    tables.push_back({{"PFA_TABLE31",std::to_string(t31)}, {"PFA_TABLE61",std::to_string(t61)},
                      {"PFA_TABLE_IN","1"}, {"PFA_TABLE_OUT","1"},
                      {"SCALE31_PFA",std::to_string(scale31)}, {"SCALE61_PFA",std::to_string(scale61)},
                      {"PFA_DEFER61",std::to_string(defer)}});
  };
  preset(0, 0, 0, 0, 0);
  preset(1, 0, 1, 0, 0);
  preset(0, 1, 0, 0, 0);
  preset(3, 3, 0, 0, 0);
  preset(1, 1, 0, 0, 0);
  preset(1, 1, 1, 0, 0);
  preset(1, 1, 1, 0, 1);
  preset(1, 1, 1, 1, 0);
  preset(1, 1, 3, 3, 0);
  group("Hybrid radix-7 twiddle tables and prescaling", std::move(tables));

  // Mode 2 uses one GF61 component at a time. At tile 16 the LDS
  // requirement is 7 * 16 * 16 * 8 = 14 KiB.
  if (current.at("INPLACE") != "0")
    group("Hybrid radix-7 scalar GF61 transpose", {
      {{"NTT_TRANSPOSE61","2"},{"INPLACE_TILE61","8"}},
      {{"NTT_TRANSPOSE61","2"},{"INPLACE_TILE61","16"}}});

  // tailSquareGF61 is compiled separately even on FFT323161. Only the
  // double-wide, single-kernel path implements this exchange. Leave it
  // untouched if regTuneEntry will also consider other tail shapes.
  if (tkOption == 0 && current.at("TAIL_KERNELS") == "2" &&
      args.value("LDSMUL_H", 1) == 1 && args.value("LDSPAD_H", 1) == 1)
    group("Hybrid radix-7 GF61 vector exchange", {
      {{"VECTORPAD61","0"},{"VECTOR_EXCHANGE61","0"}},
      {{"VECTORPAD61","3"},{"VECTOR_EXCHANGE61","14"},
       {"SHUFL_BYTES_H61","16"},{"ZEROHACK_H","0"}}});
}
}  // namespace hybrid7
