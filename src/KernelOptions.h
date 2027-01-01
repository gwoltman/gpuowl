// Copyright (C) Mihai Preda and George Woltman

// Which of the options that a kernel is compiled with (-D...) it uses.  The tuners share the compiled kernels that differ only in the
// others (KernelCompiler::sharedKey).  test/kernel-options checks these tables against the .cl code:  run it after changing either.

#pragma once

#include "common.h"

#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace kernelOptions {

enum KernelGroup : u32 { CARRY_FUSED = 1, WIDTH_FFT = 2, FFT_P = 4, MIDDLE_FFT = 8, HEIGHT_FFT = 16, CARRIES = 32, RESIDUE = 64 };

// The types of the data that a kernel works on (Gpu::kernelDefines)
enum DataType : u32 { FP64 = 1, FP32 = 2, GF31 = 4, GF61 = 8, ANY = ~0u };

// 0:  a kernel in no group (the self tests ...), which depends on all the options
inline u32 kernelGroup(std::string_view kernelName) {
  auto const startsWith = [&](std::initializer_list<const char*> names) { return std::ranges::any_of(names, [&](const char* n) { return kernelName.starts_with(n); }); };
  auto const isOneOf = [&](std::initializer_list<const char*> names) { return std::ranges::any_of(names, [&](const char* n) { return kernelName == n; }); };
  if (kernelName == "carryFused") { return CARRY_FUSED; }
  if (isOneOf({"carry", "carryB", "carryNorm"})) { return CARRIES; }
  if (kernelName == "fftP") { return FFT_P; }
  if (startsWith({"fftW"})) { return WIDTH_FFT; }
  if (startsWith({"fftMiddleIn", "fftMiddleOut"})) { return MIDDLE_FFT; }
  if (startsWith({"fftHin", "tailSquare", "tailMul"})) { return HEIGHT_FFT; }
  if (isOneOf({"transposeIn", "transposeOut", "readResidue", "isEqual", "sum64"})) { return RESIDUE; }
  return 0;
}

struct Use {
  u32 groups;                   // the kernels that use the option ...
  u32 types = ANY;              // ... if they work on data of one of these types
  std::vector<u32> digits{};    // an option that is a number of one digit per use:  the groups for each, the ones digit first
};

// For -tune (and -ztune, -carryTune) use only!  Not for the kernels of production runs:  MAXBPW is listed as used by no kernel, although the
// carry kernels read it.  That is good enough for timings, but a production kernel must be recompiled when MAXBPW changes.
//
// Every kernel depends on an option that is not in the table.  So a new option costs compiles until it is added, but an option listed with
// too few groups or types lets -tune time the wrong kernel:  when the .cl code starts to use one in another kernel, add that group.
inline const std::map<std::string_view, Use>& table() {
  constexpr u32 W = CARRY_FUSED | WIDTH_FFT | FFT_P, M = MIDDLE_FFT, H = HEIGHT_FFT, C = CARRY_FUSED | CARRIES, WEIGHTS = C | FFT_P,
                FFTS = W | M | H, ALL = FFTS | CARRIES | RESIDUE, FP = FP64 | FP32;
  static const std::map<std::string_view, Use> uses = {
    {"MULTI_Q", {0}},                // only the host reads it
    {"MAXBPW", {0}},                 // carryFused does, but the variants of a shape differ by too little to change its code (see carryStepSignedSloppy)
    {"TABMUL_CHAIN", {0}}, {"TABMUL_CHAIN31", {0}}, {"TABMUL_CHAIN32", {0}}, {"TABMUL_CHAIN61", {0}},     // no longer do anything
    {"MIDDLE_CHAIN31", {0}}, {"MIDDLE_CHAIN61", {0}},

    {"WMUL", {CARRY_FUSED}},         // named in functions of middle.cl that only carryFused calls
    {"NTT_WEIGHT_TABLE", {W | C}},
    {"CARRY64", {C}}, {"MUL3_CARRY64", {C}}, {"CARRY96", {C}}, {"MUL3_CARRY96", {C}}, {"CARRY_SUB_X", {C}},
    {"EXP", {WEIGHTS}}, {"FRAC_BPW_HI", {WEIGHTS}}, {"FRAC_BPW_LO", {WEIGHTS}},
    {"WEIGHT_STEP", {WEIGHTS, FP}}, {"IWEIGHT_STEP", {WEIGHTS, FP}},

    // Each digit is for one of the three FFTs.  A middle variant that makes the FFT Good-Thomas comes with the PFA options.
    {"FFT_VARIANT", {FFTS, ANY, {H, M, W}}},
    {"NH", {FFTS}},
    // FFT data, carry shuttle (and the multiplier that tailMul reads), trig frequently used, several uses, used once (see base.cl)
    {"LOADS", {FFTS | CARRIES, ANY, {FFTS, FFTS, FFTS | CARRIES, CARRY_FUSED | H, H}}},
    {"STORES", {FFTS, ANY, {FFTS, CARRY_FUSED}}},
    {"INPLACE", {FFTS}}, {"TILE64", {FFTS, FP64 | GF61}}, {"TILE32", {FFTS, FP32 | GF31}},      // each size of data has a tile of its own
    {"WEAVE", {FFTS}},
    {"CMUL61WHERE", {FFTS, GF61}}, {"MODM31", {FFTS | CARRIES, GF31}},
    {"TRIG_SCALE", {FFTS | CARRIES, FP}}, {"TRIG_SIN", {FFTS | CARRIES, FP}}, {"TRIG_COS", {FFTS | CARRIES, FP}},

    {"ZEROHACK_W", {W}}, {"UNROLL_W", {W}}, {"LDSPAD_W", {W}}, {"LDSSWIZ_W", {W}}, {"HOIST_W", {W}},
    {"ZEROHACK_H", {H}}, {"UNROLL_H", {H}}, {"LDSPAD_H", {H}}, {"LDSSWIZ_H", {H}}, {"HOIST_H", {H}},
    {"TAIL_KERNELS", {H}},
    {"TAIL_TRIGS", {H, FP}}, {"TAIL_TRIGS32", {H, FP}}, {"TAIL_TRIGS31", {H, GF31}}, {"TAIL_TRIGS61", {H, GF61}},
    {"TAILT", {H, FP}}, {"TAILTGF31", {H, GF31}}, {"TAILTGF61", {H, GF61}},
    {"MIDDLE_IN_LDS_TRANSPOSE", {M}}, {"MIDDLE_OUT_LDS_TRANSPOSE", {M}},

    // Where the data and the trig tables of a type start
    {"DISTGF31", {ALL & ~RESIDUE, GF31}}, {"DISTGF61", {ALL & ~RESIDUE, GF61}},
    {"DISTWTRIGGF31", {W, GF31}}, {"DISTWTRIGGF61", {W, GF61}},
    {"DISTMTRIGGF31", {M, GF31}}, {"DISTMTRIGGF61", {M, GF61}},
    {"DISTHTRIGGF31", {H, GF31}}, {"DISTHTRIGGF61", {H, GF61}},

    {"PFA_RINV31", {W | C, GF31}}, {"PFA_RINV61", {W | C, GF61}}, {"PFA_W31", {M, GF31}}, {"PFA_W61", {M, GF61}},
  };
  return uses;
}

// The options among args that the kernel uses, and all that is not a -D.  Of an option with digits, those that it uses ('x':  the others).
inline std::string used(std::string_view kernelName, const std::string& args) {
  u32 const group = kernelGroup(kernelName);
  if (!group) { return args; }
  std::string const all = args + ' ';
  auto const type = [&](const char* name, DataType t) { return all.find(std::string("-D") + name + "=1 ") != std::string::npos ? u32(t) : 0u; };
  u32 const types = type("FFT_FP64", FP64) | type("FFT_FP32", FP32) | type("NTT_GF31", GF31) | type("NTT_GF61", GF61);

  std::string ret;
  std::istringstream in(all);
  for (std::string word; in >> word;) {
    if (word.starts_with("-D")) {
      size_t const eq = word.find('=');
      auto const it = table().find(std::string_view(word).substr(2, eq == std::string::npos ? eq : eq - 2));
      if (it != table().end()) {
        const Use& use = it->second;
        if (!(use.groups & group) || (use.types != ANY && !(use.types & types))) { continue; }
        if (!use.digits.empty() && eq != std::string::npos) {
          u32 v = u32(atoi(word.c_str() + eq + 1));
          std::string digits;
          for (u32 const groups : use.digits) { digits += groups & group ? char('0' + v % 10) : 'x'; v /= 10; }
          word = word.substr(0, eq + 1) + digits;
        }
      }
    }
    ret += word + ' ';
  }
  return ret;
}

}
