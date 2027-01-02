// Copyright (C) Mihai Preda

#pragma once

#include "Primes.h"
#include "GpuCommon.h"
#include "FFTConfig.h"
#include "clwrap.h"

#include <array>
#include <map>
#include <set>
#include <string>
#include <vector>

class GpuCommon;
class RoeInfo;
class Gpu;
class TuneEntry;
struct CudaSmLimits;
struct AmdSimdLimits;
#ifdef CUDA_BACKEND
using RegLimits = CudaSmLimits;
#else
using RegLimits = AmdSimdLimits;
#endif

using TuneConfig = vector<KeyVal>;

// -setup, and a first run (no arguments, no config.txt and no tune.txt, with a terminal):  ask what the GPU will work on and how
// thoroughly to tune it, rename the old config.txt and tune.txt, and tune (see main.cpp)
namespace setup {
  // Whether this run asks:  -setup, or a first run (no arguments but a GPU selection, no config.txt and no tune.txt).  -setup without a
  // terminal is an error.
  bool wanted(bool setupGiven, const std::string& mainLine);
  struct Choice {
    std::string tune;               // the -tune options
    std::vector<KeyVal> gpu;        // the GPU selection (-device, -uid, -pci) the new config.txt starts with
    std::string gpuFrom;            // where it came from:  the command line, config.txt, the user's choice or the only GPU
  };
  // What to tune for, or none to quit.  The GPU is the one mainLine or config.txt selects, else (more than one GPU) the user's choice.
  // device:  the GPU Args selected, for the time estimates when it is not the user's choice.
  std::optional<Choice> ask(bool setupGiven, const std::string& mainLine, int device);
  // Give config.txt and tune.txt dated names, and start the new config.txt with the choice's GPU selection.  Returns
  // what was done, to log.
  std::vector<std::string> renameOldFiles(const Choice& choice);
  // After the tune:  what to do next
  void printClosing();
}

class Tune {
private:
  GpuCommon shared;
  Primes primes;
  // Whether WMUL=1 made carryFused faster, by a key of what determines carryFused (see regTuneEntry), for the rest of the tune
  std::map<std::string, bool> wmul1Results;
  // How the other TAIL_KERNELS choices did in regTuneEntry, by FFT type and TAIL_KERNELS value, for the rest of the tune
  // wins/losses/badLosses: against the entry's own choice.  beatSibling/lostToSibling: 3 vs 13 (or 1 vs 11), the same kernels with and
  // without a queue of their own.
  struct TailAltRecord { int wins = 0, losses = 0, badLosses = 0, beatSibling = 0, lostToSibling = 0; };
  std::map<std::string, TailAltRecord> tailAltResults;
  // The settings of a tune.txt line that retuneEntry (re)tunes, see Args::retuneKeys: -tune regs=<val>, short for the FFTs -tune adds
  std::set<std::string> retune;
  // The MULTI_Q and L2PERSIST that won for an FFT whose data is well under (at most half) or well over (at least twice) the L2 cache, for
  // the rest of the tune, by whether the FFT has more than one number type (a MULTI_Q=2 kept as 1) and whether it is over.  ratio:
  // the FFT's data / L2.
  struct L2Choice { int multiQ, l2persist; double ratio; };
  std::map<std::pair<bool, bool>, L2Choice> l2Choices;
  // For FP32+M31+M61 where MULTI_Q=1 won, whether 2 beat it, by whether the FFT is over the L2 (see l2Choices)
  struct ThirdQueueChoice { bool wins; double ratio; };
  std::map<bool, ThirdQueueChoice> thirdQueueChoices;
  // -tune inplace (the default on nVidia): only in-place FFTs, so retuneEntry tries INPLACE 1 and 2, not 0
  bool inplaceOnly = false;

  int workers = 1;              // -tune workers=N: time -use options with N concurrent workers

  // Whether to time the FP64 variant 0 (BCAST):  the device runs it, and by default only on AMD (-tune variant0=0|1)
  bool variant0 = false;
  // The time per call of carryFused with each FP64 width variant and of tailSquare with each height variant, by width / height (rankVariants)
  std::map<u32, std::map<u32, double>> widthTimes, heightTimes;
  // The best WMUL by FFT type and width (bestWmul)
  std::map<std::pair<int, u32>, u32> wmuls;
  bool oneWmulPerType = false;                          // -tune level=minimal:  only time WMUL at a type's first width

  // Register limits and other settings found for one tune.txt entry are used for the others with the same kernels:  the limits as the
  // first thing to try, with a full search only if they are slower there (-tune sharedregs=0 for a full search each time).
  bool shareRegs = true;
  std::map<std::string, int> knownRegs;                 // by regId (tune.cpp), 0 = the compiler's default registers
  std::map<std::string, std::map<std::string, int>> shapeSettings;   // INPLACE, the tiles and WEAVE by FP64 shape and middle variant, NTT_WEIGHT_TABLE and L1CUDA by shape

  // Take the shortcuts that hardly change the result (-tune full does not):  check only the final entries for errors (checkedEntry), don't
  // time the INPLACE and WEAVE values and tiles that keep losing (valuesToTime, tileWins), don't tune the registers of settings that lost,
  // and on AMD only try register limits close to the registers a kernel uses
  bool fast = true;
  std::map<std::string, std::map<int, int>> losses;                  // how often each INPLACE and WEAVE value lost in a row, see lossesOf
  std::map<std::string, int> tileWins;                               // how often TILE64=16 or TILE32=16 won in a row, by FFT type

  // An option that only changes one kernel is timed by that kernel, which varies less than a whole iteration.  key:  the start of the
  // kernel's REGxxxx key.  rest:  the rest of the iteration, from the option's first timing.
  struct KernelClock { std::string key; double rest = -1; };

  double timeOption(u64 exponent, FFTConfig fft, int quick, u32* usedWmul = nullptr, KernelClock* clock = nullptr,
                    const std::vector<KeyVal>& config = {}, const std::vector<KeyVal>& uses = {});

  // The FP64 variants of a shape's width or height that are worth timing on this device
  [[nodiscard]] std::vector<u32> variantsOf(const FFTShape& shape, bool height) const;
  // Those not beaten by a variant that is at least as accurate and faster (as ranked by rankVariants)
  [[nodiscard]] std::vector<u32> usefulVariants(const FFTShape& shape, bool height) const;
  // Fill in widthTimes and heightTimes for this shape's width and height where they are missing
  void rankVariants(const FFTShape& shape, int quick);
  void rankOn(const FFTShape& test, int quick);
  // The fastest FP64 variant for this shape's width and height, with middle variant 0
  u32 fastestVariant(const FFTShape& shape, int quick);

  // The best WMUL for this FFT's type and width, timed once.  wmulUses:  as a tune.txt setting if it differs from what the FFT gets
  // without it.  knownWmul:  without timing, the best one known for this type or, failing that, for this kind of FFT (FP64 or not).
  // uses:  the other settings to time it with, those of a tune.txt line.
  u32 bestWmul(FFTConfig fft, int quick, const std::vector<KeyVal>& uses = {});
  std::vector<KeyVal> wmulUses(FFTConfig fft, int quick);
  [[nodiscard]] std::vector<KeyVal> knownWmul(const FFTConfig& fft) const;

  float maxBpw(FFTConfig fft);
  float zForBpw(float bpw, FFTConfig fft, u32);

  // Whether this device's register usage can be tuned: CUDA, and AMD where the runtime reports the kernels' VGPRs
  bool canTuneRegs();

  // Find the best register limits for one tune.txt entry: returns the entry with its new cost and REGxxxx settings
  // tailOnly: only the tail kernels' register limits are searched, the line's other REGxxxx settings and WMUL are kept as they are,
  // and the other TAIL_KERNELS choices are not tried (regTuneEntry's own use, for those choices).
  // fwdOcc/fwdDir (tailOnly): each tail kernel tries only the occupancy of its best in the other TAIL_KERNELS choice (fwdOcc, by REGxxxx key)
  // and fwdDir more (two kernels: fewer registers) or fewer (one kernel), and twice that if the first step won.
  TuneEntry regTuneEntry(const TuneEntry& e, int quick, const RegLimits& sm, bool tailOnly = false,
                         const std::map<std::string, int>* fwdOcc = nullptr, int fwdDir = 0);

  // Retune the settings of one tune.txt entry that retune selects: first those that change the kernels (INPLACE, NTT_WEIGHT_TABLE,
  // TILE64, TILE32), then MULTI_Q with (CUDA) L2PERSIST, then the register limits with WMUL and TAIL_KERNELS (regTuneEntry).  Returns
  // the new entry.
  // isNew:  the entry was added by this run, so the log does not speak of its old settings.
  TuneEntry retuneEntry(const TuneEntry& e, int quick, const RegLimits& sm, bool isNew);

  // The entry with its cost from a timing with the error check, or an infinite one if it fails (see tune.cpp)
  TuneEntry checkedEntry(const TuneEntry& e, int quick, const RegLimits& sm);

  // The INPLACE values worth timing for this FFT, from how they did for similar ones
  std::map<int, int>& lossesOf(const FFTConfig& fft, const std::string& setting);
  std::vector<int> valuesToTime(const FFTConfig& fft, const std::string& setting);
  void recordLosses(const FFTConfig& fft, const std::string& setting, const std::map<int, double>& costs);

public:
  Tune(GpuCommon shared) : shared{shared} {}

  // Find the max-BPW for each FFT
  void ztune();

  // Considering the cost of each FFT and the max-BPW, work out the transition points between them
  void tune();

  // About how many minutes -tune level=<level>,exp=<minExp>-<maxExp> takes on this device (see the estimates in tune.cpp)
  static double estimateMinutes(const std::string& level, u64 minExp, u64 maxExp, cl_device_id id);

  void carryTune();

  // Retune the settings that retune selects (retuneEntry: register limits and more) of each tune.txt entry, or only those of onlyShapes if not empty,
  // and only those of onlySpecs (FFTConfig specs) if given
  void regTune(int quick, const vector<FFTShape>& onlyShapes, const std::set<std::string>* onlySpecs = nullptr,
               u64 minExp = 0, u64 maxExp = UINT64_MAX / 2);

  // For each FP64 FFT shape in tune.txt (or only onlyShapes), predict the time of every combination of variants from a few timings of the
  // kernels they change, time those predicted to be the fastest for some exponent, and add those that earn an entry.  Variants with a max
  // exponent outside [minExp, maxExp] are skipped.  Returns the new entries (FFTConfig specs).  timedSpecs:  entries timed in this run.
  std::set<std::string> variantTune(int quick, const vector<FFTShape>& onlyShapes, u64 minExp, u64 maxExp,
                                    const std::set<std::string>& timedSpecs = {});
};
