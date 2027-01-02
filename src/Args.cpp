// Copyright (C) Mihai Preda

#include "Args.h"
#include "File.h"
#include "CycleFile.h"
#include "clwrap.h"
#include "gpuid.h"
#include "Proof.h"
#include "version.h"

#include <set>
#include <vector>
#include <string>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <cstdlib>
#include <cctype>
#include <iterator>
#include <sstream>
#include <algorithm>
#include <charconv>

// A warning from parsing:  the silent early passes in main() (before the log file is open) leave it to the main pass, which says it once.
#define warn(...) do { if (!silent) { log(__VA_ARGS__); } } while (0)

// This is a copy of the args.verbose level.  It allows the CUDA wrapper to access the value.
int prpll_verbose = 0;

int Args::value(const string& key, int valNotFound) const {
  auto it = flags.find(key);
  if (it == flags.end()) { return valNotFound; }
  return atoi(it->second.c_str());
}

string Args::mergeArgs(int argc, char **argv) {
  string ret;
  for (int i = 1; i < argc; ++i) {
    ret += argv[i];
    ret += " ";
  }
  return ret;
}

vector<KeyVal> Args::splitArgLine(const string& inputLine) {
  vector<KeyVal> ret;

  string prev;
  for (const string& s : split(inputLine, ' ')) {
    if (s.empty()) { continue; }

    if (prev.empty()) {
      if (s[0] != '-') {
        log("Args: expected '-' before '%s'\n", s.c_str());
        throw "Argument syntax";
      }

      prev = s;
    } else {
      // A token such as "-5" is a negative value for the preceding option (e.g. -od -5), not a new option.
      bool const isNegativeNumber = s[0] == '-' && s.size() > 1 && (isdigit((unsigned char) s[1]) || s[1] == '.');
      if (s[0] == '-' && !isNegativeNumber) {
        ret.push_back({prev, {}});
        prev = s;
      } else {
        ret.emplace_back(prev, s);
        prev.clear();
      }
    }
  }
  if (!prev.empty()) {
    assert(prev[0] == '-');
    ret.push_back({prev, {}});
  }
  return ret;
}

// Aliases for -use keys, accepted so a variant spelling doesn't silently do nothing. George has
// repeatedly told users on the forum to "Try -use NOASM" (no underscore); keep that working by
// mapping it to the real key NO_ASM before it reaches -use validation or the OpenCL -D defines.
static const std::map<string, string> useKeyAliases = {
  {"NOASM", "NO_ASM"},
};

// Splits a string of the form "Foo=bar,C,D=1" into key=value pairs, with value defaulting to "1".
vector<KeyVal> Args::splitUses(string ss) { // pass by value is intentional
  vector<KeyVal> ret;
  std::ranges::replace(ss, ',', ' ');
  std::istringstream iss{ss};
  vector<string> const uses{std::istream_iterator<std::string>{iss}, std::istream_iterator<std::string>{}};
  for (const string &s : uses) {
    auto pos = s.find('=');
    string key = (pos == string::npos) ? s : s.substr(0, pos);
    string const val = (pos == string::npos) ? "1"s : s.substr(pos+1);
    if (auto it = useKeyAliases.find(key); it != useKeyAliases.end()) {
      log("-use %s taken as %s\n", key.c_str(), it->second.c_str());
      key = it->second;
    }
    ret.emplace_back(key, val);
  }
  return ret;
}

std::optional<u64> Args::parseExponent(const string& s) {
  u64 mult = 1;
  string digits = s;
  if (!digits.empty()) {
    char const c = char(toupper((unsigned char) digits.back()));
    if (c == 'K' || c == 'M' || c == 'G') {
      mult = c == 'K' ? 1'000 : c == 'M' ? 1'000'000 : 1'000'000'000;
      digits.pop_back();
    }
  }
  size_t const dot = digits.find('.');
  string const whole = digits.substr(0, dot);
  string const frac = dot == string::npos ? "" : digits.substr(dot + 1);
  if (whole.empty() || (dot != string::npos && (frac.empty() || mult == 1))) { return {}; }
  u64 n = 0;
  auto [end, ec] = std::from_chars(whole.data(), whole.data() + whole.size(), n);
  if (ec != std::errc{} || end != whole.data() + whole.size() || n > UINT64_MAX / mult) { return {}; }
  n *= mult;
  // The fraction must come out a whole number: at most as many digits as the suffix has zeros, e.g. 142.5M but not 142.5000001M
  u64 scale = mult;
  for (char ch : frac) {
    if (!isdigit((unsigned char) ch) || scale < 10) { return {}; }
    scale /= 10;
    n += u64(ch - '0') * scale;
  }
  return n;
}

std::optional<std::set<string>> Args::retuneKeys(const string& val) {
  std::set<string> const shortKeys{"INPLACE", "NTT_WEIGHT_TABLE", "TILE64", "TILE32", "WEAVE", "MULTI_Q", "REGS", "WMUL", "L2PERSIST", "L1CUDA"};
  if (val.empty() || val == "short") { return shortKeys; }
  if (val == "long") {
    std::set<string> keys = shortKeys;
    keys.insert("TAIL_KERNELS");
    keys.insert("LDSSWIZ");
    return keys;
  }
  std::set<string> const known{"INPLACE", "NTT_WEIGHT_TABLE", "TILE64", "TILE32", "WEAVE", "LDSSWIZ", "MULTI_Q", "REGS", "WMUL", "TAIL_KERNELS", "L2PERSIST", "L1CUDA"};
  std::set<string> keys;
  for (const string& k : split(val, '+')) {
    if (!known.contains(k)) { return {}; }
    keys.insert(k);
  }
  return keys;
}

// Checks the comma separated -tune options up front: Tune::tune() silently skips anything it does not recognise,
// so a typo such as "maxexponent=" would otherwise tune the default exponent range for hours without a word.
static void checkTuneOptions(const string& options) {
  vector<string> const all = split(options, ',');
  for (const string& s : all) {
    if (s.empty() || s == "noconfig" || s == "regs" || s == "variants" || s == "fine" || s == "fp64" || s == "ntt" || s == "fp6431" || s == "nofp32" || s == "fp32" || s == "inplace"
        || s == "1k256" || s == "m61" || s == "pfa" || s == "variants=0" || s == "variants=1" || s == "variant0=0" || s == "variant0=1"
        || s == "sharedregs=0" || s == "sharedregs=1" || s == "full") { continue; }
    if (s == "level=minimal" || s == "level=adequate" || s == "level=robust") {
      if (std::ranges::any_of(all, [](const string& o) {
            string const k = o.substr(0, o.find('='));
            return k == "regs" || k == "variants" || k == "fine" || k == "noconfig"; })) {
        log("-tune %s can't be combined with regs, variants, fine or noconfig\n", s.c_str());
        throw "-tune option";
      }
      continue;
    }
    auto pos = s.find('=');
    string const key = s.substr(0, pos);
    bool const isGroup = key == "1k256" || key == "m61" || key == "pfa" || key == "fp6431" || key == "fp32";
    if (pos != string::npos && (key == "minexp" || key == "maxexp")) {
      if (!Args::parseExponent(s.substr(pos + 1))) {
        log("-tune %s expects an exponent, e.g. 150000000 or 150M (found '%s')\n", key.c_str(), s.substr(pos + 1).c_str());
        throw "-tune option value";
      }
      continue;
    }
    if (pos != string::npos && key == "regs") {
      if (!Args::retuneKeys(s.substr(pos + 1))) {
        log("-tune regs expects short, long or settings joined by '+' from INPLACE, NTT_WEIGHT_TABLE, TILE64, TILE32, WEAVE, LDSSWIZ, MULTI_Q, REGS, WMUL,"
            " TAIL_KERNELS, L2PERSIST and L1CUDA (found '%s')\n", s.substr(pos + 1).c_str());
        throw "-tune option value";
      }
      continue;
    }
    if (pos != string::npos && key == "exp") {
      string const val = s.substr(pos + 1);
      size_t const dash = val.find('-');
      auto const lo = dash == string::npos ? std::nullopt : Args::parseExponent(val.substr(0, dash));
      auto const hi = dash == string::npos ? std::nullopt : Args::parseExponent(val.substr(dash + 1));
      if (!lo || !hi || *lo > *hi) {
        log("-tune exp expects a range of exponents, e.g. exp=140M-142M (found '%s')\n", val.c_str());
        throw "-tune option value";
      }
      continue;
    }
    if (pos != string::npos && (key == "quick" || key == "fine" || key == "warmup" || key == "workers" || isGroup)) {
      string const val = s.substr(pos + 1);
      u64 n = 0;
      auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), n);
      if (val.empty() || ec != std::errc{} || end != val.data() + val.size() || (key == "quick" && (n < 1 || n > 10)) || (isGroup && n > 2)
          || (key == "fine" && (n < 1 || n > 50)) || (key == "workers" && (n < 1 || n > 4))) {
        log("-tune %s expects %s (found '%s')\n", key.c_str(),
            key == "quick" ? "a value from 1 to 10" : isGroup ? "0, 1 or 2" : key == "warmup" ? "a number of seconds" : key == "fine" ? "a percentage from 1 to 50" : "a value from 1 to 4", val.c_str());
        throw "-tune option value";
      }
      continue;
    }
    log("-tune option '%s' not understood; valid options are noconfig, regs, regs=<val>, sharedregs=0|1, full, variants, variants=0|1, variant0=0|1, fine, fine=<pct>, inplace, fp64, ntt, fp32=0, fp6431, 1k256, m61, pfa, minexp=<val>, maxexp=<val>, exp=<min>-<max>, quick=<val>, warmup=<secs>, workers=<N>, level=minimal|adequate|robust\n", s.c_str());
    throw "-tune option";
  }
}

// TABMUL_CHAIN61=2 (the Karatsuba terms from the WIDTH and HEIGHT tables) is now CMUL61WHERE=1.  In one comma-separated -use list:
// TABMUL_CHAIN61=2 becomes CMUL61WHERE=1, or is dropped if the list already sets CMUL61WHERE.
static string migrateUseList(const string& word) {
  vector<string> items;
  for (size_t start = 0;;) {
    size_t const comma = word.find(',', start);
    items.push_back(word.substr(start, comma == string::npos ? string::npos : comma - start));
    if (comma == string::npos) { break; }
    start = comma + 1;
  }
  bool hasWhere = std::ranges::any_of(items, [](const string& s) { return s.starts_with("CMUL61WHERE="); });
  bool changed = false;
  string out;
  for (const string& item : items) {
    string s = item;
    if (s == "TABMUL_CHAIN61=2") {
      changed = true;
      if (hasWhere) { continue; }
      s = "CMUL61WHERE=1";
      hasWhere = true;
    }
    out += (out.empty() ? "" : ",") + s;
  }
  return changed ? out : word;
}

// A config.txt line with TABMUL_CHAIN61=2 migrated (see migrateUseList), whitespace kept.  Comment lines too, so a setting -tune
// suggested there is right when uncommented.
static string migrateConfigLine(const string& line) {
  string out;
  for (size_t i = 0; i < line.size();) {
    if (isspace(u8(line[i]))) { out += line[i++]; continue; }
    size_t j = i;
    while (j < line.size() && !isspace(u8(line[j]))) { ++j; }
    out += migrateUseList(line.substr(i, j - i));
    i = j;
  }
  return out;
}

void Args::readConfig(const fs::path& path) {
  vector<string> lines;              // As read, with each line's own line ending, and migrated
  bool migrated = false;
  if (File file = File::openRead(path)) {
    file.allowUnterminatedLastLine();
    for (string line : file) {
      string const s = rstripNewline(line);
      if (string const m = migrateConfigLine(s); m != s) {
        line = m + line.substr(s.size());
        migrated = true;
      }
      lines.push_back(line);
    }
  }

  // The silent early passes in main() (before the log file is open) migrate only in memory; the main pass logs it and rewrites the file
  if (migrated && !silent) {
    log("%s: TABMUL_CHAIN61=2 is now CMUL61WHERE=1; updating the file\n", path.string().c_str());
    try {
      CycleFile out{path};
      for (const string& line : lines) { if (!line.empty()) { out->write(line); } }
    } catch (...) {
      log("Could not rewrite %s; running with CMUL61WHERE=1 for TABMUL_CHAIN61=2 anyway\n", path.string().c_str());
    }
  }

  readingConfig = true;
  try {
    for (const string& line : lines) { parse(rstripNewline(line)); }
  } catch (...) {
    readingConfig = false;
    throw;
  }
  readingConfig = false;
}

// Same priority as clDefines: these args' flags (command line, config.txt, tune.txt)
bool Args::radix8At256(bool height) const {
  string const key = height ? "256RADIX8_H" : "256RADIX8_W";
  if (auto it = flags.find(key); it != flags.end()) { return atoi(it->second.c_str()) != 0; }
  return false;
}

void Args::setBpwRadix8() const {
  FFTShape::bpwRadix8W = radix8At256(false);
  FFTShape::bpwRadix8H = radix8At256(true);
}

void Args::overrideLayout(std::map<string, string>& flags, const vector<KeyVal>& uses, const std::set<string>& keep) {
  bool weave = false, weaveOff = false, layout = false;
  for (const auto& [key, val] : uses) {
    if (key == "WEAVE") { (val == "0" ? weaveOff : weave) = true; }
    layout |= isLayoutKey(key);
  }
  std::erase_if(flags, [&](const auto& kv) {
    return !keep.contains(kv.first) && (weave ? isLayoutKey(kv.first) : layout && !weaveOff && kv.first == "WEAVE");
  });
}

Args Args::withFftUses(const string& fftSpec, const vector<KeyVal>& uses, bool doLog) const {
  Args ret{*this};
  string applied;
  // The command line's memory layout, WEAVE or INPLACE and the tiles, also beats the other one of the line
  auto const weave = flags.find("WEAVE");
  bool const cmdlineWeave = cmdlineUses.contains("WEAVE") && weave != flags.end() && weave->second != "0";
  bool const cmdlineLayout = !cmdlineWeave && std::ranges::any_of(cmdlineUses, isLayoutKey);
  vector<KeyVal> lineUses;
  for (const auto& [key, val] : uses) {
    if (!cmdlineUses.contains(key) && ((cmdlineWeave && isLayoutKey(key)) || (cmdlineLayout && key == "WEAVE"))) {
      if (doLog) { log("%s: tune.txt %s=%s overridden by the command line's memory layout\n", fftSpec.c_str(), key.c_str(), val.c_str()); }
      continue;
    }
    lineUses.emplace_back(key, val);
  }
  overrideLayout(ret.flags, lineUses, cmdlineUses);
  for (const auto& [key, val] : lineUses) {
    if (cmdlineUses.contains(key)) {
      if (doLog && flags.at(key) != val) { log("%s: tune.txt %s=%s overridden by command line %s=%s\n", fftSpec.c_str(), key.c_str(), val.c_str(), key.c_str(), flags.at(key).c_str()); }
      continue;
    }
    applied += (applied.empty() ? "" : ", ") + key + '=' + val;
    ret.flags[key] = val;
  }
  if (doLog && !doTune && !applied.empty()) { log("%s: tune.txt sets %s\n", fftSpec.c_str(), applied.c_str()); }
  return ret;
}

u32 Args::getProofPow(u64 exponent) const {
  if (proofPow == -1) { return ProofSet::bestPower(exponent); }
  assert(proofPow >= 0);  // 0 == proof generation disabled
  return proofPow;
}

string Args::tailDir() const { return fs::path{dir}.filename().string(); }

bool Args::hasFlag(const string& key) const { return flags.contains(key); }

void Args::printHelp() {
  printf(R"(
PRPLL is "PRobable Prime and Lucas-Lehmer Categorizer", AKA "Purple-cat"

PRPLL is an OpenCL/CUDA (GPU) program for primality testing Mersenne numbers
(of the form 2^n - 1).

To check that OpenCL is installed correctly use the command "clinfo". If clinfo
does not find any devices or otherwise fails, this program will not run.

This program is tested on Linux/ROCm (AMD GPUs); it also runs on Windows and
on Nvidia GPUs.

For information about Mersenne primes search see https://www.mersenne.org/

Run "prpll -h"; If this displays a list of OpenCL devices, it means that PRPLL
is detecting the GPUs and should be able to run.


Worktodo:
PRPLL keeps the active tasks in per-worker files worktodo-0.txt, worktodo-1.txt
etc in the local directory.  These per-worker files are supplied from the
global worktodo.txt file if -pool is used.  In turn the work files can be
supplied through AutoPrimeNet, located at:
  https://download.mersenne.ca/AutoPrimeNet

It is also possible to manually add exponents by adding lines of the form
"PRP=118063003" to worktodo-<N>.txt

P-1 factoring (see docs/pm1.md):
  Pminus1=[AID,]1,2,<p>,-1,<B1>,<B2>
    P-1 with the given bounds (B2 <= B1: stage 1 only).
  Pfactor=[AID,]1,2,<p>,-1,<tf>,<saved>
    P-1 with bounds chosen by prpll for an exponent trial factored to 2^<tf>,
    where a factor saves <saved> primality tests (as in Prime95's Pfactor
    lines, e.g. 1 or 2).  The bounds maximise the expected saving for the
    stage 2 memory this GPU has, are logged and kept in the P-1 savefile; with
    too little memory for stage 2, B2 = B1.  A line whose P-1 can't save more
    than it costs, even with stage 2's largest table, is removed without a
    result.


The configuration options listed below can be passed on the command line or can
be put in a file named "config.txt" in the prpll run directory.  The options
for one run are command line only:  -h, -info, -version, -dir, -prp, -ll,
-verify, -iters, -fft, -time, -roe, -setup, -tune, -ztune and -carryTune.


-h                 : print general help, list of FFTs, list of devices
-info <fft>        : print detailed information about the given FFT; e.g. -info 1K:13:256
-dir <folder>      : specify local work directory (containing worktodo-<N>.txt, results-<N>.txt, config.txt,
                     gpuowl-<N>.log, progress-<N>.txt with -progress)
-pool <dir>        : specify a directory with the shared (pooled) worktodo.txt and config.txt
                     Multiple PRPLL instances, each in its own directory, can share a pool of assignments.
                     Results are still written locally, to results-<N>.txt in each instance's own directory.
-verbose           : print more log, useful for developers
-v 10              : also report the register, LDS/shared memory and spill use
                     of the main kernels, and save their assembly (AMD) or PTX
                     (CUDA) in the kernel-dump directory.  -v 11 does so for
                     every kernel.
-version           : print only the version and exit
-user <name>       : specify the mersenne.org user name (for result reporting)
-workers <N>       : specify the number of parallel PRP tests to run
                     (default 1; always 1 with -prp, -ll, -verify)

-fft <spec>        : specify FFT or FFTs to use:
                     - a specific configuration: 256:13:1K
                     - a FFT size: 6.5M
                     - a size range: 7M-8M
                     - a list: 256:13:1K,8M
                     See the list of FFTs at the end.

-od <value>        : Overdrive the FFT range (ROE, CARRY32 limits).  This
                     allows using a lower FFT for a given exponent (thus
                     faster), but increases the risk of errors.  Errors are
                     detected, but are costly computationally and better
                     avoided.  A <value> of 1 extends the range by 0.1%% (and
                     this would be acceptable); a value of 10 extends the range
                     by 1%% (and this would be quite too much WRT errors).

-block <value>     : PRP block size, one of: 1000, 500, 200. Default 1000.
-carry long|short  : long replaces carryFused with separate FFT and carry
                     kernels, which is much slower (about 25%%).  It is only
                     needed at very low bits/word, which PRPLL detects and
                     handles itself.  short is the default.
-prp <exponent>    : run a single PRP test and exit, ignoring worktodo.txt
-ll <exponent>     : run a single LL test and exit, ignoring worktodo.txt
-verify <file>     : verify the PRP proof contained in <file> and exit,
                     ignoring worktodo.txt
-smallest          : work on smallest exponent in worktodo.txt rather than the
                     first exponent in worktodo.txt
-cofactor          : for a PRP test of a cofactor N = (2^E - 1) / F, e.g.
                     (2^(pq) - 1) / ((2^p - 1)(2^q - 1)):  PRP tests may have a
                     composite exponent E, run without a proof or P-1, write no
                     result line, and save R = 3^(2^E) mod 2^E - 1 to
                     <E>.cofactor (E bits as little-endian u32 words).  N is a
                     base-3 PRP if R mod N = 3^(F + 1) mod N.  For E = p q, the
                     residues at iterations p, q and p + q go to
                     <E>.cofactor.<k>:  with them the check
                     (tools/cofactor-check.c) is
                     R 3^(2^p) 3^(2^q) = 9 3^(2^(p+q)) mod N, a few
                     multiplications.  With <E>.n (N as u32 words, from
                     cofactor-check --exp) PRPLL computes x = 3^N mod 2^E - 1
                     instead, to <E>.pow3n:  log2(N) iterations rather than E
                     (2/3 of them for F = 7 (2^q - 1)).  N is a PRP if
                     x mod N = 3.
-proof <power>     : generate proof of power <power> (default: optimal
                     depending on exponent).  A lower power reduces disk space
                     requirements but increases the verification cost.  A
                     higher power increases disk usage a lot, e.g. proof power
                     10 for a 120M exponent uses about %.0fGB of disk space.
                     -proof 0 disables proof generation: the PRP result is
                     reported without a proof.
-autoverify <power>: self-verify a generated proof only when its power is at
                     least <power>.  Default 0, i.e. verify every proof.
                     Self-verification costs about E/2^power iterations, so it
                     is cheap at high proof powers and expensive at low ones;
                     it must also complete in the same run that generated the
                     proof.  Use e.g. -autoverify 9 to skip it for the low
                     powers, or a value above the maximum power to skip it
                     entirely.
-iters <N>         : run next PRP test (or P-1 stage 1) for <N> iterations and
                     exit; P-1 stage 2 stops after about <N> multiplications.
-mprimeDir <dir>   : P-1 (Pminus1= and Pfactor= lines): prpll runs stage 1, its
                     GCD and, when the line asks for it (B2 > B1) and stage 1
                     found no factor, stage 2 and its GCD.  When stage 2 can't
                     run here (too little GPU memory, an FFT type it does not
                     support), write the stage 1 residue as an mprime savefile
                     into <dir> and append the assignment to
                     <dir>/worktodo.add, so that mprime (30.10 or later) runs
                     stage 2 and reports the result.  Without it such a line is
                     reported for B1 alone.
-mprimeStage2      : with -mprimeDir, hand every P-1 stage 2 to mprime, also
                     when it could run on the GPU (mprime's polynomial stage 2
                     with lots of system RAM is much faster at large B2).
                     prpll runs stage 1; mprime runs the stage 1 GCD on its way
                     into stage 2.  Pfactor= bounds are still chosen for this
                     GPU's memory.
-mlucasDir <dir>   : as -mprimeDir, for Mlucas (v21): write the stage 1 residue
                     as an Mlucas savefile p<exponent> (and its stage 1
                     exponent as p<exponent>.s1_prod) into <dir> and append the
                     assignment to <dir>/worktodo.txt, so that Mlucas runs the
                     stage 1 GCD and stage 2 and reports the result.  Mlucas
                     has no worktodo.add: a line appended at the moment a
                     running Mlucas finishes an assignment can be lost.  Needs
                     B1 >= 10000 (Mlucas's minimum); earlier Mlucas files of
                     the exponent in <dir> (p<p>, q<p>, p<p>.s2, p<p>.stat)
                     stop the hand-off.  With both -mprimeDir and -mlucasDir,
                     exponents up to 920800000 (Prime95's limit with AVX) go to
                     mprime, larger ones to Mlucas.
-mlucasStage2      : with -mlucasDir, hand every P-1 stage 2 that goes to
                     Mlucas to it, also when it could run on the GPU (as
                     -mprimeStage2).
P-1 inside PRP tests: a PRP line whose tests-saved field is above 0
                     (PRP=AID,1,2,p,-1,<tf>,<tests saved>: PrimeNet wants P-1
                     done) gets P-1 from the PRP's own squarings, with bounds
                     chosen for <tf>, -pm1TestsSaved (not the line's value) and
                     this GPU's memory; with tests saved 0, none.  A line
                     without the two fields gets it with <tf> assumed from the
                     exponent; a -prp test does not.  Stage 1 costs about 15%%
                     of a stage 1 run on its own, and GPU memory for 2^L
                     residue buffers (with too little, or -maxAlloc too low,
                     there is no P-1) until the PRP passes iteration 1.44 * B1.
                     Then the P-1 result is written ("integrated":true) and
                     stage 2 runs while the PRP test waits.  A factor ends the
                     PRP test.  Only for PRP tests started with it; a restart
                     keeps the bounds (p1prp-<p>).
-pm1TestsSaved <x> : the primality tests a factor saves, for the bounds of the
                     P-1 inside PRP tests (default 1.02: the PRP test plus its
                     proof and the certificate).  Pfactor= lines use their own
                     field.
-maxAlloc <size>   : a cap on the GPU memory prpll allocates on its device
                     (e.g. 8G; it is counted per device).  Without it the cap
                     is the memory free on the GPU when prpll starts less 1 GB
                     (90%% of its RAM if that can't be queried).  P-1 stage 2
                     uses residue-sized buffers for its table, as many as pay
                     for themselves (a larger table pairs more of the primes)
                     and fit in the memory free on the GPU when it starts less
                     1 GB (where the free memory can't be queried, 90%% of the
                     GPU's RAM; on Windows less 15%% of the GPU's RAM, at least
                     2.5 GB), and with -maxAlloc in no more than the cap.  It
                     runs with as few as 6 of them beside the GPU's own, more
                     slowly.  The bounds of a Pfactor line are chosen for that
                     memory.
-save <N>          : specify the number of savefiles to keep (default %u).
-noclean           : do not delete data after the test is complete.
-cache             : use binary kernel cache; useful with repeated use of
                     -roeTune and -tune
-roe               : measure the Round-Off Error (Z) for more iterations (slow)
-time              : collect and print a per-kernel GPU timing profile
-log <N>           : log progress and checkpoint every <N> iterations (positive multiple of 1000; default 20000)
-progress          : at each log, write progress-<N>.txt (N: the worker, as in gpuowl-<N>.log), the fraction of the test done from
                     0 to 1, e.g. 0.1234567890, for a wrapper such as BOINC's.  P-1 counts each stage from 0 to 1;  the P-1 inside a
                     PRP test does not change it.  Off by default.

)"   // split in two:  MSVC rejects a string literal longer than 16380 characters (error C2026)
R"(-use <define>      : comma separated list of defines for configuring openCL
                     code, such as:
  -use FAST_BARRIER: on AMD Radeon VII and older AMD GPUs, use a faster
                     barrier().  This option may not work on Nvidia GPUs.  It
                     is ignored on RDNA and on MI200 and later AMD GPUs, where
                     the faster barrier gives wrong results.
  -use NO_ASM      : do not use __asm() blocks (inline assembly); also accepted
                     as NOASM
  -use SLEEP_WAIT=<0|1>
                     1 = when the GPU's queue is full, wait by sleeping and
                     polling (the default on all but AMD GPUs); 0 = wait in
                     clFinish (the AMD default).  Try SLEEP_WAIT=1 if PRPLL
                     uses 100%% of a CPU core per worker on AMD.
  -use TAIL_KERNELS=<val>
                     change how tailSquare and tailMul operate:
                     0 = single wide, single kernel
                     1 = single wide, two kernels
                     2 = double wide, single kernel
                     3 = double wide, two kernels
                         11, 13 = 1, 3 with the second kernel (the self-paired
                         lines) in a queue of its own
  -use TAIL_TRIGS=<val>
                     change how tailSquare computes final trig values:
                     2 = calculate from scratch, no memory read
                     1 = calculate using one complex multiply from cached
                         memory and uncached memory
                     0 = read trig values from memory
  -use INPLACE=n   : Perform transforms in-place.  Great if the reduced memory
                     usage fits in the GPU's L2 cache.
                     0 = not in-place, 1 = nVidia friendly access pattern,
                     2 = AMD friendly access pattern, 3 = padded layout (fewer
                     address calculations, 256-byte runs; tuned on a Radeon
                     Pro VII).  Default 1 on nVidia, 2 on wave32 AMD (RDNA),
                     0 otherwise.
  -use WEAVE=n     : nVidia only.  1 to 4 = alternative in-place memory layouts.
                     They replace INPLACE, TILE64 and TILE32.  Default 0 = off.
                     -tune finds the best one for each FFT.
  -use PAD=<val>   : insert pad bytes to possibly improve memory access
                     patterns.  Val is number of bytes to pad.
  -use MIDDLE_IN_LDS_TRANSPOSE=0|1
                     Transpose values in local memory before writing to global
                     memory
  -use MIDDLE_OUT_LDS_TRANSPOSE=0|1
                     Transpose values in local memory before writing to global
                     memory
  -use CMUL61WHERE=n
                     which M61 trig tables also hold, for each value, the terms
                     its complex multiply would otherwise compute.  The sum of:
                     1 = WIDTH and HEIGHT (default on AMD),
                     10 = middleMul (and PFA rows),
                     100 = middleMul2 (and PFA twiddles).  Default 0 elsewhere.
  -use PM1_JACOBI=1: P-1 stage 1: also check a loaded savefile and the final
                     residue with a Jacobi symbol on the GPU (about as long as
                     the GCD: two minutes at 100M bits).  The Gerbicz check
                     already covers the arithmetic.
  -use CERT_GEC=0  : CERT: turn off the Gerbicz check of the squarings (on by
                     default; the log gives its overhead, under 1%% from 400K
                     squarings).
  -use LL_JACOBI=0 : LL: turn off the Jacobi check, on by default.  The symbol
                     (s - 2 | 2^p-1) must be -1.  It catches about half of all
                     errors (each error is caught at the first check after it,
                     or never), and a failed check goes back to the last
                     residue that passed; more frequent checks only shorten
                     that rollback.  The final residue is always checked, and
                     the checks at log steps take about 1%% of the test's time.
  -use 256RADIX8_W, 256RADIX8_H
                     at a WIDTH (or HEIGHT) of 256 use the radix-8 code (32
                     threads per line, no variant 0) instead of radix 4.
                     Faster on Radeon VII, and for FP64 on TitanV; slower for
                     NTTs on TitanV.

  -use DEBUG       : enable asserts in OpenCL kernels (slow, developers)
  -use STATS=<val> : enable carry statistics collection & logging (developers),
                     for the kernel according to <val>:
                     1 = CarryFused, 2 = CarryFusedMul, 4 = CarryA,
                     8 = CarryMul

-setup             : Tune PRPLL for this GPU, asking what it will test
                     (first-time tests, double checks, 100M-digit tests or your
                     own range) and how thoroughly to tune (Minimal, Adequate
                     or Robust, with time estimates).  The existing config.txt
                     and tune.txt are renamed with the date when tuning
                     starts.  Needs a terminal.  Running prpll with no
                     arguments (other than -device, -uid, -pci or -dir) in a
                     folder with no config.txt and no tune.txt does the same.
                     The new config.txt selects the GPU that was tuned: -setup
                     keeps the -device, -uid or -pci of the command line or the
                     old config.txt; a first run writes -device.
-tune <options>    : Looks for best settings to include in config.txt.  Times
                     many FFTs to find fastest one to test exponents -- written
                     to tune.txt.  An -fft <spec> can be given on the command
                     line to limit which FFTs are timed.  Options are not
                     required; if present, they are a comma separated list:
  noconfig         : Skip timings to find best config.txt settings.
  inplace          : Skip timings for not-in-place FFTs and NTTs.  All nVidia
                     GPUs seem to prefer in-place FFTs and NTTs.
  fp64             : Tune for settings that affect FP64 FFTs.  Time FP64 FFTs
                     for tune.txt.
  ntt              : Tune for settings that affect integer NTTs.  Time integer
                     NTTs for tune.txt.
  fp32=0           : Do not time FFTs with an FP32 part, nor tune settings that
                     affect them.  Some openCL compilers have trouble with
                     FP32.
  minexp=<val>     : Time FFTs to find the best one for exponents greater than
                     <val>.  Default 75M.
  maxexp=<val>     : Time FFTs to find the best one for exponents less than
                     <val>.  Default 350M.  Exponents can be whole numbers or
                     use a K, M or G suffix: 150000000, 150M, 142.5M.  Without
                     an -fft <spec>, only FFTs in [minexp, maxexp] are timed,
                     so tuning for a small exponent (e.g. PRP-CF at 18M) needs
                     both ends set low, e.g. -tune exp=10M-20M
  exp=<min>-<max>  : Same as minexp=<min>,maxexp=<max>.
  fp6431           : Time FP64+M31 FFTs for tune.txt.  Only GPUs with great
                     FP64 performance will find this beneficial.  fp6431=2
                     times only them, e.g. to add them to a tune.txt made with
                     -tune fp64.
  1k256            : Also time the 1K:256 and 256:1K shapes.  512:512 is almost
                     always better.
  m61              : Also time M61-only NTTs (FFT type 3).
  pfa=0            : Do not time hybrid FFTs (FP32 or FP64 with M31 and/or M61)
                     with a non-power-of-two middle.  By default they are
                     timed.  The groups fp32, fp6431, 1k256, m61 and pfa can be
                     set to 2 (e.g. pfa=2) to time only their FFTs.  config.txt
                     settings are then not tuned, and the FFTs already in
                     tune.txt are kept.
  quick=<val>      : Use higher values for a quicker, potentially less accurate
                     tune.  Val ranges from 1 to 10.  Default 7.  Each timing
                     runs a second to settle (a GPU at its power limit slows
                     down after a moment), then times for about a second at 7,
                     17 seconds at 1 and a third of a second at 10.
  warmup=<secs>    : Run the GPU this long before the first timing, so that it
                     is timed hot, as it will run.  Default 15; 0 skips it.
  regs             : (CUDA, AMD) Only retune the settings of the FFTs already
                     in tune.txt (of the -fft <spec> shapes, if given, and of
                     the entries used for exponents from minexp to maxexp, if
                     either is given): MULTI_Q (FFTs with more than one number
                     type; 2 for FP32+M31+M61 where 1 beats 0) and (CUDA) L2
                     persistence and L1CUDA, WMUL, INPLACE, the weight table
                     and in-place tile sizes, (nVidia) WEAVE, and the
                     register limits.
                     -tune does this for the FFTs it adds, and for NTTs that
                     were at most 1%% too slow to be added.  Rerun it after a
                     new CUDA driver/toolkit or PRPLL version.  The settings
                     are added to each tune.txt line, e.g. REGxxxx=<val>.
  regs=long        : Like regs, and also TAIL_KERNELS and LDSSWIZ (where LDS
                     padding does not fit).  Takes longer.  regs=short is the
                     same as regs.
  sharedregs=0     : Search the best register limits of every tune.txt entry
                     from scratch.  By default a limit found for one entry is
                     tried first for the others with the same kernel (on
                     nVidia FP64 variants 3 to 5 count as the same), and only
                     one that is slower there is followed by a full search.
  full             : Without the shortcuts that -tune and -tune regs take:
                     only the settings that end up in tune.txt are checked for
                     errors, INPLACE and WEAVE values and tile sizes that keep
                     losing are no longer timed, the settings a tune.txt line had are
                     not tuned again before they are compared with the new
                     ones, and (AMD) a register limit is only tried where the
                     kernel is close to it.  Takes about twice as long, for a
                     tune.txt that is at best about 1%% faster.
  variants         : Only time the variants of the FFT shapes already in
                     tune.txt, including those in it, whose times may be from
                     an older version.  Only for FFTs with an FP64 part (FP64
                     and FP64+M31); -tune itself times both variants of an FP32
                     part, 1 and 5.  More accurate variants extend an
                     entry's max exponent a bit.  A few timings of a shape
                     predict all its combinations of variants, and those that
                     may earn a tune.txt entry are timed.  The entries they
                     earn then get their register usage tuned (CUDA, AMD).
                     Only variants with a max exponent from minexp to maxexp
                     (if given) are timed.
  variants=0       : -tune does the above for the FP64 shapes it adds.  This
                     skips it.
  variant0=<0|1>   : Whether to time FP64 variant 0.  Default 1 on AMD, 0 on
                     nVidia, where it was never the fastest.
  fine             : (CUDA, AMD) Time FFTs as -tune does, but an FFT within 2%%
                     of earning a tune.txt entry gets its register limits
                     tuned, and is added if it then earns the entry.
                     config.txt settings are not tuned.
  fine=<pct>       : Like fine, for FFTs within <pct> percent of earning a
                     tune.txt entry.
  workers=<N>      : Time config.txt settings with N workers running
                     concurrently (as with -workers N), scoring their combined
                     throughput.  FFT timings for tune.txt still use one
                     worker.
  level=<lvl>      : What -setup runs.  minimal: times the config.txt settings
                     that matter most and writes the expected best values of
                     the others (in their own group, marked as not timed),
                     times one FFT family without FP32+M61 (type 2) or the
                     mirrored shapes, and does not tune the register usage.
                     adequate: -tune without the register tuning and the
                     variants of the FP64 FFTs.  robust: all of -tune.
-device <N>        : select the GPU at position N in the list of devices
-device <P>:<D>    : select GPU D of OpenCL platform P (GPUs counted per
                     platform)
-uid    <UID>      : select the GPU with the given UID (on ROCm/AMDGPU, Linux)
-pci    <BDF>      : select the GPU with the given PCI BDF, e.g. "0c:00.0"

Device selection : use one of -uid <UID>, -pci <BDF>, -device <N>,
                   see the list below

)", ProofSet::diskUsageGB(120000000, 10), nSavefiles);

  vector<cl_device_id> deviceIds = getAllDeviceIDs();
  if (!deviceIds.empty()) {
    struct DevRow { string pd, bdf, uid, drv, dev, board; };
    vector<DevRow> rows;
    int pdW = 3, bdfW = 7, uidW = 0, drvW = 6;
    for (unsigned i = 0; i < deviceIds.size(); ++i) {
      cl_device_id id = deviceIds[i];
      string bdf = getBdfFromDevice(id);
      string uid = getUidFromBdf(bdf);
      string drv = getDriverVersion(id);
      string pd = getPlatformDeviceFromPos(i);
      pdW = std::max(pdW, int(pd.size()));
      bdfW = std::max(bdfW, int(bdf.size()));
      if (!uid.empty()) { uidW = std::max(uidW, std::max(3, int(uid.size()))); }
      drvW = std::max(drvW, int(drv.size()));
      rows.push_back({std::move(pd), std::move(bdf), std::move(uid), std::move(drv), getDeviceName(id), getBoardName(id)});
    }
    if (uidW) {
      printf(" N : %*s : %*s | %-*s | %-*s | Device\n", pdW, "P:D", bdfW, "PCI BDF", uidW, "UID", drvW, "Driver");
    } else {
      printf(" N : %*s : %*s | %-*s | Device\n", pdW, "P:D", bdfW, "PCI BDF", drvW, "Driver");
    }
    for (unsigned i = 0; i < rows.size(); ++i) {
      const auto& r = rows[i];
      char head[160];
      int const headLen = uidW
        ? snprintf(head, sizeof(head), "%2u : %*s : %*s | %*s | %-*s | ", i, pdW, r.pd.c_str(), bdfW, r.bdf.c_str(), uidW, r.uid.c_str(), drvW, r.drv.c_str())
        : snprintf(head, sizeof(head), "%2u : %*s : %*s | %-*s | ", i, pdW, r.pd.c_str(), bdfW, r.bdf.c_str(), drvW, r.drv.c_str());
      string const name = r.board.empty() ? r.dev : (r.dev + " | " + r.board);
      if (headLen + int(name.size()) <= 79) {
        printf("%s%s\n", head, name.c_str());
      } else if (!r.board.empty() && headLen + int(r.dev.size()) <= 79) {
        printf("%s%s\n    %s\n", head, r.dev.c_str(), r.board.c_str());
      } else {
        printf("%s\n    %s\n", head, name.c_str());
      }
    }
  }
  printf("\nFFT Configurations (specify with -fft <type>:<width>:<middle>:<height>\n"
         "from the set below):\n");

  vector<FFTShape> const configs = FFTShape::allShapes();
  for (auto [type, name] : {pair{FFT64, "FP64"}, {FFT3161, "M31+M61 NTT"}, {FFT3261, "FP32+M61"}, {FFT61, "M61 NTT"},
                            {FFT323161, "FP32+M31+M61"}, {FFT6431, "FP64+M31"}}) {
    printf("\nFFT type %d: %s\n"
           " Size   MaxExp    BPW  FFT\n", type, name);
    u32 activeSize = 0;
    float maxBpw = 0;
    vector<string> variants;
    auto flush = [&]() {
      if (variants.empty()) { return; }
      char head[48];
      int const headLen = snprintf(head, sizeof(head), "%5s  %7.2fM  %5.2f  ",
                                   numberK(activeSize).c_str(),
                                   activeSize * maxBpw / 1'000'000.0,
                                   maxBpw);
      printf("%s", head);
      int col = headLen;
      for (size_t i = 0; i < variants.size(); ++i) {
        bool const more = i + 1 < variants.size();
        int const need = int(variants[i].size()) + (more ? 1 : 0);
        if (i > 0 && col + need > 79) {
          printf("\n%*s", headLen, "");
          col = headLen;
        }
        printf("%s%s", variants[i].c_str(), more ? "," : "");
        col += need;
      }
      printf("\n");
      variants.clear();
    };
    for (const FFTShape& c : configs) {
      if (c.fft_type != type) continue;
      if (c.size() != activeSize) {
        flush();
        activeSize = c.size();
        maxBpw = 0;
      }
      maxBpw = max(maxBpw, c.maxBpw());
      variants.push_back(c.spec());
    }
    flush();
  }
}

// The options for one run:  in config.txt they would apply to every run, so there they are not understood (see parse).
static bool isCommandLineOnly(const string& key) {
  static const std::set<string> keys{
    "-h", "--help", "-version", "-info", "-dir",
    "-prp", "-PRP", "-ll", "-LL", "-verify", "-iters", "-fft",
    "-time", "-roe", "-tune", "-ztune", "-carryTune", "-setup", "-cofactor",
  };
  return keys.contains(key);
}

void Args::parse(const string& line) {
  if (line.empty() || line[0] == '#') { return; }

  if (line[0] == '!') {
    // old per-FFT config lines
    warn("WARNING: per-FFT config line ignored (\"! <fft> <use-flags>\" is no longer supported, use tune.txt): \"%s\"\n", line.c_str());
    return;
  }

  if (!silent) { log("config: %s\n", line.c_str()); }

  auto args = splitArgLine(line);

  for (const auto& [key, s] : args) {
    // log("key '%s'\n", key.c_str());
    if (readingConfig && isCommandLineOnly(key)) {
      // Options for one run (a single test, a tuning or timing run, help) are rejected in config.txt, where they would apply to
      // every run.
      log("Config.txt setting '%s%s%s' not allowed (command line only)\n", key.c_str(), s.empty() ? "" : " ", s.c_str());
      throw "args";
    }
    if (key == "-h" || key == "--help") {
      printHelp();
      throw "help";
    } if (key == "-version") {
      // Plain stdout, no log prefix: the flag exists for scripts and launchers
      // that record which build wrote a result (Task.cpp reports VERSION to
      // PrimeNet), so the one line must be the version and nothing else.
      printf("%s\n", (VERSION[0] == 'v') ? VERSION + 1 : VERSION);
      fflush(stdout);
      throw "version";
    } if (key == "-info") {
      if (s.empty()) {
        log("-info expects an FFT spec, e.g. -info 1K:13:256\n");
        throw "-info <fft>";
      }
      log(" FFT              | BPW   | Max exp (M)\n");
      for (const FFTShape& shape : FFTShape::multiSpec(s)) {
        for (u32 variant = 0; variant <= LAST_VARIANT; variant = next_variant (variant)) {
          FFTConfig const fft{shape, variant, CARRY_AUTO};
          // FP32's digits other than 1 and its accurate variant's become one of them, the NTTs ignore the digits
          if (fft.FFT_FP32 ? fft.variant != variant : variant != DEFAULT_VARIANT && shape.fft_type != FFT64) continue;
          log("%12s | %.2f | %5.1f\n", fft.spec().c_str(), fft.maxBpw(), fft.maxExp() / 1'000'000.0);
        }
      }
      throw "info";
    } if (key == "-od") {
      double od = stod(s);
      fftOverdrive = 1 + od / 1000;
    } else if (key == "-roe") {
      assert(s.empty());
      logROE = true;
    } else if (key == "-setup") {
      doSetup = true;
    } else if (key == "-tune") {
      doTune = true;
      if (!s.empty()) { checkTuneOptions(s); tune = s; }
    } else if (key == "-ztune") {
      doZtune = true;
    } else if (key == "-carryTune") {
      carryTune = true;
    } else if (key == "-verbose" || key == "-v") {
      if (s.empty()) verbose = 1;
      else verbose = stoi(s);
      prpll_verbose = verbose;
    } else if (key == "-time") {
      profile = true;
    } else if (key == "-workers") {
      if (s.empty()) {
        log("-workers expects <N>\n");
        throw "-workers <N>";
      }
      workers = stoi(s);
      if (workers < 1 || workers > 4) {
        throw "Number of workers must be between 1 and 4";
      }
    } else if (key == "-cache") {
      useCache = true;
    } else if (key == "-progress") {
      progress = true;
    } else if (key == "-noclean") {
      clean = false;
    } else if (key == "-cofactor") {
      cofactor = true;
    } else if (key == "-proof") {
      int power = 0;
      if (s.empty() || (power = stoi(s)) < 0 || power > 13) {
        log("-proof expects <power> 0-13 (found '%s')\n", s.c_str());
        throw "-proof <power>";
      }
      proofPow = power;
      assert(proofPow >= 0);
    } else if (key == "-autoverify") {
      int power = 0;
      if (s.empty() || (power = stoi(s)) < 0 || power > 14) {
        log("-autoverify expects <power> 0-14 (found '%s')\n", s.c_str());
        throw "-autoverify <power>";
      }
      proofVerify = power;
    } else if (key == "-keep") {
      if (s != "proof") {
        log("-keep requires 'proof'\n");
        throw "-keep without proof";
      }
      keepProof = true;
    } else if (key == "-verify") {
      if (s.empty()) {
        log("-verify needs <proof-file>\n");
        throw "-verify without proof-file";
      }
      verifyPath = s;
      singleRun = true;
    }
    else if (key == "-pool") {
      masterDir = s;
      if (!masterDir.is_absolute()) {
        log("-pool <path> requires an absolute path\n");
        throw("-pool <path> requires an absolute path");
      }
    }
    else if (key == "-maxAlloc" || key == "-maxalloc") {                // The GPU memory P-1 stage 2 may use for its buffers (AllocTrac)
      if (s.empty()) {                                                  // s.back() below would be undefined
        log("-maxAlloc expects a value, e.g. -maxAlloc 4G\n");
        throw "-maxAlloc <size>";
      }
      u32 multiple = (s.back() == 'G') ? (1u << 30) : (1u << 20);
      maxAlloc = size_t(stod(s) * multiple + .5);
    }
    // DEPRECATED options from old gpuowl config.txt files that no longer affect anything PRPLL does.
    // Accepted (rather than "not understood") so migrated configs keep running; see forum #474/#480.
    else if (key == "-yield") {          // was a work-around for Nvidia's CUDA busy-wait eating a CPU core; PRPLL has no such busy-wait to work around.
      warn("-yield is deprecated and ignored (CUDA busy-wait work-around no longer applies)\n");
    }
    else if (key == "-nospin") {         // used to silence the "-\\|/" progress spinner, which no longer exists.
      warn("-nospin is deprecated and ignored (there is no progress spinner to silence)\n");
    }
    else if (key == "-cpu") {            // used to label results with a machine name; PRPLL derives that label from the last segment of -dir instead.
      warn("-cpu is deprecated and ignored (results are now labeled from -dir instead)\n");
    }
    else if (key == "-results") {        // used to rename results.txt; PRPLL always writes results-<worker>.txt.
      warn("-results is deprecated and ignored (results are always written to results-<N>.txt)\n");
    }
    else if (key == "-tmpDir" || key == "-tmpdir") {   // used to redirect proof checkpoint scratch space.
      warn("-tmpDir is deprecated and ignored (proof checkpoints are always kept under -dir)\n");
    }
    else if (key == "-binary") {         // used to load a precompiled kernel binary from a given file.
      warn("-binary is deprecated and ignored; use -cache for a persistent kernel cache instead\n");
    }
    else if (key == "-mprimeStage2") {
      mprimeStage2 = true;
    }
    else if (key == "-mprimeDir") {
      // Relative to -dir, like every other path (main parses the arguments again once it is in -dir).  Whether it is a directory
      // is checked when a P-1 assignment starts.
      if (s.empty()) { throw "-mprimeDir needs a directory"; }
      mprimeDir = fs::absolute(s).lexically_normal();
    }
    else if (key == "-mlucasStage2") {
      mlucasStage2 = true;
    }
    else if (key == "-mlucasDir") {
      // As -mprimeDir
      if (s.empty()) { throw "-mlucasDir needs a directory"; }
      mlucasDir = fs::absolute(s).lexically_normal();
    }
    // DEPRECATED: the P-1 options of old gpuowl.  The bounds now come from the worktodo.txt lines.  These options would silently
    // change what gets tested, so unlike the no-ops above they must not be swallowed quietly.
    else if (key == "-B1" || key == "-b1" || key == "-B2" || key == "-b2" || key == "-rB2" ||
             key == "-pm1" || key == "-D") {
      log("%s is no longer supported: P-1 bounds come from worktodo.txt lines (see -h)\n", key.c_str());
      throw "P-1 option no longer supported";
    }
    else if (key == "-from") {           // used to resume at a specific iteration instead of the latest checkpoint.
      log("-from is no longer supported; PRPLL always resumes from the most recent checkpoint in -dir\n");
      throw "-from no longer supported";
    }
    else if (key == "-pm1TestsSaved") {
      double x = 0;
      try { size_t n = 0; x = stod(s, &n); if (n != s.size()) { x = -1; } } catch (const std::logic_error&) { x = -1; }
      if (!(x > 0 && x <= 100)) {
        log("-pm1TestsSaved expects a number above 0 and at most 100, e.g. -pm1TestsSaved 1.02 (found '%s')\n", s.c_str());
        throw "-pm1TestsSaved <x>";
      }
      pm1TestsSaved = x;
    }
    else if (key == "-prpPm1") {
      // Was an option of master only (PR #213):  P-1 inside the PRP test is now automatic, from the worktodo line.  Args::parse runs
      // once per source (config.txt, command line), so this is said once.
      static bool said = false;
      if (!said && !silent) { said = true; log("-prpPm1 is ignored: P-1 inside PRP tests is now automatic, from the worktodo line (see -h)\n"); }
    }
    else if (key == "-iters") { iters = stoi(s); assert(iters > 0); }   // any positive count; release never enforced the old multiple-of-10000 rule
    else if (key == "-prp" || key == "-PRP") { prpExp = stoll(s); singleRun = true; }
    else if (key == "-ll" || key == "-LL") { llExp = stoll(s); singleRun = true; }
    else if (key == "-smallest") { smallest = true; }
    else if (key == "-fft") {
      // Old gpuowl also accepted a "+N"/"-N" relative offset ("nudge the auto-selected FFT by N steps"),
      // which PRPLL never implemented; passed through as a literal spec it hits FFTConfig's opaque
      // "FFT spec" parse failure. "+0"/"-0" always meant "no change" regardless of version, so accept
      // that one case as if -fft were not given; any other offset picks an unspecified FFT, so reject
      // it with a clear message instead of that opaque failure.
      bool const isOffset = s.size() >= 2 && (s[0] == '+' || s[0] == '-') &&
        s.find_first_not_of("0123456789", 1) == string::npos;
      if (isOffset && stoi(s) == 0) {
        warn("-fft %s ignored (relative FFT size offsets are not supported; auto-selecting FFT)\n", s.c_str());
      } else if (isOffset) {
        log("-fft %s not supported: relative FFT size offsets (+N/-N) no longer exist; "
            "specify an explicit FFT size or spec (e.g. -fft 6.5M), or omit -fft to auto-select\n", s.c_str());
        throw "-fft offset not supported";
      } else {
        fftSpec = s;
      }
    }
    else if (key == "-user") { user = s; }
    else if (key == "-device" || key == "-d") {
      // "-d N": position N in the list of all devices (unchanged).
      // "-d P:D": GPU D of OpenCL platform P, the numbering used by BOINC's boinc_get_opencl_ids().
      if (auto const colon = s.find(':'); colon != string::npos) {
        int platform = -1, dev = -1;
        const char* const b = s.c_str();
        const char* const e = b + s.size();
        auto const r1 = from_chars(b, b + colon, platform);
        auto const r2 = from_chars(b + colon + 1, e, dev);
        if (r1.ec != errc{} || r1.ptr != b + colon || r2.ec != errc{} || r2.ptr != e) {
          log("-device expects <N> or <platform>:<device>, got '%s'\n", s.c_str());
          throw "-device syntax";
        }
        device = getPosFromPlatformDevice(platform, dev);
        if (device < 0) { throw "-device: no such platform:device"; }
      } else {
        device = stoi(s);
      }
    }
    else if (key == "-uid") { device = getPosFromUid(s); }
    else if (key == "-pci") { device = getPosFromBdf(s); }
    else if (key == "-dir") {
      if (s.empty()) { throw "-dir needs a directory"; }
      dir = s;
    }
    else if (key == "-carry") {
      if (s == "short" || s == "long") {
        carry = s == "short" ? CARRY_32 : CARRY_64;
        // parse() runs once per source (command line, config.txt, ...), so warn only the first time
        static bool warnedCarryShort = false;
        if (s == "short" && !warnedCarryShort && !silent) {
          warnedCarryShort = true;
          log("-carry short has no effect: PRPLL already uses short carry whenever it is safe, and always "
              "switches to long carry below 10 bits/word regardless of -carry, to avoid incorrect results\n");
        }
      } else {
        log("-carry expects short|long\n");
        throw "-carry expects short|long";
      }
    } else if (key == "-block") {
      blockSize = stoi(s);
      if (blockSize != 1000 && blockSize != 500 && blockSize != 200) {
        log("-block must be one of 1000, 500, 200\n");
        throw "invalid block size";
      }
    } else if (key == "-log") {
      logStep = stoi(s);
      if (logStep == 0 || logStep % 1000 != 0) {       // 0 would divide by zero in the PRP loop
        log("-log must be a positive multiple of 1000\n");
        throw "invalid log size";
      }
    } else if (key == "-use") {
      if (!readingConfig) { overrideLayout(flags, splitUses(s), cmdlineUses); }
      for (const auto& [key, val] : splitUses(s)) {
        auto it = flags.find(key);
        if (it != flags.end() && it->second != val) {
          warn("warning: -use %s=%s overrides %s=%s\n", key.c_str(), val.c_str(), it->first.c_str(), it->second.c_str());
        }
        flags[key] = val;
        if (!readingConfig) { cmdlineUses.insert(key); }
        if (isRadixKey(key)) { setBpwRadix8(); }
      }
    } else if (key == "-unsafeMath") {                                  // DEPRECATED, not in -help.  The flag has not reached the compiler since 424a54e,
      safeMath = false;                                                 // and measured on gfx1100 -cl-unsafe-math-optimizations gives no speedup and a lower
                                                                        // roundoff margin (reassoc folds fancyMul's fma).  Parsing left in place so previous
                                                                        // users do not get an error; safeMath kept in case a developer wants to try it again.
    } else if (key == "-save") {
      int const n = stoi(s);
      if (n < 1) {                                     // 0 makes Saver::trimFiles index v[-1]
        log("-save must be at least 1\n");
        throw "invalid -save value";
      }
      nSavefiles = n;
    } else {
      log("Argument '%s' '%s' not understood\n", key.c_str(), s.c_str());
      throw "args";
    }
  }
}

void Args::setDefaults() {
  // -prp, -ll, -verify run their tasks on worker 0 and exit (Worktodo::getTask):  one worker, whatever -workers says
  if (singleRun) { workers = 1; }

  // -cofactor:  PRP only, no proof, no P-1 inside the PRP test
  if (cofactor) {
    string conflict = proofPow > 0 ? "-proof " + to_string(proofPow)
                    : llExp ? "-ll"s
                    : !verifyPath.empty() ? "-verify"s
                    : (uses("PRPPM1") && value("PRPPM1") != 0) ? "-use PRPPM1"s
                    : uses("PRPPM1_B1") ? "-use PRPPM1_B1"s
                    : uses("PRPPM1_B2") ? "-use PRPPM1_B2"s : ""s;
    if (!conflict.empty()) {
      log("-cofactor runs PRP tests without a proof or P-1:  it can't be combined with %s\n", conflict.c_str());
      throw "-cofactor conflict";
    }
    proofPow = 0;
  }

  uid = getUidFromPos(device);
  cl_device_id dev = getDevice(device);
  log("device %d, OpenCL %s, %s, unique id '%s'\n", device, getDriverVersionByPos(device).c_str(),
      isAmdGpu(dev) ? getBoardName(dev).c_str() : getDeviceName(dev).c_str(), uid.c_str());
  
  if (!masterDir.empty()) {
    assert(masterDir.is_absolute());
    for (filesystem::path* p : {&proofResultDir, &proofToVerifyDir, &cacheDir}) {
      if (p->is_relative()) { *p = masterDir / *p; }
    }
  }

  for (auto& p : {proofResultDir, proofToVerifyDir, cacheDir}) { fs::create_directory(p); }
}
