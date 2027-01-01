// Checks the tables of src/KernelOptions.h, by which -tune shares compiled kernels.  For every kind of kernel, FFT type and platform it
// changes the options that the kernel does not use according to the tables:  the preprocessed source must stay the same.
// Needs only cpp, no GPU.
//
//   check_kernel_options <src directory>

#include "KernelOptions.h"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <random>
#include <set>
#include <thread>

using namespace std;
using namespace kernelOptions;

using Options = map<string, string>;      // "" as value:  not defined

// Values to try.  Every option of the table must be here.  The first one is what an FFT without the option gets.
static const map<string, vector<string>> VALUES = {
  {"MULTI_Q", {"", "0", "1"}}, {"MAXBPW", {"1834u", "3966u", "5030u"}},
  {"TABMUL_CHAIN", {"", "0", "1"}}, {"TABMUL_CHAIN31", {"", "0", "1"}}, {"TABMUL_CHAIN32", {"", "0", "1"}}, {"TABMUL_CHAIN61", {"", "0", "1"}},
  {"MIDDLE_CHAIN31", {"", "0", "1"}}, {"MIDDLE_CHAIN61", {"", "0", "1"}},
  {"WMUL", {"", "1", "2", "4"}}, {"NTT_WEIGHT_TABLE", {"", "0", "1"}},
  {"CARRY64", {"", "1"}}, {"MUL3_CARRY64", {"", "1"}}, {"CARRY96", {"", "1"}}, {"MUL3_CARRY96", {"", "1"}}, {"CARRY_SUB_X", {"", "1"}},
  {"EXP", {"87499967u", "72000001u", "140000041u"}}, {"FRAC_BPW_HI", {"2960496230u", "7u"}}, {"FRAC_BPW_LO", {"1717986917u", "9u"}},
  {"WEIGHT_STEP", {"0.24f", "0.5f"}}, {"IWEIGHT_STEP", {"-0.19f", "-0.3f"}},
  {"FFT_VARIANT", {"202u", "101u", "302u", "203u", "405u", "504u", "212u"}},
  {"NH", {"4u", "8u"}},
  {"LOADS", {"", "0", "35043", "33040", "33042", "33013", "33543", "31043", "5043", "11111", "22222"}},
  {"STORES", {"", "0", "22", "23", "12", "11"}},
  {"INPLACE", {"", "0", "1", "2", "3"}}, {"TILE64", {"", "8", "16"}}, {"TILE32", {"", "8", "16"}},
  {"WEAVE", {"", "0", "1", "2", "3", "4"}},
  {"CMUL61WHERE", {"", "0", "1", "10", "100", "111"}}, {"MODM31", {"", "0", "1", "2", "3"}},
  {"TRIG_SCALE", {"57", "31"}}, {"TRIG_SIN", {"{1,2,}", "{3,4,}"}}, {"TRIG_COS", {"{1,2,}", "{3,4,}"}},
  {"ZEROHACK_W", {"", "0", "1"}}, {"UNROLL_W", {"", "0", "1"}}, {"LDSPAD_W", {"", "0", "1"}}, {"LDSSWIZ_W", {"", "0", "1"}}, {"HOIST_W", {"", "0", "1", "2"}},
  {"ZEROHACK_H", {"", "0", "1"}}, {"UNROLL_H", {"", "0", "1"}}, {"LDSPAD_H", {"", "0", "1"}}, {"LDSSWIZ_H", {"", "0", "1"}}, {"HOIST_H", {"", "0", "1", "2"}},
  {"TAIL_KERNELS", {"", "0", "1", "2", "3"}}, {"TAIL_TRIGS", {"", "0", "1", "2"}}, {"TAIL_TRIGS31", {"", "0", "1", "2"}},
  {"TAIL_TRIGS32", {"", "0", "1", "2"}}, {"TAIL_TRIGS61", {"", "0", "1", "2"}},
  {"TAILT", {"U2(1,2)", "U2(3,4)"}}, {"TAILTGF31", {"U2(1,2)", "U2(3,4)"}}, {"TAILTGF61", {"U2(1,2)", "U2(3,4)"}},
  {"MIDDLE_IN_LDS_TRANSPOSE", {"", "0", "1"}}, {"MIDDLE_OUT_LDS_TRANSPOSE", {"", "0", "1"}},
  {"DISTGF31", {"1001u", "2001u"}}, {"DISTGF61", {"1002u", "2002u"}}, {"DISTWTRIGGF31", {"1003u", "2003u"}}, {"DISTWTRIGGF61", {"1004u", "2004u"}},
  {"DISTMTRIGGF31", {"1005u", "2005u"}}, {"DISTMTRIGGF61", {"1006u", "2006u"}}, {"DISTHTRIGGF31", {"1007u", "2007u"}}, {"DISTHTRIGGF61", {"1008u", "2008u"}},
  {"PFA_RINV31", {"7u", "9u"}}, {"PFA_RINV61", {"34u", "35u"}}, {"PFA_W31", {"309107220u", "3u"}}, {"PFA_W61", {"1102844585000305877u", "3u"}},
};

struct FftType { const char* id; bool fp64, fp32, gf31, gf61; };
static const FftType TYPES[] = {{"0", 1, 0, 0, 0}, {"1", 0, 0, 1, 1}, {"2", 0, 1, 0, 1}, {"3", 0, 0, 0, 1}, {"4", 0, 1, 1, 1}, {"50", 0, 1, 1, 0}, {"51", 1, 0, 1, 0}};

static constexpr int ROUNDS = 3;         // per kernel

struct Platform { const char* name; const char* options; };      // SRC:  the src directory
static const Platform PLATFORMS[] = {
  {"nVidia", "-D__OPENCL_VERSION__=200 -DNVIDIAGPU=1 -DCC=700u"},
  {"CUDA",   "-include SRC/cuda/opencl_compat.cuh -DNVIDIAGPU=1 -DCC=1200u"},
  {"AMD",    "-D__OPENCL_VERSION__=200 -DAMDGPU=1 -DWAVEFRONT=64u"},
  {"RDNA",   "-D__OPENCL_VERSION__=200 -DAMDGPU=1 -DWAVEFRONT=32u"},
  {"other",  "-D__OPENCL_VERSION__=200"},
};

struct Kernel { string file, name, options; };

static vector<Kernel> kernelsOf(const FftType& t) {
  auto const types = [](bool fp64, bool fp32, bool gf31, bool gf61) {
    return " -DFFT_FP64="s + (fp64 ? '1' : '0') + " -DFFT_FP32=" + (fp32 ? '1' : '0') + " -DNTT_GF31=" + (gf31 ? '1' : '0') + " -DNTT_GF61=" + (gf61 ? '1' : '0'); };
  vector<Kernel> ret;
  auto const perType = [&](const string& suffix, const string& options) {
    for (auto [file, name] : initializer_list<pair<const char*, const char*>>{{"fftmiddlein.cl", "fftMiddleIn"}, {"fftmiddleout.cl", "fftMiddleOut"},
         {"ffthin.cl", "fftHin"}, {"fftw.cl", "fftW"}, {"tailsquare.cl", "tailSquareZero"}, {"tailsquare.cl", "tailSquare"},
         {"tailmul.cl", "tailMulZero"}, {"tailmul.cl", "tailMul"}, {"pm1tailmul.cl", "tailMul"}}) {
      ret.push_back({file, name + suffix, options + (file == "pm1tailmul.cl"s ? " -DMUL_LOW=1" : "")});
    }
  };
  if (t.fp64 || t.fp32) { perType("", types(t.fp64, t.fp32, false, false)); }
  if (t.gf31) { perType("GF31", types(false, false, true, false)); }
  if (t.gf61) { perType("GF61", types(false, false, false, true)); }
  string const all = types(t.fp64, t.fp32, t.gf31, t.gf61);
  ret.push_back({"fftp.cl", "fftP", all});
  for (const char* more : {"", " -DROE=1", " -DMUL3=1", " -DLL=1"}) {
    ret.push_back({"carry.cl", "carry", all + more});
    ret.push_back({"carryfused.cl", "carryFused", all + more});
  }
  ret.push_back({"carryb.cl", "carryB", all});
  ret.push_back({"carryb.cl", "carryNorm", all});
  ret.push_back({"transpose.cl", "transposeIn", ""});
  ret.push_back({"transpose.cl", "transposeOut", ""});
  ret.push_back({"etc.cl", "readResidue", " -DREADRESIDUE=1"});
  ret.push_back({"etc.cl", "isEqual", " -DISEQUAL=1"});
  ret.push_back({"etc.cl", "sum64", " -DSUM64=1"});
  return ret;
}

static string argsOf(const Options& options, const string& more) {
  string ret;
  for (const auto& [name, value] : options) { if (!value.empty()) { ret += "-D" + name + '=' + value + ' '; } }
  return ret + more;
}

static void replaceAll(string& s, const string& from, const string& to) {
  for (size_t pos = 0; (pos = s.find(from, pos)) != string::npos; pos += to.size()) { s.replace(pos, from.size(), to); }
}

// What the compiler sees, "" when cpp fails (an #error)
static string preprocess(const string& src, const Platform& platform, const Kernel& kernel, const Options& options) {
  string more = platform.options;
  replaceAll(more, "SRC", src);
  string cmd = "cpp -P -undef -nostdinc -I" + src + "/cl " + more;
  istringstream in(argsOf(options, kernel.options));
  for (string word; in >> word;) { cmd += " '" + word + '\''; }
  cmd += ' ' + src + "/cl/" + kernel.file + " 2>/dev/null";
  FILE* f = popen(cmd.c_str(), "r");
  if (!f) { throw runtime_error("can't run cpp"); }
  string text;
  char buf[1 << 16];
  for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) { text.append(buf, n); }
  if (pclose(f) != 0) { return ""; }

  // FFT_VARIANT is in the text as expressions for its digits (base.cl):  put the digits there
  const string& v = options.at("FFT_VARIANT");
  u32 const variant = u32(stoul(v));
  replaceAll(text, '(' + v + " / 100)", to_string(variant / 100));
  replaceAll(text, '(' + v + " % 100 / 10)", to_string(variant / 10 % 10));
  replaceAll(text, '(' + v + " % 10)", to_string(variant % 10));

  // WMUL is in functions of middle.cl that only carryFused calls.  Leave them out of the other kernels.
  if (kernel.name != "carryFused") {
    for (const char* name : {"readCarryFusedLine", "writeCarryFusedLine"}) {
      for (size_t pos = 0; (pos = text.find(name, pos)) != string::npos;) {
        size_t end = text.find_first_of("{;", pos);
        if (end == string::npos) { break; }
        if (text[end] == '{') { for (int depth = 1; depth && ++end < text.size();) { depth += text[end] == '{' ? 1 : text[end] == '}' ? -1 : 0; } }
        text.erase(pos, end + 1 - pos);
      }
    }
  }
  return text;
}

int main(int argc, char** argv) {
  if (argc != 2) { printf("usage: %s <src directory>\n", argv[0]); return 2; }
  string const src = argv[1];
  bool ok = true;
  for (const auto& [name, use] : table()) { if (!VALUES.contains(string(name))) { printf("%s is in the table but has no values to try here\n", string(name).c_str()); ok = false; } }

  struct Job { const Platform* platform; Kernel kernel; Options options; string what; };
  vector<Job> jobs;
  mt19937 rng{1};
  for (const Platform& platform : PLATFORMS) {
    for (const FftType& type : TYPES) {
      for (bool const pfa : {false, true}) {
        for (const Kernel& kernel : kernelsOf(type)) {
          // The other options have an influence on where one is used, so they vary too
          Options options{{"WIDTH", "512u"}, {"SMALL_HEIGHT", "256u"}, {"MIDDLE", pfa ? "9u" : "8u"}, {"CARRY_LEN", "8u"}, {"NW", "8u"}, {"STATS_SIZE", "100000u"},
                          {"FFT_TYPE", type.id}, {"WordSize", type.id == "0"s ? "4u" : "8u"}};
          if (pfa) { options["PFA"] = "9u"; options["PFA_LINV"] = "2u"; options["PFA_BHINV"] = "8u"; }
          for (const auto& [name, values] : VALUES) { options[name] = values[rng() % 2 ? 0 : rng() % values.size()]; }
          jobs.push_back({&platform, kernel, options, platform.name + " type "s + type.id + (pfa ? " PFA " : " ") + kernel.file + ' ' + kernel.name + kernel.options});
        }
      }
    }
  }

  atomic<size_t> next = 0, nCompared = 0, nSkipped = 0, nChanges = 0;
  mutex mut;
  map<string, pair<u32, string>> wrong;       // "option in kernel":  how often, and an example
  set<string> checked;
  auto const work = [&] {
    for (size_t i; (i = next++) < jobs.size();) {
      const Job& job = jobs[i];
      string const base = preprocess(src, *job.platform, job.kernel, job.options);
      if (base.empty()) { ++nSkipped; continue; }
      string const key = used(job.kernel.name, argsOf(job.options, job.kernel.options));
      // The key and the source after some options change
      auto const isShared = [&](const Options& changed) { return used(job.kernel.name, argsOf(changed, job.kernel.options)) == key; };
      auto const isSame = [&](const Options& changed) { ++nCompared; return preprocess(src, *job.platform, job.kernel, changed) == base; };
      mt19937 random{u32(i)};
      for (int round = 0; round < ROUNDS; ++round) {
        // Change all the options that the tables allow at once, as cpp is slow
        Options all = job.options;
        vector<pair<string, string>> changes;
        for (const auto& [name, values] : VALUES) {
          // carryStepSignedSloppy (carryutil.cl) reads it, see the table
          if (name == "MAXBPW" && (kernelGroup(job.kernel.name) & (CARRY_FUSED | CARRIES))) { continue; }
          vector<string> shared;
          for (const string& value : values) {
            Options one = job.options;
            one[name] = value;
            if (value != job.options.at(name) && isShared(one)) { shared.push_back(value); }
          }
          if (shared.empty()) { continue; }
          changes.emplace_back(name, shared[random() % shared.size()]);
          all[name] = changes.back().second;
        }
        {
          lock_guard const lock{mut};
          for (const auto& [name, value] : changes) { checked.insert(name); }
        }
        nChanges += changes.size();
        if (!isShared(all)) { throw logic_error("the options are not independent in used()"); }
        if (isSame(all)) { continue; }
        // Which one was it?
        bool found = false;
        for (const auto& [name, value] : changes) {
          Options one = job.options;
          one[name] = value;
          if (isSame(one)) { continue; }
          found = true;
          lock_guard const lock{mut};
          auto& [n, example] = wrong[name + " in " + job.kernel.name];
          if (!n++) { example = job.what + ", " + name + '=' + job.options.at(name) + " -> " + value; }
        }
        if (!found) { lock_guard const lock{mut}; ++wrong["several options together in " + job.kernel.name].first; }
      }
    }
  };
  vector<thread> threads;
  for (u32 n = max(1u, thread::hardware_concurrency()); n; --n) { threads.emplace_back(work); }
  for (thread& t : threads) { t.join(); }

  for (const auto& [what, w] : wrong) { printf("WRONG: the table has no %s, but it changes the source (%u times, e.g. %s)\n", what.c_str(), w.first, w.second.c_str()); }
  printf("%zu kernels (%zu left out: an #error), %zu options, %zu changes of an option that the kernel does not use, in %zu runs of cpp\n",
         jobs.size(), nSkipped.load(), checked.size(), nChanges.load(), nCompared.load());
  if (nSkipped * 4 > jobs.size()) { printf("Too many kernels left out\n"); ok = false; }
  ok = ok && wrong.empty();
  printf("%s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
