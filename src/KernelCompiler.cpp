#include "KernelCompiler.h"
#include "Context.h"
#include "KernelKey.h"
#include "Sha3Hash.h"
#include "log.h"
#include "timeutil.h"
#include "Args.h"
#include "FFTConfig.h"

#include <cassert>
#include <cctype>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <future>
#include <semaphore>
#include <thread>
#include <tuple>
#include <algorithm>
#include <utility>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <mutex>
#include <set>

using namespace std;
namespace fs = std::filesystem;

// Implemented in bundle.cpp
const std::vector<const char*>& getClFileNames();
const std::vector<const char*>& getClFiles();
const std::vector<const char*>& getGcdClFileNames();
const std::vector<const char*>& getGcdClFiles();

static_assert(sizeof(Program) == sizeof(cl_program));

// -cl-fast-relaxed-math  -cl-unsafe-math-optimizations -cl-denorms-are-zero -cl-mad-enable
// Other options:
// * -cl-uniform-work-group-size
// * -fno-bin-llvmir
// * various: -fno-bin-source -fno-bin-amdil

#if !defined(CUDA_BACKEND) && !defined(METAL_BACKEND)
// Does the device's compiler accept this -cl-std?  Compiles an empty kernel with just that option.
static bool acceptsClStd(cl_context context, cl_device_id deviceId, const string& clStd) {
  Program probe = loadSource(context, "kernel void probe() {}\n");
  if (!probe) { return false; }
  string const opts = "-cl-std=" + clStd;
  return clCompileProgram(probe.get(), 1, &deviceId, opts.c_str(), 0, nullptr, nullptr, nullptr, nullptr) == CL_SUCCESS;
}
#endif

#ifndef CUDA_BACKEND
// -v 10 (see main()'s re-exec) makes the AMD OpenCL runtime write its -save-temps output into the current directory,
// whatever path the option names, under names of its own:
// * "<digits>.s/.cl/.i/.so" (e.g. "3949457118.s") from AMD_OCL_BUILD_OPTIONS_APPEND=-save-temps=x on older ROCm;
// * "x_<N>_<gfx>.cl/.i" from that same option on current ROCm (7.x), which there yields no assembly;
// * "_temp_<N>_<gfx>.s/.so" and "_temp_<N>_<gfx>_linked.bc" from AMD_OCL_LINK_OPTIONS_APPEND=-save-temps-all (current ROCm);
// * "<digits>(_linked<digits>)+.s/.so/.bc" (e.g. "830107278_linked2226068292_linked32993898123623157245.s") on a ROCm
//   (verified: 6.3.3, gfx906) whose build stage honors the first option (constant name -- a hash of the literal "x") and
//   whose link stage(s) each chain their own "_linked<hash>" onto it, rather than either of the two schemes above.
// A name like "2026.log" or "42" may just as well be the user's own file, so a name is only taken for a compiler temp
// file when it also appeared (or changed) during the compile at hand: see snapshotDir() and newCompilerTemps().
static bool isCompilerTempName(const string& name) {
  string const stem = name.substr(0, name.find('.'));
  auto digitsEnd = [&stem](size_t pos) {
    while (pos < stem.size() && isdigit((unsigned char) stem[pos])) { ++pos; }
    return pos;
  };
  size_t pos = digitsEnd(0);
  if (pos > 0) {
    while (stem.compare(pos, 7, "_linked") == 0) {
      size_t const next = digitsEnd(pos + 7);
      if (next == pos + 7) { break; }
      pos = next;
    }
    if (pos == stem.size()) { return true; }
  }
  for (string const prefix : {"x_", "_temp_"}) {
    if (stem.starts_with(prefix)) {
      size_t const end = digitsEnd(prefix.size());
      if (end > prefix.size() && stem.compare(end, 4, "_gfx") == 0) { return true; }
    }
  }
  return false;
}

// The most waves a SIMD can hold, as LLVM's AMDGPU backend has it, from the device name ("gfx1100", "gfx90a:xnack-").
// 0 when not known.
static int maxWavesPerSimd(const string& deviceName) {
  if (!deviceName.starts_with("gfx")) { return 0; }
  string const gfx = deviceName.substr(0, deviceName.find(':'));
  if (gfx == "gfx90a" || gfx.starts_with("gfx94") || gfx.starts_with("gfx95")) { return 8; }   // CDNA2, CDNA3
  if (gfx.size() <= 6) { return 10; }                                                          // GCN, Vega, CDNA1
  if (gfx.starts_with("gfx101")) { return 20; }                                                // RDNA1
  return 16;                                                                                   // RDNA2 and later
}

using DirSnapshot = map<string, fs::file_time_type>;

// The entries of the current directory, with their modification times.
static DirSnapshot snapshotDir() {
  DirSnapshot snapshot;
  error_code ec;
  for (auto const& entry : fs::directory_iterator(".", ec)) {
    snapshot[entry.path().filename().string()] = entry.last_write_time(ec);
  }
  return snapshot;
}

// The compiler temp files that are new, or were rewritten, since the snapshot "before". Everything else in the
// directory -- the user's files, and the kernelName.s files saved by earlier compiles -- is left alone.
static vector<fs::path> newCompilerTemps(const DirSnapshot& before) {
  vector<fs::path> found;
  error_code ec;
  for (auto const& entry : fs::directory_iterator(".", ec)) {
    string const name = entry.path().filename().string();
    if (!entry.is_regular_file(ec) || !isCompilerTempName(name)) { continue; }
    auto it = before.find(name);
    if (it == before.end() || it->second != entry.last_write_time(ec)) { found.push_back(entry.path()); }
  }
  sort(found.begin(), found.end());
  return found;
}

// Files that could not be deleted yet (on Windows a file the runtime still has open), retried by each later removeFiles
static vector<fs::path> pendingRemovals;

static void removeFiles(const vector<fs::path>& files) {
  vector<fs::path> failed;
  error_code ec;
  for (const fs::path& p : pendingRemovals) { if (!fs::remove(p, ec) && fs::exists(p, ec)) { failed.push_back(p); } }
  for (const fs::path& p : files) { if (!fs::remove(p, ec) && fs::exists(p, ec)) { failed.push_back(p); } }
  pendingRemovals = std::move(failed);
}
#endif

// Whether the AMD OpenCL runtime was asked, through the environment, to save its temporary files (see isCompilerTempName)
static bool runtimeSavesTemps() {
#if defined(CUDA_BACKEND) || defined(METAL_BACKEND)
  return false;
#else
  for (const char* var : {"AMD_OCL_BUILD_OPTIONS_APPEND", "AMD_OCL_LINK_OPTIONS_APPEND"}) {
    const char* const val = getenv(var);
    if (val && strstr(val, "save-temps")) { return true; }
  }
  return false;
#endif
}

// Whether the environment gives the OpenCL compiler macros that KernelSources doesn't see
static bool environmentDefines() {
  return std::ranges::any_of(initializer_list<const char*>{"AMD_OCL_BUILD_OPTIONS", "AMD_OCL_BUILD_OPTIONS_APPEND", "POCL_EXTRA_BUILD_FLAGS"},
                             [](const char* var) { const char* const val = getenv(var); return val && (strstr(val, "-D") || strstr(val, "-U")); });
}

// Where -v 10 saves each kernel's assembly (AMD) or PTX (CUDA), rather than in the working directory
static const char KERNEL_DUMP_DIR[] = "kernel-dump";

// The MULTIPLY_DELTA blocks of a PRP kernel file (each from a line "#if MULTIPLY_DELTA" to the next "#endif", no other directive
// inside) are compiled only into P-1 kernels (pm1tailmul.cl defines MULTIPLY_DELTA).  The text without them goes into contextHash, so
// that adding or changing them leaves the cached PRP kernels valid; `removed` collects them, for the pm1 kernels' keys.
static string withoutDeltaBlocks(const string& src, const string& fileName, string& removed) {
  string out;
  bool inBlock = false;
  for (size_t pos = 0; pos < src.size();) {
    size_t const nl = src.find('\n', pos);
    size_t const end = nl == string::npos ? src.size() : nl + 1;
    string_view const line{src.data() + pos, end - pos};
    size_t const first = line.find_first_not_of(" \t");
    bool const directive = first != string_view::npos && line[first] == '#';
    bool const opens = !inBlock && directive && line.substr(first).starts_with("#if MULTIPLY_DELTA");
    if (inBlock && directive && !line.substr(first).starts_with("#endif")) {
      throw std::runtime_error(fileName + ": a MULTIPLY_DELTA block may not contain another directive: " + string(line));
    }
    (opens || inBlock ? removed : out) += line;
    if (opens) { inBlock = true; } else if (inBlock && directive) { inBlock = false; }
    pos = end;
  }
  if (inBlock) { throw std::runtime_error(fileName + ": unterminated MULTIPLY_DELTA block"); }
  return out;
}

KernelCompiler::~KernelCompiler() {
#ifndef CUDA_BACKEND
  if (saveTemps) { removeFiles({}); }   // a last try at the temp files that could not be deleted yet
#endif
}

KernelCompiler::KernelCompiler(const Args& args, const Context* context, const string& clArgs, bool gcdBundle) :
  cacheDir{args.cacheDir.string()},
  context{context->get()},
  linkArgs{},   // no compile-only options here: clLinkProgram accepts only linker options (POCL enforces it)
  baseArgs{},
  useCache{args.useCache},
  useMemCache{args.doTune || args.doZtune || args.carryTune},
  verbose{args.verbose},
  saveTemps{runtimeSavesTemps()},
  // main() re-execs with the compiler options set (Linux, AMD); otherwise the user may have set them (e.g. on Windows)
  asmDump{args.verbose >= 10 && (getenv("PRPLL_ASM_REEXEC") || saveTemps)},
  deviceId{context->deviceId()}
{
  // Every GPU driver we run on accepts -cl-std=CL2.0.  Some OpenCL 3.0 implementations (POCL; likely Mesa rusticl)
  // offer no OpenCL C 2.0 at all and reject the option, but do offer OpenCL C 3.0, whose optional features cover what
  // the kernels use from 2.0 (generic address space, memory-order atomics).  Probe once and fall back.
  string clStd = "CL2.0";
#ifndef CUDA_BACKEND
  if (saveTemps && !getenv("PRPLL_ASM_REEXEC")) {
    static bool noted = false;
    if (!noted) {
      noted = true;
      log("AMD_OCL_BUILD_OPTIONS_APPEND / AMD_OCL_LINK_OPTIONS_APPEND ask the OpenCL runtime for -save-temps files: they are deleted "
          "after each compile\n");
    }
  }
#ifndef METAL_BACKEND
  // The probe compiles leave -save-temps files too; drop them.
  DirSnapshot const before = saveTemps ? snapshotDir() : DirSnapshot{};
  if (!acceptsClStd(context->get(), deviceId, "CL2.0") && acceptsClStd(context->get(), deviceId, "CL3.0")) {
    clStd = "CL3.0";
    log("OpenCL C 2.0 is not available on this device; compiling the kernels as OpenCL C 3.0\n");
  }
  if (saveTemps) { removeFiles(newCompilerTemps(before)); }
#endif
  if (isAmdGpu(deviceId)) {
    maxWaves = maxWavesPerSimd(getDeviceName(deviceId));
    simdPerCU = int(getAmdSimdPerComputeUnit(deviceId));
    wavefrontWidth = int(getAmdWavefrontWidth(deviceId));
    ldsPerCU = getLocalMemSize(deviceId);   // AMD: a workgroup can use up to the whole CU's LDS budget
  }
#endif
  baseArgs = "-cl-finite-math-only -cl-std=" + clStd + ' ' + clArgs;
  // Mesa rusticl translates the kernels to SPIR-V without optimizing 128-bit integer arithmetic away, cannot handle it, and aborts
  // the whole process ("InvalidBitWidth: Invalid bit width in input: 128").  NO_INT128 tells base.cl/math.cl to avoid their 128-bit
  // types.  (In OpenCL C long long is 128 bits:  hence no ll/ull literals in the kernels or in the host's -D values, which give
  // 64-bit literals a bare u suffix, and a cast where an overload or a shift needs 64 bits.)
  // Rusticl is detected, other drivers with the same limitation can be handled with -use NO_INT128=1
  bool const askedNoInt128 = clArgs.find("-DNO_INT128=1") != string::npos;
  if (!askedNoInt128 && isRusticl(deviceId)) { baseArgs += " -DNO_INT128=1"; }

  string const hw = getDriverVersion(deviceId) + ':' + getDeviceName(deviceId);
#ifdef METAL_BACKEND
  if (args.verbose) { log("Metal: %s, args %s\n", hw.c_str(), baseArgs.c_str()); }
#else
  if (args.verbose) { log("OpenCL: %s, args %s\n", hw.c_str(), baseArgs.c_str()); }
#endif

  SHA3 hasher;
  hasher.update(hw);
  hasher.update(baseArgs);

  // The GCD bundle starts with the main bundle's first file, the CUDA compatibility header (build() skips it on OpenCL)
  vector<const char*> clNames = getClFileNames(), clFiles = getClFiles();
  if (gcdBundle) {
    clNames.resize(1);
    clFiles.resize(1);
    clNames.insert(clNames.end(), getGcdClFileNames().begin(), getGcdClFileNames().end());
    clFiles.insert(clFiles.end(), getGcdClFiles().begin(), getGcdClFiles().end());
  }
  assert(clNames.size() == clFiles.size());
  clSourceNames = clNames;
  int const n = int(clNames.size());
  string deltaBlocks;    // see withoutDeltaBlocks
  for (int i = 0; i < n; ++i) {
    string const src{clFiles[i]};
    files.emplace_back(clNames[i], src);
    clSources.push_back(loadSource(context->get(), src));

    // The P-1 kernel files (pm1*.cl) are not in the hash of the context, so that adding or changing them leaves the cached PRP
    // kernels valid:  their text goes into the key of their own kernels instead (see loadAux).  The P-1 kernels use two ways to stay
    // out of PRP's keys:  stage 2's pm1stage2.cl is in the main bundle under this name rule, since it needs the transform's defines
    // and base.cl / math.cl;  the GCD kernels (src/cl/gcd, self-contained, no transform defines) are a bundle of their own (gcdBundle).
    if (string_view(clNames[i]).starts_with("pm1")) {
      ownHash[clNames[i]] = SHA3::hash(src)[0];
      continue;
    }
    hasher.update(clNames[i]);
    hasher.update(withoutDeltaBlocks(src, clNames[i], deltaBlocks));
  }
  if (!deltaBlocks.empty()) {
    for (auto& [name, h] : ownHash) { h = SHA3::hash(h, deltaBlocks)[0]; }
  }
  contextHash = std::move(hasher).finish()[0];
  // log("OpenCL %d files, hash %016" PRIx64 "\n", n, contextHash);

  if (useMemCache && !gcdBundle && !environmentDefines()) {
    // The same files in every KernelCompiler of a process, so they are parsed once
#ifdef CUDA_BACKEND
    static const KernelSources parsed{files, clNames[0]};
#elif defined(METAL_BACKEND)
    static const KernelSources parsed{files, "", "-DNO_INT128=1 -DMETAL_BACKEND=1 -DNO_ASM=1"};   // as compileOpenCLToMSL passes them
#else
    static const KernelSources parsed{files};
#endif
    sources = &parsed;
    hwHash = SHA3::hash(hw)[0];
  }
}

#ifndef CUDA_BACKEND
static string readWholeFile(const fs::path& p) {
  ifstream f(p, ios::binary);
  ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Resource-usage fields for one kernel, read out of its .amdhsa_kernel ... .end_amdhsa_kernel
// block in the assembly (AMDGPU/ROCm only -- see reference_rocm_isa_dumping memory for details
// on this format), and out of the "; Name: value" comments that follow that block.
// A CUDA-like -v report: registers, LDS, and whether it's spilling to scratch.
struct KernelStats {
  bool found = false;
  long vgprs = -1, vgprsAllocated = -1, sgprs = -1, ldsBytes = -1, scratchBytes = -1, occupancy = -1;
};

static KernelStats parseKernelStats(const string& asmText, const string& kernelName) {
  KernelStats st;
  // The whole program is in the file, so e.g. "tailMulZero" may precede "tailMul": the name must end there.
  string const startMarker = ".amdhsa_kernel " + kernelName;
  size_t start = asmText.find(startMarker);
  while (start != string::npos && start + startMarker.size() < asmText.size()
         && !isspace((unsigned char) asmText[start + startMarker.size()])) {
    start = asmText.find(startMarker, start + 1);
  }
  if (start == string::npos) { return st; }
  size_t end = asmText.find(".end_amdhsa_kernel", start);
  if (end == string::npos) { end = asmText.size(); }
  string const block = asmText.substr(start, end - start);
  st.found = true;

  // The comments land just after .end_amdhsa_kernel, outside the block above: take them from there
  // up to the next kernel (or end of file).
  size_t const nextKernel = asmText.find(".amdhsa_kernel", end);
  string const tail = asmText.substr(end, (nextKernel == string::npos) ? string::npos : nextKernel - end);

  auto grab = [](const string& text, const char* key) -> long {
    size_t const p = text.find(key);
    return (p == string::npos) ? -1 : strtol(text.c_str() + p + strlen(key), nullptr, 10);
  };
  // .amdhsa_next_free_vgpr is the allocation, which the compiler pads up to what the occupancy allows
  // (e.g. an LDS-bound kernel that uses 7 VGPRs gets 241); "; NumVgprs" is what the code uses.
  st.vgprs = grab(tail, "; NumVgprs:");
  st.vgprsAllocated = grab(block, ".amdhsa_next_free_vgpr");
  // "; TotalNumSgprs" counts VCC etc. too, as the code object's .sgpr_count does; .amdhsa_next_free_sgpr does not.
  st.sgprs = grab(tail, "; TotalNumSgprs:");
  if (st.sgprs < 0) { st.sgprs = grab(block, ".amdhsa_next_free_sgpr"); }
  st.ldsBytes = grab(block, ".amdhsa_group_segment_fixed_size");
  st.scratchBytes = grab(block, ".amdhsa_private_segment_fixed_size");
  st.occupancy = grab(tail, "; Occupancy:");
  return st;
}

// The options of args that are not common to all of siblings (the args of every kernel declared under the same
// kernelName, see declare()), e.g. "-DROE=1" for that carryFused variant; empty for a kernelName declared once.
static string distinguishingArgs(const string& args, const vector<string>& siblings) {
  string ret;
  istringstream in(args);
  for (string word; in >> word;) {
    bool const common = std::ranges::all_of(siblings, [&word](const string& other) {
      istringstream otherIn(other);
      for (string w; otherIn >> w;) { if (w == word) { return true; } }
      return false;
    });
    if (!common) { ret += (ret.empty() ? "" : " ") + word; }
  }
  return ret;
}

// "-DMUL3=1 -DROE=1" -> "MUL3_ROE", for a file name.
static string fileSuffix(const string& args) {
  string ret;
  istringstream in(args);
  for (string word; in >> word;) {
    if (word.starts_with("-D")) { word = word.substr(2); }
    if (word.ends_with("=1")) { word.resize(word.size() - 2); }
    for (char& c : word) { if (!isalnum((unsigned char) c) && c != '_') { c = '_'; } }
    ret += (ret.empty() ? "" : "_") + word;
  }
  return ret;
}

#endif

// -v 10 reports only the kernels most relevant to routine performance tuning (both in the AMD
// assembly dump -- see compile() below -- and in the plain "Loaded ..." log line every kernel gets,
// AMD or CUDA -- see loadAux() below); -v 11 (AMD only) reports every kernel's assembly. "Important"
// is tailSquare/fftMiddleIn/fftMiddleOut under any FFT-type variant (plain, GF31, GF61), and
// carryFused's plain declaration specifically -- told apart from its siblings by args itself rather
// than the declaredArgs/variant bookkeeping compile() uses for file naming, so this works the same
// for both backends. Keep this allowlist in sync by hand with the CUDA side's own isImportantKernel
// in clwrap_cuda.cpp, which needs its own copy to gate its PTX dump from inside clCreateKernel, where
// this function isn't reachable.
static bool isImportantKernel(const string& kernelName, const string& args) {
  static const set<string> important = {
    "tailSquare", "tailSquareGF31", "tailSquareGF61",
    "fftMiddleIn", "fftMiddleInGF31", "fftMiddleInGF61",
    "fftMiddleOut", "fftMiddleOutGF31", "fftMiddleOutGF61",
  };
  if (important.count(kernelName)) { return true; }
  return kernelName == "carryFused" && args.find("-DROE=1") == string::npos
      && args.find("-DMUL3=1") == string::npos && args.find("-DLL=1") == string::npos;
}

Program KernelCompiler::build(const string& fileName, const string& extraArgs) const {
  Program p1 = loadSource(context, "#include \""s + fileName + "\"\n");
  assert(p1);

  string args = baseArgs + ' ' + extraArgs;

#ifdef CUDA_BACKEND
  int err = clCompileProgram(p1.get(), 1, &deviceId, args.c_str(),
                             u32(clSources.size()), (const cl_program*) (clSources.data()), clSourceNames.data(),
                             nullptr, nullptr);
#else
  // Skip first file (opencl_compat.cuh) if this is a standard openCL application rather than a CUDA translation
  int err = clCompileProgram(p1.get(), 1, &deviceId, args.c_str(),
                             u32(clSources.size())-1, (const cl_program*) (clSources.data()+1), clSourceNames.data()+1,
                             nullptr, nullptr);
#endif
  if (string const mes = getBuildLog(p1.get(), deviceId); !mes.empty()) { log("%s\n", mes.c_str()); }
  if (err != CL_SUCCESS) {
    log("Compiling '%s' error %s (args %s)\n", fileName.c_str(), errMes(err).c_str(), args.c_str());
    return {};
  }

  Program p2{clLinkProgram(context, 1, &deviceId, linkArgs.c_str(),
                           1, (cl_program *) &p1, nullptr, nullptr, &err)};
  // The linker's diagnostics live on the linked program.  Asking p1 again instead says nothing about the link
  // -- and repeats the compile log that was already printed above.  A failed clLinkProgram may hand back no
  // program at all, and then there is nothing to query.
  if (p2) { if (string const mes = getBuildLog(p2.get(), deviceId); !mes.empty()) { log("%s\n", mes.c_str()); } }
  if (err != CL_SUCCESS) {
    log("Linking '%s' error %s (args %s)\n", fileName.c_str(), errMes(err).c_str(), linkArgs.c_str());
#ifndef CUDA_BACKEND
    if (err == CL_INVALID_LINKER_OPTIONS && asmDump) {
      // Most likely an older runtime rejecting the -save-temps-all that main() appends to every link for -v 10.
      // The runtime reads AMD_OCL_LINK_OPTIONS_APPEND once, at startup, so it cannot be dropped from here on.
      const char* const linkAppend = getenv("AMD_OCL_LINK_OPTIONS_APPEND");
      log("-v 10: the OpenCL runtime rejected AMD_OCL_LINK_OPTIONS_APPEND=\"%s\"; run without -v 10, or set "
          "AMD_OCL_LINK_OPTIONS_APPEND to an empty value to keep -v 10 without it\n", linkAppend ? linkAppend : "");
    }
#endif
    // clLinkProgram may still hand back a program object on failure (e.g. to hold the build log).
    // Discard it: an unlinked/half-linked program has no executable, and returning it here would
    // make the caller fail later with a bare CL_INVALID_PROGRAM_EXECUTABLE from clCreateKernel
    // instead of the "Can't compile" path that a compile failure takes just above.
    return {};
  }

  return p2;
}

Program KernelCompiler::compile(const string& fileName, [[maybe_unused]] const string& kernelName, const string& extraArgs) const {
#ifndef CUDA_BACKEND
  if (saveTemps) {
    // Compiles are serial on this backend (see load() below), so what the compiler leaves in the directory
    // during this call belongs to this kernel.
    DirSnapshot const before = snapshotDir();
    Program program = build(fileName, extraArgs);
    vector<fs::path> const temps = newCompilerTemps(before);
    if (asmDump) {
      bool saved = false;
      for (const fs::path& p : temps) {
        if (p.extension() != ".s") { continue; }
        string const asmText = readWholeFile(p);

        KernelStats const st = parseKernelStats(asmText, kernelName);
        if (!st.found) { continue; }

        // Some kernelNames are compiled more than once under the same exported name, with different defines (e.g.
        // "carryFused" plain/-DROE=1/-DMUL3=1/...): tell them apart by those defines, in the log and in the file name.
        auto it = declaredArgs.find(kernelName);
        string const variant = (it == declaredArgs.end()) ? "" : distinguishingArgs(extraArgs, it->second);

        // -v 10 skips everything but the important kernels (see isImportantKernel); -v 11 dumps them all.
        if (verbose == 10 && !isImportantKernel(kernelName, extraArgs)) {
          saved = true;   // assembly was found -- just not reported -- so this is not "no assembly at all"
          break;
        }

        string const base = variant.empty() ? kernelName : kernelName + '_' + fileSuffix(variant);
        string outName = base + ".s";
        for (int n = 2; !asmDumpNames.insert(outName).second; ++n) { outName = base + '_' + to_string(n) + ".s"; }

        string const vgprs = (st.vgprs < 0 || st.vgprs == st.vgprsAllocated) ? to_string(st.vgprsAllocated) + " vgprs"
                                          : to_string(st.vgprs) + " vgprs (" + to_string(st.vgprsAllocated) + " allocated)";
        string const waves = to_string(st.occupancy) + (maxWaves ? "/" + to_string(maxWaves) : "") + " waves/SIMD";

        // The compiled kernel's actual workgroup size (threads), from a throwaway kernel handle -- the same call
        // Kernel.cpp makes on the real one it loads afterwards. -1 when unavailable (e.g. the query throws).
        int groupSize = -1;
        try {
          if (KernelHolder const probe{loadKernel(program.get(), kernelName.c_str())}) {
            groupSize = getWorkGroupSize(probe.get(), deviceId, kernelName.c_str());
          }
        } catch (const std::exception&) {}
        string const threads = groupSize > 0 ? to_string(groupSize) + " threads" : "? threads";

        // Is this kernel's LDS use, rather than its VGPR use, the tighter occupancy constraint? A workgroup's LDS is
        // allocated once and shared by every wavefront in it, and by every workgroup resident on the same CU -- so the
        // LDS-derived ceiling is "how many whole workgroups' worth of LDS fit in the CU's budget", converted to waves
        // and averaged across that CU's SIMDs, not a per-SIMD quantity like the VGPR occupancy the compiler reports.
        string ldsNote;
        if (simdPerCU > 0 && wavefrontWidth > 0 && ldsPerCU > 0 && st.ldsBytes > 0 && st.occupancy > 0 && groupSize > 0) {
          int const wavesPerWG = (groupSize + wavefrontWidth - 1) / wavefrontWidth;
          long const wgPerCU = long(ldsPerCU) / st.ldsBytes;
          double const wavesPerSimdLDS = double(wgPerCU * wavesPerWG) / simdPerCU;
          if (wavesPerSimdLDS < st.occupancy) {
            char buf[64];
            snprintf(buf, sizeof(buf), ", LDS-limited to %.1f waves/SIMD", wavesPerSimdLDS);
            ldsNote = buf;
          }
        }

        log("%s%s%s: %s, %ld sgprs, %s, %ld bytes lds, %ld bytes scratch, occupancy %s%s%s -> %s\n",
            kernelName.c_str(), variant.empty() ? "" : " ", variant.c_str(), vgprs.c_str(), st.sgprs, threads.c_str(),
            st.ldsBytes, st.scratchBytes, waves.c_str(), st.scratchBytes > 0 ? " (SPILLING)" : "", ldsNote.c_str(),
            (fs::path(KERNEL_DUMP_DIR) / outName).string().c_str());
        { error_code ec; fs::create_directories(KERNEL_DUMP_DIR, ec); }
        { ofstream out(fs::path(KERNEL_DUMP_DIR) / outName, ios::binary); out << asmText; }
        saved = true;
        break;
      }
      if (program && !saved && !asmMissingNoted) {
        asmMissingNoted = true;
        log("-v 10: the OpenCL compiler left no assembly for %s (nor, likely, for the other kernels)\n", kernelName.c_str());
      }
    }
    // The .s is copied out (with -v 10); the other files (.cl, .i, .so, .bc) are of no use.
    removeFiles(temps);
    return program;
  }
#endif
  return build(fileName, extraArgs);
}

static string to_hex(u64 d) {
  char buf[64];
  snprintf(buf, sizeof(buf), "%016" PRIx64, d);
  return buf;
}

#ifdef CUDA_BACKEND
// The register limit options from Gpu::numRegisters (--maxrregcount=N, --minblocks=K, --smemspill) are not compiler options on
// CUDA: they are applied to the compiled PTX when the kernel is loaded (cudaSetKernelRegLimit).  Returns args without them.
static string takeRegLimit(const string& args, int& maxRegs, int& minBlocks, bool& smemSpill) {
  maxRegs = minBlocks = 0;
  smemSpill = false;
  string rest;
  istringstream iss{args};
  for (string tok; iss >> tok; ) {
    if (tok.starts_with("--maxrregcount=")) { maxRegs = atoi(tok.c_str() + 15); continue; }
    if (tok.starts_with("--minblocks=")) { minBlocks = atoi(tok.c_str() + 12); continue; }
    if (tok == "--smemspill") { smemSpill = true; continue; }
    rest += tok + ' ';
  }
  return rest;
}
#endif

// The tuners build a Gpu for every FFT and setting they time, and most of the kernels of one are the same as an earlier one's:  a
// setting changes a few kernels, although all are compiled with it.  So while tuning, the binaries of this process's compiles are kept
// in memory and loaded from there, each under two keys:  what the compiler saw (see KernelSources), and the options that the kernel uses
// (sharedKey).  The first finds more by far (in replays of the compiles of a -tune, 40% fewer were left than with the second alone).  The
// second still finds a few that the first can't, where an option is named in the source but makes no difference to the kernel.
// Bounded:  past the limit new binaries are simply not kept.  A kernel that another thread is compiling (-tune workers=N builds the same
// Gpu N times) is waited for, not compiled again.
namespace {

class MemCache {
  static constexpr size_t LIMIT = size_t(1) << 30;
  std::mutex mut;
  std::condition_variable compiled;
  std::map<u64, std::shared_ptr<const string>> binaries;
  std::set<u64> compiling;
  size_t bytes = 0;

public:
  // The right to compile a kernel;  the other threads that want it wait until this is gone
  class Claim {
    MemCache* cache = nullptr;
    u64 key = 0;
  public:
    Claim() = default;
    Claim(MemCache* cache, u64 key) : cache{cache}, key{key} {}
    Claim(Claim&& o) noexcept : cache{std::exchange(o.cache, nullptr)}, key{o.key} {}
    Claim& operator=(Claim&& o) noexcept { std::swap(cache, o.cache); std::swap(key, o.key); return *this; }
    ~Claim() {
      if (!cache) { return; }
      { std::lock_guard const lock{cache->mut}; cache->compiling.erase(key); }
      cache->compiled.notify_all();
    }
  };

  // The binary under either key, or a claim to compile it.  A waiter holds one of KernelCompiler::load's slots, but so does the one it
  // waits for.
  pair<std::shared_ptr<const string>, Claim> find(u64 key, u64 key2) {
    std::unique_lock lock{mut};
    compiled.wait(lock, [&] { return !compiling.contains(key); });
    for (u64 const k : {key, key2}) {
      if (auto it = binaries.find(k); it != binaries.end()) {
        auto const binary = it->second;
        for (u64 const other : {key, key2}) { binaries.try_emplace(other, binary); }
        return {binary, Claim{}};
      }
    }
    compiling.insert(key);
    return {nullptr, Claim{this, key}};
  }

  void add(u64 key, u64 key2, string&& binary) {
    std::lock_guard const lock{mut};
    if (binary.empty() || bytes + binary.size() > LIMIT) { return; }
    bytes += binary.size();
    auto const kept = std::make_shared<const string>(std::move(binary));
    for (u64 const k : {key, key2}) { binaries.try_emplace(k, kept); }
  }
};

MemCache memCache;

}

// Which kernels use an option, by group.  Only the options and kernels listed here share binaries:  every kernel depends on an option that
// is not in the table, and a kernel in no group (transposeIn, isEqual ...) on all the options.  So a new option costs compiles until it is
// added, but an option listed with too few groups lets -tune time the wrong kernel:  when the .cl code starts to use one in another
// kernel, add that group.
enum KernelGroup : u32 { CARRY_FUSED = 1, WIDTH_FFT = 2, MIDDLE_FFT = 4, HEIGHT_FFT = 8, CARRIES = 16 };

static u32 kernelGroup(string_view kernelName) {
  auto const startsWith = [&](std::initializer_list<const char*> names) { return std::ranges::any_of(names, [&](const char* n) { return kernelName.starts_with(n); }); };
  if (kernelName == "carryFused") { return CARRY_FUSED; }
  if (kernelName == "carry" || kernelName == "carryB" || kernelName == "carryNorm") { return CARRIES; }
  if (kernelName == "fftP" || startsWith({"fftW"})) { return WIDTH_FFT; }
  if (startsWith({"fftMiddleIn", "fftMiddleOut"})) { return MIDDLE_FFT; }
  if (startsWith({"fftHin", "tailSquare", "tailMul"})) { return HEIGHT_FFT; }
  return 0;
}

static u32 groupsUsing(string_view option) {
  constexpr u32 W = CARRY_FUSED | WIDTH_FFT, M = MIDDLE_FFT, H = HEIGHT_FFT, C = CARRY_FUSED | CARRIES, ALL = ~0u;
  static const std::map<string_view, u32> table = {
    {"MULTI_Q", 0},                 // only the host reads it
    {"MAXBPW", 0},                  // carryFused does, but the variants of a shape differ by too little to change its code (see carryStepSignedSloppy)
    {"WMUL", CARRY_FUSED},
    {"NTT_WEIGHT_TABLE", W | C},
    {"CARRY64", C}, {"MUL3_CARRY64", C}, {"CARRY96", C}, {"MUL3_CARRY96", C}, {"CARRY_SUB_X", C},
    {"INPLACE", W | M | H}, {"TILE64", W | M | H}, {"TILE32", W | M | H},
    {"ZEROHACK_W", W}, {"UNROLL_W", W}, {"LDSPAD_W", W}, {"LDSSWIZ_W", W}, {"HOIST_W", W},
    {"ZEROHACK_H", H}, {"UNROLL_H", H}, {"LDSPAD_H", H}, {"LDSSWIZ_H", H}, {"HOIST_H", H},
    {"TAIL_KERNELS", H}, {"TAIL_TRIGS", H}, {"TAIL_TRIGS31", H}, {"TAIL_TRIGS32", H}, {"TAIL_TRIGS61", H},
    {"TABMUL_CHAIN", 0}, {"TABMUL_CHAIN31", W | H}, {"TABMUL_CHAIN61", W | H},
    {"MIDDLE_IN_LDS_TRANSPOSE", M}, {"MIDDLE_OUT_LDS_TRANSPOSE", M}, {"MIDDLE_CHAIN31", M}, {"MIDDLE_CHAIN61", M},
  };
  auto const it = table.find(option);
  return it == table.end() ? ALL : it->second;
}

// The second key of a kernel's binary in memCache:  the kernel and the options it uses.  (The sources and the device are the same all through a tune.)
u64 KernelCompiler::sharedKey(const string& fileName, const string& kernelName, const string& args) const {
  string const all = baseArgs + ' ' + args + ' ';
  u32 const group = kernelGroup(kernelName);
  if (!group) { return SHA3::hash(fileName, kernelName, all)[0]; }
  // The types of the kernel's data (Gpu::kernelDefines):  each size has a tile of its own
  auto const has = [&](const char* type) { return all.find("-D"s + type + "=1 ") != string::npos; };
  bool const data64 = has("FFT_FP64") || has("NTT_GF61"), data32 = has("FFT_FP32") || has("NTT_GF31");
  string used;
  istringstream in(all);
  for (string word; in >> word;) {
    if (word.starts_with("-D")) {
      string const option = word.substr(2, word.find('=') - 2);
      if (!(groupsUsing(option) & group) || (option == "TILE64" && !data64) || (option == "TILE32" && !data32)) { continue; }
      if (option == "FFT_VARIANT") {
        // Each digit is for one of the three FFTs.  A middle variant that makes the FFT Good-Thomas comes with the PFA options.
        u32 const v = u32(atoi(word.c_str() + word.find('=') + 1));
        word = "-DFFT_VARIANT=" + (group & (CARRY_FUSED | WIDTH_FFT) ? 'W' + to_string(variant_W(v)) : group & MIDDLE_FFT ? 'M' + to_string(variant_M(v)) :
                                   group & HEIGHT_FFT ? 'H' + to_string(variant_H(v)) : "");
      }
    }
    used += word + ' ';
  }
  return SHA3::hash(fileName, kernelName, used)[0];
}

KernelHolder KernelCompiler::loadAux(const string& fileName, const string& kernelName, const string& args) const {
  Timer const timer;
  bool fromCache = true;

  // The arguments the kernel is compiled (and cached) with
  string compileArgs = args;
#ifdef CUDA_BACKEND
  int maxRegs = 0, minBlocks = 0;
  bool smemSpill = false;
  compileArgs = takeRegLimit(args, maxRegs, minBlocks, smemSpill);
#endif

  Program program;
  string cacheFile;
  auto const own = ownHash.find(fileName);
  u64 const key = own == ownHash.end() ? SHA3::hash(contextHash, fileName, kernelName, compileArgs)[0]
                                       : SHA3::hash(contextHash, own->second, fileName, kernelName, compileArgs)[0];

  if (useCache) {
    string const f = kernelName + '-' + to_hex(key);
    cacheFile = cacheDir + '/' + f;
    program = loadBinary(context, deviceId, cacheFile);
  }

  u64 memKey = key, memKey2 = key;
  MemCache::Claim claim;
  if (!program && useMemCache) {
    memKey = memKey2 = sharedKey(fileName, kernelName, compileArgs);
    if (sources) {
      if (auto const seen = sources->hash(fileName, baseArgs + ' ' + compileArgs)) { memKey = SHA3::hash(hwHash, (*seen)[0], (*seen)[1], fileName, kernelName)[0]; }
    }
    std::shared_ptr<const string> binary;
    tie(binary, claim) = memCache.find(memKey, memKey2);
    if (binary) {
      program = loadBinaryBytes(context, deviceId, *binary, kernelName);
      // Not saved for -cache, should it be new there:  what production loads was always compiled with its own options
    }
  }

  if (!program) {
    fromCache = false;
    program = compile(fileName, kernelName, compileArgs);
  } else if (asmDump && !asmCacheNoted) {
    asmCacheNoted = true;
    log("-v 10: %s and possibly more kernels come from the cache '%s' and so have no assembly; "
        "run with an empty cache, or without -cache, to see them\n", kernelName.c_str(), cacheDir.c_str());
  }

  if (!program) {
    log("Can't compile %s\n", fileName.c_str());
    throw "Can't compile " + fileName;
  }

  // Cache the program before any register limit is applied to it
  if (!fromCache && useCache) {
    if (verbose) { log("saving binary to '%s'\n", cacheFile.c_str()); }
    saveBinary(program.get(), cacheFile);
  }

  if (!fromCache && useMemCache) {
    memCache.add(memKey, memKey2, getBinary(program.get()));
    claim = {};      // the threads that wait for this kernel can load it
  }

#ifdef CUDA_BACKEND
  if ((maxRegs > 0 || minBlocks > 0) && !cudaSetKernelRegLimit(program.get(), kernelName.c_str(), maxRegs, minBlocks, smemSpill)) {
    log("Can't apply the register limit (maxrregcount %d, minblocks %d) to %s\n", maxRegs, minBlocks, kernelName.c_str());
    throw "Can't apply register limit to " + kernelName;
  }
#endif

  KernelHolder ret{loadKernel(program.get(), kernelName.c_str())};
  if (!ret) {
    log("Can't find %s in %s\n", kernelName.c_str(), fileName.c_str());
    throw "Can't find "s + kernelName + " in " + fileName;
  }

  if (!fromCache) {
    // At -v 10, keep this line as filtered as the assembly/PTX dump itself -- otherwise every
    // uninteresting kernel still gets logged even though it never gets a dump (see isImportantKernel).
    if (verbose && (verbose != 10 || isImportantKernel(kernelName, args))) {
      log("Loaded %s %s: %.0fms\n", kernelName.c_str(), args.c_str(), timer.at() * 1000);
    }
  }

  return ret;
}

void KernelCompiler::declare(const string& kernelName, const string& args) { declaredArgs[kernelName].push_back(args); }

std::future<KernelHolder> KernelCompiler::load(const string& fileName, const string& kernelName, const string& args) const {
#if defined(CUDA_BACKEND) || defined(METAL_BACKEND)
  // NVRTC compiles independently per thread, so the ~36 kernels of a Gpu
  // compile in parallel — bounded to the core count and to eight: each
  // NVRTC instance holds a few hundred MB while it runs, so 36 at once, or
  // one per thread of a 32-thread machine, would take gigabytes of host
  // memory for a speedup that eight threads over 36 kernels already give
  // most of. The CUDA shim makes the context current per thread and guards
  // its shared module counts. The thread logs through this worker's log
  // file and context (LogLink): the log is thread-local, and a fresh thread
  // would otherwise print its "Loaded" lines to stdout alone, unprefixed.
  static std::counting_semaphore<8> slots{std::max(1u, std::min(8u, std::thread::hardware_concurrency()))};
  LogLink const link = logLink();
  return async(std::launch::async, [this, fileName, kernelName, args, link] {
    slots.acquire();
    struct Release { std::counting_semaphore<8>& s; ~Release() { s.release(); } } release{slots};
    LogLinkScope const logScope{link};
    return loadAux(fileName, kernelName, args);
  });
#else
  // Serial: the ROCm compiler serializes parallel builds anyway (no benefit
  // measured), and the OpenCL runtime's thread-safety for concurrent
  // clCompileProgram varies by vendor.
  std::promise<KernelHolder> promise;
  promise.set_value(loadAux(fileName, kernelName, args));
  return promise.get_future();
#endif
}
