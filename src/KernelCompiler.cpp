#include "KernelCompiler.h"
#include "Context.h"
#include "Sha3Hash.h"
#include "log.h"
#include "timeutil.h"
#include "Args.h"
#include "Signal.h"

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <semaphore>
#include <thread>
#include <algorithm>
#include <utility>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <shared_mutex>
#include <span>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

#ifdef __linux__
#include <sched.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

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

#ifndef CUDA_BACKEND
namespace {

struct ProbeKey {
  cl_device_id device;
  string clStd;
  string opt;
};

struct ProbeKeyView {
  cl_device_id device;
  string_view clStd;
  string_view opt;
};

struct ProbeKeyHash {
  using is_transparent = void;

  static size_t combine(cl_device_id d, string_view a, string_view b) noexcept {
    size_t h = std::hash<cl_device_id>{}(d);
    h ^= std::hash<string_view>{}(a) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<string_view>{}(b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }

  size_t operator()(const ProbeKey& k) const noexcept { return combine(k.device, k.clStd, k.opt); }
  size_t operator()(const ProbeKeyView& k) const noexcept { return combine(k.device, k.clStd, k.opt); }
};

struct ProbeKeyEq {
  using is_transparent = void;

  bool operator()(const ProbeKey& a, const ProbeKey& b) const noexcept {
    return a.device == b.device && a.clStd == b.clStd && a.opt == b.opt;
  }
  bool operator()(const ProbeKey& a, const ProbeKeyView& b) const noexcept {
    return a.device == b.device && a.clStd == b.clStd && a.opt == b.opt;
  }
  bool operator()(const ProbeKeyView& a, const ProbeKey& b) const noexcept {
    return a.device == b.device && a.clStd == b.clStd && a.opt == b.opt;
  }
  bool operator()(const ProbeKeyView& a, const ProbeKeyView& b) const noexcept {
    return a.device == b.device && a.clStd == b.clStd && a.opt == b.opt;
  }
};

constexpr bool isAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

constexpr bool hasOption(string_view opts, string_view flag) noexcept {
  size_t pos = 0;
  while ((pos = opts.find(flag, pos)) != string_view::npos) {
    bool const leftOk  = (pos == 0) || isAsciiSpace(opts[pos - 1]);
    size_t const end   = pos + flag.size();
    bool const rightOk = (end == opts.size()) || isAsciiSpace(opts[end]);
    if (leftOk && rightOk) { return true; }
    pos = end;
  }
  return false;
}

} // namespace

// Does the device's compiler accept this -cl-std? Cached per (deviceId, clStd) with zero allocations on hit.
static bool acceptsClStd(cl_context context, cl_device_id deviceId, string_view clStd) {
  static std::shared_mutex m;
  static std::unordered_map<ProbeKey, bool, ProbeKeyHash, ProbeKeyEq> cache;
  ProbeKeyView const lookup{deviceId, clStd, {}};
  {
    std::shared_lock lock{m};
    if (auto it = cache.find(lookup); it != cache.end()) [[likely]] { return it->second; }
  }

  bool ok = false;
  if (Program probe = loadSource(context, "kernel void probe() {}\n")) {
    string opts;
    opts.reserve(8 + clStd.size());
    opts.append("-cl-std=");
    opts.append(clStd);
    ok = clCompileProgram(probe.get(), 1, &deviceId, opts.c_str(), 0, nullptr, nullptr, nullptr, nullptr) == CL_SUCCESS;
  }

  std::unique_lock lock{m};
  cache.emplace(ProbeKey{deviceId, string(clStd), {}}, ok);
  return ok;
}

#ifndef METAL_BACKEND
// Probes whether clCompileProgram accepts `opt` alongside `-cl-std=<clStd>` without compiler warnings.
// Cached per (deviceId, clStd, opt) with zero allocations on subsequent -tune constructions.
static bool acceptsCompileOption(cl_context context, cl_device_id deviceId, string_view clStd, string_view opt) {
  static std::shared_mutex m;
  static std::unordered_map<ProbeKey, bool, ProbeKeyHash, ProbeKeyEq> cache;
  ProbeKeyView const lookup{deviceId, clStd, opt};
  {
    std::shared_lock lock{m};
    if (auto it = cache.find(lookup); it != cache.end()) [[likely]] { return it->second; }
  }

  static constexpr std::array<string_view, 3> kRejectTokens = {"unknown", "unrecognized", "ignored"};
  bool ok = false;
  if (Program probe = loadSource(context, "kernel void probe(global int* p) { p[get_global_id(0)] = 1; }\n")) {
    string opts;
    opts.reserve(9 + clStd.size() + opt.size());
    opts.append("-cl-std=");
    opts.append(clStd);
    opts.push_back(' ');
    opts.append(opt);
    if (clCompileProgram(probe.get(), 1, &deviceId, opts.c_str(), 0, nullptr, nullptr, nullptr, nullptr) == CL_SUCCESS) {
      string const mes = getBuildLog(probe.get(), deviceId);
      ok = !std::ranges::any_of(kRejectTokens, [&](string_view tok) { return mes.find(tok) != string::npos; });
    }
  }

  std::unique_lock lock{m};
  cache.emplace(ProbeKey{deviceId, string(clStd), string(opt)}, ok);
  return ok;
}
#endif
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
#ifdef CUDA_BACKEND
  return false;
#else
  for (const char* var : {"AMD_OCL_BUILD_OPTIONS_APPEND", "AMD_OCL_LINK_OPTIONS_APPEND"}) {
    const char* const val = getenv(var);
    if (val && strstr(val, "save-temps")) { return true; }
  }
  return false;
#endif
}

// Where -v 10 saves each kernel's assembly (AMD) or PTX (CUDA), rather than in the working directory
static const char KERNEL_DUMP_DIR[] = "kernel-dump";

struct TransparentStringHash {
  using is_transparent = void;
  size_t operator()(string_view s) const noexcept { return std::hash<string_view>{}(s); }
};

struct TransparentStringEq {
  using is_transparent = void;
  bool operator()(string_view a, string_view b) const noexcept { return a == b; }
};

// The MULTIPLY_DELTA blocks of a PRP kernel file (each from a line "#if MULTIPLY_DELTA" to the next "#endif", no other directive
// inside) are compiled only into P-1 kernels (pm1tailmul.cl defines MULTIPLY_DELTA).  Non-delta lines stream straight into SHA3
// without copying the file; `removed` collects the delta blocks for the pm1 kernels' keys.
static void hashWithoutDeltaBlocks(SHA3& hasher, string_view src, string_view fileName, string& removed) {
  if (src.find("MULTIPLY_DELTA") == string_view::npos) {
    hasher.update(src);
    return;
  }
  bool inBlock = false;
  for (size_t pos = 0; pos < src.size();) {
    size_t const nl = src.find('\n', pos);
    size_t const end = nl == string_view::npos ? src.size() : nl + 1;
    string_view const line = src.substr(pos, end - pos);
    size_t const first = line.find_first_not_of(" \t");
    bool const directive = first != string_view::npos && line[first] == '#';
    bool const opens = !inBlock && directive && line.substr(first).starts_with("#if MULTIPLY_DELTA");
    if (inBlock && directive && !line.substr(first).starts_with("#endif")) [[unlikely]] {
      throw std::runtime_error(string(fileName) + ": a MULTIPLY_DELTA block may not contain another directive: " + string(line));
    }
    if (opens || inBlock) {
      removed.append(line);
    } else {
      hasher.update(line);
    }
    if (opens) { inBlock = true; } else if (inBlock && directive) { inBlock = false; }
    pos = end;
  }
  if (inBlock) [[unlikely]] {
    throw std::runtime_error(string(fileName) + ": unterminated MULTIPLY_DELTA block");
  }
}

struct BundleInfo {
  vector<const char*> names;
  vector<const char*> files;
  array<u64, 4> sourceHash{};
  std::unordered_map<string, u64, TransparentStringHash, TransparentStringEq> ownHash;
};

static BundleInfo buildBundleInfo(bool gcdBundle) {
  BundleInfo info;
  const auto& mainNames = getClFileNames();
  const auto& mainFiles = getClFiles();
  assert(mainNames.size() == mainFiles.size() && !mainNames.empty());

  if (gcdBundle) {
    const auto& gcdNames = getGcdClFileNames();
    const auto& gcdFiles = getGcdClFiles();
    assert(gcdNames.size() == gcdFiles.size());
#ifdef CUDA_BACKEND
    // The GCD bundle starts with the main bundle's first file (opencl_compat.cuh) on CUDA only.
    info.names.reserve(1 + gcdNames.size());
    info.files.reserve(1 + gcdFiles.size());
    info.names.push_back(mainNames[0]);
    info.files.push_back(mainFiles[0]);
#else
    info.names.reserve(gcdNames.size());
    info.files.reserve(gcdFiles.size());
#endif
    info.names.insert(info.names.end(), gcdNames.begin(), gcdNames.end());
    info.files.insert(info.files.end(), gcdFiles.begin(), gcdFiles.end());
  } else {
#ifdef CUDA_BACKEND
    info.names = mainNames;
    info.files = mainFiles;
#else
    // Skip first file (opencl_compat.cuh) on OpenCL and Metal builds.
    info.names.assign(mainNames.begin() + 1, mainNames.end());
    info.files.assign(mainFiles.begin() + 1, mainFiles.end());
#endif
  }

  SHA3 hasher;
  string deltaBlocks;
  size_t const n = info.names.size();
  for (size_t i = 0; i < n; ++i) {
    string_view const name{info.names[i]};
    string_view const src{info.files[i]};

    // Keep pm1*.cl out of the shared bundle hash so P-1 edits do not invalidate cached PRP kernels.
    if (name.starts_with("pm1")) {
      info.ownHash.emplace(string(name), SHA3::hash(src)[0]);
      continue;
    }
    hasher.update(name);
    hashWithoutDeltaBlocks(hasher, src, name, deltaBlocks);
  }
  if (!deltaBlocks.empty()) {
    for (auto& [name, h] : info.ownHash) {
      h = SHA3::hash(h, deltaBlocks)[0];
    }
  }
  info.sourceHash = std::move(hasher).finish();
  return info;
}

static const BundleInfo& getBundleInfo(bool gcdBundle) {
  if (gcdBundle) {
    static const BundleInfo gcdInfo = buildBundleInfo(true);
    return gcdInfo;
  }
  static const BundleInfo mainInfo = buildBundleInfo(false);
  return mainInfo;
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
  gcdBundle{gcdBundle},
  deviceId{context->deviceId()}
{
  // Every GPU driver we run on accepts -cl-std=CL2.0.  Some OpenCL 3.0 implementations (POCL; likely Mesa rusticl)
  // offer no OpenCL C 2.0 at all and reject the option, but do offer OpenCL C 3.0, whose optional features cover what
  // the kernels use from 2.0 (generic address space, memory-order atomics).  Probe once and fall back.
  string_view clStd = "CL2.0";
  string extraSafeFlags;
#ifndef CUDA_BACKEND
  if (saveTemps && !getenv("PRPLL_ASM_REEXEC")) {
    static bool noted = false;
    if (!noted) {
      noted = true;
      log("AMD_OCL_BUILD_OPTIONS_APPEND / AMD_OCL_LINK_OPTIONS_APPEND ask the OpenCL runtime for -save-temps files: they are deleted "
          "after each compile\n");
    }
  }
  // The probe compiles leave -save-temps files too; drop them.
  DirSnapshot const before = saveTemps ? snapshotDir() : DirSnapshot{};
  if (!acceptsClStd(context->get(), deviceId, "CL2.0") && acceptsClStd(context->get(), deviceId, "CL3.0")) {
    clStd = "CL3.0";
    log("OpenCL C 2.0 is not available on this device; compiling the kernels as OpenCL C 3.0\n");
  }
#ifndef METAL_BACKEND
  // -cl-uniform-work-group-size removes OpenCL 2.0+ non-uniform work-group prologue checks;
  // -cl-no-signed-zeros is safe for IBDWT (preserves rint/fma rounding).
  // Kept strictly in baseArgs (clCompileProgram) and never linkArgs (POCL rejects compile-only flags on link).
  static constexpr std::array<string_view, 2> kSafeFlags = {
    "-cl-uniform-work-group-size",
    "-cl-no-signed-zeros",
  };
  for (string_view const flag : kSafeFlags) {
    if (!hasOption(clArgs, flag) && acceptsCompileOption(context->get(), deviceId, clStd, flag)) {
      extraSafeFlags.push_back(' ');
      extraSafeFlags.append(flag);
    }
  }
#endif
  if (saveTemps) { removeFiles(newCompilerTemps(before)); }
  if (isAmdGpu(deviceId)) {
    maxWaves = maxWavesPerSimd(getDeviceName(deviceId));
    simdPerCU = int(getAmdSimdPerComputeUnit(deviceId));
    wavefrontWidth = int(getAmdWavefrontWidth(deviceId));
    ldsPerCU = getLocalMemSize(deviceId);   // AMD: a workgroup can use up to the whole CU's LDS budget
  }
#endif
  static constexpr string_view kBasePrefix = "-cl-finite-math-only -cl-std=";
  baseArgs.reserve(kBasePrefix.size() + clStd.size() + extraSafeFlags.size() + 1 + clArgs.size());
  baseArgs.append(kBasePrefix);
  baseArgs.append(clStd);
  baseArgs.append(extraSafeFlags);
  baseArgs.push_back(' ');
  baseArgs.append(clArgs);

  // Mesa rusticl translates the kernels to SPIR-V without optimizing 128-bit integer arithmetic away, cannot handle it, and aborts
  // the whole process ("InvalidBitWidth: Invalid bit width in input: 128").  NO_INT128 tells base.cl/math.cl to avoid their 128-bit
  // types.  (In OpenCL C long long is 128 bits:  hence no ll/ull literals in the kernels or in the host's -D values, which give
  // 64-bit literals a bare u suffix, and a cast where an overload or a shift needs 64 bits.)
  // Rusticl is detected, other drivers with the same limitation can be handled with -use NO_INT128=1
  bool const askedNoInt128 = clArgs.find("-DNO_INT128=1") != string::npos;
  if (!askedNoInt128 && isRusticl(deviceId)) { baseArgs += " -DNO_INT128=1"; }

  string const hw = getDriverVersion(deviceId) + ':' + getDeviceName(deviceId);
  if (args.verbose) { log("OpenCL: %s, args %s\n", hw.c_str(), baseArgs.c_str()); }

  const BundleInfo& bundle = getBundleInfo(gcdBundle);
  SHA3 hasher;
  hasher.update(hw);
  hasher.update(baseArgs);
  // Explicit dynamic-extent span matches Hash::update(std::span<T>) in Hash.h.
  hasher.update(std::span<const u64>{bundle.sourceHash});
  contextHash = std::move(hasher).finish()[0];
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

static void checkStopRequested() {
  if (Signal::stopRequested()) [[unlikely]] {
    throw "stop requested";
  }
}

void KernelCompiler::ensureSourcesLoaded() const {
  std::call_once(clSourcesOnce, [this] {
    const BundleInfo& bundle = getBundleInfo(gcdBundle);
    vector<Program> loaded;
    loaded.reserve(bundle.files.size());
    for (const char* src : bundle.files) {
      loaded.push_back(loadSource(context, src));
    }
    clSources = std::move(loaded);
  });
}

Program KernelCompiler::build(const string& fileName, const string& extraArgs) const {
  checkStopRequested();
  ensureSourcesLoaded();
  const BundleInfo& bundle = getBundleInfo(gcdBundle);

  string includeSrc;
  includeSrc.reserve(11 + fileName.size());
  includeSrc.append("#include \"");
  includeSrc.append(fileName);
  includeSrc.append("\"\n");
  Program p1 = loadSource(context, includeSrc);
  assert(p1);

  string args;
  args.reserve(baseArgs.size() + 1 + extraArgs.size());
  args.append(baseArgs);
  args.push_back(' ');
  args.append(extraArgs);

  // buildBundleInfo() already includes opencl_compat.cuh only on CUDA_BACKEND.
  int err = clCompileProgram(p1.get(), 1, &deviceId, args.c_str(),
                             u32(clSources.size()), reinterpret_cast<const cl_program*>(clSources.data()),
                             bundle.names.data(), nullptr, nullptr);
  if (string const mes = getBuildLog(p1.get(), deviceId); !mes.empty()) { log("%s\n", mes.c_str()); }
  if (err != CL_SUCCESS) {
    log("Compiling '%s' error %s (args %s)\n", fileName.c_str(), errMes(err).c_str(), args.c_str());
    return {};
  }

  checkStopRequested();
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

static constexpr std::array<char, 16> toHexArray(u64 d) noexcept {
  constexpr std::array<char, 16> kHex = {
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
  };
  std::array<char, 16> out{};
  for (int i = 15; i >= 0; --i) {
    out[static_cast<size_t>(i)] = kHex[d & 0xfu];
    d >>= 4;
  }
  return out;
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

// `key` is already the first 64 bits of a SHA3-256 digest, so an identity hash avoids redundant mixing.
struct IdentityU64Hash {
  size_t operator()(u64 k) const noexcept { return static_cast<size_t>(k); }
};

// The tuners build a Gpu for every FFT and setting they time, and many of those compile kernels with exactly the same source and
// defines as an earlier one (in a -tune config phase about 30% of the compiles).  So while tuning, the binaries of this process's
// compiles are kept in memory, under the same key as the -cache files, and loaded from there.  Bounded: past the limit new binaries
// are simply not kept.
static std::shared_mutex memCacheMutex;
static std::unordered_map<u64, std::shared_ptr<const string>, IdentityU64Hash> memCache;
static size_t memCacheBytes = 0;
static constexpr size_t MEM_CACHE_LIMIT = size_t(1) << 30;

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
  const BundleInfo& bundle = getBundleInfo(gcdBundle);
  auto const own = bundle.ownHash.find(fileName);
  u64 const key = own == bundle.ownHash.end() ? SHA3::hash(contextHash, fileName, kernelName, compileArgs)[0]
                                              : SHA3::hash(contextHash, own->second, fileName, kernelName, compileArgs)[0];

  auto storeMemCache = [&](string&& bytes) {
    if (bytes.empty()) [[unlikely]] { return; }
    size_t const sz = bytes.size();
    std::unique_lock lock{memCacheMutex};
    if (!memCache.contains(key) && memCacheBytes + sz <= MEM_CACHE_LIMIT) {
      if (memCache.emplace(key, std::make_shared<const string>(std::move(bytes))).second) {
        memCacheBytes += sz;
      }
    }
  };

  // Check in-memory cache first under a shared (reader) lock with zero binary copying.
  if (useMemCache) {
    std::shared_ptr<const string> cachedBytes;
    {
      std::shared_lock lock{memCacheMutex};
      if (auto it = memCache.find(key); it != memCache.end()) { cachedBytes = it->second; }
    }
    if (cachedBytes && !cachedBytes->empty()) {
      program = loadBinaryBytes(context, deviceId, *cachedBytes, kernelName);
    }
  }

  if (!program && useCache) {
    auto const hexKey = toHexArray(key);
    cacheFile.reserve(cacheDir.size() + 1 + kernelName.size() + 1 + hexKey.size());
    cacheFile.append(cacheDir);
    cacheFile.push_back('/');
    cacheFile.append(kernelName);
    cacheFile.push_back('-');
    cacheFile.append(hexKey.data(), hexKey.size());

    string diskBytes;
    program = loadBinary(context, deviceId, cacheFile, useMemCache ? &diskBytes : nullptr);
    if (program && useMemCache) {
      storeMemCache(std::move(diskBytes));
    }
  }

  if (!program) {
    checkStopRequested();
    fromCache = false;
    program = compile(fileName, kernelName, compileArgs);
  } else if (asmDump && !asmCacheNoted) {
    asmCacheNoted = true;
    log("-v 10: %s and possibly more kernels come from the cache '%s' and so have no assembly; "
        "run with an empty cache, or without -cache, to see them\n", kernelName.c_str(), cacheDir.c_str());
  }

  if (!program) [[unlikely]] {
    checkStopRequested();
    log("Can't compile %s\n", fileName.c_str());
    throw "Can't compile " + fileName;
  }

  // Cache the program before any register limit is applied to it (fetch binary once for both disk and RAM caches).
  if (!fromCache && (useCache || useMemCache)) {
    string bytes = getBinary(program.get());
    if (!bytes.empty()) [[likely]] {
      if (useCache) {
        if (verbose) { log("saving binary to '%s'\n", cacheFile.c_str()); }
        saveBinaryBytes(bytes, cacheFile);
      }
      if (useMemCache) {
        storeMemCache(std::move(bytes));
      }
    }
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

namespace {
  constexpr unsigned DEFAULT_MAX_COMPILE_SLOTS = 8;
  constexpr unsigned MAX_COMPILE_SLOTS = 32; // max 32 slots to avoid overwhelming the system
  
  unsigned gRequestedCompileSlots = 1;  // 0 = auto; default 1 = disabled (serial), set by KernelCompiler::setParallel() before first load()
  
  #ifdef __linux__
  bool hasExactToken(std::string_view list, std::string_view target, char sep) {
    while (!list.empty()) {
      size_t const pos = list.find(sep);
      std::string_view const tok = (pos == std::string_view::npos) ? list : list.substr(0, pos);
      if (tok == target) { return true; }
      if (pos == std::string_view::npos) { break; }
      list.remove_prefix(pos + 1);
    }
    return false;
  }
  
  std::filesystem::path joinCgroupSubpath(const std::filesystem::path& root, std::string_view rel) {
    while (rel.starts_with('/')) { rel.remove_prefix(1); }
    return rel.empty() ? root : (root / rel).lexically_normal();
  }
  
  unsigned readCgroupV2Limit() {
    namespace fs = std::filesystem;
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    std::string relPath;
    while (std::getline(cg, line)) {
      if (line.starts_with("0::")) {
        relPath = line.substr(3);
        break;
      }
    }
  
    fs::path const root("/sys/fs/cgroup");
    fs::path const start = joinCgroupSubpath(root, relPath);
    unsigned limit = std::numeric_limits<unsigned>::max();
  
    // Walk from the leaf cgroup up to /sys/fs/cgroup so parent-slice quotas
    // and bind-mounted container roots are both respected.
    for (fs::path dir = start; ; dir = dir.parent_path()) {
      if (std::ifstream f(dir / "cpu.max"); f) {
        std::string quotaStr;
        int64_t period = 0;
        if (f >> quotaStr >> period && quotaStr != "max" && period > 0) {
          int64_t quota = 0;
          auto const [ptr, ec] = std::from_chars(quotaStr.data(), quotaStr.data() + quotaStr.size(), quota);
          if (ec == std::errc{} && ptr == quotaStr.data() + quotaStr.size() && quota > 0) {
            limit = std::min(limit, std::max(1u, static_cast<unsigned>(quota / period)));
          }
        }
      }
      if (dir == root || dir == dir.parent_path()) { break; }
    }
    return (limit == std::numeric_limits<unsigned>::max()) ? 0u : limit;
  }
  
  unsigned readCgroupV1Limit() {
    namespace fs = std::filesystem;
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    std::string relPath;
    while (std::getline(cg, line)) {
      size_t const c1 = line.find(':');
      size_t const c2 = (c1 == std::string::npos) ? std::string::npos : line.find(':', c1 + 1);
      if (c2 == std::string::npos) { continue; }
      std::string_view const controllers(line.data() + c1 + 1, c2 - c1 - 1);
      if (hasExactToken(controllers, "cpu", ',')) {
        relPath = line.substr(c2 + 1);
        break;
      }
    }
  
    fs::path const root("/sys/fs/cgroup/cpu");
    fs::path const start = joinCgroupSubpath(root, relPath);
    unsigned limit = std::numeric_limits<unsigned>::max();
  
    for (fs::path dir = start; ; dir = dir.parent_path()) {
      int64_t quota = -1;
      int64_t period = 0;
      if (std::ifstream fq(dir / "cpu.cfs_quota_us"), fp(dir / "cpu.cfs_period_us");
          fq && fp && (fq >> quota) && (fp >> period) && quota > 0 && period > 0) {
        limit = std::min(limit, std::max(1u, static_cast<unsigned>(quota / period)));
      }
      if (dir == root || dir == dir.parent_path()) { break; }
    }
    return (limit == std::numeric_limits<unsigned>::max()) ? 0u : limit;
  }
  #endif

  #ifdef _WIN32
  unsigned readWindowsTotalCpus() {
    // Counts logical processors across all processor groups (>64 cores included).
    DWORD const active = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (active > 0) { return static_cast<unsigned>(active); }
    unsigned const hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 1u;
  }

  unsigned readWindowsAffinityLimit() {
    // Handles `start /affinity`, Task Manager "Set affinity", and JOB_OBJECT_LIMIT_AFFINITY.
    DWORD_PTR procMask = 0;
    DWORD_PTR sysMask = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask) && procMask != 0) {
      return static_cast<unsigned>(std::popcount(static_cast<uintptr_t>(procMask)));
    }

    // If the process spans multiple processor groups (>64 logical CPUs), GetProcessAffinityMask
    // returns 0 for the masks; sum active processors across the assigned groups instead.
    USHORT groupCount = 0;
    if (!GetProcessGroupAffinity(GetCurrentProcess(), &groupCount, nullptr) &&
        GetLastError() == ERROR_INSUFFICIENT_BUFFER && groupCount > 0) {
      std::vector<USHORT> groups(groupCount);
      if (GetProcessGroupAffinity(GetCurrentProcess(), &groupCount, groups.data())) {
        unsigned total = 0;
        for (USHORT i = 0; i < groupCount; ++i) {
          total += static_cast<unsigned>(GetActiveProcessorCount(groups[i]));
        }
        if (total > 0) { return total; }
      }
    }
    return 0u;
  }

  unsigned readWindowsCpuSetLimit() {
    // Handles Windows 10/11 Process Default CPU Sets (SetProcessDefaultCpuSets / containers).
    // Loaded dynamically so older SDK/MinGW targets still compile cleanly.
    using GetProcessDefaultCpuSetsFn = BOOL(WINAPI*)(HANDLE, PULONG, ULONG, PULONG);
    static auto const fn = []() -> GetProcessDefaultCpuSetsFn {
      HMODULE const k32 = GetModuleHandleW(L"kernel32.dll");
      if (!k32) { return nullptr; }
      return std::bit_cast<GetProcessDefaultCpuSetsFn>(GetProcAddress(k32, "GetProcessDefaultCpuSets"));
    }();
    if (!fn) { return 0u; }

    ULONG required = 0;
    BOOL const ok = fn(GetCurrentProcess(), nullptr, 0, &required);
    if (ok || GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
      return static_cast<unsigned>(required);  // 0 when no default CPU sets are assigned
    }
    return 0u;
  }

  unsigned readWindowsJobCpuLimit(unsigned totalCpus) {
    // Windows equivalent of Linux cgroup CPU quotas (used by Windows Containers, Hyper-V/Sandbox,
    // and Job Object rate limits). Passing nullptr queries the calling process's immediate job.
  #ifdef JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
    JOBOBJECT_CPU_RATE_CONTROL_INFORMATION info{};
    if (!QueryInformationJobObject(nullptr, JobObjectCpuRateControlInformation,
                                  &info, sizeof(info), nullptr)) {
      return 0u;
    }
    if (!(info.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_ENABLE)) {
      return 0u;
    }

    // Rate is expressed in hundredths of a percent (1..10000) of total system CPU capacity.
    DWORD rate = 0;
    if (info.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP) {
      rate = info.CpuRate;
    }
  #ifdef JOB_OBJECT_CPU_RATE_CONTROL_MIN_MAX_RATE
    else if (info.ControlFlags & JOB_OBJECT_CPU_RATE_CONTROL_MIN_MAX_RATE) {
      // The Windows SDK overlays {WORD MinRate; WORD MaxRate;} on CpuRate, but MinGW's winnt.h
      // declares only CpuRate/Weight in that union, so read MaxRate as the high WORD of CpuRate.
      rate = HIWORD(info.CpuRate);
    }
  #endif

    if (rate > 0 && rate <= 10000u && totalCpus > 0) {
      uint64_t const scaled = (static_cast<uint64_t>(totalCpus) * rate) / 10000u;
      return std::max(1u, static_cast<unsigned>(scaled));
    }
  #else
    (void)totalCpus;
  #endif
    return 0u;
  }
  #endif
  
  unsigned detectAvailableCpus() {
    #ifdef _WIN32
      unsigned const totalCpus = readWindowsTotalCpus();
      unsigned cpus = totalCpus;
    
      if (unsigned const aff = readWindowsAffinityLimit(); aff > 0) {
        cpus = std::min(cpus, aff);
      }
      if (unsigned const cpuSets = readWindowsCpuSetLimit(); cpuSets > 0) {
        cpus = std::min(cpus, cpuSets);
      }
      if (unsigned const job = readWindowsJobCpuLimit(totalCpus); job > 0) {
        cpus = std::min(cpus, job);
      }
      return std::max(1u, cpus);
    #else
      unsigned cpus = std::thread::hardware_concurrency();
      if (cpus == 0) { cpus = 1; }
    
    #ifdef __linux__
      cpu_set_t set;
      CPU_ZERO(&set);
      if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        if (int const n = CPU_COUNT(&set); n > 0) {
          cpus = std::min(cpus, static_cast<unsigned>(n));
        }
      }
      if (unsigned const v2 = readCgroupV2Limit(); v2 > 0) {
        cpus = std::min(cpus, v2);
      } else if (unsigned const v1 = readCgroupV1Limit(); v1 > 0) {
        cpus = std::min(cpus, v1);
      }
    #endif
    
      return std::max(1u, cpus);
    #endif
  }
  
  // Used only by the CUDA and Metal backends (KernelCompiler::load); OpenCL builds leave it unused.

  struct CompileSlotConfig {
    unsigned slots;
    unsigned detectedCpus;
    unsigned requested;
  };
  
  [[maybe_unused]] CompileSlotConfig resolveCompileSlots() {
    unsigned const detected = detectAvailableCpus();
    unsigned const maxAllowed = std::min(detected, MAX_COMPILE_SLOTS);
    unsigned const requested = gRequestedCompileSlots;

    if (requested > 0) {
      return {std::clamp(requested, 1u, maxAllowed), detected, requested};
    }
    return {std::clamp(detected, 1u, std::min(DEFAULT_MAX_COMPILE_SLOTS, maxAllowed)), detected, 0u};
  }

  class CrossProcessCompileSlot {
    #ifdef _WIN32
      HANDLE handle = INVALID_HANDLE_VALUE;
    #elif defined(__linux__) || defined(__APPLE__)
      int fd = -1;
    #endif
    
    public:
    CrossProcessCompileSlot() = default;
    CrossProcessCompileSlot(const CrossProcessCompileSlot&) = delete;
    CrossProcessCompileSlot& operator=(const CrossProcessCompileSlot&) = delete;
    CrossProcessCompileSlot& operator=(CrossProcessCompileSlot&&) = delete;
  
    CrossProcessCompileSlot(CrossProcessCompileSlot&& other) noexcept
    #ifdef _WIN32
      : handle(std::exchange(other.handle, INVALID_HANDLE_VALUE)) {}
    #elif defined(__linux__) || defined(__APPLE__)
      : fd(std::exchange(other.fd, -1)) {}
    #else
    {}
    #endif
    
      ~CrossProcessCompileSlot() {
    #ifdef _WIN32
        if (handle != INVALID_HANDLE_VALUE) { CloseHandle(handle); }
    #elif defined(__linux__) || defined(__APPLE__)
        if (fd >= 0) { ::close(fd); }
    #endif
      }
    
      static CrossProcessCompileSlot acquire(unsigned maxSlots) {
        CrossProcessCompileSlot guard;
        if (maxSlots == 0) { return guard; }
    
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path const dir = fs::temp_directory_path(ec) / "prpll-compile-slots";
        if (ec) { return guard; }  // Fail open if temp dir is unavailable
        fs::create_directories(dir, ec);
        if (ec) { return guard; }
    
        static std::atomic<unsigned> nextStart{0};
        unsigned const start = nextStart.fetch_add(1, std::memory_order_relaxed) % maxSlots;
    
        while (true) {
          checkStopRequested();
          for (unsigned i = 0; i < maxSlots; ++i) {
            unsigned const slot = (start + i) % maxSlots;
            fs::path const path = dir / ("slot-" + std::to_string(slot));
    
    #ifdef _WIN32
            HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                   OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) { continue; }
            OVERLAPPED ov{};
            if (LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov)) {
              guard.handle = h;
              return guard;
            }
            CloseHandle(h);
    #elif defined(__linux__) || defined(__APPLE__)
            int const f = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
            if (f < 0) { continue; }
            if (::flock(f, LOCK_EX | LOCK_NB) == 0) {
              guard.fd = f;
              return guard;
            }
            ::close(f);
    #else
            return guard;
    #endif
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
      }
    };
  
}  // namespace

void KernelCompiler::setParallel(unsigned n) {
  gRequestedCompileSlots = n;
}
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
  static CompileSlotConfig const cfg = resolveCompileSlots();
  static std::counting_semaphore<MAX_COMPILE_SLOTS> slots{static_cast<std::ptrdiff_t>(cfg.slots)};
  if (verbose) {
    static std::once_flag loggedSlots;
    std::call_once(loggedSlots, [] {
      if (cfg.requested > 0 && cfg.requested > cfg.slots) {
        log("KernelCompiler: using %u parallel compile slots (-parallel %u clamped to detected %u CPUs)\n",
            cfg.slots, cfg.requested, cfg.detectedCpus);
      } else {
        log("KernelCompiler: using %u parallel compile slots (%s, detected %u CPUs)\n",
            cfg.slots, cfg.requested > 0 ? "-parallel" : "auto", cfg.detectedCpus);
      }
    });
  }
  checkStopRequested();
  LogLink const link = logLink();
  return async(std::launch::async, [this, fileName, kernelName, args, link] {
    checkStopRequested();
    slots.acquire();
    struct Release { std::counting_semaphore<MAX_COMPILE_SLOTS>& s; ~Release() { s.release(); } } release{slots};
    auto const crossProcessSlot = CrossProcessCompileSlot::acquire(cfg.slots);
    checkStopRequested();
    LogLinkScope const logScope{link};
    return loadAux(fileName, kernelName, args);
  });
#else
  // Serial: the ROCm compiler serializes parallel builds anyway (no benefit
  // measured), and the OpenCL runtime's thread-safety for concurrent
  // clCompileProgram varies by vendor.
  checkStopRequested();
  std::promise<KernelHolder> promise;
  try {
    promise.set_value(loadAux(fileName, kernelName, args));
  } catch (...) {
    promise.set_exception(std::current_exception());
  }
  return promise.get_future();
#endif
}
