// CUDA Driver API implementation of OpenCL API functions.
// This replaces clwrap.cpp when building with the native CUDA backend,
// mapping all cl* calls to cu* equivalents via the CUDA Driver API.

#include "tinycuda.h"
#if NVPTXCOMPILER
#include <nvPTXCompiler.h>
#endif
#include "cudawrap.h"  // For NvrtcProgram::preprocessOpenCL and compile
#include "../log.h"
#include "../clwrap.h"  // For the CUDA-only helper declarations (cudaKernelResources etc.)

#include <cstdio>
#include <cstring>
#include <cassert>
#include <ranges>
#include <string>
#include <utility>
#include <vector>
#include <map>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <sstream>
#include <fstream>
#include <filesystem>
#include <unordered_set>
#ifdef __linux__
#include <unistd.h>
#endif

using namespace std;

// Track allocated cl_mem objects so clSetKernelArg can distinguish buffer args from scalars.
// In OpenCL, buffer args are passed as &memobj where memobj is cl_mem (a pointer to _cl_mem).
// We need to convert these to CUdeviceptr for CUDA kernel launch.
// The set is shared by every worker thread (-workers N runs N Gpu instances against this one
// process-wide context), so all access goes through g_allocatedBuffersMutex.
static unordered_set<cl_mem> g_allocatedBuffers;
static std::mutex g_allocatedBuffersMutex;

// Global CUDA context — set once by clCreateContext, used to ensure current before CUDA calls
static CUcontext g_cudaContext = nullptr;

static void ensureContextCurrent() {
  if (g_cudaContext) {
    cuCtxSetCurrent(g_cudaContext);
  }
}

// Several CUDA failures are reported to the caller as CL_OUT_OF_RESOURCES.  Log the real error so that it reaches gpuowl.log.
// A "sticky" error (e.g. CUDA_ERROR_ILLEGAL_ADDRESS or CUDA_ERROR_LAUNCH_FAILED after a bad kernel) leaves the CUDA context
// unusable for the rest of the process: every later call, including creating a new stream, fails with that error.
static void logCudaError(const char* what, CUresult r) {
  // A sticky error makes every later call fail too; the first few failures are the informative ones.
  static std::atomic<int> nLogged{0};
  if (nLogged.fetch_add(1) >= 20) { return; }
  const char* errName = nullptr;
  cuGetErrorName(r, &errName);
  log("%s failed: %s (%d)\n", what, errName ? errName : "?", (int)r);
}

static int clResult(const char* what, CUresult r) {
  if (r == CUDA_SUCCESS) { return CL_SUCCESS; }
  logCudaError(what, r);
  return CL_OUT_OF_RESOURCES;
}

// Reference-count CUmodules so they get unloaded once nothing uses them.
//
// In OpenCL, clCreateKernel retains the program, so the underlying code object
// stays alive until BOTH the program and every kernel derived from it are
// released. PRPLL relies on this: KernelCompiler::loadAux() creates a kernel,
// then releases the program while the kernel keeps running. We therefore cannot
// unload the module in clReleaseProgram — a live CUfunction would be invalidated.
//
// Instead we count references: the owning program holds one ref (set when the
// module is loaded), and each kernel created from it holds one more. The module
// is unloaded when the count reaches zero. This is essential because Gpu::make()
// builds a fresh set of ~36 kernels per work unit (and dozens of times during
// tuning), all into the single process-lifetime CUDA context. Without unloading,
// device memory grows unbounded and eventually cuLaunchKernel fails with
// CUDA_ERROR_OUT_OF_MEMORY.
//
// KernelCompiler compiles kernels on parallel threads under CUDA, each
// loading its module and creating its kernel, so the map is shared: one
// mutex around every access (the counts are the only state the compile
// threads share; the CUDA context is per-thread current, see
// ensureContextCurrent).
static std::map<CUmodule, int> g_moduleRefCount;
static std::mutex g_moduleRefMutex;

static void moduleRetain(CUmodule m) {
  if (!m) return;
  std::lock_guard<std::mutex> lock(g_moduleRefMutex);
  ++g_moduleRefCount[m];
}

static void moduleRelease(CUmodule m) {
  if (!m) return;
  bool unload = false;
  {
    std::lock_guard<std::mutex> lock(g_moduleRefMutex);
    auto it = g_moduleRefCount.find(m);
    if (it == g_moduleRefCount.end()) return;   // untracked module — leave as-is
    if (--it->second <= 0) {
      g_moduleRefCount.erase(it);
      unload = true;
    }
  }
  if (unload) {
    ensureContextCurrent();
    cuModuleUnload(m);
  }
}

// Global state for CUDA initialization
static bool g_cudaInitialized = false;
static void ensureCudaInit() {
  if (!g_cudaInitialized) {
    CUresult const err = cuInit(0);
    if (err != CUDA_SUCCESS) {
      fprintf(stderr, "cuInit failed: %d\n", (int)err);
    }
    g_cudaInitialized = true;
  }
}

// Global device list (allocated once, never freed)
static vector<_cl_device_id> g_devices;
static bool g_devicesEnumerated = false;

static void enumerateDevices() {
  if (g_devicesEnumerated) return;
  ensureCudaInit();
  int count = 0;
  cuDeviceGetCount(&count);
  g_devices.resize(count);
  for (int i = 0; i < count; i++) {
    cuDeviceGet(&g_devices[i].dev, i);
  }
  g_devicesEnumerated = true;
}

// ---- OpenCL API implementations ----

extern "C" {

unsigned clGetPlatformIDs(unsigned num, cl_platform_id* platforms, unsigned* numRet) {
  // CUDA has no "platforms" concept — just return 1 dummy
  if (numRet) *numRet = 1;
  if (platforms && num >= 1) platforms[0] = nullptr;
  return CL_SUCCESS;
}

int clGetDeviceIDs(cl_platform_id, cl_device_type, unsigned num, cl_device_id* devices, unsigned* numRet) {
  enumerateDevices();
  unsigned const n = u32(g_devices.size());
  if (numRet) *numRet = n;
  if (devices) {
    for (unsigned i = 0; i < min(num, n); i++) {
      devices[i] = &g_devices[i];
    }
  }
  return n > 0 ? CL_SUCCESS : CL_DEVICE_NOT_FOUND;
}

cl_context clCreateContext(const intptr_t*, unsigned nDevices, const cl_device_id* devices,
                           void (*)(const char*, const void*, size_t, void*), void*, int* err) {
  if (!devices || nDevices == 0) { if (err) *err = CL_INVALID_DEVICE; return nullptr; }
  auto* ctx = new _cl_context;
  ctx->dev = devices[0]->dev;
#if CUDA_VERSION >= 13000
  CUctxCreateParams params{};
  CUresult r = cuCtxCreate_v4(&ctx->ctx, &params, 0, ctx->dev);
#else
  CUresult const r = cuCtxCreate(&ctx->ctx, 0, ctx->dev);
#endif
  if (r != CUDA_SUCCESS) {
    logCudaError("cuCtxCreate", r);
    delete ctx;
    if (err) *err = CL_OUT_OF_RESOURCES;
    return nullptr;
  }
  g_cudaContext = ctx->ctx;  // Track for ensureContextCurrent()

  // L2 persistence: no benefit measured for this workload.
  // cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 16 * 1024 * 1024);

  if (err) *err = CL_SUCCESS;
  return ctx;
}

int clReleaseContext(cl_context ctx) {
  if (ctx) {
    cuCtxDestroy(ctx->ctx);
    delete ctx;
  }
  return CL_SUCCESS;
}

int clReleaseProgram(cl_program p) {
  if (p) {
    // Drop the program's reference to its module. The module is unloaded only once
    // every kernel created from it has also been released (see moduleRelease and the
    // refcount rationale near the top of this file). This lets loadAux() release the
    // program while keeping the kernel's CUfunction valid, matching OpenCL semantics,
    // without leaking a module per Gpu::make().
    if (p->moduleLoaded) { moduleRelease(p->module); }
    delete p;
  }
  return CL_SUCCESS;
}

int clReleaseCommandQueue(cl_command_queue q) {
  if (q) {
    cuStreamDestroy(q->stream);
    delete q;
  }
  return CL_SUCCESS;
}

// ---- Program compilation (NVRTC) ----

cl_program clCreateProgramWithSource(cl_context ctx, unsigned count, const char** strings,
                                      const size_t* lengths, int* err) {
  auto* prog = new _cl_program;
  prog->context = ctx;
  for (unsigned i = 0; i < count; i++) {
    if (lengths && lengths[i]) {
      prog->source.append(strings[i], lengths[i]);
    } else {
      prog->source.append(strings[i]);
    }
  }
  if (err) *err = CL_SUCCESS;
  return prog;
}

// The "binary" the kernel cache stores (CL_PROGRAM_BINARIES) and hands back
// (clCreateProgramWithBinary): the PTX text, then — when NVRTC produced a
// CUBIN that this driver loaded — this marker and the CUBIN. The PTX stays,
// and stays first, because clCreateKernel reads each kernel's declared
// work-group size (.maxntid) and its PDL wait from the PTX text; a CUBIN
// carries neither as text. A blob without the marker is a plain PTX (the
// format before the CUBIN), and loads as before.
static const char CUBIN_MARKER[] = "\n// PRPLL-CUBIN\n";
static const size_t CUBIN_MARKER_LEN = sizeof(CUBIN_MARKER) - 1;

// -use PTX_VERSION=x.y (undocumented, use at your own risk): relabel the PTX as PTX ISA version x.y, so that a driver older than
// this NVRTC will JIT-compile it -- e.g. a statically linked CUDA 13 NVRTC on a CUDA 12.8 driver, whose PTX ISA is 8.7.  This is only
// safe if the PTX uses nothing newer than x.y; the driver's JIT rejects code that does.  Returns the requested version, or "".
static string ptxVersionOverride(const string& buildOptions) {
  size_t const pos = buildOptions.find("-DPTX_VERSION=");
  if (pos == string::npos) { return {}; }
  size_t const start = pos + strlen("-DPTX_VERSION=");
  return buildOptions.substr(start, buildOptions.find_first_of(" \t", start) - start);
}

static void setPtxVersion(string& ptx, const string& version) {
  size_t pos = ptx.compare(0, 9, ".version ") == 0 ? 0 : ptx.find("\n.version ");
  if (pos == string::npos) { return; }
  if (pos) { ++pos; }
  size_t const start = pos + strlen(".version ");
  size_t const end = ptx.find_first_of(" \t\r\n", start);
  static std::once_flag logged;
  std::call_once(logged, [&] { log("PTX_VERSION: relabeling the PTX from version %s to %s\n", ptx.substr(start, end - start).c_str(), version.c_str()); });
  ptx.replace(start, end - start, version);
}

static string cacheBlob(const _cl_program* prog) {
  if (prog->cubin.empty()) { return prog->ptx; }
  string blob;
  blob.reserve(prog->ptx.size() + CUBIN_MARKER_LEN + prog->cubin.size());
  blob += prog->ptx;
  blob += CUBIN_MARKER;
  blob += prog->cubin;
  return blob;
}

// Loads prog->cubin when there is one — SASS for this device, so no JIT and
// no PTX-version check to fail on a driver older than the toolkit — and
// otherwise, or when the driver rejects it (logged), the PTX through the JIT.
// A rejected CUBIN is dropped so the cache stores what loaded.
static CUresult loadModule(_cl_program* prog, unsigned nOpts, CUjit_option* opts, void** optVals) {
  if (!prog->cubin.empty()) {
    CUresult const r = cuModuleLoadDataEx(&prog->module, prog->cubin.data(), nOpts, opts, optVals);
    if (r == CUDA_SUCCESS) { return r; }
    const char* errName = nullptr;
    cuGetErrorName(r, &errName);
    fprintf(stderr, "CUBIN rejected by the driver: %s (%d) — loading the PTX through the JIT instead\n", errName ? errName : "?", (int)r);
    prog->cubin.clear();
  }
  return cuModuleLoadDataEx(&prog->module, prog->ptx.c_str(), nOpts, opts, optVals);
}

cl_program clCreateProgramWithBinary(cl_context ctx, unsigned  /*nDevices*/, const cl_device_id*,
                                      const size_t* lengths, const unsigned char** binaries,
                                      int* binaryStatus, int* err) {
  auto* prog = new _cl_program;
  prog->context = ctx;
  if (lengths && binaries && lengths[0] > 0) {
    string blob((const char*)binaries[0], lengths[0]);
    // A bare ELF is a CUBIN without its PTX: nothing to read the kernels'
    // work-group sizes from. Refuse it; the caller recompiles and overwrites.
    if (blob.compare(0, 4, "\177ELF", 4) == 0) {
      fprintf(stderr, "Cached kernel binary is a bare CUBIN (no PTX): recompiling\n");
      if (binaryStatus) binaryStatus[0] = CL_INVALID_BINARY;
      if (err) *err = CL_INVALID_BINARY;
      return prog;
    }
    size_t const mark = blob.find(CUBIN_MARKER);
    if (mark == string::npos) {
      prog->ptx = std::move(blob);
    } else {
      prog->ptx = blob.substr(0, mark);
      prog->cubin = blob.substr(mark + CUBIN_MARKER_LEN);
    }
    prog->compiled = true;
    ensureContextCurrent();
    CUresult const r = loadModule(prog, 0, nullptr, nullptr);
    if (r == CUDA_SUCCESS) {
      prog->moduleLoaded = true;
      moduleRetain(prog->module);  // program owns one reference
      if (binaryStatus) binaryStatus[0] = CL_SUCCESS;
    } else {
      fprintf(stderr, "cuModuleLoadData from cache failed: %d, blob size=%zu\n", (int)r, lengths[0]);
      prog->compiled = false;
      if (binaryStatus) binaryStatus[0] = CL_INVALID_BINARY;
      if (err) { *err = CL_INVALID_BINARY; return prog; }
    }
  }
  if (err) *err = CL_SUCCESS;
  return prog;
}


// The --gpu-architecture to compile for a GPU of compute capability cc (e.g. 61 for sm_61), given the architectures
// this NVRTC accepts (empty: unknown, NVRTC < 11.2). Each toolkit supports only a window of them: CUDA 13 dropped
// sm_50..sm_72 (Maxwell, Pascal, Volta), and an older toolkit does not know the newest GPUs. The GPU's own sm_XY
// gives a CUBIN, loaded without a JIT. Otherwise take the newest compute_XY not above the GPU: PTX, which the
// driver JIT-compiles for any GPU of at least that capability. Empty when NVRTC supports nothing that old.
static string nvrtcArch(int cc, const vector<int>& archs) {
  if (archs.empty() || ranges::find(archs, cc) != archs.end()) { return "sm_" + to_string(cc); }
  int best = 0;
  for (int a : archs) { if (a <= cc) { best = max(best, a); } }
  return best ? "compute_" + to_string(best) : "";
}

static const vector<int>& nvrtcSupportedArchs() {
  static const vector<int> archs = [] {
    vector<int> v;
#if CUDA_VERSION >= 11020
    int n = 0;
    if (nvrtcGetNumSupportedArchs(&n) == NVRTC_SUCCESS && n > 0) {
      v.resize(n);
      if (nvrtcGetSupportedArchs(v.data()) != NVRTC_SUCCESS) { v.clear(); }
    }
#endif
    return v;
  }();
  return archs;
}

int clCompileProgram(cl_program prog, unsigned  /*nDevices*/, const cl_device_id* devices, const char* options,
                     unsigned numHeaders, const cl_program* headers, const char* const* headerNames,
                     void (*)(cl_program, void*), void*) {
  if (!prog) return CL_INVALID_PROGRAM;

  // Get device arch for NVRTC
  CUdevice const dev = devices ? devices[0]->dev : g_devices[0].dev;
  int major = 0, minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

  int const cc = major * 10 + minor;
  const vector<int>& archs = nvrtcSupportedArchs();
  string const arch = nvrtcArch(cc, archs);
  if (arch.empty() || !arch.starts_with("sm_")) {
    int nvMajor = 0, nvMinor = 0;
    nvrtcVersion(&nvMajor, &nvMinor);
    if (arch.empty()) {
      char mes[320];
      snprintf(mes, sizeof(mes), "This GPU is sm_%d, but this build's NVRTC %d.%d supports only sm_%d and newer. "
               "Use a PRPLL build made with an older CUDA toolkit (CUDA 13 dropped Maxwell, Pascal and Volta).",
               cc, nvMajor, nvMinor, ranges::min(archs));
      prog->buildLog = mes;
      prog->compiled = false;
      return CL_COMPILE_PROGRAM_FAILURE;
    }
    static std::once_flag logged;
    std::call_once(logged, [&] {
      log("NVRTC %d.%d does not support sm_%d; compiling for %s, which the driver JIT-compiles\n",
          nvMajor, nvMinor, cc, arch.c_str());
    });
  }
  string const archOpt = "--gpu-architecture=" + arch;

  // NVRTC up to 13.0.88 generates wrong code for carryFused on Blackwell (sm_100 and up) when a weight-shift constant is 0 at
  // compile time (see NVRTC_ZERO_FIX in base.cl).  NVRTC 13.1.80 (CUDA 13.1.0) is the first release that does not, so the
  // workaround is for NVRTC below 13.1.
  int nvrtcMajor = 0, nvrtcMinor = 0;
  nvrtcVersion(&nvrtcMajor, &nvrtcMinor);
  bool const needsZeroFix = cc >= 100 && arch.starts_with("sm_") && nvrtcMajor * 100 + nvrtcMinor < 1301;

  // Parse OpenCL options string into NVRTC options
  // Convert OpenCL build options to NVRTC equivalents:
  //   -cl-std=CL2.0         → -std=c++17
  //   -cl-finite-math-only  → --fmad=true (enable FMA contraction, the safe subset)
  //   -Dfoo=bar             → -Dfoo=bar (pass through)
  vector<string> nvrtcOpts;
  nvrtcOpts.emplace_back(archOpt);
  nvrtcOpts.emplace_back("-default-device");
  nvrtcOpts.emplace_back("-std=c++17");
  nvrtcOpts.emplace_back("-w");  // Suppress NVRTC macro redefinition warnings

  // FMA contraction: OpenCL uses -cl-finite-math-only + #pragma OPENCL FP_CONTRACT ON
  // to allow the compiler to contract a*b+c into FMA instructions. NVRTC's --fmad=true
  // is the safe equivalent — it ONLY enables FMA contraction without the dangerous
  // parts of -use_fast_math (no flush-to-zero, no reduced-precision division/sqrt).
  // This is critical for FFT performance: every butterfly is multiply-add pairs.
  nvrtcOpts.emplace_back("--fmad=true");
  if (needsZeroFix) { nvrtcOpts.emplace_back("-DNVRTC_ZERO_FIX=1"); }

  // NOTE: --restrict (all kernel pointers are __restrict__) was tested but causes GPU read
  // errors — some PRPLL kernels use in-place operations where in/out buffers alias.
  // Do NOT enable globally. The compiler still auto-uses __ldg() for const pointers on sm_35+.

  if (options) {
    istringstream iss(options);
    string tok;
    while (iss >> tok) {
      if (tok.starts_with("-D")) {
        nvrtcOpts.push_back(tok);
      } else if (tok=="--Ofast-compile=min" || tok=="--Ofast-compile=mid") {
        nvrtcOpts.push_back(tok);
      } else if (tok == "-cl-finite-math-only" || tok == "-cl-fast-relaxed-math") {
        // FMA contraction already enabled above via --fmad=true.
        // Do NOT use -use_fast_math here — it enables flush-to-zero and
        // reduced-precision division/sqrt which breaks tailMul accuracy.
      }
      // Skip other -cl-* options (not applicable to NVRTC)
    }
  }

  // Build NVRTC headers from the cl_program header array
  vector<pair<string, string>> nvrtcHeaders;

  // Add all OpenCL source headers
  for (unsigned i = 0; i < numHeaders; i++)  {
    // First header: opencl_compat.cuh (inject as virtual NVRTC header)
    if (i == 0) {
      nvrtcHeaders.emplace_back("opencl_compat.cuh", headers[0]->source);
    }
    // Remaining headers need preprocessing
    else if (headers[i] && headerNames[i]) {
      // Preprocess OpenCL source for CUDA compatibility
      string const processedSrc = NvrtcProgram::preprocessOpenCL(headers[i]->source);
      nvrtcHeaders.emplace_back(headerNames[i], processedSrc);
    }
  }

  // Preprocess the main source
  string processedSource = NvrtcProgram::preprocessOpenCL(prog->source);

  // Prepend opencl_compat.cuh include if not already there
  if (processedSource.find("opencl_compat.cuh") == string::npos) {
    processedSource = "#include \"opencl_compat.cuh\"\n" + processedSource;
  }

  // Store preprocessed source for __launch_bounds__ parsing in clCreateKernel
  prog->preprocessedSource = processedSource;
  // Store the raw -D... options too, so clCreateKernel's -v 10 dump can tell carryFused's plain
  // declaration apart from its -DROE=1/-DMUL3=1/-DLL=1 siblings (see isImportantKernel below).
  prog->buildOptions = options ? options : "";
  for (auto& [name, src] : nvrtcHeaders) {
    prog->preprocessedSource += "\n";
    prog->preprocessedSource += src;
  }

  try {
    auto images = NvrtcProgram::compileImages(processedSource, "prpll_kernel.cu", nvrtcOpts, nvrtcHeaders);
    prog->ptx = std::move(images.ptx);
    // PRPLL_PTX_ONLY=1 keeps the driver's JIT path, for comparing the two.
    static const bool ptxOnly = getenv("PRPLL_PTX_ONLY") != nullptr;
    prog->cubin = ptxOnly ? string{} : std::move(images.cubin);
    // An older driver rejects this NVRTC's CUBIN too, so with PTX_VERSION the relabeled PTX goes through the driver's JIT
    if (string const ptxVersion = ptxVersionOverride(prog->buildOptions); !ptxVersion.empty()) {
      setPtxVersion(prog->ptx, ptxVersion);
      prog->cubin.clear();
    }
    prog->compiled = true;
    prog->buildLog.clear();
  } catch (const exception& e) {
    prog->buildLog = e.what();
    prog->compiled = false;
    fprintf(stderr, "NVRTC COMPILE FAILED: %s\n", e.what());
    // Dump the full preprocessed source for debugging
    {
      char fname[64];
      static std::atomic<int> failCount{0};
      snprintf(fname, sizeof(fname), "prpll_fail_%d.cu", failCount++);
      FILE* f = fopen(fname, "w");
      if (f) {
        fprintf(f, "// === FAILED Main source ===\n%s\n", processedSource.c_str());
        for (auto& [name, src] : nvrtcHeaders) {
          fprintf(f, "\n// === Header: %s (%zu bytes) ===\n%s\n", name.c_str(), src.size(), src.c_str());
        }
        fclose(f);
        fprintf(stderr, "Dumped failed source to %s\n", fname);
      }
    }
    return CL_COMPILE_PROGRAM_FAILURE;
  }

  return CL_SUCCESS;
}

cl_program clLinkProgram(cl_context ctx, unsigned  /*nDevices*/, const cl_device_id*,
                          const char*  /*options*/, unsigned nProgs, const cl_program* progs,
                          void (*)(cl_program, void*), void*, int* err) {
  ensureContextCurrent();
  // In CUDA, compilation produces PTX directly — no separate link step needed.
  // Just load the PTX as a CUmodule.
  if (!progs || nProgs == 0 || !progs[0] || !progs[0]->compiled) {
    if (err) *err = CL_LINK_PROGRAM_FAILURE;
    return nullptr;
  }

  auto* linked = new _cl_program;
  linked->context = ctx;
  linked->ptx = progs[0]->ptx;
  linked->cubin = progs[0]->cubin;
  linked->compiled = true;
  linked->buildOptions = progs[0]->buildOptions;
  // Carry preprocessed source through for KERNEL(N) parsing in clCreateKernel
  for (unsigned i = 0; i < nProgs; ++i) {
    if (progs[i] && !progs[i]->preprocessedSource.empty()) {
      linked->preprocessedSource += progs[i]->preprocessedSource;
      linked->preprocessedSource += "\n";
    }
  }

  // Use cuModuleLoadDataEx with error log to see JIT errors
  char jitErrorLog[8192] = {};
  char jitInfoLog[4096] = {};
  CUjit_option jitOpts[] = {
    CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER
  };
  void* jitOptVals[] = {
    (void*)(size_t)sizeof(jitErrorLog), (void*)jitErrorLog,
    (void*)(size_t)sizeof(jitInfoLog), (void*)jitInfoLog
  };
  CUresult const r = loadModule(linked, 4, jitOpts, jitOptVals);
  if (r != CUDA_SUCCESS) {
    const char* errName = nullptr;
    cuGetErrorName(r, &errName);
    fprintf(stderr, "cuModuleLoadData FAILED: %s (%d)\n", errName ? errName : "?", (int)r);
    if (jitErrorLog[0]) fprintf(stderr, "JIT error log: %s\n", jitErrorLog);
    if (jitInfoLog[0]) fprintf(stderr, "JIT info log: %s\n", jitInfoLog);
    // Dump first 2000 chars of PTX for debugging
    fprintf(stderr, "PTX size: %zu bytes\n", linked->ptx.size());
    // Dump full PTX to file
    {
      FILE* ptxFile = fopen("failed_ptx.ptx", "w");
      if (ptxFile) {
        fwrite(linked->ptx.c_str(), 1, linked->ptx.size(), ptxFile);
        fclose(ptxFile);
        fprintf(stderr, "Dumped failed PTX to failed_ptx.ptx\n");
      }
    }
    delete linked;
    if (err) *err = CL_LINK_PROGRAM_FAILURE;
    return nullptr;
  }
  linked->moduleLoaded = true;
  moduleRetain(linked->module);  // program owns one reference

  // -v 10 per-kernel PTX + stats dump now happens in clCreateKernel, where the actual
  // kernel name is known (a linked program's PTX can hold more than one kernel entry).

  if (err) *err = CL_SUCCESS;
  return linked;
}

int clBuildProgram(cl_program prog, unsigned nDevices, const cl_device_id* devices,
                   const char* options, void (*)(cl_program, void*), void*) {
  // If the program was loaded from binary (cached PTX) and already has a module,
  // skip recompilation — the module is already JIT'd and ready.
  if (prog && prog->moduleLoaded) {
    return CL_SUCCESS;
  }

  // clBuildProgram = compile + link in one step
  int const err = clCompileProgram(prog, nDevices, devices, options, 0, nullptr, nullptr, nullptr, nullptr);
  if (err != CL_SUCCESS) return err;

  CUresult const r = loadModule(prog, 0, nullptr, nullptr);
  if (r != CUDA_SUCCESS) return CL_BUILD_PROGRAM_FAILURE;
  prog->moduleLoaded = true;
  moduleRetain(prog->module);  // program owns one reference
  return CL_SUCCESS;
}

int clGetProgramBuildInfo(cl_program prog, cl_device_id, cl_program_build_info info,
                           size_t size, void* value, size_t* sizeRet) {
  if (!prog) return CL_INVALID_PROGRAM;
  if (info == CL_PROGRAM_BUILD_LOG) {
    // This program's own log — a process-wide "last log" would report the
    // diagnostics of whichever compile finished last on another thread.
    size_t const len = prog->buildLog.size() + 1;
    if (sizeRet) *sizeRet = len;
    if (value && size >= len) {
      memcpy(value, prog->buildLog.c_str(), len);
    }
  }
  return CL_SUCCESS;
}

int clGetProgramInfo(cl_program prog, cl_program_info info, size_t size, void* value, size_t* sizeRet) {
  if (!prog) return CL_INVALID_PROGRAM;
  // The cache blob — PTX, then the CUBIN behind CUBIN_MARKER when one
  // loaded; see clCreateProgramWithBinary for the reading side.
  if (info == CL_PROGRAM_BINARY_SIZES) {
    size_t blobSize = cacheBlob(prog).size();
    if (sizeRet) *sizeRet = sizeof(size_t);
    if (value && size >= sizeof(size_t)) memcpy(value, &blobSize, sizeof(size_t));
  } else if (info == CL_PROGRAM_BINARIES) {
    if (sizeRet) *sizeRet = sizeof(unsigned char*);
    if (value && size >= sizeof(unsigned char*)) {
      auto* const* ptrs = (unsigned char**)value;
      if (ptrs[0]) {
        string const blob = cacheBlob(prog);
        memcpy(ptrs[0], blob.data(), blob.size());
      }
    }
  }
  return CL_SUCCESS;
}

// -v 10 reports only the kernels most relevant to routine performance tuning; -v 11 reports every
// kernel (the original, unfiltered -v 10 behaviour). "Important" is tailSquare/fftMiddleIn/fftMiddleOut
// under any FFT-type variant (plain, GF31, GF61), and carryFused's plain declaration specifically (not
// -DROE=1, -DMUL3=1 or -DLL=1). Keep this allowlist in sync by hand with the AMD side's isImportantKernel
// in KernelCompiler.cpp -- the two backends dump through separate files and have no shared header for it,
// since this side identifies the carryFused variant from the compiled program's own buildOptions rather
// than from KernelCompiler's declaredArgs bookkeeping.
static bool isImportantKernel(const string& kernelName, const string& buildOptions) {
  static const unordered_set<string> important = {
    "tailSquare", "tailSquareGF31", "tailSquareGF61",
    "fftMiddleIn", "fftMiddleInGF31", "fftMiddleInGF61",
    "fftMiddleOut", "fftMiddleOutGF31", "fftMiddleOutGF61",
  };
  if (important.count(kernelName)) { return true; }
  return kernelName == "carryFused" && buildOptions.find("-DROE=1") == string::npos
      && buildOptions.find("-DMUL3=1") == string::npos && buildOptions.find("-DLL=1") == string::npos;
}

// ---- Kernel ----

cl_kernel clCreateKernel(cl_program prog, const char* name, int* err) {
  ensureContextCurrent();
  if (!prog || !prog->moduleLoaded) {
    if (err) *err = CL_INVALID_PROGRAM;
    return nullptr;
  }
  auto* k = new _cl_kernel;
  k->name = name;
  k->parentModule = prog->module;
  CUresult const r = cuModuleGetFunction(&k->func, prog->module, name);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "cuModuleGetFunction('%s') failed: %d, moduleLoaded=%d, module=%p\n",
            name, (int)r, prog->moduleLoaded, (void*)prog->module);
    delete k;  // never retained the module, so nothing to release
    if (err) *err = CL_INVALID_KERNEL_NAME;
    return nullptr;
  }
  moduleRetain(k->parentModule);  // kernel keeps the module alive past clReleaseProgram

  // Shared memory carveout: default adaptive carveout is optimal for mixed kernel workloads.
  // Remainder of memory will be used for L1 cache.
// This was not measurably faster on my 570Ti Laptop.  We should try it on other GPUs.
// If MULTI_Q is set, we might need to set all the middleIn, tailSquare, and middleOut kernels to use the same carveout value (which
// negates the primary benefit since middleIn and middleOut are the kernels using low carveouts).  For now, disable the capability by default.
if (getenv("TRY_LDS_CARVEOUT"))
  {
    int numRegs = 0, shmem = 0, maxThreads = 0, maxShared = 0;
    cuFuncGetAttribute(&numRegs, CU_FUNC_ATTRIBUTE_NUM_REGS, k->func);
    cuFuncGetAttribute(&shmem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k->func);
    cuFuncGetAttribute(&maxThreads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, k->func);
    cuDeviceGetAttribute(&maxShared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, prog->context->dev);

    int max_occupancy = 65536 / (numRegs * maxThreads);         // Maximum occupancy due to register pressure
    int carveout = 100 * (max_occupancy * shmem) / maxShared;   // Percent of shared memory needed for max occupancy
    if (carveout > 100) carveout = 100;
    cuFuncSetAttribute(k->func, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout);
  }
		  
  // Parse .maxntid from PTX to get __launch_bounds__ value, and -- at -v 10, gated the same
  // way as the AMD side's assembly dump (see KernelCompiler::compile()) -- log register/shared/
  // local-mem stats and save this kernel's own PTX slice to disk. PTX pattern:
  // .visible .entry <name>(...)\n.maxntid N, 1, 1
  k->reqWorkGroupSize = 256; // fallback
  {
    const string& ptx = prog->ptx;
    string const entryPattern = ".entry " + string(name) + "(";
    size_t const pos = ptx.find(entryPattern);
    // A linked program's PTX can hold more than one kernel entry; the block for this one
    // runs from its ".entry" to the next ".entry"/".func" (or end of file).
    size_t searchEnd = ptx.size();
    if (pos != string::npos) {
      searchEnd = min(ptx.find(".entry ", pos + 1), ptx.find(".func ", pos + 1));
      if (searchEnd == string::npos) searchEnd = ptx.size();
      string const maxntidPattern = ".maxntid ";
      size_t const mpos = ptx.find(maxntidPattern, pos);
      if (mpos != string::npos && mpos < searchEnd) {
        int const val = atoi(ptx.c_str() + mpos + maxntidPattern.size());
        if (val > 0) {
          k->reqWorkGroupSize = val;
        }
      }
      // A kernel that waits for its predecessor (griddepcontrol.wait —
      // compiled in by -use PDL=1 on sm_90+) is launched with programmatic
      // stream serialization: it may begin while the predecessor's tail
      // still runs, and its wait holds every read until the predecessor
      // has completed. A kernel without the wait keeps an ordinary launch:
      // it may follow one that triggered early, and nothing else would
      // order the two. Read from the compiled code, this holds for a
      // cached program as much as a fresh one.
      k->pdl = ptx.find("griddepcontrol.wait", pos) < searchEnd;
    }

    if (prpll_verbose >= 10 && (prpll_verbose >= 11 || isImportantKernel(name, prog->buildOptions))) {
      int numRegs = 0, shmem = 0, localmem = 0, maxThreads = 0;
      cuFuncGetAttribute(&numRegs, CU_FUNC_ATTRIBUTE_NUM_REGS, k->func);
      cuFuncGetAttribute(&shmem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k->func);
      cuFuncGetAttribute(&localmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, k->func);
      cuFuncGetAttribute(&maxThreads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, k->func);
      log("%s: %d regs, %d shmem, %d localmem, maxThreads=%d%s\n",
          name, numRegs, shmem, localmem, maxThreads, localmem > 0 ? " (SPILLING)" : "");

      // Some kernelNames are compiled more than once under the same exported name (e.g.
      // "carryFused" plain/-DROE=1/-DMUL3=1/...): give each compile its own file rather than
      // letting a later variant silently overwrite an earlier one's dump. KernelCompiler::load()
      // runs CUDA compiles across up to 8 threads, all landing here, so this needs its own lock
      // (unlike the AMD side, which is single-threaded on its backend).
      static mutex dumpMutex;
      static map<string, int> dumpCounts;
      lock_guard<mutex> const lock(dumpMutex);
      int const n = ++dumpCounts[name];
      // In a directory of their own (as the AMD assembly, see KernelCompiler.cpp), not the working directory
      string const outName = "kernel-dump/" + string(name) + (n == 1 ? "" : "_" + to_string(n)) + ".ptx";
      { std::error_code ec; std::filesystem::create_directories("kernel-dump", ec); }
      ofstream out(outName, ios::binary);
      out << (pos != string::npos ? ptx.substr(pos, searchEnd - pos) : ptx);
    }
  }

  if (err) *err = CL_SUCCESS;
  return k;
}

int clReleaseKernel(cl_kernel k) {
  if (k) {
    moduleRelease(k->parentModule);
    delete k;
  }
  return CL_SUCCESS;
}

int clSetKernelArg(cl_kernel k, unsigned pos, size_t size, const void* value) {
  if (!k) return CL_INVALID_KERNEL;

  // Detect cl_mem buffer arguments and convert to CUdeviceptr.
  // In OpenCL, buffer args are set with clSetKernelArg(k, i, sizeof(cl_mem), &memobj).
  // sizeof(cl_mem) == sizeof(void*) == 8 on 64-bit. The value at 'value' is a cl_mem pointer.
  // We need to store the CUdeviceptr (GPU address) instead of the cl_mem (host pointer).
  if (size == sizeof(cl_mem) && value) {
    cl_mem mem = *(cl_mem*)value;
    if (mem) {
      // Look the buffer up and copy its device pointer under the lock: another worker may be
      // creating or releasing buffers concurrently, and a release deletes the _cl_mem.
      CUdeviceptr devPtr = 0;
      bool isBuffer = false;
      {
        std::lock_guard<std::mutex> lock(g_allocatedBuffersMutex);
        if (g_allocatedBuffers.contains(mem)) {
          isBuffer = true;
          devPtr = mem->ptr;
        }
      }
      if (isBuffer) {
        k->setArg(pos, sizeof(CUdeviceptr), &devPtr);
        return CL_SUCCESS;
      }
    }
    // NULL cl_mem → pass a null device pointer
    if (!mem) {
      CUdeviceptr devPtr = 0;
      k->setArg(pos, sizeof(CUdeviceptr), &devPtr);
      return CL_SUCCESS;
    }
  }

  k->setArg(pos, size, value);
  return CL_SUCCESS;
}

// ---- Buffer ----

cl_mem clCreateBuffer(cl_context  /*ctx*/, cl_mem_flags flags, size_t size, void* hostPtr, int* err) {
  auto* buf = new _cl_mem;
  buf->size = size;
  ensureContextCurrent();
  CUresult r{};
  if (flags & CL_MEM_ALLOC_HOST_PTR) {
    // Page-locked host memory, which the copy engine reads and writes directly, so a read on its own stream overlaps the
    // kernels (from ordinary pageable memory cuMemcpyDtoHAsync is effectively synchronous).  clEnqueueMapBuffer returns it.
    r = cuMemHostAlloc(&buf->host, size, 0);
    if (r == CUDA_SUCCESS) { r = cuMemHostGetDevicePointer(&buf->ptr, buf->host, 0); }
    if (r != CUDA_SUCCESS && buf->host) { cuMemFreeHost(buf->host); }
  } else {
    r = cuMemAlloc(&buf->ptr, size);
  }
  if (r != CUDA_SUCCESS) {
    delete buf;
    if (err) *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
    return nullptr;
  }
  // Handle CL_MEM_COPY_HOST_PTR
  if ((flags & CL_MEM_COPY_HOST_PTR) && hostPtr) {
    cuMemcpyHtoD(buf->ptr, hostPtr, size);
  }
  {
    std::lock_guard<std::mutex> lock(g_allocatedBuffersMutex);
    g_allocatedBuffers.insert(buf);
  }
  if (err) *err = CL_SUCCESS;
  return buf;
}

int clReleaseMemObject(cl_mem buf) {
  if (buf) {
    ensureContextCurrent();
    {
      std::lock_guard<std::mutex> lock(g_allocatedBuffersMutex);
      g_allocatedBuffers.erase(buf);
    }
    if (buf->host) { cuMemFreeHost(buf->host); } else { cuMemFree(buf->ptr); }
    delete buf;
  }
  return CL_SUCCESS;
}

// Only CL_MEM_ALLOC_HOST_PTR buffers can be mapped: their host memory stays mapped for their lifetime
void* clEnqueueMapBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking, cl_map_flags  /*flags*/, size_t offset, size_t  /*size*/,
                         unsigned  /*nWaits*/, const cl_event*  /*waits*/, cl_event* event, int* err) {
  if (event) *event = nullptr;
  if (!buf || !buf->host) {
    if (err) *err = CL_INVALID_VALUE;
    return nullptr;
  }
  int const r = blocking ? clResult("clEnqueueMapBuffer", cuStreamSynchronize(q->stream)) : CL_SUCCESS;
  if (err) *err = r;
  return static_cast<char*>(buf->host) + offset;
}

int clEnqueueUnmapMemObject(cl_command_queue  /*q*/, cl_mem  /*buf*/, void*  /*ptr*/, unsigned  /*nWaits*/,
                            const cl_event*  /*waits*/, cl_event* event) {
  if (event) *event = nullptr;
  return CL_SUCCESS;
}

// ---- Command Queue ----

cl_command_queue clCreateCommandQueueWithProperties(cl_context ctx, cl_device_id  /*dev*/,
                                                     const cl_queue_properties* props, int* err) {
  auto* q = new _cl_command_queue;
  q->context = ctx;
  q->profiling = false;

  // Check for profiling flag
  if (props) {
    for (int i = 0; props[i]; i += 2) {
      if (props[i] == CL_QUEUE_PROPERTIES && (props[i+1] & CL_QUEUE_PROFILING_ENABLE)) {
        q->profiling = true;
      }
    }
  }

  // Make sure context is current
  cuCtxSetCurrent(ctx->ctx);
  CUresult const r = cuStreamCreate(&q->stream, CU_STREAM_NON_BLOCKING);
  if (r != CUDA_SUCCESS) {
    logCudaError("cuStreamCreate", r);
    delete q;
    if (err) *err = CL_OUT_OF_RESOURCES;
    return nullptr;
  }
  if (err) *err = CL_SUCCESS;
  return q;
}

// ---- Enqueue operations ----

// One launch for the three paths below. For a kernel whose code waits on
// its predecessor (k->pdl, see clCreateKernel; CUDA 12+, where
// cuLaunchKernelEx exists), the launch carries
// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: this kernel may
// begin once the previous one in the stream signals
// griddepcontrol.launch_dependents (that one's tail overlapping this one's
// prologue), and this kernel's griddepcontrol.wait holds its reads until
// the previous one has completed. Every other kernel is launched as before.
static CUresult launchKernel(cl_kernel k, unsigned numBlocksX, unsigned numBlocksY, unsigned lsX, unsigned lsY,
                             CUstream stream, void** argPtrs) {
#if CUDA_VERSION >= 12000
  if (k->pdl) {
    CUlaunchAttribute attr{};
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config{};
    config.gridDimX = numBlocksX;
    config.gridDimY = numBlocksY;
    config.gridDimZ = 1;
    config.blockDimX = lsX;
    config.blockDimY = lsY;
    config.blockDimZ = 1;
    config.sharedMemBytes = 0;
    config.hStream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cuLaunchKernelEx(&config, k->func, argPtrs, nullptr);
  }
#endif
  return cuLaunchKernel(k->func, numBlocksX, numBlocksY, 1, lsX, lsY, 1, 0, stream, argPtrs, nullptr);
}

int clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, unsigned workDim,
                            const size_t*  /*globalOffset*/, const size_t* globalSize,
                            const size_t* localSize, unsigned  /*nWaits*/,
                            const cl_event*  /*waits*/, cl_event* event) {
  if (!q || !k) return CL_INVALID_VALUE;
  ensureContextCurrent();

  unsigned int const gsX = u32(globalSize[0]);
  unsigned int const lsX = u32(localSize ? localSize[0] : 256);
  unsigned int const numBlocksX = (gsX + lsX - 1) / lsX;
  unsigned int const gsY = u32((workDim > 1) ? globalSize[1] : 1);
  unsigned int const lsY = u32((workDim > 1) ? localSize[1] : 1);
  unsigned int const numBlocksY = (gsY + lsY - 1) / lsY;

  // Build args array
  void* argPtrs[_cl_kernel::MAX_ARGS];
  k->buildArgPointers(argPtrs);

  // Env-gated kernel profiling (PRPLL_PROFILE=1) — takes priority over event profiling
  static bool const doProfile = (getenv("PRPLL_PROFILE") != nullptr);

  // Event handling (skipped when env profiler is active)
  if (!doProfile && event && q->profiling) {
    auto* ev = new _cl_event;
    cuEventCreate(&ev->start, CU_EVENT_DEFAULT);
    cuEventCreate(&ev->end, CU_EVENT_DEFAULT);
    ev->hasTimings = true;
    ev->commandType = CL_COMMAND_NDRANGE_KERNEL;
    cuEventRecord(ev->start, q->stream);
    CUresult const r = launchKernel(k, numBlocksX, numBlocksY, lsX, lsY, q->stream, argPtrs);
    cuEventRecord(ev->end, q->stream);
    *event = ev;
    return clResult("clEnqueueNDRangeKernel", r);
  }
  if (doProfile) {
    static std::map<std::string, double> kTime;
    static std::map<std::string, int> kCount;
    static std::map<std::string, int> kRegs;
    static std::map<std::string, int> kShmem;
    static int totalLaunches = 0;
    static CUevent pStart = nullptr, pEnd = nullptr;
    if (!pStart) { cuEventCreate(&pStart, CU_EVENT_DEFAULT); cuEventCreate(&pEnd, CU_EVENT_DEFAULT); }

    cuEventRecord(pStart, q->stream);
    CUresult const r = launchKernel(k, numBlocksX, numBlocksY, lsX, lsY, q->stream, argPtrs);
    cuEventRecord(pEnd, q->stream);
    cuEventSynchronize(pEnd);
    float ms = 0;
    cuEventElapsedTime(&ms, pStart, pEnd);
    kTime[k->name] += ms;
    kCount[k->name]++;
    if (!kRegs.contains(k->name)) {
      int regs = 0, shmem = 0;
      cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, k->func);
      cuFuncGetAttribute(&shmem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k->func);
      kRegs[k->name] = regs;
      kShmem[k->name] = shmem;
    }
    totalLaunches++;

    if (totalLaunches % 10000 == 0) {
      fprintf(stderr, "\n=== NTT KERNEL PROFILE (%d launches) ===\n", totalLaunches);
      std::vector<std::pair<double, std::string>> sorted;
      double totalMs = 0;
      for (auto& [n, t] : kTime) { sorted.emplace_back(t, n); totalMs += t; }
      std::sort(sorted.rbegin(), sorted.rend());
      for (auto& [t, n] : sorted) {
        fprintf(stderr, "  %6.1f ms (%5.1f%%) %5d calls  avg %.3f ms  regs=%d shmem=%d  %s\n",
                t, 100.0*t/totalMs, kCount[n], t/kCount[n], kRegs[n], kShmem[n], n.c_str());
      }
      fprintf(stderr, "  TOTAL: %.1f ms\n===\n\n", totalMs);
    }
    if (event) *event = nullptr;
    return clResult("clEnqueueNDRangeKernel", r);
  }

  CUresult const r = launchKernel(k, numBlocksX, numBlocksY, lsX, lsY, q->stream, argPtrs);
  if (r != CUDA_SUCCESS) {
    const char* errName = nullptr;
    cuGetErrorName(r, &errName);
    fprintf(stderr, "cuLaunchKernel FAILED for '%s': %s (%d)\n", k->name.c_str(), errName ? errName : "?", (int)r);
  }

  if (event) *event = nullptr;
  return clResult("clEnqueueNDRangeKernel", r);
}

int clEnqueueReadBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking,
                         size_t offset, size_t size, void* ptr,
                         unsigned  /*nWaits*/, const cl_event*  /*waits*/, cl_event* event) {
  // Must use stream-ordered copy because the stream was created with CU_STREAM_NON_BLOCKING,
  // which means cuMemcpyDtoH (NULL stream) won't wait for pending kernels on this stream.
  CUresult r = cuMemcpyDtoHAsync(ptr, buf->ptr + offset, size, q->stream);
  if (r == CUDA_SUCCESS && blocking) {
    r = cuStreamSynchronize(q->stream);
  }
  if (event) *event = nullptr;
  return clResult("clEnqueueReadBuffer", r);
}

int clEnqueueWriteBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking,
                          size_t offset, size_t size, const void* ptr,
                          unsigned  /*nWaits*/, const cl_event*  /*waits*/, cl_event* event) {
  // Must use stream-ordered copy (same reason as clEnqueueReadBuffer above)
  CUresult r = cuMemcpyHtoDAsync(buf->ptr + offset, ptr, size, q->stream);
  if (r == CUDA_SUCCESS && blocking) {
    r = cuStreamSynchronize(q->stream);
  }
  if (event) *event = nullptr;
  return clResult("clEnqueueWriteBuffer", r);
}

int clEnqueueCopyBuffer(cl_command_queue q, cl_mem src, cl_mem dst,
                         size_t srcOffset, size_t dstOffset, size_t size,
                         unsigned  /*nWaits*/, const cl_event*  /*waits*/, cl_event* event) {
  CUresult const r = cuMemcpyDtoDAsync(dst->ptr + dstOffset, src->ptr + srcOffset, size, q->stream);
  if (event) *event = nullptr;
  return clResult("clEnqueueCopyBuffer", r);
}

int clEnqueueFillBuffer(cl_command_queue q, cl_mem buf, const void* pattern,
                         size_t patternSize, size_t offset, size_t size,
                         unsigned  /*nWaits*/, const cl_event*  /*waits*/, cl_event* event) {
  CUresult r;
  if (patternSize == 1) {
    unsigned char val;
    memcpy(&val, pattern, 1);
    r = cuMemsetD8Async(buf->ptr + offset, val, size, q->stream);
  } else if (patternSize == 2) {
    unsigned short val;
    memcpy(&val, pattern, 2);
    r = cuMemsetD16Async(buf->ptr + offset, val, size / 2, q->stream);
  } else if (patternSize == 4) {
    unsigned int val;
    memcpy(&val, pattern, 4);
    r = cuMemsetD32Async(buf->ptr + offset, val, size / 4, q->stream);
  } else if (patternSize % 4 == 0 && size % patternSize == 0) {
    // A pattern of N 32-bit words (Buffer<i64>/<u64>/<double>: N == 2): one
    // strided memset per word writes word i of every pattern-sized slot —
    // pitch = the pattern, width = one element, height = the slot count.
    // Two driver calls instead of a host-side pattern buffer and a copy.
    r = CUDA_SUCCESS;
    size_t const slots = size / patternSize;
    for (size_t i = 0; i < patternSize / 4 && r == CUDA_SUCCESS; ++i) {
      unsigned int word;
      memcpy(&word, static_cast<const unsigned char*>(pattern) + 4 * i, 4);
      r = cuMemsetD2D32Async(buf->ptr + offset + 4 * i, patternSize, word, 1, slots, q->stream);
    }
  } else {
    // Neither a memset width nor a whole number of word-multiple slots: the
    // OpenCL contract has no answer here, and a silent zero-fill (the old
    // fallback) would hand the caller data it did not ask for.
    if (event) *event = nullptr;
    return CL_INVALID_VALUE;
  }
  if (event) *event = nullptr;
  return clResult("clEnqueueFillBuffer", r);
}

int clEnqueueMarkerWithWaitList(cl_command_queue q, unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (nWaits) {
    for (unsigned int i = 0; i < nWaits; ++i) {
      cuStreamWaitEvent(q->stream, waits[i]->end, 0);
    }
  }
  if (event) {
    auto* ev = new _cl_event;
    cuEventCreate(&ev->end, CU_EVENT_DISABLE_TIMING);
    cuEventRecord(ev->end, q->stream);
    ev->commandType = CL_COMMAND_MARKER;
    *event = ev;
  }
  return CL_SUCCESS;
}

int clFlush(cl_command_queue  /*q*/) {
  // CUDA streams auto-flush; no-op
  return CL_SUCCESS;
}

int clFinish(cl_command_queue q) {
  return q ? clResult("clFinish", cuStreamSynchronize(q->stream)) : CL_SUCCESS;
}

// ---- Events ----

int clReleaseEvent(cl_event ev) {
  delete ev;
  return CL_SUCCESS;
}

int clWaitForEvents(unsigned n, const cl_event* events) {
  for (unsigned i = 0; i < n; i++) {
    if (events[i] && events[i]->end) {
      int const err = clResult("clWaitForEvents", cuEventSynchronize(events[i]->end));
      if (err != CL_SUCCESS) { return err; }
    }
  }
  return CL_SUCCESS;
}

int clGetEventInfo(cl_event ev, cl_event_info info, size_t size, void* value, size_t* sizeRet) {
  if (!ev) return CL_INVALID_VALUE;
  if (info == CL_EVENT_COMMAND_EXECUTION_STATUS) {
    int status = CL_COMPLETE;
    if (ev->end) {
      CUresult const r = cuEventQuery(ev->end);
      if (r == CUDA_ERROR_NOT_READY) status = CL_RUNNING;
    }
    if (sizeRet) *sizeRet = sizeof(int);
    if (value && size >= sizeof(int)) memcpy(value, &status, sizeof(int));
  } else if (info == CL_EVENT_COMMAND_TYPE) {
    u32 type = ev->commandType;
    if (sizeRet) *sizeRet = sizeof(u32);
    if (value && size >= sizeof(u32)) memcpy(value, &type, sizeof(u32));
  }
  return CL_SUCCESS;
}

int clGetEventProfilingInfo(cl_event ev, cl_profiling_info info, size_t size, void* value, size_t* sizeRet) {
  if (!ev || !ev->hasTimings) return CL_PROFILING_INFO_NOT_AVAILABLE;

  // CUDA events give elapsed time between two events, not absolute timestamps.
  // We fake absolute timestamps by using a base time.
  u64 timestamp = 0;
  if (info == CL_PROFILING_COMMAND_START || info == CL_PROFILING_COMMAND_SUBMIT ||
      info == CL_PROFILING_COMMAND_QUEUED) {
    timestamp = 0;  // Relative start
  } else if (info == CL_PROFILING_COMMAND_END || info == CL_PROFILING_COMMAND_COMPLETE) {
    float ms = 0;
    cuEventElapsedTime(&ms, ev->start, ev->end);
    timestamp = (u64)(ms * 1e6);  // Convert ms to ns
  }

  if (sizeRet) *sizeRet = sizeof(u64);
  if (value && size >= sizeof(u64)) memcpy(value, &timestamp, sizeof(u64));
  return CL_SUCCESS;
}

// ---- Device info ----

int clGetDeviceInfo(cl_device_id dev, cl_device_info info, size_t size, void* value, size_t* sizeRet) {
  if (!dev) return CL_INVALID_DEVICE;

  switch (info) {
  case CL_DEVICE_NAME: {
    char name[256];
    cuDeviceGetName(name, sizeof(name), dev->dev);
    size_t const len = strlen(name) + 1;
    if (sizeRet) *sizeRet = len;
    if (value && size >= len) memcpy(value, name, len);
    break;
  }
  case CL_DEVICE_VENDOR_ID: {
    // Return NVIDIA vendor ID
    unsigned int vid = 0x10DE;
    if (sizeRet) *sizeRet = sizeof(vid);
    if (value && size >= sizeof(vid)) memcpy(value, &vid, sizeof(vid));
    break;
  }
  case CL_DEVICE_MAX_COMPUTE_UNITS: {
    int units = 0;
    cuDeviceGetAttribute(&units, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev->dev);
    unsigned int val = units;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DEVICE_MAX_CLOCK_FREQUENCY: {
    int mhz = 0;
    cuDeviceGetAttribute(&mhz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev->dev);
    unsigned int val = mhz / 1000;  // kHz to MHz
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DEVICE_MAX_WORK_GROUP_SIZE: {
    int threads = 0;
    cuDeviceGetAttribute(&threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev->dev);
    size_t val = threads;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DEVICE_LOCAL_MEM_SIZE: {
    // Kernels declare their shared memory statically, which is limited to this (48KB) without an opt-in
    int shared = 0;
    cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev->dev);
    u64 val = shared;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: {
    int l2 = 0;
    cuDeviceGetAttribute(&l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev->dev);
    u64 val = l2;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DEVICE_GLOBAL_MEM_SIZE: {
    size_t mem = 0;
    cuDeviceTotalMem(&mem, dev->dev);
    u64 val = mem;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DRIVER_VERSION:
  case CL_DEVICE_VERSION: {
    int ver = 0;
    cuDriverGetVersion(&ver);
    char verStr[64];
    snprintf(verStr, sizeof(verStr), "CUDA %d.%d", ver / 1000, (ver % 1000) / 10);
    size_t const len = strlen(verStr) + 1;
    if (sizeRet) *sizeRet = len;
    if (value && size >= len) memcpy(value, verStr, len);
    break;
  }
  case CL_DEVICE_ERROR_CORRECTION_SUPPORT: {
    int ecc = 0;
    cuDeviceGetAttribute(&ecc, CU_DEVICE_ATTRIBUTE_ECC_ENABLED, dev->dev);
    cl_bool val = ecc;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
    break;
  }
  case CL_DEVICE_BUILT_IN_KERNELS: {
    const char* empty = "";
    if (sizeRet) *sizeRet = 1;
    if (value && size >= 1) memcpy(value, empty, 1);
    break;
  }
  case CL_DEVICE_TOPOLOGY_AMD: {
    // The device's PCIe position in the AMD extension's shape, so `-pci
    // <bus:device.function>` selects a CUDA device the way it selects an AMD
    // one (gpuid.cpp getPosFromBdf → clwrap.cpp getBdfFromDevice). The
    // enumeration ordinal `-device N` names is not stable — CUDA orders
    // FASTEST_FIRST unless CUDA_DEVICE_ORDER says otherwise, and a second
    // card or a driver update can renumber — while the bus id is what
    // nvidia-smi and every launcher already know the card by.
    char bdf[32] = {0};
    if (cuDeviceGetPCIBusId(bdf, sizeof(bdf), dev->dev) != CUDA_SUCCESS) return CL_INVALID_VALUE;
    // "0000:6a:00.0" — domain:bus:device.function; tolerate a missing domain.
    unsigned domain = 0, bus = 0, device = 0, function = 0;
    if (sscanf(bdf, "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4 &&
        sscanf(bdf, "%x:%x.%x", &bus, &device, &function) != 3) {
      return CL_INVALID_VALUE;
    }
    cl_device_topology_amd top{};
    top.pcie.type = CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD;
    top.pcie.bus = (char) bus;
    top.pcie.device = (char) device;
    top.pcie.function = (char) function;
    if (sizeRet) *sizeRet = sizeof(top);
    if (value && size >= sizeof(top)) memcpy(value, &top, sizeof(top));
    break;
  }
  case CL_DEVICE_BOARD_NAME_AMD:
  case CL_DEVICE_PCIE_ID_AMD: {
    // AMD-specific queries with no CUDA counterpart — return failure
    return CL_INVALID_VALUE;
  }
  case CL_DEVICE_GLOBAL_FREE_MEMORY_AMD: {
    size_t freeMem = 0, totalMem = 0;
    cuMemGetInfo(&freeMem, &totalMem);
    // AMD returns in KB
    u64 freeKB = freeMem / 1024;
    if (sizeRet) *sizeRet = sizeof(freeKB);
    if (value && size >= sizeof(freeKB)) memcpy(value, &freeKB, sizeof(freeKB));
    break;
  }
  case CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV: {
    int major = 0;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev->dev);
    if (sizeRet) *sizeRet = sizeof(major);
    if (value && size >= sizeof(major)) memcpy(value, &major, sizeof(major));
    break;
  }
  case CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV: {
    int minor = 0;
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev->dev);
    if (sizeRet) *sizeRet = sizeof(minor);
    if (value && size >= sizeof(minor)) memcpy(value, &minor, sizeof(minor));
    break;
  }
  default:
    return CL_INVALID_VALUE;
  }
  return CL_SUCCESS;
}

int clGetPlatformInfo(cl_platform_id, cl_device_info info, size_t size, void* value, size_t* sizeRet) {
  if (info == CL_PLATFORM_VERSION) {
    const char* ver = "CUDA (via PRPLL CUDA backend)";
    size_t const len = strlen(ver) + 1;
    if (sizeRet) *sizeRet = len;
    if (value && size >= len) memcpy(value, ver, len);
    return CL_SUCCESS;
  }
  return CL_INVALID_VALUE;
}

int clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info info,
                           size_t size, void* value, size_t* sizeRet) {
  if (info == CL_QUEUE_CONTEXT) {
    if (sizeRet) *sizeRet = sizeof(cl_context);
    if (value && size >= sizeof(cl_context)) memcpy(value, &q->context, sizeof(cl_context));
    return CL_SUCCESS;
  }
  return CL_INVALID_VALUE;
}

// ---- Kernel info ----

int clGetKernelInfo(cl_kernel k, cl_kernel_info info, size_t size, void* value, size_t* sizeRet) {
  if (!k) return CL_INVALID_KERNEL;
  if (info == CL_KERNEL_NUM_ARGS) {
    int n = k->numArgs;
    if (sizeRet) *sizeRet = sizeof(n);
    if (value && size >= sizeof(n)) memcpy(value, &n, sizeof(n));
  } else if (info == CL_KERNEL_ATTRIBUTES) {
    const char* empty = "";
    if (sizeRet) *sizeRet = 1;
    if (value && size >= 1) memcpy(value, empty, 1);
  }
  return CL_SUCCESS;
}

int clGetKernelArgInfo(cl_kernel  /*k*/, unsigned pos, cl_kernel_arg_info info,
                        size_t size, void* value, size_t* sizeRet) {
  if (info == CL_KERNEL_ARG_NAME) {
    char name[32];
    snprintf(name, sizeof(name), "arg%u", pos);
    size_t const len = strlen(name) + 1;
    if (sizeRet) *sizeRet = len;
    if (value && size >= len) memcpy(value, name, len);
  }
  return CL_SUCCESS;
}

int clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id  /*dev*/, cl_kernel_work_group_info info,
                              size_t size, void* value, size_t* sizeRet) {
  if (!k) return CL_INVALID_KERNEL;
  ensureContextCurrent();
  if (info == CL_KERNEL_COMPILE_WORK_GROUP_SIZE) {
    // Return the __launch_bounds__ value parsed from source during clCreateKernel.
    // This matches OpenCL's CL_KERNEL_COMPILE_WORK_GROUP_SIZE which returns reqd_work_group_size.
    // Previously we used CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK which returns the hardware max
    // based on register/shared memory usage — NOT the declared group size. This caused wrong
    // block sizes for every kernel (e.g., tailMul expected 64 threads but got 1024).
    int const wgSize = k->reqWorkGroupSize > 0 ? k->reqWorkGroupSize : 256;
    size_t wgs[3] = { (size_t)wgSize, 1, 1 };
    if (sizeRet) *sizeRet = sizeof(wgs);
    if (value && size >= sizeof(wgs)) memcpy(value, wgs, sizeof(wgs));
  } else if (info == CL_KERNEL_WORK_GROUP_SIZE) {
    // The largest block the compiled kernel can be launched with.  Register use can make this smaller than
    // the __launch_bounds__ value (e.g. 768 for a 1024-thread carryFused).
    int maxThreads = 0;
    cuFuncGetAttribute(&maxThreads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, k->func);
    size_t const val = maxThreads;
    if (sizeRet) *sizeRet = sizeof(val);
    if (value && size >= sizeof(val)) memcpy(value, &val, sizeof(val));
  }
  return CL_SUCCESS;
}

// ---- SVM (not used but must exist) ----

void* clSVMAlloc(cl_context, cl_svm_mem_flags, size_t size, unsigned) {
  CUdeviceptr ptr;
  ensureContextCurrent();
  cuMemAlloc(&ptr, size);
  return (void*)(uintptr_t)ptr;
}

void clSVMFree(cl_context, void* ptr) {
  ensureContextCurrent();
  cuMemFree((CUdeviceptr)(uintptr_t)ptr);
}

int clSetKernelArgSVMPointer(cl_kernel k, unsigned pos, const void* ptr) {
  auto dp = (CUdeviceptr)(uintptr_t)ptr;
  k->setArg(pos, sizeof(dp), &dp);
  return CL_SUCCESS;
}

} // extern "C"

KernelResources cudaKernelResources(cl_kernel k) {
  ensureContextCurrent();
  KernelResources r{};
  cuFuncGetAttribute(&r.regs, CU_FUNC_ATTRIBUTE_NUM_REGS, k->func);
  cuFuncGetAttribute(&r.localBytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, k->func);
  cuFuncGetAttribute(&r.sharedBytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k->func);
  r.threads = k->reqWorkGroupSize;
  return r;
}

CudaSmLimits cudaSmLimits() {
  ensureContextCurrent();
  CUdevice dev{};
  cuCtxGetDevice(&dev);
  CudaSmLimits m{};
  cuDeviceGetAttribute(&m.regsPerSM, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, dev);
  cuDeviceGetAttribute(&m.regsPerBlock, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, dev);
  cuDeviceGetAttribute(&m.maxThreadsPerSM, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev);
  cuDeviceGetAttribute(&m.sharedPerSM, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev);
#if CUDA_VERSION >= 11000
  cuDeviceGetAttribute(&m.maxBlocksPerSM, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, dev);
  cuDeviceGetAttribute(&m.reservedSharedPerBlock, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, dev);
  cuDeviceGetAttribute(&m.maxPersistingL2, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev);
#endif
  if (m.maxBlocksPerSM <= 0) { m.maxBlocksPerSM = 16; }   // the smallest limit of any architecture since Kepler
  return m;
}

// Register limits are not NVRTC options: NVRTC accepts --maxrregcount without warning, but the CUBIN its ptxas builds ignores it
// (verified on CUDA 13.0: requesting 24 regs for carryFused still yields 64).  The driver JIT does honor PTX performance directives,
// so the limit is added to this kernel's entry in the PTX -- .maxnreg for a register count, .minnctapersm for the launch bounds
// minimum blocks per SM -- and the module is reloaded from the PTX through the JIT.  Only the named kernel's entry is changed.
// Done after compiling and after the kernel cache, so that a kernel compiles (and is cached) once whatever its register limit.
// smemSpill adds .pragma "enable_smem_spilling" (ptxas from CUDA 13.0, sm_75 and up): the registers the limit makes ptxas spill go
// to the block's shared memory, as far as there is room, instead of local memory.  If the JIT rejects it, the kernel is loaded without.

// Compile modified register directives with the same toolkit as NVRTC.  Used only when the program was loaded from NVRTC's CUBIN: when
// the driver rejected that CUBIN, or there was none (PTX_VERSION, PRPLL_PTX_ONLY), it rejects this one too (an older driver
// reports CUDA_ERROR_INVALID_IMAGE), and the driver's JIT compiles the PTX as before.  Only static CUDA builds (NVPTXCOMPILER) have it:
// a bundled NVRTC can be newer than the driver's JIT, while a dynamic build uses the installed NVRTC and stays small.
#if !NVPTXCOMPILER
static bool compileLimitedPtx(const string&, string&) { return false; }
#else
static bool compileLimitedPtx(const string& ptx, string& cubin) {
  CUdevice dev;
  int major = 0, minor = 0;
  if (cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) return false;
  nvPTXCompilerHandle compiler = nullptr;
  nvPTXCompileResult rc = nvPTXCompilerCreate(&compiler, ptx.size(), ptx.data());
  if (rc != NVPTXCOMPILE_SUCCESS) return false;
  string arch = "--gpu-name=sm_" + to_string(major * 10 + minor);
  const char* opts[] = {arch.c_str(), "--opt-level=3"};
  rc = nvPTXCompilerCompile(compiler, 2, opts);
  size_t size = 0;
  if (rc == NVPTXCOMPILE_SUCCESS) rc = nvPTXCompilerGetCompiledProgramSize(compiler, &size);
  if (rc == NVPTXCOMPILE_SUCCESS) {
    cubin.resize(size);
    rc = nvPTXCompilerGetCompiledProgram(compiler, cubin.data());
  }
  if (rc != NVPTXCOMPILE_SUCCESS) {
    cubin.clear();
    if (nvPTXCompilerGetErrorLogSize(compiler, &size) == NVPTXCOMPILE_SUCCESS && size) {
      string errors(size, '\0');
      if (nvPTXCompilerGetErrorLog(compiler, errors.data()) == NVPTXCOMPILE_SUCCESS)
        fprintf(stderr, "PTX compiler for register limit: %s\n", errors.c_str());
    }
  }
  nvPTXCompilerDestroy(&compiler);
  return rc == NVPTXCOMPILE_SUCCESS;
}
#endif

bool cudaSetKernelRegLimit(cl_program prog, const char* kernelName, int maxRegs, int minBlocks, bool smemSpill) {
  if (!prog || !prog->moduleLoaded || (maxRegs <= 0 && minBlocks <= 0)) { return false; }
  ensureContextCurrent();
  string& ptx = prog->ptx;
  size_t const entry = ptx.find(".entry "s + kernelName + "(");
  if (entry == string::npos) { return false; }
  // The performance directives sit between the entry's parameter list and its body.
  size_t const body = ptx.find('{', entry);
  size_t const maxntid = ptx.find(".maxntid ", entry);
  if (body == string::npos || maxntid == string::npos || maxntid > body) { return false; }
  string const directive = maxRegs > 0 ? ".maxnreg " + to_string(maxRegs) + "\n" : ".minnctapersm " + to_string(minBlocks) + "\n";
  string const pragma = "\n.pragma \"enable_smem_spilling\";";
  if (smemSpill) { ptx.insert(body + 1, pragma); }     // the pragma goes first in the entry's body
  ptx.insert(maxntid, directive);

  bool const fromCubin = !prog->cubin.empty();
  prog->cubin.clear();
  moduleRelease(prog->module);   // the program's reference; kernels already created from it keep theirs
  prog->module = nullptr;
  prog->moduleLoaded = false;
  char jitErrorLog[8192] = {};
  CUjit_option jitOpts[] = { CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_ERROR_LOG_BUFFER };
  void* jitOptVals[] = { (void*)(size_t)sizeof(jitErrorLog), (void*)jitErrorLog };
  if (fromCubin) { compileLimitedPtx(ptx, prog->cubin); }
  CUresult r = loadModule(prog, 2, jitOpts, jitOptVals);
  if (r != CUDA_SUCCESS && smemSpill) {
    fprintf(stderr, "%s: the JIT rejected enable_smem_spilling, loading it without (%s)\n", kernelName, jitErrorLog);
    ptx.erase(ptx.find(pragma, entry + directive.size()), pragma.size());
    jitErrorLog[0] = 0;
    if (fromCubin) { compileLimitedPtx(ptx, prog->cubin); }
    r = loadModule(prog, 2, jitOpts, jitOptVals);
  }
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "cuModuleLoadData for %s with maxnreg %d minnctapersm %d failed: %d %s\n", kernelName, maxRegs, minBlocks, (int)r, jitErrorLog);
    return false;
  }
  prog->moduleLoaded = true;
  moduleRetain(prog->module);    // program owns one reference
  return true;
}

// C++ linkage — must be outside the extern "C" block above.

bool cudaHasNttCompileModes() {
  static bool const supported=[] {
    int major=0, minor=0;
    return nvrtcVersion(&major,&minor)==NVRTC_SUCCESS && (major>13 || (major==13 && minor>=2));
  }();
  return supported;
}

// Set L1 cache configuration
void cudaSetL1Config(int x) {
  ensureContextCurrent();
  cuCtxSetCacheConfig (x == 0 ? CU_FUNC_CACHE_PREFER_NONE :            // no preference for shared memory or L1 (default)
                       x == 1 ? CU_FUNC_CACHE_PREFER_SHARED :          // prefer larger shared memory and smaller L1 cache
                       x == 2 ? CU_FUNC_CACHE_PREFER_L1 :              // prefer larger L1 cache and smaller shared memory
                       CU_FUNC_CACHE_PREFER_EQUAL);                    // prefer equal sized L1 cache and shared memory
}

// Set L2 cache persistence for multiple read-only buffers on the given stream.
// Computes the minimum address span covering all buffers, then sets one access policy
// window with hitRatio sized so that only the actual buffer bytes get persisting treatment,
// not the gaps between non-contiguous allocations.
#if CUDA_VERSION >= 11000
void cudaSetL2Persistent(cl_command_queue q, const std::vector<cl_mem>& buffers, int ratio, int base) {
  if (!q) return;

  // Find address span and total data size
  CUdeviceptr minAddr = ~(CUdeviceptr)0;
  CUdeviceptr maxAddr = 0;
  size_t totalDataBytes = 0;

  for (auto buf : buffers) {
    if (!buf || buf->size == 0) continue;
    CUdeviceptr const lo = buf->ptr;
    CUdeviceptr const hi = buf->ptr + buf->size;
    minAddr = std::min(lo, minAddr);
    maxAddr = std::max(hi, maxAddr);
    totalDataBytes += buf->size;
  }

  if (totalDataBytes == 0 || maxAddr <= minAddr) return;

  auto spanBytes = (size_t)(maxAddr - minAddr);

  // Query the device's max access policy window size
  int maxWindowSize = 0;
  CUdevice device;
  if (cuCtxGetDevice(&device) != CUDA_SUCCESS) return;
  cuDeviceGetAttribute(&maxWindowSize, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, device);
  if (maxWindowSize <= 0) return;
  if (maxWindowSize > 0 && std::cmp_greater(spanBytes, maxWindowSize)) {
    fprintf(stderr, "L2 persist: span %zuMB exceeds max window %dMB, clamping\n",
            spanBytes / (1024*1024), maxWindowSize / (1024*1024));
    spanBytes = maxWindowSize;
  }

  // hitRatio = actual data / window span. This way only the real buffer data gets
  // persisting treatment, and any gaps between allocations get streaming treatment.
  float hitRatio = (float)totalDataBytes / (float)spanBytes;
  hitRatio = std::min(hitRatio, 1.0f);

  CUstreamAttrValue attr;
  memset(&attr, 0, sizeof(attr));
  attr.accessPolicyWindow.base_ptr = (void*)(uintptr_t)minAddr;
  attr.accessPolicyWindow.num_bytes = spanBytes;
  if (base>0) {
    const auto half=(spanBytes/2)&~size_t(127);
    if(base==2)attr.accessPolicyWindow.base_ptr=(void*)(uintptr_t)(minAddr+half);
    if(base==3)attr.accessPolicyWindow.base_ptr=(void*)(uintptr_t)(minAddr+half/2);
    if(base==4)attr.accessPolicyWindow.base_ptr=(void*)(uintptr_t)(minAddr+half+half/2);
    attr.accessPolicyWindow.num_bytes=base<4?half:spanBytes-half-half/2;
  }
  attr.accessPolicyWindow.hitRatio = ratio ? float(std::abs(ratio))*.01f : hitRatio;
  attr.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
  attr.accessPolicyWindow.missProp = ratio<0 ? CU_ACCESS_PROPERTY_NORMAL:CU_ACCESS_PROPERTY_STREAMING;

  CUresult const r = cuStreamSetAttribute(q->stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "L2 persist: cuStreamSetAttribute failed (%d)\n", (int)r);
  } else if (prpll_verbose) {
    fprintf(stderr, "L2 persist: window %zuMB (%.1f%% hit ratio), %zuMB actual data, %zu buffers\n",
            spanBytes / (1024*1024), hitRatio * 100.0f, totalDataBytes / (1024*1024),
            buffers.size());
  }
}
#else
void cudaSetL2Persistent(cl_command_queue, const std::vector<cl_mem>&,int,int) {}
#endif

// Reserve a fraction of the device's max persisting L2 cache size for the current context.
// The CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW's CU_ACCESS_PROPERTY_PERSISTING hint only takes
// effect up to whatever this context limit allows; without raising it the driver's own (usually
// much smaller) default applies, silently capping how much of a "persisting" window actually
// gets persisting treatment. pct is clamped to [0, 100].
#if CUDA_VERSION >= 11000
void cudaSetL2PersistLimit(int pct) {
  ensureContextCurrent();

  int maxPersist = 0;
  CUdevice device;
  if (cuCtxGetDevice(&device) != CUDA_SUCCESS) return;
  cuDeviceGetAttribute(&maxPersist, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, device);
  if (maxPersist <= 0) return;

  pct = std::clamp(pct, 0, 100);
  size_t const target = (size_t)maxPersist * pct / 100;

  CUresult const r = cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, target);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "L2 persist limit: cuCtxSetLimit failed (%d)\n", (int)r);
  } else if (prpll_verbose) {
    fprintf(stderr, "L2 persist limit: reserved %zuMB of %dMB max (%d%%)\n",
            target / (1024*1024), maxPersist / (1024*1024), pct);
  }
}
void cudaResetL2ForTune() {
  ensureContextCurrent();
  cudaSetL2PersistLimit(0);
  // Unsupported devices have no persisting cache to reset.
  CUdevice device;
  int maxPersist = 0;
  if (cuCtxGetDevice(&device) == CUDA_SUCCESS &&
      cuDeviceGetAttribute(&maxPersist, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, device) == CUDA_SUCCESS && maxPersist > 0) {
    CUresult const r = cuCtxResetPersistingL2Cache();
    if (r != CUDA_SUCCESS) throw std::string("Cannot reset persisting L2 cache for tuning");
  }
}
#else
void cudaSetL2PersistLimit(int) {}
void cudaResetL2ForTune() {}
#endif


// OpenCL-like extensions invented to provide a clean interface to some nVidia CUDA features

// Interface to nVidia CUDA graphs feature

bool clIsGraphSupported(cl_device_id dev) {
  int major = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev->dev);
  return (major >= 6);
}

int clGraphBeginRecording(cl_command_queue q) {
  ensureContextCurrent();
  CUresult r = cuStreamBeginCapture(q->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
  return clResult("clGraphBeginRecording", r);
}

int clGraphEndRecording(cl_command_queue q, cl_graph* graph) {
  ensureContextCurrent();
  auto* g = new _cl_graph;
  g->queue = q;
  CUresult r = cuStreamEndCapture(q->stream, &g->graph);
#if CUDA_VERSION >= 12000
  if (r == CUDA_SUCCESS) r = cuGraphInstantiate(&g->graphExec, g->graph, 0);
#elif CUDA_VERSION >= 11040
  if (r == CUDA_SUCCESS) r = cuGraphInstantiateWithFlags(&g->graphExec, g->graph, 0);
#else
  if (r == CUDA_SUCCESS) r = cuGraphInstantiate(&g->graphExec, g->graph, nullptr, nullptr, 0);
#endif
  if (r == CUDA_SUCCESS) {
    size_t n = 0;
    if (cuGraphGetNodes(g->graph, nullptr, &n) == CUDA_SUCCESS && n) {
      std::vector<CUgraphNode> nodes(n);
      if (cuGraphGetNodes(g->graph, nodes.data(), &n) == CUDA_SUCCESS) {
        for (size_t i = 0; i < n; ++i) {
          CUgraphNodeType type;
          if (cuGraphNodeGetType(nodes[i], &type) == CUDA_SUCCESS &&
              (type == CU_GRAPH_NODE_TYPE_KERNEL || type == CU_GRAPH_NODE_TYPE_MEMCPY || type == CU_GRAPH_NODE_TYPE_MEMSET)) {
            ++g->kernels;
          }
        }
      }
    }
  }
  *graph = g;
  return clResult("clGraphEndRecording", r);
}

int clGraphLaunch(cl_graph graph) {
  ensureContextCurrent();
  CUresult r = cuGraphLaunch(graph->graphExec, graph->queue->stream);
  return clResult("clGraphLaunch", r);
}


#if CUDA_VERSION >= 12030
// Only accept the fully waited, seven-kernel two-field squaring graph. Its
// carry kernel waits for both middle-outs, each of which waits for its tail,
// and each tail waits for its middle-in. Thus carry's input wait establishes
// completion of all six preceding nodes before it reads either CRT component.
static CUresult repeatPDLChain(CUstream stream, CUgraph original, CUgraph target, unsigned count, int priorityMode, int creationOrder, bool* applied) {
  *applied = false;
  size_t n = 0, e = 0;
  CUresult r = cuGraphGetNodes(original, nullptr, &n);
  // Three independent streams yield ten nodes. Flatten only on request,
  // and only if the exact, full-completion dependency graph is captured.
  const bool triple = n == 10 && (creationOrder != 0 || priorityMode != 0);
  if (r != CUDA_SUCCESS || (n != 7 && !triple)) return r;
  vector<CUgraphNode> nodes(n);
  r = cuGraphGetNodes(original, nodes.data(), &n);
  if (r != CUDA_SUCCESS) return r;
  map<string, CUgraphNode> named;
  map<CUgraphNode, string> names;
  map<CUgraphNode, CUDA_KERNEL_NODE_PARAMS> params;
  for (auto node : nodes) {
    CUgraphNodeType type;
    r = cuGraphNodeGetType(node, &type);
    if (r != CUDA_SUCCESS) return r;
    if (type != CU_GRAPH_NODE_TYPE_KERNEL) return CUDA_SUCCESS;
    CUDA_KERNEL_NODE_PARAMS p{};
    r = cuGraphKernelNodeGetParams(node, &p);
    if (r != CUDA_SUCCESS) return r;
    const char* name = nullptr;
    r = cuFuncGetName(&name, p.func);
    if (r != CUDA_SUCCESS) return r;
    if (!name) return CUDA_SUCCESS;
    // Use one two-field topology description for the 32+61 and 31+61
    // graphs. Only the scheduling label changes. The captured function,
    // its parameters, all kernel attributes and every edge are retained.
    string label(name);
    if (!triple && (creationOrder || priorityMode) &&
        (label=="fftMiddleIn" || label=="tailSquare" || label=="fftMiddleOut")) label+="GF31";
    if (named.count(label)) return CUDA_SUCCESS;
    named[label]=node; names[node]=label; params[node]=p;
  }
  vector<pair<string,string>> expected = {
    {"fftMiddleInGF31","tailSquareGF31"}, {"tailSquareGF31","fftMiddleOutGF31"},
    {"fftMiddleOutGF31","carryFused"}, {"fftMiddleInGF61","tailSquareGF61"},
    {"tailSquareGF61","fftMiddleOutGF61"}, {"fftMiddleOutGF61","carryFused"}};
  if (triple) {
    expected.emplace_back("fftMiddleIn", "tailSquare");
    expected.emplace_back("tailSquare", "fftMiddleOut");
    expected.emplace_back("fftMiddleOut", "carryFused");
  }
  for (auto const& edge : expected)
    if (!named.count(edge.first) || !named.count(edge.second)) return CUDA_SUCCESS;
  r = cuGraphGetEdges_v2(original, nullptr, nullptr, nullptr, &e);
  if (r != CUDA_SUCCESS) return r;
  if (e != expected.size()) return CUDA_SUCCESS;
  vector<CUgraphNode> from(e), to(e);
  vector<CUgraphEdgeData> data(e);
  r = cuGraphGetEdges_v2(original, from.data(), to.data(), data.data(), &e);
  if (r != CUDA_SUCCESS) return r;
  vector<pair<string,string>> actual;
  // A linked FP32/GF31 grid and a GF61 grid give two ordinary
  // chains. Require exact edge types, including both completion
  // dependencies into carryFused, before flattening the graph.
  const bool ordinaryPair = n==7 && e==6 && (creationOrder!=0 || priorityMode!=0) &&
        data[0].type==CU_GRAPH_DEPENDENCY_TYPE_DEFAULT;
  for (size_t k = 0; k < e; ++k) {
    actual.emplace_back(names.at(from[k]), names.at(to[k]));
    if (triple || ordinaryPair) {
      if (data[k].type != CU_GRAPH_DEPENDENCY_TYPE_DEFAULT || data[k].from_port != 0 || data[k].to_port != 0)
        return CUDA_SUCCESS;
    } else if (data[k].type != CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC ||
               data[k].from_port != CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC || data[k].to_port != 0)
      return CUDA_SUCCESS;
  }
  auto sortedExpected = expected;
  sort(actual.begin(), actual.end()); sort(sortedExpected.begin(), sortedExpected.end());
  if (actual != sortedExpected) return CUDA_SUCCESS;
  if (priorityMode < 0 || priorityMode > 415 || priorityMode%100 > 15 || creationOrder < 0 || creationOrder > 3)
    return CUDA_ERROR_INVALID_VALUE;
  if (!triple && !ordinaryPair && priorityMode > 5) return CUDA_SUCCESS;
  const int policy=priorityMode/100;
  priorityMode%=100;
  CUstreamAttrValue attr{};
  if (policy) {
    r=cuStreamGetAttribute(stream,CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,&attr);
    if (r!=CUDA_SUCCESS) return r;
    log("Graph L2 policy %d, %zu bytes at %.3f\n",policy,attr.accessPolicyWindow.num_bytes,
        (double)attr.accessPolicyWindow.hitRatio);
  }
  int leastPriority = 0, greatestPriority = 0;
  r = cuCtxGetStreamPriorityRange(&leastPriority, &greatestPriority);
  if (r != CUDA_SUCCESS) return r;
  if (creationOrder) {
    vector<string> sequence;
    if (creationOrder == 1) sequence = {"fftMiddleInGF61","tailSquareGF61","fftMiddleOutGF61",
                                      "fftMiddleInGF31","tailSquareGF31","fftMiddleOutGF31","carryFused"};
    if (creationOrder == 2) sequence = {"fftMiddleInGF61","fftMiddleInGF31","tailSquareGF61",
                                      "tailSquareGF31","fftMiddleOutGF61","fftMiddleOutGF31","carryFused"};
    if (creationOrder == 3) sequence = {"fftMiddleInGF31","fftMiddleInGF61","tailSquareGF31",
                                      "tailSquareGF61","fftMiddleOutGF31","fftMiddleOutGF61","carryFused"};
    if (triple) {
      if (creationOrder == 1) sequence = {"fftMiddleInGF61","tailSquareGF61","fftMiddleOutGF61",
                                        "fftMiddleInGF31","tailSquareGF31","fftMiddleOutGF31",
                                        "fftMiddleIn","tailSquare","fftMiddleOut","carryFused"};
      if (creationOrder == 2) sequence = {"fftMiddleInGF61","fftMiddleInGF31","fftMiddleIn",
                                        "tailSquareGF61","tailSquareGF31","tailSquare",
                                        "fftMiddleOutGF61","fftMiddleOutGF31","fftMiddleOut","carryFused"};
      if (creationOrder == 3) sequence = {"fftMiddleIn","fftMiddleInGF31","fftMiddleInGF61",
                                        "tailSquare","tailSquareGF31","tailSquareGF61",
                                        "fftMiddleOut","fftMiddleOutGF31","fftMiddleOutGF61","carryFused"};
    }
    nodes.clear();
    for (auto const& name : sequence) nodes.push_back(named.at(name));
  }
  log("Graph scheduling: priority=%d order=%d range=%d..%d\n",
      priorityMode, creationOrder, greatestPriority, leastPriority);
  // Middle-in kernels in this research build now wait before ANY input read,
  // including FFT3161. A new iteration can prepare early, but cannot consume
  // the shared in-place buffer until the preceding carry has fully completed.
  CUgraphNode previousCarry = nullptr;
  for (unsigned i = 0; i < count; ++i) {
    map<CUgraphNode, CUgraphNode> copies;
    for (auto node : nodes) {
      CUgraphNode copy = nullptr;
      r = cuGraphAddKernelNode(&copy, target, nullptr, 0, &params.at(node));
      if (r != CUDA_SUCCESS) return r;
      r = cuGraphKernelNodeCopyAttributes(copy, node);
      if (r != CUDA_SUCCESS) return r;
      auto const& name = names.at(node);
      if (policy) {
        CUkernelNodeAttrValue v{};
        bool keep=policy==1 || (policy==2 && (name.ends_with("GF61") || name=="carryFused")) ||
            (policy==3 && name=="carryFused");
        if(keep) v.accessPolicyWindow=attr.accessPolicyWindow;
        r=cuGraphKernelNodeSetAttribute(copy,CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW,&v);
        if(r!=CUDA_SUCCESS)return r;
      }
      if (priorityMode) {
        bool const selected = (priorityMode == 1 && name.ends_with("GF61")) ||
            (priorityMode == 2 && name.ends_with("GF31")) ||
            (priorityMode == 3 && name == "carryFused") ||
            (priorityMode == 4 && name.starts_with("fftMiddleOut")) ||
            (priorityMode == 5 && name == "tailSquareGF61") ||
            (priorityMode == 6 && name.starts_with("tailSquare")) ||
            (priorityMode == 7 && name.starts_with("fftMiddleIn")) ||
            (priorityMode == 8 && name == "fftMiddleInGF61") ||
            (priorityMode == 9 && name == "fftMiddleOutGF61") ||
            (priorityMode == 10 && name == "tailSquareGF31") ||
            (priorityMode == 11 && name.ends_with("GF61") && name != "fftMiddleOutGF61") ||
            (priorityMode == 12 && name.ends_with("GF61") && name != "fftMiddleInGF61") ||
            (priorityMode == 13 && name.ends_with("GF61") && name != "tailSquareGF61") ||
            (priorityMode == 14 && !name.ends_with("GF61") && !name.ends_with("GF31"));
        CUkernelNodeAttrValue priority{};
        priority.priority = selected ? greatestPriority : leastPriority;
        if(priorityMode==15) priority.priority=name.ends_with("GF61") ? greatestPriority :
            name.ends_with("GF31") ? (greatestPriority+leastPriority)/2 : leastPriority;
        r = cuGraphKernelNodeSetAttribute(copy, CU_KERNEL_NODE_ATTRIBUTE_PRIORITY, &priority);
        if (r != CUDA_SUCCESS) return r;
        CUkernelNodeAttrValue observed{};
        r = cuGraphKernelNodeGetAttribute(copy, CU_KERNEL_NODE_ATTRIBUTE_PRIORITY, &observed);
        if (r != CUDA_SUCCESS) return r;
        if (observed.priority != priority.priority) return CUDA_ERROR_INVALID_VALUE;
      }
      copies[node] = copy;
    }
    vector<CUgraphNode> cf, ct;
    for (size_t k = 0; k < e; ++k) { cf.push_back(copies.at(from[k])); ct.push_back(copies.at(to[k])); }
    r = cuGraphAddDependencies_v2(target, cf.data(), ct.data(), data.data(), e);
    if (r != CUDA_SUCCESS) return r;
    if (triple && previousCarry) {
      // Every field of the next square reads carryFused's output. These
      // edges use ordinary completion even on a device that supports PDL.
      CUgraphNode predecessors[3] = {previousCarry, previousCarry, previousCarry};
      CUgraphNode successors[3] = {copies.at(named.at("fftMiddleIn")),
                                    copies.at(named.at("fftMiddleInGF31")),
                                    copies.at(named.at("fftMiddleInGF61"))};
      CUgraphEdgeData links[3]{};
      r = cuGraphAddDependencies_v2(target, predecessors, successors, links, 3);
      if (r != CUDA_SUCCESS) return r;
    } else if (previousCarry) {
      CUgraphNode predecessors[2] = {previousCarry,previousCarry};
      CUgraphNode successors[2] = {copies.at(named.at("fftMiddleInGF31")), copies.at(named.at("fftMiddleInGF61"))};
      CUgraphEdgeData links[2]{};
      if (!ordinaryPair) for (auto& link : links) {
        link.type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC;
        link.from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC;
      }
      r = cuGraphAddDependencies_v2(target, predecessors, successors, links, 2);
      if (r != CUDA_SUCCESS) return r;
    }
    previousCarry = copies.at(named.at("carryFused"));
  }
  *applied = true;
  if (triple) log("Three-field graph: %u iterations, %u kernels, %u ordinary edges\n",
                  count, 10*count, 12*count-3);
  else if (ordinaryPair) log("Two-field graph: %u iterations, %u kernels, %u ordinary edges\n",
                      count, 7*count, 8*count-2);
  else log("PDL chain: %u iterations, %u kernel nodes, %u edges, both next middle-ins wait for full carry completion\n",
      count, 7*count, 8*count-2);
  return CUDA_SUCCESS;
}
#endif

int clGraphRepeat(cl_graph original, unsigned count, int priorityMode, int creationOrder, cl_graph* result) {
  ensureContextCurrent();
  *result = nullptr;
  if (!original || count < 2 || count > 256) return CL_INVALID_VALUE;
  if (priorityMode == -1) priorityMode = 0;
  if (creationOrder == -1) creationOrder = 0;
  if (priorityMode < 0 || priorityMode > 415 || priorityMode%100 > 15 || creationOrder < 0 || creationOrder > 3) return CL_INVALID_VALUE;
  auto* g = new _cl_graph;
  g->queue = original->queue;
  CUresult r = cuGraphCreate(&g->graph, 0);
  bool chainApplied = false;
#if CUDA_VERSION >= 12030
  if ((priorityMode || creationOrder) && r == CUDA_SUCCESS) r = repeatPDLChain(original->queue->stream, original->graph, g->graph, count, priorityMode, creationOrder, &chainApplied);
#endif
  if (!chainApplied && r == CUDA_SUCCESS) {
    CUgraphNode previous = nullptr;
    for (unsigned i = 0; i < count && r == CUDA_SUCCESS; ++i) {
      CUgraphNode current = nullptr;
      // A dependency on the preceding child orders every squaring's complete
      // graph, including the join from the auxiliary NTT stream.
      r = cuGraphAddChildGraphNode(&current, g->graph, i ? &previous : nullptr, i ? 1 : 0, original->graph);
      previous = current;
    }
  }
#if CUDA_VERSION >= 12000
  unsigned long long const flags = chainApplied && priorityMode ? CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY : 0;
  if (r == CUDA_SUCCESS) r = cuGraphInstantiate(&g->graphExec, g->graph, flags);
#elif CUDA_VERSION >= 11040
  if (r == CUDA_SUCCESS) r = cuGraphInstantiateWithFlags(&g->graphExec, g->graph, 0);
#else
  if (r == CUDA_SUCCESS) r = cuGraphInstantiate(&g->graphExec, g->graph, nullptr, nullptr, 0);
#endif
  if (r != CUDA_SUCCESS) { delete g; return clResult("clGraphRepeat", r); }
  g->kernels = count * original->kernels;
  *result = g;
  return CL_SUCCESS;
}

unsigned clGraphKernelCount(cl_graph graph) { return graph ? graph->kernels : 0; }

int clReleaseGraph(cl_graph graph) {
  delete graph;
  return CL_SUCCESS;
}
