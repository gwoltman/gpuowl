// Copyright (C) 2017-2024 Mihai Preda.

#include "File.h"
#include "clwrap.h"
#include "fs.h"

#include <cmath>
#include <cstdio>
#include <cassert>
#include <string>
#include <new>
#include <memory>
#include <vector>
#include <array>
#include <chrono>
#include <random>
#include <atomic>
#include <sstream>
#include <algorithm>
#include <map>
#include <mutex>

using namespace std;

// starting at 0 to -70
static array<string, 71> ERR_MES = {
"SUCCESS", "DEVICE_NOT_FOUND", "DEVICE_NOT_AVAILABLE", "COMPILER_NOT_AVAILABLE",
"MEM_OBJECT_ALLOCATION_FAILURE", "OUT_OF_RESOURCES", "OUT_OF_HOST_MEMORY", "PROFILING_INFO_NOT_AVAILABLE",
"MEM_COPY_OVERLAP", "IMAGE_FORMAT_MISMATCH", "IMAGE_FORMAT_NOT_SUPPORTED", "BUILD_PROGRAM_FAILURE",
"MAP_FAILURE", "MISALIGNED_SUB_BUFFER_OFFSET", "EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST", "COMPILE_PROGRAM_FAILURE",
"LINKER_NOT_AVAILABLE", "LINK_PROGRAM_FAILURE", "DEVICE_PARTITION_FAILED", "KERNEL_ARG_INFO_NOT_AVAILABLE",
"", "", "", "", "", "", "", "", "", "",
"INVALID_VALUE", "INVALID_DEVICE_TYPE", "INVALID_PLATFORM", "INVALID_DEVICE",
"INVALID_CONTEXT", "INVALID_QUEUE_PROPERTIES", "INVALID_COMMAND_QUEUE", "INVALID_HOST_PTR",
"INVALID_MEM_OBJECT", "INVALID_IMAGE_FORMAT_DESCRIPTOR", "INVALID_IMAGE_SIZE", "INVALID_SAMPLER",
"INVALID_BINARY", "INVALID_BUILD_OPTIONS", "INVALID_PROGRAM", "INVALID_PROGRAM_EXECUTABLE",
"INVALID_KERNEL_NAME", "INVALID_KERNEL_DEFINITION", "INVALID_KERNEL", "INVALID_ARG_INDEX",
"INVALID_ARG_VALUE", "INVALID_ARG_SIZE", "INVALID_KERNEL_ARGS", "INVALID_WORK_DIMENSION",
"INVALID_WORK_GROUP_SIZE", "INVALID_WORK_ITEM_SIZE", "INVALID_GLOBAL_OFFSET", "INVALID_EVENT_WAIT_LIST",
"INVALID_EVENT", "INVALID_OPERATION", "INVALID_GL_OBJECT", "INVALID_BUFFER_SIZE",
"INVALID_MIP_LEVEL", "INVALID_GLOBAL_WORK_SIZE", "INVALID_PROPERTY", "INVALID_IMAGE_DESCRIPTOR",
"INVALID_COMPILER_OPTIONS", "INVALID_LINKER_OPTIONS", "INVALID_DEVICE_PARTITION_COUNT", "INVALID_PIPE_SIZE",
"INVALID_DEVICE_QUEUE"
};

string errMes(int err) {
  string const nb = " ("s + to_string(err) + ")";
  string const mes = (err <= 0 && err >= -70) ? ERR_MES[-err] : 
    (err == -1001) ? "ICD_NOT_FOUND" : ""s;
  return mes + nb;
}

class gpu_error : public std::runtime_error {
public:
  const int err;
  
  gpu_error(int err, string_view mes) : runtime_error(errMes(err) + " " + string(mes)), err(err) {}

  gpu_error(int err, const char *file, int line, const char *func, string_view mes)
    : gpu_error(err, string(mes) + " at " + file + ":" + to_string(line) + " " + func) {
  }
};

[[noreturn]] static void throwGpuError(int err, const char *file, int line, const char *func, string_view mes) {
  throw gpu_error(err, file, line, func, mes);
}

void check(int err, const char *file, int line, const char *func, string_view mes) {  
  if (err != CL_SUCCESS) [[unlikely]] {
    // log("CL error %s (%d) %s\n", errMes(err).c_str(), err, mes.c_str());
    throwGpuError(err, file, line, func, mes);
  }
}

static void getInfo_(cl_device_id id, int what, size_t bufSize, void *buf, string_view whatStr) {
  CHECK2(clGetDeviceInfo(id, what, bufSize, buf, nullptr), whatStr);
}

#define GET_INFO(id, what, where) getInfo_(id, what, sizeof(where), &(where), #what)


string getBdfFromDevice(cl_device_id id) {
  char topology[64] = {0};
  cl_device_topology_amd top;
  try {
    GET_INFO(id, CL_DEVICE_TOPOLOGY_AMD, top);
    snprintf(topology, sizeof(topology), "%02x:%02x.%x",
             (unsigned) (unsigned char) top.pcie.bus, (unsigned) (unsigned char) top.pcie.device, (unsigned) (unsigned char) top.pcie.function);
  } catch (const gpu_error& err) {
  }
  return topology;
}

vector<cl_device_id> getAllDeviceIDs() {
  cl_platform_id platforms[16];
  int nPlatforms = 0;
  int err = clGetPlatformIDs(16, platforms, (unsigned *) &nPlatforms);
  if (err == -1001) {
    log("No OpenCL platforms found (ICD_NOT_FOUND)\n");
    assert(nPlatforms == 0);
  } else {
    CHECK2(err, "clGetPlatformIDs");
  }

  vector<cl_device_id> ret;
  cl_device_id devices[64];
  for (int i = 0; i < nPlatforms; ++i) {
    // log("platform %d\n", i);
    unsigned n = 0;
    auto kind = false ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_ALL;
    err = clGetDeviceIDs(platforms[i], kind, 64, devices, &n);
    if (err != CL_SUCCESS) [[unlikely]] {
      continue;
    }
    for (unsigned k = 0; k < n; ++k) { ret.push_back(devices[k]); }
  }
  return ret;
}

string getDriverVersion(cl_device_id id) {
  try {
    char buf[256];
    GET_INFO(id, CL_DRIVER_VERSION, buf);
    return buf;
  } catch (const gpu_error& e) {
    return "";
  }
}

string getDriverVersionByPos(int pos) {
  assert(pos >= 0);
  return getDriverVersion(getAllDeviceIDs().at(pos));
}

bool hasFreeMemInfo(cl_device_id id) {
  try {
    u64 dummy = 0;
    GET_INFO(id, CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, dummy);
    return true;
  } catch (const gpu_error& err) {
    return false;
  }
}

u64 getFreeMem(cl_device_id id) {
  try {
    u64 memSize = 0; 
    GET_INFO(id, CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, memSize);
    return memSize * 1024; // KB to Bytes.    
  } catch (const gpu_error& err) {
    return u64(64) * 1024 * 1024 * 1024; // return huge size (64G) when free-info not available
  }
}

float getGpuRamGB(cl_device_id id) {
  try {
    u64 totSize = 0; 
    GET_INFO(id, CL_DEVICE_GLOBAL_MEM_SIZE, totSize);
    return float(ldexp(totSize, -30)); // to GB
  } catch (const gpu_error& err) {
  }
  return 0;
}

string getBoardName(cl_device_id id) {
  char boardName[128] = {0};
  try {
    GET_INFO(id, CL_DEVICE_BOARD_NAME_AMD, boardName);
  } catch (const gpu_error& err) {
  }
  return boardName;
}

string getDeviceName(cl_device_id id) {
  char name[128] = {0};
  GET_INFO(id, CL_DEVICE_NAME, name);
  return name;
}

bool isAmdGpu(cl_device_id id) {
  u32 pcieId = 0;
  GET_INFO(id, CL_DEVICE_VENDOR_ID, pcieId);
  return pcieId == 0x1002;
}

bool isNvidiaGpu(cl_device_id id) {
  u32 pcieId = 0;
  GET_INFO(id, CL_DEVICE_VENDOR_ID, pcieId);
  return pcieId == 0x10DE;
}

// Mesa rusticl on AMD, for example, does not offer cl_khr_fp64.
bool hasFP64(cl_device_id id) {
  try {
    u64 fpConfig = 0;
    GET_INFO(id, CL_DEVICE_DOUBLE_FP_CONFIG, fpConfig);
    return fpConfig != 0;
  } catch (const gpu_error& err) {
    return true;    // The CUDA backend does not answer this query, and every CUDA device has FP64
  }
}

bool isRusticl(cl_device_id id) {
  try {
    cl_platform_id platform{};
    GET_INFO(id, CL_DEVICE_PLATFORM, platform);
    char name[64] = {0};
    CHECK2(clGetPlatformInfo(platform, CL_PLATFORM_NAME, sizeof(name) - 1, name, nullptr), "CL_PLATFORM_NAME");
    return string(name) == "rusticl";
  } catch (const gpu_error& err) {
    return false;
  }
}

u32 getNvidiaComputeCapability(cl_device_id id) {
  u32 major = 0;
  u32 minor = 0;
  GET_INFO(id, CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV, major);
  GET_INFO(id, CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV, minor);
  return major * 100 + minor;
}

u32 getMaxWorkGroupSize(cl_device_id id) {
  size_t size = 0;
  GET_INFO(id, CL_DEVICE_MAX_WORK_GROUP_SIZE, size);
  return u32(size);
}

u64 getLocalMemSize(cl_device_id id) {
  u64 size = 0;
  GET_INFO(id, CL_DEVICE_LOCAL_MEM_SIZE, size);
  return size;
}

#if defined(METAL_BACKEND)
u64 getMaxAllocSize(cl_device_id) { return 0; }
u64 getSubBufferAlign(cl_device_id) { return 0; }
cl_mem makeSubBuf_(cl_mem, size_t, size_t) { throw std::runtime_error("no sub-buffers in this build"); }
#elif defined(CUDA_BACKEND)
u64 getMaxAllocSize(cl_device_id) { return 0; }           // cuMemAlloc has no limit below the device's memory
u64 getSubBufferAlign(cl_device_id) { return 256; }       // cuMemAlloc's own alignment:  a view keeps the kernels' vector loads aligned
cl_mem makeSubBuf_(cl_mem parent, size_t origin, size_t size) {
  size_t const region[2] = {origin, size};
  int err;
  cl_mem buf = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, region, &err);
  CHECK2(err, "clCreateSubBuffer");
  return buf;
}
#else
u64 getMaxAllocSize(cl_device_id id) {
  u64 size = 0;
  GET_INFO(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, size);
  return size;
}

u64 getSubBufferAlign(cl_device_id id) {
  u32 bits = 0;
  GET_INFO(id, CL_DEVICE_MEM_BASE_ADDR_ALIGN, bits);
  return std::max<u64>(1, bits / 8);
}

cl_mem makeSubBuf_(cl_mem parent, size_t origin, size_t size) {
  size_t const region[2] = {origin, size};
  int err;
  cl_mem buf = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, region, &err);
  if (err == CL_OUT_OF_RESOURCES || err == CL_MEM_OBJECT_ALLOCATION_FAILURE) { throw bad_alloc{}; }
  CHECK2(err, "clCreateSubBuffer");
  return buf;
}
#endif

u64 getL2CacheSize(cl_device_id id) {
  try {
    u64 size = 0;
    GET_INFO(id, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, size);
    return size >= (1 << 20) ? size : 0;      // ROCm reports a Radeon VII's 16KB L1 (its L2 is 4MB)
  } catch (const gpu_error& err) {
    return 0;
  }
}

u32 getAmdSimdPerComputeUnit(cl_device_id id) {
  try {
    u32 n = 0;
    GET_INFO(id, CL_DEVICE_SIMD_PER_COMPUTE_UNIT_AMD, n);
    return n;
  } catch (const gpu_error& err) {
    return 0;
  }
}

u32 getAmdWavefrontWidth(cl_device_id id) {
  try {
    u32 n = 0;
    GET_INFO(id, CL_DEVICE_WAVEFRONT_WIDTH_AMD, n);
    return n;
  } catch (const gpu_error& err) {
    return 0;
  }
}

bool isAmdCdna2Plus(cl_device_id id) {
  string const name = getDeviceName(id);
  return name.find("gfx90a") != string::npos || name.find("gfx94") != string::npos || name.find("gfx95") != string::npos;
}

#ifndef CUDA_BACKEND
// clGetKernelInfoAMD (cl_amd_kernel_info, not in the Khronos headers): the AMD runtime's per-kernel resource query.  The values are
// size_t.  Checked against the compiler's assembly on gfx906 (ROCm 6.3).
namespace {
using GetKernelInfoAMD = int (*)(cl_kernel, cl_device_id, unsigned, size_t, void*, size_t*);
enum : unsigned { KERNELINFO_USED_LDS_SIZE = 0x7, KERNELINFO_USED_VGPRS = 0xd };

GetKernelInfoAMD getKernelInfoAMD(cl_device_id id) {
  static GetKernelInfoAMD const f = [id] {
    cl_platform_id platform{};
    if (clGetDeviceInfo(id, CL_DEVICE_PLATFORM, sizeof(platform), &platform, nullptr) != CL_SUCCESS) { return GetKernelInfoAMD{}; }
    return reinterpret_cast<GetKernelInfoAMD>(clGetExtensionFunctionAddressForPlatform(platform, "clGetKernelInfoAMD"));
  }();
  return f;
}
}

bool amdHasKernelInfo(cl_device_id id) { return getKernelInfoAMD(id) != nullptr; }

// The AMD Windows driver's HSAIL compiler (e.g. OpenCL "3444.0 (PAL,HSAIL)" on a Radeon VII) warns "unknown attribute
// 'amdgpu_waves_per_eu' ignored" and compiles without the cap:  there the register limits (REGxxxx, and the default cap of the
// Vega in-place middle kernels) do nothing, and -tune would time identical kernels.  A probe kernel with the attribute tells.
bool amdHonorsRegisterLimits(cl_context context, cl_device_id id) {
  static std::mutex m;
  static std::map<cl_device_id, bool> known;
  std::lock_guard const lock{m};
  if (auto it = known.find(id); it != known.end()) { return it->second; }
  bool ok = false;
  if (Program probe = loadSource(context,
        "kernel __attribute__((reqd_work_group_size(64, 1, 1), amdgpu_waves_per_eu(2))) void probe(global int* p) { p[get_global_id(0)] = 1; }\n")) {
    bool const built = clBuildProgram(probe.get(), 1, &id, "", nullptr, nullptr) == CL_SUCCESS;
    string const mes = getBuildLog(probe.get(), id);
    ok = built && mes.find("amdgpu_waves_per_eu") == string::npos;
  }
  if (!ok) {
    log("This OpenCL compiler ignores amdgpu_waves_per_eu:  the AMD register limits (REGxxxx in tune.txt) have no effect, "
        "and -tune leaves them out\n");
  }
  known[id] = ok;
  return ok;
}

KernelResources amdKernelResources(cl_kernel k, cl_device_id id) {
  KernelResources r{-1, 0, 0, 0};
  GetKernelInfoAMD const f = getKernelInfoAMD(id);
  if (!f) { return r; }
  auto query = [&](unsigned param) -> long {
    size_t v = 0;
    return f(k, id, param, sizeof(v), &v, nullptr) == CL_SUCCESS ? long(v) : -1;
  };
  long const vgprs = query(KERNELINFO_USED_VGPRS);
  long const lds = query(KERNELINFO_USED_LDS_SIZE);
  if (vgprs <= 0) { return r; }
  u64 scratch = 0;
  clGetKernelWorkGroupInfo(k, id, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(scratch), &scratch, nullptr);
  size_t size[3]{};
  clGetKernelWorkGroupInfo(k, id, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(size), &size, nullptr);
  return {int(vgprs), int(scratch), int(std::max(lds, 0L)), int(size[0])};
}

// The VGPR file and allocation granule as LLVM's AMDGPU backend has them (AMDGPUBaseInfo getTotalNumVGPRs, getVGPRAllocGranule).
// Only GCN5 (gfx906) is verified; the others are untested.
AmdSimdLimits amdSimdLimits(cl_device_id id) {
  string const name = getDeviceName(id);
  string const gfx = name.substr(0, name.find(':'));
  int const waveSize = int(getAmdWavefrontWidth(id));
  bool const wave32 = waveSize == 32;
  AmdSimdLimits l{256, 4, 256, 10, int(getAmdSimdPerComputeUnit(id)), waveSize, int(getLocalMemSize(id))};
  if (gfx == "gfx90a" || gfx.starts_with("gfx94") || gfx.starts_with("gfx95")) {               // CDNA2, CDNA3: AGPRs and VGPRs unified
    l.vgprs = 512; l.granule = 8; l.maxRegs = 512; l.maxWaves = 8;
  } else if (gfx.size() > 6) {                                                                    // RDNA
    bool const fullVgprs = gfx == "gfx1100" || gfx == "gfx1101" || gfx == "gfx1151";              // 1.5x the VGPRs
    l.vgprs = (fullVgprs ? 1536 : 1024) / (wave32 ? 1 : 2);
    l.granule = (fullVgprs ? 24 : gfx.starts_with("gfx101") ? 8 : 16) / (wave32 ? 1 : 2);
    l.maxWaves = gfx.starts_with("gfx101") ? 20 : 16;
  }
  return l;
}
#endif

bool amdFastBarrierUnsafe(cl_device_id id) {
  if (!isAmdGpu(id)) { return false; }
  if (getAmdWavefrontWidth(id) != 64) { return true; }
  return isAmdCdna2Plus(id);
}

/*
static string getFreq(cl_device_id device) {
  unsigned computeUnits, frequency;
  GET_INFO(device, CL_DEVICE_MAX_COMPUTE_UNITS, computeUnits);
  GET_INFO(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, frequency);

  char info[64];
  snprintf(info, sizeof(info), "%u@%4u", computeUnits, frequency);
  return info;
}
*/

string getShortInfo(cl_device_id device) { return getDeviceName(device); }

cl_device_id getDevice(u32 argsDeviceId) {
  auto devices = getAllDeviceIDs();
  if (devices.empty()) {
    log("No OpenCL device found. Check clinfo\n");
    throw("No OpenCL device found. Check clinfo");
  }
  if (argsDeviceId >= devices.size()) {
    log("Requested device #%u, but only %u devices found\n", argsDeviceId, unsigned(devices.size()));
    throw("Invalid -d device");
  }
  return devices[argsDeviceId];
}

cl_context createContext(cl_device_id id) {  
  int err;
  cl_context context = clCreateContext(nullptr, 1, &id, nullptr, nullptr, &err);
  CHECK2(err, "clCreateContext");
  return context;
}


// The release()s run from the Holder deleters, i.e. from destructors, often while an earlier CL error is
// unwinding the stack.  A throw there calls std::terminate, so log the error instead of throwing it.
// Log only the first: on a lost device every remaining object fails the same way.
static void releaseCheck(int err, const char *what) {
  static std::atomic<bool> logged{false};
  if (err != CL_SUCCESS && !logged.exchange(true)) { log("%s: %s\n", what, errMes(err).c_str()); }
}

void release(cl_context context) { releaseCheck(clReleaseContext(context), "clReleaseContext"); }
void release(cl_program program) { releaseCheck(clReleaseProgram(program), "clReleaseProgram"); }
void release(cl_mem buf)         { releaseCheck(clReleaseMemObject(buf), "clReleaseMemObject"); }
void release(cl_queue queue)     { releaseCheck(clReleaseCommandQueue(queue), "clReleaseCommandQueue"); }
void release(cl_kernel k)        { releaseCheck(clReleaseKernel(k), "clReleaseKernel"); }
void release(cl_event event)     { releaseCheck(clReleaseEvent(event), "clReleaseEvent"); }
void release(cl_graph graph)     { releaseCheck(clReleaseGraph(graph), "clReleaseGraph"); }

Program loadSource(cl_context context, const string &source) {
  const char *ptr = source.c_str();
  size_t const size = source.size();
  int err = 0;
  cl_program program = clCreateProgramWithSource(context, 1, &ptr, &size, &err);
  CHECK2(err, "clCreateProgramWithSource");
  return Program{program};
}

// FFT variant 0 (BCAST) needs these amdgcn builtins, which not every AMD OpenCL compiler has (e.g. the Windows driver's).
// base.cl checks for them the same way and falls back to variant 1 without them.
bool hasAmdBcastBuiltins(cl_context context, cl_device_id deviceId) {
  if (!isAmdGpu(deviceId)) { return false; }
  Program probe = loadSource(context,
    "#if !defined(__has_builtin) || !__has_builtin(__builtin_amdgcn_mov_dpp) || !__has_builtin(__builtin_amdgcn_ds_swizzle) || !__has_builtin(__builtin_amdgcn_readfirstlane)\n"
    "#error missing builtins\n"
    "#endif\n"
    "kernel void probe() {}\n");
  return probe && clCompileProgram(probe.get(), 1, &deviceId, "", 0, nullptr, nullptr, nullptr, nullptr) == CL_SUCCESS;
}

// NVIDIA's OpenCL compiler always says this for every single kernel function -- a kernel is a top-level
// entry point, never inlined into anything, so "noinline" on it is meaningless and harmless to override;
// confirmed present since well before this codebase's current history, on every device driver version
// seen. Drop just these lines so a real warning elsewhere in the same log still gets through.
static string dropKnownBenignWarnings(const string& log) {
  static const string marker = "is a kernel, so overriding noinline attribute";
  if (log.find(marker) == string::npos) { return log; }
  istringstream in(log);
  ostringstream out;
  for (string line; getline(in, line); ) {
    if (line.find(marker) == string::npos) { out << line << '\n'; }
  }
  string ret = out.str();
  // A log that was only these lines (plus blank separators) is now just whitespace/newlines -- treat as empty.
  if (std::ranges::all_of(ret, [](unsigned char c) { return isspace(c); })) { return {}; }
  return ret;
}

string getBuildLog(cl_program program, cl_device_id deviceId) {
  size_t logSize = 0;
  const size_t maxLogSize = 64 * 1024;
  int err = clGetProgramBuildInfo(program, deviceId, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
  CHECK2(err, "clGetProgramBuildInfo");
  if (logSize > 0) {
    // Avoid printing excessively large compile logs
    if (logSize > maxLogSize) {
      log("getBuildLog: log size is %lu bytes, not showing\n", (unsigned long) logSize);
      return {};
    }
    std::unique_ptr<char[]> const buf(new char[logSize + 1]);
    err = clGetProgramBuildInfo(program, deviceId, CL_PROGRAM_BUILD_LOG, logSize, buf.get(), &logSize);
    CHECK2(err, "clGetProgramBuildInfo");
    buf.get()[logSize] = 0;
    return dropKnownBenignWarnings(buf.get());
  }
  return {};
}

Program loadBinary(cl_context context, cl_device_id id, string_view fileName) {
  File f = File::openRead(fileName);
  if (!f) { return {}; }
  return loadBinaryBytes(context, id, f.readAll(), fileName);
}

Program loadBinaryBytes(cl_context context, cl_device_id id, const string& bytes, string_view fileName) {
  size_t const size = bytes.size();
  const auto *ptr = reinterpret_cast<const unsigned char *>(bytes.c_str());
  int err = 0;
  cl_program program = clCreateProgramWithBinary(context, 1, &id, &size, &ptr, nullptr, &err);
  if (err) {
    log("Load binary %s : %s\n", string(fileName).c_str(), errMes(err).c_str());
    return {};
  }
  Program holder{program};
  if ((err = clBuildProgram(program, 1, &id, nullptr, nullptr, nullptr))) {
    log("Build binary %s : %s\n", string(fileName).c_str(), errMes(err).c_str());
    return {};
  }
  return holder;
}

string getBinary(cl_program program) {
  size_t size = 0;
  CHECK1(clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size), &size, nullptr));
  auto buf = make_unique<char[]>(size + 1);
  char  const*ptr = buf.get();
  CHECK1(clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(&buf), &ptr, nullptr));
  return {buf.get(), size};
}

void saveBinary(cl_program program, string_view fileName) {
  // Write under a unique name in the same directory, then rename into place: another process (or worker)
  // loading this kernel must never see a half-written binary, which some drivers crash on instead of rejecting.
  u64 const salt = random_device{}() ^ chrono::steady_clock::now().time_since_epoch().count();
  fs::path const tmp = string(fileName) + '-' + to_string(salt) + ".tmp";
  File::openWrite(tmp).write(getBinary(program));
  try {
    fancyRename(tmp, fileName);
  } catch (const fs::filesystem_error& e) {
    // e.g. on Windows the target is open in another process; the cache is only an optimization.
    log("Can't save binary %s : %s\n", string(fileName).c_str(), e.what());
    error_code ec;
    fs::remove(tmp, ec);
  }
}

cl_kernel loadKernel(cl_program program, const char *name) {
  int err;
  cl_kernel k = clCreateKernel(program, name, &err);
  if (err == CL_INVALID_KERNEL_NAME) { return nullptr; }
  CHECK2(err, name);
  return k;
}

cl_mem makeBuf_(cl_context context, unsigned kind, size_t size, const void *ptr) {
  int err;
  cl_mem buf = clCreateBuffer(context, kind, size, (void *) ptr, &err);
  if (err == CL_OUT_OF_RESOURCES || err == CL_MEM_OBJECT_ALLOCATION_FAILURE) { throw bad_alloc{}; }
  
  CHECK2(err, "clCreateBuffer");
  return buf;
}

void* mapBuf(cl_queue q, cl_mem buf, size_t size) {
  int err;
  void* const ptr = clEnqueueMapBuffer(q, buf, true, CL_MAP_READ | CL_MAP_WRITE, 0, size, 0, nullptr, nullptr, &err);
  CHECK2(err, "clEnqueueMapBuffer");
  return ptr;
}

void unmapBuf(cl_queue q, cl_mem buf, void* ptr) { CHECK1(clEnqueueUnmapMemObject(q, buf, ptr, 0, nullptr, nullptr)); }

cl_queue makeQueue(cl_device_id d, cl_context c, bool isProfile) {
  int err;
  cl_queue_properties props[4] = {0};
  props[0] = CL_QUEUE_PROPERTIES;
  props[1] = isProfile ? CL_QUEUE_PROFILING_ENABLE : 0;
  // CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE not supported on ROCm 6.1 or earlier

#ifdef __APPLE__
  cl_queue q = clCreateCommandQueueWithPropertiesAPPLE(c, d, props, &err);
#else
  cl_queue q = clCreateCommandQueueWithProperties(c, d, props, &err);
#endif
  CHECK2(err, "clCreateCommandQueue");
  return q;
}

void flush( cl_queue q) { CHECK1(clFlush(q)); }
void finish(cl_queue q) { CHECK1(clFinish(q)); }

EventHolder run(cl_queue queue, cl_kernel kernel,
                size_t groupSizeX, size_t workSizeX, size_t workSizeY,
                vector<cl_event>&& waits,
                const string &name, bool genEvent) {
  cl_event event{};
  size_t workSizes[2] = {workSizeX, workSizeY};
  size_t groupSizes[2] = {groupSizeX, 1};
  CHECK2(clEnqueueNDRangeKernel(queue, kernel, workSizeY == 1 ? 1 : 2, nullptr, workSizes, groupSizes,
                                u32(waits.size()), waits.empty() ? 0 : waits.data(), genEvent ? &event : nullptr),
         name.c_str());
  return genEvent ? EventHolder{event} : EventHolder{};
}

EventHolder read(cl_queue queue, vector<cl_event>&& waits,
                 bool blocking, cl_mem buf, size_t size, void *data, bool genEvent) {
  size_t const start = 0;
  cl_event event{};
  CHECK1(clEnqueueReadBuffer(queue, buf, blocking, start, size, data,
                             u32(waits.size()), waits.empty() ? nullptr : waits.data(), genEvent ? &event : nullptr));
  return genEvent ? EventHolder{event} : EventHolder{};
}

EventHolder write(cl_queue queue, vector<cl_event>&& waits,
                  bool blocking, cl_mem buf, size_t size, const void *data, bool genEvent) {
  size_t const start = 0;
  cl_event event{};
  CHECK1(clEnqueueWriteBuffer(queue, buf, blocking, start, size, data,
                              u32(waits.size()), waits.empty() ? nullptr : waits.data(), genEvent ? &event : nullptr));
  return genEvent ? EventHolder{event} : EventHolder{};
}

EventHolder copyBuf(cl_queue queue, vector<cl_event>&& waits,
                    const cl_mem src, cl_mem dst, size_t size, bool genEvent) {
  cl_event event{};
  CHECK1(clEnqueueCopyBuffer(queue, src, dst, 0, 0, size,
                             u32(waits.size()), waits.empty() ? nullptr : waits.data(), genEvent ? &event : nullptr));
  return genEvent ? EventHolder{event} : EventHolder{};
}

EventHolder fillBuf(cl_queue q, vector<cl_event>&& waits,
                    cl_mem buf, const void *pat, size_t patSize, size_t size, bool genEvent) {
  assert(size);
  cl_event event{};
  CHECK1(clEnqueueFillBuffer(q, buf, pat, patSize, 0 /*start*/, size,
                             u32(waits.size()), waits.empty() ? nullptr : waits.data(), genEvent ? &event : nullptr));
  return genEvent ? EventHolder{event} : EventHolder{};
}

EventHolder enqueueMarker(cl_queue q) {
  cl_event event{};
  CHECK1(clEnqueueMarkerWithWaitList(q, 0, nullptr, &event));
  return EventHolder{event};
}

EventHolder enqueueMarkerWithWaits(cl_queue q, vector<cl_event>&& waits) {
  cl_event event{};
  CHECK1(clEnqueueMarkerWithWaitList(q, u32(waits.size()), waits.empty() ? nullptr : waits.data(), &event));
  return EventHolder{event};
}

void waitForEvents(vector<cl_event>&& waits) {
  if (!waits.empty()) {
    CHECK1(clWaitForEvents(u32(waits.size()), waits.data()));
  }
}

int getKernelNumArgs(cl_kernel k) {
  int nArgs = 0;
  CHECK1(clGetKernelInfo(k, CL_KERNEL_NUM_ARGS, sizeof(nArgs), &nArgs, nullptr));
  return nArgs;
}

int getWorkGroupSize(cl_kernel k, cl_device_id device, const char *name) {
  size_t size[3]{};
  CHECK2(clGetKernelWorkGroupInfo(k, device, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(size), &size, nullptr), name);
  return int(size[0]);
}

// The largest workgroup this compiled kernel can be launched with (it can be less than the device maximum).
int getKernelMaxWorkGroupSize(cl_kernel k, cl_device_id device, const char *name) {
  size_t size = 0;
  CHECK2(clGetKernelWorkGroupInfo(k, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size), &size, nullptr), name);
  return int(size);
}

std::string getKernelArgName(cl_kernel k, int pos) {
  char buf[128];
  size_t size = 0;
  CHECK1(clGetKernelArgInfo(k, pos, CL_KERNEL_ARG_NAME, sizeof(buf), buf, &size));
  assert(size >= 0 && size < sizeof(buf));
  buf[size] = 0;
  return buf;
}

int getEventInfo(cl_event event) {
  int status = -1;
  CHECK1(clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr));
  return status;
}

static i64 delta(u64 a, u64 b) { return b - a; }
  // return b >= a ? i64(b - a) : -i64(a - b); }

array<i64, 3> getEventNanos(cl_event event) {
  u64 prev{};
  array<i64, 3> ret{};

  // return {0,0,0};
  constexpr const u32 what[] = {
    CL_PROFILING_COMMAND_QUEUED,
    CL_PROFILING_COMMAND_SUBMIT,
    CL_PROFILING_COMMAND_START,
    CL_PROFILING_COMMAND_END
  };

  for (int i = 0; i < 4; ++i) {
    u64 t{};
    CHECK1(clGetEventProfilingInfo(event, what[i], sizeof(t), &t, nullptr));
    if (i) { ret[i - 1] = delta(prev, t); }
    prev = t;
  }
  return ret;
}

cl_context getQueueContext(cl_command_queue q) {
  cl_context ret;
  CHECK1(clGetCommandQueueInfo(q, CL_QUEUE_CONTEXT, sizeof(cl_context), &ret, nullptr));
  return ret;
}

[[maybe_unused]] static cl_device_id getQueueDevice(cl_command_queue q) {
  cl_device_id id;
  CHECK1(clGetCommandQueueInfo(q, CL_QUEUE_DEVICE, sizeof(id), &id, nullptr));
  return id;
}

// OpenCL-like extensions invented to provide a clean interface to some nVidia CUDA features.
// These routines are defined in clwrap_cuda.cpp for the CUDA translation of openCL.
// The dummy implementation below is for the native openCL builds.

#ifndef CUDA_BACKEND
bool clIsGraphSupported(cl_device_id) { return 0; }
int clGraphBeginRecording(cl_command_queue) { return CL_INVALID_VALUE; }
int clGraphEndRecording(cl_command_queue, cl_graph*) { return CL_INVALID_VALUE; }
int clGraphLaunch(cl_graph) { return CL_INVALID_VALUE; }
int clGraphRepeat(cl_graph, unsigned, cl_graph*) { return CL_INVALID_VALUE; }
unsigned clGraphKernelCount(cl_graph) { return 0; }
int clReleaseGraph(cl_graph) { return CL_INVALID_VALUE; }
#endif
