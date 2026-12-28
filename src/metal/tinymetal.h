#pragma once

#include "../common.h"
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <map>
#include <atomic>
#include <mutex>

struct _cl_platform_id {};
using cl_platform_id = _cl_platform_id*;

struct _cl_device_id {
  void* mtlDevice{}; // bridged id<MTLDevice>
};
using cl_device_id = _cl_device_id*;

struct _cl_context {
  std::atomic<int> refCount{1};
  cl_device_id dev{};
  void* dummyBuf{};  // 64-byte shared MTLBuffer bound when a kernel buffer arg is null
  void* initQueue{}; // bridged id<MTLCommandQueue> for one-time Private buffer uploads
};
using cl_context = _cl_context*;

struct _cl_command_queue;
using cl_command_queue = _cl_command_queue*;
using cl_queue = cl_command_queue;

struct _cl_mem {
  void*  mtlBuffer{}; // bridged id<MTLBuffer>
  size_t size{};
  bool   isPrivate{false};
};
using cl_mem = _cl_mem*;


struct _cl_program {
  cl_context context{};
  std::string source;
  std::string mslSource;
  std::string cachedBinary;
  std::mutex binaryMtx;
  std::string buildOptions;
  std::string buildLog;
  std::map<std::string, int, std::less<>> kernelWgSizes;
  std::map<std::string, uint64_t, std::less<>> kernelBufMasks;
  std::map<std::string, int, std::less<>> kernelNumArgs;
  void* mtlLibrary{}; // bridged id<MTLLibrary>
  bool compiled{false};
};
using cl_program = _cl_program*;

struct _cl_kernel {
  void* pso{}; // bridged id<MTLComputePipelineState>
  std::string name;
  int numArgs{0};
  int reqWorkGroupSize{256};
  uint64_t bufferArgMask{0};
  bool hasBufMask{false};   // bufferArgMask and numArgs are the kernel's own; else numArgs counts the args set so far

  static constexpr int MAX_ARGS = 32;
  struct ArgSlot {
    bool isBuf{false};
    cl_mem buf{nullptr};
    size_t size{0};
    alignas(16) unsigned char scalar[64]{};
  };
  ArgSlot args[MAX_ARGS]{};
};
using cl_kernel = _cl_kernel*;


struct _cl_event {
  std::atomic<int> refCount{1};
  std::atomic<int> status{0}; // CL_COMPLETE=0, CL_RUNNING=1
  cl_command_queue ownerQueue{nullptr};
  bool hasTimings{false};
  u64 endNs{0};               // with a profiling queue, the GPU time of the command (its start counts as 0)
  u32 commandType{0};
  void* mtlEvent{}; // bridged id<MTLEvent> for cross-queue sync
  u64 signalVal{0};
};

using cl_event = _cl_event*;

using cl_sampler = struct _cl_sampler*;
using cl_bool = unsigned;
using cl_program_build_info = unsigned;
using cl_program_info = unsigned;
using cl_device_info = unsigned;
using cl_kernel_info = unsigned;
using cl_kernel_arg_info = unsigned;
using cl_kernel_work_group_info = unsigned;
using cl_profiling_info = unsigned;
using cl_event_info = unsigned;
using cl_command_queue_info = unsigned;

using cl_mem_flags = u64;
using cl_svm_mem_flags = u64;
using cl_map_flags = u64;
using cl_device_type = u64;
using cl_queue_properties = u64;

#define CL_SUCCESS                        0
#define CL_DEVICE_TYPE_GPU                (1 << 2)
#define CL_DEVICE_TYPE_ALL                0xFFFFFFFF
#define CL_PLATFORM_VERSION               0x0901
#define CL_PLATFORM_NAME                  0x0902

#define CL_DEVICE_VENDOR_ID               0x1001
#define CL_DEVICE_MAX_COMPUTE_UNITS       0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE     0x1004
#define CL_DEVICE_MAX_CLOCK_FREQUENCY     0x100C
#define CL_DEVICE_GLOBAL_MEM_CACHE_SIZE   0x101E
#define CL_DEVICE_GLOBAL_MEM_SIZE         0x101F
#define CL_DEVICE_LOCAL_MEM_SIZE          0x1023
#define CL_DEVICE_ERROR_CORRECTION_SUPPORT 0x1024
#define CL_DEVICE_NAME                    0x102B
#define CL_DRIVER_VERSION                 0x102D
#define CL_DEVICE_VERSION                 0x102F
#define CL_DEVICE_PLATFORM                0x1031
#define CL_DEVICE_DOUBLE_FP_CONFIG        0x1032
#define CL_DEVICE_BUILT_IN_KERNELS        0x103F

#define CL_PROGRAM_BINARY_SIZES           0x1165
#define CL_PROGRAM_BINARIES               0x1166
#define CL_PROGRAM_BUILD_LOG              0x1183

#define CL_MEM_READ_WRITE                 (1 << 0)
#define CL_MEM_WRITE_ONLY                 (1 << 1)
#define CL_MEM_READ_ONLY                  (1 << 2)
#define CL_MEM_USE_HOST_PTR               (1 << 3)
#define CL_MEM_ALLOC_HOST_PTR             (1 << 4)
#define CL_MEM_COPY_HOST_PTR              (1 << 5)
#define CL_MEM_HOST_WRITE_ONLY            (1 << 7)
#define CL_MEM_HOST_READ_ONLY             (1 << 8)
#define CL_MEM_HOST_NO_ACCESS             (1 << 9)
#define CL_MEM_SVM_FINE_GRAIN_BUFFER      (1 << 10)
#define CL_MEM_SVM_ATOMICS                (1 << 11)

#define CL_MAP_READ                       (1 << 0)
#define CL_MAP_WRITE                      (1 << 1)

#define CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE (1 << 0)
#define CL_QUEUE_PROFILING_ENABLE              (1 << 1)
#define CL_QUEUE_ON_DEVICE                     (1 << 2)
#define CL_QUEUE_ON_DEVICE_DEFAULT             (1 << 3)

#define CL_QUEUE_CONTEXT                  0x1090
#define CL_QUEUE_DEVICE                   0x1091
#define CL_QUEUE_REFERENCE_COUNT          0x1092
#define CL_QUEUE_PROPERTIES               0x1093

#define CL_PROFILING_COMMAND_QUEUED       0x1280
#define CL_PROFILING_COMMAND_SUBMIT       0x1281
#define CL_PROFILING_COMMAND_START        0x1282
#define CL_PROFILING_COMMAND_END          0x1283
#define CL_PROFILING_COMMAND_COMPLETE     0x1284

#define CL_EVENT_COMMAND_QUEUE            0x11D0
#define CL_EVENT_COMMAND_TYPE             0x11D1
#define CL_EVENT_REFERENCE_COUNT          0x11D2
#define CL_EVENT_COMMAND_EXECUTION_STATUS 0x11D3
#define CL_EVENT_CONTEXT                  0x11D4

#define CL_COMMAND_NDRANGE_KERNEL         0x11F0
#define CL_COMMAND_READ_BUFFER            0x11F3
#define CL_COMMAND_WRITE_BUFFER           0x11F4
#define CL_COMMAND_COPY_BUFFER            0x11F5
#define CL_COMMAND_MARKER                 0x11FE
#define CL_COMMAND_FILL_BUFFER            0x1207

#define CL_COMPLETE                       0x0
#define CL_RUNNING                        0x1
#define CL_SUBMITTED                      0x2
#define CL_QUEUED                         0x3

#define CL_KERNEL_NUM_ARGS                0x1191
#define CL_KERNEL_ATTRIBUTES              0x1195
#define CL_KERNEL_ARG_NAME                0x119A
#define CL_KERNEL_WORK_GROUP_SIZE         0x11B0
#define CL_KERNEL_COMPILE_WORK_GROUP_SIZE 0x11B1
#define CL_KERNEL_PRIVATE_MEM_SIZE        0x11B4

#define CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV 0x4000
#define CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV 0x4001

#define CL_DEVICE_PCIE_ID_AMD             0x4034
#define CL_DEVICE_TOPOLOGY_AMD            0x4037
#define CL_DEVICE_BOARD_NAME_AMD          0x4038
#define CL_DEVICE_GLOBAL_FREE_MEMORY_AMD  0x4039
#define CL_DEVICE_SIMD_PER_COMPUTE_UNIT_AMD 0x4040
#define CL_DEVICE_WAVEFRONT_WIDTH_AMD     0x4043

typedef union {
  struct { u32 type; u32 data[5]; } raw;
  struct { u32 type; char unused[17]; char bus; char device; char function; } pcie;
} cl_device_topology_amd;

#define CL_DEVICE_NOT_FOUND               -1
#define CL_DEVICE_NOT_AVAILABLE           -2
#define CL_COMPILER_NOT_AVAILABLE         -3
#define CL_MEM_OBJECT_ALLOCATION_FAILURE  -4
#define CL_OUT_OF_RESOURCES               -5
#define CL_OUT_OF_HOST_MEMORY             -6
#define CL_PROFILING_INFO_NOT_AVAILABLE   -7
#define CL_BUILD_PROGRAM_FAILURE          -11
#define CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST -14
#define CL_COMPILE_PROGRAM_FAILURE        -15
#define CL_LINK_PROGRAM_FAILURE           -17
#define CL_INVALID_VALUE                  -30
#define CL_INVALID_DEVICE                 -33
#define CL_INVALID_CONTEXT                -34
#define CL_INVALID_HOST_PTR               -37
#define CL_INVALID_MEM_OBJECT             -38
#define CL_INVALID_BINARY                 -42
#define CL_INVALID_BUILD_OPTIONS          -43
#define CL_INVALID_PROGRAM                -44
#define CL_INVALID_KERNEL_NAME            -46
#define CL_INVALID_KERNEL                 -48
#define CL_INVALID_ARG_INDEX              -49
#define CL_INVALID_ARG_VALUE              -50
#define CL_INVALID_ARG_SIZE               -51
#define CL_INVALID_KERNEL_ARGS            -52
#define CL_INVALID_WORK_GROUP_SIZE        -54
#define CL_INVALID_EVENT_WAIT_LIST        -57
#define CL_INVALID_OPERATION              -59
#define CL_INVALID_BUFFER_SIZE            -61
#define CL_INVALID_GLOBAL_WORK_SIZE       -63
#define CL_INVALID_COMPILER_OPTIONS       -66
#define CL_INVALID_LINKER_OPTIONS         -67

extern "C" {
unsigned clGetPlatformIDs(unsigned, cl_platform_id*, unsigned*);
int clGetDeviceIDs(cl_platform_id, cl_device_type, unsigned, cl_device_id*, unsigned*);
cl_context clCreateContext(const intptr_t*, unsigned, const cl_device_id*,
                           void (*)(const char*, const void*, size_t, void*), void*, int*);
int clReleaseContext(cl_context);
int clReleaseProgram(cl_program);
int clReleaseCommandQueue(cl_command_queue);
int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel, unsigned, const size_t*,
                           const size_t*, const size_t*, unsigned, const cl_event*, cl_event*);

cl_program clCreateProgramWithSource(cl_context, unsigned, const char**, const size_t*, int*);
cl_program clCreateProgramWithBinary(cl_context, unsigned, const cl_device_id*, const size_t*,
                                     const unsigned char**, int*, int*);
int clBuildProgram(cl_program, unsigned, const cl_device_id*, const char*,
                   void (*)(cl_program, void*), void*);
int clCompileProgram(cl_program, unsigned, const cl_device_id*, const char*,
                     unsigned numHeaders, const cl_program* headers, const char* const* headerNames,
                     void (*)(cl_program, void*), void*);
cl_program clLinkProgram(cl_context, unsigned, const cl_device_id*, const char*,
                         unsigned nProgs, const cl_program* progs,
                         void (*)(cl_program, void*), void*, int* err);

int clGetProgramBuildInfo(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
int clGetProgramInfo(cl_program, cl_program_info, size_t, void*, size_t*);
int clGetDeviceInfo(cl_device_id, cl_device_info, size_t, void*, size_t*);
int clGetPlatformInfo(cl_platform_id, cl_device_info, size_t, void*, size_t*);
int clGetCommandQueueInfo(cl_command_queue, cl_command_queue_info, size_t, void*, size_t*);

cl_kernel clCreateKernel(cl_program, const char*, int*);
int clReleaseKernel(cl_kernel);
cl_mem clCreateBuffer(cl_context, cl_mem_flags, size_t, void*, int*);
int clReleaseMemObject(cl_mem);

cl_command_queue clCreateCommandQueueWithPropertiesAPPLE(cl_context, cl_device_id, const cl_queue_properties*, int*);
cl_command_queue clCreateCommandQueueWithProperties(cl_context, cl_device_id, const cl_queue_properties*, int*);

int clEnqueueMarkerWithWaitList(cl_command_queue, unsigned, const cl_event*, cl_event*);
int clEnqueueReadBuffer(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, unsigned, const cl_event*, cl_event*);
int clEnqueueWriteBuffer(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, unsigned, const cl_event*, cl_event*);
int clEnqueueCopyBuffer(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, unsigned, const cl_event*, cl_event*);
int clEnqueueFillBuffer(cl_command_queue, cl_mem, const void*, size_t, size_t, size_t, unsigned, const cl_event*, cl_event*);
void* clEnqueueMapBuffer(cl_command_queue, cl_mem, cl_bool, cl_map_flags, size_t, size_t, unsigned, const cl_event*, cl_event*, int*);
int clEnqueueUnmapMemObject(cl_command_queue, cl_mem, void*, unsigned, const cl_event*, cl_event*);

int clFlush(cl_command_queue);
int clFinish(cl_command_queue);
int clSetKernelArg(cl_kernel, unsigned, size_t, const void*);

int clReleaseEvent(cl_event);
int clWaitForEvents(unsigned, const cl_event*);

int clGetKernelInfo(cl_kernel, cl_kernel_info, size_t, void*, size_t*);
int clGetKernelArgInfo(cl_kernel, unsigned, cl_kernel_arg_info, size_t, void*, size_t*);
int clGetKernelWorkGroupInfo(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void*, size_t*);
void* clGetExtensionFunctionAddressForPlatform(cl_platform_id, const char*);

int clGetEventInfo(cl_event, cl_event_info, size_t, void*, size_t*);
int clGetEventProfilingInfo(cl_event, cl_profiling_info, size_t, void*, size_t*);

void* clSVMAlloc(cl_context, cl_svm_mem_flags, size_t, unsigned);
void clSVMFree(cl_context, void*);
int clSetKernelArgSVMPointer(cl_kernel, unsigned, const void*);
}

struct _cl_graph {};
using cl_graph = struct _cl_graph*;
bool clIsGraphSupported(cl_device_id);
int clGraphBeginRecording(cl_command_queue);
int clGraphEndRecording(cl_command_queue, cl_graph*);
int clGraphLaunch(cl_graph);
int clGraphRepeat(cl_graph, unsigned, cl_graph*);
unsigned clGraphKernelCount(cl_graph);
int clReleaseGraph(cl_graph);

// True when the device can run atomic_thread_fence with thread_scope (MSL 3.2: macOS 15 on Apple silicon), which
// carryFused's cross-threadgroup hand-off needs.  Probed once per device; without it Gpu uses long carry.
bool metalHasDeviceFence(cl_device_id device);
