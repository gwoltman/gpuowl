#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "tinymetal.h"
#include "metal_preprocess.h"
#include "../log.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// The binary runs on macOS 11 and later (MACOSX_DEPLOYMENT_TARGET in cd.yml).  An API newer than that needs an @available check
// when it runs, and its declaration needs an SDK that has it: this is 1 when the SDK has the macOS 15 ones (MSL 3.2, mathMode).
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#define PRPLL_SDK_MACOS_15 1
#else
#define PRPLL_SDK_MACOS_15 0
#endif

struct _cl_command_queue {
  struct WaitedEvent {
    cl_event ev{};
    u64 beforeSignal{0};   // first signalVal on this queue that can depend on ev
  };

  cl_context context{};
  cl_device_id device{};
  void* mtlQueue{};        // bridged id<MTLCommandQueue>
  void* activeCmdBuf{};    // bridged id<MTLCommandBuffer>
  void* activeCompEnc{};   // bridged id<MTLComputeCommandEncoder>
  void* sharedMtlEvent{};  // persistent id<MTLEvent> for zero-alloc markers
  u64   nextSignalVal{0};
  u64   activeCmdBufFirstSignal{0};
  dispatch_group_t group{};
  std::atomic<int> refCount{1};
  std::mutex mtx;
  std::vector<std::function<void()>> pendingCallbacks;
  std::vector<cl_event> pendingEvents;
  unsigned pendingDispatches{0};
  bool profiling{false};
  std::atomic<int> error{CL_SUCCESS};   // the first failure of a command buffer; the queue reports it from then on
  std::atomic<u64> errorSignal{UINT64_MAX}; // earliest signalVal on this queue affected by an error
  std::vector<WaitedEvent> waitedEvents;    // running cross-queue markers this queue waited on, retained

  // Active compute encoder binding cache
  void* lastPso{nullptr};
  void* lastBuf[_cl_kernel::MAX_ARGS]{};
};

static void resetEncoderCache(_cl_command_queue* q) {
  q->lastPso = nullptr;
  memset(q->lastBuf, 0, sizeof(q->lastBuf));
}

static void retainContext(cl_context ctx) {
  if (ctx) ctx->refCount.fetch_add(1, std::memory_order_relaxed);
}

static void releaseContext(cl_context ctx) {
  if (ctx && ctx->refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    @autoreleasepool {
      if (ctx->dummyBuf)  { id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)ctx->dummyBuf; (void)b; }
      if (ctx->initQueue) { id<MTLCommandQueue> q = (__bridge_transfer id<MTLCommandQueue>)ctx->initQueue; (void)q; }
      delete ctx;
    }
  }
}

static void retainQueue(cl_command_queue q);
static void releaseQueue(cl_command_queue q);

static void retainEvent(cl_event ev) {
  if (ev) ev->refCount.fetch_add(1, std::memory_order_relaxed);
}

static void releaseEvent(cl_event ev) {
  if (ev && ev->refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    @autoreleasepool {
      if (ev->mtlEvent) {
        id<MTLEvent> me = (__bridge_transfer id<MTLEvent>)ev->mtlEvent;
        (void)me;
      }
      cl_command_queue const owner = ev->ownerQueue;
      delete ev;
      releaseQueue(owner);
    }
  }
}

// Keeps the first error and the earliest signalVal affected by any error on q.
static void setQueueErrorAt(_cl_command_queue* q, int err, u64 signal) {
  u64 cur = q->errorSignal.load(std::memory_order_relaxed);
  while (signal < cur && !q->errorSignal.compare_exchange_weak(cur, signal, std::memory_order_acq_rel, std::memory_order_relaxed)) {}
  int none = CL_SUCCESS;
  q->error.compare_exchange_strong(none, err, std::memory_order_acq_rel);
}

static void setQueueError(_cl_command_queue* q, int err) {
  setQueueErrorAt(q, err, q->nextSignalVal + 1);
}

static void enqueuePendingEvent(_cl_command_queue* q, cl_event ev) {
  retainEvent(ev);
  q->pendingEvents.push_back(ev);
}

static std::vector<_cl_device_id> g_devices;
static std::once_flag g_devOnce;

static std::unordered_set<cl_mem> g_allocatedBuffers;
static std::mutex g_bufMutex;
static std::unordered_set<cl_command_queue> g_activeQueues;
static std::mutex g_queueMutex;

static void commitQueueUnlocked(_cl_command_queue* q);

static void retainQueue(cl_command_queue q) {
  if (q) q->refCount.fetch_add(1, std::memory_order_relaxed);
}

static void releaseQueue(cl_command_queue q) {
  if (q && q->refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    @autoreleasepool {
      if (q->sharedMtlEvent) { id<MTLEvent> ev = (__bridge_transfer id<MTLEvent>)q->sharedMtlEvent; (void)ev; }
      if (q->mtlQueue) { id<MTLCommandQueue> mq = (__bridge_transfer id<MTLCommandQueue>)q->mtlQueue; (void)mq; }
      cl_context const ctx = q->context;
      delete q;
      releaseContext(ctx);
    }
  }
}

// Commits what is queued and returns the group that empties once all the work committed so far is done.  With split, returns nil if
// the group is already empty (so later work on q cannot race into it before the caller waits); otherwise later work goes into a new
// group that empties only after this one does.
static dispatch_group_t commitAndGetGroup(cl_command_queue q, bool split) {
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(q->mtx);
    commitQueueUnlocked(q);
    dispatch_group_t const grp = q->group;
    if (split) {
      if (dispatch_group_wait(grp, DISPATCH_TIME_NOW) == 0) return nil;
      dispatch_group_t const next = dispatch_group_create();
      dispatch_group_enter(next);
      dispatch_group_notify(grp, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^{ dispatch_group_leave(next); });
      q->group = next;
    }
    return grp;
  }
}

static void waitCommitted(cl_command_queue q, bool split) {
  dispatch_group_t const grp = commitAndGetGroup(q, split);
  if (grp) dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
}

// Waits for the work queued so far, on every queue: the command buffers do not retain what they use.  Not clFinish, which waits for
// a moment when the queue is empty: with -workers that may be minutes away on another worker's queue, as that one keeps queueing.
static void drainActiveQueues() {
  std::vector<cl_command_queue> queues; {
    std::lock_guard<std::mutex> lk(g_queueMutex);
    queues.reserve(g_activeQueues.size());
    for (cl_command_queue q : g_activeQueues) {
      retainQueue(q);
      queues.push_back(q);
    }
  }
  for (cl_command_queue q : queues) {
    waitCommitted(q, true);
    releaseQueue(q);
  }
}

// The options every library is compiled with.  The MSL version is set explicitly, not left to a default that may depend on the
// macOS version and on what the binary was built for.  The kernels need MSL 2.3 (macOS 11), the first with long/ulong in buffers.
// Only the fences (see probeDeviceFence) need more: MSL 3.2, macOS 15.  So macOS 11 to 14 all compile the same language.
static MTLCompileOptions* makeCompileOptions() {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if PRPLL_SDK_MACOS_15
  if (@available(macOS 15.0, *)) {
    opts.languageVersion = MTLLanguageVersion3_2;
    opts.mathMode = MTLMathModeSafe;
    return opts;
  }
#endif
  opts.languageVersion = MTLLanguageVersion2_3;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
  return opts;
}

struct FillPipelines {
  id<MTLComputePipelineState> pso1 = nil;
  id<MTLComputePipelineState> pso4 = nil;
  id<MTLComputePipelineState> pso8 = nil;
};

// The fill kernels for a device, compiled at the first call for it.  Null if that fails.
static const FillPipelines* fillPipelines(id<MTLDevice> dev) {
  static std::mutex mtx;
  static std::unordered_map<void*, FillPipelines> cache;   // keyed by the bridged id<MTLDevice>
  std::lock_guard<std::mutex> lk(mtx);
  void* const key = (__bridge void*)dev;
  if (auto it = cache.find(key); it != cache.end()) return &it->second;
  NSString* src =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void fill1(device uchar* dst [[buffer(0)]], constant uchar& pat [[buffer(1)]], constant ulong& base [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) { if (i < n) dst[base + i] = pat; }\n"
     "kernel void fill4(device uint*  dst [[buffer(0)]], constant uint&  pat [[buffer(1)]], constant ulong& base [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) { if (i < n) dst[base + i] = pat; }\n"
     "kernel void fill8(device ulong* dst [[buffer(0)]], constant ulong& pat [[buffer(1)]], constant ulong& base [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) { if (i < n) dst[base + i] = pat; }\n";
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:makeCompileOptions() error:&err];
  if (!lib) {
    fprintf(stderr, "Metal fill kernels failed to compile: %s\n", err ? [[err localizedDescription] UTF8String] : "?");
    return nullptr;
  }
  FillPipelines fill;
  auto makePso = [&](NSString* fnName) -> id<MTLComputePipelineState> {
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
      fprintf(stderr, "Metal fill function '%s' not found\n", [fnName UTF8String]);
      return nil;
    }
    NSError* psoErr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&psoErr];
    if (!pso) {
      fprintf(stderr, "Metal fill pipeline '%s' creation failed: %s\n",
              [fnName UTF8String], psoErr ? [[psoErr localizedDescription] UTF8String] : "?");
    }
    return pso;
  };
  if (!(fill.pso1 = makePso(@"fill1")) || !(fill.pso4 = makePso(@"fill4")) || !(fill.pso8 = makePso(@"fill8"))) {
    return nullptr;
  }
  return &cache.emplace(key, fill).first->second;
}

// Runs a fill kernel over n elements.  Whole threadgroups, not dispatchThreads: that needs nonuniform threadgroups, which Apple's
// feature tables list for the Apple4 and Mac2 GPU families only, and macOS 11 also runs on older (Mac1) GPUs.  The kernels skip
// the threads past n in the last group.
static void dispatchFill(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                         id<MTLBuffer> mb, const void* pat, size_t patSize,
                         uint64_t baseElem, uint64_t count) {
  size_t const groupSize = std::min<size_t>(256, [pso maxTotalThreadsPerThreadgroup]);
  [enc setComputePipelineState:pso];
  [enc setBuffer:mb offset:0 atIndex:0];
  [enc setBytes:pat length:patSize atIndex:1];
  constexpr uint64_t maxChunk = 1ULL << 30;
  for (uint64_t done = 0; done < count; ) {
    uint64_t const base = baseElem + done;
    uint32_t const n = uint32_t(std::min<uint64_t>(count - done, maxChunk));
    [enc setBytes:&base length:sizeof(base) atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((size_t(n) + groupSize - 1) / groupSize, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(groupSize, 1, 1)];
    done += n;
  }
}

static void enumerateDevices() {
  std::call_once(g_devOnce, [] {
    @autoreleasepool {
      NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
      if (!devs || [devs count] == 0) {
        id<MTLDevice> def = MTLCreateSystemDefaultDevice();
        if (def) {
          _cl_device_id d;
          d.mtlDevice = (__bridge_retained void*)def;
          g_devices.push_back(d);
        }
      } else {
        for (id<MTLDevice> dev in devs) {
          _cl_device_id d;
          d.mtlDevice = (__bridge_retained void*)dev;
          g_devices.push_back(d);
        }
      }
    }
  });
}

// ensureCmdBuf, ensureComputeEnc and newBlitEnc return nil if Metal has none to give.  Messages to nil do nothing, so the caller must
// return an error, before it makes an event that would never complete.  The queue reports the error from then on.
static id<MTLCommandBuffer> ensureCmdBuf(_cl_command_queue* q) {
  if (!q->activeCmdBuf) [[unlikely]] {
    id<MTLCommandQueue> mq = (__bridge id<MTLCommandQueue>)q->mtlQueue;
    id<MTLCommandBuffer> cb = [mq commandBufferWithUnretainedReferences];
    if (!cb) [[unlikely]] cb = [mq commandBuffer];
    if (!cb) [[unlikely]] {
      fprintf(stderr, "Metal: can't create a command buffer\n");
      setQueueError(q, CL_OUT_OF_RESOURCES);
      return nil;
    }
    q->activeCmdBuf = (__bridge_retained void*)cb;
    q->activeCmdBufFirstSignal = q->nextSignalVal + 1;
  }
  return (__bridge id<MTLCommandBuffer>)q->activeCmdBuf;
}

static void endComputeEnc(_cl_command_queue* q) {
  if (q->activeCompEnc) {
    id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)q->activeCompEnc;
    q->activeCompEnc = nullptr;
    resetEncoderCache(q);
    [enc endEncoding];
  }
}

static id<MTLComputeCommandEncoder> ensureComputeEnc(_cl_command_queue* q) {
  if (!q->activeCompEnc) [[unlikely]] {
    id<MTLCommandBuffer> cb = ensureCmdBuf(q);
    if (!cb) [[unlikely]] return nil;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) [[unlikely]] {
      fprintf(stderr, "Metal: can't create a compute encoder\n");
      setQueueError(q, CL_OUT_OF_RESOURCES);
      return nil;
    }
    q->activeCompEnc = (__bridge_retained void*)enc;
    resetEncoderCache(q);
  }
  return (__bridge id<MTLComputeCommandEncoder>)q->activeCompEnc;
}

static id<MTLBlitCommandEncoder> newBlitEnc(_cl_command_queue* q) {
  endComputeEnc(q);
  id<MTLCommandBuffer> cb = ensureCmdBuf(q);
  if (!cb) [[unlikely]] return nil;
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  if (!blit) [[unlikely]] {
    fprintf(stderr, "Metal: can't create a blit encoder\n");
    setQueueError(q, CL_OUT_OF_RESOURCES);
  }
  return blit;
}

static void commitQueueUnlocked(_cl_command_queue* q) {
  endComputeEnc(q);
  if (!q->activeCmdBuf) return;

  id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)q->activeCmdBuf;
  q->activeCmdBuf = nullptr;
  q->pendingDispatches = 0;
  u64 const cbFirstSignal = q->activeCmdBufFirstSignal;

  auto cbs = std::move(q->pendingCallbacks);
  auto evs = std::move(q->pendingEvents);
  dispatch_group_t grp = q->group;
  dispatch_group_enter(grp);

  // clFinish waits for the group, and a queue is finished before it is deleted, so q is valid until dispatch_group_leave
  [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
    if ([completed status] == MTLCommandBufferStatusError) {
      fprintf(stderr, "Metal CommandBuffer Error: %s\n",
              [completed error] ? [[[completed error] localizedDescription] UTF8String] : "?");
      setQueueErrorAt(q, CL_OUT_OF_RESOURCES, cbFirstSignal);
    }
    int const st = q->error.load(std::memory_order_acquire);    // CL_SUCCESS is CL_COMPLETE
    double const secs = q->profiling ? [completed GPUEndTime] - [completed GPUStartTime] : 0;
    if (st == CL_COMPLETE) {
      for (auto& fn : cbs) fn();
    }
    for (cl_event ev : evs) {
      if (ev) {
        ev->endNs = secs > 0 ? u64(secs * 1e9) : 0;
        ev->status.store(st, std::memory_order_release);
        ev->status.notify_all();
        releaseEvent(ev);
      }
    }
    dispatch_group_leave(grp);
  }];

  [cb commit];
}

// An event for the command just encoded; it completes with the active command buffer.
static cl_event newPendingEvent(_cl_command_queue* q, u32 commandType) {
  auto* ev = new _cl_event;
  retainQueue(q);
  ev->ownerQueue = q;
  ev->hasTimings = q->profiling;
  ev->status.store(CL_RUNNING, std::memory_order_relaxed);
  ev->commandType = commandType;
  enqueuePendingEvent(q, ev);
  return ev;
}

static cl_event newCompleteEvent(bool hasTimings, u32 commandType) {
  auto* ev = new _cl_event;
  ev->hasTimings = hasTimings;
  ev->status.store(CL_COMPLETE, std::memory_order_relaxed);
  ev->commandType = commandType;
  return ev;
}

// The GPU times are per command buffer, so with profiling every command gets one of its own: call this before and after encoding it.
static void splitForProfiling(_cl_command_queue* q) {
  if (q->profiling) [[unlikely]] commitQueueUnlocked(q);
}

// A shared buffer with size bytes from ptr
static id<MTLBuffer> newStagingBuffer(id<MTLDevice> dev, const void* ptr, size_t size) {
  id<MTLBuffer> mb = [dev newBufferWithLength:std::max<size_t>(size, 16) options:MTLResourceStorageModeShared];
  if (mb && ptr) memcpy([mb contents], ptr, size);
  return mb;
}

// Ends a blocking command: waits for it, and drops its event if it failed, as the caller gets the error code instead.
static int finishBlocking(cl_command_queue q, cl_event* event) {
  int const err = clFinish(q);
  if (err != CL_SUCCESS && event) { releaseEvent(*event); *event = nullptr; }
  return err;
}

static bool inBounds(cl_mem buf, size_t offset, size_t size) { return offset <= buf->size && size <= buf->size - offset; }

// The first line of a cached kernel.  It names the translator that made it: the cache key covers the OpenCL source, not the translator.
static const std::string& cacheMagic() {
  static const std::string magic = "PRPLL-METAL-V3 " + metalTranslatorId() + "\n";
  return magic;
}

static std::string serializeProgram(const _cl_program* p) {
  std::ostringstream hdr;
  hdr << cacheMagic();
  hdr << p->kernelWgSizes.size() << "\n";
  for (const auto& [kname, wg] : p->kernelWgSizes) {
    uint64_t mask = 0;
    if (auto it = p->kernelBufMasks.find(kname); it != p->kernelBufMasks.end()) mask = it->second;
    int numArgs = 0;
    if (auto it = p->kernelNumArgs.find(kname); it != p->kernelNumArgs.end()) numArgs = it->second;
    hdr << kname << " " << wg << " " << mask << " " << numArgs << "\n";
  }
  std::string const header = hdr.str();
  std::string out;
  out.reserve(header.size() + p->mslSource.size());
  out.append(header);
  out.append(p->mslSource);
  return out;
}

static std::string getSerializedProgram(_cl_program* p) {
  std::lock_guard<std::mutex> lk(p->binaryMtx);
  if (p->cachedBinary.empty()) {
    p->cachedBinary = serializeProgram(p);
  }
  return p->cachedBinary;
}

static size_t getSerializedProgramSize(_cl_program* p) {
  std::lock_guard<std::mutex> lk(p->binaryMtx);
  if (p->cachedBinary.empty()) {
    p->cachedBinary = serializeProgram(p);
  }
  return p->cachedBinary.size();
}

static int writeInfo(size_t size, void* value, size_t* sizeRet, const void* src, size_t len) {
  if (sizeRet) *sizeRet = len;
  if (value) {
    if (size < len) return CL_INVALID_VALUE;
    memcpy(value, src, len);
  }
  return CL_SUCCESS;
}

static bool deserializeProgram(_cl_program* p, std::string_view blob) {
  if (!blob.starts_with(cacheMagic())) return false;
  blob.remove_prefix(cacheMagic().size());

  auto nextLine = [&]() -> std::string_view {
    size_t nl = blob.find('\n');
    if (nl == std::string_view::npos) return {};
    std::string_view line = blob.substr(0, nl);
    blob.remove_prefix(nl + 1);
    return line;
  };

  size_t count = 0;
  std::string_view countLine = nextLine();
  if (auto [ptr, ec] = std::from_chars(countLine.data(), countLine.data() + countLine.size(), count);
      ec != std::errc{}) {
    return false;
  }

  for (size_t i = 0; i < count; ++i) {
    std::string_view line = nextLine();
    size_t sp1 = line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    size_t sp2 = line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return false;
    size_t sp3 = line.find(' ', sp2 + 1);
    if (sp3 == std::string_view::npos) return false;

    std::string_view kname = line.substr(0, sp1);
    std::string_view wgSv  = line.substr(sp1 + 1, sp2 - sp1 - 1);
    std::string_view mskSv = line.substr(sp2 + 1, sp3 - sp2 - 1);
    std::string_view numSv = line.substr(sp3 + 1);

    int wg = 256;
    uint64_t mask = 0;
    int numArgs = 0;
    if (std::from_chars(wgSv.data(), wgSv.data() + wgSv.size(), wg).ec != std::errc{}) return false;
    if (std::from_chars(mskSv.data(), mskSv.data() + mskSv.size(), mask).ec != std::errc{}) return false;
    if (std::from_chars(numSv.data(), numSv.data() + numSv.size(), numArgs).ec != std::errc{}) return false;
    if (numArgs < 0 || numArgs > _cl_kernel::MAX_ARGS) return false;

    std::string key(kname);
    p->kernelWgSizes[key] = wg;
    p->kernelNumArgs[key] = numArgs;
    p->kernelBufMasks[std::move(key)] = mask;
  }

  p->mslSource.assign(blob.data(), blob.size());
  return !p->mslSource.empty();
}

// Compiles a kernel using the fences carryFused needs (atomic_thread_fence with thread_scope: MSL 3.2, macOS 15, Apple
// silicon) and builds its pipeline, which also catches a GPU that the compiler accepts but the driver rejects.
static bool probeDeviceFence([[maybe_unused]] id<MTLDevice> dev) {
#if PRPLL_SDK_MACOS_15
  if (@available(macOS 15.0, *)) {
    @autoreleasepool {
      NSString* src =
        @"#include <metal_stdlib>\n"
         "using namespace metal;\n"
         "kernel void prpll_fence_probe(device atomic_uint* p [[buffer(0)]]) {\n"
         "  atomic_store_explicit(p, 1u, memory_order_relaxed);\n"
         "  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
         "  atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);\n"
         "}\n";
      NSError* err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:src options:makeCompileOptions() error:&err];
      if (!lib) { return false; }
      id<MTLFunction> fn = [lib newFunctionWithName:@"prpll_fence_probe"];
      if (!fn) { return false; }
      return [dev newComputePipelineStateWithFunction:fn error:&err] != nil;
    }
  }
#endif
  return false;
}

bool metalHasDeviceFence(cl_device_id device) {
  static std::mutex mtx;
  static std::unordered_map<void*, bool> cache;   // keyed by the bridged id<MTLDevice>
  std::lock_guard<std::mutex> lock(mtx);
  if (auto it = cache.find(device->mtlDevice); it != cache.end()) { return it->second; }
  bool const ok = probeDeviceFence((__bridge id<MTLDevice>)device->mtlDevice);
  cache.emplace(device->mtlDevice, ok);
  return ok;
}

// A SIMD-group width that every width this GPU may choose divides: 32 on Apple GPUs, 64 on the AMD GPUs of Intel Macs (Intel's
// are 8 to 32).
static int maxSimdWidth(id<MTLDevice> dev) { return [dev supportsFamily:MTLGPUFamilyApple1] ? 32 : 64; }

static int buildMetalLibrary(_cl_program* prog) {
  @autoreleasepool {
    if (prog->mtlLibrary) return CL_SUCCESS;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)prog->context->dev->mtlDevice;
    MTLCompileOptions* opts = makeCompileOptions();
    // Turns on the fences in the prelude (metal_preprocess.cpp); without it they are empty and Gpu uses long carry.
    opts.preprocessorMacros = @{ @"PRPLL_DEVICE_FENCE" : metalHasDeviceFence(prog->context->dev) ? @1 : @0 };

    NSError* err = nil;
    NSString* nsSrc = [[NSString alloc] initWithBytes:prog->mslSource.data()
                                               length:prog->mslSource.size()
                                             encoding:NSUTF8StringEncoding];
    id<MTLLibrary> lib = [dev newLibraryWithSource:nsSrc options:opts error:&err];
    if (!lib) {
      prog->buildLog = err ? [[err localizedDescription] UTF8String] : "Unknown Metal compile error";
      static std::atomic<int> failIdx{0};
      int idx = failIdx++;
      if (idx < 10) {
        std::string dumpName = "prpll_metal_fail_" + std::to_string(idx) + ".metal";
        std::ofstream df(dumpName);
        df << "// ERROR: " << prog->buildLog << "\n" << prog->mslSource;
        fprintf(stderr, "Metal shader compile failed (dumped to %s):\n%s\n",
                dumpName.c_str(), prog->buildLog.c_str());
      }
      return CL_BUILD_PROGRAM_FAILURE;
    }
    prog->mtlLibrary = (__bridge_retained void*)lib;
    prog->compiled = true;
    return CL_SUCCESS;
  }
}

extern "C" {

unsigned clGetPlatformIDs(unsigned num, cl_platform_id* platforms, unsigned* numRet) {
  static _cl_platform_id s_plat;
  if (numRet) *numRet = 1;
  if (platforms && num >= 1) platforms[0] = &s_plat;
  return CL_SUCCESS;
}

int clGetDeviceIDs(cl_platform_id, cl_device_type, unsigned num, cl_device_id* devices, unsigned* numRet) {
  enumerateDevices();
  unsigned n = unsigned(g_devices.size());
  if (n == 0) {
    fprintf(stderr, "Error: No Metal-compatible GPU found on this system.\n");
    return CL_DEVICE_NOT_FOUND;
  }
  if (numRet) *numRet = n;
  if (devices) {
    for (unsigned i = 0; i < std::min(num, n); ++i) devices[i] = &g_devices[i];
  }
  return CL_SUCCESS;
}

cl_context clCreateContext(const intptr_t*, unsigned nDevices, const cl_device_id* devices,
                           void (*)(const char*, const void*, size_t, void*), void*, int* err) {
  @autoreleasepool {
    if (!devices || nDevices == 0 || !devices[0] || !devices[0]->mtlDevice) {
      if (err) *err = CL_INVALID_DEVICE;
      return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)devices[0]->mtlDevice;
    if (!fillPipelines(dev)) { if (err) *err = CL_BUILD_PROGRAM_FAILURE; return nullptr; }
    id<MTLBuffer> dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> iq = dummy ? [dev newCommandQueue] : nil;
    if (!dummy || !iq) {
      if (err) *err = CL_OUT_OF_RESOURCES;
      return nullptr;
    }
    memset([dummy contents], 0, 64);
    auto* ctx = new _cl_context;
    ctx->dev = devices[0];
    ctx->dummyBuf = (__bridge_retained void*)dummy;
    ctx->initQueue = (__bridge_retained void*)iq;
    if (err) *err = CL_SUCCESS;
    return ctx;
  }
}

int clReleaseContext(cl_context ctx) {
  releaseContext(ctx);
  return CL_SUCCESS;
}

cl_program clCreateProgramWithSource(cl_context ctx, unsigned count, const char** strings,
                                     const size_t* lengths, int* err) {
  if (!ctx) { if (err) *err = CL_INVALID_CONTEXT; return nullptr; }
  if (count == 0 || !strings) { if (err) *err = CL_INVALID_VALUE; return nullptr; }
  auto* p = new _cl_program;
  retainContext(ctx);
  p->context = ctx;
  for (unsigned i = 0; i < count; ++i) {
    if (!strings[i]) {
      releaseContext(ctx);
      delete p;
      if (err) *err = CL_INVALID_VALUE;
      return nullptr;
    }
    if (lengths && lengths[i]) p->source.append(strings[i], lengths[i]);
    else p->source.append(strings[i]);
  }
  if (err) *err = CL_SUCCESS;
  return p;
}

cl_program clCreateProgramWithBinary(cl_context ctx, unsigned, const cl_device_id*, const size_t* lengths,
                                     const unsigned char** binaries, int* binaryStatus, int* err) {
  if (!ctx) { if (err) *err = CL_INVALID_CONTEXT; return nullptr; }
  if (!lengths || !binaries || !binaries[0] || lengths[0] == 0) {
    if (binaryStatus) binaryStatus[0] = CL_INVALID_VALUE;
    if (err) *err = CL_INVALID_VALUE;
    return nullptr;
  }
  auto* p = new _cl_program;
  retainContext(ctx);
  p->context = ctx;
  std::string_view blob(reinterpret_cast<const char*>(binaries[0]), lengths[0]);
  if (!deserializeProgram(p, blob) || buildMetalLibrary(p) != CL_SUCCESS) {
    if (binaryStatus) binaryStatus[0] = CL_INVALID_BINARY;
    if (err) *err = CL_INVALID_BINARY;
    releaseContext(ctx);
    delete p;
    return nullptr;
  }
  p->cachedBinary.assign(blob.data(), blob.size());
  if (binaryStatus) binaryStatus[0] = CL_SUCCESS;
  if (err) *err = CL_SUCCESS;
  return p;
}

int clCompileProgram(cl_program prog, unsigned, const cl_device_id*, const char* options,
                     unsigned numHeaders, const cl_program* headers, const char* const* headerNames,
                     void (*)(cl_program, void*), void*) {
  if (!prog) return CL_INVALID_PROGRAM;
  std::vector<std::pair<std::string, std::string>> hdrs;
  for (unsigned i = 0; i < numHeaders; ++i) {
    if (headers[i] && headerNames[i]) {
      hdrs.emplace_back(headerNames[i], headers[i]->source);
    }
  }
  try {
    prog->buildOptions = options ? options : "";
    auto res = compileOpenCLToMSL(prog->source, prog->buildOptions, hdrs);
    prog->mslSource = std::move(res.mslSource);
    {
      std::lock_guard<std::mutex> lk(prog->binaryMtx);
      prog->cachedBinary.clear();
    }
    prog->kernelWgSizes = std::move(res.kernelWgSizes);
    prog->kernelBufMasks = std::move(res.kernelBufMasks);
    prog->kernelNumArgs = std::move(res.kernelNumArgs);
    return buildMetalLibrary(prog);
  } catch (const std::exception& e) {
    prog->buildLog = e.what();
    return CL_COMPILE_PROGRAM_FAILURE;
  }
}

cl_program clLinkProgram(cl_context ctx, unsigned, const cl_device_id*, const char*,
                         unsigned nProgs, const cl_program* progs,
                         void (*)(cl_program, void*), void*, int* err) {
  @autoreleasepool {
    if (!ctx) { if (err) *err = CL_INVALID_CONTEXT; return nullptr; }
    if (!progs || nProgs == 0 || !progs[0] || !progs[0]->mtlLibrary) {
      if (err) *err = CL_LINK_PROGRAM_FAILURE;
      return nullptr;
    }
    auto* linked = new _cl_program;
    retainContext(ctx);
    linked->context = ctx;
    linked->mslSource = progs[0]->mslSource;
    {
      std::lock_guard<std::mutex> lk(progs[0]->binaryMtx);
      linked->cachedBinary = progs[0]->cachedBinary;
    }
    linked->buildOptions = progs[0]->buildOptions;
    linked->kernelWgSizes = progs[0]->kernelWgSizes;
    linked->kernelBufMasks = progs[0]->kernelBufMasks;
    linked->kernelNumArgs = progs[0]->kernelNumArgs;
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)progs[0]->mtlLibrary;
    linked->mtlLibrary = (__bridge_retained void*)lib;
    linked->compiled = true;
    if (err) *err = CL_SUCCESS;
    return linked;
  }
}

int clBuildProgram(cl_program prog, unsigned nDevices, const cl_device_id* devices,
                   const char* options, void (*)(cl_program, void*), void*) {
  if (!prog) return CL_INVALID_PROGRAM;
  if (prog->mtlLibrary) return CL_SUCCESS;
  if (!prog->mslSource.empty()) return buildMetalLibrary(prog);
  return clCompileProgram(prog, nDevices, devices, options, 0, nullptr, nullptr, nullptr, nullptr);
}

int clReleaseProgram(cl_program p) {
  @autoreleasepool {
    if (p) {
      if (p->mtlLibrary) { id<MTLLibrary> lib = (__bridge_transfer id<MTLLibrary>)p->mtlLibrary; (void)lib; }
      cl_context const ctx = p->context;
      delete p;
      releaseContext(ctx);
    }
    return CL_SUCCESS;
  }
}

int clGetProgramBuildInfo(cl_program prog, cl_device_id, cl_program_build_info info,
                          size_t size, void* value, size_t* sizeRet) {
  if (!prog) return CL_INVALID_PROGRAM;
  if (info == CL_PROGRAM_BUILD_LOG) {
    return writeInfo(size, value, sizeRet, prog->buildLog.c_str(), prog->buildLog.size() + 1);
  }
  return CL_INVALID_VALUE;
}

int clGetProgramInfo(cl_program prog, cl_program_info info, size_t size, void* value, size_t* sizeRet) {
  if (!prog) return CL_INVALID_PROGRAM;
  if (info == CL_PROGRAM_BINARY_SIZES) {
    size_t const sz = getSerializedProgramSize(prog);
    return writeInfo(size, value, sizeRet, &sz, sizeof(sz));
  } else if (info == CL_PROGRAM_BINARIES) {
    if (sizeRet) *sizeRet = sizeof(unsigned char*);
    if (value) {
      if (size < sizeof(unsigned char*)) return CL_INVALID_VALUE;
      auto* const* ptrs = (unsigned char**)value;
      if (ptrs[0]) {
        std::string const blob = getSerializedProgram(prog);
        memcpy(ptrs[0], blob.data(), blob.size());
      }
    }
    return CL_SUCCESS;
  }
  return CL_INVALID_VALUE;
}

cl_kernel clCreateKernel(cl_program prog, const char* name, int* err) {
  @autoreleasepool {
    if (!prog || !prog->mtlLibrary) { if (err) *err = CL_INVALID_PROGRAM; return nullptr; }
    if (!name) { if (err) *err = CL_INVALID_VALUE; return nullptr; }
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)prog->mtlLibrary;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
      if (err) *err = CL_INVALID_KERNEL_NAME;
      return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)prog->context->dev->mtlDevice;
    NSError* nsErr = nil;
    MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;
    desc.label = [NSString stringWithUTF8String:name];
    if (auto it = prog->kernelWgSizes.find(name); it != prog->kernelWgSizes.end() && it->second > 0) {
      desc.maxTotalThreadsPerThreadgroup = it->second;
      // A promise to the compiler, undefined behavior if false: a group of 32 is not a multiple of a 64-wide AMD SIMD-group
      if ((it->second % maxSimdWidth(dev)) == 0) {
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
      }
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&nsErr];
    if (!pso) {
      fprintf(stderr, "Metal pipeline creation failed for '%s': %s\n",
              name, nsErr ? [[nsErr description] UTF8String] : "?");     // with the error's domain, code and details
      if (err) *err = CL_INVALID_KERNEL;
      return nullptr;
    }
    auto const mask = prog->kernelBufMasks.find(name);
    auto const num = prog->kernelNumArgs.find(name);
    bool const hasMeta = mask != prog->kernelBufMasks.end() && num != prog->kernelNumArgs.end();
    if (hasMeta && (num->second < 0 || num->second > _cl_kernel::MAX_ARGS)) {
      fprintf(stderr, "Metal kernel '%s' has %d args (max %d)\n", name, num->second, _cl_kernel::MAX_ARGS);
      if (err) *err = CL_INVALID_KERNEL;
      return nullptr;
    }
    auto* k = new _cl_kernel;
    k->pso = (__bridge_retained void*)pso;
    k->name = name;
    if (auto it = prog->kernelWgSizes.find(name); it != prog->kernelWgSizes.end()) {
      k->reqWorkGroupSize = it->second;
    }
    if (hasMeta) {
      k->bufferArgMask = mask->second;
      k->numArgs = num->second;
      k->hasBufMask = true;
    }
    if (err) *err = CL_SUCCESS;
    return k;
  }
}

int clReleaseKernel(cl_kernel k) {
  @autoreleasepool {
    if (k) {
      drainActiveQueues();
      if (k->pso) { id<MTLComputePipelineState> p = (__bridge_transfer id<MTLComputePipelineState>)k->pso; (void)p; }
      delete k;
    }
    return CL_SUCCESS;
  }
}

int clSetKernelArg(cl_kernel k, unsigned pos, size_t size, const void* value) {
  if (!k || pos >= _cl_kernel::MAX_ARGS) return CL_INVALID_ARG_INDEX;
  if (int(pos) >= k->numArgs) {
    if (k->hasBufMask) return CL_INVALID_ARG_INDEX;
    k->numArgs = int(pos) + 1;
  }

  auto& slot = k->args[pos];
  bool isBufParam = ((k->bufferArgMask >> pos) & 1ULL) != 0;

  if (isBufParam) {
    if (size != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE;
    slot.isBuf = true;
    slot.buf = value ? *(const cl_mem*)value : nullptr;
    slot.size = sizeof(cl_mem);
    return CL_SUCCESS;
  }

  if (!k->hasBufMask && size == sizeof(cl_mem) && value) {
    cl_mem cand = *(const cl_mem*)value;
    if (cand) {
      std::lock_guard<std::mutex> lk(g_bufMutex);
      if (g_allocatedBuffers.contains(cand)) {
        slot.isBuf = true;
        slot.buf = cand;
        slot.size = size;
        return CL_SUCCESS;
      }
    }
  }

  if (!value) return CL_INVALID_ARG_VALUE;
  if (size == 0 || size > sizeof(slot.scalar)) return CL_INVALID_ARG_SIZE;
  slot.isBuf = false;
  slot.buf = nullptr;
  slot.size = size;
  memcpy(slot.scalar, value, size);
  return CL_SUCCESS;
}

cl_mem clCreateBuffer(cl_context ctx, cl_mem_flags flags, size_t size, void* hostPtr, int* err) {
  @autoreleasepool {
    if (!ctx || !ctx->dev || !ctx->dev->mtlDevice) { if (err) *err = CL_INVALID_CONTEXT; return nullptr; }
    if (size == 0) { if (err) *err = CL_INVALID_BUFFER_SIZE; return nullptr; }
    bool const wantsHostPtr = (flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) != 0;
    if ((wantsHostPtr && !hostPtr) || (!wantsHostPtr && hostPtr)) {
      if (err) *err = CL_INVALID_HOST_PTR;
      return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->dev->mtlDevice;
    size_t allocSz = std::max<size_t>(size, 16);
    bool hostMapped = (flags & (CL_MEM_ALLOC_HOST_PTR | CL_MEM_USE_HOST_PTR)) != 0;
    bool usePrivate = !hostMapped;

    bool const copy = wantsHostPtr && size > 0;
    id<MTLBuffer> mb = nil;
    if (!usePrivate) {
      mb = newStagingBuffer(dev, copy ? hostPtr : nullptr, size);
    } else {
      mb = [dev newBufferWithLength:allocSz options:MTLResourceStorageModePrivate];
      if (mb && copy) {
        id<MTLBuffer> stage = newStagingBuffer(dev, hostPtr, size);
        if (!stage) { if (err) *err = CL_MEM_OBJECT_ALLOCATION_FAILURE; return nullptr; }
        id<MTLCommandQueue> iq = (__bridge id<MTLCommandQueue>)ctx->initQueue;
        id<MTLCommandBuffer> cb = [iq commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:mb destinationOffset:0 size:size];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!blit || [cb status] != MTLCommandBufferStatusCompleted) {    // also if cb is nil
          fprintf(stderr, "Metal buffer upload failed: %s\n", [cb error] ? [[[cb error] localizedDescription] UTF8String] : "?");
          if (err) *err = CL_OUT_OF_RESOURCES;
          return nullptr;
        }
      }
    }

    if (!mb) {
      if (err) *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
      return nullptr;
    }
    auto* b = new _cl_mem;
    b->mtlBuffer = (__bridge_retained void*)mb;
    b->size = size;
    b->isPrivate = usePrivate;
    {
      std::lock_guard<std::mutex> lk(g_bufMutex);
      g_allocatedBuffers.insert(b);
    }
    if (err) *err = CL_SUCCESS;
    return b;
  }
}

int clReleaseMemObject(cl_mem buf) {
  @autoreleasepool {
    if (buf) {
      drainActiveQueues();
      {
        std::lock_guard<std::mutex> lk(g_bufMutex);
        g_allocatedBuffers.erase(buf);
      }
      if (buf->mtlBuffer) { id<MTLBuffer> mb = (__bridge_transfer id<MTLBuffer>)buf->mtlBuffer; (void)mb; }
      delete buf;
    }
    return CL_SUCCESS;
  }
}

cl_command_queue clCreateCommandQueueWithProperties(cl_context ctx, cl_device_id devId,
                                                    const cl_queue_properties* props, int* err) {
  @autoreleasepool {
    cl_device_id targetDev = devId ? devId : (ctx ? ctx->dev : nullptr);
    if (!ctx || !targetDev || !targetDev->mtlDevice) {
      if (err) *err = !ctx ? CL_INVALID_CONTEXT : CL_INVALID_DEVICE;
      return nullptr;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)targetDev->mtlDevice;
    id<MTLCommandQueue> mq = [dev newCommandQueueWithMaxCommandBufferCount:256];
    id<MTLEvent> sharedEv = mq ? [dev newEvent] : nil;
    dispatch_group_t grp = sharedEv ? dispatch_group_create() : nil;
    if (!mq || !sharedEv || !grp) { if (err) *err = CL_OUT_OF_RESOURCES; return nullptr; }

    auto* q = new _cl_command_queue;
    retainContext(ctx);
    q->context = ctx;
    q->device = targetDev;
    q->mtlQueue = (__bridge_retained void*)mq;
    q->sharedMtlEvent = (__bridge_retained void*)sharedEv;
    q->group = grp;
    if (props) {
      for (int i = 0; props[i]; i += 2) {
        if (props[i] == CL_QUEUE_PROPERTIES && (props[i + 1] & CL_QUEUE_PROFILING_ENABLE)) {
          q->profiling = true;
        }
      }
    }
    {
      std::lock_guard<std::mutex> lk(g_queueMutex);
      g_activeQueues.insert(q);
    }
    if (err) *err = CL_SUCCESS;
    return q;
  }
}

cl_command_queue clCreateCommandQueueWithPropertiesAPPLE(cl_context ctx, cl_device_id devId,
                                                         const cl_queue_properties* props, int* err) {
  return clCreateCommandQueueWithProperties(ctx, devId, props, err);
}

int clReleaseCommandQueue(cl_command_queue q) {
  if (q) {
    {
      std::lock_guard<std::mutex> lk(g_queueMutex);
      g_activeQueues.erase(q);
    }
    clFinish(q);
    std::vector<_cl_command_queue::WaitedEvent> waited; {
      std::lock_guard<std::mutex> lk(q->mtx);
      waited.swap(q->waitedEvents);
    }
    for (const auto& w : waited) { releaseEvent(w.ev); }  // break any cross-queue reference cycle via events
    releaseQueue(q);
  }
  return CL_SUCCESS;
}

static int enqueueWaitList(cl_command_queue q, unsigned nWaits, const cl_event* waits) {
  if ((nWaits > 0 && !waits) || (nWaits == 0 && waits != nullptr)) [[unlikely]] return CL_INVALID_EVENT_WAIT_LIST;
  if (nWaits == 0) [[likely]] return CL_SUCCESS;
  return clEnqueueMarkerWithWaitList(q, nWaits, waits, nullptr);
}

int clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, unsigned workDim,
                           const size_t*, const size_t* globalSize, const size_t* localSize,
                           unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (!q || !k || !globalSize || workDim == 0 || workDim > 2) [[unlikely]] return CL_INVALID_VALUE;
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) [[unlikely]] return werr;
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(q->mtx);

    for (int i = 0; i < k->numArgs; ++i) {
      if (!k->args[i].isBuf && k->args[i].size == 0) [[unlikely]] return CL_INVALID_KERNEL_ARGS;    // never set
    }

    size_t gsX = globalSize[0];
    size_t lsX = localSize ? localSize[0] : size_t(k->reqWorkGroupSize);
    size_t gsY = (workDim > 1) ? globalSize[1] : 1;
    size_t lsY = (workDim > 1 && localSize) ? localSize[1] : 1;
    if (gsX == 0 || gsY == 0) [[unlikely]] return CL_INVALID_GLOBAL_WORK_SIZE;
    // Metal counts whole groups; rounding up would run threads the caller did not ask for
    if (lsX == 0 || lsY == 0) [[unlikely]] return CL_INVALID_WORK_GROUP_SIZE;
    auto divide = [](size_t a, size_t b) { return std::has_single_bit(b) ? a >> std::countr_zero(b) : a / b; };
    size_t groupsX = divide(gsX, lsX);
    size_t groupsY = divide(gsY, lsY);
    if (groupsX * lsX != gsX || groupsY * lsY != gsY) [[unlikely]] return CL_INVALID_WORK_GROUP_SIZE;

    id<MTLBuffer> dummy = (__bridge id<MTLBuffer>)q->context->dummyBuf;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)k->pso;
    size_t const maxThreads = [pso maxTotalThreadsPerThreadgroup];
    if (lsX > maxThreads || lsY > maxThreads / lsX) [[unlikely]] return CL_INVALID_WORK_GROUP_SIZE;

    splitForProfiling(q);
    id<MTLComputeCommandEncoder> enc = ensureComputeEnc(q);
    if (!enc) [[unlikely]] return CL_OUT_OF_RESOURCES;
    if (q->profiling) [[unlikely]] {      // -time gives each kernel its own command buffer:  name it for Instruments
      NSString* const label = [NSString stringWithUTF8String:k->name.c_str()];
      ((__bridge id<MTLCommandBuffer>)q->activeCmdBuf).label = label;
      enc.label = label;
    }
    if (q->lastPso != k->pso) {
      [enc setComputePipelineState:pso];
      q->lastPso = k->pso;
    }
    for (int i = 0; i < k->numArgs; ++i) {
      const auto& a = k->args[i];
      if (a.isBuf) {
        id<MTLBuffer> mb = (a.buf && a.buf->mtlBuffer) ? (__bridge id<MTLBuffer>)a.buf->mtlBuffer : dummy;
        void* rawMb = (__bridge void*)mb;
        if (q->lastBuf[i] != rawMb) {
          [enc setBuffer:mb offset:0 atIndex:i];
          q->lastBuf[i] = rawMb;
        }
      } else if (a.size > 0) {
        [enc setBytes:a.scalar length:a.size atIndex:i];
        q->lastBuf[i] = nullptr;
      }
    }
    [enc dispatchThreadgroups:MTLSizeMake(groupsX, groupsY, 1)
        threadsPerThreadgroup:MTLSizeMake(lsX, lsY, 1)];

    if (event) [[unlikely]] *event = newPendingEvent(q, CL_COMMAND_NDRANGE_KERNEL);

    if (++q->pendingDispatches >= 64 || q->profiling) [[unlikely]] {
      commitQueueUnlocked(q);
    }
    return CL_SUCCESS;
  }
}

int clEnqueueReadBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking,
                        size_t offset, size_t size, void* ptr,
                        unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (!q || !buf || !ptr || size == 0 || !inBounds(buf, offset, size)) return CL_INVALID_VALUE;
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) [[unlikely]] return werr;
  @autoreleasepool {
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf->mtlBuffer;
    if (!buf->isPrivate && blocking) {
      if (int const err = clFinish(q); err != CL_SUCCESS) return err;
      memcpy(ptr, static_cast<const char*>([mb contents]) + offset, size);
      if (event) *event = newCompleteEvent(q->profiling, CL_COMMAND_READ_BUFFER);
      return CL_SUCCESS;
    }
    {
      std::lock_guard<std::mutex> lk(q->mtx);
      splitForProfiling(q);
      if (buf->isPrivate) {
        // Private GPU buffer: stage via MTLBlitCommandEncoder.  The callback also keeps the staging buffer alive.
        id<MTLDevice> dev = (__bridge id<MTLDevice>)q->device->mtlDevice;
        id<MTLBuffer> stage = newStagingBuffer(dev, nullptr, size);
        if (!stage) return CL_MEM_OBJECT_ALLOCATION_FAILURE;
        id<MTLBlitCommandEncoder> blit = newBlitEnc(q);
        if (!blit) [[unlikely]] return CL_OUT_OF_RESOURCES;
        [blit copyFromBuffer:mb sourceOffset:offset toBuffer:stage destinationOffset:0 size:size];
        [blit endEncoding];
        q->pendingCallbacks.emplace_back([stage, size, ptr]() { memcpy(ptr, [stage contents], size); });
      } else {
        if (!ensureCmdBuf(q)) [[unlikely]] return CL_OUT_OF_RESOURCES;
        q->pendingCallbacks.emplace_back([mb, offset, size, ptr]() {
          memcpy(ptr, static_cast<const char*>([mb contents]) + offset, size);
        });
      }
      if (event) *event = newPendingEvent(q, CL_COMMAND_READ_BUFFER);
      commitQueueUnlocked(q);
    }
    return blocking ? finishBlocking(q, event) : CL_SUCCESS;
  }
}

int clEnqueueWriteBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking,
                         size_t offset, size_t size, const void* ptr,
                         unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (!q || !buf || !ptr || size == 0 || !inBounds(buf, offset, size)) return CL_INVALID_VALUE;
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) [[unlikely]] return werr;
  @autoreleasepool {
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf->mtlBuffer;

    if (!buf->isPrivate && blocking) {
      if (int const err = clFinish(q); err != CL_SUCCESS) return err;
      memcpy(static_cast<char*>([mb contents]) + offset, ptr, size);
      if (event) *event = newCompleteEvent(q->profiling, CL_COMMAND_WRITE_BUFFER);
      return CL_SUCCESS;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)q->device->mtlDevice;
    id<MTLBuffer> stage = newStagingBuffer(dev, ptr, size);
    if (!stage) return CL_MEM_OBJECT_ALLOCATION_FAILURE;
    {
      std::lock_guard<std::mutex> lk(q->mtx);
      splitForProfiling(q);
      id<MTLBlitCommandEncoder> blit = newBlitEnc(q);
      if (!blit) [[unlikely]] return CL_OUT_OF_RESOURCES;
      [blit copyFromBuffer:stage sourceOffset:0 toBuffer:mb destinationOffset:offset size:size];
      [blit endEncoding];
      // The command buffer does not retain the staging buffer.  Blocking writes need this too: ARC may release a local after its last use.
      q->pendingCallbacks.emplace_back([stage]() { (void)stage; });
      if (event) *event = newPendingEvent(q, CL_COMMAND_WRITE_BUFFER);
      splitForProfiling(q);
    }
    return blocking ? finishBlocking(q, event) : CL_SUCCESS;
  }
}

int clEnqueueCopyBuffer(cl_command_queue q, cl_mem src, cl_mem dst,
                        size_t srcOffset, size_t dstOffset, size_t size,
                        unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (!q || !src || !dst || size == 0 || !inBounds(src, srcOffset, size) || !inBounds(dst, dstOffset, size)) return CL_INVALID_VALUE;
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) [[unlikely]] return werr;
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(q->mtx);
    splitForProfiling(q);
    id<MTLBlitCommandEncoder> blit = newBlitEnc(q);
    if (!blit) [[unlikely]] return CL_OUT_OF_RESOURCES;
    [blit copyFromBuffer:(__bridge id<MTLBuffer>)src->mtlBuffer sourceOffset:srcOffset
                toBuffer:(__bridge id<MTLBuffer>)dst->mtlBuffer destinationOffset:dstOffset
                    size:size];
    [blit endEncoding];
    if (event) *event = newPendingEvent(q, CL_COMMAND_COPY_BUFFER);
    splitForProfiling(q);
    return CL_SUCCESS;
  }
}

int clEnqueueFillBuffer(cl_command_queue q, cl_mem buf, const void* pattern,
                        size_t patternSize, size_t offset, size_t size,
                        unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (!q || !buf || !pattern || !inBounds(buf, offset, size)) return CL_INVALID_VALUE;
  if (patternSize != 1 && patternSize != 4 && patternSize != 8) return CL_INVALID_VALUE;
  if (offset % patternSize != 0 || size % patternSize != 0) return CL_INVALID_VALUE;
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) [[unlikely]] return werr;
  if (size == 0) {
    if (event) {
      if (nWaits > 0) {
        @autoreleasepool {
          std::lock_guard<std::mutex> lk(q->mtx);
          if (!ensureCmdBuf(q)) [[unlikely]] return CL_OUT_OF_RESOURCES;
          *event = newPendingEvent(q, CL_COMMAND_FILL_BUFFER);
          commitQueueUnlocked(q);
        }
      } else {
        *event = newCompleteEvent(q->profiling, CL_COMMAND_FILL_BUFFER);
      }
    }
    return CL_SUCCESS;
  }
  @autoreleasepool {
    const FillPipelines* const fill = fillPipelines((__bridge id<MTLDevice>)q->device->mtlDevice);
    if (!fill) return CL_OUT_OF_RESOURCES;
    std::lock_guard<std::mutex> lk(q->mtx);
    splitForProfiling(q);
    id<MTLComputeCommandEncoder> enc = ensureComputeEnc(q);
    if (!enc) [[unlikely]] return CL_OUT_OF_RESOURCES;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf->mtlBuffer;
    resetEncoderCache(q);

    if (patternSize == 8) {
      dispatchFill(enc, fill->pso8, mb, pattern, 8, offset / 8, size / 8);
    } else if (patternSize == 4 && offset % 8 == 0 && size % 8 == 0) {
      uint32_t p4;
      memcpy(&p4, pattern, 4);
      uint64_t p8 = uint64_t(p4) | (uint64_t(p4) << 32);
      dispatchFill(enc, fill->pso8, mb, &p8, 8, offset / 8, size / 8);
    } else if (patternSize == 4) {
      dispatchFill(enc, fill->pso4, mb, pattern, 4, offset / 4, size / 4);
    } else if (offset % 8 == 0 && size % 8 == 0) {
      uint8_t p1 = *static_cast<const uint8_t*>(pattern);
      uint64_t p8 = uint64_t(p1) * 0x0101010101010101ULL;
      dispatchFill(enc, fill->pso8, mb, &p8, 8, offset / 8, size / 8);
    } else {
      dispatchFill(enc, fill->pso1, mb, pattern, 1, offset, size);
    }

    if (event) *event = newPendingEvent(q, CL_COMMAND_FILL_BUFFER);
    splitForProfiling(q);
    return CL_SUCCESS;
  }
}

void* clEnqueueMapBuffer(cl_command_queue q, cl_mem buf, cl_bool blocking, cl_map_flags,
                         size_t offset, size_t size, unsigned nWaits, const cl_event* waits, cl_event* event, int* err) {
  if (event) *event = nullptr;
  if (!buf || !buf->mtlBuffer || buf->isPrivate || size == 0 || !inBounds(buf, offset, size)) {
    if (err) *err = CL_INVALID_VALUE;
    return nullptr;
  }
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) { if (err) *err = werr; return nullptr; }
  if (int const rc = blocking ? clFinish(q) : CL_SUCCESS; rc != CL_SUCCESS) { if (err) *err = rc; return nullptr; }
  id<MTLBuffer> mb = (__bridge id<MTLBuffer>)buf->mtlBuffer;
  if (err) *err = CL_SUCCESS;
  return static_cast<char*>([mb contents]) + offset;
}

int clEnqueueUnmapMemObject(cl_command_queue q, cl_mem, void*, unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (event) *event = nullptr;
  if (int const werr = enqueueWaitList(q, nWaits, waits); werr != CL_SUCCESS) return werr;
  return CL_SUCCESS;
}

int clEnqueueMarkerWithWaitList(cl_command_queue q, unsigned nWaits, const cl_event* waits, cl_event* event) {
  if (!q) return CL_INVALID_VALUE;
  if ((nWaits > 0 && !waits) || (nWaits == 0 && waits != nullptr)) return CL_INVALID_EVENT_WAIT_LIST;
  if (nWaits > 0 && waits) {
    for (unsigned i = 0; i < nWaits; ++i) {
      // Each pending event retains its ownerQueue.  Another queue can wait only for a marker, which signals an MTLEvent.
      if (waits[i] && waits[i]->ownerQueue && waits[i]->ownerQueue != q &&
          waits[i]->status.load(std::memory_order_acquire) == CL_RUNNING) {
        if (!waits[i]->mtlEvent) return CL_INVALID_OPERATION;
        clFlush(waits[i]->ownerQueue);
      }
    }
  }
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(q->mtx);
    if (nWaits > 0 && waits) {
      endComputeEnc(q);
      id<MTLCommandBuffer> cb = ensureCmdBuf(q);
      if (!cb) [[unlikely]] return CL_OUT_OF_RESOURCES;
      for (unsigned i = 0; i < nWaits; ++i) {
        if (!waits[i]) continue;
        int const st = waits[i]->status.load(std::memory_order_acquire);
        u64 const nextSig = q->nextSignalVal + 1;
        if (st < 0) {
          setQueueErrorAt(q, st, nextSig);  // what follows on this queue uses the failed command's results
        } else if (st == CL_RUNNING && waits[i]->mtlEvent) {
          // Same-queue commands are already serial on an in-order MTLCommandQueue; encoding a wait in the same
          // uncommitted command buffer as the matching signal is invalid in Metal.
          cl_command_queue const source = waits[i]->ownerQueue;
          if (source && source != q) {
            // Prune completed waits (folding any error at their recorded signalVal) and deduplicate same-(source, nextSig).
            size_t outIdx = 0;
            bool replaced = false;
            for (size_t j = 0; j < q->waitedEvents.size(); ++j) {
              auto w = q->waitedEvents[j];
              int const prevSt = w.ev->status.load(std::memory_order_acquire);
              if (prevSt != CL_RUNNING) {
                if (prevSt < 0) setQueueErrorAt(q, prevSt, w.beforeSignal);
                releaseEvent(w.ev);
                continue;
              }
              if (w.ev->ownerQueue == source && w.beforeSignal == nextSig) {
                retainEvent(waits[i]);
                releaseEvent(w.ev);
                w.ev = waits[i];
                replaced = true;
              }
              q->waitedEvents[outIdx++] = w;
            }
            q->waitedEvents.resize(outIdx);
            if (!replaced) {
              retainEvent(waits[i]);
              q->waitedEvents.push_back({waits[i], nextSig});
            }
            [cb encodeWaitForEvent:(__bridge id<MTLEvent>)waits[i]->mtlEvent value:waits[i]->signalVal];
          }
        }
      }
    }
    if (event) {
      u64 val = ++q->nextSignalVal;
      id<MTLEvent> me = (__bridge id<MTLEvent>)q->sharedMtlEvent;
      endComputeEnc(q);
      id<MTLCommandBuffer> cb = ensureCmdBuf(q);
      if (!cb) [[unlikely]] return CL_OUT_OF_RESOURCES;
      [cb encodeSignalEvent:me value:val];
      cl_event ev = newPendingEvent(q, CL_COMMAND_MARKER);
      ev->mtlEvent = (__bridge_retained void*)me;
      ev->signalVal = val;
      *event = ev;
    }
    return CL_SUCCESS;
  }
}

int clFlush(cl_command_queue q) {
  if (!q) return CL_SUCCESS;
  @autoreleasepool {
    std::lock_guard<std::mutex> lk(q->mtx);
    commitQueueUnlocked(q);
    return CL_SUCCESS;
  }
}

int clFinish(cl_command_queue q) {
  if (!q) return CL_SUCCESS;
  waitCommitted(q, false);
  // The markers of other queues that this one waited for have signalled on the GPU, but their CPU completion handlers
  // may not have written their error status yet.  Wait only on those specific events and upstream waits encoded at or
  // before each marker's signalVal (never stalling on future work on other queues).
  std::vector<_cl_command_queue::WaitedEvent> toCheck;
  {
    std::lock_guard<std::mutex> lk(q->mtx);
    toCheck.swap(q->waitedEvents);
  }
  std::unordered_set<cl_event> seen;
  seen.reserve(toCheck.size() * 2 + 4);
  for (const auto& w : toCheck) seen.insert(w.ev);
  for (size_t i = 0; i < toCheck.size(); ++i) {
    cl_event const ev = toCheck[i].ev;
    u64 const rootSig = toCheck[i].beforeSignal;
    while (ev->status.load(std::memory_order_acquire) == CL_RUNNING) {
      ev->status.wait(CL_RUNNING, std::memory_order_acquire);
    }
    if (int const st = ev->status.load(std::memory_order_acquire); st < 0) {
      setQueueErrorAt(q, st, rootSig);
    }
    if (cl_command_queue const src = ev->ownerQueue; src && src != q) {
      if (int const serr = src->error.load(std::memory_order_acquire);
          serr != CL_SUCCESS && src->errorSignal.load(std::memory_order_acquire) <= ev->signalVal) {
        setQueueErrorAt(q, serr, rootSig);
      }
      std::lock_guard<std::mutex> lk(src->mtx);
      for (const auto& up : src->waitedEvents) {
        if (up.beforeSignal <= ev->signalVal && seen.insert(up.ev).second) {
          retainEvent(up.ev);
          toCheck.push_back({up.ev, rootSig});
        }
      }
    }
    releaseEvent(ev);
  }
  return q->error.load(std::memory_order_acquire);
}

int clReleaseEvent(cl_event ev) {
  releaseEvent(ev);
  return CL_SUCCESS;
}

int clWaitForEvents(unsigned n, const cl_event* events) {
  int ret = CL_SUCCESS;
  for (unsigned i = 0; i < n; ++i) {
    cl_event ev = events[i];
    if (!ev) continue;
    if (ev->status.load(std::memory_order_acquire) == CL_RUNNING && ev->ownerQueue) {
      clFlush(ev->ownerQueue);
    }
    while (ev->status.load(std::memory_order_acquire) == CL_RUNNING) {
      ev->status.wait(CL_RUNNING, std::memory_order_acquire);
    }
    if (ev->status.load(std::memory_order_acquire) < 0) ret = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  }
  return ret;
}

int clGetEventInfo(cl_event ev, cl_event_info info, size_t size, void* value, size_t* sizeRet) {
  if (!ev) return CL_INVALID_VALUE;
  if (info == CL_EVENT_COMMAND_EXECUTION_STATUS) {
    int const st = ev->status.load(std::memory_order_acquire);
    return writeInfo(size, value, sizeRet, &st, sizeof(st));
  } else if (info == CL_EVENT_COMMAND_TYPE) {
    u32 const t = ev->commandType;
    return writeInfo(size, value, sizeRet, &t, sizeof(t));
  }
  return CL_INVALID_VALUE;
}

int clGetEventProfilingInfo(cl_event ev, cl_profiling_info info, size_t size, void* value, size_t* sizeRet) {
  if (!ev || !ev->hasTimings || ev->status.load(std::memory_order_acquire) != CL_COMPLETE) return CL_PROFILING_INFO_NOT_AVAILABLE;
  u64 ts = 0;
  if (info == CL_PROFILING_COMMAND_END || info == CL_PROFILING_COMMAND_COMPLETE) {
    ts = ev->endNs;
  } else if (info != CL_PROFILING_COMMAND_QUEUED && info != CL_PROFILING_COMMAND_SUBMIT && info != CL_PROFILING_COMMAND_START) {
    return CL_INVALID_VALUE;
  }
  return writeInfo(size, value, sizeRet, &ts, sizeof(ts));
}

int clGetDeviceInfo(cl_device_id d, cl_device_info info, size_t size, void* value, size_t* sizeRet) {
  if (!d || !d->mtlDevice) return CL_INVALID_DEVICE;
  @autoreleasepool {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)d->mtlDevice;
    switch (info) {
    case CL_DEVICE_NAME: {
      const char* s = [[dev name] UTF8String];
      size_t len = strlen(s) + 1;
      if (sizeRet) *sizeRet = len;
      if (value && size >= len) memcpy(value, s, len);
      return CL_SUCCESS;
    }
    case CL_DEVICE_VENDOR_ID: {
      u32 vid = 0x106B;
      if (sizeRet) *sizeRet = sizeof(vid);
      if (value && size >= sizeof(vid)) memcpy(value, &vid, sizeof(vid));
      return CL_SUCCESS;
    }
    case CL_DEVICE_DOUBLE_FP_CONFIG: {
      u64 cfg = 0;
      if (sizeRet) *sizeRet = sizeof(cfg);
      if (value && size >= sizeof(cfg)) memcpy(value, &cfg, sizeof(cfg));
      return CL_SUCCESS;
    }
    case CL_DEVICE_MAX_WORK_GROUP_SIZE: {
      size_t wg = [dev maxThreadsPerThreadgroup].width;
      if (sizeRet) *sizeRet = sizeof(wg);
      if (value && size >= sizeof(wg)) memcpy(value, &wg, sizeof(wg));
      return CL_SUCCESS;
    }
    case CL_DEVICE_LOCAL_MEM_SIZE: {
      u64 lmem = [dev maxThreadgroupMemoryLength];
      if (sizeRet) *sizeRet = sizeof(lmem);
      if (value && size >= sizeof(lmem)) memcpy(value, &lmem, sizeof(lmem));
      return CL_SUCCESS;
    }
    case CL_DEVICE_GLOBAL_MEM_SIZE: {
      u64 gmem = [dev recommendedMaxWorkingSetSize];
      if (sizeRet) *sizeRet = sizeof(gmem);
      if (value && size >= sizeof(gmem)) memcpy(value, &gmem, sizeof(gmem));
      return CL_SUCCESS;
    }
    case CL_DEVICE_GLOBAL_FREE_MEMORY_AMD: {
      u64 maxMem  = [dev recommendedMaxWorkingSetSize];
      u64 usedMem = [dev currentAllocatedSize];
      if (maxMem == 0) return CL_INVALID_VALUE;    // not known
      u64 freeKB  = (maxMem > usedMem ? maxMem - usedMem : 0) / 1024;
      if (sizeRet) *sizeRet = sizeof(freeKB);
      if (value && size >= sizeof(freeKB)) memcpy(value, &freeKB, sizeof(freeKB));
      return CL_SUCCESS;
    }
    case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: {
      u64 l2 = 0;    // Metal can't tell.  Not a guess: -tune would skip timings based on it.
      if (sizeRet) *sizeRet = sizeof(l2);
      if (value && size >= sizeof(l2)) memcpy(value, &l2, sizeof(l2));
      return CL_SUCCESS;
    }
    case CL_DEVICE_TOPOLOGY_AMD: {
      uint64_t regId = [dev registryID];
      cl_device_topology_amd top{};
      top.pcie.type     = 1;
      top.pcie.bus      = char((regId >> 16) & 0xFF);
      top.pcie.device   = char((regId >> 8) & 0xFF);
      top.pcie.function = char(regId & 0x7);
      if (sizeRet) *sizeRet = sizeof(top);
      if (value && size >= sizeof(top)) memcpy(value, &top, sizeof(top));
      return CL_SUCCESS;
    }
    case CL_DRIVER_VERSION:
    case CL_DEVICE_VERSION: {
      NSString* osVer = [[NSProcessInfo processInfo] operatingSystemVersionString];
      std::string vs = "Metal (" + std::string([osVer UTF8String]) + ")";
      size_t len = vs.size() + 1;
      if (sizeRet) *sizeRet = len;
      if (value && size >= len) memcpy(value, vs.c_str(), len);
      return CL_SUCCESS;
    }
    case CL_DEVICE_PLATFORM: {
      cl_platform_id p = nullptr;
      clGetPlatformIDs(1, &p, nullptr);
      if (sizeRet) *sizeRet = sizeof(p);
      if (value && size >= sizeof(p)) memcpy(value, &p, sizeof(p));
      return CL_SUCCESS;
    }
    default:
      return CL_INVALID_VALUE;
    }
  }
}

int clGetPlatformInfo(cl_platform_id, cl_device_info info, size_t size, void* value, size_t* sizeRet) {
  const char* s = (info == CL_PLATFORM_NAME) ? "Apple Metal" : "Metal (PRPLL Metal Backend)";
  size_t len = strlen(s) + 1;
  if (sizeRet) *sizeRet = len;
  if (value && size >= len) memcpy(value, s, len);
  return CL_SUCCESS;
}

int clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info info, size_t size, void* value, size_t* sizeRet) {
  if (!q) return CL_INVALID_VALUE;
  if (info == CL_QUEUE_CONTEXT) {
    return writeInfo(size, value, sizeRet, &q->context, sizeof(q->context));
  } else if (info == CL_QUEUE_DEVICE) {
    return writeInfo(size, value, sizeRet, &q->device, sizeof(q->device));
  }
  return CL_INVALID_VALUE;
}

int clGetKernelInfo(cl_kernel k, cl_kernel_info info, size_t size, void* value, size_t* sizeRet) {
  if (!k) return CL_INVALID_KERNEL;
  if (info == CL_KERNEL_NUM_ARGS) {
    int const n = k->numArgs;
    return writeInfo(size, value, sizeRet, &n, sizeof(n));
  } else if (info == CL_KERNEL_ATTRIBUTES) {
    const char empty[] = "";
    return writeInfo(size, value, sizeRet, empty, sizeof(empty));
  }
  return CL_INVALID_VALUE;
}

int clGetKernelArgInfo(cl_kernel k, unsigned pos, cl_kernel_arg_info info, size_t size, void* value, size_t* sizeRet) {
  if (!k) return CL_INVALID_KERNEL;
  if (info == CL_KERNEL_ARG_NAME) {
    char buf[32];
    snprintf(buf, sizeof(buf), "arg%u", pos);
    return writeInfo(size, value, sizeRet, buf, strlen(buf) + 1);
  }
  return CL_INVALID_VALUE;
}

int clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id, cl_kernel_work_group_info info,
                             size_t size, void* value, size_t* sizeRet) {
  if (!k || !k->pso) return CL_INVALID_KERNEL;
  @autoreleasepool {
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)k->pso;
    if (info == CL_KERNEL_COMPILE_WORK_GROUP_SIZE) {
      size_t const wgs[3] = {size_t(k->reqWorkGroupSize), 1, 1};
      return writeInfo(size, value, sizeRet, wgs, sizeof(wgs));
    } else if (info == CL_KERNEL_WORK_GROUP_SIZE) {
      size_t const maxT = [pso maxTotalThreadsPerThreadgroup];
      return writeInfo(size, value, sizeRet, &maxT, sizeof(maxT));
    } else if (info == CL_KERNEL_PRIVATE_MEM_SIZE) {
      u64 const zero = 0;
      return writeInfo(size, value, sizeRet, &zero, sizeof(zero));
    }
    return CL_INVALID_VALUE;
  }
}

void* clGetExtensionFunctionAddressForPlatform(cl_platform_id, const char*) {
  return nullptr;
}

void* clSVMAlloc(cl_context, cl_svm_mem_flags, size_t, unsigned) { return nullptr; }
void clSVMFree(cl_context, void*) {}
int clSetKernelArgSVMPointer(cl_kernel, unsigned, const void*) { return CL_INVALID_OPERATION; }

} // extern "C"