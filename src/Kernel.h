// Copyright (C) Mihai Preda.

#pragma once

#include "Queue.h"
#include "Buffer.h"
#include "common.h"

#include <future>
#include <string>
#include <vector>
#include <utility>

class KernelCompiler;
class TimeInfo;

class Kernel {
  const string name;
  KernelCompiler* compiler;
  const string fileName;
  const string nameInFile;
  const string defines;
  
  TimeInfo *timeInfo;

  Queue* queue;
  size_t workSizeX;
  size_t const defaultWorkSizeX;
  size_t workOffsetX = 0;
  size_t workSizeY;
  u32 groupSize = 0;
  
  KernelHolder kernel;
  std::future<KernelHolder> pendingKernel;
  cl_device_id deviceId;
  std::vector<std::pair<u32, cl_mem>> pendingArgs;

public:
  Kernel(string_view name, KernelCompiler* compiler,
         TimeInfo* timeInfo, Queue* queue,
         string_view fileName, string_view nameInFile,
         size_t workSize, string_view defines = "");

  ~Kernel();

  void startLoad(KernelCompiler* compiler);
  void finishLoad();
  // Start compiling (or loading) the kernel now, in the background, if that hasn't started:  its first run then only waits for it.
  // The CUDA build compiles up to eight kernels at once (see KernelCompiler::load), which loading on first run, one after another,
  // never does.
  void prefetch() { if (!kernel && !pendingKernel.valid()) { startLoad(compiler); } }

  [[nodiscard]] bool isLoaded() const { return bool(kernel); }
  [[nodiscard]] cl_kernel handle() const { return kernel.get(); }
  [[nodiscard]] const TimeInfo* getTimeInfo() const { return timeInfo; }

  // Change which queue is used to run a kernel
  void setQueue(Queue *q) { if (q != NULL) queue = q; }

  // Change number of kernels to execute.  Usually this is set by Gpu.cpp at object creation (by setting the total number of work-items in workSizeX).
  // L2 striping requires the ability to change this setting on-the-fly.  One and two dimensional kernels are supported.
  void setKernelsToExecute(size_t nX, size_t nY = 1);

  // The number of workgroups of the work size set at object creation
  [[nodiscard]] u32 defaultGroups();

  // Start the next launches at this workgroup (the global work offset; the kernel must add it to its group ids itself)
  void setGroupOffset(u32 groups);

  template<typename... Args> void setFixedArgs(int pos, const Args &...tail) { setArgs(pos, tail...); }

  template<typename... Args> void operator()(const Args &...args) {
    if (!kernel) {
      if (!pendingKernel.valid()) { startLoad(compiler); }
      finishLoad();
    }
    if (!kernel) { throw std::runtime_error("OpenCL kernel "s + name + " not found"); }
    setArgs(0, args...);
    run();
  }

private:
  template<typename T> void setArgs(int pos, const shared_ptr<Buffer<T>>& buf) { setArgs(pos, buf->get()); }
  template<typename T> void setArgs(int pos, const Buffer<T>* buf) { setArgs(pos, buf->get()); }
  template<typename T> void setArgs(int pos, const Buffer<T>& buf) { setArgs(pos, buf.get()); }

  void setArgs(int pos, cl_mem arg) {
    if (kernel) {
      ::setArg(kernel.get(), pos, arg, name);
    } else {
      pendingArgs.emplace_back(pos, arg);
    }
  }

  template<typename T> void setArgs(int pos, const T &arg) { ::setArg(kernel.get(), pos, arg, name); }
  
  template<typename T, typename... Args> void setArgs(int pos, const T &arg, const Args &...tail) {
    setArgs(pos, arg);
    setArgs(pos + 1, tail...);
  }
  
  void run();
};
