// Copyright (C) Mihai Preda.

#pragma once

#include "clwrap.h"
#include "AllocTrac.h"
#include "Context.h"
#include "Queue.h"

#include <memory>
#include <vector>
#include <cassert>

class TimeInfo;

template<typename T>
class Buffer {
private:
  std::unique_ptr<cl_mem> ptr;

public:
  const size_t size{};

private:
  AllocTrac allocTrac;

  Queue* queue;
  TimeInfo *tInfo;

  Buffer(cl_context context, TimeInfo *tInfo, Queue* queue, size_t size, unsigned flags, const T* ptr = nullptr)
    : ptr{size == 0 ? nullptr : makeBuf_(context, flags, size * sizeof(T), ptr)}
    , size{size}
    , allocTrac(size * sizeof(T), context)
    , queue{queue}
    , tInfo{tInfo}
  {}

  void fill(T value, size_t sizeOrFull = 0) {
    assert(sizeOrFull <= size);
    auto fillSize = sizeOrFull ? sizeOrFull : size;
    queue->fillBuf(get(), value, fillSize * sizeof(T), tInfo);
  }

public:
  Buffer(const Context* context, std::vector<T>&& vect)
    : Buffer(context->get(), nullptr /* no time info */, nullptr /* no queue */, vect.size(),
             CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR | CL_MEM_HOST_NO_ACCESS, vect.data())
  {}

  Buffer(TimeInfo *tInfo, Queue* queue, size_t size)
    : Buffer(queue->context->get(), tInfo, queue, size, CL_MEM_READ_WRITE /*| CL_MEM_HOST_NO_ACCESS*/) {}

  // A view of `size` elements of parent from byte offset `origin` (makeSubBuf_):  the parent's memory, not counted again by AllocTrac.
  // The parent must outlive it.  OpenCL build only.
  struct View {};
  template<typename U>
  Buffer(View, const Buffer<U>& parent, size_t origin, size_t size, TimeInfo* tInfo, Queue* queue)
    : ptr{makeSubBuf_(parent.get(), origin, size * sizeof(T))}
    , size{size}
    , allocTrac(0, queue->context->get())
    , queue{queue}
    , tInfo{tInfo}
  {}

  Buffer(Buffer&& rhs)  noexcept = default;

  Buffer& operator=(Buffer&& rhs)  noexcept {
    assert(size == rhs.size);
    std::swap(ptr, rhs.ptr);
    return *this;
  }

  [[nodiscard]] cl_mem get() const { return ptr.get(); }

  void read(T* out, size_t readSize) const {
    assert(readSize && readSize <= size);
    queue->readSync(get(), readSize * sizeof(T), out, tInfo);
  }

  // sync read without memory alloc
  void read(vector<T>& v) const { read(v.data(), v.size()); }

  // sync read
  [[nodiscard]] vector<T> read(size_t sizeOrFull = 0) const {
    auto readSize = sizeOrFull ? sizeOrFull : size;
    vector<T> ret(readSize);
    read(ret);
    return ret;
  }

  void readAsync(vector<T>& out, size_t sizeOrFull = 0) const {
    auto readSize = sizeOrFull ? sizeOrFull : size;
    assert(readSize <= size);
    out.resize(readSize);
    queue->readAsync(get(), readSize * sizeof(T), out.data(), tInfo);
  }

  void write(const vector<T>& vect) { queue->write(get(), vect, tInfo); }

  void zero(size_t sizeOrFull = 0) {
    fill(0, sizeOrFull);
  }

  void set(T value) {
    zero();
    fill(value, 1);
  }

  // device-side copy
  void operator<<(const Buffer<T>& rhs) {
    assert(size == rhs.size);
    queue->copyBuf(rhs.get(), get(), size * sizeof(T), tInfo);
    // copyBuf(queue->get(), rhs.get(), get(), size * sizeof(T));
  }
};

// Page-locked host memory: a CL_MEM_ALLOC_HOST_PTR buffer, mapped for its lifetime.  The GPU's copy engine writes it directly,
// so a read into it on a queue of its own runs while the kernels go on (see Gpu::startStageRead).
template<typename T>
class HostBuffer {
  std::unique_ptr<cl_mem> buf;
  cl_queue queue;
  T* ptr;

public:
  const size_t size;

  HostBuffer(const Queue& q, size_t size)
    : buf{makeBuf_(q.context->get(), CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE, size * sizeof(T))}
    , queue{q.get()}
    , ptr{static_cast<T*>(mapBuf(queue, buf.get(), size * sizeof(T)))}
    , size{size}
  {}

  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;

  ~HostBuffer() {
    // The queue may still be reading into it.  A destructor must not throw: a failing GPU is reported elsewhere.
    try {
      unmapBuf(queue, buf.get(), ptr);
      finish(queue);
    } catch (...) {}
  }

  [[nodiscard]] T* data() const { return ptr; }
};
