// Copyright (C) Mihai Preda

#pragma once

#include "common.h"
#include "clwrap.h"
#include "Context.h"
#include "Args.h"
#include "Event.h"

#include <deque>
#include <vector>
#include <map>
#include <tuple>

class Args;
class TimeInfo;

class Events : public std::deque<Event> {
public:
  void clearCompleted();
  void synced();
};

class Queue : public QueueHolder {
  Events events;
  bool hasEvents;
  bool isAuxQueue;

  void writeTE(cl_mem buf, u64 size, const void* data, TimeInfo *tInfo);
  void fillBufTE(cl_mem buf, size_t patSize, const void* pattern, size_t size, TimeInfo* tInfo);
  void flush();
  void print();
  void add(EventHolder &&e, TimeInfo* ti);
  void addLaunch(unsigned squarings, unsigned kernels);

public:
  const Context* context;

  // sleepWait: 1 = wait for the queue to drain by sleep-polling a marker event, 0 = clFinish, -1 = the device's default (see Queue.cpp)
  Queue(const Context& context, bool profile, bool auxQueue = false, int sleepWait = -1);

  static int registerThread();
  static int tid();

  template<typename T>
  void write(cl_mem buf, const vector<T>& v, TimeInfo* tInfo) { writeTE(buf, v.size() * sizeof(T), v.data(), tInfo); }

  template<typename T>
  void fillBuf(cl_mem buf, T pattern, size_t size, TimeInfo* tInfo) { fillBufTE(buf, sizeof(T), &pattern, size, tInfo); }

  void run(cl_kernel kernel, size_t groupSizeX, size_t workSizeX, size_t workSizeY, TimeInfo* tInfo);
  void readSync(cl_mem buf, size_t size, void* out, TimeInfo* tInfo);
  void readAsync(cl_mem buf, size_t size, void* out, TimeInfo* tInfo);
  void copyBuf(cl_mem src, cl_mem dst, size_t size, TimeInfo* tInfo);
  void finish();

  EventHolder createSyncEvent() { if (!isAuxQueue && !graphRecording) queueCount++; return enqueueMarker(get()); }  // Enqueue a synchronization event.  Used to sync work among multiple queues.
  void waitForSyncEvent(EventHolder* e) { if (!isAuxQueue && !graphRecording) queueCount++; enqueueMarkerWithWaits(get(), {e->get()}); }  // Wait for a synchronization event to complete.

  void incSquareCount(int n = 1) { squareCount += n; }
  void setSquareTime(int);          // Update the time to do one squaring (in microseconds)

  void beginRecording(void) { graphRecording = true; CHECK1(clGraphBeginRecording(get())); }
  void endRecording(cl_graph *graph) { graphRecording = false; CHECK1(clGraphEndRecording(get(), graph)); }
  // A launch of a graph of count squarings counts the GPU commands it enqueues, as add() counts each command enqueued without a graph
  // (see addLaunch).  0 kernels (no count from the graph) falls back to one per squaring.
  void playRecording(cl_graph graph, unsigned count = 1) {
    CHECK1(clGraphLaunch(graph));
    unsigned const kernels = clGraphKernelCount(graph);
    addLaunch(count, kernels ? kernels : count);
  }

private:                            // This replaces the "call queue->finish every 400 squarings" code in Gpu.cpp.  Solves the busy wait on nVidia GPUs.
  int MAX_QUEUE_COUNT;              // Queue size before a marker will be enqueued, in GPU commands (mostly kernels).  See the constructor.
  static constexpr unsigned MAX_GRAPH_QUEUE_KERNELS = 1000;   // The same for CUDA graph launches, in the kernels they enqueue (see addLaunch)
  bool sleepWait;                   // Sleep-poll a marker event instead of calling finish when the queue is full
  EventHolder markerEvent;          // Event associated with an enqueued marker placed in the queue every MAX_QUEUE_COUNT entries and before r/w operations.
  bool markerQueued{false};                // TRUE if a marker and event have been queued
  int queueCount{0};                   // Count of items added to the queue since last marker
  int squareCount{0};                  // Count of squarings/multiplies since last marker queued
  int squareTime{50};                   // Time to do one squaring (in microseconds)
  bool firstSetTime{true};                // Flag so we can ignore first setSquareTime call (which is inaccurate because of all the initial openCL compiles)
  bool graphRecording{false};              // Graph recording in progress.  waitForMarkerEvent and enqueueMarker must be avoided.
  void queueMarkerEvent();          // Queue the marker event
  void waitForMarkerEvent();        // Wait for marker event to complete
};



// Wrapper class for our OpenCL-like extensions invented to provide a clean interface to some nVidia CUDA graphs feature

class Graph {

public:
  Graph() : graph{} {}
  ~Graph() { for (auto& item : repeated) release(item.second); if (graph) release(graph); }

  bool isSupported(cl_device_id id) { return clIsGraphSupported(id); }
  void beginRecording(Queue *q) { q->beginRecording(); }
  void endRecording(Queue *q) { q->endRecording(&graph); }
  bool isRecorded() { return graph != NULL; }
  void launch(Queue *q) { q->playRecording(graph); }
  cl_graph prepareRepeated(unsigned count, int priority = -1, int order = -1) {
    auto const key = std::make_tuple(count, priority, order);
    auto it = repeated.find(key);
    if (it == repeated.end()) {
      cl_graph g = nullptr;
#ifdef CUDA_BACKEND
      CHECK1(clGraphRepeat(graph, count, priority, order, &g));
#else
      CHECK1(clGraphRepeat(graph, count, &g));
#endif
      it = repeated.emplace(key, g).first;
    }
    return it->second;
  }
  void launchRepeated(Queue *q, unsigned count, int priority = -1, int order = -1) {
    q->playRecording(prepareRepeated(count, priority, order), count);
  }

private:
  cl_graph graph;
  std::map<std::tuple<unsigned, int, int>, cl_graph> repeated;
};

