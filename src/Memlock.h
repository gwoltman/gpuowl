// Copyright (C) Mihai Preda and George Woltman

#pragma once

#include "common.h"

#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

// Holds the lock file <dir>/memlock-<device> while alive, so that only one memory-hungry phase (P-1 stage 2) runs per device at a time,
// across workers and processes.  The lock belongs to the open file (flock, or an exclusive open on Windows), so it is released when the
// process ends however it ends.  Waits while another holder has it; throws "stop requested" if a stop is requested while waiting.
class Memlock {
  fs::path path;
  intptr_t handle = -1;

public:
  // The lock file is <dir>/memlock-<device>:  device is the device's unique id (or its index when it has none)
  Memlock(const fs::path& dir, const std::string& device);
  ~Memlock();

  Memlock(const Memlock&) = delete;
  Memlock& operator=(const Memlock&) = delete;
};

// Locks between the PRPLL processes that run in one folder (the current directory), one per GPU:  they read the same worktodo-<N>.txt,
// and two tests of one exponent share its savefiles, which the first to finish deletes.  The locks are byte ranges of the hidden file
// ".dirlock", which stays empty.  They belong to the process, so they end with it however it ends;  the file stays.
// Where the file can't be locked (e.g. a filesystem without locks) a warning is logged once, and only the workers of this process are
// kept apart.
namespace dirlock {

// Lock this GPU (any name that tells the GPUs apart) for this process, until it ends.  False: another process has it.
[[nodiscard]] bool tryDevice(std::string_view device);

// Lock all the GPUs, until the process ends.  False: a process has one.
[[nodiscard]] bool tryAllDevices();

// Lock the exponent for as long as the returned object lives.  Null: another process, or another worker of this one, has it.
[[nodiscard("dropping it unlocks the exponent")]] std::shared_ptr<void> tryExponent(u64 E);

// Held while reading a task from the worktodo files, or changing them.  Excludes the other workers too;  not recursive.
class [[nodiscard]] Worktodo {
  std::lock_guard<std::mutex> lock;
public:
  Worktodo();
  ~Worktodo();
};

}
