// Copyright (C) Mihai Preda and George Woltman

// <windows.h> comes first:  included after common.h's "using namespace std", its 'byte' clashes with std::byte
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include "Memlock.h"
#include "Signal.h"
#include "log.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <set>
#include <thread>

namespace {

// Returns the handle of the locked file, or -1 if another holder has it.
intptr_t tryLock(const fs::path& path) {
#ifdef _WIN32
  HANDLE h = CreateFileW(path.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0 /* no sharing */, nullptr, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
  return h == INVALID_HANDLE_VALUE ? -1 : intptr_t(h);
#else
  int const fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (fd < 0) {
    log("Can't open the memory lock '%s'\n", path.string().c_str());
    throw "memory lock";
  }
  if (flock(fd, LOCK_EX | LOCK_NB) == 0) { return fd; }
  close(fd);
  return -1;
#endif
}

}

Memlock::Memlock(const fs::path& dir, const std::string& device) : path{dir / ("memlock-"s + device)} {
  handle = tryLock(path);
  if (handle == -1) {
    log("Waiting for the memory lock '%s'\n", path.string().c_str());
    Signal signal;
    do {
      std::this_thread::sleep_for(std::chrono::seconds(5));
      if (signal.stopRequested()) { throw "stop requested"; }
    } while ((handle = tryLock(path)) == -1);
  }
  log("Acquired the memory lock '%s'\n", path.string().c_str());
}

Memlock::~Memlock() {
#ifdef _WIN32
  CloseHandle(HANDLE(handle));
#else
  close(int(handle));      // releases the flock; the file stays (removing it would race with a waiter that has it open)
#endif
  log("Released the memory lock '%s'\n", path.string().c_str());
}

namespace dirlock {

namespace {

// The byte ranges.  The exponents come last;  the offsets stay small for a 32-bit off_t.
constexpr u64 WORKTODO = 0;
constexpr u64 DEVICES = u64(1) << 20;
constexpr u64 N_DEVICES = u64(1) << 20;
constexpr u64 EXPONENTS = DEVICES + N_DEVICES;

std::mutex worktodoMutex;
std::mutex exponentsMutex;
std::set<u64> exponents;         // Those this process has:  its workers share the file locks

void warnOnce(const string& error) {
  static std::atomic_flag warned;
  if (!warned.test_and_set()) {
    log("Warning: can't lock '.dirlock' (%s); do not run a second PRPLL in this folder\n", error.c_str());
  }
}

// The open lock file, or -1.  Opened once and never closed:  closing any descriptor of a file drops the process's fcntl locks on it.
intptr_t lockFile() {
  static intptr_t const handle = [] {
#ifdef _WIN32
    HANDLE const h = CreateFileW(L".dirlock", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_HIDDEN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      warnOnce("error " + to_string(GetLastError()));
      return intptr_t(-1);
    }
    return intptr_t(h);
#else
    int const fd = open(".dirlock", O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (fd < 0) { warnOnce(strerror(errno)); }
    return intptr_t(fd);
#endif
  }();
  return handle;
}

// Lock (or unlock) a byte range without waiting.  False: another process has it.  True also when the file can't be locked.
bool setLock(u64 start, u64 len, bool on) {
  intptr_t const file = lockFile();
  if (file == -1) { return true; }
#ifdef _WIN32
  OVERLAPPED pos{};
  pos.Offset = DWORD(start);
  pos.OffsetHigh = DWORD(start >> 32);
  if (!on) {
    UnlockFileEx(HANDLE(file), 0, DWORD(len), 0, &pos);
    return true;
  }
  if (LockFileEx(HANDLE(file), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, DWORD(len), 0, &pos)) { return true; }
  DWORD const e = GetLastError();
  if (e == ERROR_LOCK_VIOLATION || e == ERROR_IO_PENDING) { return false; }
  warnOnce("error " + to_string(e));
#else
  // fcntl and not flock:  it has byte ranges, and network filesystems pass it on to the other machines
  struct flock range{};
  range.l_type = on ? F_WRLCK : F_UNLCK;
  range.l_whence = SEEK_SET;
  range.l_start = off_t(start);
  range.l_len = off_t(len);
  if (fcntl(int(file), F_SETLK, &range) == 0) { return true; }
  int const e = errno;
  if (on && (e == EAGAIN || e == EACCES)) { return false; }
  warnOnce(strerror(e));
#endif
  return true;
}

}

bool tryDevice(std::string_view device) {
  u64 h = 0xcbf29ce484222325;      // FNV-1a:  the same in every build
  for (unsigned char const c : device) { h = (h ^ c) * 0x100000001b3; }
  return setLock(DEVICES + h % N_DEVICES, 1, true);
}

bool tryAllDevices() { return setLock(DEVICES, N_DEVICES, true); }

std::shared_ptr<void> tryExponent(u64 E) {
  std::lock_guard const guard(exponentsMutex);
  if (exponents.contains(E) || !setLock(EXPONENTS + E, 1, true)) { return {}; }
  exponents.insert(E);
  return {&exponents, [E](void*) {
    std::lock_guard const guard(exponentsMutex);
    setLock(EXPONENTS + E, 1, false);
    exponents.erase(E);
  }};
}

Worktodo::Worktodo() : lock{worktodoMutex} {
  // Held for moments only.  Not forever:  the other process may be suspended.
  for (int i = 0; !setLock(WORKTODO, 1, true); ++i) {
    if (i == 600) {
      log("Warning: another PRPLL has held the worktodo lock for 30 s; going on without it\n");
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

Worktodo::~Worktodo() { setLock(WORKTODO, 1, false); }

}
