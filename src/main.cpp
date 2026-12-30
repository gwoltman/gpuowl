// Copyright (C) Mihai Preda

#include "Args.h"
#include "Background.h"
#include "Queue.h"
#include "Signal.h"
#include "Task.h"
#include "Memlock.h"
#include "gpuid.h"
#include "Worktodo.h"
#include "version.h"
#include "AllocTrac.h"
#include "typeName.h"
#include "log.h"
#include "Context.h"
#include "TrigBufCache.h"
#include "GpuCommon.h"
#include "Gpu.h"
#include "tune.h"
#ifdef PRPLL_PM1_FAULTS
#include "Stage2.h"
#endif

#include <atomic>
#include <optional>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <thread>
#include <utility>
#ifndef _WIN32
#include <unistd.h>
#endif
// #include <format> from GCC-13 onwards

// Set when a worker dies on an exception, so that main() can report the failure through the exit code
// even though the other workers (and the process) carry on to a normal end.
static std::atomic<bool> workerFailed{false};

static bool isCleanExit(const char* reason);

// Tells apart the GPUs of machines that share a folder
static string hostName() {
#ifdef _WIN32
  const char* const name = getenv("COMPUTERNAME");
  return name ? name : "";
#else
  char name[256]{};
  return gethostname(name, sizeof(name) - 1) == 0 ? name : "";
#endif
}

static void gpuWorker(GpuCommon shared, i32 instance) {
  // LogContext context{(instance ? shared.args->tailDir() : ""s) + to_string(instance) + ' '};
  // log("Starting worker %d\n", instance);
  if (instance > 0) {
    initLog(("gpuowl-"s + to_string(instance) + ".log").c_str());
    log("PRPLL %s, instance %d\n", VERSION, instance);
  }
  if (shared.args->progress) { initProgress("progress-"s + to_string(instance) + ".txt"); }     // -progress, named as gpuowl-<N>.log

  try {
    while (auto task = Worktodo::getTask(*shared.args, instance)) { task->execute(shared, instance); }
  } catch (const char *mes) {
    log("Exception \"%s\"\n", mes);
    if (!isCleanExit(mes)) { workerFailed = true; }
  } catch (const string& mes) {
    log("Exception \"%s\"\n", mes.c_str());
    if (!isCleanExit(mes.c_str())) { workerFailed = true; }
  } catch (const std::exception& e) {
    log("Exception %s: %s\n", typeName(e), e.what());
    workerFailed = true;
  }
}


#if defined(__MINGW32__) || defined(__MINGW64__) || defined(__MSYS__) // for Windows
extern int putenv(char *);
#endif

// The exceptions that end a run on purpose: the user's stop, and the
// flags that only print (-h, -info, -version). Everything else thrown
// to main() is a failure.
static bool isCleanExit(const char *reason) {
  return !strcmp(reason, "stop requested") || !strcmp(reason, "help")
      || !strcmp(reason, "info") || !strcmp(reason, "version");
}

int main(int argc, char **argv) {
//!MSVC version support
#ifdef _MSC_VER
  _set_printf_count_output(1);    // I'm not sure what this does (it's from CrazeTheDragon)
#endif

#ifdef __MSYS__
  // I was unable to get putenv to link in MSYS2
#elif defined(__MINGW32__) || defined(__MINGW64__)
  putenv("ROC_SIGNAL_POOL_SIZE=32");
#elif defined(_WIN32)
  _putenv_s("ROC_SIGNAL_POOL_SIZE", "32");  // For MSVC
#else
  // Required to work around a ROCm bug when using multiple queues
  setenv("ROC_SIGNAL_POOL_SIZE", "32", 0);
#endif

  // 0 for a normal end — the queue ran dry, a stop was requested, -h or
  // -version — and 1 for an exception nobody else classified (a kernel that
  // would not compile, a missing device, a bad argument), so a supervisor
  // can tell "out of work" from "cannot run" without parsing the log.
  int exitCode = 0;

  try {
    string const mainLine = Args::mergeArgs(argc, argv);
#if !defined(CUDA_BACKEND) && !defined(METAL_BACKEND) && !defined(_WIN32)
    fs::path const startDir = fs::current_path();
#endif
#if !defined(CUDA_BACKEND) && defined(_WIN32) && !defined(__MSYS__)
    // -v 10 on Windows: ask the AMD OpenCL runtime for its -save-temps files (the assembly KernelCompiler reads for the register
    // counts), as the Linux re-exec below does.  On Windows the runtime is loaded at the first OpenCL call, so setting them in this
    // process may be enough.  That must come before any argument parsing: -uid and -pci look the devices up.  So only a -v on the
    // command line counts, not one in config.txt.  Variables the user has set are left as they are; PRPLL_ASM_REEXEC marks that
    // PRPLL set them.  Other OpenCL runtimes ignore them.
    {
      int verbose = 0;
      for (const auto& [key, val] : Args::splitArgLine(mainLine)) {
        if ((key == "-v" || key == "-verbose") && !val.empty() && isdigit((unsigned char) val[0])) { verbose = atoi(val.c_str()); }
      }
      if (verbose >= 10 && !getenv("AMD_OCL_BUILD_OPTIONS_APPEND") && !getenv("AMD_OCL_LINK_OPTIONS_APPEND")) {
#if defined(__MINGW32__) || defined(__MINGW64__)
        putenv("AMD_OCL_BUILD_OPTIONS_APPEND=-save-temps=x");
        putenv("AMD_OCL_LINK_OPTIONS_APPEND=-save-temps-all");
        putenv("PRPLL_ASM_REEXEC=1");
#else
        _putenv_s("AMD_OCL_BUILD_OPTIONS_APPEND", "-save-temps=x");
        _putenv_s("AMD_OCL_LINK_OPTIONS_APPEND", "-save-temps-all");
        _putenv_s("PRPLL_ASM_REEXEC", "1");
#endif
      }
    }
#endif
    {
      Args args{true};
      args.parse(mainLine);
      if (!args.dir.empty()) {
        std::error_code ec;
        fs::current_path(args.dir, ec);
        if (ec) { throw "cannot use -dir '" + args.dir + "': " + ec.message(); }
      }
    }

    fs::path poolDir;
    {
      Args args{true};
      args.readConfig("config.txt");
      args.parse(mainLine);
      poolDir = args.masterDir;
    }
    // A -pool that is not there would only be found when creating "proof" inside it, after the device setup:  fail before any GPU work
    if (!poolDir.empty()) {
      std::error_code ec;
      fs::file_status const status = fs::status(poolDir, ec);
      if (!fs::is_directory(status)) {
        if (!ec) { ec = make_error_code(fs::exists(status) ? std::errc::not_a_directory : std::errc::no_such_file_or_directory); }
        throw "cannot use -pool '" + poolDir.string() + "': " + ec.message();
      }
    }
    

#if !defined(CUDA_BACKEND) && !defined(METAL_BACKEND) && !defined(_WIN32)
    string reexecError;
    // -v 10 wants per-kernel AMDGPU assembly (register/LDS/spill stats, kernelName.s files --
    // see KernelCompiler::compile()). The comgr flag that makes this possible only takes effect
    // when AMD_OCL_BUILD_OPTIONS_APPEND is already in the environment before the AMD OpenCL
    // runtime is first touched: setting it from within this same process, no matter how early
    // (even as the very first thing done, before any Context), was confirmed NOT to work. Re-exec
    // ourselves once, with it set, before the log is opened (so its header is written once).
    // PRPLL_ASM_REEXEC guards against looping if the re-exec itself lands back here.
    // (comgr ignores whatever directory this value names -- confirmed empirically, it always
    // writes into the process's current directory regardless -- so the value itself doesn't
    // matter beyond being present; KernelCompiler::compile() picks the files up from there.)
    // Current ROCm (7.x) writes no assembly for that build option, only the preprocessed source; there the .s
    // comes from -save-temps-all on the link step. Both are set: each runtime produces what it can. The link
    // option is not forced over a value already in the environment, so that an older runtime which rejects it
    // (clLinkProgram fails with CL_INVALID_LINKER_OPTIONS, see KernelCompiler) can be run with it set empty.
    if (!getenv("PRPLL_ASM_REEXEC")) {
      Args args{true};
      if (!poolDir.empty()) { args.readConfig(poolDir / "config.txt"); }
      args.readConfig("config.txt");
      args.parse(mainLine);
      // Only the AMD runtime has anything to show; elsewhere -v 10 is just -v.  (Querying the device here
      // initializes the runtime, which is fine: the exec below starts over.)
      if (args.verbose >= 10 && isAmdGpu(getDevice(args.device))) {
        setenv("PRPLL_ASM_REEXEC", "1", 1);
        setenv("AMD_OCL_BUILD_OPTIONS_APPEND", "-save-temps=x", 1);
        setenv("AMD_OCL_LINK_OPTIONS_APPEND", "-save-temps-all", 0);
        // The child parses the same command line, so it must start where we started, for a relative -dir
        // (and a relative argv[0]) to mean the same thing.
        fs::path const runDir = fs::current_path();
        fs::current_path(startDir);
        if (fs::exists("/proc/self/exe")) {
          execv("/proc/self/exe", argv);
        } else {
          execvp(argv[0], argv);
        }
        // exec only returns on failure; carry on without assembly dumping (the flag tells KernelCompiler).
        reexecError = strerror(errno);
        unsetenv("PRPLL_ASM_REEXEC");
        fs::current_path(runDir);
      }
    }
#endif

    // -setup, or a first run (no arguments but a GPU selection, no config.txt and no tune.txt):  ask what to tune for, then rename the files the tune
    // replaces, before config.txt is read for this run.  (After the -v 10 re-exec above, so that only one process asks.)
    // Not while another PRPLL works in this folder:  it uses the files a setup replaces, and on the same GPU the timings would be wrong.
    // Then -setup stops, and a run without config.txt and tune.txt is not a first run and goes on without the questions.
    optional<string> setupTune;
    vector<string> setupDone;
    {
      Args args{true};
      args.readConfig("config.txt");      // its GPU selection
      args.parse(mainLine);
      bool const wanted = setup::wanted(args.doSetup, mainLine);
      bool const idle = wanted && dirlock::tryAllDevices();
      if (args.doSetup && !idle) {
        throw "another PRPLL is running in '" + fs::current_path().string() + "'.  Stop it before -setup";
      }
      if (idle) {
        auto const choice = setup::ask(args.doSetup, mainLine, args.device);
        if (!choice) {
          printf("Nothing was changed.\n");
          return 0;
        }
        setupTune = choice->tune;
        setupDone = setup::renameOldFiles(*choice);
      }
    }

    initLog("gpuowl-0.log");
    log("PRPLL %s starting\n", VERSION);
    for (const string& s : setupDone) { log("%s\n", s.c_str()); }
#if !defined(CUDA_BACKEND) && !defined(METAL_BACKEND) && !defined(_WIN32)
    if (!reexecError.empty()) {
      log("Warning: could not re-exec for -v 10 assembly dump (%s), continuing without it\n", reexecError.c_str());
    }
#endif

    Args args;

    if (!poolDir.empty()) { args.readConfig(poolDir / "config.txt"); }
    args.readConfig("config.txt");
    args.parse(mainLine);

    args.setDefaults();
    if (setupTune) {
      args.doTune = true;
      args.tune = *setupTune;
      log("Setup:  -tune %s\n", setupTune->c_str());
    }

    // One process per GPU works on this folder's worktodo-<N>.txt.  Processes on different GPUs share them, each on its own exponents
    // (Worktodo.cpp).  Tuning and -prp, -ll, -verify don't read them.  (A setup has locked all the GPUs, and tunes.)
    if (!args.doTune && !args.doZtune && !args.carryTune && !args.singleRun) {
      string const bdf = getBdfFromPos(args.device);
      if (!dirlock::tryDevice(hostName() + ' ' + (bdf.empty() ? to_string(args.device) : bdf))) {
        cl_device_id const dev = getDevice(args.device);
#ifdef METAL_BACKEND
        string const address;     // The Metal backend makes the BDF up from the macOS registry id
#else
        string const address = bdf.empty() ? "" : ", PCI address " + bdf;
#endif
        throw "another PRPLL is already running in '" + fs::current_path().string() + "' on this GPU (device " + to_string(args.device)
            + ", " + (isAmdGpu(dev) ? getBoardName(dev) : getDeviceName(dev)) + address
            + ").  Stop it first, select another GPU (-device), or use -workers to run several tests on one GPU";
      }
    }

    if (args.maxAlloc) { AllocTrac::setMaxAlloc(args.maxAlloc); }

    Context context(getDevice(args.device));

    // Without -maxAlloc, the GPU memory prpll may allocate is what is free on the device now less 1 GB (90% of its RAM where the free
    // memory can't be queried), not a fixed number.  A fixed 15 GB stopped a 16 GB card from using the memory it has and left a bigger
    // one with an arbitrary cap.
    if (!args.maxAlloc) {
      constexpr u64 GB1 = u64(1) << 30;
      cl_device_id const dev = getDevice(args.device);
      u64 limit = 0;
      if (hasFreeMemInfo(dev)) {
        u64 const free = getFreeMem(dev);
        limit = std::max(free > GB1 ? free - GB1 : 0, free / 2);
        log("GPU memory limit %.1f GB: %.1f GB free less 1 GB (-maxAlloc to change)\n", double(limit) / GB1, double(free) / GB1);
      } else if (float const ram = getGpuRamGB(dev); ram > 0) {
        limit = u64(double(ram) * double(GB1) * 0.9);
        log("GPU memory limit %.1f GB: 90%% of the %.1f GB of RAM, the free memory is not known (-maxAlloc to change)\n", double(limit) / GB1, double(ram));
      }
      if (limit) { AllocTrac::setMaxAlloc(size_t(limit)); }
    }
    Signal const signal;
    Background background;
    GpuCommon shared;
    shared.context = &context;
    shared.args = &args;
    TrigBufCache bufCache{&context};
    shared.bufCache = &bufCache;
    shared.background = &background;

#ifdef PRPLL_PM1_FAULTS
    // TEST ONLY, fault build (test/pm1/run_stage2.sh):  P-1 stage 2 on a residue from a file
    if (const char* spec = getenv("PRPLL_STAGE2_TEST")) { stage2Test(shared, spec); return 0; }
#endif

    if (args.doTune || args.doZtune || args.carryTune) {
      Tune tune{shared};

      if (args.doTune) {
        tune.tune();
        if (setupTune) { setup::printClosing(); }
      } else if (args.doZtune) {
        tune.ztune();
      } else if (args.carryTune) {
        tune.carryTune();
      }
    } else {
      {
        vector<jthread> threads;
        for (int i = 1; std::cmp_less(i, args.workers); ++i) {
          threads.emplace_back(gpuWorker, shared, i);
        }
        gpuWorker(shared, 0);
      }

      // log("No more work. Add work to worktodo.txt , see -h for details.\n");
    }
  } catch (const char *mes) {
    // -version already printed its one plain line to stdout (Args::parse);
    // exit immediately without the log timestamp/"Bye" chatter that would
    // otherwise follow, so a launcher capturing the output sees only the
    // version.
    if (!strcmp(mes, "version")) { return 0; }
    log("Exiting because \"%s\"\n", mes);
    exitCode = isCleanExit(mes) ? 0 : 1;
  } catch (const string& mes) {
    log("Exiting because \"%s\"\n", mes.c_str());
    exitCode = isCleanExit(mes.c_str()) ? 0 : 1;
  } catch (const std::exception& e) {
    log("Exiting because of exception %s: %s\n", typeName(e), e.what());
    exitCode = 1;
  }

  if (workerFailed && exitCode == 0) { exitCode = 1; }

  log("Bye\n");
  return exitCode;
}
