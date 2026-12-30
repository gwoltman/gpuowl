// Copyright (C) Mihai Preda.

#include "Worktodo.h"

#include "Task.h"
#include "Memlock.h"
#include "File.h"
#include "common.h"
#include "Args.h"
#include "fs.h"
#include "Primes.h"
#include "FFTConfig.h"

#include <algorithm>
#include <cassert>
#include <string>
#include <optional>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <filesystem>

namespace {

// A non-negative number written as an integer or as a float ("1000000", "1e6"), as Prime95 reads its bounds.
bool parseNumber(const string& s, double& x) {
  if (s.empty()) { return false; }
  char *end = nullptr;
  x = strtod(s.c_str(), &end);
  return end == s.c_str() + s.size() && std::isfinite(x) && x >= 0 && x < 9e15;
}

bool equalsIgnoreCase(const string& a, const char *b) {
  size_t const n = strlen(b);
  if (a.size() != n) { return false; }
  for (size_t i = 0; i < n; ++i) {
    if (tolower(static_cast<unsigned char>(a[i])) != b[i]) { return false; }
  }
  return true;
}

bool isHex(const string& s) {
  u32 dummy{};
  const char *end = s.c_str() + s.size();
  auto[ptr, ec] = std::from_chars(s.c_str(), end, dummy, 16);
  return (ptr == end);
}

// Examples:
// PRP=FEEE9DCD59A0855711265C1165C4C693,1,2,124647911,-1,77,0
// DoubleCheck=E0F583710728343C61643028FBDBA0FB,70198703,75,1
// Cert=B2EE67DC0A514753E488794C9DD6F6BD,1,2,82997591,-1,162105
// Pminus1=B2EE67DC0A514753E488794C9DD6F6BD,1,2,82997591,-1,1000000,30000000
// Pfactor=B2EE67DC0A514753E488794C9DD6F6BD,1,2,82997591,-1,76,1.3
// The line is the verbatim worktodo line (task.line); body is the line without its "\n" (parse).
std::optional<Task> parseBody(const std::string& line, const std::string& body) {
  vector<string> topParts = split(body, '=');

  bool isPRP = false;
  bool isLL = false;
  bool isCERT = false;
  bool isPM1 = false;
  bool isPFACTOR = false;

  if (topParts.size() == 2) {
    const string& kind = topParts.front();
    if (kind == "PRP" || kind == "PRPDC") {
      isPRP = true;
    } else if (kind == "Test" || kind == "DoubleCheck") {
      isLL = true;
    } else if (kind == "Cert") {
      isCERT = true;
    } else if (equalsIgnoreCase(kind, "pminus1")) {
      isPM1 = true;
    } else if (equalsIgnoreCase(kind, "pfactor")) {
      isPFACTOR = true;
    }
  }

  if (isPM1 || isPFACTOR) {
    vector<string> parts = split(topParts.back(), ',');
    if (!parts.empty() && (parts.front() == "N/A" || parts.front().empty())) {
      parts.erase(parts.begin()); // skip empty AID
    }

    string AID;
    if (!parts.empty() && parts.front().size() == 32 && isHex(parts.front())) {
      AID = parts.front();
      parts.erase(parts.begin());
    }

    // "k,b,n,c," then B1,B2 (Pminus1) or the trial factoring depth and the number of tests saved (Pfactor), optionally followed
    // (Pminus1) by the trial factoring depth and B2_start, and by a quoted list of known factors, which is not used.  Only 2^n-1 is ours.
    if (parts.size() >= 6 && parts[0] == "1" && parts[1] == "2" && parts[3] == "-1") {
      u64 exp{};
      const char *end = parts[2].c_str() + parts[2].size();
      auto [ptr, ec] = from_chars(parts[2].c_str(), end, exp, 10);
      double x{}, y{};
      if (ptr == end && ec == std::errc{} && exp > 1000 && parseNumber(parts[4], x) && parseNumber(parts[5], y)) {
        if (!Primes{}.isPrime(exp)) {
          log("worktodo.txt line ignored, exponent %" PRIu64 " is not prime: \"%s\"\n", exp, rstripNewline(line).c_str());
          return {};
        }
        Task task{};
        task.kind = Task::PM1;
        task.exponent = exp;
        task.AID = AID;
        task.line = line;
        if (isPM1) {
          if (x >= 2) {    // B1 = 0 or 1 is not a bound; B2 = 0 means no stage 2
            task.B1 = u64(x);
            task.B2 = u64(y);
            // B2_start (a stage 2 over (B2_start, B2] only) is not supported, and running the whole of (B1, B2] instead would not be
            // what the line asks for.  It is found as Prime95 finds it (commonc.c, parseWorkToDoLine):  the field after B2, unless it
            // is the quoted factor list, is always the trial factoring depth, B2_start is the field after that one, and a B2_start
            // that is not above B1 is no start bound.
            auto const unquoted = [&](size_t i) { return parts.size() > i && !parts[i].empty() && parts[i].front() != '"'; };
            double start{};
            if (unquoted(6) && unquoted(7) && parseNumber(parts[7], start) && u64(start) > task.B1) {
              log("worktodo.txt line ignored, B2_start (%" PRIu64 ") is not supported: PRPLL runs stage 2 from B1 only; remove the "
                  "field to run B1=%" PRIu64 " B2=%" PRIu64 ": \"%s\"\n", u64(start), task.B1, task.B2, rstripNewline(line).c_str());
              return {};
            }
            return task;
          }
        } else if (x >= 0 && x < 100 && y >= 0) {
          // The bounds are chosen when the line runs (Task::executePM1).  testsSaved is capped at 100, as Prime95 caps it.
          task.pfactor = true;
          task.tfBits = x;
          task.testsSaved = std::min(y, 100.0);
          return task;
        }
      }
    }
  }

  if (isPRP || isLL) {
    vector<string> parts = split(topParts.back(), ',');
    if (!parts.empty() && (parts.front() == "N/A" || parts.front().empty())) {
      parts.erase(parts.begin()); // skip empty AID
    }

    string AID;
    if (!parts.empty() && parts.front().size() == 32 && isHex(parts.front())) {
      AID = parts.front();
      parts.erase(parts.begin());
    }

    // PRP lines are "k,b,n,c,..." and only k=1, b=2, c=-1 is a Mersenne number; anything else (k*2^n-1, 2^n+1, base 3)
    // is not ours and must not be run as exponent k.  The bare "E,..." form is used by Test=/DoubleCheck= lines;
    // a PRP line may also give just the exponent ("PRP=118063003", the form the help documents).
    bool const mersenne = parts.size() >= 4 && parts[0] == "1" && parts[1] == "2" && parts[3] == "-1";
    bool const bare = isLL ? !parts.empty() : parts.size() == 1;
    string const s = mersenne ? parts[2] : (bare ? parts[0] : "");

    const char *end = s.c_str() + s.size();
    u64 exp{};
    auto [ptr, _] = from_chars(s.c_str(), end, exp, 10);
    if (ptr != end) { exp = 0; }
    // Task::execute silently retargets a composite exponent to the previous prime.  That is a convenience for
    // "-prp <random>" timing runs; an assignment line with a composite exponent is a mistake, and running a
    // different exponent under its AID would report the wrong result.  Ignore the line instead.
    if (exp > 1000 && !Primes{}.isPrime(exp)) {
      log("worktodo.txt line ignored, exponent %" PRIu64 " is not prime: \"%s\"\n", exp, rstripNewline(line).c_str());
      return {};
    }
    if (exp > 1000) {
      Task task{.kind=isPRP ? Task::PRP : Task::LL, .exponent=exp, .AID=AID, .line=line, .squarings=0};
      // PRP=k,b,n,c,how_far_factored,tests_saved,...:  the trial factoring depth and whether P-1 is wanted (prpPm1Bounds)
      double tf{}, saved{};
      if (isPRP && mersenne && parts.size() >= 6 && parseNumber(parts[4], tf) && tf < 100 && parseNumber(parts[5], saved)) {
        task.pm1Fields = true;
        task.tfBits = tf;
        task.testsSaved = std::min(saved, 100.0);
      }
      return task;
    }
  }
  if (isCERT) {
    vector<string> parts = split(topParts.back(), ',');
    if (!parts.empty() && parts.front().size() == 32 && isHex(parts.front())) {
      string AID;
      AID = parts.front();
      parts.erase(parts.begin());

      if (parts.size() == 5 && parts[0] == "1" && parts[1] == "2" && parts[3] == "-1") {
	string s = parts[2];
	const char *end = s.c_str() + s.size();
	u64 exp{0};
	from_chars(s.c_str(), end, exp, 10);
	s = parts[4];
	end = s.c_str() + s.size();
	u64 squarings{0};
	from_chars(s.c_str(), end, squarings, 10);
//printf ("Exec cert %d %d \n", (int) exp, (int) squarings);
	if (exp > 1000 && squarings > 100) { return {{.kind=Task::CERT, .exponent=exp, .AID=AID, .line=line, .squarings=u32(squarings) }}; }
      }
    }
  }
  log("worktodo.txt line ignored: \"%s\"\n", rstripNewline(line).c_str());
  return {};
}

std::optional<Task> parse(const std::string& line) {
  if (line.empty() || line[0] == '#') { return {}; }
  // The line keeps its "\n" (or "\r\n"); strip it so that a last field such as the exponent parses.
  string const body = rstripNewline(line);
  // Blank (or whitespace-only) lines are skipped silently
  if (body.find_first_not_of(" \t\r") == string::npos) { return {}; }
  return parseBody(line, body);
}

// Whether Task::execute can run exponent E: FFTConfig::bestFit throws "No FFT" when E is above every FFT's maxExp,
// and the Gpu constructor throws "FFT size too large" when E gives fewer bits/word than the chosen FFT's minimum.
static bool fftFits(const Args& args, u64 E, bool errorChecked) {
  try {
    FFTConfig const fft = FFTConfig::bestFit(args, E, args.fftSpec, nullptr, errorChecked);
    float const bitsPerWord = E / float(fft.size());
    return !(bitsPerWord < fft.minBpw());
  } catch (const char* mes) {
    if (strcmp(mes, "No FFT")) { throw; }
    return false;
  }
}

// Among the valid tasks from fileName, return the "best" which means the smallest CERT, or otherwise the exponent PRP/LL.
// Not the exponents other processes or workers are on;  the returned task has its exponent locked.
static std::optional<Task> bestTask(const Args& args, const fs::path& fileName) {
  bool const smallest = args.smallest;
  optional<Task> best;
  File fi = File::openRead(fileName);
  fi.waitForUnterminatedLastLine();
  // A missing file means no work; any other failure to open it (permissions, I/O error) must not look like an empty
  // queue, which ends the run with exit code 0 as if all the work were done.
  if (!fi && errno != ENOENT) {
    log("Can't read '%s': %s\n", fileName.string().c_str(), strerror(errno));
    throw "worktodo file unreadable";
  }
  for (const string& line : fi) {
    optional<Task> task = parse(line);
    // A Cert line whose start-value file is not here cannot run: isCERT would throw and end the worker, and since
    // Cert lines take priority over PRP/LL the worker would be wedged for good.  Skip the line until the file appears.
    if (task && task->kind == Task::CERT && !std::filesystem::exists("M" + to_string(task->exponent) + ".cert")) {
      log("Cert start file M%" PRIu64 ".cert not found; skipping that worktodo line for now\n", task->exponent);
      continue;
    }
    if (task && (!best
                 || (best->kind != Task::CERT && task->kind == Task::CERT)
                 || ((best->kind != Task::CERT || task->kind == Task::CERT) && smallest && task->exponent < best->exponent))) {
      // A PRP/LL exponent that no FFT can run would throw in Task::execute and end the worker; the line is never
      // deleted, so every restart would pick it and die again, and the work behind it would never run.  Skip it.
      if (task->kind != Task::CERT && !fftFits(args, task->exponent, task->kind == Task::PRP || task->kind == Task::PM1)) {
        log("No FFT can run exponent %" PRIu64 "; skipping worktodo line \"%s\"\n", task->exponent, rstripNewline(task->line).c_str());
        continue;
      }
      // (Two lines may have the same exponent, e.g. a PRP and a Cert:  the best so far has it locked then)
      task->claim = best && best->exponent == task->exponent ? best->claim : dirlock::tryExponent(task->exponent);
      if (!task->claim) {
        log("%" PRIu64 " is being tested by another PRPLL or worker in this folder; skipping its line in %s\n",
            task->exponent, fileName.string().c_str());
        continue;
      }
      best = task;
    }
  }
  return best;
}

string workName(i32 instance) { return "worktodo-" + to_string(instance) + ".txt"; }

optional<Task> getWork(Args& args, i32 instance) {
  dirlock::Worktodo const worktodoLock;
  string filename = workName(instance);           // Used for printf statements.  Using fd::path is problematic because it 8-bit char in Linux and 16-bit char in Windows.
  fs::path const localWork = filename;

  // Try to get a task from the local worktodo-<N> file.
  if (optional<Task> task = bestTask(args, localWork)) { return task; }

  if (args.masterDir.empty()) {
    // Users coming from gpuowl are used to a single "worktodo.txt".  Without -pool PRPLL only ever reads the
    // per-instance "worktodo-N.txt", so a worktodo.txt sitting right next to it is silently ignored.  Point
    // that out instead of leaving people to discover it the hard way (mersenneforum threads #173-177, #339).
    if (fs::exists("worktodo.txt")) {
      log("No work to do found.  Add work to %s.  Found worktodo.txt; PRPLL reads %s (rename it).\n", filename.c_str(), filename.c_str());
    } else {
      log("No work to do found.  Add work to %s.\n", filename.c_str());
    }
    return {};
  }

  filename = "worktodo.txt";
  fs::path const worktodo = args.masterDir / filename;

  /*
    We need to aquire a task from the global worktodo.txt, and "atomically"
    add the task to the local worktodo-N.txt and remove it from worktodo.txt

    Below we call the global worktodo.txt "global worktodo", and worktodo-N.txt "local worktodo".

    We want to avoid filesystem-based locking, so we approximate it this way:
    1. read the file-size of the global worktodo
    2. read one task from the global worktodo
    3. append the task to the local worktodo
    4. write the new content of the global worktodo without the task to a temporary file
    5. compare the size of the global worktodo with its initial size (as an heuristic to detect modifications to it)
    6a. if the size is not changed, rename the temporary file to global worktodo and done
    6b. if the size is changed (i.e. global worktodo was modified in the meantime):
       7. remove the task from the local worktodo (undo the local task add)
       8. start again (from step 1)
  */

  // The size heuristic below guards against processes in other folders.  This process's workers, which start together and would all
  // pick the same task, and the processes in this folder are kept out by worktodoLock.

  for (int retry = 0; retry < 2; ++retry) {
    u64 const initialSize = fileSize(worktodo);
    if (!initialSize) { return {}; }

    optional<Task> task = bestTask(args, worktodo);
    if (!task) { return {}; }

    string const workLine = task->line;
    appendLine(localWork, workLine);

    if (deleteLine(worktodo, workLine, initialSize)) {
      return task;
    }

    // Undo add to local worktodo. Attempt twice.
    bool const found = deleteLine(localWork, workLine) || deleteLine(localWork, workLine);
    assert(found);
    if (!found) { return {}; }
  }

  log("Could not extract a task from '%s'\n", filename.c_str());
  // must be tough luck to be preempted twice while mutating the global worktodo
  assert(false);
  return {};
}

} // namespace

std::optional<Task> Worktodo::getTask(Args &args, i32 instance) {
  if (instance == 0) {
    if (args.prpExp) {
      u64 const exp = args.prpExp;
      args.prpExp = 0;
      return Task{.kind=Task::PRP, .exponent=exp};
    } if (args.llExp) {
      u64 const exp = args.llExp;
      args.llExp = 0;
      return Task{.kind=Task::LL, .exponent=exp};
    } if (!args.verifyPath.empty()) {
      auto path = args.verifyPath;
      args.verifyPath.clear();
      return Task{.kind=Task::VERIFY, .verifyPath=path};
    }
  }
  // -prp, -ll, -verify:  those tasks only (above), then exit;  worktodo.txt is not read (and there is one worker, Args::setDefaults)
  if (args.singleRun) { return {}; }
  return getWork(args, instance);
}

bool Worktodo::deleteTask(const Task &task, i32 instance) {
  // Some tasks don't originate in worktodo.txt and thus don't need deleting.
  if (task.line.empty()) { return true; }
  dirlock::Worktodo const worktodoLock;
  return deleteLine(workName(instance), task.line);
}
