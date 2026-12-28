// Tune file round trips (no GPU):  TuneEntry read and written back through tune.txt, from the current directory.  Links prpll's
// objects (build prpll first).  Also builds against an older build's objects (-DOLD_API), so that a tune.txt round trip can be compared
// byte for byte between the two builds.
//
//   check_tune prp       reads ./tune.txt and writes it back

#include "TuneEntry.h"
#include "Args.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: check_tune prp\n"); return 2; }
  Args args{true};
  string const what = argv[1];
  if (what == "prp") {
    vector<TuneEntry> const r = TuneEntry::readTuneFile(args);
    printf("%u entries\n", u32(r.size()));
    TuneEntry::writeTuneFile(r);
    return 0;
  }
  fprintf(stderr, "usage: check_tune prp\n");
  return 2;
}
