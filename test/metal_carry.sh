#!/usr/bin/env bash
# Checks on a real Apple GPU that carryFused gives the same residue as long carry (Metal build).
#
# carryFused hands carries from one threadgroup to the next, and relies on atomic_thread_fence with thread_scope_device for that.
# At startup PRPLL only checks that this fence compiles.  A fence that compiles but does not order memory gives wrong carries now
# and then.  Such an error may be caught by the Gerbicz check and repaired from the last good state (an "EE" line), after which the
# final residue is right, so any EE is a failure here too.
#
# PRPLL uses long carry on a virtual machine's GPU, which GitHub's runners have.  There this only checks long carry against the known
# residue, and carryFused needs a run on a real Mac.
#
#   test/metal_carry.sh [prpll]      (default build-metal/prpll)

set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PRPLL=${1:-$ROOT/build-metal/prpll}
E=2800001
ITERS=10000
WANT=bcb3d019e5798e41       # the low 64 bits of 3^(2^10000) mod 2^2800001 - 1, computed with GMP
LIMIT=150                   # seconds for a run.  macOS has no timeout command, so perl's alarm ends one that hangs.

if [ ! -x "$PRPLL" ]; then echo "::error::$PRPLL not found"; exit 1; fi
PRPLL=$(cd "$(dirname "$PRPLL")" && pwd)/$(basename "$PRPLL")
WORK=$(mktemp -d)
trap 'cd / && rm -rf "$WORK"' EXIT

echo "Chip: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
fails=0
notFused=0
virtual=0

# check <fused|long> <prpll arguments...>:  runs in a fresh directory, else prpll would resume from the previous savefile
check() {
  local kind=$1 rc=0 res why=""
  shift
  if [ "$kind" = fused ] && [ "$virtual" -eq 1 ]; then return; fi     # it would only repeat the long carry runs
  cd "$(mktemp -d "$WORK/run.XXXXXX")" || exit 1
  perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$LIMIT" "$PRPLL" -prp $E -iters $ITERS -block 1000 -log $ITERS "$@" > out 2>&1 || rc=$?
  touch gpuowl-0.log
  res=$(grep -aoE "OK +$ITERS +[0-9a-f]{16}" gpuowl-0.log | tail -n 1 | grep -oE '[0-9a-f]{16}$')

  if [ "$rc" -ne 0 ]; then why="exit code $rc"
  elif grep -aqE ' EE +[0-9]' gpuowl-0.log; then why="failed a Gerbicz check"
  elif [ "$res" != "$WANT" ]; then why="residue '$res', expected $WANT"
  elif grep -aq "carryFused can't be built" gpuowl-0.log; then why="carryFused does not compile for this GPU"
  elif [ "$kind" = long ] && ! grep -aq 'Using long carry' gpuowl-0.log; then why="did not use long carry"
  fi

  if [ -n "$why" ]; then
    echo "::error::Metal $kind carry, $*: $why"
    cat out gpuowl-0.log
    fails=$((fails + 1))
  elif [ "$kind" = fused ] && grep -aq 'Using long carry' gpuowl-0.log; then
    echo "NOT TESTED  carryFused  $*: PRPLL chose long carry"
    notFused=$((notFused + 1))
    if grep -aq "virtual machine's GPU" gpuowl-0.log; then virtual=1; fi
  else
    echo "PASS  $kind  $*: $res"
  fi
  cd "$WORK" || exit 1
}

# FFT types with different number types and carry sizes, and one line per threadgroup (WMUL=1), which has the most hand-offs
check long  -fft 1:256:2:256 -carry long
check long  -fft 4:256:2:256 -carry long
check long  -fft 50:256:2:256 -carry long
check fused -fft 1:256:2:256
check fused -fft 1:256:2:256 -use WMUL=1
check fused -fft 4:256:2:256
check fused -fft 50:256:2:256

if [ "$virtual" -eq 1 ]; then
  echo "::notice::carryFused was not tested: this is a virtual machine's GPU.  Run test/metal_carry.sh on a real Mac to test it."
elif [ "$notFused" -gt 0 ]; then
  echo "::warning::carryFused was not tested: this GPU or macOS has no device-scope fence, so PRPLL used long carry"
fi
[ "$fails" -eq 0 ]
