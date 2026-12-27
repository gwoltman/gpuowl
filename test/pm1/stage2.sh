#!/usr/bin/env bash
# End-to-end tests of P-1 with stage 2 in prpll, from "Pminus1=" worktodo lines:  stage 1, its GCD, stage 2 and its GCD, the result
# line, the hand-off to mprime when stage 2 declines, resume across the stage 1 / stage 2 boundary and inside stage 2, and the stage 2
# checks under simulated faults; and "Pfactor=" lines (pfactor:  the bounds prpll chooses equal check_bounds' for the stage 2 room it
# logged, kept across a restart, stage 1 alone without memory, no P-1 when it can't pay).  GMP (stage1_oracle, check_stage2) is the
# oracle; prpll links neither.
#
#   test/pm1/stage2.sh [factor|decline|resume|fault|fft|tunefile|pfactor|b2start|all]      (default all)
# Environment:  DEVICE (default 1, the CPU OpenCL device here), WORK (default test/pm1/work-stage2), SIGINT_DELAY (seconds from the
#               stage 2 table to the SIGINT of the resume test, default 3), PRPLL (default
#               build-release/prpll), FAULT_PRPLL (default build-pm1faults/prpll, built here with -DPRPLL_PM1_FAULTS if missing).

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
DEVICE=${DEVICE:-1}
WORK=${WORK:-$HERE/work-stage2}
PRPLL=${PRPLL:-$ROOT/build-release/prpll}
FAULT_PRPLL=${FAULT_PRPLL:-$ROOT/build-pm1faults/prpll}
ORACLE=$HERE/stage1_oracle
CHECK=$HERE/check_stage2
POLYCHECK=$HERE/check_poly
BOUNDS=$HERE/check_bounds
WHAT=${1:-all}
TINY=(-maxAlloc 100M)       # leaves stage 2 less than its 256 MB reserve:  it declines, stage 1 still runs

fails=0
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }

make -s -C "$HERE" stage1_oracle check_stage2 check_poly || exit 1
[[ -x "$PRPLL" ]] || { echo "no $PRPLL (run make)"; exit 1; }
mkdir -p "$WORK"

# setup <dir> <p> <B1> <B2>:  a fresh run directory with one Pminus1 line (and an empty mprime directory mp)
setup() {
  rm -rf "$1"; mkdir -p "$1/mp"
  echo "Pminus1=1,2,$2,-1,$3,$4" > "$1/worktodo-0.txt"
}

# run <dir> <prpll> <args...>:  runs prpll in <dir>, appending to <dir>/out
run() {
  local d=$1 bin=$2; shift 2
  (cd "$d" && "$bin" -device "$DEVICE" -log 10000 -noclean "$@" >> out 2>&1)
}

# planOf <log>:  "D M kWindow" of the last stage 2 plan logged
planOf() {
  grep -o 'Stage 2 B1=[0-9]* B2=[0-9]*: D=[0-9]* M=[0-9]* .* windows of [0-9]*' "$1" | tail -1 | sed 's/.*D=\([0-9]*\) M=\([0-9]*\) .* windows of \([0-9]*\).*/\1 \2 \3/'
}

# shellcheck disable=SC2012  # the names are prpll's own savefile names: no spaces or newlines
lastSave() { ls -v "$1/$2-$3/"*."$2" 2>/dev/null | tail -1; }      # <dir> <p1|p2> <p>

# stage2Oracle <dir> <p> <B1> <B2>:  GMP's stage 1 residue equal to prpll's (final p1 savefile), the final stage 2 accumulator (p2
# savefile) equal to GMP's product for the D prpll used, and GMP's gcd(acc, 2^p-1) in <dir>/gcd2.  Needs -noclean.
stage2Oracle() {
  local d=$1 p=$2 B1=$3 B2=$4 D M KW
  "$ORACLE" "$p" "$B1" "$(lastSave "$d" p1 "$p")" > "$d/oracle1" 2>&1
  grep -q "residue EQUAL" "$d/oracle1" || return 1
  "$CHECK" savefile "$p" "$(lastSave "$d" p1 "$p")" "$d/x.bin" > /dev/null || return 1
  "$CHECK" savefile "$p" "$(lastSave "$d" p2 "$p")" "$d/acc.bin" > "$d/oracle2" || return 1
  if grep -q "Stage 2 polynomial B1=$B1 B2=$B2 " "$d/out"; then
    # The polynomial form (STAGE2_POLY=1, the default, picks it when it is cheaper):  its accumulator, a unit multiple of the paired
    # form's, against check_poly's product for the D and F it used
    local F
    read -r D F <<< "$(grep -o "Stage 2 polynomial B1=$B1 B2=$B2 on .*: D=[0-9]* m=[0-9]* F=[0-9]*" "$d/out" | tail -1 \
      | sed 's/.*D=\([0-9]*\) m=[0-9]* F=\([0-9]*\).*/\1 \2/')"
    "$POLYCHECK" acc "$p" "$B1" "$B2" "$D" "$F" "$d/x.bin" "$d/acc.bin" >> "$d/oracle2" || return 1
    grep -q "^OK" "$d/oracle2" || return 1
  else
    read -r D M KW <<< "$(planOf "$d/out")"
    "$CHECK" acc "$p" "$B1" "$B2" "$D" "$M" "$d/x.bin" "$d/acc.bin" "$KW" >> "$d/oracle2" || return 1
  fi
  "$CHECK" gcd "$p" "$d/acc.bin" | cut -d' ' -f2 > "$d/gcd2"
}

# result <dir> <p> <B1> <B2 or 0> <factor or NF>:  exactly one P-1 result line, with "b2" iff B2 > 0, and that status/factor;
# the worktodo line gone
result() {
  local d=$1 p=$2 B1=$3 B2=$4 want=$5 r
  [[ -s "$d/worktodo-0.txt" ]] && return 1
  r=$(cat "$d/results-0.txt" 2>/dev/null)
  [[ "$(echo "$r" | grep -c .)" = 1 ]] || return 1
  if [[ "$B2" != 0 ]]; then
    echo "$r" | grep -q "\"exponent\":$p, \"worktype\":\"P-1\", \"b1\":$B1, \"b2\":$B2, \"fft-length\"" || return 1
  else
    echo "$r" | grep -q "\"exponent\":$p, \"worktype\":\"P-1\", \"b1\":$B1, \"fft-length\"" || return 1
    echo "$r" | grep -q '"b2"' && return 1
  fi
  if [[ "$want" = NF ]]; then
    echo "$r" | grep -q '"status":"NF"' && ! echo "$r" | grep -q factors
  else
    echo "$r" | grep -q "\"status\":\"F\".*\"factors\":\[\"$want\"\]"
  fi
}

times() { echo "$(grep -o 'Stage 2 done: [0-9]* multiplications, [0-9]*s, [0-9.]* us/mul' "$1/out" | tail -1); $(grep -o 'stage 2 GCD: [0-9.]* s' "$1/out" | tail -1)"; }

# e2e <name> <p> <B1> <B2> <known factor that must divide the gcd, or NF> [prpll args]:  stage 2 run by prpll from the worktodo line
e2e() {
  local name=$1 p=$2 B1=$3 B2=$4 known=$5; shift 5
  local d=$WORK/$name g
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL" "$@"
  if ! grep -q "P-1 stage 1 found no factor" "$d/out" || ! stage2Oracle "$d" "$p" "$B1" "$B2"; then fail "$name: oracle (see $d)"; return; fi
  g=$(cat "$d/gcd2"); [[ "$g" = 1 ]] && g=NF
  local ok=1
  result "$d" "$p" "$B1" "$B2" "$g" || ok=0
  if [[ "$known" = NF ]]; then [[ "$g" = NF ]] || ok=0; else python3 -c "import sys; sys.exit(int('$g') % $known != 0)" || ok=0; fi
  [[ -n "$(ls "$d/mp")" ]] && ok=0
  if [[ "$ok" = 1 ]]; then
    pass "$name: p=$p B1=$B1 B2=$B2 -> $g (= GMP gcd(acc); known $known), acc = GMP's product ($(grep -o '[0-9]* primes, [0-9]* multiplications ([0-9]* pairs, [0-9]* across sections' "$d/oracle2")); $(times "$d")"
  else
    fail "$name (see $d)"
  fi
}

factor_tests() {
  #   M400381:   671839319     = 2 * 839 * 400381 + 1          (839 in (500, 200000])
  #   M1000099:  1872347344039 = 2 * 3^2 * 104009 * 1000099 + 1 (104009 in (50000, 150000]); mprime.sh's hand-off test finds it too
  e2e s2-400381 400381 500 200000 671839319
  e2e s2-1000099 1000099 50000 150000 1872347344039
  e2e s2-nf 400033 1000 50000 NF
  e2e s2-inplace 400381 500 3000 671839319 -use INPLACE=1
  # An explicit -fft is used by both stages (one Gpu:  one FFT line)
  e2e s2-fp64 400381 500 3000 671839319 -fft 256:1:256
  local d=$WORK/s2-fp64
  if [[ "$(grep -c 'FFT: ' "$d/out")" = 1 ]] && grep -q 'FFT: 128K 256:1:256:' "$d/out" && grep -q "Stage 2 FFT 256:1:256:[0-9]* (stage 1's)" "$d/out"; then pass "s2-fp64: -fft 256:1:256 (FP64) used by stage 1 and stage 2"; else fail "s2-fp64: FFT (see $d)"; fi
  d=$WORK/s2-400381
  # Untuned:  stage 1 takes PRP's choice (the smallest FFT, FP64 first at equal size), stage 2 runs on it, or the polynomial form
  # (STAGE2_POLY=1, the default, when it is cheaper) on its own NTT
  # (one FFT line, stage 1's; the polynomial form's own NTT adds the second)
  local nfft; nfft=$(grep -c 'FFT: ' "$d/out")
  if [[ "$(grep -o 'FFT: [^ ]* [^ ]*' "$d/out" | head -1 | cut -d' ' -f3)" = "256:1:256:101" ]] \
     && { { [[ $nfft = 1 ]] && grep -q "Stage 2 FFT 256:1:256:101 (stage 1's)" "$d/out"; } \
          || { [[ $nfft = 2 ]] && grep -qE "Stage 2 FFT [0-9:]+ \(stage 1's 256:1:256:101 is not a pure NTT" "$d/out"; }; }; then
    pass "default P-1 FFTs: stage 1 on 256:1:256 (PRP's untuned choice), $(grep -o 'Stage 2 FFT [^ ]* ([^ ]*' "$d/out" | head -1))"
  else
    fail "default P-1 FFTs (see $d)"
  fi
}

decline_tests() {
  local d p=400381 B1=500 B2=200000
  # -mprimeDir:  the stage 1 residue (equal to GMP's) and the line go to mprime, prpll writes no result
  d=$WORK/decline-mp
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL" "${TINY[@]}" -mprimeDir mp
  local f
  # shellcheck disable=SC2010  # mprime's savefile name (p<exponent>-style): no spaces or newlines
  f=$(ls "$d/mp" | grep -v worktodo)
  if grep -q "Stage 2 declined" "$d/out" && [[ ! -e "$d/results-0.txt" ]] && [[ ! -s "$d/worktodo-0.txt" ]] \
     && grep -q "^Pminus1=1,2,$p,-1,$B1,$B2\$" "$d/mp/worktodo.add" && "$ORACLE" "$p" "$B1" "$d/mp/$f" > "$d/oracle-mp" 2>&1; then
    pass "declined with -mprimeDir: handed to mprime ($(grep -o 'Stage 2 declined: .*' "$d/out" | head -1); $f equal to GMP)"
  else
    fail "declined with -mprimeDir (see $d)"
  fi
  # without -mprimeDir:  NF for B1 alone (no "b2"), the p1 savefile kept
  d=$WORK/decline-nomp
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL" "${TINY[@]}"
  if grep -q "P-1 stage 2 (B2=$B2) is not run" "$d/out" && result "$d" "$p" "$B1" 0 NF && [[ -n "$(lastSave "$d" p1 "$p")" ]] && [[ -z "$(ls "$d/mp")" ]]; then
    pass "declined without -mprimeDir: NF for B1=$B1 alone, savefile kept"
  else
    fail "declined without -mprimeDir (see $d)"
  fi
}

resume_tests() {
  local d p=400381 B1=500 B2=200000 f=671839319
  # Stage 1 finished in an earlier run (here one where stage 2 declined), the line given again:  stage 1 is loaded, not redone
  d=$WORK/resume-after-stage1
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL" "${TINY[@]}"
  echo "Pminus1=1,2,$p,-1,$B1,$B2" > "$d/worktodo-0.txt"
  rm -f "$d/results-0.txt"
  local before; before=$(ls -l --time-style=full-iso "$d/p1-$p")
  run "$d" "$PRPLL"
  if grep -q "P-1 stage 1 already done" "$d/out" && [[ "$(ls -l --time-style=full-iso "$d/p1-$p")" = "$before" ]] \
     && stage2Oracle "$d" "$p" "$B1" "$B2" && result "$d" "$p" "$B1" "$B2" "$(cat "$d/gcd2")" && [[ "$(cat "$d/gcd2")" != 1 ]]; then
    pass "restart after stage 1: stage 1 loaded, not rerun; stage 2 -> $(cat "$d/gcd2") = GMP"
  else
    fail "restart after stage 1 (see $d)"
  fi

  # -iters stops stage 2 (stage 1 is shorter, so it finishes); the next run loads stage 1, skips its GCD and resumes stage 2.  Both
  # forms (STAGE2_POLY 0 and 2):  the polynomial one does fewer multiplications here, so a smaller -iters
  local form use its started pid
  for form in paired polynomial; do
    if [[ $form = paired ]]; then use=0 its=4000; else use=2 its=1200; fi
    d=$WORK/resume-iters-$form
    setup "$d" "$p" "$B1" "$B2"
    run "$d" "$PRPLL" -iters $its -use STAGE2_POLY=$use
    run "$d" "$PRPLL" -iters $its -use STAGE2_POLY=$use
    run "$d" "$PRPLL" -use STAGE2_POLY=$use
    if [[ "$(grep -c 'Stage 2 stopped at k=' "$d/out")" = 2 ]] && [[ "$(grep -c 'Stage 2 resuming at k=' "$d/out")" = 2 ]] \
       && [[ "$(grep -c 'P-1 stage 1 GCD skipped' "$d/out")" = 2 ]] && [[ "$(grep -c 'P-1 stage 1 already done' "$d/out")" = 2 ]] \
       && [[ "$(grep -c 'Exception "stop requested"' "$d/out")" = 2 ]] \
       && stage2Oracle "$d" "$p" "$B1" "$B2" && result "$d" "$p" "$B1" "$B2" "$(cat "$d/gcd2")" && [[ "$(cat "$d/gcd2")" != 1 ]]; then
      pass "$form stage 2 stopped twice by -iters and resumed ($(grep -o 'resuming at k=[0-9]*' "$d/out" | paste -sd,)), acc = GMP, $(cat "$d/gcd2")"
    else
      fail "$form stage 2 resume with -iters (see $d)"
    fi
  done

  # SIGINT inside stage 2, then resume.  Both forms
  for form in paired polynomial; do
    if [[ $form = paired ]]; then use=0 started="Stage 2 table of"; else use=2 started="Stage 2 polynomial B1="; fi
    d=$WORK/resume-sigint-$form
    setup "$d" "$p" "$B1" "$B2"
    (cd "$d" && exec "$PRPLL" -device "$DEVICE" -log 10000 -noclean -use STAGE2_POLY=$use >> out 2>&1) &
    pid=$!
    # (the log file, not out:  stdout into a file is block-buffered)
    until grep -q "$started" "$d/gpuowl-0.log" 2>/dev/null || ! kill -0 "$pid" 2>/dev/null; do sleep 0.2; done
    sleep "${SIGINT_DELAY:-1}"      # a Titan V finishes this stage 2 in about 4 s:  a faster GPU needs SIGINT_DELAY=0.3
    kill -INT "$pid"; wait "$pid"
    run "$d" "$PRPLL" -use STAGE2_POLY=$use
    if grep -q "Stage 2 stopped at k=" "$d/out" && grep -q "Stage 2 resuming at k=" "$d/out" && stage2Oracle "$d" "$p" "$B1" "$B2" \
       && result "$d" "$p" "$B1" "$B2" "$(cat "$d/gcd2")" && [[ "$(cat "$d/gcd2")" != 1 ]]; then
      pass "$form: SIGINT in stage 2 ($(grep -o 'stopped at k=[0-9]*' "$d/out")), resumed, acc = GMP"
    else
      fail "$form: SIGINT in stage 2 (see $d)"
    fi
  done
}

fault_tests() {
  if [[ ! -x "$FAULT_PRPLL" ]]; then
    make -s -C "$ROOT" -j8 BIN=build-pm1faults CPPFLAGS=-DPRPLL_PM1_FAULTS > /dev/null || { fail "fault build"; return; }
  fi
  local p=400381 B1=500 B2=30000 d kind
  # table: a table entry overwritten (caught at the next checkpoint by its sum);  A: A_k overwritten (caught against x^((kD)^2)).
  # Each goes back to the last checkpoint and ends with GMP's accumulator, and the result and the last savefile count the one failed
  # check.
  for kind in table A; do
    d=$WORK/fault-$kind
    setup "$d" "$p" "$B1" "$B2"
    PRPLL_STAGE2_FAULT=$kind,5 run "$d" "$FAULT_PRPLL"
    if grep -q "TEST FAULT: a simulated '$kind'" "$d/out" && grep -q "Stage 2 going back to k=" "$d/out" && stage2Oracle "$d" "$p" "$B1" "$B2" \
       && result "$d" "$p" "$B1" "$B2" "$(cat "$d/gcd2")" && grep -q '"stage2":1}' "$d/results-0.txt" \
       && head -1 "$(lastSave "$d" p2 "$p")" | grep -q ' errors=1$'; then
      pass "stage 2 fault $kind: $(grep 'EE stage 2' "$d/out" | head -1 | sed 's/.*EE stage 2: //'), went back, acc = GMP"
    else
      fail "stage 2 fault $kind (see $d)"
    fi
  done
}

# FFT choice:  stage 2 runs on stage 1's FFT, with its settings.  A stage 2 that can't run on it (its kernels can't be built, M31 or
# FP32 alone) declines:  the result is for B1 alone and the p1 savefile is kept (or mprime/Mlucas takes it, see decline_tests)
fft_tests() {
  if [[ ! -x "$FAULT_PRPLL" ]]; then
    make -s -C "$ROOT" -j8 BIN=build-pm1faults CPPFLAGS=-DPRPLL_PM1_FAULTS > /dev/null || { fail "fault build"; return; }
  fi
  local d p=400381 B1=500 B2=3000 f=671839319
  stage2FFT() { grep -o 'FFT: [^ ]* [^ ]*' "$1/out" | tail -1 | cut -d' ' -f3; }
  stage1FFT() { grep -o 'FFT: [^ ]* [^ ]*' "$1/out" | head -1 | cut -d' ' -f3; }
  # Untuned:  stage 2 on the FFT stage 1 ran on
  d=$WORK/fft-same
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL"
  local s1; s1=$(stage1FFT "$d")
  if [[ -n "$s1" ]] && [[ "$(grep -c 'FFT: ' "$d/out")" = 1 ]] && grep -q "Stage 2 FFT $s1 (stage 1's)" "$d/out" \
     && stage2Oracle "$d" "$p" "$B1" "$B2" && result "$d" "$p" "$B1" "$B2" "$f"; then
    pass "untuned: stage 1 and stage 2 on one Gpu of $s1, acc = GMP"
  else
    fail "stage 2 on stage 1's FFT (see $d)"
  fi
  # Stage 2's kernels "fail to build" (fault build):  stage 2 declines, NF for B1 alone, stage 1 ran once, p1 savefile kept
  d=$WORK/fft-build
  setup "$d" "$p" "$B1" "$B2"
  PRPLL_STAGE2_BUILD_FAULT=1 run "$d" "$FAULT_PRPLL"
  if grep -q "P-1 stage 2 (B2=$B2) is not run (the stage 2 kernels of FFT .* can't be built" "$d/out" && result "$d" "$p" "$B1" 0 NF \
     && [[ "$(grep -c 'P-1 stage 1 B1=' "$d/out")" = 1 ]] && [[ -n "$(lastSave "$d" p1 "$p")" ]]; then
    pass "stage 2 kernels can't be built: declined, NF for B1=$B1 alone, p1 savefile kept"
  else
    fail "stage 2 kernels can't be built (see $d)"
  fi
  # An -fft near its limit (1:256:1:256 handles 5.31M):  stage 2 runs on it too (no margin)
  d=$WORK/fft-user-limit
  setup "$d" 5280007 50 1000
  run "$d" "$PRPLL" -fft 1:256:1:256
  if grep -q "P-1 found a factor in stage 1" "$d/out"; then
    fail "-fft at its limit: stage 1 found a factor, pick another exponent (see $d)"
  elif [[ "$(stage1FFT "$d")" = 1:256:1:256:* && "$(stage2FFT "$d")" = "$(stage1FFT "$d")" ]] \
       && grep -q "Stage 2 FFT $(stage1FFT "$d") (stage 1's)" "$d/out" \
       && stage2Oracle "$d" 5280007 50 1000 && result "$d" 5280007 50 1000 "$(sed 's/^1$/NF/' "$d/gcd2")"; then
    pass "-fft 1:256:1:256 at 5280007 ($(python3 -c 'print(f"{5280007/131072:.2f}")') bpw): stage 2 on it, max ROE $(grep -o 'Stage 2 done: .*max ROE [0-9.]*' "$d/out" | grep -o '[0-9.]*$'), acc = GMP"
  else
    fail "-fft at its limit (see $d)"
  fi
  # M31 alone:  stage 1 runs on it, stage 2 declines
  d=$WORK/fft-m31
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL" -fft 52:256:1:256
  if [[ "$(stage1FFT "$d")" = 52:256:1:256* ]] && grep -q "P-1 stage 2 (B2=$B2) is not run (stage 2 does not support stage 1's FFT 52:256:1:256" "$d/out" \
     && result "$d" "$p" "$B1" 0 NF; then
    pass "-fft 52:256:1:256 (M31 alone): stage 1 on it, stage 2 declined, NF for B1=$B1 alone"
  else
    fail "-fft M31 alone (see $d)"
  fi
  # An -fft too large for stage 1:  stopped before any work, not replaced
  d=$WORK/fft-user-large
  setup "$d" "$p" "$B1" "$B2"
  run "$d" "$PRPLL" -fft 1:1K:2:256
  if grep -q "P-1 of $p can't run on the -fft given, and P-1 does not replace it: 1:1K:2:256.* is too large" "$d/out" \
     && ! grep -q 'FFT: ' "$d/out" && [[ -s "$d/worktodo-0.txt" ]]; then
    pass "-fft too large: $(grep -o 'P-1 of.*' "$d/out" | head -1), stopped, line kept"
  else
    fail "-fft too large (see $d)"
  fi
}

# Stored FFT choices:  P-1 takes the fitting tune.txt line (PRP's) with its settings, for both stages; the command line beats a line's
# settings; an -fft takes its tune.txt line's settings; the line's carry width is kept in stage 2
tunefile_tests() {
  local d p=400381 B1=500 B2=3000 f=671839319
  stage2FFT() { grep -o 'FFT: [^ ]* [^ ]*' "$1/out" | tail -1 | cut -d' ' -f3; }
  stage1FFT() { grep -o 'FFT: [^ ]* [^ ]*' "$1/out" | head -1 | cut -d' ' -f3; }
  check() {     # <dir> <name> <FFT> <grep pattern that must be in out once (the one Gpu of both stages) or ''>
    if [[ "$(stage1FFT "$1")" = "$3" ]] && [[ "$(grep -c 'FFT: ' "$1/out")" = 1 ]] && grep -q "Stage 2 FFT $3 (stage 1's)" "$1/out" \
       && { [[ -z "$4" ]] || [[ "$(grep -c "$4" "$1/out")" = 1 ]]; } && stage2Oracle "$1" "$p" "$B1" "$B2" && result "$1" "$p" "$B1" "$B2" "$f"; then
      # shellcheck disable=SC2016  # inside double quotes:  the quotes are literal and $4 does expand
      pass "$2: stage 1 and stage 2 on one Gpu of $3${4:+, '$4'}, acc = GMP"
    else
      fail "$2 (see $1)"
    fi
  }

  d=$WORK/tf-prp
  setup "$d" "$p" "$B1" "$B2"
  echo "  100.0 1:256:1:256:202 # 0, TAIL_KERNELS=1" > "$d/tune.txt"
  run "$d" "$PRPLL"
  check "$d" "tune.txt line" 1:256:1:256:202 "1:256:1:256:202: tune.txt sets TAIL_KERNELS=1"

  d=$WORK/tf-cmdline
  setup "$d" "$p" "$B1" "$B2"
  echo "  100.0 1:256:1:256:202 # 0, TAIL_KERNELS=1" > "$d/tune.txt"
  run "$d" "$PRPLL" -use TAIL_KERNELS=0
  check "$d" "command line over the tune.txt line" 1:256:1:256:202 "tune.txt TAIL_KERNELS=1 overridden by command line TAIL_KERNELS=0"

  d=$WORK/tf-spec
  setup "$d" "$p" "$B1" "$B2"
  echo "  100.0 4:256:1:256:202 # 0, TAIL_KERNELS=1" > "$d/tune.txt"
  run "$d" "$PRPLL" -fft 4:256:1:256:202
  check "$d" "-fft with a tune.txt line" 4:256:1:256:202 "4:256:1:256:202: tune.txt sets TAIL_KERNELS=1"

  # A tune.txt line with the narrow carry (19.04 bits per word on 256:2:256, narrow carry limit 20):  stage 2 keeps it (a stage 2
  # multiplication has about the round-off, and the carries, of a squaring)
  d=$WORK/tf-carry
  setup "$d" 4990049 11 1000
  echo "  100.0 256:2:256:101:0 # 0" > "$d/tune.txt"
  run "$d" "$PRPLL"
  if grep -q "P-1 found a factor in stage 1" "$d/out"; then
    fail "narrow carry: stage 1 found a factor, pick another exponent (see $d)"
  elif [[ "$(stage1FFT "$d")" = 256:2:256:101:0 ]] && grep -q "Stage 2 FFT 256:2:256:101:0 (stage 1's)" "$d/out" && [[ "$(stage2FFT "$d")" = 256:2:256:101:0 ]] \
       && stage2Oracle "$d" 4990049 11 1000; then
    pass "tune.txt 256:2:256:101:0 at 19.04 bpw: stage 2 on the narrow carry too, acc = GMP"
  else
    fail "narrow carry kept for stage 2 (see $d)"
  fi
}

# ---- Pfactor lines:  the bounds chosen by prpll (src/Pm1Bounds.cpp), checked against check_bounds for the same stage 2 room ----

# psetup <dir> <p> <tfBits> <testsSaved>
psetup() {
  rm -rf "$1"; mkdir -p "$1/mp"
  echo "Pfactor=N/A,1,2,$2,-1,$3,$4" > "$1/worktodo-0.txt"
}

# chosen <dir>:  "B1 B2" of the bounds prpll logged (the last choice)
chosen() { grep -o 'P-1 bounds.*: B1=[0-9]* B2=[0-9]*' "$1/out" | tail -1 | sed 's/.*B1=\([0-9]*\) B2=\([0-9]*\)/\1 \2/'; }

# modelOK <dir> <p> <tf> <ts>:  the logged bounds are check_bounds' choice for the stage 2 room prpll logged
modelOK() {
  local room; room=$(grep -o 'room for [0-9]* table buffers' "$1/out" | tail -1 | grep -o '[0-9]*')
  [[ -n "$room" ]] || return 1
  local want; want=$("$BOUNDS" "$2,$3,$4,$room" | sed 's/.*: B1=\([0-9]*\) B2=\([0-9]*\) .*/\1 \2/')
  [[ "$(chosen "$1")" = "$want" ]]
}

pfactor_tests() {
  make -s -C "$HERE" check_bounds || { fail "check_bounds does not build"; return; }
  local d B1 B2 p=400381 f=671839319
  # A stage 2 factor:  M400381, 671839319 = 2 * 839 * 400381 + 1;  testsSaved 0.3 gives B1 < 839 < B2.  acc = GMP's product
  # check_bounds prices the paired form alone (the polynomial form's room is the device's):  STAGE2_POLY=0 where it must agree
  d=$WORK/pf-stage2
  psetup "$d" "$p" 25 0.3
  run "$d" "$PRPLL" -maxAlloc 1G -use STAGE2_POLY=0
  read -r B1 B2 <<< "$(chosen "$d")"
  if [[ -n "$B1" ]] && [[ "$B1" -lt 839 ]] && [[ "$B2" -gt 839 ]] && modelOK "$d" "$p" 25 0.3 && stage2Oracle "$d" "$p" "$B1" "$B2" \
     && [[ "$(cat "$d/gcd2")" = "$f" ]] && result "$d" "$p" "$B1" "$B2" "$f"; then
    pass "pf-stage2: Pfactor $p tf 25 saved 0.3 -> B1=$B1 B2=$B2 (= check_bounds), factor $f in stage 2 (= GMP gcd(acc)), result has the bounds"
  else
    fail "pf-stage2 (see $d)"
  fi
  # A stage 1 factor (testsSaved 1:  B1 > 839):  the result has b1 alone
  d=$WORK/pf-stage1
  psetup "$d" "$p" 25 1
  run "$d" "$PRPLL" -maxAlloc 1G -use STAGE2_POLY=0
  read -r B1 B2 <<< "$(chosen "$d")"
  if [[ -n "$B1" ]] && [[ "$B1" -gt 839 ]] && [[ "$B2" -gt "$B1" ]] && modelOK "$d" "$p" 25 1 && result "$d" "$p" "$B1" 0 "$f" \
     && grep -q "P-1 found a factor in stage 1: $f" "$d/out"; then
    pass "pf-stage1: Pfactor $p tf 25 saved 1 -> B1=$B1 B2=$B2 (= check_bounds), factor $f in stage 1, result b1=$B1 without b2"
  else
    fail "pf-stage1 (see $d)"
  fi
  # No memory for stage 2:  B2 = B1, chosen for stage 1 alone, logged
  d=$WORK/pf-nomem
  psetup "$d" "$p" 25 1
  run "$d" "$PRPLL" "${TINY[@]}"
  read -r B1 B2 <<< "$(chosen "$d")"
  if [[ -n "$B1" ]] && [[ "$B1" = "$B2" ]] && grep -q "room for 0 table buffers" "$d/out" && modelOK "$d" "$p" 25 1 \
     && grep -q "P-1 without stage 2 (B2 = B1): too little GPU memory" "$d/out" && result "$d" "$p" "$B1" 0 "$f"; then
    pass "pf-nomem: -maxAlloc 100M -> B1=B2=$B1 (= check_bounds without stage 2), logged, factor $f in stage 1"
  else
    fail "pf-nomem (see $d)"
  fi
  # No memory, and stage 1 alone does not pay at M1000099 TF 53 (while P-1 with a stage 2 would):  stage 1 alone runs all the same
  d=$WORK/pf-nomem-neg
  psetup "$d" 1000099 53 1
  run "$d" "$PRPLL" "${TINY[@]}"
  read -r B1 B2 <<< "$(chosen "$d")"
  if [[ -n "$B1" ]] && [[ "$B1" = "$B2" ]] && modelOK "$d" 1000099 53 1 && grep -q "stage 1 alone does not pay for itself either" "$d/out" \
     && grep -q '"exponent":1000099, "worktype":"P-1", "b1":'"$B1"', "fft-length"' "$d/results-0.txt" && [[ ! -s "$d/worktodo-0.txt" ]]; then
    pass "pf-nomem-neg: no stage 2 room, stage 1 alone not paying -> still run with B1=B2=$B1 (= check_bounds), result b1 only"
  else
    fail "pf-nomem-neg (see $d)"
  fi
  # Resume:  stopped in stage 1, restarted with less memory (which alone would choose B2 = B1):  the savefile's bounds are kept
  d=$WORK/pf-resume
  psetup "$d" 400033 25 0.3
  run "$d" "$PRPLL" -maxAlloc 1G -iters 300
  local first; first=$(chosen "$d")
  run "$d" "$PRPLL" "${TINY[@]}"
  read -r B1 B2 <<< "$first"
  if [[ -n "$B1" ]] && [[ "$B2" -gt "$B1" ]] && grep -q "P-1 bounds from the stage 1 savefile: B1=$B1 B2=$B2" "$d/out" \
     && head -1 "$(lastSave "$d" p1 400033)" | grep -q "^OWL P1 2 N=1\*2^400033-1 B1=$B1 B2=$B2 " \
     && [[ "$(grep -c 'P-1 bounds (no factor' "$d/out")" = 1 ]]; then
    # The second run's stage 2 declines (-maxAlloc 100M):  NF for B1 alone, as a Pminus1 line with these bounds would give
    if result "$d" 400033 "$B1" 0 NF && grep -q "P-1 stage 2 (B2=$B2) is not run" "$d/out"; then
      pass "pf-resume: bounds B1=$B1 B2=$B2 kept from the p1 savefile (version 2 header) across a restart with -maxAlloc 100M"
    else
      fail "pf-resume: result (see $d)"
    fi
  else
    fail "pf-resume (see $d)"
  fi
  # Not worth it even with stage 2's largest table (no test saved):  nothing runs, no result, the line is deleted
  d=$WORK/pf-zero
  psetup "$d" "$p" 25 0
  run "$d" "$PRPLL" -maxAlloc 1G
  if grep -q "P-1 is not worth its cost for $p" "$d/out" && [[ ! -e "$d/results-0.txt" ]] && [[ ! -s "$d/worktodo-0.txt" ]] \
     && ! grep -q "P-1 stage 1 B1" "$d/out"; then
    pass "pf-zero: testsSaved 0 -> no P-1, line deleted, no result"
  else
    fail "pf-zero (see $d)"
  fi
  # Bad lines are not run:  TF depth >= 100, a negative testsSaved
  for bad in "Pfactor=N/A,1,2,$p,-1,150,1" "Pfactor=N/A,1,2,$p,-1,70,-1"; do
    d=$WORK/pf-bad
    rm -rf "$d"; mkdir -p "$d"; echo "$bad" > "$d/worktodo-0.txt"
    run "$d" "$PRPLL" -maxAlloc 1G
    if [[ ! -e "$d/results-0.txt" ]] && grep -q "No work to do" "$d/out" && [[ -s "$d/worktodo-0.txt" ]]; then
      pass "pf-bad: '$bad' not run"
    else
      fail "pf-bad: '$bad' (see $d)"
    fi
  done
}

b2start_tests() {
  # B2_start is not supported:  a Pminus1 line that has one (found by Prime95's rule:  the field after the trial factoring depth, and
  # above B1) is not run;  a lone field after B2 is the depth, and a B2_start that is not above B1 is none:  those lines run as usual
  local d p=400381 f=671839319
  d=$WORK/b2s-reject
  rm -rf "$d"; mkdir -p "$d/mp"
  { echo "Pminus1=N/A,1,2,$p,-1,500,3000,0,700"; echo "Pminus1=1,2,$p,-1,500,3000,65,1e3,\"$f\""; } > "$d/worktodo-0.txt"
  run "$d" "$PRPLL" -maxAlloc 1G
  if [[ "$(grep -c "line ignored, B2_start" "$d/out")" = 2 ]] && grep -q "B2_start (700) is not supported" "$d/out" \
     && grep -q "B2_start (1000) is not supported" "$d/out" && ! grep -q "P-1 stage 1 B1=" "$d/out" && [[ ! -e "$d/results-0.txt" ]] \
     && [[ "$(grep -c . "$d/worktodo-0.txt")" = 2 ]]; then
    pass "b2s-reject: Pminus1 lines with B2_start=700 and 1e3 (after the depth) are not run, with a log line each, and stay in worktodo"
  else
    fail "b2s-reject (see $d)"
  fi
  d=$WORK/b2s-none
  rm -rf "$d"; mkdir -p "$d/mp"
  { echo "Pminus1=N/A,1,2,$p,-1,500,3000,700"; echo "Pminus1=N/A,1,2,400033,-1,500,0,0,400"; } > "$d/worktodo-0.txt"
  run "$d" "$PRPLL" -maxAlloc 1G
  if ! grep -q "B2_start" "$d/out" && [[ "$(grep -c . "$d/results-0.txt")" = 2 ]] \
     && grep -q "\"status\":\"F\", \"exponent\":$p, \"worktype\":\"P-1\", \"b1\":500, \"b2\":3000, .*\"factors\":\[\"$f\"\]" "$d/results-0.txt" \
     && grep -q '"status":"NF", "exponent":400033, "worktype":"P-1", "b1":500, "fft-length"' "$d/results-0.txt" \
     && [[ ! -s "$d/worktodo-0.txt" ]]; then
    pass "b2s-none: a lone field after B2 is the depth (factor $f found with B2=3000), and B2_start=400 <= B1 is none: both lines run"
  else
    fail "b2s-none (see $d)"
  fi
}

case $WHAT in
  factor) factor_tests ;;
  decline) decline_tests ;;
  resume) resume_tests ;;
  fault) fault_tests ;;
  fft) fft_tests ;;
  tunefile) tunefile_tests ;;
  pfactor) pfactor_tests ;;
  b2start) b2start_tests ;;
  all) factor_tests; decline_tests; resume_tests; fault_tests; fft_tests; tunefile_tests; pfactor_tests; b2start_tests ;;
esac

echo "$fails failure(s)"
[[ "$fails" = 0 ]]
