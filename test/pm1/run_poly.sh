#!/bin/bash
# The polynomial stage 2 against the GMP oracle (check_poly), on any OpenCL device.
#   run_poly.sh <prpll> <workdir> <device> <name> <p> <B1> <B2> <D> <F> <fft spec or -> <extra -use or -> [x source: random:<seed> | stage1]
# D = 0 and F = 0 let the planner choose.  Runs prpll's polynomial stage 2 (PRPLL_STAGE2_TEST with PRPLL_STAGE2_POLY set, fault build:
# make BIN=build-pm1faults CPPFLAGS=-DPRPLL_PM1_FAULTS) on x and checks the accumulator with "check_poly acc" (the product of the
# points from their meaning, with GMP).  Prints one OK/FAIL line.  Environment KCACHE (optional):  a kernel cache directory shared by
# the runs.
set -u
PRPLL=$1; WORK=$2; DEV=$3; NAME=$4; P=$5; B1=$6; B2=$7; D=$8; F=$9; FFT=${10}; USE=${11}; XSRC=${12:-random:1}
HERE=$(cd "$(dirname "$0")" && pwd)
grep -q PRPLL_STAGE2_TEST "$PRPLL" || { echo "FAIL $NAME: $PRPLL is not a fault build (no PRPLL_STAGE2_TEST)"; exit 2; }
mkdir -p "$WORK/$NAME" && cd "$WORK/$NAME" || exit 2
rm -rf p2-* acc.bin
case $XSRC in
  random:*) "$HERE/check_stage2" random "$P" "${XSRC#random:}" x.bin ;;
  stage1) "$HERE/check_stage2" stage1 "$P" "$B1" x.bin ;;
esac
OPTS=(-device "$DEV")
if [[ -n "${KCACHE:-}" ]]; then mkdir -p "$KCACHE"; rm -rf kernel-cache; ln -s "$KCACHE" kernel-cache; OPTS+=(-cache); fi
[[ "$FFT" != - ]] && OPTS+=(-fft "$FFT")
[[ "$USE" != - ]] && OPTS+=(-use "$USE")
PRPLL_STAGE2_POLY=1 PRPLL_STAGE2_TEST=$P,$B1,$B2,x.bin,acc.bin,$D,$F "$PRPLL" "${OPTS[@]}" > log.txt 2>&1
if [[ ! -f acc.bin ]]; then echo "FAIL $NAME: no acc ($(grep -E 'stage2Test|Exception|EE|declined' log.txt | tail -1))"; exit 1; fi
read -r D F <<< "$(grep -o 'Stage 2 polynomial B1=[0-9]* B2=[0-9]* on .*: D=[0-9]* m=[0-9]* F=[0-9]*' log.txt | tail -1 \
  | sed 's/.*D=\([0-9]*\) m=[0-9]* F=\([0-9]*\).*/\1 \2/')"
R=$("$HERE/check_poly" acc "$P" "$B1" "$B2" "$D" "$F" x.bin acc.bin)
FFTLINE=$(grep -o 'Stage 2 polynomial B1.* on .*: D=' log.txt | sed 's/.* on //; s/: D=$//' | head -1)
echo "$NAME: $R | FFT $FFTLINE | $(grep -o 'max ROE [0-9.]*' log.txt | tail -n 1) | $(grep -o 'failed checks [0-9]*' log.txt | tail -1)"
[[ $R == OK* ]]
