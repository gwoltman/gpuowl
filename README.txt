PRPLL "purrple cat[egorizer]"

Build
-----

To build PRPLL use "make".

In the gpuowl project directory (where the file Makefile is located) run make.
This will produce a file "prpll" in the build-debug or build-release subdirectory.

Use "make" to do a release build in the "build-release" subdirectory.
Use "make CUDA=1" to produce a CUDA version in the "build-cuda" subdirectory.
Use "make METAL=1" to produce a Metal version in the "build-metal" subdirectory.
Use "make DEBUG=1" to produce a debug build in the "build-debug" subdirectory.
Use "make exe" for a Windows build.
Use "make clean" to remove the "build-debug" and "build-release" directories.

Build example:

$ git clone git@github.com:preda/gpuowl.git
$ cd gpuowl
$ make
$ build-release/prpll -h


Run
----

1. run "clinfo" and see whether it finds any OpenCL devices. If clinfo does not find any devices, 
you need to fix your OpenCL installation first.

2. run "prpll -h", and verify that it displays a list of devices towards the end.

3. run "prpll" with no arguments (or only -device N) in an empty folder (or "prpll -setup" in any folder), to tune PRPLL for your GPU.
   It asks what the GPU will test (first-time tests, double checks, 100M-digit tests or your own exponent range) and
   how thoroughly to tune (Minimal, Adequate or Robust, with time estimates), then tunes.  -setup first renames an
   existing config.txt, tune.txt and tune-pm1.txt with the date.  "prpll -tune" tunes without the questions.

   -tune writes settings for all FFTs to config.txt and the best FFTs, each with settings of its own, to tune.txt.
   After a new PRPLL release or a new GPU driver, "prpll -tune regs" retunes the tune.txt settings (register limits,
   weight table, in-place tile sizes, WMUL, and on CUDA L2 persistence).  "prpll -tune regs=long" also tries INPLACE
   and TAIL_KERNELS for each FFT.  To retune only some FFTs, add -fft <spec>, or a range: -tune regs,exp=140M-142M.

