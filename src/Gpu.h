// Copyright (C) Mihai Preda

#pragma once

#include "Background.h"
#include "Buffer.h"
#include "Context.h"
#include "Queue.h"
#include "KernelCompiler.h"

#include "Saver.h"
#include "common.h"
#include "Kernel.h"
#include "Profile.h"
#include "GpuCommon.h"
#include "FFTConfig.h"
#include "Pm1Prp.h"

#include <numbers>
#include <vector>
#include <memory>
#include <filesystem>
#include <cmath>
#include <limits>
#include <atomic>

struct PRPResult;
class Task;

class Signal;
class ProofSet;
class Gcd;

using TrigBuf = Buffer<double2>;
using TrigPtr = shared_ptr<TrigBuf>;

inline u64 residue(const Words& words) { return (u64(words[1]) << 32) | words[0]; }

struct PRPResult {
  bool isPrime{};
  u64 res64 = 0;
  u32 nErrors = 0;
  fs::path proofPath;
  std::string res2048;
  bool pm1Factor{};     // the P-1 inside the PRP test found a factor (its result line is written):  the PRP test stopped
};

// isPrimePRP's repeatable error:  the same wrong residue twice, at the check of iteration k.  Task::execute retries on a more
// accurate FFT (FFTConfig::nextFit).  nErrors:  the Gerbicz errors so far, for the next Gpu (Gpu::nErrorsBefore).
struct PrpConsistentError { u64 k; u32 nErrors; };
// isPrimePRP on the retry FFT passed the check at Gpu::backAfterK or a later one, and its savefile is written:  Task::execute goes
// back to the original FFT.
struct PrpPastFailPoint { u64 k; u32 nErrors; };

struct LLResult {
  bool isPrime;
  u64 res64;
  u32 nJacobi{};      // Jacobi check failures in this process
};

struct CERTResult {
  array<u64, 4> hash;   // SHA3-256 of the final residue
  u32 nErrors{};        // Gerbicz check failures
  bool checked{};       // false with -use CERT_GEC=0
};

struct PM1Result {
  vector<u32> x;      // the stage 1 residue 3^E mod 2^p-1 (see pm1::stage1Exponent)
  u32 nErrors{};      // Gerbicz check failures
  u32 nJacobi{};      // Jacobi check failures (-use PM1_JACOBI=1) in this process
};

struct ZAvg {
  double sum{};
  double n{};

  void update(double z, u32 inc) {
    sum += z * inc;
    n += inc;
  }

  double avg() { return sum / n; }
};

class RoeInfo {
public:
  RoeInfo() = default;
  RoeInfo(u32 n, double max, double mean, double sd) : N{n}, max{max}, mean{mean}, sd{sd} {
    // https://en.wikipedia.org/wiki/Gumbel_distribution
    gumbelBeta = sd * 0.779696801233676; // sqrt(6)/pi
    gumbelMiu = mean - gumbelBeta * std::numbers::egamma; // Euler-Mascheroni
  }

  [[nodiscard]] double z(double x = 0.5) const { return N ? (x - gumbelMiu) / gumbelBeta : 0.0; }

  [[nodiscard]] double gumbelCDF(double x) const { return exp(-exp(-z(x))); }
  [[nodiscard]] double gumbelRightCDF(double x) const { return -expm1(-exp(-z(x))); }

  [[nodiscard]] std::string toString() const;

  u32 N{};
  double max{}, mean{}, sd{};
  double gumbelMiu{}, gumbelBeta{};
};

struct Weights {
  vector<double> weightsConstIF;
  vector<double> weightsIF;
};

// The PRP's verified-check interval for a block size (200, 400, 500 or 1000), without errors; throws for any other block size
u32 baseCheckStep(u32 blockSize);

class Gpu {
  friend class Stage2Run;   // P-1 stage 2 (Stage2.cpp) drives the transform kernels directly
  friend class Pm1Prp;      // P-1 stage 1 inside the PRP test (Pm1Prp)
  friend class Stage2;      // P-1 stage 2 runs on the stage 1 (or PRP) Gpu itself

  GpuCommon shared;
  Background* background;
  // Set by the background thread when a proof residue could not be written (see ProofSet::save).  Every
  // checkpoint queued after that point is skipped and the PRP test is aborted, so a restart resumes from
  // the last checkpoint before the failed residue and writes it again.
  std::atomic<bool> proofSaveFailed{false};

public:
  u64 backAfterK = 0;      // PRP on a retry FFT (Task::execute):  stop with PrpPastFailPoint at the first passed check at or after it
  u32 nErrorsBefore = 0;   // PRP:  the Gerbicz errors on the FFTs before this one (the savefile may hold fewer)
  Args args;     // This Gpu's own copy: the shared args plus the FFT's tune.txt settings (see withFftUses)

private:
  std::unique_ptr<Saver<PRPState>> saver;

  u64 E;
  u32 N;

  FFTConfig fft;
  u32 WIDTH;
  u32 SMALL_H;
  u32 BIG_H;

  u32 hN, nW, nH;
  bool useLongCarry;
  u32 wantROE{};

  Profile profile{};

  Queue queue;
  vector<Queue> auxQueues;
  // TAIL_KERNELS 1 or 3: the tail*Zero kernels run beside tailSquare / tailMul in a queue of their own.  zeroQueues[0] pairs with
  // queue, zeroQueues[1 + i] with auxQueues[i].
  vector<Queue> zeroQueues;
  Queue copyQueue;        // Reads the check buffer at a log while the squarings go on (see startStageRead)
  Queue* zeroQueueFor(const Queue* q);
  KernelCompiler compiler;

  /* Kernels for FFT_FP64 or FFT_FP32 */
  Kernel kfftMidIn;
  Kernel kfftHin;
  Kernel ktailSquareZero;
  Kernel ktailSquare;
  Kernel ktailMulZero;
  Kernel ktailMulLowZero;
  Kernel ktailMul;
  Kernel ktailMulLow;
  Kernel ktailMulDeltaZero;      // P-1 stage 2:  tailMulLow by the difference of two Low buffers (pm1tailmul.cl)
  Kernel ktailMulDelta;
  Kernel kfftMidOut;
  Kernel kfftW;

  /* Kernels for NTT_GF31 */
  Kernel kfftMidInGF31;
  Kernel kfftHinGF31;
  Kernel ktailSquareZeroGF31;
  Kernel ktailSquareGF31;
  Kernel ktailMulZeroGF31;
  Kernel ktailMulLowZeroGF31;
  Kernel ktailMulGF31;
  Kernel ktailMulLowGF31;
  Kernel ktailMulDeltaZeroGF31;
  Kernel ktailMulDeltaGF31;
  Kernel kfftMidOutGF31;
  Kernel kfftWGF31;

  /* Kernels for NTT_GF61 */
  Kernel kfftMidInGF61;
  Kernel kfftHinGF61;
  Kernel ktailSquareZeroGF61;
  Kernel ktailSquareGF61;
  Kernel ktailMulZeroGF61;
  Kernel ktailMulLowZeroGF61;
  Kernel ktailMulGF61;
  Kernel ktailMulLowGF61;
  Kernel ktailMulDeltaZeroGF61;
  Kernel ktailMulDeltaGF61;
  Kernel kfftMidOutGF61;
  Kernel kfftWGF61;

  /* Kernels dealing with the FP data and product of NTT primes */
  Kernel kfftP;
  Kernel kCarryA;
  Kernel kCarryAROE;
  Kernel kCarryM;
  Kernel kCarryMROE;
  Kernel kCarryLL;
  Kernel kCarryFused;
  Kernel kCarryFusedROE;
  Kernel kCarryFusedMul;
  Kernel kCarryFusedMulROE;
  Kernel kCarryFusedLL;

  Kernel carryB;
  Kernel carryNorm;
  Kernel transpIn, transpOut;
  Kernel readResidue;
  Kernel kernIsEqual;
  Kernel sum64;

  /* Weird test kernels */
  Kernel testTrig;
  Kernel testFFT4;
  Kernel testFFT14;
  Kernel testFFT15;
  Kernel testFFT;
  Kernel testTime;

  // Kernel testKernel;

  // Copy of some -use options needed for Kernel, Trig, and Weights initialization
  bool tail_single_wide;                // TailSquare processes one line at a time
  bool tail_single_kernel;              // TailSquare does not use a separate kernel for line zero
  u32 in_place;                         // Should GPU perform transform in-place. 1 = nVidia friendly memory layout, 2 = AMD friendly, 3 = padded.
  u32 in_place64, in_place32;           // The in-place layouts of the 64-bit (FP64, GF61) and 32-bit (FP32, GF31) data, INPLACE unless -use INPLACE64 / INPLACE32
  u32 wmul;                             // Number of workgroups carryFused kernel should process ("width multiplier").
  u32 pad_size;                         // Pad size in bytes as specified on the command line or config.txt.  Maximum value is 512.
                                        // With INPLACE=3 the ROWPAD, BLKPAD and MIDPAD packed by IP3_PADS instead.
  u32 multi_q;                          // MULTI_Q, L2_STRIPING and GRAPHS as adjusted for this FFT and device (see clDefines)
  u32 l2_striping;
  bool graphs;
  bool zero_q;          // TAIL_KERNELS 11 or 13: the tail*Zero kernels run in their own queue(s), see replay_one
  u32 msplit;           // MSPLIT as adjusted for this FFT (see clDefines):  1 when the 64-bit type's middle kernels run split
  // Twiddles: trigonometry constant buffers, used in FFTs.
  // The twiddles depend only on FFT config and do not depend on the exponent.
  // It is important to generate the height trigs before the width trigs because width trigs can be a subset of the height trigs
  TrigPtr bufTrigH;
  TrigPtr bufTrigM;
  TrigPtr bufTrigW;

  // Weights and the "bigWord bits" are only needed for FP64 and FP32 FFTs
  Weights weights;
  Buffer<double> bufConstWeights;
  Buffer<double> bufWeights;

  // "integer word" buffers. These are "small buffers": N x int.
  Buffer<Word> bufData;   // Main int buffer with the words.
  Buffer<Word> bufAux;    // Auxiliary int buffer, used in transposing data in/out and in check.
  Buffer<Word> bufCheck;  // Buffers used with the error check.
  Buffer<Word> bufStage;  // The check buffer at a log, in logical order, while copyQueue reads it (see startStageRead)

  // Carry buffers, used in carry and fusedCarry.
  Buffer<i64> bufCarry;  // Carry shuttle.
  Buffer<int> bufReady;  // Per-group ready flag for stairway carry propagation.

  // Small aux buffers.
  Buffer<Word> bufSmallOut;
  Buffer<u64> bufSumOut;
  Buffer<u64> bufStageSum;
  Buffer<int> bufTrue;
  Buffer<float> bufROE; // The round-off error ("ROE"), one float element per iteration.
  Buffer<float> bufStatsCarry;

  // startStageRead's destination in page-locked host memory, and whether its read is still to be collected by finishStageRead
  HostBuffer<Word> hostStage;
  HostBuffer<u64> hostStageSum;
  EventHolder stageRead;
  bool stageReadPending{false};

  u32 roePos{};   // The next position to write in the ROE stats buffer.
  u32 carryPos{}; // The next position to write in the Carry stats buffer.

  // The ROE positions originating from multiplications (as opposed to squarings).
  vector<u32> mulRoePos;

  // Auxilliary big buffers
  Buffer<double> buf1;
  Buffer<double> buf2;
  Buffer<double> buf3;

  unsigned statsBits;
  TimeInfo* timeBufVect;
  TimeInfo* timeStageRead;
  ZAvg zAvg;

  enum BOTTOM_HALF_KERNELS {KMIDIN, KFFTHIN, KTAILSQUARE, KTAILMUL, KTAILMULLOW, KTAILMULDELTA, KMIDOUT, KFFTW};
  vector<enum BOTTOM_HALF_KERNELS> recorded_kernels;
  vector<Buffer<double> *> recorded_kernel_args;

  bool use_graphs;
  Graph graph_square[8];

  const int NUM_CACHE_GROUPS = 3;
  void splitQueue();
  void mergeQueue();
  void endBottomHalf();
  void replay();
  void replay_one(enum BOTTOM_HALF_KERNELS kern, int cache_group, int arg, Queue *q = nullptr, int base = 0, int kernelsToExecuteX = 0, int kernelsToExecuteY = 1);
  int replay_next_arg(enum BOTTOM_HALF_KERNELS kern, int arg);

  void fftP(Buffer<double>& out, Buffer<double>& in) { fftP(out, reinterpret_cast<Buffer<Word>&>(in)); }
  void fftP(Buffer<double>& out, Buffer<Word>& in);
  void fftMidIn(Buffer<double>& buf);
  void fftMidOut(Buffer<double>& buf);
  void fftHin(Buffer<double>& out, Buffer<double>& in);
  void tailSquare(Buffer<double>& buf);
  void tailMul(Buffer<double>& buf, Buffer<double>& in2);
  void tailMulLow(Buffer<double>& buf, Buffer<double>& in2);
  void tailMulDelta(Buffer<double>& buf, Buffer<double>& a, Buffer<double>& b);   // tailMulLow(buf, a - b)
  void fftW(Buffer<double>& out, Buffer<double>& in);
  void carryA(Buffer<double>& out, Buffer<double>& in) { carryA(reinterpret_cast<Buffer<Word>&>(out), in); }
  void carryA(Buffer<Word>& out, Buffer<double>& in);
  void carryM(Buffer<Word>& out, Buffer<double>& in);
  void carryLL(Buffer<Word>& out, Buffer<double>& in);
  void carryFused(Buffer<double>& buf);
  void carryFusedMul(Buffer<double>& buf);
  void carryFusedLL(Buffer<double>& buf);

  vector<Word> readWords(Buffer<Word> &buf);
  void writeWords(Buffer<Word>& buf, vector<Word> &words);

  vector<Word> fromGpuWords(const Word* p, size_t n);
  void writeIn(Buffer<Word>& buf, vector<Word>&& words);

  enum LEAD_TYPE {LEAD_NONE = 0, LEAD_WIDTH = 1, LEAD_MIDDLE = 2};

  void square(Buffer<Word>& out, Buffer<Word>& in, enum LEAD_TYPE leadIn, enum LEAD_TYPE leadOut, bool doMul3 = false, bool doLL = false);
  void square(Buffer<Word>& io) { square(io, io, LEAD_NONE, LEAD_NONE, false, false); }
  void squareCERT(Buffer<Word>& io, enum LEAD_TYPE leadIn, enum LEAD_TYPE leadOut) { square(io, io, leadIn, leadOut, false, false); }
  bool certVerify(Buffer<Word>& u0, Buffer<Word>& sum1, u32 L, u64 k);
  void squareLL(Buffer<Word>& io, enum LEAD_TYPE leadIn, enum LEAD_TYPE leadOut) { square(io, io, leadIn, leadOut, false, true); }

  u64 squareLoop(Buffer<Word>& out, Buffer<Word>& in, u64 from, u64 to, bool doTailMul3);
  u64 squareLoop(Buffer<Word>& io, u64 from, u64 to) { return squareLoop(io, io, from, to, false); }

  void canonicalize(Buffer<Word>& buf);
  bool isEqual(Buffer<Word>& bufCheck, Buffer<Word>& bufAux);
  u64 bufResidue(Buffer<Word>& buf);
  
  vector<u32> writeBase(const vector<u32> &v);
  
  void exponentiate(Buffer<Word>& bufInOut, u64 exp);

  void writeState(u64 k, const vector<u32>& check, u32 blockSize);

  // does either carrryFused() or the expanded version depending on useLongCarry
  void doCarry(Buffer<double>& in, Buffer<Word>& wordBuf);

  void mul(Buffer<Word>& ioA, Buffer<double>& inB, Buffer<double>& tmp1, bool mul3 = false);

  void modMul(Buffer<Word>& ioA, Buffer<Word>& inB, bool mul3 = false);
  void modMul(Buffer<Word>& ioA, Buffer<Word>& inB, enum LEAD_TYPE leadInB, bool mul3 = false);

  fs::path saveProof(const Args& args, ProofSet& proofSet);
  std::pair<RoeInfo, RoeInfo> readROE();
  RoeInfo readCarryStats();

  void updateCarryPos(u32 bit);

  PRPState loadPRP(Saver<PRPState>& saver);
  std::optional<PRPState> loadPRPAt(u64 k);     // the savefile of iteration k, checked as loadPRP does; none if it isn't there or fails

  // P-1 stage 1 Gerbicz check of a block of L-iteration sub-blocks (see pm1Stage1)
  bool pm1Verify(Buffer<Word>& u0, Buffer<Word>& alt, Buffer<Word>& bpow, Buffer<Word>& sum1, u32& bpowL, u32 L, const vector<u32>& C);

  vector<Word> readChecked(Buffer<Word>& buf);
  void startStageRead(Buffer<Word>& buf);
  vector<Word> finishStageRead();
  bool stageReadDone();
  void waitStageRead();

  // void measureTransferSpeed();

  static void doDiv9(u64 E, Words& words);
  static bool equals9(const Words& words);
  void selftestTrig();

public:
  // fftUses are the -use settings from the FFT's tune.txt line: they apply to this Gpu only, over config.txt but not over the command line.
  // extraConf (used by -tune for the settings it is timing) takes priority over everything.
  Gpu(GpuCommon shared, FFTConfig fft, u64 E, const vector<KeyVal>& extraConf, bool logFftSize, const vector<KeyVal>& fftUses);
  static unique_ptr<Gpu> make(u64 E, GpuCommon shared, FFTConfig fft, const vector<KeyVal>& extraConf = {}, bool logFftSize = true,
                              const vector<KeyVal>& fftUses = {});

  ~Gpu();

  // The WMUL this Gpu runs with, after clDefines lowered a requested value the FFT or device cannot use
  [[nodiscard]] u32 effectiveWmul() const { return wmul; }

  // The INPLACE an FFT gets without the setting:  1 (nVidia friendly layout) on nVidia, 2 (AMD friendly layout) on wave32 AMD (RDNA), and
  // not in place on the others, including wave64 AMD.  Must match base.cl.
  static u32 defaultInplace(cl_device_id id) { return isNvidiaGpu(id) ? 1 : isAmdGpu(id) && getAmdWavefrontWidth(id) == 32 ? 2 : 0; }

  // Whether the width / height side loses LDSPAD under this device's local-memory limit while still allowing LDSSWIZ
  // (LDSMUL <= 1 and workgroup >= 64).  Used by -tune so LDSSWIZ_W/H is timed only on entries that actually drop LDSPAD.
  struct LdsSwizzleEligible { bool w{}, h{}; };
  static LdsSwizzleEligible ldsSwizzleEligible(const Args& shared, cl_device_id id, FFTConfig fft, const vector<KeyVal>& fftUses = {});

  // pm1Report writes the result line of the P-1 that runs inside the PRP test
  PRPResult isPrimePRP(const Task& task, const Pm1Report& pm1Report = {});
  // With the Jacobi check on (-use LL_JACOBI, on by default) gcd computes the symbols; nullptr: no check
  LLResult isPrimeLL(const Task& task, Gcd* gcd);
  CERTResult isCERT(const Task& task);
  // With -use PM1_JACOBI=1, gcd computes the Jacobi symbols that check a loaded savefile and the final residue.
  PM1Result pm1Stage1(const Task& task, Gcd& gcd);

  // Microseconds per iteration, infinity when the result is wrong.  check=false:  without the error check (see Gpu.cpp).  With a finite
  // rivalCost, squarings that take longer than that end the timing early, before the kernels of the check are compiled:  *lost is then
  // true and the return value only an estimate, on the low side.
  double timePRP(int quick = 7, bool check = true, double rivalCost = std::numeric_limits<double>::infinity(), bool* lost = nullptr);
  // Start compiling the kernels a PRP test runs (squaring, modMul, the check), so that they compile in parallel
  void prefetchPRPKernels(bool squaringsOnly = false);

  // REGxxxx values up to this are an occupancy: minimum blocks per SM (CUDA launch bounds) or waves per SIMD (AMD).  Larger values
  // are a register count.  20 is the most waves per SIMD of any AMD GPU (RDNA1); no kernel runs usefully in so few registers.
  static constexpr int REG_MAX_OCCUPANCY = 20;

  // A kernel whose registers a REGxxxx key limits, as it ran on this Gpu: its resources and average time per call.
  // The time needs a Gpu made with args.profile (-time).
  struct RegTunable {
    string key;
    string kernelName;
    double usPerCall;
    KernelResources res;
    bool defaultCap;      // AMD: without a REGxxxx value the kernel gets a cap of its own (see amdRegisterOption), not the compiler's default
  };
  // The REGxxxx keys of this FFT, each with the main kernel it limits, for the kernels that have run (e.g. in timePRP)
  [[nodiscard]] vector<RegTunable> regTunables();

  tuple<bool, u64, RoeInfo, RoeInfo> measureROE(bool quick);
  tuple<bool, RoeInfo> measureCarry(bool mul3 = false);

  Saver<PRPState> *getSaver();

  void writeIn(Buffer<Word>& buf, const vector<u32> &words);

  u64 dataResidue()  { return bufResidue(bufData); }
  u64 checkResidue() { return bufResidue(bufCheck); }

  bool doCheck(u32 blockSize);

  void logTimeKernels();

  Words readAndCompress(Buffer<Word>& buf);
  vector<u32> readCheck();
  vector<u32> readData();

  u32 getFFTSize() { return N; }

  // return A^h * B
  Words expMul(const Words& A, u64 h, const Words& B, bool doSquareB);

  // return A^h * B^2
  Words expMul2(const Words& A, u64 h, const Words& B);

  // A:= A^h * B
  void expMul(Buffer<Word>& A, u64 h, Buffer<Word>& B);

  // return A^(2^n)
  Words expExp2(const Words& A, u32 n);
  vector<Buffer<Word>> makeBufVector(u32 size);

  void clear(bool isPRP);

private:
  u32 getProofPower(u64 k);
  void doBigLog(u64 k, u64 res, bool checkOK, float secsPerIt, u64 nIters, u32 nErrors);
  enum WHICH_KERNEL {CARRYFUSED=0, MIDIN=1, MIDIN31=2, MIDIN61=3, TAIL=4, TAIL31=5, TAIL61=6, MIDOUT=7, MIDOUT31=8, MIDOUT61=9};
  [[nodiscard]] string regKey(enum WHICH_KERNEL which_kernel) const;
  string numRegisters(enum WHICH_KERNEL which_kernel);
  string amdRegisterOption(enum WHICH_KERNEL which_kernel, int override_regs);
  enum WHICH_KERNEL_TYPE {KFP=0, K31=1, K61=2, KALL=3};
  string kernelDefines(enum WHICH_KERNEL_TYPE which_kernel);
};

// Compute the size of an FFT/NTT data buffer depending on the FFT/NTT float/prime.  Size is returned in units of sizeof(double).
// Data buffers require extra space for padding.  We can probably tighten up the amount of extra memory allocated.
// The worst case seems to be !INPLACE, MIDDLE=4, PAD_SIZE=512.

#define MID_ADJUST(size,M,pad)                  (((pad) == 0 || (M) != 4) ? (size) : (size) * 5/4)
// INPLACE=1's middle.cl layout (SIZEBLK/SIZEW/SIZEM, 16-row swizzled blocks) needs only a hair over the
// unpadded size, not the flat 3*(N)/2 below -- MIDDLE * SIZEM (in native complex-pair units, converted to
// this macro's "N" double-equivalent units by the same *2 the unpadded size itself uses) is N + 2*M*(W+16).
// Verified as a safe upper bound (and within ~0.2-0.4% of the true requirement) by brute-force simulating
// every read/write address middle.cl computes, across several W/M/H/NW/NH combinations including M=1.
// PAD_ADJUST() when INPLACE=0 sizes buf1/buf2/buf3 from a table of fixed fractions of N keyed only on PAD,
// MIDDLE and INPLACE.  But the layout fftMiddleIn and fftMiddleOut write also depends on
// IN_WG/IN_SIZEX and OUT_WG/OUT_SIZEX: writeMiddleInLine lays down WIDTH/IN_SIZEX columns of
// SMALL_HEIGHT/(IN_WG/IN_SIZEX) chunks of MIDDLE*IN_WG elements, with a PAD_SIZE pad after every
// chunk and a BIG_PAD_SIZE pad after every column, so it needs
//    1 + PAD_SIZE/(MIDDLE*IN_WG) + BIG_PAD_SIZE/(MIDDLE*SMALL_HEIGHT*IN_SIZEX)
// times N, and writeMiddleOutLine the mirror image.  With MIDDLE=2, PAD=512, IN_WG=64 and IN_SIZEX=4 that is 1.5156
#define PAD_ADJUST(N,W,M,inplace,pad)           ((inplace) ? (N) + 2*(M)*((W)+16) : MID_ADJUST((pad) == 0 ? (N) : (pad) <= 128 ? 9*(N)/8 : (pad) <= 256 ? 5*(N)/4 : 16*(N)/10, M, pad))
// INPLACE=3 does not use PAD, so its pad holds INPLACE=3's ROWPAD, BLKPAD and MIDPAD (bytes, multiples of 256, see middle.cl) in units
// of 256 bytes.  Its layout of complex values of eb bytes takes (MIDDLE - 1) * SIZEM + WIDTH / TILE * SIZEW elements, at most the
// size below (TILE >= 8).
#define IP3_PADS(row,blk,mid)                   ((row) / 256 | (blk) / 256 << 6 | (mid) / 256 << 12)
#define IP3_ROWPAD(pad)                         (((pad) & 63) * 256)
#define IP3_BLKPAD(pad)                         (((pad) >> 6 & 63) * 256)
#define IP3_MIDPAD(pad)                         (((pad) >> 12) * 256)
#define IP3_DATA_SIZE(W,M,H,pad,eb)             (u64(M) * (u64(W) * ((H) * (eb) + IP3_ROWPAD(pad)) + (W) / 8 * IP3_BLKPAD(pad) + IP3_MIDPAD(pad)) / sizeof(double))
#define DATA_SIZE(W,M,H,inplace,pad,eb)         ((inplace) == 3 ? IP3_DATA_SIZE(W,M,H,pad,eb) : u64(PAD_ADJUST((W)*(M)*(H)*2, W, M, inplace, pad)) * (eb) / 16)
#define FP64_DATA_SIZE(W,M,H,inplace,pad)       DATA_SIZE(W,M,H,inplace,pad,2 * sizeof(double))
#define FP32_DATA_SIZE(W,M,H,inplace,pad)       DATA_SIZE(W,M,H,inplace,pad,2 * sizeof(float))
#define GF31_DATA_SIZE(W,M,H,inplace,pad)       DATA_SIZE(W,M,H,inplace,pad,2 * sizeof(uint))
#define GF61_DATA_SIZE(W,M,H,inplace,pad)       DATA_SIZE(W,M,H,inplace,pad,2 * sizeof(ulong))
#define TOTAL_DATA_SIZE(fft,W,M,H,ip64,ip32,pad) ((int)(fft).FFT_FP64 * FP64_DATA_SIZE(W,M,H,ip64,pad) + (int)(fft).FFT_FP32 * FP32_DATA_SIZE(W,M,H,ip32,pad) + \
                                                (int)(fft).NTT_GF31 * GF31_DATA_SIZE(W,M,H,ip32,pad) + (int)(fft).NTT_GF61 * GF61_DATA_SIZE(W,M,H,ip64,pad))
