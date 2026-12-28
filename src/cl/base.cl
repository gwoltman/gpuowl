// Copyright (C) Mihai Preda and George Woltman

#pragma once

#if defined(__clang__)
// The out-of-line copy of a function with a fully unrolled loop whose bounds depend on a parameter (e.g. fft_common's on callnum)
// cannot be unrolled; the inlined copies are.  Some ROCm versions warn about that copy on every compile.
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

#if WAVEFRONT_R2
/* Tunable paramaters for -ctune :

IN_WG, OUT_WG: 64, 128, 256. Default: 128.
IN_SIZEX, OUT_SIZEX: 4, 8, 16, 32. Default: 16.
UNROLL_W: 0, 1.  1 = fully unroll fft_WIDTH's radix loop (variants 0 and 1, FP32, NTTs), 0 = never unroll it.  Default: 1.
UNROLL_H: 0, 1.  Same for fft_HEIGHT.  Default: 1.
HOIST_W, HOIST_H: 0..3.  Limits how early the compiler may compute fft_WIDTH's / fft_HEIGHT's per-radix-step LDS addresses, twiddle loads
  and (variant 0) twiddle power chains.  Hoisting these to the start of the kernel can cost many VGPRs.  0 = compiler decides.
  1 = not before the start of their radix step (variant 2: their stage, i.e. after the previous shufl).
  2 = additionally, twiddle loads and power chains not before that step's butterflies (applied in tabMul and chainMul), and
      variant 2's next-stage preloads not before the point partial_tabMul / finish_tabMul issue them.
  3 = variant 2 only: additionally, load the cosines after the shufl instead of keeping them live across it.  Default: 0.
BCAST_SLOT_W, BCAST_SLOT_H: 0, 1.  Variant 2 only: 1 = broadcast the f > 1 twiddles through a private LDS slot (2*WG doubles per line,
  written before the first shufl) instead of the start of the shufl region, saving the 2 barriers around each f > 1 broadcast.
  Pays only where bar(WG) is a real barrier (WG > WAVEFRONT, e.g. nVidia, RDNA).  Default: 0.
*/

/* List of code-specific macros. These are set by the C++ host code or derived
EXP        the exponent
WIDTH
SMALL_HEIGHT
MIDDLE
CARRY_LEN
NW
NH
AMDGPU  : if this is an AMD GPU
NVIDIAGPU : if this is an nVidia GPU
HAS_ASM : set if we believe __asm() can be used for AMD GCN -- pretty much deprecated, we use amdgcn_builtins instead
HAS_PTX : set if we believe __asm() can be used for nVidia PTX

-- Derived from above:
BIG_HEIGHT == SMALL_HEIGHT * MIDDLE
ND         number of dwords == WIDTH * MIDDLE * SMALL_HEIGHT
NWORDS     number of words  == ND * 2
G_W        "group width"  == WIDTH / NW
G_H        "group height" == SMALL_HEIGHT / NH
*/
#else
/* Tunable parameters:

IN_WG, OUT_WG: 64, 128, 256. Default: 128.
IN_SIZEX, OUT_SIZEX: 4, 8, 16, 32. Default: 16.
UNROLL_W: 0, 1.  1 = fully unroll fft_WIDTH's radix loop (variants 0 and 1, FP32, NTTs), 0 = never unroll it.  Default: 1.
UNROLL_H: 0, 1.  Same for fft_HEIGHT.  Default: 1.
HOIST_W, HOIST_H: 0..3.  Limits how early the compiler may compute fft_WIDTH's / fft_HEIGHT's per-radix-step LDS addresses, twiddle loads
  and (variant 0) twiddle power chains.  Hoisting these to the start of the kernel can cost many VGPRs.  0 = compiler decides.
  1 = not before the start of their radix step (variant 2: their stage, i.e. after the previous shufl).
  2 = additionally, twiddle loads and power chains not before that step's butterflies (applied in tabMul and chainMul), and
      variant 2's next-stage preloads not before the point partial_tabMul / finish_tabMul issue them.
  3 = variant 2 only: additionally, load the cosines after the shufl instead of keeping them live across it.  Default: 0.
*/

/* List of code-specific macros. These are set by the C++ host code or derived
EXP        the exponent
WIDTH
SMALL_HEIGHT
MIDDLE
CARRY_LEN
NW
NH
AMDGPU  : if this is an AMD GPU
NVIDIAGPU : if this is an nVidia GPU
HAS_ASM : set if we believe __asm() can be used for AMD GCN -- pretty much deprecated, we use amdgcn_builtins instead
HAS_PTX : set if we believe __asm() can be used for nVidia PTX

-- Derived from above:
BIG_HEIGHT == SMALL_HEIGHT * MIDDLE
ND         number of dwords == WIDTH * MIDDLE * SMALL_HEIGHT
NWORDS     number of words  == ND * 2
G_W        "group width"  == WIDTH / NW
G_H        "group height" == SMALL_HEIGHT / NH
*/
#endif

#define STR(x) XSTR(x)
#define XSTR(x) #x

#pragma clang diagnostic ignored "-Wconstant-logical-operand"

#define OVERLOAD __attribute__((overloadable))

#pragma OPENCL FP_CONTRACT ON

#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

// 64-bit atomics are not used ATM
// #pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
// #pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable

#if DEBUG
#define assert(condition) if (!(condition)) { printf("assert(%s) failed at line %d\n", STR(condition), __LINE__ - 1); }
// __builtin_trap();
#else
#define assert(condition)
//__builtin_assume(condition)
#endif // DEBUG

#ifndef AMDGPU
#define AMDGPU 0
#endif
#ifndef NVIDIAGPU
#define NVIDIAGPU 0
#endif

#if NO_ASM
#define HAS_ASM 0
#define HAS_PTX 0
#elif AMDGPU
#define HAS_ASM 1
#define HAS_PTX 0
#elif NVIDIAGPU
#define HAS_ASM 0
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < CC
#define HAS_PTX __CUDA_ARCH__     // The CUDA shim fell back to an older compute_XY than the GPU: the PTX must be valid for it
#else
#define HAS_PTX CC     // C code computed the nVidia GPU's compute capability
#endif
#else
#define HAS_ASM 0
#define HAS_PTX 0
#endif

// Default is not adding -2 to results for LL
#if !defined(LL)
#define LL 0
#endif

// On Nvidia we need the old sync between groups in carryFused
#if !defined(OLD_FENCE) && !AMDGPU
#define OLD_FENCE 1
#endif

// The default is the in-place FFT data layout for nVidia GPUs and for wave32 AMD GPUs (RDNA, its AMD friendly layout 2),
// not in-place otherwise.  This must match the in_place default in clDefines() in Gpu.cpp.  (WAVEFRONT is from the host.)
#if !defined(INPLACE)
#if NVIDIAGPU
#define INPLACE 1
#elif AMDGPU && WAVEFRONT == 32
#define INPLACE 2
#else
#define INPLACE 0
#endif
#endif
#if !WAVEFRONT_R2
#if INPLACE < 0 || INPLACE > 3
#error INPLACE must be 0, 1, 2 or 3
#endif
// Hidden, for testing:  the in-place layout (1, 2 or 3) of the 64-bit data types (FP64, GF61) and of the 32-bit ones (FP32, GF31),
// INPLACE by default (Gpu.cpp passes them only in place).  INPLACE=0 cannot be split.
#if !defined(INPLACE64)
#define INPLACE64 INPLACE
#endif
#if !defined(INPLACE32)
#define INPLACE32 INPLACE
#endif
#if (INPLACE == 0) != (INPLACE64 == 0) || (INPLACE == 0) != (INPLACE32 == 0) || INPLACE64 > 3 || INPLACE32 > 3
#error INPLACE64 and INPLACE32 must be 1, 2 or 3 in place, else 0
#endif
#endif

// FFT variant is in 3 parts.  One digit for WIDTH, one digit for MIDDLE, one digit for HEIGHT.
// For WIDTH and HEIGHT there are 3 variants:
// 0   compute one trig, bcast, chainmul
// 1   if TABMUL_CHAIN, read one trig then chainmul
//     if !TABMUL_CHAIN, read all trigs, no chainmul
// 2   read all trigs in sin/cos format for more FMA
// Note: smaller numbers above do more F64 and are less accurate, larger numbers have more memory accesses and are more accurate
// For MIDDLE there are two variants:
// 0   full length chainmul
// 1   lots of computing trigs, very short chainmul for maximum accuracy.  FFT64 with a MIDDLE that is not a power of two:  a Good-Thomas
//     (PFA) middle, as the FP part of FFT6431 (the host defines PFA)
#define FFT_VARIANT_W    (FFT_VARIANT / 100)
#define FFT_VARIANT_M    (FFT_VARIANT % 100 / 10)
#define FFT_VARIANT_H    (FFT_VARIANT % 10)
#if FFT_VARIANT_W > 2
#error FFT_VARIANT_W must be between 0 and 2
#endif
#if WAVEFRONT_R2
#if FFT_VARIANT_M > 3
#error FFT_VARIANT_M must be between 0 and 3
#endif
#else
#if FFT_VARIANT_M > 1
#error FFT_VARIANT_M must be between 0 and 1
#endif
#endif
#if FFT_VARIANT_H > 2
#error FFT_VARIANT_H must be between 0 and 2
#endif
// C code ensures that only AMD and nVidia GPUs use FFT_VARIANT_W=0 and FFT_VARIANT_H=0.  However, this does not
// guarantee that the OpenCL compiler supports the necessary amdgcn builtins (AMD) or that the device is new enough
// for shfl.sync (nVidia, needs sm_30, i.e. HAS_PTX>=300).  If not, convert to variant one.
#if AMDGPU || NVIDIAGPU
#if (AMDGPU && (!defined(__has_builtin) || !__has_builtin(__builtin_amdgcn_mov_dpp) || !__has_builtin(__builtin_amdgcn_ds_swizzle) || !__has_builtin(__builtin_amdgcn_readfirstlane))) \
 || (NVIDIAGPU && HAS_PTX < 300)
#if FFT_VARIANT_W == 0
#warning Missing builtins for FFT_VARIANT_W=0, switching to FFT_VARIANT_W=1
#undef FFT_VARIANT_W
#define FFT_VARIANT_W 1
#endif
#if FFT_VARIANT_H == 0
#warning Missing builtins for FFT_VARIANT_H=0, switching to FFT_VARIANT_H=1
#undef FFT_VARIANT_H
#define FFT_VARIANT_H 1
#endif
#endif
#endif

// Shufl width in bytes (can be 4, 8, or 16).  See fftbase.cl.  Allow different shufl widths for fft_width and fft_height.
// Default is 8 bytes (one double).  Historically best for Radeon VII and TitanV.  This setting will affect how much LDS
// memory is needed which in turn may affect occupancy and thus performance.
#if !defined(SHUFL_BYTES_W)
#define SHUFL_BYTES_W 8
#endif
#if !defined(SHUFL_BYTES_H)
#define SHUFL_BYTES_H 8
#endif

// Shufl can pad (or swizzle) to avoid LDS bank conflicts.  See fftbase.cl.  You would think this option would be good (or bad)
// for both fft_width and fft_height, but the rocm optimizer is super-finicky.  Default to using LDS padding.
#if !defined(LDSPAD_W)
#define LDSPAD_W 1
#endif
#if !defined(LDSPAD_H)
#define LDSPAD_H 1
#endif

// By default, LDS access is not shared among workgroups.
#if !defined(LDSMUL_W)
#define LDSMUL_W 1
#endif
#if !defined(LDSMUL_H)
#define LDSMUL_H 1
#endif

#if !defined(TABMUL_CHAIN)
#define TABMUL_CHAIN 0
#endif
#if !defined(TABMUL_CHAIN31)
#define TABMUL_CHAIN31 0
#endif
#if !defined(TABMUL_CHAIN32)
#define TABMUL_CHAIN32 0
#endif
#if !defined(TABMUL_CHAIN61)
#define TABMUL_CHAIN61 0        // 1:  tabMul reads one twiddle and chains the others (raw tables, CMUL61WHERE's ones digit is ignored)
#endif
#if !WAVEFRONT_R2
// GF61 complex multiplies by a twiddle read from a table (cmulTwid in math.cl).  CMUL61 is how the tables store the twiddles:
//   ones digit, a twiddle read alone:                 0 as is (cmul), 1 times 4 (cmul4)
//   tens digit, a twiddle read with its Karatsuba terms:  0 as is (cmulPre), 1 b.x and the terms times 8 (cmulPre8),
//                                                     2 b.x and the terms times 4, the data doubled (cmulPre4, keeps mad64s)
// CMUL61WHERE picks, per table, whether its twiddles are read alone (digit 0) or with their Karatsuba terms (digit 1):
//   ones:  tabMul (fft_WIDTH, fft_HEIGHT);  tens:  middleMul, pfaRowMiddle;  hundreds:  middleMul2, pfaTwiddle(Inv).
// The tail line multipliers (TAIL_TRIGS61 >= 1) are always read alone.
#if !defined(CMUL61)
#if AMDGPU
#define CMUL61 20
#else
#define CMUL61 11
#endif
#endif
#if !defined(CMUL61WHERE)
#if AMDGPU
#define CMUL61WHERE 1           // Karatsuba terms from the table:  timed faster on AMD (PR #190)
#else
#define CMUL61WHERE 0
#endif
#endif
#define CMUL61_ONE (CMUL61 % 10)
#define CMUL61_K (CMUL61 / 10 % 10)
#define CMUL61_TAB (TABMUL_CHAIN61 != 1 && CMUL61WHERE % 10 != 0)
#define CMUL61_MID (!MIDDLE_CHAIN61 && CMUL61WHERE / 10 % 10 != 0)
#define CMUL61_MID2 (CMUL61WHERE / 100 % 10 != 0)
#endif
#if !defined(MODM31)
#if AMDGPU && WAVEFRONT == 32
#define MODM31 3      // Timed 1.5-2.8 % faster than 0 on an RX 7900 XTX.  Not on wave64 AMD:  on gfx906 it takes the 1K-wide carryFused of
                      // FFT6431 and FFT323161 past 128 VGPRs (occupancy 2 -> 1)
#else
#define MODM31 0
#endif
#endif

#if !defined(MIDDLE_CHAIN31)
#define MIDDLE_CHAIN31 0
#endif
#if !defined(MIDDLE_CHAIN61)
#define MIDDLE_CHAIN61 0
#endif

#if !defined(UNROLL_W)
#define UNROLL_W 1
#endif

#if !defined(UNROLL_H)
#define UNROLL_H 1
#endif

#if !defined(HOIST_W)
#define HOIST_W 0
#endif
#if WAVEFRONT_R2
#if !defined(HOIST_H)
#define HOIST_H 0
#endif

#if !defined(BCAST_SLOT_W)
#define BCAST_SLOT_W 0
#endif
#if !defined(BCAST_SLOT_H)
#define BCAST_SLOT_H 0
#endif
#else
#if !defined(HOIST_H)
#define HOIST_H 0
#endif
#endif

#if !defined(ZEROHACK_W)
#define ZEROHACK_W 1
#endif

#if !defined(ZEROHACK_H)
#define ZEROHACK_H 1
#endif

#if !defined(MULTI_Q)
#define MULTI_Q 0
#endif

#if !defined(L2_STRIPING)
#define L2_STRIPING 0
#endif

// Expected defines: EXP the exponent.
// WIDTH, SMALL_HEIGHT, MIDDLE.

#define BIG_HEIGHT (SMALL_HEIGHT * MIDDLE)
#define ND (WIDTH * BIG_HEIGHT)
#define NWORDS (ND * 2u)
#define NWORDS_IS_POWER_OF_TWO  !(NWORDS & (NWORDS - 1))

#if (NW != 4 && NW != 8) || (NH != 4 && NH != 8)
#error NW and NH must be passed in, expected value 4 or 8.
#endif

#define G_W (WIDTH / NW)
#define G_H (SMALL_HEIGHT / NH)

typedef int i32;
typedef uint u32;
typedef long i64;
typedef ulong u64;

// PFA: MIDDLE = PFA * PFA_M2, with PFA = 3, 7, 9 or 11 (also 5 and 15 without GF31) and PFA_M2 a power of two, on an NTT or hybrid type is done as a Good-Thomas
// prime-factor transform.  The ND pairs of words are split into PFA rows of PFA_L pairs by the Chinese remainder theorem: pair p is
// in row p % PFA at binary index p % PFA_L.  Each row is an ordinary power-of-two transform of WIDTH * PFA_M2 * SMALL_HEIGHT pairs
// (width, middle radix PFA_M2, height).  The radix-PFA between the rows (fftMiddleIn/Out) uses only a PFA-th root of unity, which
// lies in Z/pZ for both M31 and M61 (it is complex for the FP part of a hybrid, see below), and no twiddles.  The rows are stored in
// the stock MIDDLE layout: line g holds row g % PFA at binary line g % PFA_BH, i.e. at the binary indices x * PFA_BH + g % PFA_BH.
// Then the carry out of the pair at (x, g) goes to (x, g + 1), except that the lines at multiples of PFA_BH (like line 0) take their
// carries from column x - 1.  The NTT tail pairs each row with itself: line kx + PFA_TW*k3 (row frequency k3, kx < PFA_TW) pairs
// with (PFA_TW - kx) + PFA_TW*k3.
// The host passes PFA_LINV = PFA_L^-1 mod PFA and PFA_BHINV = PFA_BH^-1 mod PFA.
#if !defined(PFA)
#define PFA 0
#endif
#if PFA
#if WAVEFRONT_R2
#if (PFA != 3 && PFA != 5 && PFA != 7 && PFA != 9 && PFA != 11 && PFA != 15 && PFA != 21 && PFA != 25 && PFA != 33) || MIDDLE % PFA || ((MIDDLE / PFA) & (MIDDLE / PFA - 1))
#error PFA needs MIDDLE = 3, 5, 7, 9, 11, 15, 21, 25 or 33 times a power of two
#endif
#if NTT_GF31 && (PFA == 5 || PFA == 15 || PFA == 25)
#error PFA 5, 15 and 25 need a 5th root of unity, which GF(M31^2) does not have
#endif
#else
#if (PFA != 3 && PFA != 5 && PFA != 7 && PFA != 9 && PFA != 11 && PFA != 13 && PFA != 15) || MIDDLE % PFA || ((MIDDLE / PFA) & (MIDDLE / PFA - 1))
#error PFA needs MIDDLE = 3, 5, 7, 9, 11, 13 or 15 times a power of two
#endif
#if PFA == 13 && FFT_TYPE != 0                  // FFT64
#error PFA 13 is only for FFT64
#endif
#if NTT_GF31 && (PFA == 5 || PFA == 15)
#error PFA 5 and 15 need a 5th root of unity, which GF(M31^2) does not have
#endif
#endif
#define PFA_M2 (MIDDLE / PFA)                   // The power-of-two part of MIDDLE
#define PFA_BH (SMALL_HEIGHT * PFA_M2)          // The lines (BIG_HEIGHT) of a row
#define PFA_TW (WIDTH * PFA_M2)                 // The tail lines of a row
#define PFA_L (WIDTH * PFA_BH)                  // The pairs of a row
// The logical pair stored at column x of line g
u32 pfaPair(u32 x, u32 g) {
  u32 q = x * PFA_BH + g % PFA_BH;
  return q + PFA_L * ((g % PFA + PFA - q % PFA) * PFA_LINV % PFA);
}
// carryFused's thread lowMe holds the pairs at columns lowMe + i * G_W of its line.  Their rows (pfaPair's multiplier of PFA_L) differ by a
// compile-time step: moving G_W columns moves q by G_W * PFA_BH, so the row by -(G_W * PFA_BH % PFA) * PFA_LINV mod PFA.  pfaRow0 is the same
// for all i (the compiler computes it once), pfaRowI steps it without a runtime % PFA.
u32 pfaRow0(u32 lowMe, u32 g) { u32 q = lowMe * PFA_BH + g % PFA_BH; return (g % PFA + PFA - q % PFA) * PFA_LINV % PFA; }
u32 pfaRowI(u32 r0, u32 i) {
  u32 r = r0 + (PFA - i * (G_W * PFA_BH % PFA * PFA_LINV % PFA) % PFA) % PFA;
  return r >= PFA ? r - PFA : r;
}
// fftMiddleIn's u[m2 + PFA_M2*j] (line (m2 + PFA_M2*j) * SMALL_HEIGHT + y) is row (t + j * PFA_BH) % PFA, t = (m2*SMALL_HEIGHT + y) % PFA.
// pfaMiddleIn needs the rows in the order j * PFA_BH % PFA rotated by t, so readMiddleInLine loads u[m2 + PFA_M2*j] from the line of
// j - t * PFA_BHINV (mod PFA) instead of moving the registers around with selects afterwards.
u32 pfaInIndex(u32 i, u32 y) {
  u32 m2 = i % PFA_M2, j = i / PFA_M2;
  u32 tc = (m2 * SMALL_HEIGHT + y) % PFA * PFA_BHINV % PFA;
  return m2 + PFA_M2 * (j < tc ? j + PFA - tc : j - tc);
}
#if WAVEFRONT_R2
// PFA_LINEAR puts the rotation in the width-side memory layout.
// Logical carry order, transform coefficients and the tail layout stay unchanged.
#if PFA_LINEAR && INPLACE && WIDTH == 512 && SMALL_HEIGHT == 512 && (MIDDLE == 6 || MIDDLE == 7 || MIDDLE == 9)
#define MIDDLE_IN_INDEX(i, y) (i)
u32 pfaPhysicalRow(u32 g) {
  u32 m2 = g / SMALL_HEIGHT % PFA_M2;
  return m2 + PFA_M2 * (g % PFA * PFA_BHINV % PFA);
}
#define PFA_PHYSICAL_ROW(g) pfaPhysicalRow(g)
#else
#define MIDDLE_IN_INDEX(i, y) pfaInIndex(i, y)
#endif
#else
#define MIDDLE_IN_INDEX(i, y) pfaInIndex(i, y)
#endif
// Does line g take its carries from column x - 1 of the previous line?
bool pfaRotatedLine(u32 g) { return g % PFA_BH == 0; }
// The u line of the g-th tail pair, numbering the pairs kx = 0..PFA_TW/2-1 (or 1..PFA_TW/2-1 without the self-paired lines) of each k3.
u32 pfaTailLine(u32 g, bool withSelfPairs) {
  u32 n = withSelfPairs ? PFA_TW / 2 : PFA_TW / 2 - 1;
  return g / n * PFA_TW + g % n + (withSelfPairs ? 0 : 1);
}
u32 pfaTailPartner(u32 line) { u32 kx = line % PFA_TW; return line - kx + (kx ? PFA_TW - kx : PFA_TW / 2); }
// Where a tail line's trig values are, numbering the lines kx = 0..PFA_TW/2 of each k3 (see genSmallTrigComboGF61)
u32 pfaTailTrigIndex(u32 line) { return line / PFA_TW * (PFA_TW / 2 + 1) + line % PFA_TW; }
#define TAIL_PARTNER(line)      pfaTailPartner(line)
#define TAIL_TRIG_LINE(line)    pfaTailTrigIndex(line)
#define TAIL_SELF_PAIRED(line)  (!((line) % PFA_TW))  // Not "== 0": in preprocessed source (-save-temps) clang warns about if (((x) == 0))

// The FP side of a hybrid FFT/NTT (FP32 or FP64) uses the same layout, but its PFA-th root of unity is complex: the conjugate of
// row frequency k3 is PFA - k3, so the tail pairs line kx + PFA_TW*k3 with ((PFA_TW - kx) % PFA_TW) + PFA_TW*((PFA - k3) % PFA).
// Only row 0 pairs with itself (its lines 0 and PFA_TW/2, as the stock lines 0 and H/2).  The other lines kx = 0 pair element ky
// with element -ky of the partner line (offset by one, as the stock line 0), all the other pairs element ky with SMALL_HEIGHT-1-ky.
// With two tail kernels (TAIL_KERNELS 1 or 3) tailSquareZero does row 0's two self-paired lines and the (PFA-1)/2 pairs of
// kx = 0 lines, tailSquare the PFA_FP_TAIL_PAIRS other pairs.  With one kernel tailSquare does all H/2 pairs (pfaFpTailLineAll,
// see revLinePfa).  The tail's t^2 is w^k3 * v^(kx + PFA_TW*ky) with w the PFA-th and v the PFA_L-th root of unity, which is
// slowTrig_N(pfaFpTailTrigBase(line) + ky * WIDTH * MIDDLE).
#define PFA_FP_ZERO_GROUPS (2 + (PFA - 1) / 2)
#define PFA_FP_TAIL_PAIRS (PFA_TW / 2 - 1 + (PFA - 1) / 2 * (PFA_TW - 1))
u32 pfaFpTailLine(u32 g) {
  if (g < PFA_TW / 2 - 1) { return 1 + g; }
  g -= PFA_TW / 2 - 1;
  return (1 + g / (PFA_TW - 1)) * PFA_TW + 1 + g % (PFA_TW - 1);
}
// The u line of the g-th of all H/2 tail pairs, for the single-kernel FP tail (TAIL_KERNELS 0 or 2):  the PFA_FP_TAIL_PAIRS pairs of
// pfaFpTailLine first, numbered as there, then row 0's self-paired lines 0 and PFA_TW/2, then for each k3 = 1..(PFA-1)/2 the kx = 0
#if WAVEFRONT_R2
u32 pfaFpTailLineAll(u32 g) { return g < PFA_TW / 2 ? g : (1 + (g - PFA_TW / 2) / PFA_TW) * PFA_TW + (g - PFA_TW / 2) % PFA_TW; }
#else
// line of row k3.  With one or two kernels a pair has one group number, which is where its tail trig values are (see pfaTailTrig).
u32 pfaFpTailLineAll(u32 g) { return g < PFA_FP_TAIL_PAIRS ? pfaFpTailLine(g) : (g - PFA_FP_TAIL_PAIRS) * PFA_TW; }
// tailSquareZero's line of group which:  0 is line 0, 1..(PFA-1)/2 the kx = 0 lines of rows k3 = which, the last line PFA_TW/2
u32 pfaFpTailZeroLine(u32 which) { return which == PFA_FP_ZERO_GROUPS - 1 ? PFA_TW / 2 : which * PFA_TW; }
#endif
u32 pfaFpTailPartner(u32 line) { return (PFA - line / PFA_TW) % PFA * PFA_TW + (PFA_TW - line % PFA_TW) % PFA_TW; }
u32 pfaFpTailTrigBase(u32 line) { return (line / PFA_TW * PFA_L + PFA * (line % PFA_TW)) % ND; }
#else
// Stock tail: line pairs with H - line, lines 0 and H/2 pair with themselves (H = WIDTH * MIDDLE)
#define TAIL_PARTNER(line)      ((line) ? WIDTH * MIDDLE - (line) : WIDTH * MIDDLE / 2)
#define TAIL_TRIG_LINE(line)    (line)
#define TAIL_SELF_PAIRED(line)  (!(line))             // Not "== 0", see above
#define MIDDLE_IN_INDEX(i, y)   (i)
#endif
#if WAVEFRONT_R2

// 2 is a primitive q-th root of unity mod Mq, so the NWORDS-th root of two used by the IBDWT weights is 2^(NWORDS^-1 mod q).
// For a power-of-two NWORDS that is 2^(2^(q-1) / NWORDS) as 2^(q-1) == 1 mod q.  With PFA, NWORDS is PFA times a power of two
// and the host passes PFA_RINV61 = PFA^-1 mod 61 and PFA_RINV31 = PFA^-1 mod 31.
#if PFA
#define LOG2_ROOT_TWO61 ((u32) ((((1ULL << 60) / (NWORDS / PFA)) % 61) * PFA_RINV61 % 61))
#define LOG2_ROOT_TWO31 ((u32) ((((1ULL << 30) / (NWORDS / PFA)) % 31) * PFA_RINV31 % 31))
#else
#define LOG2_ROOT_TWO61 ((u32) (((1ULL << 60) / NWORDS) % 61))
#define LOG2_ROOT_TWO31 ((u32) (((1ULL << 30) / NWORDS) % 31))
#endif
// log2 of MIDDLE's share of the NTT's output scale.  With PFA the factor PFA is removed in fftMiddleOut, see pfaTwiddleInv, leaving PFA_M2.
#define LOG2_MIDDLE_NTT (PFA ? (MIDDLE / PFA == 8 ? 3 : MIDDLE / PFA == 4 ? 2 : MIDDLE / PFA == 2 ? 1 : 0) : MIDDLE == 1 ? 0 : MIDDLE == 2 ? 1 : MIDDLE == 4 ? 2 : MIDDLE == 8 ? 3 : 4)
#endif

// The host sets NO_FP64 for devices without cl_khr_fp64 (e.g. Mesa rusticl on AMD).  Such devices can still run the FFT types
// that have no FP64 data (M31+M61, M61, and the FP32 hybrids).  All uses of double must then be compiled out.
#if !defined(NO_FP64)
#define NO_FP64 0
#endif
#if NO_FP64 && FFT_FP64
#error FFT types with FP64 data need a device with cl_khr_fp64
#endif

// Data types for data stored in FFTs and NTTs during the transform
#if !NO_FP64
typedef double T;           // For historical reasons, classic FFTs using doubles call their data T and T2.
typedef double2 T2;         // A complex value using doubles in a classic FFT.
#else
typedef ulong T;            // Kernels also use T2 pointers as untyped buffers (and trig tables) for NTT data.  Without FP64,
typedef ulong2 T2;          // a same-size integer type stands in.
#endif
typedef float F;            // A classic FFT using floats.  Use typedefs F and F2.
typedef float2 F2;
typedef uint Z31;           // A value calculated mod M31.  For a GF(M31^2) NTT.
typedef uint2 GF31;         // A complex value using two Z31s.  For a GF(M31^2) NTT.
typedef ulong Z61;          // A value calculated mod M61.  For a GF(M61^2) NTT.
typedef ulong2 GF61;        // A complex value using two Z61s.  For a GF(M61^2) NTT.
//typedef ulong NCW;          // A value calculated mod 2^64 - 2^32 + 1.
//typedef ulong2 NCW2;        // A complex value using NCWs.  For a Nick Craig-Wood's insipred NTT using prime 2^64 - 2^32 + 1.

// Defines for the various supported FFTs/NTTs.  These match the enumeration in FFTConfig.h.  Sanity check for supported FFT/NTT.
#define FFT64           0
#define FFT3161         1
#define FFT3261         2
#define FFT61           3
#define FFT323161       4
#define FFT3231         50
#define FFT6431         51
#define FFT31           52
#define FFT32           53
#if WAVEFRONT_R2
// A radix-six Good-Thomas row permutation never changes the low index bit.
#if WIDTH == 512 && SMALL_HEIGHT == 512 && FFT_TYPE == FFT323161 && PFA == 3 && MIDDLE == 6
#define NTT_PARITY_TILE(mode) ((mode) == 5)
#else
#define NTT_PARITY_TILE(mode) 0
#endif
#define NTT_TILE_ROWS(mode) (NTT_PARITY_TILE(mode) ? MIDDLE / 2 : MIDDLE)

// Modes 1 and 2 retain their original meaning on radix seven. For the
// wavefront hybrids opt in with 3 (all complex rows) or 4 (one component at
// a time). Older tune files sometimes set 1 on these shapes when it was inert.
#if PFA == 7 && MIDDLE == 7
#define NTT_MIDDLE_TRANSPOSE(mode) (mode)
#elif WIDTH == 512 && SMALL_HEIGHT == 512 && ((FFT_TYPE == FFT3161 && MIDDLE == 8) || (FFT_TYPE == FFT323161 && PFA == 3 && MIDDLE == 6) || (FFT_TYPE == FFT3261 && PFA == 9 && MIDDLE == 9))
#define NTT_MIDDLE_TRANSPOSE(mode) ((mode) == 3 || NTT_PARITY_TILE(mode) ? 1 : (mode) == 4 ? 2 : 0)
#else
#define NTT_MIDDLE_TRANSPOSE(mode) 0
#endif

#endif
#if FFT_TYPE < 0 || (FFT_TYPE > 4 && FFT_TYPE < 50) || FFT_TYPE > 53
#error - unsupported FFT/NTT
#endif

// The FP64 and FP32 FFTs can save a few FP ops by applying half of the forward weights with FMAs in the first butterfly of fft_WIDTH.
// nVidia compilers are clever enough to do this automatically.  AMD's rocm compiler needs us to do this explicitly (see the fused
// weighting in each carryFused with an FP64 or FP32 part, and fft_common's use of it below).  Only wired up for fft_WIDTH's RADIX 4
// or 8 (fft4_skip1 / fft8_skip1 in fft4.cl / fft8.cl); not the 32-thread WIDTH=256 special case (WIDTH==256, NW==8, fft8_4-based).
#if !defined(FUSE_WEIGHT_BUTTERFLY)
#if AMDGPU && (FFT_FP64 || FFT_FP32) && !(WIDTH == 256 && NW == 8)
#define FUSE_WEIGHT_BUTTERFLY 1
#else
#define FUSE_WEIGHT_BUTTERFLY 0
#endif
#endif

// FUSE_WEIGHT_BUTTERFLY only applies to the FP64 and FP32 parts of an FFT.  A kernel with no FP part (an NTT, or a hybrid's NTT-only
// kernels) has no FP weights to fuse, so an explicit -use FUSE_WEIGHT_BUTTERFLY=1 has no effect there.
#if !FFT_FP64 && !FFT_FP32
#undef FUSE_WEIGHT_BUTTERFLY
#define FUSE_WEIGHT_BUTTERFLY 0
#endif

// Word and Word2 define the data type for FFT integers passed between the CPU and GPU.
#if WordSize == 8
typedef i64 Word;
typedef long2 Word2;
#elif WordSize == 4
typedef i32 Word;
typedef int2 Word2;
#else
error - unsupported integer WordSize
#endif

// Routine to create a pair
#if !NO_FP64
double2 OVERLOAD U2(double a, double b) { return (double2) (a, b); }
#endif
float2 OVERLOAD U2(float a, float b) { return (float2) (a, b); }
int2 OVERLOAD U2(int a, int b) { return (int2) (a, b); }
long2 OVERLOAD U2(i64 a, i64 b) { return (long2) (a, b); }
uint2 OVERLOAD U2(uint a, uint b) { return (uint2) (a, b); }
#if WAVEFRONT_R2
ulong2 OVERLOAD U2(unsigned long a, unsigned long b) { return (ulong2) ((ulong)a, (ulong)b); }              // Two versions dealing with longs to handle TAILTGF61 constant
#if !NO_INT128                // Without 128-bit integers (see KernelCompiler.cpp) there are no long long literals to handle
ulong2 OVERLOAD U2(unsigned long long a, unsigned long long b) { return (ulong2) ((ulong)a, (ulong)b); }
#endif
#else
ulong2 OVERLOAD U2(ulong a, ulong b) { return (ulong2) (a, b); }
#endif

// Other handy macros
#define RE(a) (a.x)
#define IM(a) (a.y)

#define P(x) global x * restrict
#define CP(x) const P(x)

// With INPLACE the host passes the same buffer as out and in of tailMul, fftMiddleIn, fftMiddleOut, tailSquare and carryFused.
// restrict on both is a lie, and a compiler that believes it (AMD Windows PAL/LC, RX 7700 XT) computes wrong multiplications.
// fftHin and fftW are launched with distinct buffers even then, so they keep restrict.  INPLACE=0 is unchanged: every pointer stays restrict.
// Reading and writing through one pointer would let the compiler share the address math, but that saving is tiny and can bloat registers.
#if INPLACE
#define PA_TM(x) global x *
#define PA_MI(x) global x *
#define PA_MO(x) global x *
#define PA_TS(x) global x *
#define PA_CF(x) global x *
#else
#define PA_TM(x) P(x)
#define PA_MI(x) P(x)
#define PA_MO(x) P(x)
#define PA_TS(x) P(x)
#define PA_CF(x) P(x)
#endif
#define CPA_TM(x) const PA_TM(x)
#define CPA_MI(x) const PA_MI(x)
#define CPA_MO(x) const PA_MO(x)
#define CPA_TS(x) const PA_TS(x)
#define CPA_CF(x) const PA_CF(x)
#define PA_HW(x) P(x)
#define CPA_HW(x) const PA_HW(x)

#define KERNEL(x) kernel __attribute__((reqd_work_group_size(x, 1, 1))) void

// AMD only: Gpu.cpp can pass -DAMD_WAVES_PER_EU=n (ask for at least n waves per SIMD) or -DAMD_NUM_VGPR=n (explicit VGPR count), either of which caps
// the kernel's VGPR usage.  Used to avoid the one-wave-per-SIMD occupancy cliff (more than 128 VGPRs on gfx9).  See Gpu::amdRegisterOption.
#if AMDGPU && defined(AMD_NUM_VGPR)
#define KERNEL_CAP(x) kernel __attribute__((reqd_work_group_size(x, 1, 1), amdgpu_num_vgpr(AMD_NUM_VGPR))) void
#elif AMDGPU && defined(AMD_WAVES_PER_EU)
#define KERNEL_CAP(x) kernel __attribute__((reqd_work_group_size(x, 1, 1), amdgpu_waves_per_eu(AMD_WAVES_PER_EU))) void
#else
#define KERNEL_CAP(x) KERNEL(x)
#endif

// ENABLE_RESTRICT=1 marks the trig and weight table pointers below as restrict.  That lets the compiler hoist their loads (on nVidia they become ld.global.nc),
// which is sometimes faster but can cost many more registers.  Off by default.
#ifndef ENABLE_RESTRICT
#define ENABLE_RESTRICT 0
#endif
#if ENABLE_RESTRICT
#define TABLE_RESTRICT restrict
#else
#define TABLE_RESTRICT
#endif

// For reasons unknown, loading trig values into nVidia's constant cache has terrible performance
#if AMDGPU
typedef constant const T2* TABLE_RESTRICT Trig;
typedef constant const T* TABLE_RESTRICT TrigSingle;
typedef constant const F2* TABLE_RESTRICT TrigFP32;
typedef constant const F* TABLE_RESTRICT TrigSingleFP32;
typedef constant const GF31* TABLE_RESTRICT TrigGF31;
typedef constant const GF61* TABLE_RESTRICT TrigGF61;
#else
typedef global const T2* TABLE_RESTRICT Trig;
typedef global const T* TABLE_RESTRICT TrigSingle;
typedef global const F2* TABLE_RESTRICT TrigFP32;
typedef global const F* TABLE_RESTRICT TrigSingleFP32;
typedef global const GF31* TABLE_RESTRICT TrigGF31;
typedef global const GF61* TABLE_RESTRICT TrigGF61;
#endif
// However, caching weights in nVidia's constant cache improves performance.
// Even better is to not pollute the constant cache with weights that are used only once.
// This requires two typedefs depending on how we want to use the BigTab pointer.
// For AMD we can declare BigTab as constant or global - it doesn't really matter.
#if !NO_FP64
typedef constant const double2* TABLE_RESTRICT ConstBigTab;
#endif
typedef constant const float2* TABLE_RESTRICT ConstBigTabFP32;
#if AMDGPU
#if !NO_FP64
typedef constant const double2* TABLE_RESTRICT BigTab;
#endif
typedef constant const float2* TABLE_RESTRICT BigTabFP32;
#if !WAVEFRONT_R2
typedef constant const u32* TABLE_RESTRICT NttWtTab;     // NTT_WEIGHT_TABLE, which the FP hybrids append to their BigTab
#endif
#else
#if !NO_FP64
typedef global const double2* TABLE_RESTRICT BigTab;
#endif
typedef global const float2* TABLE_RESTRICT BigTabFP32;
#if !WAVEFRONT_R2
typedef global const u32* TABLE_RESTRICT NttWtTab;
#endif
#endif

//
// nVidia GPUs have lots of different caching options for loads and stores.
// AMD GPUs have have far fewer options for loads and stores.
// These routines and macros let us try the different options.
//

// Basic load and store.  Presumably stored in all caches using a standard LRU algorithm.

#define LOAD(mem)        *(mem)
#define STORE(mem,val)   *(mem) = val

// Non-temporal load and store.

#if defined(__has_builtin) && __has_builtin(__builtin_nontemporal_load)
#define NTLOAD(mem)        __builtin_nontemporal_load(mem)
#else
#define NTLOAD           LOAD
#endif

#if defined(__has_builtin) && __has_builtin(__builtin_nontemporal_store)
#define NTSTORE(mem,val)   __builtin_nontemporal_store(val, mem)
#else
#define NTSTORE          STORE
#endif

// Routines for loading data from memory into the L2 cache but not the L1 cache.

#if HAS_PTX >= 200         // Cache hints requires sm_20 support or higher
T2 OVERLOAD L2LOAD(CP(T2) mem) {
  T2 retval;
  __asm("ld.global.cg.v2.f64  {%0, %1}, [%2];" : "=d"(retval.x), "=d"(retval.y) : "l"(mem));
  return retval;
}
T OVERLOAD L2LOAD(TrigSingle mem) {
  T retval;
  __asm("ld.global.cg.f64  %0, [%1];" : "=d"(retval) : "l"(mem));
  return retval;
}
F2 OVERLOAD L2LOAD(CP(F2) mem) {
  F2 retval;
  __asm("ld.global.cg.v2.f32  {%0, %1}, [%2];" : "=f"(retval.x), "=f"(retval.y) : "l"(mem));
  return retval;
}
F OVERLOAD L2LOAD(TrigSingleFP32 mem) {
  F retval;
  __asm("ld.global.cg.f32  %0, [%1];" : "=f"(retval) : "l"(mem));
  return retval;
}
i64 OVERLOAD L2LOAD(i64 *mem) {
  i64 retval;
  __asm("ld.global.cg.b64  %0, [%1];" : "=l"(retval) : "l"(mem));
  return retval;
}
GF61 OVERLOAD L2LOAD(TrigGF61 mem) {
  GF61 retval;
  __asm("ld.global.cg.v2.b64  {%0, %1}, [%2];" : "=l"(retval.x), "=l"(retval.y) : "l"(mem));
  return retval;
}
i32 OVERLOAD L2LOAD(i32 *mem) {
  i32 retval;
  __asm("ld.global.cg.b32  %0, [%1];" : "=r"(retval) : "l"(mem));
  return retval;
}
GF31 OVERLOAD L2LOAD(TrigGF31 mem) {
  GF31 retval;
  __asm("ld.global.cg.v2.b32  {%0, %1}, [%2];" : "=r"(retval.x), "=r"(retval.y) : "l"(mem));
  return retval;
}
#else
#define L2LOAD     LOAD
#endif

// Routines for storing to L2 cache bypassing L1 cache.

#if HAS_PTX >= 200        // Cache hints requires sm_20 support or higher
void OVERLOAD L2STORE(P(T2) mem, T2 val) {
  __asm("st.global.cg.v2.f64  [%0], {%1, %2};" : : "l"(mem), "d"(val.x), "d"(val.y));
}
void OVERLOAD L2STORE(P(F2) mem, F2 val) {
  __asm("st.global.cg.v2.f32  [%0], {%1, %2};" : : "l"(mem), "f"(val.x), "f"(val.y));
}
void OVERLOAD L2STORE(P(GF61) mem, GF61 val) {
  __asm("st.global.cg.v2.b64  [%0], {%1, %2};" : : "l"(mem), "l"(val.x), "l"(val.y));
}
void OVERLOAD L2STORE(P(GF31) mem, GF31 val) {
  __asm("st.global.cg.v2.b32  [%0], {%1, %2};" : : "l"(mem), "r"(val.x), "r"(val.y));
}
void OVERLOAD L2STORE(i64 *mem, i64 val) {
  __asm("st.global.cg.b64  [%0], %1;" : : "l"(mem), "l"(val));
}
void OVERLOAD L2STORE(i32 *mem, i32 val) {
  __asm("st.global.cg.b32  [%0], %1;" : : "l"(mem), "r"(val));
}
#else
#define L2STORE    STORE
#endif

// Routines for loading data from memory into the L1 and L2 caches, but cache line is marked evict first to limit cache pollution.

#if HAS_PTX >= 200         // Cache hints requires sm_20 support or higher
T2 OVERLOAD EFLOAD(CP(T2) mem) {
  T2 retval;
  __asm("ld.global.cs.v2.f64  {%0, %1}, [%2];" : "=d"(retval.x), "=d"(retval.y) : "l"(mem));
  return retval;
}
T OVERLOAD EFLOAD(TrigSingle mem) {
  T retval;
  __asm("ld.global.cs.f64  %0, [%1];" : "=d"(retval) : "l"(mem));
  return retval;
}
F2 OVERLOAD EFLOAD(CP(F2) mem) {
  F2 retval;
  __asm("ld.global.cs.v2.f32  {%0, %1}, [%2];" : "=f"(retval.x), "=f"(retval.y) : "l"(mem));
  return retval;
}
F OVERLOAD EFLOAD(TrigSingleFP32 mem) {
  F retval;
  __asm("ld.global.cs.f32  %0, [%1];" : "=f"(retval) : "l"(mem));
  return retval;
}
i64 OVERLOAD EFLOAD(i64 *mem) {
  i64 retval;
  __asm("ld.global.cs.b64  %0, [%1];" : "=l"(retval) : "l"(mem));
  return retval;
}
GF61 OVERLOAD EFLOAD(TrigGF61 mem) {
  GF61 retval;
  __asm("ld.global.cs.v2.b64  {%0, %1}, [%2];" : "=l"(retval.x), "=l"(retval.y) : "l"(mem));
  return retval;
}
i32 OVERLOAD EFLOAD(i32 *mem) {
  i32 retval;
  __asm("ld.global.cs.b32  %0, [%1];" : "=r"(retval) : "l"(mem));
  return retval;
}
GF31 OVERLOAD EFLOAD(TrigGF31 mem) {
  GF31 retval;
  __asm("ld.global.cs.v2.b32  {%0, %1}, [%2];" : "=r"(retval.x), "=r"(retval.y) : "l"(mem));
  return retval;
}
#else
#define EFLOAD    LOAD
#endif

// Routines for storing to L1 and L2 caches with cache line marked evict first.

#if HAS_PTX >= 200        // Cache hints requires sm_20 support or higher
void OVERLOAD EFSTORE(P(T2) mem, T2 val) {
  __asm("st.global.cs.v2.f64  [%0], {%1, %2};" : : "l"(mem), "d"(val.x), "d"(val.y));
}
void OVERLOAD EFSTORE(P(F2) mem, F2 val) {
  __asm("st.global.cs.v2.f32  [%0], {%1, %2};" : : "l"(mem), "f"(val.x), "f"(val.y));
}
void OVERLOAD EFSTORE(P(GF61) mem, GF61 val) {
  __asm("st.global.cs.v2.b64  [%0], {%1, %2};" : : "l"(mem), "l"(val.x), "l"(val.y));
}
void OVERLOAD EFSTORE(P(GF31) mem, GF31 val) {
  __asm("st.global.cs.v2.b32  [%0], {%1, %2};" : : "l"(mem), "r"(val.x), "r"(val.y));
}
void OVERLOAD EFSTORE(i64 *mem, i64 val) {
  __asm("st.global.cs.b64  [%0], %1;" : : "l"(mem), "l"(val));
}
void OVERLOAD EFSTORE(i32 *mem, i32 val) {
  __asm("st.global.cs.b32  [%0], %1;" : : "l"(mem), "r"(val));
}
#else
#define EFSTORE   STORE
#endif

// Routines for loading a value and marking it for "last use".

#if HAS_PTX >= 200         // Cache hints requires sm_20 support or higher
T2 OVERLOAD LULOAD(Trig mem) {
  T2 retval;
  __asm("ld.global.lu.v2.f64  {%0, %1}, [%2];" : "=d"(retval.x), "=d"(retval.y) : "l"(mem));
  return retval;
}
T OVERLOAD LULOAD(TrigSingle mem) {
  T retval;
  __asm("ld.global.lu.f64  %0, [%1];" : "=d"(retval) : "l"(mem));
  return retval;
}
F2 OVERLOAD LULOAD(TrigFP32 mem) {
  F2 retval;
  __asm("ld.global.lu.v2.f32  {%0, %1}, [%2];" : "=f"(retval.x), "=f"(retval.y) : "l"(mem));
  return retval;
}
F OVERLOAD LULOAD(TrigSingleFP32 mem) {
  F retval;
  __asm("ld.global.lu.f32  %0, [%1];" : "=f"(retval) : "l"(mem));
  return retval;
}
i64 OVERLOAD LULOAD(i64 *mem) {
  i64 retval;
  __asm("ld.global.lu.b64  %0, [%1];" : "=l"(retval) : "l"(mem));
  return retval;
}
GF61 OVERLOAD LULOAD(TrigGF61 mem) {
  GF61 retval;
  __asm("ld.global.lu.v2.b64  {%0, %1}, [%2];" : "=l"(retval.x), "=l"(retval.y) : "l"(mem));
  return retval;
}
i32 OVERLOAD LULOAD(i32 *mem) {
  i32 retval;
  __asm("ld.global.lu.b32  %0, [%1];" : "=r"(retval) : "l"(mem));
  return retval;
}
GF31 OVERLOAD LULOAD(TrigGF31 mem) {
  GF31 retval;
  __asm("ld.global.lu.v2.b32  {%0, %1}, [%2];" : "=r"(retval.x), "=r"(retval.y) : "l"(mem));
  return retval;
}
#else
#define LULOAD    LOAD
#endif

// Routines for loading a read-only value and placing it in the non-coherent texture cache.

#if HAS_PTX >= 500         // Texture cache requires sm_50 support or higher
T2 OVERLOAD NCLOAD(Trig mem) {
  T2 retval;
  __asm("ld.global.nc.v2.f64  {%0, %1}, [%2];" : "=d"(retval.x), "=d"(retval.y) : "l"(mem));
  return retval;
}
T OVERLOAD NCLOAD(TrigSingle mem) {
  T retval;
  __asm("ld.global.nc.f64  %0, [%1];" : "=d"(retval) : "l"(mem));
  return retval;
}
F2 OVERLOAD NCLOAD(TrigFP32 mem) {
  F2 retval;
  __asm("ld.global.nc.v2.f32  {%0, %1}, [%2];" : "=f"(retval.x), "=f"(retval.y) : "l"(mem));
  return retval;
}
F OVERLOAD NCLOAD(TrigSingleFP32 mem) {
  F retval;
  __asm("ld.global.nc.f32  %0, [%1];" : "=f"(retval) : "l"(mem));
  return retval;
}
i64 OVERLOAD NCLOAD(i64 *mem) {
  i64 retval;
  __asm("ld.global.nc.b64  %0, [%1];" : "=l"(retval) : "l"(mem));
  return retval;
}
GF61 OVERLOAD NCLOAD(TrigGF61 mem) {
  GF61 retval;
  __asm("ld.global.nc.v2.b64  {%0, %1}, [%2];" : "=l"(retval.x), "=l"(retval.y) : "l"(mem));
  return retval;
}
i32 OVERLOAD NCLOAD(i32 *mem) {
  i32 retval;
  __asm("ld.global.nc.b32  %0, [%1];" : "=r"(retval) : "l"(mem));
  return retval;
}
GF31 OVERLOAD NCLOAD(TrigGF31 mem) {
  GF31 retval;
  __asm("ld.global.nc.v2.b32  {%0, %1}, [%2];" : "=r"(retval.x), "=r"(retval.y) : "l"(mem));
  return retval;
}
#else
#define NCLOAD    LOAD
#endif

// Routines for loading data from memory into the L1 and L2 caches.  This should be same as the default LOAD macro.

#if HAS_PTX >= 200         // Cache hints requires sm_20 support or higher
T2 OVERLOAD CALOAD(CP(T2) mem) {
  T2 retval;
  __asm("ld.global.ca.v2.f64  {%0, %1}, [%2];" : "=d"(retval.x), "=d"(retval.y) : "l"(mem));
  return retval;
}
T OVERLOAD CALOAD(TrigSingle mem) {
  T retval;
  __asm("ld.global.ca.f64  %0, [%1];" : "=d"(retval) : "l"(mem));
  return retval;
}
F2 OVERLOAD CALOAD(CP(F2) mem) {
  F2 retval;
  __asm("ld.global.ca.v2.f32  {%0, %1}, [%2];" : "=f"(retval.x), "=f"(retval.y) : "l"(mem));
  return retval;
}
F OVERLOAD CALOAD(TrigSingleFP32 mem) {
  F retval;
  __asm("ld.global.ca.f32  %0, [%1];" : "=f"(retval) : "l"(mem));
  return retval;
}
i64 OVERLOAD CALOAD(i64 *mem) {
  i64 retval;
  __asm("ld.global.ca.b64  %0, [%1];" : "=l"(retval) : "l"(mem));
  return retval;
}
GF61 OVERLOAD CALOAD(TrigGF61 mem) {
  GF61 retval;
  __asm("ld.global.ca.v2.b64  {%0, %1}, [%2];" : "=l"(retval.x), "=l"(retval.y) : "l"(mem));
  return retval;
}
i32 OVERLOAD CALOAD(i32 *mem) {
  i32 retval;
  __asm("ld.global.ca.b32  %0, [%1];" : "=r"(retval) : "l"(mem));
  return retval;
}
GF31 OVERLOAD CALOAD(TrigGF31 mem) {
  GF31 retval;
  __asm("ld.global.ca.v2.b32  {%0, %1}, [%2];" : "=r"(retval.x), "=r"(retval.y) : "l"(mem));
  return retval;
}
#else
#define CALOAD    LOAD
#endif

//
//  These macros map various types of data accesses to one of the load/store routines above
//

// Routines for loading/storing FFT data.  Lots of data, kernels read it once, write it once.  If possible, data should not be written to L1 cache.
// If L2 cache is "small", we should look for ways to prioritize keeping data that is re-used in the L2 cache.

#if WAVEFRONT_R2
// Research: independently choose existing coherent load helpers for each
// single-field branch. Mixed carry and every store/root/carry load are unchanged.
#if (FIELD_LOAD31 && (FIELD_LOAD31 < 2 || FIELD_LOAD31 > 4)) || (FIELD_LOAD61 && (FIELD_LOAD61 < 2 || FIELD_LOAD61 > 4))
#error FIELD_LOAD31 and FIELD_LOAD61 must be 0 (inherit) or 2, 3, 4
#endif
#if !FFT_FP64 && !FFT_FP32 && NTT_GF31 && !NTT_GF61 && FIELD_LOAD31
#define FFTLOAD_TYPE     FIELD_LOAD31
#elif !FFT_FP64 && !FFT_FP32 && NTT_GF61 && !NTT_GF31 && FIELD_LOAD61
#define FFTLOAD_TYPE     FIELD_LOAD61
#else
#define FFTLOAD_TYPE     LOADS % 10
#endif
#else
#define FFTLOAD_TYPE     LOADS % 10
#endif
#define CSLOAD_TYPE      (LOADS / 10) % 10
#define TFLOAD_TYPE      (LOADS / 100) % 10
#define TSLOAD_TYPE      (LOADS / 1000) % 10
#define TOLOAD_TYPE      (LOADS / 10000) % 10

#define FFTSTORE_TYPE     STORES % 10
#define CSSTORE_TYPE      (STORES / 10) % 10

#if FFTLOAD_TYPE == 1
#define FFTLOAD    NTLOAD
#elif FFTLOAD_TYPE == 2
#define FFTLOAD    L2LOAD
#elif FFTLOAD_TYPE == 3
#define FFTLOAD    EFLOAD
#elif FFTLOAD_TYPE == 4
#define FFTLOAD    LULOAD
#elif FFTLOAD_TYPE == 5
#define FFTLOAD    NCLOAD
#else
#define FFTLOAD    LOAD
#endif

#if WAVEFRONT_R2
#if FFTSTORE_TYPE == 1
#define FFTSTORE   NTSTORE
#elif FFTSTORE_TYPE == 2
#define FFTSTORE   L2STORE
#elif FFTSTORE_TYPE == 3
#define FFTSTORE   EFSTORE
#else
#define FFTSTORE   STORE
#endif
#else
#if FFTSTORE_TYPE == 1
#define FFTSTORE   NTSTORE
#elif FFTSTORE_TYPE == 2
#define FFTSTORE   L2STORE
#elif FFTSTORE_TYPE == 3
#define FFTSTORE   EFSTORE
#else
#define FFTSTORE   STORE
#endif

// Routine for loading read-only FFT data that is read once per use (tailMul multipliers and P-1 stage 2's table operands).
// For now, this is not -tune'd.  These loads ought to behave identically to use once carry shuttle loads, thus the use of CSLOAD_TYPE below.

#if CSLOAD_TYPE == 1
#define FFT_RO_LOAD    NTLOAD
#elif CSLOAD_TYPE == 2
#define FFT_RO_LOAD    L2LOAD
#elif CSLOAD_TYPE == 3
#define FFT_RO_LOAD    EFLOAD
#elif CSLOAD_TYPE == 4
#define FFT_RO_LOAD    LULOAD
#elif CSLOAD_TYPE == 5
#define FFT_RO_LOAD    NCLOAD
#else
#define FFT_RO_LOAD    LOAD
#endif
#endif

// Routines for loading and storing carryShuttle data.  CarryFused writes the carryShuttle once, and reads it once.  The data is never used again.
// If possible, data should not be written to L1 cache and not written to memory after it is read.

#if CSLOAD_TYPE == 1
#define CSLOAD    NTLOAD
#elif CSLOAD_TYPE == 2
#define CSLOAD    L2LOAD
#elif CSLOAD_TYPE == 3
#define CSLOAD    EFLOAD
#elif CSLOAD_TYPE == 4
#define CSLOAD    LULOAD
#elif CSLOAD_TYPE == 5
#define CSLOAD    NCLOAD
#else
#define CSLOAD    LOAD
#endif

#if CSSTORE_TYPE == 1
#define CSSTORE   NTSTORE
#elif CSSTORE_TYPE == 2
#define CSSTORE   L2STORE
#elif CSSTORE_TYPE == 3
#define CSSTORE   EFSTORE
#else
#define CSSTORE   STORE
#endif

// Routines for loading trig data that is frequently reused.  If possible, data should saved in L1 and L2 caches and perhaps marked evict last.
// TF stands for "Trig Frequently reused".  It is highly unlikely that any option other than the default LOAD makes sense.

#if TFLOAD_TYPE == 1
#define TFLOAD    NTLOAD
#elif TFLOAD_TYPE == 2
#define TFLOAD    L2LOAD
#elif TFLOAD_TYPE == 3
#define TFLOAD    EFLOAD
#elif TFLOAD_TYPE == 4
#define TFLOAD    LULOAD
#elif TFLOAD_TYPE == 5
#define TFLOAD    NCLOAD
#else
#define TFLOAD    LOAD
#endif

// Routines for loading trig data that is used once but is smaller than a cache line.  The rest of the cache line will be needed soon.
// If possible, data should be saved in L1(?) and L2 caches and perhaps marked evict first.
// TS stands for "Trig Several reuses".

#if TSLOAD_TYPE == 1
#define TSLOAD    NTLOAD
#elif TSLOAD_TYPE == 2
#define TSLOAD    L2LOAD
#elif TSLOAD_TYPE == 3
#define TSLOAD    EFLOAD
#elif TSLOAD_TYPE == 4
#define TSLOAD    LULOAD
#elif TSLOAD_TYPE == 5
#define TSLOAD    NCLOAD
#else
#define TSLOAD    LOAD
#endif

// Routines for loading trig data that is used once and is a cache line or larger.
// If possible, data should saved in L2 caches if the L2 cache is very large.
// TO stands for "Trig used Once".

#if TOLOAD_TYPE == 1
#define TOLOAD    NTLOAD
#elif TOLOAD_TYPE == 2
#define TOLOAD    L2LOAD
#elif TOLOAD_TYPE == 3
#define TOLOAD    EFLOAD
#elif TOLOAD_TYPE == 4
#define TOLOAD    LULOAD
#elif TOLOAD_TYPE == 5
#define TOLOAD    NCLOAD
#else
#define TOLOAD    LOAD
#endif

// Prefetch macros.  Unused at present, I tried using them in fftMiddleInGF61 on a 5080 with no benefit.
void PREFETCHL1(const __global void *addr) {
#if HAS_PTX >= 200         // Prefetch instruction requires sm_20 support or higher
  __asm("prefetch.global.L1  [%0];" : : "l"(addr));
#endif
}
void PREFETCHL2(const __global void *addr) {
#if HAS_PTX >= 200         // Prefetch instruction requires sm_20 support or higher
  __asm("prefetch.global.L2  [%0];" : : "l"(addr));
#endif
}

// On "classic" AMD GCN GPUs such as Radeon VII, the wavefront size is always 64. On RDNA GPUs the wavefront can
// be configured to be either 64 or 32 (ROCm OpenCL uses 32). On AMD this comes from the host's query of
// CL_DEVICE_WAVEFRONT_WIDTH_AMD (Gpu.cpp) rather than being guessed here -- see the FAST_BARRIER comment below
// for why a guess based on compiler-predefined macros was tried and abandoned. On Nvidia GPUs the wavefront
// size is 32. This is a fallback for whenever the host did not provide a value.
#if !WAVEFRONT
#if AMDGPU
#define WAVEFRONT 64
#else
#define WAVEFRONT 32
#endif
#endif

#ifndef AMD_BARRIER_NO_WAIT
#define AMD_BARRIER_NO_WAIT 0
#endif

// FAST_BARRIER replaces barrier(CLK_LOCAL_MEM_FENCE) with barrier(0), a bare s_barrier on AMD.  That is only safe where the
// compiler puts an "s_waitcnt lgkmcnt(0)" (wait for outstanding LDS accesses) in front of every s_barrier by itself: GCN up
// to gfx908/gfx90c, running in their native 64-wide wavefront.  RDNA parts run wave32 under ROCm's OpenCL compiler (even
// though the hardware supports wave64 too) -- caught here by WAVEFRONT != 64.  gfx90a and gfx94x/gfx95x (CDNA2/CDNA3) are
// *also* natively wave64 but have the same "back-off" barrier that does not wait as RDNA, so WAVEFRONT alone cannot tell
// them apart from gfx906 -- the host passes AMD_BARRIER_NO_WAIT=1 there instead, from a device-name check (Gpu.cpp).
// This used to be a defined(__gfx906__)-style compiler-macro check instead of a host-queried WAVEFRONT/name check:
// verified empirically (an #error probe compiled through gpuowl's real OpenCL runtime, not a standalone clang invocation)
// that those macros are not defined at all on at least one ROCm version's actual compile path (comgr's OpenCL JIT), which
// silently forced FAST_BARRIER off on every AMD GPU including the ones, like gfx906, it was supposed to stay on for.
// Do not go back to compiler-macro detection here.
#ifndef FAST_BARRIER
#define FAST_BARRIER 0      // Default to the safe case, FAST_BARRIER is risky!
#endif
#if FAST_BARRIER && AMDGPU && (WAVEFRONT != 64 || AMD_BARRIER_NO_WAIT)
#undef FAST_BARRIER
#define FAST_BARRIER 0
#endif

// Force divergent threads in a warp to converge.  AMD GCN does not require this, all threads in a WAVEFRONT operate in lockstep.  Early CUDA versions did also.
// The sync is needed in cases where one thread is setting a flag or state on behalf of all the threads in a WAVEFRONT.  For example, carryFused has thread 0 set
// the carries-are-ready flag on behalf of all 32 threads in a warp.
void sync(void) {
#if HAS_PTX >= 600         // bar.warp.sync requires sm_60 support or higher
  __asm("bar.warp.sync 0xffffffff;" : : );
#endif
}

// Create a barrier across all threads.  Primarily used to coordinate access to local memory.
// A local memory fence is optional.  This is a DANGEROUS practice!!
// On Radeon VII and Radeon PRO VII barrier with no local memory fence works (in most cases -- see barFence routine) and is much faster.
// On nVidia hardware, a barrier instruction automatically creates a local memory fence.
// Hardware from other vendors and other AMD GPUs has not been thoroughly researched.  The FAST_BARRIER option allows selecting the faster path when it works.
void OVERLOAD bar(void) {
  barrier(FAST_BARRIER ? 0 : CLK_LOCAL_MEM_FENCE);
}

// Create a barrier across all threads.  Like bar(), primarily used to coordinate access to local memory.
// However a local memory fence is NOT optional, guaranteeing safe behavior.
// On Radeon VII and Radeon PRO VII barrier it was discoverred that 4 byte shufls in shufl.cl required a local memory barrier.
// My theory is something like 8-byte writes store LSW, then MSW.  An 8-byte read accesses LSW first, with the write of MSW giving just
// enough cushion for the read of LSW to be safe.  That cushion disappears with 4-byte writes and reads.  Alas, that theory does not
// hold up in real practice.
void OVERLOAD barFence(void) {
  barrier(CLK_LOCAL_MEM_FENCE);
}

// A barrier over this thread's sub-workgroup of WG threads, one of numWG (at most 4) in the block, as a PTX named barrier:  ids 1..numWG,
// as barrier 0 is bar()'s.  WG must be a multiple of 32.  In the CUDA build the id is an immediate under a predicate:  an id in a register
// makes ptxas reserve all 16 hardware barriers, which on sm_120 leaves room for one block per SM (why register bar.sync was "horribly slow
// on an RTX 5070Ti"), and a branch per id splits the code into basic blocks.  nVidia's OpenCL hangs on the predicated form (TITAN V,
// driver 580) and miscompiled the branch form, so OpenCL keeps the id in a register.
#if WAVEFRONT_R2
#if GROUP_SYNC && CUDA_BACKEND && HAS_PTX>=1200 && WIDTH==512 && SMALL_HEIGHT==512 && (MIDDLE==6 || MIDDLE==7 || MIDDLE==9)
  #undef ENABLE_SUBBARRIER
  #if (NTT_GF61 && FFT_FP32 && (GROUP_SYNC&1)) || (NTT_GF61 && !FFT_FP32 && (GROUP_SYNC&2)) || (!NTT_GF61 && (GROUP_SYNC&4))
    #define ENABLE_SUBBARRIER ((GROUP_SYNC&8) ? 1 : 2)
  #else
    #define ENABLE_SUBBARRIER 0
  #endif
#endif
#endif
#if HAS_PTX >= 200         // bar.sync with thread count requires sm_20 support or higher
void subBarrier(const u32 numWG, const u32 WG) {
  u32 const grp = get_local_id(0) / WG;
#if !CUDA_BACKEND
  __asm volatile("bar.sync %0, %1;" : : "r"(grp + 1), "n"(WG) : "memory");
#else
#if WAVEFRONT_R2
  // CUDA PTX bar.sync implies .aligned. Each warp participates
  // in just one numbered barrier here. Use barrier.sync without
  // .aligned at the literal IDs to allow independently arriving
  // warps while keeping the number of reserved barriers small.
#if HAS_PTX>=700
#define PRPLL_SUB_SYNC "barrier.sync"
#else
#define PRPLL_SUB_SYNC "bar.sync"
#endif
  if (numWG <= 2) {
    __asm volatile("{.reg .pred %%p;\n\t"
                   " setp.eq.u32 %%p, %0, 0;\n\t"
                   " @%%p " PRPLL_SUB_SYNC " 1, %1;\n\t"
                   " @!%%p " PRPLL_SUB_SYNC " 2, %1;}"
#else
  if (numWG <= 2) {
    __asm volatile("{.reg .pred %%p;\n\t"
                   " setp.eq.u32 %%p, %0, 0;\n\t"
                   " @%%p bar.sync 1, %1;\n\t"
                   " @!%%p bar.sync 2, %1;}"
#endif
                   : : "r"(grp), "n"(WG) : "memory");
  } else {
    __asm volatile("{.reg .pred %%p0, %%p1, %%p2, %%p3;\n\t"
                   " setp.eq.u32 %%p0, %0, 0;\n\t"
                   " setp.eq.u32 %%p1, %0, 1;\n\t"
                   " setp.eq.u32 %%p2, %0, 2;\n\t"
                   " setp.eq.u32 %%p3, %0, 3;\n\t"
#if WAVEFRONT_R2
                   " @%%p0 " PRPLL_SUB_SYNC " 1, %1;\n\t"
                   " @%%p1 " PRPLL_SUB_SYNC " 2, %1;\n\t"
                   " @%%p2 " PRPLL_SUB_SYNC " 3, %1;\n\t"
                   " @%%p3 " PRPLL_SUB_SYNC " 4, %1;}"
                   : : "r"(grp), "n"(WG) : "memory");
  }
#undef PRPLL_SUB_SYNC
#else
                   " @%%p0 bar.sync 1, %1;\n\t"
                   " @%%p1 bar.sync 2, %1;\n\t"
                   " @%%p2 bar.sync 3, %1;\n\t"
                   " @%%p3 bar.sync 4, %1;}"
                   : : "r"(grp), "n"(WG) : "memory");
  }
#endif
#endif
}
#endif

// Create a barrier across a subset of threads OR across all threads if that is faster.
// Again, the local memory fence is optional controlled by the FAST_BARRIER setting.
// At this point in time, only nVidia GPUs support creating a barrier across a subset of threads.
void OVERLOAD bar(const u32 WG) {
  // A group no larger than a wavefront can skip the barrier only where the hardware really does run a whole
  // wavefront in lock-step.  AMD GCN does, and so did nVidia before Volta.  Volta and later do not:
  // Independent Thread Scheduling lets the threads of a warp drift apart, and every caller of bar(WG)
  // exchanges data through LDS right afterwards, so the warp has to be reconverged and its LDS traffic
  // ordered -- which is what sync() plus the fence do, for a fraction of the cost of a barrier.  Anything
  // else (Intel, a CPU device under POCL) offers no lock-step guarantee at all: use a real barrier there.
  if (WG <= WAVEFRONT) {
#if HAS_PTX >= 600         // bar.warp.sync requires sm_60 or higher; ITS arrived in sm_70
    sync();
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return;
#elif AMDGPU || HAS_PTX >= 200
    if (!FAST_BARRIER) mem_fence(CLK_LOCAL_MEM_FENCE);
    return;
#endif
  }
  // A full barrier, not subBarrier:  on an RTX 5080 syncing only the sub-workgroup was slower (carryFused with WMUL=2 +2.5%, the double-wide
  // tailSquare +2%), probably as the sub-workgroups' memory accesses drift apart.  Callers also pass thread counts that change from call to
  // call (updateStats), which fixed named barrier ids cannot follow:  that crashed with an illegal instruction.
  bar();
}

// Like bar(WG), except a local memory fence is NOT optional, guaranteeing safe behavior.
void OVERLOAD barFence(const u32 WG) {
  // Catch the one case where regular bar(WG) can skip the local memory fence
  if (WG <= WAVEFRONT) {
#if AMDGPU || (HAS_PTX >= 200 && HAS_PTX < 600)
    mem_fence(CLK_LOCAL_MEM_FENCE);
    return;
#endif
  }
  bar(WG);
}

// Like bar(WG), for code where the block holds numWG independent sub-workgroups of WG threads, each with an LDS region of its own (carryFused
// with WMUL > 1, the double-wide tailSquare/tailMul).  With the hidden -use ENABLE_SUBBARRIER on nVidia, sync only this thread's sub-workgroup
// (see subBarrier) instead of the whole block:  ENABLE_SUBBARRIER=1 syncs every sub-workgroup on its own, =2 does the same except that four
// sub-workgroups (carryFused with WMUL=4) are synced in pairs.  Off by default.  RTX 5080, 4:256:11:512:  WMUL=2 carryFused +3.3%; the
// double-wide tailSquareGF61 +4.8%; WMUL=4 carryFused -0.3% (=1), -2.2% (=2, pairs), though WMUL=4 itself was 7% slower than WMUL=2.
// TITAN V: slower in every case.  Another AI saw a gain with WMUL=4 on an RTX PRO 6000.
void OVERLOAD bar(const u32 numWG, const u32 WG) {
#if ENABLE_SUBBARRIER && HAS_PTX >= 200
  if (numWG > 1 && WG > WAVEFRONT) {
    if (ENABLE_SUBBARRIER == 2 && numWG == 4) subBarrier(2, 2 * WG); 
    else subBarrier(numWG, WG);
    return;
  }
#endif
  bar(WG);
}

// Like bar(numWG, WG), except a local memory fence is NOT optional (see barFence(WG)).  subBarrier's bar.sync already orders local memory.
void OVERLOAD barFence(const u32 numWG, const u32 WG) {
#if ENABLE_SUBBARRIER && HAS_PTX >= 200
  if (numWG > 1 && WG > WAVEFRONT) { bar(numWG, WG); return; }
#endif
  barFence(WG);
}

// Create a barrier across a subset of threads.  Substituting a barrier on all threads is not permitted, so this is only
// defined where the hardware can do it (PTX bar.sync with a thread count, sm_20 or higher).  On any other GPU a call to
// barsync() fails to compile at the call site instead of the whole of base.cl failing whether or not it is used.
#if HAS_PTX >= 200
void barsync(const u32 numWG, const u32 WG) {
  // As in bar(WG) above, except that substituting a barrier over all threads is not allowed here, so on
  // Volta and later the warp-wide sync is the only option.  (This routine is nVidia-only to begin with.)
  if (WG <= WAVEFRONT) {
#if HAS_PTX >= 600
    sync();
    mem_fence(CLK_LOCAL_MEM_FENCE);
#endif
    return;
  }
  subBarrier(numWG, WG);
}
#endif

// OPAQUE(x) hides x's value from the optimizer, forcing expressions that use x afterwards to be recomputed rather than
// reused from registers.  The asm constraint letter is backend-specific, and the other backend's is a compile error.
// OPAQUE takes a 32-bit integer, OPAQUE_F64 a double, OPAQUE_U64 a 64-bit integer (PTX needs a different constraint letter for each).
#if WAVEFRONT_R2
#if HAS_ASM
#define OPAQUE(x) __asm volatile("" : "+v"(x))
#define OPAQUE_F64(x) __asm volatile("" : "+v"(x))
#elif HAS_PTX
#define OPAQUE(x) __asm volatile("" : "+r"(x))
#define OPAQUE_F64(x) __asm volatile("" : "+d"(x))
#else
#define OPAQUE(x)
#define OPAQUE_F64(x)
#endif
#else
#if HAS_ASM
#define OPAQUE(x) __asm volatile("" : "+v"(x))
#define OPAQUE_F64(x) __asm volatile("" : "+v"(x))
#define OPAQUE_U64(x) __asm volatile("" : "+v"(x))
#elif HAS_PTX
#define OPAQUE(x) __asm volatile("" : "+r"(x))
#define OPAQUE_F64(x) __asm volatile("" : "+d"(x))
#define OPAQUE_U64(x) __asm volatile("" : "+l"(x))
#else
#define OPAQUE(x)
#define OPAQUE_F64(x)
#define OPAQUE_U64(x)
#endif

// NVRTC_ZERO_FIX (set by the CUDA backend for NVRTC below 13.1 on Blackwell): NVRTC's own PTX-to-CUBIN compiler generates wrong
// code for carryFused when a weight-shift constant it can see is 0 (EXP % NWORDS a multiple of 61 with PFA).  HIDE_ZERO(x) makes
// x opaque when it is 0, so the compiler cannot fold it.  Nothing changes for any other value of x.
#if NVRTC_ZERO_FIX
#define HIDE_ZERO(x) do { if ((x) == 0) { OPAQUE(x); } } while (0)
#else
#define HIDE_ZERO(x)
#endif
#endif

// nVidia GPUs (Hopper architecture sm 9.0 and later) support Programatic Dependent Launch where the tail end execution of one kernel can overlap
// with the beginning of the next kernel.  This requires a special launch kernel command that is only available in CUDA 12.0 and later.
// These routines let us take advantage of this CUDA feature.  These routines do nothing in OpenCL.

// Switched on per run with -use PDL=1. The CUDA shim launches a kernel with
// programmatic stream serialization exactly when its compiled code contains
// the wait below (it reads the PTX), so a kernel that never waits is never
// allowed to start early. Off, both routines compile to nothing and every
// launch is ordinary.
#ifndef PDL
#define PDL 0
#endif

void dependentLaunch() {
#if CUDA_BACKEND && HAS_PTX >= 900 && PDL
  __asm volatile("griddepcontrol.launch_dependents;");    // same as cudaTriggerProgrammaticLaunchCompletion();
#endif
}

void dependentLaunchWait() {
#if CUDA_BACKEND && HAS_PTX >= 900 && PDL
  // The "memory" clobber keeps the compiler from moving loads of the previous kernel's output above the wait (volatile alone only
  // keeps the asm itself in place).  CUDA's own cudaGridDependencySynchronize() is this asm with the same clobber.
#if WAVEFRONT_R2
  __asm volatile("griddepcontrol.wait;" ::: "memory");  // cudaGridDependencySynchronize()
#if PDL_EARLY
  // Data reads still follow the full predecessor wait. Only the notification
  // allowing the next kernel's independent setup is moved earlier.
  __asm volatile("griddepcontrol.launch_dependents;");
#endif
#else
  // Read no global data before the wait, not even data written two or more kernels back: carryFused reading its first half
  // early gave Gerbicz errors on an RTX 5080 (types 1 and 2).
  __asm volatile("griddepcontrol.wait;" ::: "memory");     // same as cudaGridDependencySynchronize();
#endif
#endif
}

// carryFused of the NTT types (all but FFT64 and FFT32) reads its weight shifts and big-word flags from a table (see weight.cl):
#if WAVEFRONT_R2
#ifndef INPLACE_TILE
#define INPLACE_TILE 16
#endif
#if INPLACE_TILE != 8 && INPLACE_TILE != 16
#error INPLACE_TILE must be 8 or 16
#endif
#if INPLACE_TILE != 16 && L2_STRIPING
#error Smaller in-place tiles do not support host L2 striping
#endif

#ifndef INPLACE_TILE31
#define INPLACE_TILE31 INPLACE_TILE
#endif
#if INPLACE_TILE31 != 8 && INPLACE_TILE31 != 16
#error Invalid field tile size
#endif
#if INPLACE_TILE31 != 16 && L2_STRIPING
#error Smaller field tiles do not support L2 striping
#endif

#ifndef INPLACE_TILE61
#define INPLACE_TILE61 INPLACE_TILE
#endif
#if INPLACE_TILE61 != 8 && INPLACE_TILE61 != 16
#error Invalid field tile size
#endif
#if INPLACE_TILE61 != 16 && L2_STRIPING
#error Smaller field tiles do not support L2 striping
#endif
#else
// 1 = one table of NWORDS / 2 entries kept in registers between the two weight loops, 2 = the same table reloaded for the second
// loop.  Both loops use the same shifts (see weight.cl).
#ifndef NTT_WEIGHT_TABLE
#define NTT_WEIGHT_TABLE 0
#endif
#if NTT_WEIGHT_TABLE == 3                // Was a second table for the second loop, which no longer needs one:  taken as 2
#undef NTT_WEIGHT_TABLE
#define NTT_WEIGHT_TABLE 2
#endif
#if NTT_WEIGHT_TABLE < 0 || NTT_WEIGHT_TABLE > 2
#error NTT_WEIGHT_TABLE must be 0, 1 or 2
#endif

// With INPLACE the middle kernels transpose TILE x TILE tiles, and the in-place memory layout (see middle.cl) is built from them.
// The layout is shared by element size, so one tile serves both data types of a size: TILE64 is FP64's and GF61's, TILE32
// FP32's and GF31's.
// TILE64 is 16 on AMD (256-byte runs): on a Radeon Pro VII at 512:16:512 8x8 tiles doubled both middle kernels (INPLACE=1 and 3).
// 8 elsewhere: 8 was as fast or faster than 16 on TITAN V and RTX 5080.  TILE32 16 was faster on the 5080.  Gpu.cpp and tune.cpp
// have the same defaults.
#ifndef TILE64
#define TILE64 (AMDGPU ? 16 : 8)
#endif
#ifndef TILE32
#define TILE32 16
#endif
#if (TILE64 != 8 && TILE64 != 16) || (TILE32 != 8 && TILE32 != 16)
#error TILE64 and TILE32 must be 8 or 16
#endif
#if (TILE64 != 16 || TILE32 != 16) && L2_STRIPING
#error L2_STRIPING needs 16x16 tiles (-use TILE64=16)
#endif

// INPLACE=3's pads in bytes (see middle.cl).  Gpu.cpp sizes the buffers and passes the values it used, these are only for completeness.
#ifndef ROWPAD
#define ROWPAD 256
#endif
#ifndef BLKPAD
#define BLKPAD 256
#endif
#ifndef MIDPAD
#define MIDPAD 2048
#endif

// carryFused processes WMUL lines per workgroup.  Increasing WMUL to 2 reduces carryShuttle activity.  This led to a 1% speedup on
// Titan V.  Testing on other GPUs is needed.  (Here rather than in carryfused.cl as middle.cl's INPLACE=3 carryFused helpers use it.)
#ifndef WMUL
#define WMUL 2
#endif
#endif
