// Copyright (C) Mihai Preda and George Woltman
#if WAVEFRONT_R2

// Unroll the GF31 twiddle loops of fft_HEIGHT (see tabMul).  Not elsewhere: carryFused and tailMul get slower or spill.
#define TABMUL_UNROLL31 1
#endif

#include "base.cl"
#include "fftheight.cl"

#define INCLUDE_FILE "tailutil.cl"
#include "expand.cl"
#define INCLUDE_FILE "middle.cl"
#include "expand.cl"

// If not doing L2 stripes, process the lines in any order.
// If L2 striping, process lines output by fftMiddleIn.  fftMiddleIn outputs 16 * MIDDLE tailSquare lines.
u32 get_line_number(u32 base) {
#if PFA
#if WAVEFRONT_R2
  return pfaTailLine(get_group_id(0) + base, SINGLE_KERNEL);
#else
  return pfaTailLine(get_group_id(0), SINGLE_KERNEL);
#endif
#endif
  u32 g = get_group_id(0);
#if !SINGLE_KERNEL
#if L2_STRIPING
  if (base == 0) g = g + 1;
#else
  g = g + 1;
#endif
#endif
#if L2_STRIPING
  // Old, simple L2 striping code
  // return get_group_id(1) * WIDTH + base + g;

  // Process all lines from low half of base_lo stripe group.  One stripe group is stripe_group_size * 16 * MIDDLE lines.
  u32 base_lo = base;
  u32 stripe_group_size = L2_STRIPING;
  u32 half_size = (MIDDLE + 1) / 2;  // For base_lo, round odd middles up.
  u32 kernelsToExecute = half_size * stripe_group_size * 16;
  if (g < kernelsToExecute) return g / (stripe_group_size * 16) * WIDTH + base_lo + g % (stripe_group_size * 16);
  g -= kernelsToExecute;

  // Process lines from low half of base_hi stripe group.  One stripe group is stripe_group_size * 16 * MIDDLE lines.
  // The first line in the base_hi stripe group is not ready for processing (except for the last group).
  u32 base_hi = WIDTH - stripe_group_size * 16 - base_lo;
  if (base_hi != WIDTH / 2) base_hi++;   // Skip first line in base_hi (usually)
  half_size = MIDDLE / 2;                // For base_hi, round odd middles up.
  return g % half_size * WIDTH + base_hi + g / half_size;
#else
#if WAVEFRONT_R2
  return g + base;                 // base: the first group of a split launch (TAIL_SPLIT, see Gpu::replay_one)
#else
  return g;
#endif
#endif
}

#if WAVEFRONT_R2
// TAIL_RELABEL=1 (single-wide tailSquare, FFT_VARIANT_H 1 or 2): the partner line v is read, transformed and written with each lane
// acting as lane G_H - 1 - me.  Thread me then holds in v[NH - 1 - i] the element that reverseLine would leave in its v[i], so the two
// reverseLine calls around pairSq become register renames and the tail does no LDS exchange for them.  Variant 0 is excluded: its
// broadcasts read the hardware lanes.
#if !defined(TAIL_RELABEL)
#define TAIL_RELABEL 0
#endif
#if FFT_VARIANT_H == 0
#undef TAIL_RELABEL
#define TAIL_RELABEL 0
#endif

#endif
#if FFT_FP64
#if WAVEFRONT_R2

// Swap u[i] and u[NH - 1 - i]: no instructions, only a renaming of registers
void OVERLOAD revRegs(T2 *u) {
  for (u32 i = 0; i < NH / 2; ++i) { T2 t = u[i]; u[i] = u[NH - 1 - i]; u[NH - 1 - i] = t; }
}
#endif

// Handle the final squaring step on a pair of complex numbers.  Swap real and imaginary results for the inverse FFT.
// We used to conjugate the results, but swapping real and imaginary can save some negations in carry propagation.
void OVERLOAD onePairSq(T2* pa, T2* pb, T2 t_squared) {
  T2 a = *pa;
  T2 b = *pb;

//  X2conjb(a, b);
//  *pb = mul2(cmul(a, b));
//  *pa = csqa(a, cmul(csq(b), -t_squared));
//  X2_conjb(*pa, *pb);
//  *pa = SWAP_XY(*pa), *pb = SWAP_XY(*pb)

  // Less readable version of the above that saves one complex add by using FMA instructions
  X2conjb(a, b);
  T2 twoab = mul2(cmul(a, b));                          // 2ab
  *pa = csqa(a, cfma(csq(b), -t_squared, twoab));       // final a = a^2 + 2ab - (bt)^2
  (*pb).x = fma(-2.0, twoab.x, (*pa).x);                // final b = a^2 - 2ab - (bt)^2
  (*pb).y = fma(2.0, twoab.y, -(*pa).y);                // conjugate(final b)
  *pa = SWAP_XY(*pa), *pb = SWAP_XY(*pb);
}

void OVERLOAD pairSq(u32 N, T2 *u, T2 *v, T2 base_squared, bool special, bool negFirst) {
  u32 me = get_local_id(0);

  // Always unroll: NH / 4 is a compile-time constant, and a rolled loop indexes u[] and v[] at run time, which puts them in local memory
  // (NVRTC 12.8 left the GF61 version rolled: 128 bytes of local memory in tailSquareGF61).
  #pragma unroll
  for (i32 i = 0; i < NH / 4; ++i, base_squared = mul_t8(base_squared)) {
    if (special && i == 0 && me == 0) {
      u[i] = SWAP_XY(2 * foo(u[i]));
      v[i] = SWAP_XY(4 * csq(v[i]));
    } else {
      onePairSq(&u[i], &v[i], (i == 0 && negFirst) ? -base_squared : base_squared);   // negFirst: see revLinePfa
    }

    if (N == NH) {
      onePairSq(&u[i+NH/2], &v[i+NH/2], -base_squared);
    }

    T2 new_base_squared = mul_t4(base_squared);
    onePairSq(&u[i+NH/4], &v[i+NH/4], new_base_squared);

    if (N == NH) {
      onePairSq(&u[i+3*NH/4], &v[i+3*NH/4], -new_base_squared);
    }
  }
}

#if !SINGLE_KERNEL
// The kernel tailSquareZero handles the special cases in tailSquare, i.e. the lines 0 and H/2
// This kernel is launched with 2 workgroups (handling line 0, resp. H/2)
#if WAVEFRONT_R2
KERNEL(G_H) tailSquareZero(P(T2) out, CP(T2) in, Trig smallTrig) {
#else
KERNEL(G_H) tailSquareZero(PA_TS(T2) out, CPA_TS(T2) in, Trig smallTrig) {
#endif
  local T2 lds[LDS_BYTES(1) / sizeof(T2)];
  LDSinit(lds, 1);

  T2 u[NH];
  const u32 H = ND / SMALL_HEIGHT;

  // This kernel in executed in two workgroups.
  u32 which = get_group_id(0);
#if PFA
  // PFA_FP_ZERO_GROUPS workgroups: row 0's line 0, the kx = 0 lines of rows k3 and PFA - k3, row 0's line PFA_TW/2
  assert(which < PFA_FP_ZERO_GROUPS);
#if WAVEFRONT_R2
  u32 line = which == 0 ? 0 : which == 1 ? PFA_TW / 2 : (which - 1) * PFA_TW;
#else
  u32 line = pfaFpTailZeroLine(which);
#endif
#else
  assert(which < 2);

  u32 line = which ? (H/2) : 0;
#endif
  u32 me = get_local_id(0);

  dependentLaunch();       // Next kernel will be tailSquareFP64 which must dependentLaunchWait before reading data from fftMiddleInFP64
  dependentLaunchWait();   // Previous kernel was fftMiddleInFP64 that launched dependents before writing FP64 data

  readTailFusedLine(in, u, line, me);

#if FFT_VARIANT_H != 0
  T2 w;
#elif NH == 8
  T2 w = fancyTrig_N(H * me);
#else
  T2 w = slowTrig_N(H * me, ND / NH);
#endif

#if PFA
#if WAVEFRONT_R2
  T2 trig = slowTrig_N(pfaFpTailTrigBase(line) + me * H, 2 * ND);
  if (which >= 2) {
#else
  T2 trig = pfaTailTrig(smallTrig, PFA_TAIL_ZERO + which, line, me);
  if (which && which < PFA_FP_ZERO_GROUPS - 1) {
#endif
    // Line kx = 0 of row k3 pairs element ky with element -ky of line kx = 0 of row PFA - k3
    T2 v[NH];
    u32 line2 = pfaFpTailPartner(line);
    readTailFusedLine(in, v, line2, me);
    fft_HEIGHT1(lds, u, smallTrig, w, 1, me);
    fft_HEIGHT1(lds, v, smallTrig, w, 1, me);
    reverseLineMaybeBump(lds, v, true);
    pairSq(NH, u, v, trig, false, false);
    reverseLineMaybeBump(lds, v, true);
    fft_HEIGHT2(lds, v, smallTrig, w, 1, me);
    fft_HEIGHT2(lds, u, smallTrig, w, 1, me);
    writeTailFusedLine(v, out, transPos(line2, MIDDLE, WIDTH), me);
    writeTailFusedLine(u, out, transPos(line, MIDDLE, WIDTH), me);
    return;
  }
#else
  T2 trig = slowTrig_N(line + me * H, ND / NH);
#endif

  fft_HEIGHT1(lds, u, smallTrig, w, 1, me);
  reverse(lds, u + NH/2, !which);
  pairSq(NH/2, u,   u + NH/2, trig, !which, false);
  reverse(lds, u + NH/2, !which);

  fft_HEIGHT1(lds, u, smallTrig, w, 1, me);
  writeTailFusedLine(u, out, transPos(line, MIDDLE, WIDTH), me);
}
#endif

#if SINGLE_WIDE

#if WAVEFRONT_R2
KERNEL_CAP(G_H) tailSquare(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
#else
KERNEL_CAP(G_H) tailSquare(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
#endif
  local T2 lds[LDS_BYTES(1) / sizeof(T2)];
  LDSinit(lds, 1);

  const u32 H = ND / SMALL_HEIGHT;

  T2 u[NH], v[NH];

#if PFA
#if WAVEFRONT_R2
  u32 line1 = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0) + base) : pfaFpTailLine(get_group_id(0) + base);
#else
  u32 line1 = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0)) : pfaFpTailLine(get_group_id(0));
#endif
  u32 line2 = line1 ? pfaFpTailPartner(line1) : PFA_TW / 2;
#else
  u32 line1 = get_line_number(base);
  u32 line2 = line1 ? H - line1 : (H / 2);
#endif
  u32 memline1 = transPos(line1, MIDDLE, WIDTH);
  u32 memline2 = transPos(line2, MIDDLE, WIDTH);

  u32 me = get_local_id(0);
#if WAVEFRONT_R2
  u32 vMe = TAIL_RELABEL ? G_H - 1 - me : me;     // The lane this thread acts as for line v (see TAIL_RELABEL)
#endif

  dependentLaunchWait();   // Previous kernel was fftMiddleInFP64 that launched dependents before writing FP64 data

  readTailFusedLine(in, u, line1, me);
#if WAVEFRONT_R2
  readTailFusedLine(in, v, line2, vMe);
#else
  readTailFusedLine(in, v, line2, me);
#endif

#if FFT_VARIANT_H != 0
  T2 w;
#elif NH == 8
  T2 w = fancyTrig_N(H * me);
#else
  T2 w = slowTrig_N(H * me, ND / NH);
#endif

  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrig + zerohack, w, 1, me);
#if WAVEFRONT_R2
  fft_HEIGHT1(lds + zerohack, v, smallTrig + zerohack, w, 1, vMe);
  if (TAIL_RELABEL) revRegs(v);                   // v is now reversed, as reverseLine(lds, v) would leave it
#else
  fft_HEIGHT1(lds + zerohack, v, smallTrig + zerohack, w, 1, me);
#endif

  // Compute trig values from scratch.  Good on GPUs with high DP throughput.
#if PFA
#if WAVEFRONT_R2
  T2 trig = slowTrig_N(pfaFpTailTrigBase(line1) + me * H, 2 * ND);
#else
  T2 trig = pfaTailTrig(smallTrig, get_group_id(0), line1, me);
#endif
#elif TAIL_TRIGS == 2
  T2 trig = slowTrig_N(line1 + me * H, ND / NH);

  // Do a little bit of memory access and a little bit of DP math.  Good on a Radeon VII.
#elif TAIL_TRIGS == 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read a hopefully cached line of data and one non-cached T2 per line
  T2 trig = TFLOAD(&smallTrig[height_trigs + me]);                    // Trig values for line zero, should be cached
  T2 mult = TSLOAD(&smallTrig[height_trigs + G_H + line1]);           // Line multiplier
  trig = cmulFancy(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read pre-computed trig values
  T2 trig = TOLOAD(&smallTrig[height_trigs + line1*G_H + me]);
#endif

#if SINGLE_KERNEL
  if (line1 == 0) {
    // Line 0 is special: it pairs with itself, offseted by 1.
    reverse(lds, u + NH/2, true);
    pairSq(NH/2, u,   u + NH/2, trig, true, false);
    reverse(lds, u + NH/2, true);

    // Line H/2 also pairs with itself (but without offset).
    T2 trig2 = cmulFancy(trig, TAILT);
#if WAVEFRONT_R2
    if (TAIL_RELABEL) reverseLine(lds, v);        // Back to the natural order for this one workgroup
    reverse(lds, v + NH/2, false);
    pairSq(NH/2, v,   v + NH/2, trig2, false, false);
    reverse(lds, v + NH/2, false);
    if (TAIL_RELABEL) reverseLine(lds, v);
#else
    reverse(lds, v + NH/2, false);
    pairSq(NH/2, v,   v + NH/2, trig2, false, false);
    reverse(lds, v + NH/2, false);
#endif
  }
  else {
#else
  if (1) {
#endif
#if PFA
    bool bump = line1 % PFA_TW == 0;       // The kx = 0 lines of rows k3 and PFA - k3 pair offset by one
#if WAVEFRONT_R2
    if (TAIL_RELABEL && bump) reverseLine(lds, v);              // Back to the natural order, then reversed offset by one
    if (!TAIL_RELABEL || bump) reverseLineMaybeBump(lds, v, bump);
    pairSq(NH, u, v, trig, false, false);
    if (!TAIL_RELABEL || bump) reverseLineMaybeBump(lds, v, bump);
    if (TAIL_RELABEL && bump) reverseLine(lds, v);
#else
    reverseLineMaybeBump(lds, v, bump);
    pairSq(NH, u, v, trig, false, false);
    reverseLineMaybeBump(lds, v, bump);
#endif
#else
#if WAVEFRONT_R2
    if (!TAIL_RELABEL) reverseLine(lds, v);
    pairSq(NH, u, v, trig, false, false);
    if (!TAIL_RELABEL) reverseLine(lds, v);
#else
    reverseLine(lds, v);
    pairSq(NH, u, v, trig, false, false);
    reverseLine(lds, v);
#endif
#endif
  }

  dependentLaunch();       // Next kernel will be fftMiddleOutFP64 which must dependentLaunchWait before reading data

#if WAVEFRONT_R2
  if (TAIL_RELABEL) revRegs(v);
  fft_HEIGHT2(lds, v, smallTrig, w, 1, vMe);
  fft_HEIGHT2(lds, u, smallTrig, w, 1, me);

  writeTailFusedLine(v, out, memline2, vMe);
#else
  fft_HEIGHT2(lds, v, smallTrig, w, 1, me);
  fft_HEIGHT2(lds, u, smallTrig, w, 1, me);

  writeTailFusedLine(v, out, memline2, me);
#endif
  writeTailFusedLine(u, out, memline1, me);
}


//
// Create a kernel that uses a double-wide workgroup (u in half the workgroup, v in the other half)
// We hope to get better occupancy with the reduced register usage
//

#else

#if WAVEFRONT_R2
KERNEL_CAP(G_H * 2) tailSquare(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
#else
KERNEL_CAP(G_H * 2) tailSquare(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
#endif
  local T2 lds[LDS_BYTES(2) / sizeof(T2)];
  LDSinit(lds, 2);

  const u32 H = ND / SMALL_HEIGHT;

  T2 u[NH];

#if PFA
#if WAVEFRONT_R2
  u32 line_u = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0) + base) : pfaFpTailLine(get_group_id(0) + base);
#else
  u32 line_u = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0)) : pfaFpTailLine(get_group_id(0));
#endif
  u32 line_v = line_u ? pfaFpTailPartner(line_u) : PFA_TW / 2;
#else
  u32 line_u = get_line_number(base);
  u32 line_v = line_u ? H - line_u : (H / 2);
#endif
  u32 me = get_local_id(0);
  u32 lowMe = me % G_H;  // lane-id in one of the two halves (half-workgroups).

  // We're going to call the halves "first-half" and "second-half".
  bool isSecondHalf = me >= G_H;

  u32 line = !isSecondHalf ? line_u : line_v;

  dependentLaunchWait();   // Previous kernel was fftMiddleInFP64 that launched dependents before writing FP64 data

  // Read lines u and v
  readTailFusedLine(in, u, line, lowMe);

#if FFT_VARIANT_H != 0
  T2 w;
#elif NH == 8
  T2 w = fancyTrig_N(H * lowMe);
#else
  T2 w = slowTrig_N(H * lowMe, ND / NH);
#endif

  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrig + zerohack, w, 2, lowMe);

  // Compute trig values from scratch.  Good on GPUs with high DP throughput.
#if PFA
#if WAVEFRONT_R2
  T2 trig = slowTrig_N(pfaFpTailTrigBase(line) + H * lowMe, 2 * ND);
#else
  T2 trig = pfaTailTrig(smallTrig, 2 * get_group_id(0) + isSecondHalf, line, lowMe);
#endif
#elif TAIL_TRIGS == 2
  T2 trig = slowTrig_N(line + H * lowMe, ND / NH * 2);

  // Do a little bit of memory access and a little bit of DP math.  Good on a Radeon VII.
#elif TAIL_TRIGS == 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read a hopefully cached line of data and one non-cached T2 per line
  T2 trig = TFLOAD(&smallTrig[height_trigs + lowMe]);                                 // Trig values for line zero, should be cached
  T2 mult = TSLOAD(&smallTrig[height_trigs + G_H + line_u*2 + isSecondHalf]);         // Two multipliers.  One for line u, one for line v.
  trig = cmulFancy(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read pre-computed trig values
  T2 trig = TOLOAD(&smallTrig[height_trigs + line_u*G_H*2 + me]);
#endif

#if SINGLE_KERNEL
  // Lines 0 and H/2 are special: they pair with themselves, line 0 is offseted by 1.  They are handled by the same code as the
  // other line pairs (see revLineOrSelf) so the compiler does not size the kernel's registers for a separate line-0 path.
#if PFA
  // A third kind of pair, the kx = 0 lines of rows k3 and PFA - k3, still on the same code path (see revLinePfa)
  bool bump = line_u % PFA_TW == 0;
  revLinePfa(lds, u, line_u == 0, bump, true);
  pairSq(NH/2, u, u + NH/2, trig, line_u == 0, line_u && bump && me == G_H);
  revLinePfa(lds, u, line_u == 0, bump, false);
#else
  revLineOrSelf(lds, u, line_u == 0);
  pairSq(NH/2, u, u + NH/2, trig, line_u == 0, false);
  revLineOrSelf(lds, u, line_u == 0);
#endif
#else
  revCrossLine(lds, u);
  pairSq(NH/2, u, u + NH/2, trig, false, false);
  revCrossLine(lds, u);
#endif

  dependentLaunch();       // Next kernel will be fftMiddleOutFP64 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, u, smallTrig, w, 2, lowMe);

  // Write lines u and v
  writeTailFusedLine(u, out, transPos(line, MIDDLE, WIDTH), lowMe);
}

#endif

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// Handle the final squaring step on a pair of complex numbers.  Swap real and imaginary results for the inverse FFT.
// We used to conjugate the results, but swapping real and imaginary can save some negations in carry propagation.
void OVERLOAD onePairSq(F2* pa, F2* pb, F2 t_squared) {
  F2 a = *pa;
  F2 b = *pb;

  X2conjb(a, b);
  F2 twoab = mul2(cmul(a, b));                          // 2ab
  *pa = csqa(a, cfma(csq(b), -t_squared, twoab));       // final a = a^2 + 2ab - (bt)^2
  (*pb).x = fma(-2.0f, twoab.x, (*pa).x);               // final b = a^2 - 2ab - (bt)^2
  (*pb).y = fma(2.0f, twoab.y, -(*pa).y);               // conjugate(final b)
  *pa = SWAP_XY(*pa), *pb = SWAP_XY(*pb);
}

void OVERLOAD pairSq(u32 N, F2 *u, F2 *v, F2 base_squared, bool special, bool negFirst) {
  u32 me = get_local_id(0);

  // Always unroll: NH / 4 is a compile-time constant, and a rolled loop indexes u[] and v[] at run time, which puts them in local memory
  // (NVRTC 12.8 left the GF61 version rolled: 128 bytes of local memory in tailSquareGF61).
  #pragma unroll
  for (i32 i = 0; i < NH / 4; ++i, base_squared = mul_t8(base_squared)) {
    if (special && i == 0 && me == 0) {
      u[i] = SWAP_XY(2 * foo(u[i]));
      v[i] = SWAP_XY(4 * csq(v[i]));
    } else {
      onePairSq(&u[i], &v[i], (i == 0 && negFirst) ? -base_squared : base_squared);   // negFirst: see revLinePfa
    }

    if (N == NH) {
      onePairSq(&u[i+NH/2], &v[i+NH/2], -base_squared);
    }

    F2 new_base_squared = mul_t4(base_squared);
    onePairSq(&u[i+NH/4], &v[i+NH/4], new_base_squared);

    if (N == NH) {
      onePairSq(&u[i+3*NH/4], &v[i+3*NH/4], -new_base_squared);
    }
  }
}

#if !SINGLE_KERNEL
// The kernel tailSquareZero handles the special cases in tailSquare, i.e. the lines 0 and H/2
// This kernel is launched with 2 workgroups (handling line 0, resp. H/2)
#if WAVEFRONT_R2
KERNEL(G_H) tailSquareZero(P(T2) out, CP(T2) in, Trig smallTrig) {
#else
KERNEL(G_H) tailSquareZero(PA_TS(T2) out, CPA_TS(T2) in, Trig smallTrig) {
#endif
  local F2 lds[LDS_BYTES(1) / sizeof(F2)];
  LDSinit(lds, 1);

  F2 u[NH];
  const u32 H = ND / SMALL_HEIGHT;

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 smallTrigF2 = (TrigFP32) smallTrig;

  // This kernel in executed in two workgroups.
  u32 which = get_group_id(0);
#if PFA
  // PFA_FP_ZERO_GROUPS workgroups: row 0's line 0, the kx = 0 lines of rows k3 and PFA - k3, row 0's line PFA_TW/2
  assert(which < PFA_FP_ZERO_GROUPS);
#if WAVEFRONT_R2
  u32 line = which == 0 ? 0 : which == 1 ? PFA_TW / 2 : (which - 1) * PFA_TW;
#else
  u32 line = pfaFpTailZeroLine(which);
#endif
#else
  assert(which < 2);

  u32 line = which ? (H/2) : 0;
#endif
  u32 me = get_local_id(0);

  dependentLaunch();       // Next kernel will be tailSquareFP32 which must dependentLaunchWait before reading data from fftMiddleInFP32
  dependentLaunchWait();   // Previous kernel was fftMiddleInFP32 that launched dependents before writing FP32 data

  readTailFusedLine(inF2, u, line, me);

#if PFA
#if WAVEFRONT_R2
  F2 trig = slowTrig_N(pfaFpTailTrigBase(line) + me * H, 2 * ND);
  if (which >= 2) {
#else
  F2 trig = pfaTailTrig(smallTrigF2, PFA_TAIL_ZERO + which, line, me);
  if (which && which < PFA_FP_ZERO_GROUPS - 1) {
#endif
    // Line kx = 0 of row k3 pairs element ky with element -ky of line kx = 0 of row PFA - k3
    F2 v[NH];
    u32 line2 = pfaFpTailPartner(line);
    readTailFusedLine(inF2, v, line2, me);
    fft_HEIGHT1(lds, u, smallTrigF2, 1, me);
    fft_HEIGHT1(lds, v, smallTrigF2, 1, me);
    reverseLineMaybeBump(lds, v, true);
    pairSq(NH, u, v, trig, false, false);
    reverseLineMaybeBump(lds, v, true);
    fft_HEIGHT2(lds, v, smallTrigF2, 1, me);
    fft_HEIGHT2(lds, u, smallTrigF2, 1, me);
    writeTailFusedLine(v, outF2, transPos(line2, MIDDLE, WIDTH), me);
    writeTailFusedLine(u, outF2, transPos(line, MIDDLE, WIDTH), me);
    return;
  }
#else
  F2 trig = slowTrig_N(line + me * H, ND / NH);
#endif

  fft_HEIGHT1(lds, u, smallTrigF2, 1, me);
  reverse(lds, u + NH/2, !which);
  pairSq(NH/2, u,   u + NH/2, trig, !which, false);
  reverse(lds, u + NH/2, !which);

  fft_HEIGHT1(lds, u, smallTrigF2, 1, me);
  writeTailFusedLine(u, outF2, transPos(line, MIDDLE, WIDTH), me);
}
#endif

#if SINGLE_WIDE

#if WAVEFRONT_R2
KERNEL_CAP(G_H) tailSquare(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
#else
KERNEL_CAP(G_H) tailSquare(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
#endif
  local F2 lds[LDS_BYTES(1) / sizeof(F2)];
  LDSinit(lds, 1);

  const u32 H = ND / SMALL_HEIGHT;

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 smallTrigF2 = (TrigFP32) smallTrig;

  F2 u[NH], v[NH];

#if PFA
#if WAVEFRONT_R2
  u32 line1 = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0) + base) : pfaFpTailLine(get_group_id(0) + base);
#else
  u32 line1 = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0)) : pfaFpTailLine(get_group_id(0));
#endif
  u32 line2 = line1 ? pfaFpTailPartner(line1) : PFA_TW / 2;
#else
  u32 line1 = get_line_number(base);
  u32 line2 = line1 ? H - line1 : (H / 2);
#endif
  u32 memline1 = transPos(line1, MIDDLE, WIDTH);
  u32 memline2 = transPos(line2, MIDDLE, WIDTH);

  u32 me = get_local_id(0);

  dependentLaunchWait();   // Previous kernel was fftMiddleInFP32 that launched dependents before writing FP32 data

  readTailFusedLine(inF2, u, line1, me);
  readTailFusedLine(inF2, v, line2, me);

  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrigF2 + zerohack, 1, me);
  fft_HEIGHT1(lds + zerohack, v, smallTrigF2 + zerohack, 1, me);

  // Compute trig values from scratch.  Good on GPUs with high FP throughput.
#if PFA
#if WAVEFRONT_R2
  F2 trig = slowTrig_N(pfaFpTailTrigBase(line1) + me * H, 2 * ND);
#else
  F2 trig = pfaTailTrig(smallTrigF2, get_group_id(0), line1, me);
#endif
#elif TAIL_TRIGS32 == 2
  F2 trig = slowTrig_N(line1 + me * H, ND / NH);

  // Do a little bit of memory access and a little bit of FP math.
#elif TAIL_TRIGS32 == 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read a hopefully cached line of data and one non-cached F2 per line
  F2 trig = TFLOAD(&smallTrigF2[height_trigs + me]);                    // Trig values for line zero, should be cached
  F2 mult = TSLOAD(&smallTrigF2[height_trigs + G_H + line1]);           // Line multiplier
  trig = cmulFancy(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read pre-computed trig values
  F2 trig = TOLOAD(&smallTrigF2[height_trigs + line1*G_H + me]);
#endif

#if SINGLE_KERNEL
  if (line1 == 0) {
    // Line 0 is special: it pairs with itself, offseted by 1.
    reverse(lds, u + NH/2, true);
    pairSq(NH/2, u,   u + NH/2, trig, true, false);
    reverse(lds, u + NH/2, true);

    // Line H/2 also pairs with itself (but without offset).
    F2 trig2 = cmulFancy(trig, TAILT);
    reverse(lds, v + NH/2, false);
    pairSq(NH/2, v,   v + NH/2, trig2, false, false);
    reverse(lds, v + NH/2, false);
  }
  else {
#else
  if (1) {
#endif
#if PFA
    bool bump = line1 % PFA_TW == 0;       // The kx = 0 lines of rows k3 and PFA - k3 pair offset by one
    reverseLineMaybeBump(lds, v, bump);
    pairSq(NH, u, v, trig, false, false);
    reverseLineMaybeBump(lds, v, bump);
#else
    reverseLine(lds, v);
    pairSq(NH, u, v, trig, false, false);
    reverseLine(lds, v);
#endif
  }

  dependentLaunch();       // Next kernel will be fftMiddleOutFP32 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, v, smallTrigF2, 1, me);
  fft_HEIGHT2(lds, u, smallTrigF2, 1, me);

  writeTailFusedLine(v, outF2, memline2, me);
  writeTailFusedLine(u, outF2, memline1, me);
}


//
// Create a kernel that uses a double-wide workgroup (u in half the workgroup, v in the other half)
// We hope to get better occupancy with the reduced register usage
//

#else

#if WAVEFRONT_R2
#if H7_LINK
enum { linkSizeFP=LDS_BYTES(2) };
void linkBodyFP(P(T2) out, CP(T2) in, u32 base, Trig smallTrig,u32 linkGroup, void* ldsBase) {
#else
KERNEL_CAP(G_H * 2) tailSquare(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
  u32 linkGroup=get_group_id(0);
#endif
#if H7_LINK && H7_SHARED
  F2* lds=(F2*)ldsBase;
#else
  local F2 lds[LDS_BYTES(2) / sizeof(F2)];
#endif
#else
KERNEL_CAP(G_H * 2) tailSquare(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
  local F2 lds[LDS_BYTES(2) / sizeof(F2)];
#endif
  LDSinit(lds, 2);

  const u32 H = ND / SMALL_HEIGHT;

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 smallTrigF2 = (TrigFP32) smallTrig;

  F2 u[NH];

#if PFA
#if WAVEFRONT_R2
  u32 line_u = SINGLE_KERNEL ? pfaFpTailLineAll(linkGroup + base) : pfaFpTailLine(linkGroup + base);
#else
  u32 line_u = SINGLE_KERNEL ? pfaFpTailLineAll(get_group_id(0)) : pfaFpTailLine(get_group_id(0));
#endif
  u32 line_v = line_u ? pfaFpTailPartner(line_u) : PFA_TW / 2;
#else
  u32 line_u = get_line_number(base);
  u32 line_v = line_u ? H - line_u : (H / 2);
#endif
  u32 me = get_local_id(0);
  u32 lowMe = me % G_H;  // lane-id in one of the two halves (half-workgroups).

  // We're going to call the halves "first-half" and "second-half".
  bool isSecondHalf = me >= G_H;

  u32 line = !isSecondHalf ? line_u : line_v;

  dependentLaunchWait();   // Previous kernel was fftMiddleInFP32 that launched dependents before writing FP32 data

  // Read lines u and v
  readTailFusedLine(inF2, u, line, lowMe);

#if WAVEFRONT_R2
  u32 zerohack = ZEROHACK_H * (u32) linkGroup / 131072;
#else
  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
#endif
  fft_HEIGHT1(lds + zerohack, u, smallTrigF2 + zerohack, 2, lowMe);

  // Compute trig values from scratch.  Good on GPUs with high FP throughput.
#if PFA
#if WAVEFRONT_R2
  F2 trig = slowTrig_N(pfaFpTailTrigBase(line) + H * lowMe, 2 * ND);
#else
  F2 trig = pfaTailTrig(smallTrigF2, 2 * get_group_id(0) + isSecondHalf, line, lowMe);
#endif
#elif TAIL_TRIGS32 == 2
  F2 trig = slowTrig_N(line + H * lowMe, ND / NH * 2);

  // Do a little bit of memory access and a little bit of FP math.
#elif TAIL_TRIGS32 == 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read a hopefully cached line of data and one non-cached F2 per line
  F2 trig = TFLOAD(&smallTrigF2[height_trigs + lowMe]);                                 // Trig values for line zero, should be cached
  F2 mult = TSLOAD(&smallTrigF2[height_trigs + G_H + line_u*2 + isSecondHalf]);         // Two multipliers.  One for line u, one for line v.
  trig = cmulFancy(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*5;
  // Read pre-computed trig values
  F2 trig = TOLOAD(&smallTrigF2[height_trigs + line_u*G_H*2 + me]);
#endif

#if SINGLE_KERNEL
  // Lines 0 and H/2 are special: they pair with themselves, line 0 is offseted by 1.  They are handled by the same code as the
  // other line pairs (see revLineOrSelf) so the compiler does not size the kernel's registers for a separate line-0 path.
#if PFA
  // A third kind of pair, the kx = 0 lines of rows k3 and PFA - k3, still on the same code path (see revLinePfa)
  bool bump = line_u % PFA_TW == 0;
  revLinePfa(lds, u, line_u == 0, bump, true);
  pairSq(NH/2, u, u + NH/2, trig, line_u == 0, line_u && bump && me == G_H);
  revLinePfa(lds, u, line_u == 0, bump, false);
#else
  revLineOrSelf(lds, u, line_u == 0);
  pairSq(NH/2, u, u + NH/2, trig, line_u == 0, false);
  revLineOrSelf(lds, u, line_u == 0);
#endif
#else
  revCrossLine(lds, u);
  pairSq(NH/2, u, u + NH/2, trig, false, false);
  revCrossLine(lds, u);
#endif

  dependentLaunch();       // Next kernel will be fftMiddleOutFP32 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, u, smallTrigF2, 2, lowMe);

  // Write lines u and v
  writeTailFusedLine(u, outF2, transPos(line, MIDDLE, WIDTH), lowMe);
}

#endif

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if WAVEFRONT_R2
#if TAIL_MIXED31
// For q=2^31-1, |x+y-q| + |x-y| <= q. A multiple of q biases the signed
// product into [0,2^62) even after adding either representative of zero.
GF31 tailCenteredSquare31(GF31 a, u32 addReal, u32 addImag) {
#if TAIL_MIXED31 & 1
  i32 sum = as_int(a.x + a.y - M31);
  i32 difference = as_int(a.x - a.y);
  i64 realBias = (i64) make_u64(0x10000000u, 0x5fffffffu + addReal);
  u64 rr = (u64) (realBias + (i64) sum * difference);
  u32 real = modM31(rr, 62);
#else
  u64 rr = mad32(a.x, a.x, mad32(neg(a.y), a.y, addReal));
  u32 real = modM31(rr, 63);
#endif
#if TAIL_MIXED31 & 2
  i32 x = as_int(a.x + a.x - M31);
  i32 y = as_int(a.y + a.y - M31);
  i64 imagBias = (i64) make_u64(0x3fffffffu, addImag + addImag + 1u);
  u64 ii = (u64) (imagBias + (i64) x * y);
  u32 imag = modM31((lo32(ii) >> 1) + hi32(ii));
#else
  u32 imag = modM31(mad32(a.x + a.x, a.y, addImag), 63);
#endif
  return U2(real, imag);
}
#endif

#if TAIL_FACTORED_PAIR31 >= 2
u32 tailFullFold31(u64 v) {
  // Fold the two lower31-bit chunks first; adding all three can overflow uint32.
  u32 first=modM31((u32)(v & M31)+(u32)((v>>31) & M31));
  return modM31(first+(u32)(v>>62));
}
GF31 tailFourSquare31(GF31 a, u32 addReal, u32 addImag) {
  i32 sum = as_int(a.x + a.y - M31);
  i32 diff = as_int(a.x - a.y);
  i32 x = as_int(a.x + a.x - M31);
  i32 y = as_int(a.y + a.y - M31);
  // The first bias covers |sum*diff| <= floor(M31^2/4), the second |x*y| <= M31^2.
  u64 real = (u64)(((i64)M31 << 29) + (i64)sum * diff);
  u64 imag = (u64)((i64)M31 * M31 + (i64)x * y);
  return U2(modM31((real << 2) + addReal, 63), tailFullFold31((imag << 1) + addImag));
}
#endif

void OVERLOAD onePairSq(GF31* pa, GF31* pb, GF31 t_squared, const u32 t_squared_type) {
#if TAIL_FACTORED_PAIR31
  GF31 x = *pa, y = *pb;
  GF31 delta = U2(sub(x.x, y.x), add(x.y, y.y));
  GF31 b2 = csq(delta);
  // E = (1 + i^r t) * (x - conj(y))^2, shared by the two output squares.
#if TAIL_FACTORED_PAIR31 == 3
  GF31 product = cmul(b2, t_squared);
  if (t_squared_type == 1) product = U2(neg(product.y), product.x);
  if (t_squared_type == 2) product = U2(neg(product.x), neg(product.y));
  if (t_squared_type == 3) product = U2(product.y, neg(product.x));
  GF31 e = add(b2, product);
#else
  GF31 w = t_squared;
  if (t_squared_type == 1) w = U2(neg(w.y), w.x);
  if (t_squared_type == 2) w = U2(neg(w.x), neg(w.y));
  if (t_squared_type == 3) w = U2(w.y, neg(w.x));
  w.x = add(w.x, (u32)1);
  GF31 e = cmul(b2, w);
#endif
#if TAIL_FACTORED_PAIR31 == 1
#if GF31_SQUARE & 2
  GF31 ax = diamondSquare31(mul2(x),neg(e.x),neg(e.y));
  GF31 by = diamondSquare31(mul2(y),neg(e.x),e.y);
#else
  GF31 ax = csq_sub(mul2(x), e);
  GF31 by = csq_sub(mul2(y), conjugate(e));
#endif
#else
  GF31 ax = tailFourSquare31(x, neg(e.x), neg(e.y));
  GF31 by = tailFourSquare31(y, neg(e.x), e.y);
#endif
  *pa = SWAP_XY(ax);
  *pb = SWAP_XY(by);
#else
  GF31 a = *pa, b = *pb;
  GF31 b2t2, c, d;

  X2conjb(a, b);
  b2t2 = cmul(csq(b), t_squared);     // b2t2 = b^2 * t_squared
#if GF31_SQUARE & 2
  if (t_squared_type == 0) c = diamondSquare31(a,neg(b2t2.x),neg(b2t2.y));
  if (t_squared_type == 1) c = diamondSquare31(a,b2t2.y,neg(b2t2.x));
  if (t_squared_type == 2) c = diamondSquare31(a,b2t2.x,b2t2.y);
  if (t_squared_type == 3) c = diamondSquare31(a,neg(b2t2.y),b2t2.x);
#elif TAIL_MIXED31
  if (t_squared_type == 0) c = tailCenteredSquare31(a, neg(b2t2.x), neg(b2t2.y));
  if (t_squared_type == 1) c = tailCenteredSquare31(a, b2t2.y, neg(b2t2.x));
  if (t_squared_type == 2) c = tailCenteredSquare31(a, b2t2.x, b2t2.y);
  if (t_squared_type == 3) c = tailCenteredSquare31(a, neg(b2t2.y), b2t2.x);
#else
  if (t_squared_type == 0)            // mul t_squared by 1
    c = csq_sub(a, b2t2);             // a^2 - (b^2 * t_squared)
  if (t_squared_type == 1)            // mul t_squared by i
    c = csq_subi(a, b2t2);            // a^2 - i*(b^2 * t_squared)
  if (t_squared_type == 2)            // mul t_squared by -1
    c = csq_add(a, b2t2);             // a^2 - -1*(b^2 * t_squared)
  if (t_squared_type == 3)            // mul t_squared by -i
    c = csq_addi(a, b2t2);            // a^2 - -i*(b^2 * t_squared)
#endif
  d = mul2(cmul(a, b));
  X2_conjb(c, d);
  *pa = SWAP_XY(c), *pb = SWAP_XY(d);
#endif
#else
void OVERLOAD onePairSq(GF31* pa, GF31* pb, GF31 t_squared, const u32 t_squared_type) {
  GF31 a = *pa, b = *pb;
  GF31 b2t2, c, d;

  X2conjb(a, b);
  b2t2 = cmul(csq(b), t_squared);     // b2t2 = b^2 * t_squared
  if (t_squared_type == 0)            // mul t_squared by 1
    c = csq_sub(a, b2t2);             // a^2 - (b^2 * t_squared)
  if (t_squared_type == 1)            // mul t_squared by i
    c = csq_subi(a, b2t2);            // a^2 - i*(b^2 * t_squared)
  if (t_squared_type == 2)            // mul t_squared by -1
    c = csq_add(a, b2t2);             // a^2 - -1*(b^2 * t_squared)
  if (t_squared_type == 3)            // mul t_squared by -i
    c = csq_addi(a, b2t2);            // a^2 - -i*(b^2 * t_squared)
  d = mul2(cmul(a, b));
  X2_conjb(c, d);
  *pa = SWAP_XY(c), *pb = SWAP_XY(d);
#endif
}

void OVERLOAD pairSq(u32 N, GF31 *u, GF31 *v, GF31 base_squared, bool special) {
  u32 me = get_local_id(0);

  // Always unroll: NH / 4 is a compile-time constant, and a rolled loop indexes u[] and v[] at run time, which puts them in local memory
  // (NVRTC 12.8 left the GF61 version rolled: 128 bytes of local memory in tailSquareGF61).
  #pragma unroll
  for (i32 i = 0; i < NH / 4; ++i, base_squared = mul_t8(base_squared)) {
    if (special && i == 0 && me == 0) {
#if PFA
      // The two self-paired elements of a PFA tail line have t^2 = w^k3 and -w^k3 (w a PFA-th root of unity), not 1 and -1.  Use the general
      // formula with each element as its own partner.
      GF31 self = u[i];
      onePairSq(&u[i], &self, base_squared, 0);
      self = v[i];
      onePairSq(&v[i], &self, base_squared, 2);
#else
      u[i] = SWAP_XY(mul2(foo(u[i])));
      v[i] = SWAP_XY(shl(csq(v[i]), 2));
#endif
    } else {
      onePairSq(&u[i], &v[i], base_squared, 0);
    }

    if (N == NH) {
      onePairSq(&u[i+NH/2], &v[i+NH/2], base_squared, 2);
    }

    onePairSq(&u[i+NH/4], &v[i+NH/4], base_squared, 1);

    if (N == NH) {
      onePairSq(&u[i+3*NH/4], &v[i+3*NH/4], base_squared, 3);
    }
  }
}

#if !SINGLE_KERNEL
// The kernel tailSquareZero handles the special cases in tailSquare, i.e. the lines 0 and H/2
// This kernel is launched with 2 workgroups (handling line 0, resp. H/2)
#if WAVEFRONT_R2
KERNEL(G_H) tailSquareZeroGF31(P(T2) out, CP(T2) in, Trig smallTrig) {
#else
KERNEL(G_H) tailSquareZeroGF31(PA_TS(T2) out, CPA_TS(T2) in, Trig smallTrig) {
#endif
  local GF31 lds[LDS_BYTES(1) / sizeof(GF31)];
  LDSinit(lds, 1);

  const u32 H = ND / SMALL_HEIGHT;

  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTHTRIGGF31);

  GF31 u[NH];

  // This kernel in executed in two workgroups.
  u32 which = get_group_id(0);
#if PFA
  // 2 * PFA workgroups: lines 0 and PFA_TW/2 of each row frequency k3
  assert(which < 2 * PFA);
  u32 line = which / 2 * PFA_TW + (which & 1) * (PFA_TW / 2);
  u32 tline = pfaTailTrigIndex(which / 2 * PFA_TW) * 2 + (which & 1);    // Double-wide trig layout index of the line
  bool self_offset = !(which & 1);                                     // Line kx=0 pairs with itself offset by 1
#else
  assert(which < 2);

  u32 line = which ? (H/2) : 0;
  u32 tline = which;
  bool self_offset = !which;
#endif
  u32 me = get_local_id(0);

  dependentLaunch();       // Next kernel will be tailSquareGF31 which must dependentLaunchWait before reading data from fftMiddleInGF31
  dependentLaunchWait();   // Previous kernel was fftMiddleInGF31 that launched dependents before writing GF31 data

  readTailFusedLine(in31, u, line, me);

  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*2;
#else
  u32 height_trigs = SMALL_HEIGHT*1;
#endif
#if TAIL_TRIGS31 >= 1
  GF31 trig = TFLOAD(&smallTrig31[height_trigs + me]);
#if SINGLE_WIDE
  GF31 mult = TSLOAD(&smallTrig31[height_trigs + G_H + TAIL_TRIG_LINE(line)]);
#else
  GF31 mult = TSLOAD(&smallTrig31[height_trigs + G_H + tline]);
#endif
  trig = cmul(trig, mult);
#else
#if SINGLE_WIDE
  GF31 trig = TOLOAD(&smallTrig31[height_trigs + TAIL_TRIG_LINE(line)*G_H + me]);
#else
  GF31 trig = TOLOAD(&smallTrig31[height_trigs + tline*G_H + me]);
#endif
#endif

  fft_HEIGHT1(lds, u, smallTrig31, 1, me);
  reverse(lds, u + NH/2, self_offset);
  pairSq(NH/2, u,   u + NH/2, trig, self_offset);
  reverse(lds, u + NH/2, self_offset);

  fft_HEIGHT2(lds, u, smallTrig31, 1, me);
  writeTailFusedLine(u, out31, transPos(line, MIDDLE, WIDTH), me);
}
#endif

#if SINGLE_WIDE

#if WAVEFRONT_R2
KERNEL_CAP(G_H) tailSquareGF31(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
#else
KERNEL_CAP(G_H) tailSquareGF31(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
#endif
  local GF31 lds[LDS_BYTES(1) / sizeof(GF31)];
  LDSinit(lds, 1);

  const u32 H = ND / SMALL_HEIGHT;

  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTHTRIGGF31);

  GF31 u[NH], v[NH];

  u32 line1 = get_line_number(base);
  u32 line2 = TAIL_PARTNER(line1);
  u32 memline1 = transPos(line1, MIDDLE, WIDTH);
  u32 memline2 = transPos(line2, MIDDLE, WIDTH);

  u32 me = get_local_id(0);

  dependentLaunchWait();   // Previous kernel was fftMiddleInGF31 that launched dependents before writing GF31 data

  readTailFusedLine(in31, u, line1, me);
  readTailFusedLine(in31, v, line2, me);

  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrig31 + zerohack, 1, me);
  fft_HEIGHT1(lds + zerohack, v, smallTrig31 + zerohack, 1, me);

  // Do a little bit of memory access and a little bit of math.
#if TAIL_TRIGS31 >= 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*2;
#else
  u32 height_trigs = SMALL_HEIGHT*1;
#endif
  // Read a hopefully cached line of data and one non-cached GF31 per line
  GF31 trig = TFLOAD(&smallTrig31[height_trigs + me]);                    // Trig values for line zero, should be cached
  GF31 mult = TSLOAD(&smallTrig31[height_trigs + G_H + TAIL_TRIG_LINE(line1)]);           // Line multiplier
  trig = cmul(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*2;
#else
  u32 height_trigs = SMALL_HEIGHT*1;
#endif
  // Read pre-computed trig values
  GF31 trig = TOLOAD(&smallTrig31[height_trigs + TAIL_TRIG_LINE(line1)*G_H + me]);
#endif

#if SINGLE_KERNEL
  if (TAIL_SELF_PAIRED(line1)) {
    // Line 0 is special: it pairs with itself, offseted by 1.
    reverse(lds, u + NH/2, true);
    pairSq(NH/2, u,   u + NH/2, trig, true);
    reverse(lds, u + NH/2, true);

    // Line H/2 also pairs with itself (but without offset).
    GF31 trig2 = cmul(trig, TAILTGF31);
    reverse(lds, v + NH/2, false);
    pairSq(NH/2, v,   v + NH/2, trig2, false);
    reverse(lds, v + NH/2, false);
  }
  else {
#else
  if (1) {
#endif
    reverseLine(lds, v);
    pairSq(NH, u, v, trig, false);
    reverseLine(lds, v);
  }

  dependentLaunch();       // Next kernel will be fftMiddleOutGF31 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, v, smallTrig31, 1, me);
  fft_HEIGHT2(lds, u, smallTrig31, 1, me);

  writeTailFusedLine(v, out31, memline2, me);
  writeTailFusedLine(u, out31, memline1, me);
}


//
// Create a kernel that uses a double-wide workgroup (u in half the workgroup, v in the other half)
// We hope to get better occupancy with the reduced register usage
//

#else

#if WAVEFRONT_R2

#if QR25 && NTT_GF31
// Packed complex square. The conjugate pair uses a common correction
// e=(u-conj(v))^2*(1+t). The swap incorporates conjugation, so
// the same 512-point transform kernel serves both directions.
template<int Q> DUAL_FN void qpair(int2& a,int2& b,int2 t) {
  const int2 d=make_int2(a.x-b.x,a.y+b.y);
  const int2 v=qsquare<Q>(d);
  // Pre-scaled t/4. Compute (1+t)/4 times d^2 before the inverse.
  t.x-=2097125;
  const int2 e=qmul<Q>(v,t);
  const int2 A=qsquare<Q>(a),B=qsquare<Q>(b);
  a=make_int2(A.y-e.y,A.x-e.x);
  b=make_int2(B.y+e.y,B.x-e.x);
}
template<int Q> DUAL_FN void qtrunk(int2* u,int2 t,bool self) {
  if(self) {
    int2 dummy=u[0];
    qpair<Q>(u[0],dummy,t);
    dummy=u[4];qpair<Q>(u[4],dummy,make_int2(-t.x,-t.y));
  } else qpair<Q>(u[0],u[4],t);
  qpair<Q>(u[2],u[6],qj(t));
  t=qt8<Q>(t);
  qpair<Q>(u[1],u[5],t);
  qpair<Q>(u[3],u[7],qj(t));
}
DUAL_FN void qtail(GF31* u,GF31 w,bool special) {
  int2 x[8];
#pragma unroll
  for(int k=0;k<8;++k){x[k]=qpick<DQ0>(u[k]);}
  qtrunk<DQ0>(x,qpick<DQ0>(w),special&&get_local_id(0)==0);
#pragma unroll
  for(int k=0;k<8;++k)u[k]=qpack(x[k]);
}
#endif

#if H7_LINK
enum { linkSizeInteger=LDS_BYTES(2) };
void linkBodyInteger(P(T2) out, CP(T2) in, u32 base, Trig smallTrig,u32 linkGroup, void* ldsBase) {
#else
KERNEL_CAP(G_H * 2) tailSquareGF31(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
  u32 linkGroup=get_group_id(0);
#endif
#if H7_LINK && H7_SHARED
  GF31* lds=(GF31*)ldsBase;
#else
  local GF31 lds[LDS_BYTES(2) / sizeof(GF31)];
#endif
#else
KERNEL_CAP(G_H * 2) tailSquareGF31(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
  local GF31 lds[LDS_BYTES(2) / sizeof(GF31)];
#endif
  LDSinit(lds, 2);

  const u32 H = ND / SMALL_HEIGHT;

  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
#if WAVEFRONT_R2
#if !QR25
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTHTRIGGF31);
#endif

  GF31 u[NH];

#if H7_LINK && PFA
  // Only the linked hybrid grid has remapped per-field block ids.
  u32 line_u = pfaTailLine(linkGroup + base, SINGLE_KERNEL);
#else
  u32 line_u = get_line_number(base);
#endif
#else
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTHTRIGGF31);

  GF31 u[NH];

  u32 line_u = get_line_number(base);
#endif
  u32 line_v = TAIL_PARTNER(line_u);
  u32 me = get_local_id(0);
  u32 lowMe = me % G_H;  // lane-id in one of the two halves (half-workgroups).

  // We're going to call the halves "first-half" and "second-half".
  bool isSecondHalf = me >= G_H;

  u32 line = !isSecondHalf ? line_u : line_v;

  dependentLaunchWait();   // Previous kernel was fftMiddleInGF31 that launched dependents before writing GF31 data

  // Read lines u and v
  readTailFusedLine(in31, u, line, lowMe);

#if WAVEFRONT_R2
  u32 zerohack = ZEROHACK_H * (u32) linkGroup / 131072;
#if QR25
  TrigGF31 dt=(TrigGF31)smallTrig;
  qFFT(lds,u,dt,2,lowMe);
  GF31 wt=TFLOAD(&dt[4096+TAIL_TRIG_LINE(line_u)*128+me]);
  revLineOrSelf(lds,u,TAIL_SELF_PAIRED(line_u));
  qtail(u,wt,TAIL_SELF_PAIRED(line_u));
  revLineOrSelf(lds,u,TAIL_SELF_PAIRED(line_u));
  dependentLaunch();
  qFFT(lds,u,dt,2,lowMe,true);
#else
  fft_HEIGHT1(lds + zerohack, u, smallTrig31 + zerohack, 2, lowMe);

  // Do a little bit of memory access and a little bit of math.  Good on a Radeon VII.
#if TAIL_TRIGS31 >= 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*2;
  // Read a hopefully cached line of data and one non-cached GF31 per line
  GF31 trig = TFLOAD(&smallTrig31[height_trigs + lowMe]);                                 // Trig values for line zero, should be cached
  GF31 mult = TSLOAD(&smallTrig31[height_trigs + G_H + TAIL_TRIG_LINE(line_u)*2 + isSecondHalf]);         // Two multipliers.  One for line u, one for line v.
  trig = cmul(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*2;
  // Read pre-computed trig values
  GF31 trig = TOLOAD(&smallTrig31[height_trigs + TAIL_TRIG_LINE(line_u)*G_H*2 + me]);
#endif

#if SINGLE_KERNEL
  // Lines 0 and H/2 are special: they pair with themselves, line 0 is offseted by 1.  They are handled by the same code as the
  // other line pairs (see revLineOrSelf) so the compiler does not size the kernel's registers for a separate line-0 path.
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
  pairSq(NH/2, u, u + NH/2, trig, TAIL_SELF_PAIRED(line_u));
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
#else
  revCrossLine(lds, u);
  pairSq(NH/2, u, u + NH/2, trig, false);
  revCrossLine(lds, u);
#endif

  dependentLaunch();       // Next kernel will be fftMiddleOutGF31 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, u, smallTrig31, 2, lowMe);

  // Write lines u and v
#endif
  writeTailFusedLine(u, out31, transPos(line, MIDDLE, WIDTH), lowMe);
}
#if H7_LINK
// Two fields use independent blocks. Both have the same 512x7x512
// geometry but retain their original, different PFA partner mappings.
KERNEL_CAP(G_H * 2) tailSquareGF31(P(T2) out, CP(T2) in, u32 base, Trig smallTrig
#if QR25
    ,Trig qtab
#endif
  ) {
  const u32 block=get_group_id(0);
  const u32 n=WIDTH*MIDDLE/2;
#if (H7_LINK & 3) == 3
  const bool isF=block<n;
  const u32 id=isF?block:block-n;
#else
  const u32 tile=(H7_LINK & 3)==1 ? 1 : ((H7_LINK & 3)==2 ? 16 : 64);
  const bool isF=(block&tile)==0;
  const u32 id=(block/(tile*2))*tile+(block&(tile-1));
#endif
  // Every thread in this block follows the same branch, so both
  // transforms can use the same storage. Retain the larger byte count.
#if H7_SHARED
  local F2 scratch[((linkSizeFP>linkSizeInteger?linkSizeFP:linkSizeInteger)+sizeof(F2)-1)/sizeof(F2)];
  void* workspace=scratch;
#else
  void* workspace=0;
#endif
  if (isF != (H7_LINK > 4)) linkBodyFP(out,in,base,smallTrig,id,workspace);
#if QR25
  else linkBodyInteger(out,in,base,qtab,id,workspace);
#else
  else linkBodyInteger(out,in,base,smallTrig,id,workspace);
#endif
}
#endif

#else
  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrig31 + zerohack, 2, lowMe);

  // Do a little bit of memory access and a little bit of math.  Good on a Radeon VII.
#if TAIL_TRIGS31 >= 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*1;
  // Read a hopefully cached line of data and one non-cached GF31 per line
  GF31 trig = TFLOAD(&smallTrig31[height_trigs + lowMe]);                                 // Trig values for line zero, should be cached
  GF31 mult = TSLOAD(&smallTrig31[height_trigs + G_H + TAIL_TRIG_LINE(line_u)*2 + isSecondHalf]);         // Two multipliers.  One for line u, one for line v.
  trig = cmul(trig, mult);

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
  u32 height_trigs = SMALL_HEIGHT*1;
  // Read pre-computed trig values
  GF31 trig = TOLOAD(&smallTrig31[height_trigs + TAIL_TRIG_LINE(line_u)*G_H*2 + me]);
#endif

#if SINGLE_KERNEL
  // Lines 0 and H/2 are special: they pair with themselves, line 0 is offseted by 1.  They are handled by the same code as the
  // other line pairs (see revLineOrSelf) so the compiler does not size the kernel's registers for a separate line-0 path.
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
  pairSq(NH/2, u, u + NH/2, trig, TAIL_SELF_PAIRED(line_u));
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
#else
  revCrossLine(lds, u);
  pairSq(NH/2, u, u + NH/2, trig, false);
  revCrossLine(lds, u);
#endif

  dependentLaunch();       // Next kernel will be fftMiddleOutGF31 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, u, smallTrig31, 2, lowMe);

  // Write lines u and v
  writeTailFusedLine(u, out31, transPos(line, MIDDLE, WIDTH), lowMe);
}
#endif

#endif

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

void OVERLOAD onePairSq(GF61* pa, GF61* pb, GF61 t_squared, const u32 t_squared_type) {
#if WAVEFRONT_R2
#if PAIR61
  // If a=x+conj(y), b=x-conj(y), the two squares share the correction
  // E=(1+i^j*t)b^2. They are 4*x^2-E and 4*y^2-conj(E).
  const GF61 x=*pa, y=*pb;
  const GF61 delta=U2(x.x+neg(y.x,2),x.y+y.y);
  const GF61 b2=csq(delta,4,3);
#if PAIR61 == 1
  const GF61 z=cmul(b2,t_squared);
  GF61 e=addq(b2,z);
  if (t_squared_type==1) e=addiq(b2,z);
  if (t_squared_type==2) e=subq(b2,z);
  if (t_squared_type==3) e=subiq(b2,z);
#else
  GF61 w=t_squared;
  if (t_squared_type==1) w=U2(neg(w.y),w.x);
  if (t_squared_type==2) w=neg(w);
  if (t_squared_type==3) w=U2(w.y,neg(w.x));
  ++w.x;
  const GF61 e=cmul(b2,w);
#endif
#if PAIR61 == 3
  const GF61 minusE=neg(e,2);
  const GF61 a2=csqaq(x+x,minusE,3);
  const GF61 bq=csqaq(y+y,U2(minusE.x,e.y),3);
  *pa=SWAP_XY(modM61(a2)); *pb=SWAP_XY(modM61(bq));
#else
  // csqq(2x),csqq(2y) lie in 0..2P+epsilon. Both components of e are
  // in -P-epsilon..2P+epsilon, so all biased sums fit in [0,7P].
  const GF61 a2=csqq(x+x,3), bq=csqq(y+y,3);
  const GF61 aout=modM61q(a2-e,3);
  const GF61 bout=modM61q(U2(bq.x-e.x,bq.y+e.y),3,2);
  *pa=SWAP_XY(aout); *pb=SWAP_XY(bout);
#endif
#else
  GF61 a = *pa, b = *pb;
  GF61 a2, b2, b2t2, ab, c, d;

// This code saves one wideMul but could result in higher register usage or less freedom scheduling integer ops.  The real world benefit from this
// version is miniscule.  The old code is still available (for now).
#if !DISABLE_NEW_ONEPAIRSQ
  X2qconjb(&a, &b);                             // X2(a, conjugate(b)).  a.x range is 0..2+, a.y range is -1-..1+, b.x range is -1-..1+, b.y range is 0..2+
  // Compute -2ab as a^2 + b^2 - (a + b)^2.  a + b is twice the original a: the conjugate(b) terms cancel, so ab range is 0..2+ (a negative
  // a.y or b.x wraps harmlessly in u64).  Before the M61 offsets below, so csqnaq needs no modM61 of ab.
  ab = addq(a, b);
  a.y += 2*M61;                                 // a range is  0..2+ / 1-..3+
  b.x += 2*M61;                                 // b range is 1-..3+ / 0..2+

  a2 = csqq(a, 3, 4);                           // a2 = a^2, a2 range is 0..2+
  b2 = csq(b, 4, 3);                            // b2 = b^2, b2 range is 0..1+

  d = csqnaq(ab, a2, 3);                        // a^2 - (a + b)^2, range is 0..2+ (128-bit weakModM61s)
  d = addq(d, b2);                              // d = -2ab = a^2 + b^2 - (a + b)^2, range is 0..3+

  b2t2 = cmul(b2, t_squared);                   // b2t2 = b^2 * t_squared, b2t2 range is 0..1+

  if (t_squared_type == 0) {                    // mul t_squared by 1
    c = subq(a2, b2t2);                         // c range is -1-..2+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c range is -4-..2+, d.x range is -1-..5+, d.y range is -5-..1+
    c = modM61q(c, 5);
    d = modM61q(d, 2, 6);
  }
  if (t_squared_type == 1) {                    // mul t_squared by i
    c = subiq(a2, b2t2);                        // c.x range is 0..3+, c.y range is -1-..2+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c.x range is -3-..3+, c.y range is -4-..2+, d.x range is 0..6+, d.y range is -5-..1+
    c = modM61q(c, 4, 5);
    d = modM61q(d, 0, 6);
  }
  if (t_squared_type == 2) {                    // mul t_squared by -1
    c = addq(a2, b2t2);                         // c range is 0..3+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c range is -3-..3+, d.x range is 0..6+, d.y range is -6-..0
    c = modM61q(c, 4);
    d = modM61q(d, 0, 7);
  }
  if (t_squared_type == 3) {                    // mul t_squared by -i
    c = addiq(a2, b2t2);                        // c.x range is -1-..2+, c.y range is 0..3+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c.x range is -4-..2+, c.y range is -3-..3+, d.x range is -1-..5+, d.y range is -6-..0
    c = modM61q(c, 5, 4);
    d = modM61q(d, 2, 7);
  }
#else
  X2conjb(a, b);                                // X2(a, conjugate(b))
  a2 = csqq(a, 2);                              // a2 = a^2, a2.x range is 0..7+, a2.y range is 0..2+
  a2.x = modM61(a2.x);                          // a2.x range is 0..1+, a2.y range is 0..2+
  b2t2 = cmul(csq(b), t_squared);               // b2t2 = b^2 * t_squared, b2t2 range is 0..1+
  d = cmul(a, b); d = d + d;                    // d = 2ab, d range is 0..2+
  if (t_squared_type == 0) {                    // mul t_squared by 1
    c = subq(a2, b2t2);                         // c.x range is -1..2+, c.y range is -1-..3+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is -1-..4+, c.y range is -1-..5+, d.x range is -3-..2+, d.y range is -3-..3+
    c = modM61q(c, 2);
    d = modM61q(d, 4);
  }
  if (t_squared_type == 1) {                    // mul t_squared by i
    c = subiq(a2, b2t2);                        // c.x range is 0..3+, c.y range is -1-..3+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is 0..5+, c.y range is -1..5+, d.x range is -2-..3+, d.y range is -3-..3+
    c = modM61q(c, 0, 2);
    d = modM61q(d, 4);
  }
  if (t_squared_type == 2) {                    // mul t_squared by -1
    c = addq(a2, b2t2);                         // c.x range is 0..3+, c.y range is 0..4+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is 0..5+, c.y range is 0..6+, d.x range is -2-..3+, d.y range is -4-..2+
    c = modM61q(c, 0);
    d = modM61q(d, 3, 5);
  }
  if (t_squared_type == 3) {                    // mul t_squared by -i
    c = addiq(a2, b2t2);                        // c.x range is -1-..2+, c.y range is 0..4+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is -1-..4+, c.y range is 0..6+, d.x range is -3-..2+, d.y range is -4-..2+
    c = modM61q(c, 2, 0);
    d = modM61q(d, 4, 5);
  }
#endif
  *pa = SWAP_XY(c), *pb = SWAP_XY(d);
#endif
#else
  GF61 a = *pa, b = *pb;
  GF61 a2, b2, b2t2, ab, c, d;

// This code saves one wideMul but could result in higher register usage or less freedom scheduling integer ops.  The real world benefit from this
// version is miniscule.  The old code is still available (for now).
#if !DISABLE_NEW_ONEPAIRSQ
  X2qconjb(&a, &b);                             // X2(a, conjugate(b)).  a.x range is 0..2+, a.y range is -1-..1+, b.x range is -1-..1+, b.y range is 0..2+
  // Compute -2ab as a^2 + b^2 - (a + b)^2.  a + b is twice the original a: the conjugate(b) terms cancel, so ab range is 0..2+ (a negative
  // a.y or b.x wraps harmlessly in u64).  Before the M61 offsets below, so csqnaq needs no modM61 of ab.
  ab = addq(a, b);
  a.y += 2*M61;                                 // a range is  0..2+ / 1-..3+
  b.x += 2*M61;                                 // b range is 1-..3+ / 0..2+

  a2 = csqq(a, 3, 4);                           // a2 = a^2, a2 range is 0..2+
  b2 = csq(b, 4, 3);                            // b2 = b^2, b2 range is 0..1+

  d = csqnaq(ab, a2, 3);                        // a^2 - (a + b)^2, range is 0..2+ (128-bit weakModM61s)
  d = addq(d, b2);                              // d = -2ab = a^2 + b^2 - (a + b)^2, range is 0..3+

  b2t2 = cmul(b2, t_squared);                   // b2t2 = b^2 * t_squared, b2t2 range is 0..1+

  if (t_squared_type == 0) {                    // mul t_squared by 1
    c = subq(a2, b2t2);                         // c range is -1-..2+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c range is -4-..2+, d.x range is -1-..5+, d.y range is -5-..1+
    c = modM61q(c, 5);
    d = modM61q(d, 2, 6);
  }
  if (t_squared_type == 1) {                    // mul t_squared by i
    c = subiq(a2, b2t2);                        // c.x range is 0..3+, c.y range is -1-..2+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c.x range is -3-..3+, c.y range is -4-..2+, d.x range is 0..6+, d.y range is -5-..1+
    c = modM61q(c, 4, 5);
    d = modM61q(d, 0, 6);
  }
  if (t_squared_type == 2) {                    // mul t_squared by -1
    c = addq(a2, b2t2);                         // c range is 0..3+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c range is -3-..3+, d.x range is 0..6+, d.y range is -6-..0
    c = modM61q(c, 4);
    d = modM61q(d, 0, 7);
  }
  if (t_squared_type == 3) {                    // mul t_squared by -i
    c = addiq(a2, b2t2);                        // c.x range is -1-..2+, c.y range is 0..3+
    X2qt2_conjb(&c, &d);                        // X2(c, -d); d = conjugate(d); c.x range is -4-..2+, c.y range is -3-..3+, d.x range is -1-..5+, d.y range is -6-..0
    c = modM61q(c, 5, 4);
    d = modM61q(d, 2, 7);
  }
#else
  X2conjb(a, b);                                // X2(a, conjugate(b))
  a2 = csqq(a, 2);                              // a2 = a^2, a2.x range is 0..7+, a2.y range is 0..2+
  a2.x = modM61(a2.x);                          // a2.x range is 0..1+, a2.y range is 0..2+
  b2t2 = cmul(csq(b), t_squared);               // b2t2 = b^2 * t_squared, b2t2 range is 0..1+
  d = cmul(a, b); d = d + d;                    // d = 2ab, d range is 0..2+
  if (t_squared_type == 0) {                    // mul t_squared by 1
    c = subq(a2, b2t2);                         // c.x range is -1..2+, c.y range is -1-..3+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is -1-..4+, c.y range is -1-..5+, d.x range is -3-..2+, d.y range is -3-..3+
    c = modM61q(c, 2);
    d = modM61q(d, 4);
  }
  if (t_squared_type == 1) {                    // mul t_squared by i
    c = subiq(a2, b2t2);                        // c.x range is 0..3+, c.y range is -1-..3+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is 0..5+, c.y range is -1..5+, d.x range is -2-..3+, d.y range is -3-..3+
    c = modM61q(c, 0, 2);
    d = modM61q(d, 4);
  }
  if (t_squared_type == 2) {                    // mul t_squared by -1
    c = addq(a2, b2t2);                         // c.x range is 0..3+, c.y range is 0..4+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is 0..5+, c.y range is 0..6+, d.x range is -2-..3+, d.y range is -4-..2+
    c = modM61q(c, 0);
    d = modM61q(d, 3, 5);
  }
  if (t_squared_type == 3) {                    // mul t_squared by -i
    c = addiq(a2, b2t2);                        // c.x range is -1-..2+, c.y range is 0..4+
    X2q_conjb(&c, &d);                          // X2(c, d); d = conjugate(d); c.x range is -1-..4+, c.y range is 0..6+, d.x range is -3-..2+, d.y range is -4-..2+
    c = modM61q(c, 2, 0);
    d = modM61q(d, 4, 5);
  }
#endif
  *pa = SWAP_XY(c), *pb = SWAP_XY(d);
#endif
}

void OVERLOAD pairSq(u32 N, GF61 *u, GF61 *v, GF61 base_squared, bool special) {
  u32 me = get_local_id(0);

  // Always unroll: NH / 4 is a compile-time constant, and a rolled loop indexes u[] and v[] at run time, which puts them in local memory
  // (NVRTC 12.8 left the GF61 version rolled: 128 bytes of local memory in tailSquareGF61).
  #pragma unroll
  for (i32 i = 0; i < NH / 4; ++i, base_squared = mul_t8(base_squared)) {
    if (special && i == 0 && me == 0) {
#if PFA
      // The two self-paired elements of a PFA tail line have t^2 = w^k3 and -w^k3 (w a PFA-th root of unity), not 1 and -1.  Use the general
      // formula with each element as its own partner.
      GF61 self = u[i];
      onePairSq(&u[i], &self, base_squared, 0);
      self = v[i];
      onePairSq(&v[i], &self, base_squared, 2);
#else
      u[i] = SWAP_XY(mul2(foo(u[i])));
      v[i] = SWAP_XY(shl(csq(v[i]), 2));
#endif
    } else {
      onePairSq(&u[i], &v[i], base_squared, 0);
    }

    if (N == NH) {
      onePairSq(&u[i+NH/2], &v[i+NH/2], base_squared, 2);
    }

    onePairSq(&u[i+NH/4], &v[i+NH/4], base_squared, 1);

    if (N == NH) {
      onePairSq(&u[i+3*NH/4], &v[i+3*NH/4], base_squared, 3);
    }
  }
}

#if !SINGLE_KERNEL
// The kernel tailSquareZero handles the special cases in tailSquare, i.e. the lines 0 and H/2
// This kernel is launched with 2 workgroups (handling line 0, resp. H/2)
#if WAVEFRONT_R2
KERNEL(G_H) tailSquareZeroGF61(P(T2) out, CP(T2) in, Trig smallTrig) {
#else
KERNEL(G_H) tailSquareZeroGF61(PA_TS(T2) out, CPA_TS(T2) in, Trig smallTrig) {
#endif
  local GF61 lds[LDS_BYTES(1) / sizeof(GF61)];
  LDSinit(lds, 1);

  const u32 H = ND / SMALL_HEIGHT;

  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 smallTrig61 = (TrigGF61) (smallTrig + DISTHTRIGGF61);

  GF61 u[NH];

  // This kernel in executed in two workgroups.
  u32 which = get_group_id(0);
#if PFA
  // 2 * PFA workgroups: lines 0 and PFA_TW/2 of each row frequency k3
  assert(which < 2 * PFA);
  u32 line = which / 2 * PFA_TW + (which & 1) * (PFA_TW / 2);
  u32 tline = pfaTailTrigIndex(which / 2 * PFA_TW) * 2 + (which & 1);    // Double-wide trig layout index of the line
  bool self_offset = !(which & 1);                                     // Line kx=0 pairs with itself offset by 1
#else
  assert(which < 2);

  u32 line = which ? (H/2) : 0;
  u32 tline = which;
  bool self_offset = !which;
#endif
  u32 me = get_local_id(0);

  dependentLaunch();       // Next kernel will be tailSquareGF61 which must dependentLaunchWait before reading data from fftMiddleInGF61
  dependentLaunchWait();   // Previous kernel was fftMiddleInGF61 that launched dependents before writing GF61 data

  readTailFusedLine(in61, u, line, me);

  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*3;
#else
  u32 height_trigs = SMALL_HEIGHT*2;
#endif
#if TAIL_TRIGS61 >= 1
  GF61 trig = TFLOAD(&smallTrig61[height_trigs + me]);
#if SINGLE_WIDE
  GF61 mult = TSLOAD(&smallTrig61[height_trigs + G_H + TAIL_TRIG_LINE(line)]);
#else
  GF61 mult = TSLOAD(&smallTrig61[height_trigs + G_H + tline]);
#endif
#if WAVEFRONT_R2
  trig = cmul(trig, mult);
#else
  trig = cmulTwid(trig, mult);
#endif
#else
#if SINGLE_WIDE
  GF61 trig = TOLOAD(&smallTrig61[height_trigs + TAIL_TRIG_LINE(line)*G_H + me]);
#else
  GF61 trig = TOLOAD(&smallTrig61[height_trigs + tline*G_H + me]);
#endif
#endif

  fft_HEIGHT1(lds, u, smallTrig61, 1, me);
  reverse(lds, u + NH/2, self_offset);
  pairSq(NH/2, u,   u + NH/2, trig, self_offset);
  reverse(lds, u + NH/2, self_offset);

  fft_HEIGHT2(lds, u, smallTrig61, 1, me);
  writeTailFusedLine(u, out61, transPos(line, MIDDLE, WIDTH), me);
}
#endif

#if SINGLE_WIDE

#if WAVEFRONT_R2
KERNEL_CAP(G_H) tailSquareGF61(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
#else
KERNEL_CAP(G_H) tailSquareGF61(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
#endif
  local GF61 lds[LDS_BYTES(1) / sizeof(GF61)];
  LDSinit(lds, 1);

  const u32 H = ND / SMALL_HEIGHT;

  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 smallTrig61 = (TrigGF61) (smallTrig + DISTHTRIGGF61);

  GF61 u[NH], v[NH];

  u32 line1 = get_line_number(base);
  u32 line2 = TAIL_PARTNER(line1);
  u32 memline1 = transPos(line1, MIDDLE, WIDTH);
  u32 memline2 = transPos(line2, MIDDLE, WIDTH);

  u32 me = get_local_id(0);

  dependentLaunchWait();   // Previous kernel was fftMiddleInGF61 that launched dependents before writing GF61 data

  readTailFusedLine(in61, u, line1, me);
  readTailFusedLine(in61, v, line2, me);

  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrig61 + zerohack, 1, me);
  fft_HEIGHT1(lds + zerohack, v, smallTrig61 + zerohack, 1, me);

  // Do a little bit of memory access and a little bit of math.
#if TAIL_TRIGS61 >= 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*3;
  // Read a hopefully cached line of data and one non-cached GF61 per line
  GF61 trig = TFLOAD(&smallTrig61[height_trigs + me]);                    // Trig values for line zero, should be cached
  GF61 mult = TSLOAD(&smallTrig61[height_trigs + G_H + TAIL_TRIG_LINE(line1)]);           // Line multiplier
  trig = cmul(trig, mult);
#else
  u32 height_trigs = SMALL_HEIGHT*2;
  // Read a hopefully cached line of data and one non-cached GF61 per line
  GF61 trig = TFLOAD(&smallTrig61[height_trigs + me]);                    // Trig values for line zero, should be cached
  GF61 mult = TSLOAD(&smallTrig61[height_trigs + G_H + TAIL_TRIG_LINE(line1)]);           // Line multiplier
  trig = cmulTwid(trig, mult);
#endif

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*3;
#else
  u32 height_trigs = SMALL_HEIGHT*2;
#endif
  // Read pre-computed trig values
  GF61 trig = TOLOAD(&smallTrig61[height_trigs + TAIL_TRIG_LINE(line1)*G_H + me]);
#endif

#if SINGLE_KERNEL
  if (TAIL_SELF_PAIRED(line1)) {
    // Line 0 is special: it pairs with itself, offseted by 1.
    reverse(lds, u + NH/2, true);
    pairSq(NH/2, u,   u + NH/2, trig, true);
    reverse(lds, u + NH/2, true);

    // Line H/2 also pairs with itself (but without offset).
    GF61 trig2 = cmul(trig, TAILTGF61);
    reverse(lds, v + NH/2, false);
    pairSq(NH/2, v,   v + NH/2, trig2, false);
    reverse(lds, v + NH/2, false);
  }
  else {
#else
  if (1) {
#endif
    reverseLine(lds, v);
    pairSq(NH, u, v, trig, false);
    reverseLine(lds, v);
  }

  dependentLaunch();       // Next kernel will be fftMiddleOutGF61 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, v, smallTrig61, 1, me);
  fft_HEIGHT2(lds, u, smallTrig61, 1, me);

  writeTailFusedLine(v, out61, memline2, me);
  writeTailFusedLine(u, out61, memline1, me);
}


//
// Create a kernel that uses a double-wide workgroup (u in half the workgroup, v in the other half)
// We hope to get better occupancy with the reduced register usage
//

#else

#if WAVEFRONT_R2
KERNEL_CAP(G_H * 2) tailSquareGF61(P(T2) out, CP(T2) in, u32 base, Trig smallTrig) {
#else
KERNEL_CAP(G_H * 2) tailSquareGF61(PA_TS(T2) out, CPA_TS(T2) in, u32 base, Trig smallTrig) {
#endif
  local GF61 lds[LDS_BYTES(2) / sizeof(GF61)];
  LDSinit(lds, 2);

  const u32 H = ND / SMALL_HEIGHT;

  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 smallTrig61 = (TrigGF61) (smallTrig + DISTHTRIGGF61);

  GF61 u[NH];

  u32 line_u = get_line_number(base);
  u32 line_v = TAIL_PARTNER(line_u);
  u32 me = get_local_id(0);
  u32 lowMe = me % G_H;  // lane-id in one of the two halves (half-workgroups).

  // We're going to call the halves "first-half" and "second-half".
  bool isSecondHalf = me >= G_H;

  u32 line = !isSecondHalf ? line_u : line_v;

  dependentLaunchWait();   // Previous kernel was fftMiddleInGF61 that launched dependents before writing GF61 data

  // Read lines u and v
  readTailFusedLine(in61, u, line, lowMe);

  u32 zerohack = ZEROHACK_H * (u32) get_group_id(0) / 131072;
  fft_HEIGHT1(lds + zerohack, u, smallTrig61 + zerohack, 2, lowMe);

  // Do a little bit of memory access and a little bit of math.  Good on a Radeon VII.
#if TAIL_TRIGS61 >= 1
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*3;
  // Read a hopefully cached line of data and one non-cached GF61 per line
  GF61 trig = TFLOAD(&smallTrig61[height_trigs + lowMe]);                                 // Trig values for line zero, should be cached
  GF61 mult = TSLOAD(&smallTrig61[height_trigs + G_H + TAIL_TRIG_LINE(line_u)*2 + isSecondHalf]);         // Two multipliers.  One for line u, one for line v.
  trig = cmul(trig, mult);
#else
  u32 height_trigs = SMALL_HEIGHT*2;
  // Read a hopefully cached line of data and one non-cached GF61 per line
  GF61 trig = TFLOAD(&smallTrig61[height_trigs + lowMe]);                                 // Trig values for line zero, should be cached
  GF61 mult = TSLOAD(&smallTrig61[height_trigs + G_H + TAIL_TRIG_LINE(line_u)*2 + isSecondHalf]);         // Two multipliers.  One for line u, one for line v.
  trig = cmulTwid(trig, mult);
#endif

  // On consumer-grade GPUs, it is likely beneficial to read all trig values.
#else
  // Calculate number of trig values used by fft_HEIGHT (see genSmallTrigCombo in trigBufCache.cpp)
  // The trig values used here are pre-computed and stored after the fft_HEIGHT trig values.
#if WAVEFRONT_R2
  u32 height_trigs = SMALL_HEIGHT*3;
#else
  u32 height_trigs = SMALL_HEIGHT*2;
#endif
  // Read pre-computed trig values
  GF61 trig = TOLOAD(&smallTrig61[height_trigs + TAIL_TRIG_LINE(line_u)*G_H*2 + me]);
#endif

#if WAVEFRONT_R2
#if VECTOR_EXCHANGE61 >= 11 && VECTOR_EXCHANGE61 <= 14 && VECTORPAD61 == 3 && NTT_GF61 && !NTT_GF31 && !FFT_FP32 && !FFT_FP64 && G_H == 64 && NH == 8 && LDSMUL_H == 1 && LDSPAD_H && SHUFL_BYTES_H >= 8 && SINGLE_KERNEL && ZEROHACK_H == 0
  vectorpad_exchange(lds,u,lowMe,TAIL_SELF_PAIRED(line_u),false);
  pairSq(NH/2,u,u+NH/2,trig,TAIL_SELF_PAIRED(line_u));
  vectorpad_exchange(lds,u,lowMe,TAIL_SELF_PAIRED(line_u),true);
#else
#if SINGLE_KERNEL
  // Lines 0 and H/2 are special: they pair with themselves, line 0 is offseted by 1.  They are handled by the same code as the
  // other line pairs (see revLineOrSelf) so the compiler does not size the kernel's registers for a separate line-0 path.
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
  pairSq(NH/2, u, u + NH/2, trig, TAIL_SELF_PAIRED(line_u));
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
#else
  revCrossLine(lds, u);
  pairSq(NH/2, u, u + NH/2, trig, false);
  revCrossLine(lds, u);
#endif

#endif

  dependentLaunch();       // Next kernel will be fftMiddleOutGF61 which must dependentLaunchWait before reading data

#if VECTOR_EXCHANGE61 >= 11 && VECTOR_EXCHANGE61 <= 14 && VECTORPAD61 == 3 && NTT_GF61 && !NTT_GF31 && !FFT_FP32 && !FFT_FP64 && G_H == 64 && NH == 8 && LDSMUL_H == 1 && LDSPAD_H && SHUFL_BYTES_H >= 8 && SINGLE_KERNEL && ZEROHACK_H == 0
  vectorpad_reverse_after_exchange(lds,u,smallTrig61,2,lowMe);
#else
  fft_HEIGHT2(lds, u, smallTrig61, 2, lowMe);
#endif
#else
#if SINGLE_KERNEL
  // Lines 0 and H/2 are special: they pair with themselves, line 0 is offseted by 1.  They are handled by the same code as the
  // other line pairs (see revLineOrSelf) so the compiler does not size the kernel's registers for a separate line-0 path.
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
  pairSq(NH/2, u, u + NH/2, trig, TAIL_SELF_PAIRED(line_u));
  revLineOrSelf(lds, u, TAIL_SELF_PAIRED(line_u));
#else
  revCrossLine(lds, u);
  pairSq(NH/2, u, u + NH/2, trig, false);
  revCrossLine(lds, u);
#endif

  dependentLaunch();       // Next kernel will be fftMiddleOutGF61 which must dependentLaunchWait before reading data

  fft_HEIGHT2(lds, u, smallTrig61, 2, lowMe);
#endif

  // Write lines u and v
  writeTailFusedLine(u, out61, transPos(line, MIDDLE, WIDTH), lowMe);
}

#endif

#endif
