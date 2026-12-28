#ifndef NTT_TRANSPOSE31
#define NTT_TRANSPOSE31 0
#endif
#ifndef NTT_TRANSPOSE61
#define NTT_TRANSPOSE61 0
#endif
// Copyright (C) Mihai Preda and George Woltman

#define MIDDLE_KERNEL 1   // see weakModM61 and middleMul
#include "base.cl"
#include "fft-middle.cl"

#define INCLUDE_FILE "middle.cl"
#include "expand.cl"

#if !INPLACE                  // Original implementation (not in place)

#if FFT_FP64

KERNEL_CAP(IN_WG) fftMiddleIn(P(T2) out, CP(T2) in, u32 base, Trig trig) {
  T2 u[MIDDLE];

  u32 SIZEY = IN_WG / IN_SIZEX;

  u32 N = WIDTH / IN_SIZEX;

  u32 g = get_group_id(0);
  u32 gx = g % N;
  u32 gy = g / N;

  u32 me = get_local_id(0);
  u32 mx = me % IN_SIZEX;
  u32 my = me / IN_SIZEX;

  u32 startx = gx * IN_SIZEX;
  u32 starty = gy * SIZEY;

  u32 x = startx + mx;
  u32 y = starty + my;

#if FFT_TYPE == FFT64
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing FP64 data
#endif

  readMiddleInLine(u, in, y, x);

#if PFA
  pfaMiddleIn(u, x, y, trig);
#else
  middleMul2(u, x, y, 1, trig);

  fft_MIDDLE(u);

  middleMul(u, y, trig);
#endif

  dependentLaunch();       // Next kernel will be tailSquareFP64 which must dependentLaunchWait before reading data

#if MIDDLE_IN_LDS_TRANSPOSE
  // Transpose the x and y values
  local T lds[IN_WG / 2 * (MIDDLE <= 8 ? 2 * MIDDLE : MIDDLE)];
  middleShuffle(lds, u, IN_WG, IN_SIZEX, false, 0);
  out += me;  // Threads write sequentially to memory since x and y values are already transposed
#else
  // Adjust out pointer to effect a transpose of x and y values
  out += mx * SIZEY + my;
#endif

  writeMiddleInLine(out, u, gy, gx);
}

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

KERNEL_CAP(IN_WG) fftMiddleIn(P(T2) out, CP(T2) in, u32 base, Trig trig) {
  F2 u[MIDDLE];

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 trigF2 = (TrigFP32) trig;

  u32 SIZEY = IN_WG / IN_SIZEX;

  u32 N = WIDTH / IN_SIZEX;

  u32 g = get_group_id(0);
  u32 gx = g % N;
  u32 gy = g / N;

  u32 me = get_local_id(0);
  u32 mx = me % IN_SIZEX;
  u32 my = me / IN_SIZEX;

  u32 startx = gx * IN_SIZEX;
  u32 starty = gy * SIZEY;

  u32 x = startx + mx;
  u32 y = starty + my;

#if FFT_TYPE == FFT32
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing FP32 data
#endif

  readMiddleInLine(u, inF2, y, x);

#if PFA
  pfaMiddleIn(u, x, y, trigF2);
#else
  middleMul2(u, x, y, 1, trigF2);

  fft_MIDDLE(u);

  middleMul(u, y, trigF2);
#endif

  dependentLaunch();       // Next kernel will be tailSquareFP32 which must dependentLaunchWait before reading data

#if MIDDLE_IN_LDS_TRANSPOSE
  // Transpose the x and y values
  local F lds[IN_WG / 2 * (MIDDLE <= 16 ? 2 * MIDDLE : (MIDDLE + 1) / 2 * 2)];
  middleShuffle(lds, u, IN_WG, IN_SIZEX, false, 0);
  outF2 += me;  // Threads write sequentially to memory since x and y values are already transposed
#else
  // Adjust out pointer to effect a transpose of x and y values
  outF2 += mx * SIZEY + my;
#endif

  writeMiddleInLine(outF2, u, gy, gx);
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

KERNEL_CAP(IN_WG) fftMiddleInGF31(P(T2) out, CP(T2) in, u32 base, Trig trig) {
  GF31 u[MIDDLE];

  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 trig31 = (TrigGF31) (trig + DISTMTRIGGF31);

  u32 SIZEY = IN_WG / IN_SIZEX;

  u32 N = WIDTH / IN_SIZEX;
  
  u32 g = get_group_id(0);
  u32 gx = g % N;
  u32 gy = g / N;

  u32 me = get_local_id(0);
  u32 mx = me % IN_SIZEX;
  u32 my = me / IN_SIZEX;

  u32 startx = gx * IN_SIZEX;
  u32 starty = gy * SIZEY;

  u32 x = startx + mx;
  u32 y = starty + my;

#if FFT_TYPE == FFT31 || FFT_TYPE == FFT3161
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing GF31 data
#endif

  readMiddleInLine(u, in31, y, x);

#if PFA
  pfaMiddleIn(u, x, y, trig31);
#else
  middleMul2(u, x, y, trig31);

  fft_MIDDLE(u);

  middleMul(u, y, trig31);
#endif

  dependentLaunch();       // Next kernel will be tailSquareGF31 which must dependentLaunchWait before reading data

#if MIDDLE_IN_LDS_TRANSPOSE
  // Transpose the x and y values
  local Z31 lds[IN_WG / 2 * (MIDDLE <= 16 ? 2 * MIDDLE : (MIDDLE + 1) / 2 * 2)];
  middleShuffle(lds, u, IN_WG, IN_SIZEX, false, 0);
  out31 += me;  // Threads write sequentially to memory since x and y values are already transposed
#else
  // Adjust out pointer to effect a transpose of x and y values
  out31 += mx * SIZEY + my;
#endif

  writeMiddleInLine(out31, u, gy, gx);
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

KERNEL_CAP(IN_WG) fftMiddleInGF61(P(T2) out, CP(T2) in, u32 base, Trig trig) {
  GF61 u[MIDDLE];

  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 trig61 = (TrigGF61) (trig + DISTMTRIGGF61);

  u32 SIZEY = IN_WG / IN_SIZEX;

  u32 N = WIDTH / IN_SIZEX;

  u32 g = get_group_id(0);
  u32 gx = g % N;
  u32 gy = g / N;

  u32 me = get_local_id(0);
  u32 mx = me % IN_SIZEX;
  u32 my = me / IN_SIZEX;

  u32 startx = gx * IN_SIZEX;
  u32 starty = gy * SIZEY;

  u32 x = startx + mx;
  u32 y = starty + my;

#if FFT_TYPE == FFT61 || FFT_TYPE == FFT3161
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing GF31 data
#endif

  readMiddleInLine(u, in61, y, x);

#if PFA
  pfaMiddleIn(u, x, y, trig61);
#else
  middleMul2(u, x, y, trig61);

  fft_MIDDLE(u);

  middleMul(u, y, trig61);
#endif

  dependentLaunch();       // Next kernel will be tailSquareGF61 which must dependentLaunchWait before reading data

#if MIDDLE_IN_LDS_TRANSPOSE
  // Transpose the x and y values
  local Z61 lds[IN_WG / 2 * (MIDDLE <= 8 ? 2 * MIDDLE : MIDDLE)];
  middleShuffle(lds, u, IN_WG, IN_SIZEX, false, 0);
  out61 += me;  // Threads write sequentially to memory since x and y values are already transposed
#else
  // Adjust out pointer to effect a transpose of x and y values
  out61 += mx * SIZEY + my;
#endif

  writeMiddleInLine(out61, u, gy, gx);
}

#endif




// fftMiddleIn processes lines output by fftP or carryFused.  Call this the x coordinate with range 0..WIDTH-1.  The y coordinate ranges from 0..MIDDLE*SMALL_HEIGHT-1.
// In place transpose processeses blocks of 16 x coordinates by 16 y coordinates.  fftMiddleIn processes processes MIDDLE blocks at a time.
// fftMiddleIn outputs lines for tailSquare.  The y coordinate from 0..SMALL_HEIGHT-1 is transposed into the x coordinate for tailSquare.
//
// fftMiddleIn can work on all the FFT data, in which case we can process blocks in any order.  Sequentially through memory by increasing x coordinates first might be best.
// More interestingly, fftMiddleIn can be configured to work on smaller amounts of FFT data in hopes that the data will stay in the L2 cache during the tailSquare and
// fftMiddleOut kernels.  I call this L2 striping.  In this case we process "columns of FFT data" by processing all the y coordinates to create complete lines for tailSquare.
// We must also output lines x and N-x for tailSquare handling of Hermetian symmetry.

#else           // in place transpose

// L2 striping processes both base_lo and base_hi (see Gpu.cpp) in one kernel call to reduce kernel launch overhead.  There is also some special handling required for the
// first and last stripe groups.  This results in a more complicated map group_id to compute the startx and starty coordinates.
#if L2_STRIPING
void map_striping_group_id(u32 base_lo, u32 g, u32 *startx, u32 *starty) {
  // Old, simple L2 striping code
  // u32 N = SMALL_HEIGHT / INPLACE_TILE;
  // u32 starty = g % N * INPLACE_TILE;
  // u32 startx = base + g / N * INPLACE_TILE;

  // If MIDDLE is odd, the first fftMiddleIn must process the special N/2 tailSquare line from the WIDTH/2 stripe.
  // If MULTI_Q, the first fftMiddleIn in the second queue must also process the 3*WIDTH/4 stripe.
  u32 oneStripeKernelsToExecute = SMALL_HEIGHT / INPLACE_TILE;
  if ((base_lo == 0 && (MIDDLE & 1)) || (MULTI_Q && base_lo == WIDTH / 4)) {
    if (g < oneStripeKernelsToExecute) {
      *startx = base_lo + WIDTH / 2;
      *starty = g * INPLACE_TILE;
      return;
    }
    g -= oneStripeKernelsToExecute;
  }

  // Process stripe group base_lo.
  u32 stripe_group_size = L2_STRIPING;
  u32 kernelsToExecute = stripe_group_size * oneStripeKernelsToExecute;
  if (g < kernelsToExecute) {
    *startx = base_lo + g / oneStripeKernelsToExecute * INPLACE_TILE;
    *starty = g % oneStripeKernelsToExecute * INPLACE_TILE;
    return;
  }
  g -= kernelsToExecute;

  // Process stripe group base_hi.  The last group must take into account that the first stripe may have already been processed.
  u32 base_hi = WIDTH - stripe_group_size * INPLACE_TILE - base_lo;
  if ((base_hi == WIDTH / 2 && (MIDDLE & 1)) || (MULTI_Q && base_hi == 3 * WIDTH / 4)) base_hi += INPLACE_TILE;
  *startx = base_hi + g / oneStripeKernelsToExecute * INPLACE_TILE;
  *starty = g % oneStripeKernelsToExecute * INPLACE_TILE;
}
#endif

#if FFT_FP64

KERNEL_CAP((INPLACE_TILE*INPLACE_TILE)) fftMiddleIn(P(T2) out, P(T2) in, u32 base, Trig trig) {
  assert(out == in);
  T2 u[MIDDLE];

  u32 g = get_group_id(0);
#if L2_STRIPING
  u32 startx, starty;
  map_striping_group_id(base, g, &startx, &starty);
  u32 zerohack = (MIDDLE >= INPLACE_TILE) ? 0 : g / 131072;  // Rocm optimizer goes bonkers if zerohack used when MIDDLE=INPLACE_TILE
#elif INPLACE == 1                                 // nVidia friendly padding
  u32 N = SMALL_HEIGHT / INPLACE_TILE;
  u32 starty = g % N * INPLACE_TILE;
  u32 startx = g / N * INPLACE_TILE;
  u32 zerohack = g / 131072;                       // A super tiny benefit (much smaller than margin of error) on TitanV
#else                                              // AMD friendly padding, vary x fast?  I've no explanation for why that would be better
  u32 N = WIDTH / INPLACE_TILE;
  u32 startx = g % N * INPLACE_TILE;
  u32 starty = g / N * INPLACE_TILE;
  u32 zerohack = (MIDDLE >= INPLACE_TILE) ? 0 : g / 131072;  // Rocm optimizer goes bonkers if zerohack used when MIDDLE=INPLACE_TILE
#endif

  u32 me = get_local_id(0);
  u32 x = startx + me % INPLACE_TILE;
  u32 y = starty + me / INPLACE_TILE;

#if FFT_TYPE == FFT64
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing FP64 data
#endif

  readMiddleInLine(u, in, y, x);

#if PFA
  pfaMiddleIn(u, x, y, trig);
#else
  middleMul2(u, x, y, 1, trig);

  fft_MIDDLE(u);

  middleMul(u, y, trig);
#endif

  dependentLaunch();       // Next kernel will be tailSquareFP64 which must dependentLaunchWait before reading data

  // Transpose the x and y values
  local T2 lds[(INPLACE_TILE*INPLACE_TILE)];
  middleShuffle(lds, u);

  writeMiddleInLine(in + zerohack, u, y, x);
}

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

#if H7_LINK
void linkBodyFP(P(T2) out, P(T2) in, u32 base, Trig trig,u32 linkGroup) {
#else
KERNEL_CAP((INPLACE_TILE*INPLACE_TILE)) fftMiddleIn(P(T2) out, P(T2) in, u32 base, Trig trig) {
  u32 linkGroup=get_group_id(0);
#endif
  assert(out == in);
  F2 u[MIDDLE];

  P(F2) inF2 = (P(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 trigF2 = (TrigFP32) trig;

  u32 g = linkGroup;
#if L2_STRIPING
  u32 startx, starty;
  map_striping_group_id(base, g, &startx, &starty);
  u32 zerohack = 0;                                // Need to test if g / 131072 is of any benefit
#elif INPLACE == 1                                 // nVidia friendly padding
  u32 N = SMALL_HEIGHT / INPLACE_TILE;
  u32 starty = g % N * INPLACE_TILE;
  u32 startx = g / N * INPLACE_TILE;
  u32 zerohack = 0;                                // Need to test if g / 131072 is of any benefit
#else                                              // AMD friendly padding, vary x fast?  I've no explanation for why that would be better
  u32 N = WIDTH / INPLACE_TILE;
  u32 startx = g % N * INPLACE_TILE;
  u32 starty = g / N * INPLACE_TILE;
  u32 zerohack = (MIDDLE >= INPLACE_TILE) ? 0 : g / 131072;  // Rocm optimizer goes bonkers if zerohack used when MIDDLE=INPLACE_TILE (for FP64, FP32 untimed)
#endif

  u32 me = get_local_id(0);
#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE == 8 || INPLACE_TILE == 16) && (H7_STORE32 & 7) && (H7_STORE32 & 7) <= 5 && !H7_X32
  // A warp owns a contiguous group of smaller rectangles. In
  // layout 5 the two 4x4 squares in each warp are a transposed
  // pair or two diagonal squares, closed under the permutation.
  const u32 size=INPLACE_TILE, layout=H7_STORE32&7;
  u32 ix,iy;
  if (layout==5) {
    const u32 block=me>>5, halfId=(me>>4)&1;
    const u32 delta=(size==8)?block:(block>>1), v=block&1;
    const u32 col=size==8?halfId:(delta<2?2*v+halfId:2*halfId+(v^((delta&1)*halfId)));
    ix=4*col+(me&3); iy=4*(col^delta)+((me>>2)&3);
  } else {
    const u32 w=layout==1?size:layout==2?8:layout==3?4:(size==8?4:2);
    const u32 h=32/w, block=me>>5;
    ix=(block%(size/w))*w+(me%w);
    iy=(block/(size/w))*h+((me&31)/w);
  }
  u32 x=startx+ix, y=starty+iy;
#else
  u32 x = startx + me % INPLACE_TILE;
  u32 y = starty + me / INPLACE_TILE;
#endif

#if FFT_TYPE == FFT32
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing FP32 data
#endif

  readMiddleInLine(u, inF2, y, x);
#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE == 8 || INPLACE_TILE == 16) && (H7_STORE32 & 7) && (H7_STORE32 & 7) <= 5 && !H7_X32 && (H7_STORE32 & 8)
  if (layout==5) __syncwarp(0xffffffffu); else __syncthreads();
#endif

#if PFA
  pfaMiddleIn(u, x, y, trigF2);
#else
  middleMul2(u, x, y, 1, trigF2);

  fft_MIDDLE(u);

  middleMul(u, y, trigF2);
#endif

  dependentLaunch();       // Next kernel will be tailSquareFP32 which must dependentLaunchWait before reading data

#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE == 8 || INPLACE_TILE == 16) && (H7_STORE32 & 7) && (H7_STORE32 & 7) <= 5 && !H7_X32
  // Every source address in the tile has been consumed. Each
  // lane can now write its seven rows at the transposed address.
#if !(H7_STORE32 & 8)
  if (layout==5) __syncwarp(0xffffffffu); else __syncthreads();
#endif
  writeMiddleInLine(inF2, u, starty+ix, startx+iy);
#else
  // Transpose the x and y values
#if H7_X32 == 1
  local F2 lds[(INPLACE_TILE*INPLACE_TILE)*MIDDLE];
  const u32 area = INPLACE_TILE*INPLACE_TILE;
  u32 p1,p2;
  middleShuffleIdx(area,INPLACE_TILE,&p1,&p2);
  for (u32 i=0;i<MIDDLE;++i) lds[i*area+p1]=u[i];
  bar();
  for (u32 i=0;i<MIDDLE;++i) u[i]=lds[i*area+p2];
#elif H7_X32 == 2
  local F lds[(INPLACE_TILE*INPLACE_TILE)*MIDDLE];
  middleShuffle(lds,u,INPLACE_TILE*INPLACE_TILE,INPLACE_TILE,false,y);
#else
  local F2 lds[(INPLACE_TILE*INPLACE_TILE)*XBUF32];
  middleShuffle(lds, u);
#endif

  writeMiddleInLine(inF2 + zerohack, u, y, x);
#endif
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if H7_LINK
void linkBodyInteger(P(T2) out, P(T2) in, u32 base, Trig trig,u32 linkGroup) {
#else
KERNEL_CAP((INPLACE_TILE31*INPLACE_TILE31)) fftMiddleInGF31(P(T2) out, P(T2) in, u32 base, Trig trig) {
  u32 linkGroup=get_group_id(0);
#endif
  assert(out == in);
  GF31 u[MIDDLE];

  P(GF31) in31 = (P(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
#if QR25
  TrigGF31 trig31=(TrigGF31)trig;
#else
  TrigGF31 trig31 = (TrigGF31) (trig + DISTMTRIGGF31);
#endif

  u32 g = linkGroup;
#if L2_STRIPING
  u32 startx, starty;
  map_striping_group_id(base, g, &startx, &starty);
  u32 zerohack = 0;                                // Need to test if g / 131072 is of any benefit
#elif INPLACE == 1                                 // nVidia friendly padding
  u32 N = SMALL_HEIGHT / INPLACE_TILE31;
  u32 starty = g % N * INPLACE_TILE31;
  u32 startx = g / N * INPLACE_TILE31;
  u32 zerohack = 0;                                // Need to test if g / 131072 is of any benefit
#else                                              // AMD friendly padding, vary x fast?  I've no explanation for why that would be better
  u32 N = WIDTH / INPLACE_TILE31;
  u32 startx = g % N * INPLACE_TILE31;
  u32 starty = g / N * INPLACE_TILE31;
  u32 zerohack = (MIDDLE >= INPLACE_TILE31) ? 0 : g / 131072;  // Rocm optimizer goes bonkers if zerohack used when MIDDLE=INPLACE_TILE31 (for FP64, GF31 untimed)
#endif

  u32 me = get_local_id(0);
#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE31 == 8 || INPLACE_TILE31 == 16) && (H7_STORE31 & 7) && (H7_STORE31 & 7) <= 5 && !NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE31)
  // A warp owns a contiguous group of smaller rectangles. In
  // layout 5 the two 4x4 squares in each warp are a transposed
  // pair or two diagonal squares, closed under the permutation.
  const u32 size=INPLACE_TILE31, layout=H7_STORE31&7;
  u32 ix,iy;
  if (layout==5) {
    const u32 block=me>>5, halfId=(me>>4)&1;
    const u32 delta=(size==8)?block:(block>>1), v=block&1;
    const u32 col=size==8?halfId:(delta<2?2*v+halfId:2*halfId+(v^((delta&1)*halfId)));
    ix=4*col+(me&3); iy=4*(col^delta)+((me>>2)&3);
  } else {
    const u32 w=layout==1?size:layout==2?8:layout==3?4:(size==8?4:2);
    const u32 h=32/w, block=me>>5;
    ix=(block%(size/w))*w+(me%w);
    iy=(block/(size/w))*h+((me&31)/w);
  }
  u32 x=startx+ix, y=starty+iy;
#else
  u32 x = startx + me % INPLACE_TILE31;
  u32 y = starty + me / INPLACE_TILE31;
#endif

#if FFT_TYPE == FFT31 || FFT_TYPE == FFT3161
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing GF31 data
#endif

  readMiddleInLine(u, in31, y, x);
#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE31 == 8 || INPLACE_TILE31 == 16) && (H7_STORE31 & 7) && (H7_STORE31 & 7) <= 5 && !NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE31) && (H7_STORE31 & 8)
  if (layout==5) __syncwarp(0xffffffffu); else __syncthreads();
#endif

#if PFA
#if QR25
  runQMiddle(u,x,y,trig31,false);
#else
  pfaMiddleIn(u, x, y, trig31);
#endif
#else
  middleMul2(u, x, y, trig31);

  fft_MIDDLE(u);

  middleMul(u, y, trig31);
#endif

  dependentLaunch();       // Next kernel will be tailSquareGF31 which must dependentLaunchWait before reading data

#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE31 == 8 || INPLACE_TILE31 == 16) && (H7_STORE31 & 7) && (H7_STORE31 & 7) <= 5 && !NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE31)
  // Every source address in the tile has been consumed. Each
  // lane can now write its seven rows at the transposed address.
#if !(H7_STORE31 & 8)
  if (layout==5) __syncwarp(0xffffffffu); else __syncthreads();
#endif
  writeMiddleInLine(in31, u, starty+ix, startx+iy);
#else
  // Transpose the x and y values
#if NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE31)
#if NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE31) == 1
  local GF31 lds[(INPLACE_TILE31*INPLACE_TILE31)*NTT_TILE_ROWS(NTT_TRANSPOSE31)];
  middleShuffleTile31(lds,u,false,y);
#else
  local Z31 lds[(INPLACE_TILE31*INPLACE_TILE31)*MIDDLE];
  middleShuffle(lds,u,(INPLACE_TILE31*INPLACE_TILE31),INPLACE_TILE31,false,y);
#endif
#else
  local GF31 lds[(INPLACE_TILE31*INPLACE_TILE31)*XBUF31];
  middleShuffle(lds, u);
#endif

  writeMiddleInLine(in31 + zerohack, u, y, x);
#endif
}
#if H7_LINK
// Two fields use independent blocks. Both have the same 512x7x512
// geometry but retain their original, different PFA partner mappings.
KERNEL_CAP((INPLACE_TILE31*INPLACE_TILE31)) fftMiddleInGF31(P(T2) out, P(T2) in, u32 base, Trig trig
#if QR25
    ,Trig qtab
#endif
  ) {
  const u32 block=get_group_id(0);
  const u32 n=WIDTH*SMALL_HEIGHT/(INPLACE_TILE*INPLACE_TILE);
#if (H7_LINK & 3) == 3
  const bool isF=block<n;
  const u32 id=isF?block:block-n;
#else
  const u32 tile=(H7_LINK & 3)==1 ? 1 : ((H7_LINK & 3)==2 ? 16 : 64);
  const bool isF=(block&tile)==0;
  const u32 id=(block/(tile*2))*tile+(block&(tile-1));
#endif
  if (isF != (H7_LINK > 4)) linkBodyFP(out,in,base,trig,id);
#if QR25
  else linkBodyInteger(out,in,base,qtab,id);
#else
  else linkBodyInteger(out,in,base,trig,id);
#endif
}
#endif


#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

KERNEL_CAP((INPLACE_TILE61*INPLACE_TILE61)) fftMiddleInGF61(P(T2) out, P(T2) in, u32 base, Trig trig) {
  assert(out == in);
  GF61 u[MIDDLE];

  P(GF61) in61 = (P(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 trig61 = (TrigGF61) (trig + DISTMTRIGGF61);

  u32 g = get_group_id(0);
#if L2_STRIPING
  u32 startx, starty;
  map_striping_group_id(base, g, &startx, &starty);
  u32 zerohack = g / 131072;                       // Keeps the write addresses from being CSE'd with the read addresses (at MIDDLE=16 that spills on RDNA3)
#elif INPLACE == 1                                 // nVidia friendly padding
  u32 N = SMALL_HEIGHT / INPLACE_TILE61;
  u32 starty = g % N * INPLACE_TILE61;
  u32 startx = g / N * INPLACE_TILE61;
  u32 zerohack = (AMDGPU && MIDDLE >= 16) ? g / 131072 : 0;                                // Need to test if g / 131072 is of any benefit
#else                                              // AMD friendly padding, vary x fast?  I've no explanation for why that would be better
  u32 N = WIDTH / INPLACE_TILE61;
  u32 startx = g % N * INPLACE_TILE61;
  u32 starty = g / N * INPLACE_TILE61;
  u32 zerohack = AMDGPU ? g / 131072 : ((MIDDLE >= INPLACE_TILE61) ? 0 : g / 131072);  // Rocm optimizer goes bonkers if zerohack used when MIDDLE=INPLACE_TILE61 (for FP64, GF61 untimed)
#endif

  u32 me = get_local_id(0);
#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE61 == 8 || INPLACE_TILE61 == 16) && (H7_STORE61 & 7) && (H7_STORE61 & 7) <= 5 && !NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE61)
  // A warp owns a contiguous group of smaller rectangles. In
  // layout 5 the two 4x4 squares in each warp are a transposed
  // pair or two diagonal squares, closed under the permutation.
  const u32 size=INPLACE_TILE61, layout=H7_STORE61&7;
  u32 ix,iy;
  if (layout==5) {
    const u32 block=me>>5, halfId=(me>>4)&1;
    const u32 delta=(size==8)?block:(block>>1), v=block&1;
    const u32 col=size==8?halfId:(delta<2?2*v+halfId:2*halfId+(v^((delta&1)*halfId)));
    ix=4*col+(me&3); iy=4*(col^delta)+((me>>2)&3);
  } else {
    const u32 w=layout==1?size:layout==2?8:layout==3?4:(size==8?4:2);
    const u32 h=32/w, block=me>>5;
    ix=(block%(size/w))*w+(me%w);
    iy=(block/(size/w))*h+((me&31)/w);
  }
  u32 x=startx+ix, y=starty+iy;
#else
  u32 x = startx + me % INPLACE_TILE61;
  u32 y = starty + me / INPLACE_TILE61;
#endif

#if FFT_TYPE == FFT61 || FFT_TYPE == FFT3161
  dependentLaunchWait();   // Previous kernel was carryfused that launched dependents before writing GF31 data
#endif

  readMiddleInLine(u, in61, y, x);
#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE61 == 8 || INPLACE_TILE61 == 16) && (H7_STORE61 & 7) && (H7_STORE61 & 7) <= 5 && !NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE61) && (H7_STORE61 & 8)
  if (layout==5) __syncwarp(0xffffffffu); else __syncthreads();
#endif

#if PFA
  pfaMiddleIn(u, x, y, trig61);
#else
  middleMul2(u, x, y, trig61);

  fft_MIDDLE(u);

  middleMul(u, y, trig61);
#endif

  dependentLaunch();       // Next kernel will be tailSquareGF61 which must dependentLaunchWait before reading data

#if HAS_PTX >= 700 && !L2_STRIPING && (INPLACE_TILE61 == 8 || INPLACE_TILE61 == 16) && (H7_STORE61 & 7) && (H7_STORE61 & 7) <= 5 && !NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE61)
  // Every source address in the tile has been consumed. Each
  // lane can now write its seven rows at the transposed address.
#if !(H7_STORE61 & 8)
  if (layout==5) __syncwarp(0xffffffffu); else __syncthreads();
#endif
  writeMiddleInLine(in61, u, starty+ix, startx+iy);
#else
  // Transpose the x and y values
#if NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE61)
#if NTT_MIDDLE_TRANSPOSE(NTT_TRANSPOSE61) == 1
  local GF61 lds[(INPLACE_TILE61*INPLACE_TILE61)*NTT_TILE_ROWS(NTT_TRANSPOSE61)];
  middleShuffleTile61(lds,u,false,y);
#else
  local Z61 lds[(INPLACE_TILE61*INPLACE_TILE61)*MIDDLE];
  middleShuffle(lds,u,(INPLACE_TILE61*INPLACE_TILE61),INPLACE_TILE61,false,y);
#endif
#else
  local GF61 lds[(INPLACE_TILE61*INPLACE_TILE61)*XBUF61];
  middleShuffle(lds, u);
#endif

  writeMiddleInLine(in61 + zerohack, u, y, x);
#endif
}

#endif

#endif
