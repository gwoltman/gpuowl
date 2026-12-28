// Copyright (C) Mihai Preda

#pragma once

#define A(k) u[(base + k * step) % M]

#if FFT_FP64

// 6 FMA + 6 ADD
void OVERLOAD fft3by(T2 *u, u32 base, u32 step, u32 M) {
  const double SIN1 = 0.8660254037844386; // sin(tau/3) == sqrt(3)/2

  X2_mul_t4(A(1), A(2));

  T2 t = fmaT2(-0.5, A(1), A(0));

  A(0) = A(0) + A(1);
  A(1) = fmaT2( SIN1, A(2), t);
  A(2) = fmaT2(-SIN1, A(2), t);
}

void OVERLOAD fft3(T2 *u) { fft3by(u, 0, 1, 3); }

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// 6 FMA + 6 ADD
void OVERLOAD fft3by(F2 *u, u32 base, u32 step, u32 M) {
  const float SIN1 = 0.8660254037844386f; // sin(tau/3) == sqrt(3)/2

  X2_mul_t4(A(1), A(2));

  F2 t = fmaT2(-0.5f, A(1), A(0));

  A(0) = A(0) + A(1);
  A(1) = fmaT2( SIN1, A(2), t);
  A(2) = fmaT2(-SIN1, A(2), t);
}

void OVERLOAD fft3(F2 *u) { fft3by(u, 0, 1, 3); }

#endif

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if PFA == 3 && PFA_W31 != 1513477735u
#error PFA_W31 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-3 DFT, y_j = sum_k u_k w^(jk) with w = 7^((p-1)/3) (pfaRootOfUnity), for the radix-PFA of a PFA middle:  w^2 + w + 1 = 0, so
// y1 = u0 - u2 + w (u1 - u2), y2 = u0 - u1 - w (u1 - u2).
void OVERLOAD fft3by(GF31 *u, u32 base, u32 step, u32 M) {
  const Z31 W = 1513477735u;                           // w, a cube root of unity:  w^2 + w + 1 = 0, so one scalar multiply
#if WAVEFRONT_R2
#if PFA3_FOLD31
#if PFA3_FOLD31 == 1
  GF31 d=sub(A(1),A(2));
  const u32 coef=W*2u;
#else
  // d is in [0,2q] and q-W < q/2. The folded sum fits uint32.
  GF31 d=A(2)+U2(M31,M31)-A(1);
  const u32 coef=(M31-W)*2u;
#endif
  u64 px=(u64)d.x*coef, py=(u64)d.y*coef;
  GF31 wd=U2(modM31(hi32(px)+(lo32(px)>>1)),modM31(hi32(py)+(lo32(py)>>1)));
#else
  GF31 wd = mul(sub(A(1), A(2)), W);
#endif
#else
  GF31 wd = mul_const(sub(A(1), A(2)), W);
#endif
  GF31 y0 = add(add(A(0), A(1)), A(2));
  GF31 y1 = add(sub(A(0), A(2)), wd);
  GF31 y2 = sub(sub(A(0), A(1)), wd);
  A(0) = y0; A(1) = y1; A(2) = y2;
}

void OVERLOAD fft3(GF31 *u) { fft3by(u, 0, 1, 3); }

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if WAVEFRONT_R2
#if PFA == 3 && PFA_W61 != 1669582390241348315ull
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif
#else
#if PFA == 3 && PFA_W61 != 1669582390241348315u
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif
#endif

// Radix-3 DFT, y_j = sum_k u_k w^(jk) with w = 37^((p-1)/3) (pfaRootOfUnity), for the radix-PFA of a PFA middle:  w^2 + w + 1 = 0, so
// y1 = u0 - u2 + w (u1 - u2), y2 = u0 - u1 - w (u1 - u2).
void OVERLOAD fft3by(GF61 *u, u32 base, u32 step, u32 M) {
#if WAVEFRONT_R2
  const Z61 W = 1669582390241348315ull;                  // w, a cube root of unity:  w^2 + w + 1 = 0, so one scalar multiply
  // Quick (unreduced) arithmetic, ranges in M61s as in math.cl.  Inputs 0..1+.
#if PFA3_FOLD61
#if PFA3_FOLD61 == 1
  GF61 d=A(1)+neg(A(2),2);
  const u64 coef=W<<3;
#else
  GF61 d=A(2)+neg(A(1),2);
  const u64 coef=(M61-W)<<3;
#endif
  GF61 wd=U2(scale61Fold(mul64(d.x,coef)),scale61Fold(mul64(d.y,coef)));
#else
  GF61 d = A(1) + neg(A(2), 2);                                         // 1-..3+, positive for the multiply
  GF61 wd = U2(weakMul(d.x, W, 4, 2), weakMul(d.y, W, 4, 2));           // 0..4+
#endif
  GF61 y0 = A(0) + A(1) + A(2);                                         // 0..3+
  GF61 y1 = A(0) - A(2) + wd;                                           // -1-..5+
  GF61 y2 = A(0) - A(1) - wd;                                           // -5-..1+
  A(0) = modM61q(y0, 0); A(1) = modM61q(y1, 2); A(2) = modM61q(y2, 6);
#else
  // MW = M61 - w = -w, w a cube root of unity (w^2 + w + 1 = 0, so one scalar multiply), stored times 8 for the cheaper weakModM61x8.  -w rather
  // than w:  8 MW + d stays below 2^64 (8 w + d does not), so mul64s applies, and the product's range is smaller.
  const Z61 MW = 636260618972345636u;                  // 0.28 M61
  // Quick (unreduced) arithmetic, ranges in M61s as in math.cl.  Inputs 0..1+.
  GF61 d = A(1) + neg(A(2), 2);                                         // 1-..3+, positive for the multiply
  GF61 nwd = U2(weakModM61x8(mul64s(d.x, X8(MW))), weakModM61x8(mul64s(d.y, X8(MW))));         // -w (u1 - u2), 0..1.83+
  GF61 y0 = A(0) + A(1) + A(2);                                         // 0..3+
  GF61 a0 = addq(A(0), 3);                                              // 3..4+, so that y1 and y2 are positive
  GF61 y1 = a0 - A(2) - nwd;                                            // 0.17-..4+
  GF61 y2 = a0 - A(1) + nwd;                                            // 2-..5.83+
  A(0) = modM61q(y0, 0); A(1) = modM61q(y1, 0); A(2) = modM61q(y2, 0);
#endif
}

void OVERLOAD fft3(GF61 *u) { fft3by(u, 0, 1, 3); }

#endif


#undef A
