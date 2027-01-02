// Copyright (C) Mihai Preda and George Woltman

#pragma once

#define A(k) u[(base + k * step) % M]

#if FFT_FP64

// 18 FMA + 12 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 5-k, then each output pair j, 5-j is
// (u0 + sum_k cos(j*k*tau/5) sum_k) +- sum_k sin(j*k*tau/5) dif_k, with w = e^(2*pi*i/5).  cbase = u0 + cos(1*tau/5) * sum zeroes one
// term per cos row (the cosine nearest the middle of the range: the smallest coefficients), and the sin rows are scaled by sin(2*tau/5),
// the most accurately represented sine.
void OVERLOAD fft5by(T2 *u, u32 base, u32 step, u32 M) {
  const double COS1 = 0.3090169943749474241023;    // cos(1*tau/5): subtracted from every cos coefficient, it zeroes one term per cos row
  const double C2_C1 = -1.1180339887498948482046;  // cos(2*tau/5) - cos(1*tau/5)
  const double SIN2 = 0.5877852522924731291687;    // sin(2*tau/5): factored out of the sin rows, it makes one term per row a plain add
  const double S1_S2 = 1.6180339887498948482046;   // sin(1*tau/5) / sin(2*tau/5)

  X2_mul_t4(A(1), A(4));
  X2_mul_t4(A(2), A(3));

  T2 sum = A(1) + A(2);
  T2 cbase = fmaT2(COS1, sum, A(0));                    // A(0) + COS1 * sum: each cos row below then has one term fewer
  A(0) = A(0) + sum;

  T2 tmp34a = fmaT2(C2_C1, A(1), cbase);
  T2 tmp25a = fmaT2(C2_C1, A(2), cbase);

  T2 tmp25b = fmaT2(S1_S2, A(4), A(3));
  T2 tmp34b = fmaT2(S1_S2, -A(3), A(4));

  fma_addsub(A(1), A(4), SIN2, tmp25a, tmp25b);
  fma_addsub(A(2), A(3), SIN2, tmp34a, tmp34b);
}

void OVERLOAD fft5(T2 *u) { return fft5by(u, 0, 1, 5); }

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// 18 FMA + 12 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 5-k, then each output pair j, 5-j is
// (u0 + sum_k cos(j*k*tau/5) sum_k) +- sum_k sin(j*k*tau/5) dif_k, with w = e^(2*pi*i/5).  cbase = u0 + cos(1*tau/5) * sum zeroes one
// term per cos row (the cosine nearest the middle of the range: the smallest coefficients), and the sin rows are scaled by sin(2*tau/5),
// the most accurately represented sine.
void OVERLOAD fft5by(F2 *u, u32 base, u32 step, u32 M) {
  const float COS1 = 0.3090169943749474241023f;    // cos(1*tau/5): subtracted from every cos coefficient, it zeroes one term per cos row
  const float C2_C1 = -1.1180339887498948482046f;  // cos(2*tau/5) - cos(1*tau/5)
  const float SIN2 = 0.5877852522924731291687f;    // sin(2*tau/5): factored out of the sin rows, it makes one term per row a plain add
  const float S1_S2 = 1.6180339887498948482046f;   // sin(1*tau/5) / sin(2*tau/5)

  X2_mul_t4(A(1), A(4));
  X2_mul_t4(A(2), A(3));

  F2 sum = A(1) + A(2);
  F2 cbase = fmaT2(COS1, sum, A(0));                    // A(0) + COS1 * sum: each cos row below then has one term fewer
  A(0) = A(0) + sum;

  F2 tmp34a = fmaT2(C2_C1, A(1), cbase);
  F2 tmp25a = fmaT2(C2_C1, A(2), cbase);

  F2 tmp25b = fmaT2(S1_S2, A(4), A(3));
  F2 tmp34b = fmaT2(S1_S2, -A(3), A(4));

  fma_addsub(A(1), A(4), SIN2, tmp25a, tmp25b);
  fma_addsub(A(2), A(3), SIN2, tmp34a, tmp34b);
}

void OVERLOAD fft5(F2 *u) { return fft5by(u, 0, 1, 5); }

#endif

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if PFA == 5 && PFA_W61 != 725554454131936870u
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-5 DFT, y_j = sum_k u_k w^(jk) with w = 37^((p-1)/5) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  Winograd's method:  pair
// inputs k and 5-k.  The cos half needs a division by 4, done with shifts (c1 + c2 = -1/2), and one product of the sums' difference.  The sin half
// needs three products, one of them shared by its two rows.  That is 4 constant multiplies per component, where a dot product per row needs 7.

// a / 4 mod M61, for any a below 2^64:  a / 4 when the low two bits are zero, at most 0.75 M61 more
Z61 OVERLOAD quarter(Z61 a) { u64 q = a >> 2; return make_u64(hi32(q) + ((lo32(a) & 3) << 27), lo32(q)); }
GF61 OVERLOAD quarter(GF61 a) { return U2(quarter(a.x), quarter(a.y)); }

void OVERLOAD fft5by(GF61 *u, u32 base, u32 step, u32 M) {
  // Quick (unreduced) arithmetic, ranges in M61s as in math.cl.  Inputs 0..1+.
  X2qp(&A(1), &A(4));    // A(1) = 0..2+, A(4) = 1-..3+
  X2qp(&A(2), &A(3));    // A(2) = 0..2+, A(3) = 1-..3+

  GF61 sum = A(1) + A(2);                                                        // 0..4+
  GF61 cbase = A(0) - quarter(sum);                                              // u0 + sum * (c1 + c2) / 2
  GF61 t = weakMulC(addq(A(2) - A(1), 3), 411512974590175583u);                  // (c2 - c1) / 2
  GF61 s = weakMulC(A(4) + A(3), 359591414418026295u);                           // s2
  GF61 q1 = s + weakMulC(A(4), 1353936766607509646u);                            // s1 - s2
  GF61 q2 = s + weakMulC(A(3), 232723413770131715u);                             // -s1 - s2
  A(0) = modM61(A(0) + sum);                                                     // 0..5+ before the mod

  // The n below put every output in 0.18..7.14 before the mod.  Adding up the ranges of the terms does not show this:  bound each output as a
  // linear form in the five inputs (the sums and differences are not independent), plus 0..1 for each product and -0.75..0 for cbase.
  GF61 p1 = cbase + t, p2 = cbase - t;
  A(1) = modM61q(p1 + q1, 0); A(4) = modM61q(p1 - q1, 6);
  A(2) = modM61q(p2 + q2, 3); A(3) = modM61q(p2 - q2, 7);
}

void OVERLOAD fft5(GF61 *u) { fft5by(u, 0, 1, 5); }

#endif


#undef A
