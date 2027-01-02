// Copyright (C) Mihai Preda & George Woltman

#pragma once

#define A(k) u[(base + k * step) % M]

#if FFT_FP64

// 38 FMA + 18 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 7-k, then each output pair j, 7-j is
// (u0 + sum_k cos(j*k*tau/7) sum_k) +- sum_k sin(j*k*tau/7) dif_k, with w = e^(2*pi*i/7).  cbase = u0 + cos(2*tau/7) * sum zeroes one
// term per cos row (the cosine nearest the middle of the range: the smallest coefficients), and the sin rows are scaled by sin(3*tau/7),
// the most accurately represented sine.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms by |coef| rank 1,0 (largest first), sin terms smallest first.
void OVERLOAD fft7by(T2 *u, u32 base, u32 step, u32 M) {
  const double COS2 = -0.2225209339563144042889;   // cos(2*tau/7): subtracted from every cos coefficient, it zeroes one term per cos row
  const double C1_C2 = 0.8460107358150479348139;   // cos(1*tau/7) - cos(2*tau/7)
  const double C3_C2 = -0.6784479339461047219472;  // cos(3*tau/7) - cos(2*tau/7)
  const double SIN3 = 0.4338837391175581204758;    // sin(3*tau/7): factored out of the sin rows, it makes one term per row a plain add
  const double S1_S3 = 1.8019377358048382524722;   // sin(1*tau/7) / sin(3*tau/7)
  const double S2_S3 = 2.2469796037174670610500;   // sin(2*tau/7) / sin(3*tau/7)

  X2_mul_t4(A(1), A(6));
  X2_mul_t4(A(2), A(5));
  X2_mul_t4(A(3), A(4));

  T2 sum = A(1) + A(2) + A(3);
  T2 cbase = fmaT2(COS2, sum, A(0));			// A(0) + COS2 * sum: each cos row below then has one term fewer
  A(0) = A(0) + sum;

  T2 tmp27a = fmaT2(C1_C2, A(1), cbase);
  T2 tmp36a = fmaT2(C1_C2, A(3), cbase);
  T2 tmp45a = fmaT2(C1_C2, A(2), cbase);

  tmp27a = fmaT2(C3_C2, A(3), tmp27a);
  tmp36a = fmaT2(C3_C2, A(2), tmp36a);
  tmp45a = fmaT2(C3_C2, A(1), tmp45a);

  T2 tmp27b = fmaT2(S1_S3, A(6), A(4));
  T2 tmp36b = fmaT2(S1_S3, -A(4), -A(5));
  T2 tmp45b = fmaT2(S1_S3, -A(5), A(6));

  tmp27b = fmaT2(S2_S3, A(5), tmp27b);
  tmp36b = fmaT2(S2_S3, A(6), tmp36b);
  tmp45b = fmaT2(S2_S3, A(4), tmp45b);

  fma_addsub(A(1), A(6), SIN3, tmp27a, tmp27b);
  fma_addsub(A(2), A(5), SIN3, tmp36a, tmp36b);
  fma_addsub(A(3), A(4), SIN3, tmp45a, tmp45b);
}

void OVERLOAD fft7(T2 *u) { return fft7by(u, 0, 1, 7); }

#endif

/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// 38 FMA + 18 ADD.  The method of fft11.cl (prime95's gwnum/zr11.mac): pair inputs k and 7-k, then each output pair j, 7-j is
// (u0 + sum_k cos(j*k*tau/7) sum_k) +- sum_k sin(j*k*tau/7) dif_k, with w = e^(2*pi*i/7).  cbase = u0 + cos(2*tau/7) * sum zeroes one
// term per cos row (the cosine nearest the middle of the range: the smallest coefficients), and the sin rows are scaled by sin(3*tau/7).
// The constants are not simply the FP64 ones rounded:  the subtracted cosine and the scaling sine are the best floats near the exact values,
// and the others are computed from those two floats, so that the resulting cosines and sines come closest to the exact ones.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms by |coef| rank 1,0 (largest first), sin terms smallest first.
void OVERLOAD fft7by(F2 *u, u32 base, u32 step, u32 M) {
  const float COS2 = -0.22252095f;                 // cos(2*tau/7): subtracted from every cos coefficient, it zeroes one term per cos row
  const float C1_C2 = 0.84601074f;                 // cos(1*tau/7) - cos(2*tau/7)
  const float C3_C2 = -0.6784479f;                 // cos(3*tau/7) - cos(2*tau/7)
  const float SIN3 = 0.43388373f;                  // sin(3*tau/7): factored out of the sin rows, it makes one term per row a plain add
  const float S1_S3 = 1.8019378f;                  // sin(1*tau/7) / sin(3*tau/7)
  const float S2_S3 = 2.2469797f;                  // sin(2*tau/7) / sin(3*tau/7)

  X2_mul_t4(A(1), A(6));
  X2_mul_t4(A(2), A(5));
  X2_mul_t4(A(3), A(4));

  F2 sum = A(1) + A(2) + A(3);
  F2 cbase = fmaT2(COS2, sum, A(0));			// A(0) + COS2 * sum: each cos row below then has one term fewer
  A(0) = A(0) + sum;

  F2 tmp27a = fmaT2(C1_C2, A(1), cbase);
  F2 tmp36a = fmaT2(C1_C2, A(3), cbase);
  F2 tmp45a = fmaT2(C1_C2, A(2), cbase);

  tmp27a = fmaT2(C3_C2, A(3), tmp27a);
  tmp36a = fmaT2(C3_C2, A(2), tmp36a);
  tmp45a = fmaT2(C3_C2, A(1), tmp45a);

  F2 tmp27b = fmaT2(S1_S3, A(6), A(4));
  F2 tmp36b = fmaT2(S1_S3, -A(4), -A(5));
  F2 tmp45b = fmaT2(S1_S3, -A(5), A(6));

  tmp27b = fmaT2(S2_S3, A(5), tmp27b);
  tmp36b = fmaT2(S2_S3, A(6), tmp36b);
  tmp45b = fmaT2(S2_S3, A(4), tmp45b);

  fma_addsub(A(1), A(6), SIN3, tmp27a, tmp27b);
  fma_addsub(A(2), A(5), SIN3, tmp36a, tmp36b);
  fma_addsub(A(3), A(4), SIN3, tmp45a, tmp45b);
}

void OVERLOAD fft7(F2 *u) { return fft7by(u, 0, 1, 7); }

#endif

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if PFA == 7 && PFA_W31 != 1205362885u
#error PFA_W31 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-7 DFT, y_j = sum_k u_k w^(jk) with w = 7^((p-1)/7) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  The method of
// the FP version above: pair inputs k and 7-k (X2_bqs makes the sums and differences), then output pair j, 7-j is
// (u0 + sum_k c_jk sum_k) +- sum_k s_jk dif_k, with c_m = (w^m + w^-m)/2 and s_m = (w^m - w^-m)/2 in Z/pZ.  base = u0 + c3 * (the sum of
// the sums) zeroes one term per cos row (no roundoff in GF, so the base is chosen for the bounds:  c1 - c3 and c2 - c3 are small).  Each row
// is a GF31q (64-bit) dot product reduced once.
//
// The differences are signed (X2_bqs:  u_k - u_(7-k) as an i32, -M31..M31, one instruction, no fold), multiplied by the balanced sine constants
// (|s| <= M31/2, the sign of each row's term folded into the constant) with a signed multiply (mulq_qsin / madq_qsin).  Each row's sine sum b is then
// a signed value of magnitude at most sum_m |s_m| * M31.  K, a multiple of M31 at least that, is added once to the base, so y_j = a + b and
// y_(7-j) = a - b need no per-row offset.  Each row's first partial sums go through opaque(), which keeps NVVM from adding cbase to each row
// as a separate 64-bit add (see opaque in math.cl).
//
// Bounds (each rounded up):  inputs, and every add result, are 0..M31;  the differences -M31..M31.  The 64-bit values are given in M31^2
// (about 2^62):  a (the base and cos terms, K included) is 2.000..2.368, |b| at most 1.223, so a + b <= 3.591, below modM31(u64)'s limit
// 0xFFFFFFFF7FFFFFFF (4.000 M31^2), and a - b >= 0.777.  The cos products pass negAbove = M31, so no constant is folded.
void OVERLOAD fft7by(GF31 *u, u32 base, u32 step, u32 M) {
  const Z31 C3 = 141971251u;        // c3 = (w^3 + w^-3) / 2                 0.067 M31
  const Z31 C1_C3 = 263268255u;     // c1 - c3                               0.123 M31
  const Z31 C2_C3 = 384559815u;     // c2 - c3                               0.180 M31
  const i32 S1 = 800123379;         // s1 = (w - w^-1) / 2, balanced         0.373 M31
  const i32 S2 = 1073059520;        // s2                                    0.500 M31
  const i32 S3 = 752284155;         // s3                                    0.351 M31
  const u64 K = (u64) M31 << 32;    // 2.0 M31^2, low word 0 (u0 + K needs no add):  more than every row's |b| (1.223)

  X2_bqs(A(1), A(6));                                   // A(1) = 0..M31, A(6) = -M31..M31
  X2_bqs(A(2), A(5));                                   // A(2) = 0..M31, A(5) = -M31..M31
  X2_bqs(A(3), A(4));                                   // A(3) = 0..M31, A(4) = -M31..M31

  GF31 sum = add(add(A(1), A(2)), A(3));               // 0..M31
  GF31q u0K = makeGF31q(A(0).x + K, A(0).y + K);
  GF31q cbase = madq(sum, C3, opaque(u0K), M31);       // K + u0 + c3 * sum:  2.000..2.067 M31^2  (opaque:  K stays in the addend)
  A(0) = add(A(0), sum);                               // y0:  0..M31

  // One row at a time; the outputs are kept until the last row.  The comments give each partial sum's bound in M31^2.
  GF31q tmp27a = opaque(madq(A(1), C1_C3, cbase, M31));   // 2.000..2.189
  GF31q tmp27b = opaque(mulq_qsin(A(6), S1));                 // +-0.373
  tmp27a = madq(A(2), C2_C3, tmp27a, M31);                // 2.000..2.368
  tmp27b = madq_qsin(A(5), S2, tmp27b);                       // +-0.873
  tmp27b = madq_qsin(A(4), S3, tmp27b);                       // +-1.223
  GF31 y1 = modM31(addq(tmp27a, tmp27b)), y6 = modM31(subqs(tmp27a, tmp27b));

  GF31q tmp36a = opaque(madq(A(1), C2_C3, cbase, M31));   // 2.000..2.246
  GF31q tmp36b = opaque(mulq_qsin(A(6), S2));                 // +-0.500
  tmp36a = madq(A(3), C1_C3, tmp36a, M31);                // 2.000..2.368  (c6 = c1)
  tmp36b = madq_qsin(A(5), -S3, tmp36b);                      // +-0.850  (s4 = -s3)
  tmp36b = madq_qsin(A(4), -S1, tmp36b);                      // +-1.223  (s6 = -s1)
  GF31 y2 = modM31(addq(tmp36a, tmp36b)), y5 = modM31(subqs(tmp36a, tmp36b));

  GF31q tmp45a = opaque(madq(A(2), C1_C3, cbase, M31));   // 2.000..2.189  (c6 = c1)
  GF31q tmp45b = opaque(mulq_qsin(A(6), S3));                 // +-0.351
  tmp45a = madq(A(3), C2_C3, tmp45a, M31);                // 2.000..2.368
  tmp45b = madq_qsin(A(5), -S1, tmp45b);                      // +-0.723  (s6 = -s1)
  tmp45b = madq_qsin(A(4), S2, tmp45b);                       // +-1.223
  GF31 y3 = modM31(addq(tmp45a, tmp45b)), y4 = modM31(subqs(tmp45a, tmp45b));

  A(1) = y1; A(6) = y6;
  A(2) = y2; A(5) = y5;
  A(3) = y3; A(4) = y4;
}

void OVERLOAD fft7(GF31 *u) { fft7by(u, 0, 1, 7); }

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if PFA == 7 && PFA_W61 != 1165310750493918737u
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-7 DFT, y_j = sum_k u_k w^(jk) with w = 37^((p-1)/7) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  Winograd's method:  pair
// inputs k and 7-k, then the cos half (from the sums x, y, z) and the sin half (from the differences d, e, f) are each a 3x3 circulant, done with
// one product of the sum and one product of each difference.  That is 8 constant multiplies per component, where a dot product per row needs 14.

// a times the constant k, as 0..M61 above a * k / M61 (weakModM61x8).  Any a below 2^64.
GF61 OVERLOAD mul7(GF61 a, const Z61 k) { return U2(weakModM61x8(mul64(a.x, X8(k))), weakModM61x8(mul64(a.y, X8(k)))); }

void OVERLOAD fft7by(GF61 *u, u32 base, u32 step, u32 M) {
  // Quick (unreduced) arithmetic, ranges in M61s as in math.cl.  Inputs 0..1+.  X2q's differences are -1-..1+:  a negative value wraps until
  // addq makes it positive.
  X2q(&A(1), &A(6));
  X2q(&A(2), &A(5));
  X2q(&A(4), &A(3));
  GF61 x = A(1), y = A(2), z = A(4), d = A(6), e = A(5), f = A(3);

  GF61 sum = x + y + z;                                                          // 0..6+
  GF61 cp = modM61(A(0) + mul7(sum, 384307168202282325u));                       // u0 - sum / 6
  GF61 sp = modM61(mul7(neg(d + e + f, 4), 374686897387646219u));
  A(0) = modM61(A(0) + sum);                                                     // 0..7+ before the mod

  GF61 c0 = mul7(addq(x - y, 3), 916476061952082211u), s0 = mul7(addq(d - e, 4), 298797600326036285u);
  GF61 c1 = mul7(addq(z - y, 4), 399695725068940037u), s1 = mul7(addq(f - e, 3), 755994754610342594u);
  GF61 c2 = mul7(addq(x - z, 3), 516780336883142174u), s2 = mul7(addq(f - d, 5), 457197154284306309u);

  // The n below put every output in 0.017..7.997 before the mod.  Adding up the ranges of the terms does not show this:  bound each output as a
  // linear form in the six inputs (a pair's sum and difference are not independent), plus 0..1 for each product and for cp and sp.
  GF61 p = cp + sp, n = cp - sp;
  GF61 u0 = c0 + s0, u1 = c1 + s1, u2 = c2 + s2;
  GF61 v0 = c0 - s0, v1 = c1 - s1, v2 = c2 - s2;
  A(1) = modM61q(p + u0 - u2, 3); A(6) = modM61q(n + v0 - v2, 3);
  A(2) = modM61q(p + u1 - u0, 3); A(5) = modM61q(n + v1 - v0, 5);
  A(4) = modM61q(p + u2 - u1, 3); A(3) = modM61q(n + v2 - v1, 4);
}

void OVERLOAD fft7(GF61 *u) { fft7by(u, 0, 1, 7); }

#endif


#undef A
