// Copyright (C) Mihai Preda & George Woltman

#if FFT_FP64

// 102 FMA + 30 ADD.  See prime95's gwnum/zr11.mac file for the method: pair inputs k and 11-k, then each output pair j, 11-j is
// (u0 + sum_k cos(j*k*tau/11) sum_k) +- sum_k sin(j*k*tau/11) dif_k, the sin sum scaled by one sine.  Two refinements over zr11:
//  - every cos row holds the same five cosines, so with cbase = u0 + cos(3*tau/11) * sum the coefficients become cos - cos(3*tau/11) and
//    one term per row vanishes (4 fewer complex FMAs).  cos(3*tau/11) is the cosine nearest the middle of the range: it keeps every new
//    coefficient below 1 in magnitude, and a double-precision study found the round-off of the other choices 6-41% higher.
//  - the sin rows are scaled by 1/sin(4*tau/11) instead of 1/sin(tau/11): one term per row is again a plain add, and sin(4*tau/11),
//    the most accurately represented of the five sines, gave the lowest round-off in the same study.
// Overall the round-off matched the former 110 FMA version.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms by |coef| rank 1,0,3,2, sin terms smallest first.

void OVERLOAD fft11(T2 *u) {
  const double COS3 = -0.1423148382732851404438;   // cos(3*tau/11): subtracted from every cos coefficient, it zeroes one term per cos row
  const double C1_C3 = 0.9835683711044663093056;   // cos(tau/11) - cos(3*tau/11)
  const double C2_C3 = 0.5577298512751715659731;   // cos(2*tau/11) - cos(3*tau/11)
  const double C4_C3 = -0.5125458956719999236131;  // cos(4*tau/11) - cos(3*tau/11)
  const double C5_C3 = -0.8171781353412122494466;  // cos(5*tau/11) - cos(3*tau/11)
  const double SIN4 = 0.7557495743542582837740;    // sin(4*tau/11): factored out of the sin rows, it makes one term per row a plain add
  const double S1_S4 = 0.7153703234534297191124;   // sin(tau/11) / sin(4*tau/11)
  const double S2_S4 = 1.2036156237755650606683;   // sin(2*tau/11) / sin(4*tau/11)
  const double S3_S4 = 1.3097214678905701281139;   // sin(3*tau/11) / sin(4*tau/11)
  const double S5_S4 = 0.3727855977717922096098;   // sin(5*tau/11) / sin(4*tau/11)

  X2_mul_t4(u[1], u[10]);                               // (r2+ i2+),  (i2- -r2-)
  X2_mul_t4(u[2], u[9]);
  X2_mul_t4(u[3], u[8]);
  X2_mul_t4(u[4], u[7]);
  X2_mul_t4(u[5], u[6]);

  T2 sum = u[1] + u[2] + u[3] + u[4] + u[5];
  T2 cbase = fmaT2(COS3, sum, u[0]);                    // u[0] + COS3 * sum: each cos row below then has one term fewer
  u[0] = u[0] + sum;

  T2 tmp211a = fmaT2(C2_C3, u[2], cbase);
  T2 tmp310a = fmaT2(C2_C3, u[1], cbase);
  T2 tmp49a = fmaT2(C2_C3, u[3], cbase);
  T2 tmp58a = fmaT2(C2_C3, u[5], cbase);
  T2 tmp67a = fmaT2(C2_C3, u[4], cbase);

  tmp211a = fmaT2(C4_C3, u[4], tmp211a);
  tmp310a = fmaT2(C4_C3, u[2], tmp310a);
  tmp49a = fmaT2(C4_C3, u[5], tmp49a);
  tmp58a = fmaT2(C4_C3, u[1], tmp58a);
  tmp67a = fmaT2(C4_C3, u[3], tmp67a);

  tmp211a = fmaT2(C1_C3, u[1], tmp211a);
  tmp310a = fmaT2(C1_C3, u[5], tmp310a);
  tmp49a = fmaT2(C1_C3, u[4], tmp49a);
  tmp58a = fmaT2(C1_C3, u[3], tmp58a);
  tmp67a = fmaT2(C1_C3, u[2], tmp67a);

  tmp211a = fmaT2(C5_C3, u[5], tmp211a);
  tmp310a = fmaT2(C5_C3, u[3], tmp310a);
  tmp49a = fmaT2(C5_C3, u[2], tmp49a);
  tmp58a = fmaT2(C5_C3, u[4], tmp58a);
  tmp67a = fmaT2(C5_C3, u[1], tmp67a);

  T2 tmp211b = fmaT2(S5_S4, u[6], u[7]);
  T2 tmp310b = fmaT2(S5_S4, -u[8], u[9]);
  T2 tmp49b = fmaT2(S5_S4, -u[9], u[6]);
  T2 tmp58b = fmaT2(S5_S4, u[7], u[10]);
  T2 tmp67b = fmaT2(S5_S4, u[10], u[8]);

  tmp211b = fmaT2(S1_S4, u[10], tmp211b);
  tmp310b = fmaT2(S1_S4, -u[6], tmp310b);
  tmp49b = fmaT2(S1_S4, u[7], tmp49b);
  tmp58b = fmaT2(S1_S4, u[8], tmp58b);
  tmp67b = fmaT2(S1_S4, -u[9], tmp67b);

  tmp211b = fmaT2(S2_S4, u[9], tmp211b);
  tmp310b = fmaT2(S2_S4, u[10], tmp310b);
  tmp49b = fmaT2(S2_S4, -u[8], tmp49b);
  tmp58b = fmaT2(S2_S4, -u[6], tmp58b);
  tmp67b = fmaT2(S2_S4, -u[7], tmp67b);

  tmp211b = fmaT2(S3_S4, u[8], tmp211b);
  tmp310b = fmaT2(S3_S4, -u[7], tmp310b);
  tmp49b = fmaT2(S3_S4, u[10], tmp49b);
  tmp58b = fmaT2(S3_S4, -u[9], tmp58b);
  tmp67b = fmaT2(S3_S4, u[6], tmp67b);

  fma_addsub(u[1], u[10], SIN4, tmp211a, tmp211b);
  fma_addsub(u[2], u[9], SIN4, tmp310a, tmp310b);
  fma_addsub(u[3], u[8], SIN4, tmp49a, tmp49b);
  fma_addsub(u[4], u[7], SIN4, tmp58a, tmp58b);
  fma_addsub(u[5], u[6], SIN4, tmp67a, tmp67b);
}

#endif

/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

// 102 FMA + 30 ADD.  See prime95's gwnum/zr11.mac file for the method: pair inputs k and 11-k, then each output pair j, 11-j is
// (u0 + sum_k cos(j*k*tau/11) sum_k) +- sum_k sin(j*k*tau/11) dif_k, the sin sum scaled by one sine.  Two refinements over zr11:
//  - every cos row holds the same five cosines, so with cbase = u0 + cos(3*tau/11) * sum the coefficients become cos - cos(3*tau/11) and
//    one term per row vanishes (4 fewer complex FMAs).  cos(3*tau/11) is the cosine nearest the middle of the range: it keeps every new
//    coefficient below 1 in magnitude, and a double-precision study found the round-off of the other choices 6-41% higher.
//  - the sin rows are scaled by 1/sin(tau/11), as in zr11:  one term per row is a plain add.  FP64 uses sin(4*tau/11), but with FP32's
//    rounding sin(tau/11) gave the lowest round-off in a single-precision study.
// The constants are not simply the FP64 ones rounded:  the subtracted cosine and the scaling sine are the best floats near the exact values,
// and the others are computed from those two floats, so that the resulting cosines and sines come closest to the exact ones.
// Accumulation order (a double-precision study: a few percent less round-off than index order): cos terms by |coef| rank 1,0,3,2, sin terms smallest first.

void OVERLOAD fft11(F2 *u) {
  const float COS3 = -0.1423148382732851404438f;   // cos(3*tau/11): subtracted from every cos coefficient, it zeroes one term per cos row
  const float C1_C3 = 0.9835683711044663093056f;   // cos(tau/11) - cos(3*tau/11)
  const float C2_C3 = 0.5577298512751715659731f;   // cos(2*tau/11) - cos(3*tau/11)
  const float C4_C3 = -0.5125458956719999236131f;  // cos(4*tau/11) - cos(3*tau/11)
  const float C5_C3 = -0.8171781353412122494466f;  // cos(5*tau/11) - cos(3*tau/11)
  const float SIN1 = 0.54064083f;                  // sin(tau/11): factored out of the sin rows, it makes one term per row a plain add
  const float S2_S1 = 1.682507f;                   // sin(2*tau/11) / sin(tau/11)
  const float S3_S1 = 1.83083f;                    // sin(3*tau/11) / sin(tau/11)
  const float S4_S1 = 1.3978773f;                  // sin(4*tau/11) / sin(tau/11)
  const float S5_S1 = 0.52110857f;                 // sin(5*tau/11) / sin(tau/11)

  X2_mul_t4(u[1], u[10]);                               // (r2+ i2+),  (i2- -r2-)
  X2_mul_t4(u[2], u[9]);
  X2_mul_t4(u[3], u[8]);
  X2_mul_t4(u[4], u[7]);
  X2_mul_t4(u[5], u[6]);

  F2 sum = u[1] + u[2] + u[3] + u[4] + u[5];
  F2 cbase = fmaT2(COS3, sum, u[0]);                    // u[0] + COS3 * sum: each cos row below then has one term fewer
  u[0] = u[0] + sum;

  F2 tmp211a = fmaT2(C2_C3, u[2], cbase);
  F2 tmp310a = fmaT2(C2_C3, u[1], cbase);
  F2 tmp49a = fmaT2(C2_C3, u[3], cbase);
  F2 tmp58a = fmaT2(C2_C3, u[5], cbase);
  F2 tmp67a = fmaT2(C2_C3, u[4], cbase);

  tmp211a = fmaT2(C4_C3, u[4], tmp211a);
  tmp310a = fmaT2(C4_C3, u[2], tmp310a);
  tmp49a = fmaT2(C4_C3, u[5], tmp49a);
  tmp58a = fmaT2(C4_C3, u[1], tmp58a);
  tmp67a = fmaT2(C4_C3, u[3], tmp67a);

  tmp211a = fmaT2(C1_C3, u[1], tmp211a);
  tmp310a = fmaT2(C1_C3, u[5], tmp310a);
  tmp49a = fmaT2(C1_C3, u[4], tmp49a);
  tmp58a = fmaT2(C1_C3, u[3], tmp58a);
  tmp67a = fmaT2(C1_C3, u[2], tmp67a);

  tmp211a = fmaT2(C5_C3, u[5], tmp211a);
  tmp310a = fmaT2(C5_C3, u[3], tmp310a);
  tmp49a = fmaT2(C5_C3, u[2], tmp49a);
  tmp58a = fmaT2(C5_C3, u[4], tmp58a);
  tmp67a = fmaT2(C5_C3, u[1], tmp67a);

  F2 tmp211b = fmaT2(S5_S1, u[6], u[10]);
  F2 tmp310b = fmaT2(S5_S1, -u[8], -u[6]);
  F2 tmp49b = fmaT2(S5_S1, -u[9], u[7]);
  F2 tmp58b = fmaT2(S5_S1, u[7], u[8]);
  F2 tmp67b = fmaT2(S5_S1, u[10], -u[9]);

  tmp211b = fmaT2(S4_S1, u[7], tmp211b);
  tmp310b = fmaT2(S4_S1, u[9], tmp310b);
  tmp49b = fmaT2(S4_S1, u[6], tmp49b);
  tmp58b = fmaT2(S4_S1, u[10], tmp58b);
  tmp67b = fmaT2(S4_S1, u[8], tmp67b);

  tmp211b = fmaT2(S2_S1, u[9], tmp211b);
  tmp310b = fmaT2(S2_S1, u[10], tmp310b);
  tmp49b = fmaT2(S2_S1, -u[8], tmp49b);
  tmp58b = fmaT2(S2_S1, -u[6], tmp58b);
  tmp67b = fmaT2(S2_S1, -u[7], tmp67b);

  tmp211b = fmaT2(S3_S1, u[8], tmp211b);
  tmp310b = fmaT2(S3_S1, -u[7], tmp310b);
  tmp49b = fmaT2(S3_S1, u[10], tmp49b);
  tmp58b = fmaT2(S3_S1, -u[9], tmp58b);
  tmp67b = fmaT2(S3_S1, u[6], tmp67b);

  fma_addsub(u[1], u[10], SIN1, tmp211a, tmp211b);
  fma_addsub(u[2], u[9], SIN1, tmp310a, tmp310b);
  fma_addsub(u[3], u[8], SIN1, tmp49a, tmp49b);
  fma_addsub(u[4], u[7], SIN1, tmp58a, tmp58b);
  fma_addsub(u[5], u[6], SIN1, tmp67a, tmp67b);
}

#endif

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

#if PFA == 11 && PFA_W31 != 1969212174u
#error PFA_W31 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-11 DFT, y_j = sum_k u_k w^(jk) with w = 7^((p-1)/11) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  The method of
// the FP version above: pair inputs k and 11-k (X2_bqs makes the sums and differences), then output pair j, 11-j is
// (u0 + sum_k c_jk sum_k) +- sum_k s_jk dif_k, with c_m = (w^m + w^-m)/2 and s_m = (w^m - w^-m)/2 in Z/pZ.  base = u0 + c4 * (the sum of
// the sums) zeroes one term per cos row (no roundoff in GF, so the base is chosen for the bounds).  Each row is a GF31q (64-bit) dot product
// reduced once.
//
// The differences are signed (X2_bqs:  u_k - u_(11-k) as an i32, -M31..M31, one instruction, no fold), multiplied by the balanced sine constants
// (|s| <= M31/2, the sign of each row's term folded into the constant) with a signed multiply (mulq_qsin / madq_qsin).  Each row's sine sum b is then
// a signed value of magnitude at most sum_m |s_m| * M31.  K, a multiple of M31 at least that plus the cos terms' negative part, is added once
// to the base, so y_j = a + b and y_(11-j) = a - b need no per-row offset.  K = M31 * 2^32 has a zero low word, so adding it costs nothing;
// for it to fit, c3 - c4 is used as a negative constant (balanced) with a signed multiply (madq_qsin) of its reduced sum.  Each row's first
// partial sums go through opaque(), which keeps NVVM from adding cbase to each row as a separate 64-bit add (see opaque in math.cl).
//
// Bounds (each rounded outward):  inputs, and every add result, are 0..M31;  the differences -M31..M31.  The 64-bit values are given in M31^2
// (about 2^62):  a (the base and cos terms, K included) is 1.536..2.710, |b| at most 1.141, so a + b <= 3.851, below modM31(u64)'s limit
// 0xFFFFFFFF7FFFFFFF (4.000 M31^2), and a - b >= 0.395.  The unsigned cos products pass negAbove = M31, so no constant is folded.
void OVERLOAD fft11(GF31 *u) {
  const Z31 C4 = 136443684u;        // c4 = (w^4 + w^-4) / 2                 0.064 M31
  const Z31 C1_C4 = 814846006u;     // c1 - c4                               0.380 M31
  const Z31 C2_C4 = 150095003u;     // c2 - c4                               0.070 M31
  const i32 C3_C4 = -995913013;     // c3 - c4, balanced                    -0.464 M31
  const Z31 C5_C4 = 422495407u;     // c5 - c4                               0.197 M31
  const i32 S1 = 1017922484;        // s1 = (w - w^-1) / 2, balanced         0.474 M31
  const i32 S2 = -67084308;         // s2                                   -0.032 M31
  const i32 S3 = 960443073;         // s3                                    0.448 M31
  const i32 S4 = 143966213;         // s4                                    0.068 M31
  const i32 S5 = -260747018;        // s5                                   -0.122 M31
  const u64 K = (u64) M31 << 32;    // 2.0 M31^2, low word 0 (u0 + K needs no add):  more than every row's |b| plus 0.464 (1.605)

  X2_bqs(u[1], u[10]);                                  // u[1] = 0..M31, u[10] = -M31..M31
  X2_bqs(u[2], u[9]);                                   // u[2] = 0..M31, u[9] = -M31..M31
  X2_bqs(u[3], u[8]);                                   // u[3] = 0..M31, u[8] = -M31..M31
  X2_bqs(u[4], u[7]);                                   // u[4] = 0..M31, u[7] = -M31..M31
  X2_bqs(u[5], u[6]);                                   // u[5] = 0..M31, u[6] = -M31..M31

  GF31 sum = add(add(add(add(u[1], u[2]), u[3]), u[4]), u[5]);    // 0..M31
  GF31q u0K = makeGF31q(u[0].x + K, u[0].y + K);
  GF31q cbase = madq(sum, C4, opaque(u0K), M31);          // K + u0 + c4 * sum:  2.000..2.064 M31^2
  u[0] = add(u[0], sum);                                  // y0:  0..M31

  // One row at a time; the outputs are kept until the last row.  The comments give each partial sum's bound in M31^2.
  GF31q tmp211a = opaque(madq(u[1], C1_C4, cbase, M31));  // 2.000..2.443
  GF31q tmp211b = opaque(mulq_qsin(u[10], S1));               // +-0.475
  tmp211a = madq(u[2], C2_C4, tmp211a, M31);              // 2.000..2.513
  tmp211b = madq_qsin(u[9], S2, tmp211b);                     // +-0.506
  tmp211a = madq_qsin(u[3], C3_C4, tmp211a);                  // 1.536..2.513
  tmp211b = madq_qsin(u[8], S3, tmp211b);                     // +-0.953
  tmp211a = madq(u[5], C5_C4, tmp211a, M31);              // 1.536..2.710
  tmp211b = madq_qsin(u[7], S4, tmp211b);                     // +-1.020
  tmp211b = madq_qsin(u[6], S5, tmp211b);                     // +-1.141
  GF31 y1 = modM31(addq(tmp211a, tmp211b)), y10 = modM31(subqs(tmp211a, tmp211b));

  GF31q tmp310a = opaque(madq(u[1], C2_C4, cbase, M31));  // 2.000..2.134
  GF31q tmp310b = opaque(mulq_qsin(u[10], S2));               // +-0.032
  tmp310a = madq(u[3], C5_C4, tmp310a, M31);              // 2.000..2.331  (c6 = c5)
  tmp310b = madq_qsin(u[9], S4, tmp310b);                     // +-0.099
  tmp310a = madq_qsin(u[4], C3_C4, tmp310a);                  // 1.536..2.331  (c8 = c3)
  tmp310b = madq_qsin(u[8], -S5, tmp310b);                    // +-0.220  (s6 = -s5)
  tmp310a = madq(u[5], C1_C4, tmp310a, M31);              // 1.536..2.710  (c10 = c1)
  tmp310b = madq_qsin(u[7], -S3, tmp310b);                    // +-0.667  (s8 = -s3)
  tmp310b = madq_qsin(u[6], -S1, tmp310b);                    // +-1.141  (s10 = -s1)
  GF31 y2 = modM31(addq(tmp310a, tmp310b)), y9 = modM31(subqs(tmp310a, tmp310b));

  GF31q tmp49a = opaque(madq_qsin(u[1], C3_C4, cbase));       // 1.536..2.064
  GF31q tmp49b = opaque(mulq_qsin(u[10], S3));                // +-0.448
  tmp49a = madq(u[2], C5_C4, tmp49a, M31);                // 1.536..2.261  (c6 = c5)
  tmp49b = madq_qsin(u[9], -S5, tmp49b);                      // +-0.569  (s6 = -s5)
  tmp49a = madq(u[3], C2_C4, tmp49a, M31);                // 1.536..2.331  (c9 = c2)
  tmp49b = madq_qsin(u[8], -S2, tmp49b);                      // +-0.600  (s9 = -s2)
  tmp49a = madq(u[4], C1_C4, tmp49a, M31);                // 1.536..2.710
  tmp49b = madq_qsin(u[7], S1, tmp49b);                       // +-1.074
  tmp49b = madq_qsin(u[6], S4, tmp49b);                       // +-1.141
  GF31 y3 = modM31(addq(tmp49a, tmp49b)), y8 = modM31(subqs(tmp49a, tmp49b));

  GF31q tmp58a = opaque(madq_qsin(u[2], C3_C4, cbase));       // 1.536..2.064  (c8 = c3)
  GF31q tmp58b = opaque(mulq_qsin(u[10], S4));                // +-0.068
  tmp58a = madq(u[3], C1_C4, tmp58a, M31);                // 1.536..2.443
  tmp58b = madq_qsin(u[9], -S3, tmp58b);                      // +-0.515  (s8 = -s3)
  tmp58a = madq(u[4], C5_C4, tmp58a, M31);                // 1.536..2.640
  tmp58b = madq_qsin(u[8], S1, tmp58b);                       // +-0.989
  tmp58a = madq(u[5], C2_C4, tmp58a, M31);                // 1.536..2.710  (c9 = c2)
  tmp58b = madq_qsin(u[7], S5, tmp58b);                       // +-1.110
  tmp58b = madq_qsin(u[6], -S2, tmp58b);                      // +-1.141  (s9 = -s2)
  GF31 y4 = modM31(addq(tmp58a, tmp58b)), y7 = modM31(subqs(tmp58a, tmp58b));

  GF31q tmp67a = opaque(madq(u[1], C5_C4, cbase, M31));   // 2.000..2.261
  GF31q tmp67b = opaque(mulq_qsin(u[10], S5));                // +-0.122
  tmp67a = madq(u[2], C1_C4, tmp67a, M31);                // 2.000..2.640  (c10 = c1)
  tmp67b = madq_qsin(u[9], -S1, tmp67b);                      // +-0.596  (s10 = -s1)
  tmp67a = madq(u[4], C2_C4, tmp67a, M31);                // 2.000..2.710  (c9 = c2)
  tmp67b = madq_qsin(u[8], S4, tmp67b);                       // +-0.663
  tmp67a = madq_qsin(u[5], C3_C4, tmp67a);                    // 1.536..2.710
  tmp67b = madq_qsin(u[7], -S2, tmp67b);                      // +-0.694  (s9 = -s2)
  tmp67b = madq_qsin(u[6], S3, tmp67b);                       // +-1.141
  GF31 y5 = modM31(addq(tmp67a, tmp67b)), y6 = modM31(subqs(tmp67a, tmp67b));

  u[1] = y1; u[10] = y10;
  u[2] = y2; u[9] = y9;
  u[3] = y3; u[8] = y8;
  u[4] = y4; u[7] = y7;
  u[5] = y5; u[6] = y6;
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if PFA == 11 && PFA_W61 != 2266698407988980144u
#error PFA_W61 does not match the root hardwired here (pfaRootOfUnity in TrigBufCache.cpp)
#endif

// Radix-11 DFT, y_j = sum_k u_k w^(jk) with w = 37^((p-1)/11) (pfaRootOfUnity), for the radix-PFA of a PFA middle.  Pair inputs k and 11-k as in
// the FP version above.  The cos half (from the sums) and the sin half (from the differences) are each a symmetric 5x5 matrix C whose rows all
// add up to the same R (the sin half after negating the difference, and so the outputs, of each k that is not a square mod 11:  only k = 2).
// Then row j is  R/5 * (the sum of all x) + sum_k (C_jk - R/5) (x_k - x_j),  and the product for (j,k) is minus the one for (k,j).  That is 11
// constant multiplies per half, 22 per component, where a dot product per row needs 42.

void OVERLOAD fft11(GF61 *u) {
  // Quick (unreduced) arithmetic, ranges in M61s as in math.cl.  Inputs 0..1+.  Negative differences wrap until addq makes them positive.
  X2q(&u[1], &u[10]);   // u[1] = 0..2+, u[10] = -1-..1+
  X2q(&u[9], &u[2]);    // u[9] = 0..2+, u[2] = -1-..1+:  9 is a square mod 11, 2 is not
  X2q(&u[3], &u[8]);
  X2q(&u[4], &u[7]);
  X2q(&u[5], &u[6]);
  SWAP(u[2], u[9]);     // now u[1] to u[5] are the sums, u[10] to u[6] the differences
  GF61 t;

  // The cos half.  The n in each modM61q below, here and in the sin half, put every row in 0.07..7.72 before the mod.  Adding up the ranges of the
  // terms does not show this:  bound each row as a linear form in the five sums or differences, plus 0..1 for each product and for c1 or s1.
  GF61 sum = modM61(u[1] + u[2] + u[3]) + u[4] + u[5];                           // 0..5+
  GF61 c1 = modM61(u[0] + weakMulC(sum, 230584300921369395u));
  GF61 c2 = c1, c3 = c1, c4 = c1, c5 = c1;
  u[0] = modM61(u[0] + sum);                                                     // 0..6+ before the mod
  t = weakMulC(addq(u[1] - u[2], 3), 1001801913552992576u); c1 += t; c2 -= t;
  t = weakMulC(addq(u[3] - u[1], 3), 25201956298447532u); c1 += t; c3 -= t;
  t = weakMulC(addq(u[1] - u[4], 3), 107360228294436796u); c1 += t; c4 -= t;
  t = weakMulC(addq(u[5] - u[1], 3), 154190790428750939u); c1 += t; c5 -= t;
  t = weakMulC(addq(u[3] - u[2], 3), 154190790428750939u); c2 += t; c3 -= t;
  t = weakMulC(addq(u[4] - u[2], 3), 25201956298447532u); c2 += t; c4 -= t;
  t = weakMulC(addq(u[5] - u[2], 3), 929769395120230901u); c2 += t; c5 -= t;
  t = weakMulC(addq(u[4] - u[3], 3), 929769395120230901u); c3 += t; c4 -= t;
  t = weakMulC(addq(u[3] - u[5], 4), 107360228294436796u); c3 += t; c5 -= t;
  t = weakMulC(addq(u[4] - u[5], 4), 1001801913552992576u); c4 += t; c5 -= t;
  c1 = modM61q(c1, 0); c2 = modM61q(c2, 2); c3 = modM61q(c3, 2); c4 = modM61q(c4, 4); c5 = modM61q(c5, 9);

  // The sin half
  sum = addq(modM61q(u[10] + u[9] + u[8], 4) + u[7] + u[6], 3);                  // 1-..6+
  GF61 s1 = modM61(weakMulC(sum, 1455476791693658557u));
  GF61 s2 = s1, s3 = s1, s4 = s1, s5 = s1;
  t = weakMulC(addq(u[10] - u[9], 4), 539095598501332934u); s1 += t; s2 -= t;
  t = weakMulC(addq(u[8] - u[10], 5), 620273110490304826u); s1 += t; s3 -= t;
  t = weakMulC(addq(u[7] - u[10], 4), 830844579905168091u); s1 += t; s4 -= t;
  t = weakMulC(addq(u[10] - u[6], 3), 562890012147861274u); s1 += t; s5 -= t;
  t = weakMulC(addq(u[9] - u[8], 5), 562890012147861274u); s2 += t; s3 -= t;
  t = weakMulC(addq(u[7] - u[9], 5), 620273110490304826u); s2 += t; s4 -= t;
  t = weakMulC(addq(u[9] - u[6], 5), 349132079746278709u); s2 += t; s5 -= t;
  t = weakMulC(addq(u[8] - u[7], 3), 349132079746278709u); s3 += t; s4 -= t;
  t = weakMulC(addq(u[6] - u[8], 4), 830844579905168091u); s3 += t; s5 -= t;
  t = weakMulC(addq(u[7] - u[6], 3), 539095598501332934u); s4 += t; s5 -= t;
  s1 = modM61q(s1, -3); s2 = modM61q(s2, 0); s3 = modM61q(s3, 4); s4 = modM61q(s4, 7); s5 = modM61q(s5, 9);

  u[1] = modM61(c1 + s1); u[10] = modM61q(c1 - s1, 2);
  u[9] = modM61(c2 + s2); u[2] = modM61q(c2 - s2, 2);
  u[3] = modM61(c3 + s3); u[8] = modM61q(c3 - s3, 2);
  u[4] = modM61(c4 + s4); u[7] = modM61q(c4 - s4, 2);
  u[5] = modM61(c5 + s5); u[6] = modM61q(c5 - s5, 2);
}

#endif
