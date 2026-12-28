// Copyright (C) Mihai Preda

#pragma once

#define A(k) u[(base + k * step) % M]

#if FFT_FP64

void OVERLOAD fft4Core(T2 *u) {
  X2(u[0], u[2]);
  X2_mul_t4(u[1], u[3]);

  X2(u[0], u[1]);
  X2(u[2], u[3]);
}

// 16 ADD
void OVERLOAD fft4by(T2 *u, u32 base, u32 step, u32 M) {
  double x0 = A(0).x + A(2).x;
  double x2 = A(0).x - A(2).x;
  double y0 = A(0).y + A(2).y;
  double y2 = A(0).y - A(2).y;

  double x1 = A(1).x + A(3).x;
  double y3 = A(1).x - A(3).x;
  double y1 = A(1).y + A(3).y;
  double x3 = A(3).y - A(1).y;

  double a0 = x0 + x1;
  double a1 = x0 - x1;

  double b0 = y0 + y1;
  double b1 = y0 - y1;

  double a2 = x2 + x3;
  double a3 = x2 - x3;

  double b2 = y2 + y3;
  double b3 = y2 - y3;

  A(0) = U2(a0, b0);
  A(1) = U2(a2, b2);
  A(2) = U2(a1, b1);
  A(3) = U2(a3, b3);
}

void OVERLOAD fft4(T2 *u) { fft4by(u, 0, 1, 4); }

// For FUSE_WEIGHT_BUTTERFLY.  Same as fft4/fft4by(u,0,1,4), but the caller has already performed the first butterfly adds/subs (see carryfused.cl);
// u[3] still needs the mul_t4 that X2_mul_t4 would have applied to it.   Mirrors fft4Core's second butterfly plus fft4by's own output swap.
void OVERLOAD fft4Core_skip1(T2 *u) {
  X2(u[0], u[1]);
  X2t4(u[2], u[3]);
}
void OVERLOAD fft4_skip1(T2 *u) {
  fft4Core_skip1(u);
  SWAP(u[1], u[2]);
}

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

void OVERLOAD fft4Core(F2 *u) {
  X2(u[0], u[2]);
  X2_mul_t4(u[1], u[3]);

  X2(u[0], u[1]);
  X2(u[2], u[3]);
}

// 16 ADD
void OVERLOAD fft4by(F2 *u, u32 base, u32 step, u32 M) {
  float x0 = A(0).x + A(2).x;
  float x2 = A(0).x - A(2).x;
  float y0 = A(0).y + A(2).y;
  float y2 = A(0).y - A(2).y;

  float x1 = A(1).x + A(3).x;
  float y3 = A(1).x - A(3).x;
  float y1 = A(1).y + A(3).y;
  float x3 = A(3).y - A(1).y;

  float a0 = x0 + x1;
  float a1 = x0 - x1;

  float b0 = y0 + y1;
  float b1 = y0 - y1;

  float a2 = x2 + x3;
  float a3 = x2 - x3;

  float b2 = y2 + y3;
  float b3 = y2 - y3;

  A(0) = U2(a0, b0);
  A(1) = U2(a2, b2);
  A(2) = U2(a1, b1);
  A(3) = U2(a3, b3);
}

void OVERLOAD fft4(F2 *u) { fft4by(u, 0, 1, 4); }

// For FUSE_WEIGHT_BUTTERFLY, see the FP64 version above
void OVERLOAD fft4Core_skip1(F2 *u) {
  X2(u[0], u[1]);
  X2t4(u[2], u[3]);
}
void OVERLOAD fft4_skip1(F2 *u) {
  fft4Core_skip1(u);
  SWAP(u[1], u[2]);
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31

void OVERLOAD fft4Core(GF31 *u) {
  X2(u[0], u[2]);
  X2_mul_t4(u[1], u[3]);
  X2(u[0], u[1]);
  X2(u[2], u[3]);
}

// 16 ADD
void OVERLOAD fft4by(GF31 *u, u32 base, u32 step, u32 M) {
  Z31 x0 = add(A(0).x, A(2).x);
  Z31 x2 = sub(A(0).x, A(2).x);
  Z31 y0 = add(A(0).y, A(2).y);
  Z31 y2 = sub(A(0).y, A(2).y);

  Z31 x1 = add(A(1).x, A(3).x);
  Z31 y3 = sub(A(1).x, A(3).x);
  Z31 y1 = add(A(1).y, A(3).y);
  Z31 x3 = sub(A(3).y, A(1).y);

  Z31 a0 = add(x0, x1);
  Z31 a1 = sub(x0, x1);

  Z31 b0 = add(y0, y1);
  Z31 b1 = sub(y0, y1);

  Z31 a2 = add(x2, x3);
  Z31 a3 = sub(x2, x3);

  Z31 b2 = add(y2, y3);
  Z31 b3 = sub(y2, y3);

  A(0) = U2(a0, b0);
  A(1) = U2(a2, b2);
  A(2) = U2(a1, b1);
  A(3) = U2(a3, b3);
}

void OVERLOAD fft4(GF31 *u) { fft4by(u, 0, 1, 4); }

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

#if WAVEFRONT_R2
#if BIAS61
void OVERLOAD fft4Core(GF61 *u) {
  X2q(&u[0], &u[2]);           // u[0] = 0..2+, u[2] = -1-..1+
  X2q_mul_t4(&u[1], &u[3]);    // u[1] = 0..2+, u[3] = -1-..1+
  X2q(&u[0], &u[1]);           // u[0] = 0..4+, u[1] = -2-..2+
  X2q_modM61q(&u[2], &u[3], 3); // u[2] = -2..2+, u[3] = -2-..2+ before the mods
  u[0] = modM61q(u[0], 0);
  u[1] = modM61q(u[1], 3);
}
#else
void OVERLOAD fft4Core(GF61 *u) {
  X2q(&u[0], &u[2]);           // u[0] = 0..2+, u[2] = -1-..1+
  X2q_mul_t4(&u[1], &u[3]);    // u[1] = 0..2+, u[3] = -1-..1+
  X2q(&u[0], &u[1]);           // u[0] = 0..4+, u[1] = -2-..2+
  X2q_modM61q(&u[2], &u[3], 3); // u[2] = -2..2+, u[3] = -2-..2+ before the mods
  u[0] = modM61q(u[0], 0);
  u[1] = modM61q(u[1], 3);
}
#endif

// 16 ADD
#if BIAS61
void OVERLOAD fft4by(GF61 *u, u32 base, u32 step, u32 M) {
  Z61 x0 = A(0).x + A(2).x;     // 0..2+
  Z61 x2 = A(0).x - A(2).x;     // -1-..1+
  Z61 y0 = A(0).y + A(2).y;     // 0..2+
  Z61 y2 = A(0).y - A(2).y;     // -1-..1+

  Z61 x1 = A(1).x + A(3).x;     // 0..2+
  Z61 y3 = A(1).x - A(3).x;     // -1-..1+
  Z61 y1 = A(1).y + A(3).y;     // 0..2+
  Z61 x3 = A(3).y - A(1).y;     // -1-..1+

  Z61 a0 = x0 + x1;             // 0..4+
  Z61 a1 = x0 - x1;             // -2-..2+

  Z61 b0 = y0 + y1;             // 0..4+
  Z61 b1 = y0 - y1;             // -2-..2+

  GF61 a2b2 = U2(x2, y2), a3b3 = U2(x3, y3);
  X2q_modM61q(&a2b2, &a3b3, 3); // -2-..2+ before the mods

  A(0) = modM61q(U2(a0, b0), 0);
  A(1) = a2b2;
  A(2) = modM61q(U2(a1, b1), 3);
  A(3) = a3b3;
}
#else
void OVERLOAD fft4by(GF61 *u, u32 base, u32 step, u32 M) {
  Z61 x0 = A(0).x + A(2).x;     // 0..2+
  Z61 x2 = A(0).x - A(2).x;     // -1-..1+
  Z61 y0 = A(0).y + A(2).y;     // 0..2+
  Z61 y2 = A(0).y - A(2).y;     // -1-..1+

  Z61 x1 = A(1).x + A(3).x;     // 0..2+
  Z61 y3 = A(1).x - A(3).x;     // -1-..1+
  Z61 y1 = A(1).y + A(3).y;     // 0..2+
  Z61 x3 = A(3).y - A(1).y;     // -1-..1+

  Z61 a0 = x0 + x1;             // 0..4+
  Z61 a1 = x0 - x1;             // -2-..2+

  Z61 b0 = y0 + y1;             // 0..4+
  Z61 b1 = y0 - y1;             // -2-..2+

  GF61 a2b2 = U2(x2, y2), a3b3 = U2(x3, y3);
  X2q_modM61q(&a2b2, &a3b3, 3); // -2-..2+ before the mods

  A(0) = modM61q(U2(a0, b0), 0);
  A(1) = a2b2;
  A(2) = modM61q(U2(a1, b1), 3);
  A(3) = a3b3;
}
#endif
#else
void OVERLOAD fft4Core(GF61 *u) {
  X2q(&u[0], &u[2]);           // u[0] = 0..2+, u[2] = -1-..1+
  X2q_mul_t4(&u[1], &u[3]);    // u[1] = 0..2+, u[3] = -1-..1+
  u[0] = addq(u[0], 3);        // u[0] = 3..5+
  u[2] = addq(u[2], 3);        // u[2] = 2-..4+
  X2q(&u[0], &u[1]);           // u[0] = 3..7+, u[1] = 1-..5+
  X2q(&u[2], &u[3]);           // u[2] = 1-..5+, u[3] = 1-..5+
  for (u32 i = 0; i <= 3; ++i) u[i] = modM61(u[i]);
}

// 16 ADD
void OVERLOAD fft4by(GF61 *u, u32 base, u32 step, u32 M) {
  Z61 x0 = A(0).x + A(2).x;     // 0..2+
  Z61 x2 = A(0).x - A(2).x;     // -1-..1+
  Z61 y0 = A(0).y + A(2).y;     // 0..2+
  Z61 y2 = A(0).y - A(2).y;     // -1-..1+

  Z61 x1 = A(1).x + A(3).x;     // 0..2+
  Z61 y3 = A(1).x - A(3).x;     // -1-..1+
  Z61 y1 = A(1).y + A(3).y;     // 0..2+
  Z61 x3 = A(3).y - A(1).y;     // -1-..1+

  Z61 a0 = x0 + x1;             // 0..4+
  Z61 a1 = x0 - x1;             // -2-..2+

  Z61 b0 = y0 + y1;             // 0..4+
  Z61 b1 = y0 - y1;             // -2-..2+

  GF61 c2 = addq(U2(x2, y2), 3); // 2-..4+
  GF61 c3 = U2(x3, y3);         // -1-..1+

  A(0) = modM61q(U2(a0, b0), 0);
  A(1) = modM61(c2 + c3);       // 1-..5+
  A(2) = modM61q(U2(a1, b1), 3);
  A(3) = modM61(c2 - c3);       // 1-..5+
}
#endif

void OVERLOAD fft4(GF61 *u) { fft4by(u, 0, 1, 4); }

#endif

#undef A
