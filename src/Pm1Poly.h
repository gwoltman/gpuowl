// Copyright (C) Mihai Preda and George Woltman

#pragma once

// P-1 stage 2, polynomial form (Montgomery-Kruppa:  one fixed polynomial evaluated along a geometric progression by a convolution), in
// a form that needs no modular inverse.  No GPU and no bignum here:  the plan, and the exponents that the GPU run (Stage2Poly.cpp) and
// the GMP oracle (test/pm1/check_poly.cpp) share.
//
// With x the stage 1 residue and D even, a prime q of (B1, B2] is q = kD - u for one k and one u in (0, D) coprime to D (q is above
// every prime of D).  So with
//   f(X) = the product over the n = phi(D) such u of (X - x^u)
// q divides the order of x mod a factor of 2^p-1 that f(x^(kD)) holds, and stage 2 is the product of f(x^(kD)) over the k of the range.
//
// The roots come in pairs u, D - u, so with y = x^(D/2) and sigma = x^D = y^2, G(X) = f(yX) is the product over the m = n / 2 values
// u < D/2 of (sigma X^2 - y (x^u + x^(D-u)) X + sigma):  palindromic, and so is every partial product.  Its coefficients are
// p_t = G_(m+t) = p_(-t), -m <= t <= m, and
//   f(x^(kD)) = z^m * sum over t of p_t z^t,  z = x^(kD - D/2).
// As 2tk = (t + k)^2 - t^2 - k^2, with
//   c_t = p_t * sigma^((m^2 - t^2) / 2)      (c_t = c_(-t);  the m^2 keeps every exponent positive)
//   w_i = sigma^(i (i - 1) / 2)              (the "chirp";  w_(i+1) = w_i * sigma^i, two multiplications per value)
// the correlation
//   R_k = sum over t of c_t * w_(t+k)  =  sigma^((m^2 + k^2 - k) / 2) * z^(-m) * f(x^(kD))
// is f(x^(kD)) times a power of x, a unit mod 2^p-1 that the final GCD does not see.  One cyclic convolution of length F >= 2m + P of
// the ring w_i (kept at slot i mod F) with c gives P consecutive R_k, and the next window keeps the 2m newest w.
//
// Mprime's form of the same method (ecm.cpp, pm1_polymult) uses V(u) = x^u + x^-u and so needs x^-1; here the only values that are
// ever formed are positive powers of x and sums of their products.

#include "common.h"

namespace pm1 {

struct PolyPlan {
  static constexpr u32 VERSION = 100;      // in the stage 2 savefile's `plan`, with its M = F:  not one of Stage2Plan's versions

  u64 B1{}, B2{};
  u32 D{};
  u32 m{};                // phi(D) / 2:  the polynomial's coefficients are c_0 .. c_m
  u32 F{};                // the convolution's length, and the ring's
  u32 P{};                // F - 2m:  the points of a window
  vector<u32> us;         // the u < D/2 coprime to D, increasing (m of them)
  u64 kBegin{}, kEnd{};   // the points k of [kBegin, kEnd):  point k covers the q of ((k - 1) D, k D) coprime to D

  [[nodiscard]] u64 nPoints() const { return kEnd - kBegin; }
  [[nodiscard]] u64 nWindows() const { return (nPoints() + P - 1) / P; }
  [[nodiscard]] u32 nSlots() const { return F + m + 1; }      // the ring and the polynomial
  // The multiplications of the main loop:  two per point (its carry, and the accumulator's) and two per chirp value
  [[nodiscard]] u64 nMul() const { return 2 * nPoints() + 2 * (nPoints() + 2 * u64(m)); }
};

// The D a polynomial stage 2 is planned for (even; stage2DFits(D, B1) says whether D can run with B1)
const vector<u32>& polyDs();

// phi(D) / 2
u32 polyM(u32 D);

// The transform lengths:  2^a * 3^b * 5^c with b <= 2 and c <= 2 (c = 0 unless allow5:  GF(M31^2) has no 5th root of unity), in
// [lo, hi], increasing
vector<u32> polySizes(u32 lo, u32 hi, bool allow5);
bool polySizeOK(u32 F, bool allow5);

// Requires 5 <= B1 < B2 <= 2^32 - 8192, D even with stage2DFits(D, B1), F >= 2 * polyM(D) + 1
PolyPlan planPoly(u64 B1, u64 B2, u32 D, u32 F);

// The exponents of x (all fit 64 bits for B2 < 2^32:  D k^2 / 2 <= B2^2 / (2 D) + ...)
// c_t = p_t * x^polyScaleExp(D, m, t)
inline u64 polyScaleExp(u32 D, u32 m, u32 t) { return u64(D / 2) * (u64(m) * m - u64(t) * t); }
// w_i = x^polyChirpExp(D, i), also for i <= 0 (w_i = w_(1-i))
inline u64 polyChirpExp(u32 D, i64 i) { return u64(D) * u64(i * (i - 1) / 2); }
// R_k * x^polyLhsExp = x^polyRhsExp * f(x^(kD))
inline u64 polyLhsExp(u32 D, u32 m, u64 k) { return (k * D - D / 2) * m; }
inline u64 polyRhsExp(u32 D, u32 m, u64 k) { return u64(D / 2) * (u64(m) * m + k * k - k); }

}
