// Copyright (C) Mihai Preda and George Woltman

// P-1 stage 2, polynomial form (Stage2Poly.cpp, Pm1Poly.h):  convolutions over the coefficient index of polynomials whose coefficients
// are residues in "Low" form (fully forward transformed, fftHin's output).  The big transform is linear, so the convolution of the
// coefficients is, at every element of the buffers on its own, a convolution of field elements:  a transform of length L over the
// coefficient index, a pointwise product and the inverse transform, all in the field of the NTT.  That needs L-th roots of unity,
// which GF(M31^2) and GF(M61^2) have for L = 2^a * 3^b (and 5^c in GF(M61^2)), and no layout knowledge:  every element of a slot,
// padding included, is treated alike.  Only the pure NTT types (M61, M31+M61) are supported:  a floating point part would need a
// complex transform of its own and would round.
//
// The coefficients are "slots" of POLY_STRIDE bytes in up to 8 buffers ("chunks") of POLY_SPC slots each (a device may limit the size
// of one buffer).  A workgroup of POLY_G threads does POLY_S31 or POLY_S61 neighbouring elements at once:  it reads their values from
// every slot into local memory (2 * L * S elements, for the two operands), transforms there with one radix pass per barrier, and writes
// the wanted outputs back.  So one convolution reads each input slot once and writes each output slot once.
//
// Host defines:  POLY_F (the largest L, a multiple of every L used:  the twiddle table has POLY_F entries), POLY_G, POLY_SPC,
// POLY_STRIDE, POLY_S31, POLY_S61, POLY_NPOS31, POLY_NPOS61 (the GF31 and GF61 elements of a slot).

#include "base.cl"
#include "math.cl"

#if FFT_FP64 || FFT_FP32
#error polymult.cl is for the pure NTT types
#endif

#define POLY_CHUNK(c) ((c) == 0 ? c0 : (c) == 1 ? c1 : (c) == 2 ? c2 : (c) == 3 ? c3 : (c) == 4 ? c4 : (c) == 5 ? c5 : (c) == 6 ? c6 : c7)

#if NTT_GF31
#define PGF GF31
#define PZ Z31
#define PFN(x) x##GF31
#define PDIST (DISTGF31 * 2ul)
#define PSTRIDE (POLY_STRIDE / 8ul)
#define PNPOS POLY_NPOS31
#define PS POLY_S31
#include "polybody.cl"
#undef PGF
#undef PZ
#undef PFN
#undef PDIST
#undef PSTRIDE
#undef PNPOS
#undef PS
#endif

#if NTT_GF61
#define PGF GF61
#define PZ Z61
#define PFN(x) x##GF61
#define PDIST ((ulong) DISTGF61)
#define PSTRIDE (POLY_STRIDE / 16ul)
#define PNPOS POLY_NPOS61
#define PS POLY_S61
#include "polybody.cl"
#undef PGF
#undef PZ
#undef PFN
#undef PDIST
#undef PSTRIDE
#undef PNPOS
#undef PS
#endif

// out = -(a + b) for whole slots (every field of the type)
KERNEL(64) polyNegSum(global T2* out, global const T2* a, global const T2* b) {
#if NTT_GF31
  polyNegSumFieldGF31(out, a, b);
#endif
#if NTT_GF61
  polyNegSumFieldGF61(out, a, b);
#endif
}
