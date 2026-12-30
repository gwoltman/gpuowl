// Copyright (C) Mihai Preda and George Woltman

// The "diagonal" form of a Low buffer, for the polynomial P-1 stage 2 (polymult.cl, Stage2Poly.cpp).
//
// A residue's Low form is the transform of its words packed two to a complex element, so the product of two residues is not the
// element-wise product of their Low forms:  tailMul pairs each element a with a partner b (the mirror element of the partner line, see
// pairMul in tailmul.cl), forms a' = a + conj(b), b' = a - conj(b) (X2conjb) and multiplies the pairs as
//   (a', b') * (c', d') = (a' c' - t^2 b' d', a' d' + b' c')
// with a twiddle t^2 of the pair:  multiplication in GF(p^2)[y] / (y^2 + t^2).  With s^2 = -t^2 (s = i t, a root of unity like t) that
// algebra is diagonal in d1 = a' + s b', d2 = a' - s b':  (d1, d2) * (e1, e2) = (d1 e1, d2 e2).  This file converts a Low buffer to
// that form in place (d1 in a's element, d2 in b's) and back; polymult.cl then convolves slots element by element.  Two elements are
// not paired:  the first element of line 0 holds the two real values of the DC pair, multiplied component by component after
// addsub (foo2 in tailmul.cl), kept here as 2 sc addsub(a) (two real values, convolved apart:  polymult.cl's virtual positions 0 and 1);
// and line 0's self-paired element (the bumped partner of the first), multiplied as 4 a b, kept as 2 sc a.  The conversions are
// linear and scaled (sc = 1 / (2 sigma), sigma the value of the Low form of 1, measured by Stage2Poly.cpp) so that the diagonal form
// of 1 is 1 everywhere:  the normalisation of a convolution's sum in Stage2Poly.cpp (a tail multiplication by 1 of the tangled sum)
// then gives the sum of the products.
//
// sTab holds s for every (line, lane, element) as Stage2Poly.cpp generates it from the same formula as the tail twiddle tables
// (TrigBufCache.cpp, genSmallTrigComboRaw):  t^2 = w^(line + H lane) with w a root of order ND (= N / 2), stepped by mul_t8 per
// element, mul_t4 at NH/4 and negated at NH/2 (pairMul), so s = w2^(line + H lane + (N/16) i + (N/8) c + N/4) with w2 a root of
// order N, i the element within a quarter and c the quarter.  Only the stock (non PFA) shapes:  the PFA tail pairs lines across rows.
//
// The kernel does one pair of lines per workgroup:  group g pairs line g with H - g, and group 0 the self-paired lines 0 and H/2.
// Work size (H / 2) * G_H.

#include "base.cl"
#include "fftheight.cl"

#define INCLUDE_FILE "tailutil.cl"
#include "expand.cl"
#define INCLUDE_FILE "middle.cl"
#include "expand.cl"

#if PFA
#error polytangle.cl does not support the PFA shapes
#endif

#if NTT_GF31
#define PGF GF31
#define PZ Z31
#define PINV2 ((Z31) 0x40000000u)
#define PFN(x) x##GF31
#define PDIST DISTGF31
#include "polytanglebody.cl"
#undef PGF
#undef PZ
#undef PINV2
#undef PFN
#undef PDIST
#endif

#if NTT_GF61
#define PGF GF61
#define PZ Z61
#define PINV2 ((Z61) (1ul << 60))
#define PFN(x) x##GF61
#define PDIST DISTGF61
#include "polytanglebody.cl"
#undef PGF
#undef PZ
#undef PINV2
#undef PFN
#undef PDIST
#endif
