// Copyright (C) Mihai Preda and George Woltman

// The polynomial convolution kernel of polymult.cl for one field.  Included once per field with
//   PGF      the field's element type (GF31 or GF61), PZ its scalar type (Z31 or Z61)
//   PFN(x)   x with the field's suffix
//   PDIST    where the field's data starts in a slot, in elements
//   PSTRIDE  the elements of a slot (the stride between slots)
//   PNPOS    the field's elements in a slot (the positions)
//   PS       the positions a workgroup does at once

#define PIDX(j, s) ((j) * PS + (s))
#define PPTR(slot) (((global PGF*) POLY_CHUNK((slot) / POLY_SPC)) + ((ulong) ((slot) % POLY_SPC) * PSTRIDE + PDIST))

// The element at virtual position v of a slot:  v == 0 and 1 are the two real components of element 0, else element v - 1
// (The two components of element 0 are accessed as scalars:  a store to one component of a vector in memory may be done as a read, a
// change and a write of the whole vector, and two work-items store the two components.)
PGF PFN(polyLoad)(global const PGF* p, ulong v) {
  PGF r;
  if (v >= 2) { return p[v - 1]; }
  r.x = ((global const PZ*) p)[v];
  r.y = 0;
  return r;
}
void PFN(polyStore)(global PGF* p, ulong v, PGF x) {
  if (v >= 2) { p[v - 1] = x; } else { ((global PZ*) p)[v] = x.x; }
}
#define PLOAD(p, v) PFN(polyLoad)(p, v)
#define PSTORE(p, v, x) PFN(polyStore)(p, v, x)

// One radix-r pass over blocks of length Lb of every position's array of length L.  Forward (decimation in frequency):  the inputs
// a_q = x[b + i + q * step] (step = Lb / r) give y_s = (sum over q of a_q zeta^(q s)) * w_Lb^(i s) at x[b + i + s * step], zeta = w_Lb^step
// the r-th root; the blocks of length step are then transformed in turn, which leaves the transform in a permuted order.  The inverse
// pass undoes exactly that (without the factor 1/r), so the passes in reverse order undo the transform and the order never matters:
// the two operands of the pointwise product are permuted alike.  w_F^e is tw[e], F = POLY_F a multiple of every L.
void PFN(polyPass)(local PGF* x, global const PGF* tw, u32 L, u32 Lb, u32 r, bool inverse, u32 me) {
  u32 step = Lb / r;
  u32 twStep = POLY_F / Lb;
  u32 zStep = POLY_F / r;
  for (u32 e = me; e < L / r * PS; e += POLY_G) {
    u32 bf = e / PS, s = e % PS;
    u32 i = bf % step;
    u32 base = bf / step * Lb + i;
    if (r == 2) {
      PGF a0 = x[PIDX(base, s)], a1 = x[PIDX(base + step, s)];
      if (!inverse) {
        x[PIDX(base, s)] = add(a0, a1);
        x[PIDX(base + step, s)] = cmul(sub(a0, a1), tw[i * twStep]);
      } else {
        a1 = cmul(a1, tw[(POLY_F - i * twStep) % POLY_F]);
        x[PIDX(base, s)] = add(a0, a1);
        x[PIDX(base + step, s)] = sub(a0, a1);
      }
    } else {
      PGF a[5], y[5];
      for (u32 q = 0; q < r; ++q) { a[q] = x[PIDX(base + q * step, s)]; }
      if (inverse) { for (u32 q = 1; q < r; ++q) { a[q] = cmul(a[q], tw[(POLY_F - i * q * twStep) % POLY_F]); } }
      for (u32 q = 0; q < r; ++q) {
        PGF sum = a[0];
        for (u32 j = 1; j < r; ++j) {
          u32 k = (q * j) % r;
          if (inverse) { k = (r - k) % r; }
          sum = add(sum, k ? cmul(a[j], tw[k * zStep]) : a[j]);
        }
        y[q] = sum;
      }
      if (!inverse) { for (u32 q = 1; q < r; ++q) { y[q] = cmul(y[q], tw[i * q * twStep]); } }
      for (u32 q = 0; q < r; ++q) { x[PIDX(base + q * step, s)] = y[q]; }
    }
  }
}

// out = the cyclic convolution of length L of A and B, both read from slots of the block:
//   A, aSym == 0:  A_j = slot aSlot + j for j < aLen, 0 beyond
//   A, aSym == 1:  symmetric, A_j = A_(L-j) = slot aSlot + j for j < aLen, 0 between
//   B:             symmetric, B_j = B_(L-j) = slot bSlot + j for j <= bDeg
// For v < outCount the output of index (outFirst + v) % L goes to slot outSlot + (dstFirst + v) % outMod.  Every read is done before
// the first write, and a position depends on nothing but itself, so the outputs may overwrite the inputs.
// invL = 1 / L in the field.
KERNEL(POLY_G) PFN(polyConv)(global T2* c0, global T2* c1, global T2* c2, global T2* c3, global T2* c4, global T2* c5, global T2* c6,
                             global T2* c7, global const PGF* tw, PZ invL, u32 L, u32 aSlot, u32 aLen, u32 aSym, u32 bSlot, u32 bDeg,
                             u32 outFirst, u32 outCount, u32 outSlot, u32 dstFirst, u32 outMod) {
  local PGF la[POLY_F * PS];
  local PGF lb[POLY_F * PS];
  u32 me = get_local_id(0);
  ulong pos0 = (ulong) get_group_id(0) * PS;
  PGF zero;
  zero.x = 0;
  zero.y = 0;

  // Virtual positions:  0 and 1 are the two real values of element 0 (the DC pair, see polytangle.cl), v >= 2 is element v - 1
  for (u32 e = me; e < L * PS; e += POLY_G) {
    u32 j = e / PS, s = e % PS;
    ulong v = pos0 + s;
    PGF a = zero, b = zero;
    if (v < PNPOS + 1) {
      u32 t = j < L - j ? j : L - j;
      u32 ja = aSym ? t : j;
      if (ja < aLen) { a = PLOAD(PPTR(aSlot + ja), v); }
      if (t <= bDeg) { b = PLOAD(PPTR(bSlot + t), v); }
    }
    la[PIDX(j, s)] = a;
    lb[PIDX(j, s)] = b;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (u32 Lb = L; Lb > 1; ) {
    u32 r = Lb % 5 == 0 ? 5 : Lb % 3 == 0 ? 3 : 2;
    PFN(polyPass)(la, tw, L, Lb, r, false, me);
    PFN(polyPass)(lb, tw, L, Lb, r, false, me);
    barrier(CLK_LOCAL_MEM_FENCE);
    Lb /= r;
  }

  for (u32 e = me; e < L * PS; e += POLY_G) { la[e] = cmul(la[e], lb[e]); }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (u32 rem = L, Lb = 1; rem > 1; ) {
    u32 r = rem % 2 == 0 ? 2 : rem % 3 == 0 ? 3 : 5;
    Lb *= r;
    PFN(polyPass)(la, tw, L, Lb, r, true, me);
    barrier(CLK_LOCAL_MEM_FENCE);
    rem /= r;
  }

  for (u32 e = me; e < outCount * PS; e += POLY_G) {
    u32 o = e / PS, s = e % PS;
    ulong v = pos0 + s;
    if (v < PNPOS + 1) { PSTORE(PPTR(outSlot + (dstFirst + o) % outMod), v, mul(la[PIDX((outFirst + o) % L, s)], invL)); }
  }
}

// out = -(a + b), slot by slot
void PFN(polyNegSumField)(global T2* out, global const T2* a, global const T2* b) {
  global PGF* o = (global PGF*) out + PDIST;
  global const PGF* pa = (global const PGF*) a + PDIST;
  global const PGF* pb = (global const PGF*) b + PDIST;
  for (ulong p = get_global_id(0); p < PNPOS; p += get_global_size(0)) { o[p] = neg(add(pa[p], pb[p])); }
}

#undef PIDX
#undef PPTR
#undef PLOAD
#undef PSTORE
