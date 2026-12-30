// Copyright (C) Mihai Preda and George Woltman

// One field of polytangle.cl:  PGF the element type, PFN(x) the name with the field's suffix, PDIST where the field's data starts.

// (a, b) -> (d1, d2) = sc (a' + s b', a' - s b'), a' = a + conj(b), b' = a - conj(b).  Inverse:  a' = (d1 + d2) scih,
// b' = (d1 - d2) conj(s) scih (1 / s = conj(s):  s is a root of unity of order dividing p + 1), a = (a' + b') / 2, b = conj((a' - b') / 2).
// sc = 1 / (2 c0), scih = c0, c0 the value of every element of the Low form of 1 (Stage2Poly.cpp measures it):  the diagonal form of 1
// is then 1, and a tail multiplication by 1 of the tangled form of a sum of diagonal products gives the sum of the products.
void PFN(polyOnePair)(PGF* pa, PGF* pb, PGF s, PZ sc, PZ scih, bool inverse) {
  PGF a = *pa, b = *pb;
  if (!inverse) {
    PGF a1 = add(a, conjugate(b)), b1 = sub(a, conjugate(b));
    PGF sb = cmul(b1, s);
    *pa = mul(add(a1, sb), sc);
    *pb = mul(sub(a1, sb), sc);
  } else {
    PGF a1 = mul(add(a, b), scih);
    PGF b1 = mul(cmul(sub(a, b), conjugate(s)), scih);
    *pa = mul(add(a1, b1), PINV2);
    *pb = conjugate(mul(sub(a1, b1), PINV2));
  }
}

// The pairs of pairMul (tailmul.cl) for u (a line) and v (its partner line reversed, or the line's own second half reversed when
// N == NH / 2):  element i of a quarter c has the twiddle of sTab[(c * NH / 4 + i) * G_H + me].  special:  line 0, whose first element
// (me == 0) is the DC pair (two real values, kept as 2 sc addsub(a)) and whose v[0] is self-paired (kept as 2 sc a).
void PFN(polyPairs)(u32 N, PGF* u, PGF* v, global const PGF* sTab, PZ sc, PZ scih, bool special, bool inverse, u32 me) {
  for (u32 i = 0; i < NH / 4; ++i) {
    if (special && i == 0 && me == 0) {
      if (!inverse) {
        u[0] = mul2(mul(U2(add(u[0].x, u[0].y), sub(u[0].x, u[0].y)), sc));
        v[0] = mul2(mul(v[0], sc));
      } else {
        u[0] = mul(mul(U2(add(u[0].x, u[0].y), sub(u[0].x, u[0].y)), scih), PINV2);
        v[0] = mul(v[0], scih);
      }
    } else {
      PFN(polyOnePair)(&u[i], &v[i], sTab[i * G_H + me], sc, scih, inverse);
    }
    if (N == NH) { PFN(polyOnePair)(&u[i + NH / 2], &v[i + NH / 2], sTab[(i + NH / 2) * G_H + me], sc, scih, inverse); }
    PFN(polyOnePair)(&u[i + NH / 4], &v[i + NH / 4], sTab[(i + NH / 4) * G_H + me], sc, scih, inverse);
    if (N == NH) { PFN(polyOnePair)(&u[i + 3 * NH / 4], &v[i + 3 * NH / 4], sTab[(i + 3 * NH / 4) * G_H + me], sc, scih, inverse); }
  }
}

// io:  a Low buffer, to the diagonal form (inverse == 0) or back
KERNEL(G_H) PFN(polyTangle)(P(T2) io, global const T2* sTabRaw, PZ sc, PZ scih, u32 inverse) {
  local PGF lds[LDS_BYTES(1) / sizeof(PGF)];
  LDSinit(lds, 1);
  const u32 H = ND / SMALL_HEIGHT;
  P(PGF) data = (P(PGF)) (io + PDIST);
  global const PGF* sTab = (global const PGF*) sTabRaw;
  u32 g = get_group_id(0);
  u32 line1 = g, line2 = g ? H - g : H / 2;
  u32 memline1 = transPos(line1, MIDDLE, WIDTH);
  u32 memline2 = transPos(line2, MIDDLE, WIDTH);
  u32 me = get_local_id(0);
  PGF p[NH], q[NH];
  read(G_H, NH, p, data, memline1 * SMALL_HEIGHT);
  read(G_H, NH, q, data, memline2 * SMALL_HEIGHT);
  if (g == 0) {
    reverse(lds, p + NH / 2, true);
    PFN(polyPairs)(NH / 2, p, p + NH / 2, sTab + line1 * NH * G_H, sc, scih, true, inverse, me);
    reverse(lds, p + NH / 2, true);
    reverse(lds, q + NH / 2, false);
    PFN(polyPairs)(NH / 2, q, q + NH / 2, sTab + line2 * NH * G_H, sc, scih, false, inverse, me);
    reverse(lds, q + NH / 2, false);
  } else {
    reverseLine(lds, q);
    PFN(polyPairs)(NH, p, q, sTab + line1 * NH * G_H, sc, scih, false, inverse, me);
    reverseLine(lds, q);
  }
  write(G_H, NH, p, data, memline1 * SMALL_HEIGHT);
  write(G_H, NH, q, data, memline2 * SMALL_HEIGHT);
}
