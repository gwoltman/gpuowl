// Copyright (C) Mihai Preda and George Woltman

#include "Pm1Poly.h"
#include "Pm1.h"

#include <algorithm>
#include <cassert>
#include <numeric>

namespace pm1 {

const vector<u32>& polyDs() {
  // The D of the paired stage 2 and more large ones:  a polynomial's cost per point hardly depends on D, so D is as large as the memory
  // holds phi(D) / 2 coefficients for, and what counts is D / phi(D) (the primes per coefficient)
  static const vector<u32> Ds = [] {
    vector<u32> ds = stage2Ds();
    for (u32 d : {390u, 510u, 570u, 780u, 2730u, 3570u, 3990u, 4290u, 5460u, 11550u}) { ds.push_back(d); }
    std::sort(ds.begin(), ds.end());
    ds.erase(std::unique(ds.begin(), ds.end()), ds.end());
    return ds;
  }();
  return Ds;
}

u32 polyM(u32 D) {
  u32 n = 0;
  for (u32 u = 1; u < D / 2; ++u) { n += std::gcd(u, D) == 1; }
  return n;
}

bool polySizeOK(u32 F, bool allow5) {
  if (!F) { return false; }
  while (F % 2 == 0) { F /= 2; }
  for (int i = 0; i < 2 && F % 3 == 0; ++i) { F /= 3; }
  for (int i = 0; allow5 && i < 2 && F % 5 == 0; ++i) { F /= 5; }
  return F == 1;
}

vector<u32> polySizes(u32 lo, u32 hi, bool allow5) {
  vector<u32> r;
  for (u64 f5 = 1; f5 <= (allow5 ? 25u : 1u); f5 *= 5) {
    for (u64 f3 = f5; f3 <= f5 * 9; f3 *= 3) {
      for (u64 f = f3; f <= hi; f *= 2) { if (f >= lo) { r.push_back(u32(f)); } }
    }
  }
  std::sort(r.begin(), r.end());
  return r;
}

PolyPlan planPoly(u64 B1, u64 B2, u32 D, u32 F) {
  assert(B1 >= 5 && B1 < B2 && D % 2 == 0 && stage2DFits(D, B1));
  PolyPlan plan{};
  plan.B1 = B1;
  plan.B2 = B2;
  plan.D = D;
  plan.F = F;
  for (u32 u = 1; u < D / 2; ++u) { if (std::gcd(u, D) == 1) { plan.us.push_back(u); } }
  plan.m = u32(plan.us.size());
  assert(F >= 2 * plan.m + 1);
  plan.P = F - 2 * plan.m;
  // q > B1 is in ((k - 1) D, k D) with k - 1 >= floor(B1 / D);  q <= B2 with k <= ceil(B2 / D)
  plan.kBegin = B1 / D + 1;
  plan.kEnd = (B2 + D - 1) / D + 1;
  return plan;
}

}
