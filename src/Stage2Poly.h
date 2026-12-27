// Copyright (C) Mihai Preda and George Woltman

#pragma once

// P-1 stage 2 on the GPU, polynomial form (pm1::PolyPlan, Pm1Poly.h):  acc = the product over the points k of R_k, a unit multiple of
// f(x^(kD)) = the product over the u coprime to D of (x^(kD) - x^u), so that every prime q = kD - u of (B1, B2] divides the order of x
// in acc's factors.  R_k comes from a cyclic convolution over the coefficient index (polymult.cl) of the chirp ring with the fixed
// polynomial, both kept in the "Low" (fully forward transformed) form of the NTT.  Only the pure NTT types (M61, M31+M61) can run
// it:  the convolution is exact in the NTT's fields.  The same results and savefile kind as Stage2 (p2-<E>/, plan version
// pm1::PolyPlan::VERSION, M = F).  By default (-use STAGE2_POLY=1) the cheaper of the two forms by the model; 2:  always; 0:  never.

#include "Stage2.h"
#include "Pm1Bounds.h"

class Stage2Poly {
public:
  // Whether the polynomial form is enabled (STAGE2_POLY 1, the default, or 2), and whether it is forced (2)
  static u32 mode(const Args& args);

  // The room for a polynomial stage 2 on the device of g, as pm1::choosePoly wants it:  none (slots = 0) when the form is not enabled or
  // can't run on g's device.  The FFT taken is g's when it qualifies, else the smallest NTT FFT that would (see fftFor); its slot
  // size and cost against g's FFT go into the room.
  static pm1::PolyRoom room(const Gpu& g);

  // Runs the polynomial stage 2, as Stage2::run runs the paired one:  on g (stage 1's Gpu) when its FFT is a pure NTT with the
  // headroom the sums of 2m + 1 products need, else on a Gpu of its own on the smallest NTT FFT that has it (g's buffers stay
  // allocated meanwhile).  D = 0 lets the planner choose D, F = 0 lets it choose F (for D); given, both must be valid.
  static Stage2Result run(Gpu& g, u64 B1, u64 B2, const vector<u32>& x, u32 D = 0, u32 F = 0);
};
