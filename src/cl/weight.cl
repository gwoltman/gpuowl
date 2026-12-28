// Copyright (C) Mihai Preda and George Woltman

#define STEP (NWORDS - (EXP % NWORDS))

#if !WAVEFRONT_R2
// bool isBigWord(u32 extra) { return extra < NWORDS - STEP; }

// 2 is a primitive q-th root of unity mod Mq, so the NWORDS-th root of two used by the IBDWT weights is 2^(NWORDS^-1 mod q).
// For a power-of-two NWORDS that is 2^(2^(q-1) / NWORDS) as 2^(q-1) == 1 mod q.  With PFA, NWORDS is PFA times a power of two
// and the host passes PFA_RINV61 = PFA^-1 mod 61 and PFA_RINV31 = PFA^-1 mod 31.
#if PFA
#define LOG2_ROOT_TWO61 ((u32) (((((u64) 1 << 60) / (NWORDS / PFA)) % 61) * PFA_RINV61 % 61))
#define LOG2_ROOT_TWO31 ((u32) (((((u64) 1 << 30) / (NWORDS / PFA)) % 31) * PFA_RINV31 % 31))
#else
#define LOG2_ROOT_TWO61 ((u32) ((((u64) 1 << 60) / NWORDS) % 61))
#define LOG2_ROOT_TWO31 ((u32) ((((u64) 1 << 30) / NWORDS) % 31))
#endif
// log2 of MIDDLE's share of the NTT's output scale.  With PFA the factor PFA is removed in fftMiddleOut, see pfaTwiddleInv, leaving PFA_M2.
#define LOG2_MIDDLE_NTT (PFA ? (MIDDLE / PFA == 8 ? 3 : MIDDLE / PFA == 4 ? 2 : MIDDLE / PFA == 2 ? 1 : 0) : MIDDLE == 1 ? 0 : MIDDLE == 2 ? 1 : MIDDLE == 4 ? 2 : MIDDLE == 8 ? 3 : 4)
#endif
// log2 of 2 * NWORDS:  the unnormalized NTT round trip multiplies by 2 * NWORDS (without PFA's odd factor, which fftMiddleOut divides out),
// which the inverse weight shifts remove.
#define NTT_LOG2_POW2(x) ((x) == 256 ? 8 : (x) == 512 ? 9 : (x) == 1024 ? 10 : (x) == 2048 ? 11 : 12)
#define NTT_LOG2_2N (NTT_LOG2_POW2(WIDTH) + LOG2_MIDDLE_NTT + NTT_LOG2_POW2(SMALL_HEIGHT) + 2)
// The NTT weight shifts:  the weight 2^k of a word is applied as shl by k + NTT_FWD_SHIFT(q) and removed as shr by k + NTT_INV_SHIFT(q).
// With NTT_WEIGHT_TABLE both are k - NTT_LOG2_2N, so that one shift serves both of carryFused's loops (see nttWeightTable in Gpu.cpp).
// Without it the forward weights are the stock 2^k, which the counters compute faster (4:512:8:512 carryFused on an RTX 5080 121 us
// vs 142, for reasons not found in the SASS).
// R2 keeps the full normalization in the inverse leg.
#if WAVEFRONT_R2
#define NTT_FWD_SHIFT(q) 0
#define NTT_INV_SHIFT(q) NTT_LOG2_2N
#else
#define NTT_FWD_SHIFT(q) (NTT_WEIGHT_TABLE ? (q) - NTT_LOG2_2N : 0)
#define NTT_INV_SHIFT(q) (NTT_WEIGHT_TABLE ? (q) - NTT_LOG2_2N : NTT_LOG2_2N)
#endif

// Determine the fractional-bits-per-word for a given FFT word.  The fracbits value is (word * STEP % NWORDS) / NWORDS.
// The fracbits value is multiplied by 2^32 and truncated to make an integer.  Fracbits can be used to determine weights and big-vs-little-word flags.
// Weight is 2^(1 - fracbits), but if fracbits is zero it is 2^0.
// Big word is true if fracbits + FRAC_BPW_HI does not overflow, but also true if fracbits is zero.
// To eliminate special logic for the FFT word 0, we subtract one from fracbits.
u32 fracBits(u32 i) {
#if NWORDS_IS_POWER_OF_TWO
  return i * (FRAC_BPW_HI + 1) - 1;               // We know FRAC_BPW_LO is -1
#else
  return i * FRAC_BPW_HI + mul_hi(i, FRAC_BPW_LO) - 1;
#endif
}

// Somewhat similar to the above.  Also returns the number of big words that occurred in getting to a given word.
u64 comboFracBits(u32 i) {
#if NWORDS_IS_POWER_OF_TWO
  return (u64)i * (u64)(FRAC_BPW_HI + 1) - 1;     // We know FRAC_BPW_LO is -1
#else
  return (u64)i * (u64)FRAC_BPW_HI + mul_hi(i, FRAC_BPW_LO) - 1;
#endif
}

#if PFA
// The NTT kernels' 64-bit weight counter (low 32 bits frac_bits, high 32 bits the weight shift) for the first word of the pair
// at column x of line g, computed from scratch as the kernels do for their first pair.  With PFA a line's pairs are not a
// constant word distance apart, so the kernels call this for every pair.  q is 31 or 61, extra_shift is added to the shift.
u64 pfaComboOfPair(u32 pair, u32 q, u32 bigword_weight_shift_minus1, u32 extra_shift) {
  u32 word_index = pair * 2;
  u64 c = comboFracBits(word_index) + make_u64(word_index % q * bigword_weight_shift_minus1, 0xFFFFFFFF);
  return make_u64(((u32) (c >> 32) % q + extra_shift) % q, (u32) c);
}
u64 pfaCombo(u32 x, u32 g, u32 q, u32 bigword_weight_shift_minus1, u32 extra_shift) {
  return pfaComboOfPair(pfaPair(x, g), q, bigword_weight_shift_minus1, extra_shift);
}
// The combo step for a distance of dpair pairs (may be negative): the exact fixed-point frac of the word distance (no -1) and its weight
// shift mod q.  A negative distance is taken as dpair + NWORDS / 2 pairs, the same frac with (EXP % NWORDS) + NWORDS * shift_minus1 more
// in the weight shift, which is taken off again.  With constant arguments the compiler folds all of it.
u64 pfaComboStep(i32 dpair, u32 q, u32 bigword_weight_shift_minus1) {
  u32 dw = (u32) (dpair < 0 ? 2 * dpair + NWORDS : 2 * dpair);
  u64 f = (u64) dw * FRAC_BPW_HI + (((u64) dw * FRAC_BPW_LO) >> 32);
  u32 h = (u32) (((f >> 32) + (u64) dw * bigword_weight_shift_minus1) % q);
  if (dpair < 0) { h = (h + q - (u32) (((u64) (EXP % NWORDS) + (u64) NWORDS * bigword_weight_shift_minus1) % q)) % q; }
  return make_u64(h, (u32) f);
}

// The same for carryFused's i-th pair of thread lowMe (column lowMe + i * G_W).  Its distance from the thread's pair 0 is a compile-time
// constant, one of two as pfaRowI wraps or not, so its combo is pair 0's plus that step: a 64-bit add and one subtract instead of a
// comboFracBits and three % q.  The frac bits come out one unit low (two truncations instead of one), which changes no big/little word
// flag, weight shift or weight decision (checked exhaustively).
#if WAVEFRONT_R2
u64 pfaComboFromSeed(u64 c0, u32 r0, u32 i, u32 q, u32 bigword_weight_shift_minus1) {
#else
u64 pfaComboI(u32 lowMe, u32 i, u32 g, u32 q, u32 bigword_weight_shift_minus1, u32 extra_shift) {
  u32 r0 = pfaRow0(lowMe, g);
  u64 c0 = pfaComboOfPair(lowMe * PFA_BH + g % PFA_BH + PFA_L * r0, q, bigword_weight_shift_minus1, extra_shift);
#endif
  if (i == 0) { return c0; }
  u32 ci = (PFA - i * (G_W * PFA_BH % PFA * PFA_LINV % PFA) % PFA) % PFA;     // pfaRowI's step
  i32 dpair = (i32) (i * G_W * PFA_BH + PFA_L * ci);
  u64 c = c0 + (r0 + ci >= PFA ? pfaComboStep(dpair - (i32) (PFA_L * PFA), q, bigword_weight_shift_minus1)
                               : pfaComboStep(dpair, q, bigword_weight_shift_minus1));
  u32 h = (u32) (c >> 32);                                                   // < 2q: both parts below q, plus a carry
  return make_u64(h >= q ? h - q : h, (u32) c);
}
#if WAVEFRONT_R2
u64 pfaComboI(u32 lowMe, u32 i, u32 g, u32 q, u32 bigword_weight_shift_minus1, u32 extra_shift) {
  u32 r0 = pfaRow0(lowMe, g);
  u64 c0 = pfaComboOfPair(lowMe * PFA_BH + g % PFA_BH + PFA_L * r0, q, bigword_weight_shift_minus1, extra_shift);
  return pfaComboFromSeed(c0, r0, i, q, bigword_weight_shift_minus1);
}

#if PFA_CARRY_SEED
u64 pfaStoredCombo(uint2 seed, u32 i, u32 q, u32 step, u32 extra) {
  const u32 shift = q == 31 ? (seed.y & 31u) : ((seed.y >> 5) & 63u);
  const u64 c0 = make_u64((shift + extra) % q, seed.x);
#if PFA_CARRY_SEED == 2
  return pfaComboFromSeed(c0, (seed.y >> 11) & 15, i, q, step);
#else
  return pfaComboFromSeed(c0, seed.y >> 11, i, q, step);
#endif
}
#endif
#endif

// The FP weights of the pair p at column x of line g.  With p = x * PFA_BH + b + PFA_L * r (b = g % PFA_BH, r the row offset),
// genWeights stores the (inverse weight, weight) of word 2 * x * PFA_BH at THREAD_WEIGHTS[x] (x < WIDTH, scaled as the stock
// per-thread weights) and those of word 2 * (b + PFA_L * r), minus one, at THREAD_WEIGHTS[WIDTH + b + PFA_BH * r].  The weight of
// word k is 2^(extra(k) / NWORDS) with extra(k) = k * STEP % NWORDS, so the product of the two is too large by 2 exactly when the
// extras wrap, i.e. when extra(2p) < extra(2 * x * PFA_BH).  w0 gets the (inverse weight, weight) of word 2p, w1 that of 2p + 1.

#endif

// Routines to access the 8 precomputed step weights
u32 weightStepIndex(u32 i) { return i * STEP % NW * (8 / NW); }
u32 weightStepFracBits(u32 i) { return 0xFFFFFFFF - (weightStepIndex(i) << 29); }


#if FFT_FP64

T fweightStep(u32 i) {
  const T TWO_TO_NTH[8] = {
    // 2^(k/8) -1 for k in [0..8)
    0,
    0.090507732665257662,
    0.18920711500272105,
    0.29683955465100964,
    0.41421356237309503,
    0.54221082540794086,
    0.68179283050742912,
    0.83400808640934243,
  };
  return TWO_TO_NTH[weightStepIndex(i)];
}

T iweightStep(u32 i) {
  const T TWO_TO_MINUS_NTH[8] = {
    // 2^-(k/8) - 1 for k in [0..8)
    0,
    -0.082995956795328771,
    -0.15910358474628547,
    -0.2288945872960296,
    -0.29289321881345248,
    -0.35158022267449518,
    -0.40539644249863949,
    -0.45474613366737116,
  };
  return TWO_TO_MINUS_NTH[weightStepIndex(i)];
}

// This routine is not used.  It forces "-use NO_ASM" in Windows.  bfi should be replaced by a builtin if ever needed.
//u32 bfi(u32 u, u32 mask, u32 bits) {
//#if HAS_ASM
//  u32 out;
//  __asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(out) : "v"(mask), "v"(u), "v"(bits));
//  return out;
//#else
//  // return (u & mask) | (bits & ~mask);
//  return (u & mask) | bits;
//#endif
//}

T optionalDouble(T iw) {
  // In a straightforward implementation, inverse weights are between 0.5 and 1.0.  We use inverse weights between 1.0 and 2.0
  // because it allows us to implement this routine with a single OR instruction on the exponent.   The original implementation
  // where this routine took as input values from 0.25 to 1.0 required both an AND and an OR instruction on the exponent.
  // return iw <= 1.0 ? iw * 2 : iw;
  assert(iw > 0.5 && iw < 2);
  uint2 u = as_uint2(iw);

  u.y |= 0x00100000;
  // u.y = bfi(u.y, 0xffefffff, 0x00100000);

  return as_double(u);
}

T optionalHalve(T w) {    // return w >= 4 ? w / 2 : w;
  // In a straightforward implementation, weights are between 1.0 and 2.0.  We use weights between 2.0 and 4.0 because
  // it allows us to implement this routine with a single AND instruction on the exponent.   The original implementation
  // where this routine took as input values from 1.0 to 4.0 required both an AND and an OR instruction on the exponent.
  assert(w >= 2 && w < 8);
  uint2 u = as_uint2(w);
  u.y &= 0xFFEFFFFF;
  //u.y = bfi(u.y, 0xffefffff, 0);
  return as_double(u);
}

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

F fweightStep(u32 i) {
  const F TWO_TO_NTH[8] = {
    // 2^(k/8) -1 for k in [0..8)
    0,
    0.090507732665257662f,
    0.18920711500272105f,
    0.29683955465100964f,
    0.41421356237309503f,
    0.54221082540794086f,
    0.68179283050742912f,
    0.83400808640934243f,
  };
  return TWO_TO_NTH[weightStepIndex(i)];
}

F iweightStep(u32 i) {
  const F TWO_TO_MINUS_NTH[8] = {
    // 2^-(k/8) - 1 for k in [0..8)
    0,
    -0.082995956795328771f,
    -0.15910358474628547f,
    -0.2288945872960296f,
    -0.29289321881345248f,
    -0.35158022267449518f,
    -0.40539644249863949f,
    -0.45474613366737116f,
  };
  return TWO_TO_MINUS_NTH[weightStepIndex(i)];
}

F optionalDouble(F iw, int flag) {
  // The 23 bits of precision in a float is not enough to handle doubling and halving the same way FP64 does.
  // A straightforward implementation.  Inverse weights are between > 0.5 and <= 1.0.
  F doubled_iw = iw + iw;
  return flag ? doubled_iw : iw;
}

F optionalHalve(F w, int flag) {
  // A straightforward implementation.  Weights are between >= 1.0 and < 2.0.
  F halved_w = w * 0.5f;
  return flag ? halved_w : w;
}

#endif


/**************************************************************************/
/*            Helper routines for NTT weight calculations                 */
/**************************************************************************/

#if NTT_GF31

// if (weight_shift > 31) weight_shift -= 31;
// This version uses PTX instructions which may be faster on nVidia GPUs
u32 adjust_m31_weight_shift (u32 weight_shift) {
  return optional_mod(weight_shift, 31);
}

#endif


#if NTT_GF61

// if (weight_shift > 61) weight_shift -= 61;
// This version uses PTX instructions which may be faster on nVidia GPUs
u32 adjust_m61_weight_shift (u32 weight_shift) {
  return optional_mod(weight_shift, 61);
}

#endif

#if WAVEFRONT_R2
#ifndef HYBRID_WEIGHT_TABLE
#define HYBRID_WEIGHT_TABLE 0
#endif
#if HYBRID_WEIGHT_TABLE < 0 || HYBRID_WEIGHT_TABLE > 3
#error HYBRID_WEIGHT_TABLE must be 0, 1, 2 or 3
#endif
#if HYBRID_WEIGHT_TABLE
#if !PFA || !(FFT_TYPE == FFT3261 || FFT_TYPE == FFT323161)
#error HYBRID_WEIGHT_TABLE requires an FP32 PFA hybrid
#endif
// Match BigTabFP32: changing OpenCL address space is not a legal pointer cast.
#if AMDGPU
typedef constant const u32* TABLE_RESTRICT HybridWtTab;
#else
typedef global const u32* TABLE_RESTRICT HybridWtTab;
#endif
// Adapted from upstream db643c38. Mode1 retains the packed word across
// the carry wait; mode2 reloads it; mode3 uses separate inverse/forward halves.
// genWeights builds one u32 per pair of words, at line * WIDTH + column (column lowMe + i * G_W, so adjacent lanes read adjacent
// words).  The FP hybrids keep it after their FP weights in THREAD_WEIGHTS, the others get it as an argument.  The entry for the
// first (inverse weight) loop holds:
//   bits  0-4,  5-9    GF31 inverse weight shifts of the pair's two words, as shr amounts with log2_NWORDS + 1 included
//   bits 14-19, 26-31  the same for GF61 (the top field needs no mask, the bottom one no shift)
//   bits 10, 11        the big-word flags of the two words
//   bits 12, 13        the FP32 hybrids' weight wrap flags: frac_bits > base_frac_bits and frac_bits + FRAC_BPW_HI > FRAC_BPW_HI
//                      (with PFA pfaWeightsOf's two tests)
// The second (forward weight) loop's shr amounts are, with HYBRID_WEIGHT_TABLE == 3, in a second table of entries laid out the same way
// (flags included).  Otherwise the one-NTT types keep them in the spare bits (GF31: bits 14-18 and 27-31, GF61: bits 20-25 and 0-5),
// and with both GF31 and GF61, which leave too few spare bits, they are derived: a word's two shr amounts add up to
// log2_NWORDS + 1 mod q.
#define HPW_BIG0  (1u << 10)
#define HPW_BIG1  (1u << 11)
#define HPW_WRAP  (1u << 12)
#define HPW_WRAP1 (1u << 13)

u32 hpwField(u32 e, u32 pos, u32 n) { return pos + n == 32 ? e >> pos : (e >> pos) & ((1u << n) - 1); }

// The first loop's entry for pair i
u32 hpwLoad1(HybridWtTab tab, u32 idx, u32 i) { return tab[idx + i * G_W]; }

// The second loop's entry for pair i.  With HYBRID_WEIGHT_TABLE == 2 the caller hides idx from the optimizer so that this is a reload.
// With 1 the first loop's entry was kept; it is hidden too, so that the compiler decodes it again instead of keeping its fields.
u32 hpwLoad2(HybridWtTab tab, u32 idx, u32 i, u32 kept) {
  if (HYBRID_WEIGHT_TABLE == 3) { return tab[BIG_HEIGHT * WIDTH + idx + i * G_W]; }
  if (HYBRID_WEIGHT_TABLE == 2) { return tab[idx + i * G_W]; }
  OPAQUE(kept);
  return kept;
}

#if NTT_GF31
u32 hpwShr31(u32 e, u32 word) { return word ? hpwField(e, 5, 5) : hpwField(e, 0, 5); }

// The second loop's weight shift as the shl amount the kernels use (shl(x, k) is shr(x, 31 - k), which the compiler folds)
u32 hpwShl31(u32 e, u32 word, u32 log2_nwords_plus1) {
  if (HYBRID_WEIGHT_TABLE == 3) { return 31 - hpwShr31(e, word); }
  if (!NTT_GF61) { return 31 - (word ? hpwField(e, 27, 5) : hpwField(e, 14, 5)); }
  return optional_mod(hpwShr31(e, word) + 31 - log2_nwords_plus1, 31);
}
#endif

#if NTT_GF61
u32 hpwShr61(u32 e, u32 word) { return word ? hpwField(e, 26, 6) : hpwField(e, 14, 6); }

u32 hpwShl61(u32 e, u32 word, u32 log2_nwords_plus1) {
  if (HYBRID_WEIGHT_TABLE == 3) { return 61 - hpwShr61(e, word); }
  if (!NTT_GF31) { return 61 - (word ? hpwField(e, 0, 6) : hpwField(e, 20, 6)); }
  return optional_mod(hpwShr61(e, word) + 61 - log2_nwords_plus1, 61);
}
#endif


#endif
#else
#if NTT_GF31 && NTT_GF61
// One step of the two weight counters of carryFused for M31+M61 and FP32+M31+M61 (low word frac_bits, high word the shift).
// The two counters' low words (frac_bits) are always equal, so only GF31's is kept:  each step adds the low word once and both
// shifts add their high word plus its carry (4:512:8:512 carryFused on an RTX 5080 119.5 us vs 121.7)
#if ENABLE_PTX_CF_HI32 && HAS_PTX >= 200
// The carry as a PTX carry chain:  the frac_bits add sets the carry and both shift adds read it (addc leaves it unchanged).
// Fewest instructions (1 + 2 per step), but on an RTX 5080 the C version below is faster:  4:512:8:512 carryFused 120.6 us vs 119.5.
// Off by default; define ENABLE_PTX_CF_HI32 to try it.
#define CF_HI32_STEP(s31, s61) { u32 lo_ = (u32) (s31), h31_ = (u32) ((s31) >> 32), h61_ = (u32) ((s61) >> 32); \
    __asm("add.cc.u32 %0, %0, %3;\n\taddc.u32 %1, %1, %4;\n\taddc.u32 %2, %2, %5;" \
          : "+r"(frac_bits), "+r"(m31_weight_shift), "+r"(m61_weight_shift) : "r"(lo_), "r"(h31_), "r"(h61_)); \
    m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift); m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift); }
#else
#define CF_HI32_STEP(s31, s61) { u32 c = frac_bits > ~(u32) (s31); frac_bits += (u32) (s31); \
    m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift + (u32) ((s31) >> 32) + c); \
    m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift + (u32) ((s61) >> 32) + c); }
#endif
#endif

/**************************************************************************/
/*      NTT_WEIGHT_TABLE: carryFused's per-pair weight shifts and flags   */
/**************************************************************************/

// genWeights builds one u32 per pair of words, at line * WIDTH + column (column lowMe + i * G_W, so adjacent lanes read adjacent
// words).  The FP hybrids keep it after their FP weights in THREAD_WEIGHTS, the others get it as an argument.  The entry holds:
//   bits  0-4,  5-9    GF31 weight shifts of the pair's two words
//   bits 14-19, 26-31  the same for GF61 (the top field needs no mask, the bottom one no shift)
//   bits 10, 11        the big-word flags of the two words
//   bits 12, 13        the FP32 hybrids' weight wrap flags: frac_bits > base_frac_bits and frac_bits + FRAC_BPW_HI > FRAC_BPW_HI
//                      (with PFA pfaWeightsOf's two tests)
// A word's shift u = k - NTT_LOG2_2N mod q serves both loops:  the first (inverse weight) shifts right by u, the second (forward
// weight) left by u (see nttWeightTable in Gpu.cpp).
#define NTW_BIG0  (1u << 10)
#define NTW_BIG1  (1u << 11)
#define NTW_WRAP  (1u << 12)
#define NTW_WRAP1 (1u << 13)

u32 ntwField(u32 e, u32 pos, u32 n) { return pos + n == 32 ? e >> pos : (e >> pos) & ((1u << n) - 1); }

// The first loop's entry for pair i
u32 ntwLoad1(NttWtTab tab, u32 idx, u32 i) { return tab[idx + i * G_W]; }

// The second loop's entry for pair i.  With NTT_WEIGHT_TABLE == 2 the caller hides idx from the optimizer so that this is a reload.
// With 1 the first loop's entry was kept; it is hidden too, so that the compiler decodes it again instead of keeping its fields.
u32 ntwLoad2(NttWtTab tab, u32 idx, u32 i, u32 kept) {
  if (NTT_WEIGHT_TABLE == 2) { return tab[idx + i * G_W]; }
  OPAQUE(kept);
  return kept;
}

#if NTT_GF31
u32 ntwShr31(u32 e, u32 word) { return word ? ntwField(e, 5, 5) : ntwField(e, 0, 5); }
#endif

#if NTT_GF61
u32 ntwShr61(u32 e, u32 word) { return word ? ntwField(e, 26, 6) : ntwField(e, 14, 6); }
#endif
#endif

#if PFA
#if FFT_FP32
// x the column, b = g % PFA_BH and r the row of the pair at column x of line g (see pfaPair)
#if !WAVEFRONT_R2
// The wrap flags are the two tests below, or taken from NTT_WEIGHT_TABLE (see pfaWeightsIW)
void pfaWeightsOfW(u32 x, u32 b, u32 r, BigTabFP32 THREAD_WEIGHTS, bool wrap, bool wrap1, F2 *w0, F2 *w1) {
  F2 w = fancyMul(TFLOAD(&THREAD_WEIGHTS[x]), TFLOAD(&THREAD_WEIGHTS[WIDTH + b + PFA_BH * r]));
  w = U2(optionalDouble(w.x, wrap), optionalHalve(w.y, wrap));
  *w0 = w;
  *w1 = U2(optionalDouble(fancyMul(w.x, IWEIGHT_STEP), wrap1), optionalHalve(fancyMul(w.y, WEIGHT_STEP), wrap1));
}
#endif
void pfaWeightsOf(u32 x, u32 b, u32 r, BigTabFP32 THREAD_WEIGHTS, F2 *w0, F2 *w1) {
  u32 q = x * PFA_BH + b;
  // fracBits(k) is (1 - extra(k) / NWORDS) * 2^32 - 1 (wrapping), so the extras wrap exactly when the frac bits do not, and the second
  // word's extra wraps exactly when its frac bits do not (the test the non-PFA code uses).  No 64-bit % NWORDS.
  u32 fp = fracBits(2 * (q + PFA_L * r));
  bool wrap = fp > fracBits(2 * x * PFA_BH);                 // extra(2p) < extra(2 * x * PFA_BH)
#if WAVEFRONT_R2
  F2 w = fancyMul(TFLOAD(&THREAD_WEIGHTS[x]), TFLOAD(&THREAD_WEIGHTS[WIDTH + b + PFA_BH * r]));
  w = U2(optionalDouble(w.x, wrap), optionalHalve(w.y, wrap));
  bool wrap1 = fp + FRAC_BPW_HI > FRAC_BPW_HI;               // extra(2p) + STEP >= NWORDS
  *w0 = w;
  *w1 = U2(optionalDouble(fancyMul(w.x, IWEIGHT_STEP), wrap1), optionalHalve(fancyMul(w.y, WEIGHT_STEP), wrap1));
}
#if PFA_CARRY_SEED == 2
void pfaWeightsFromMask(u32 lowMe, u32 i, u32 line, uint2 seed, BigTabFP32 THREAD_WEIGHTS, F2 *w0, F2 *w1) {
  const u32 x = lowMe + i * G_W;
  const u32 b = line % PFA_BH;
  const u32 r = pfaRowI((seed.y >> 11) & 15, i);
  const bool wrap = (seed.y >> (16 + i)) & 1;
  const bool wrap1 = (seed.y >> (24 + i)) & 1;
  F2 w = fancyMul(TFLOAD(&THREAD_WEIGHTS[x]), TFLOAD(&THREAD_WEIGHTS[WIDTH + b + PFA_BH * r]));
  w = U2(optionalDouble(w.x, wrap), optionalHalve(w.y, wrap));
  *w0 = w;
  *w1 = U2(optionalDouble(fancyMul(w.x, IWEIGHT_STEP), wrap1), optionalHalve(fancyMul(w.y, WEIGHT_STEP), wrap1));
}
#endif
#else
  bool wrap1 = fp + FRAC_BPW_HI > FRAC_BPW_HI;               // extra(2p) + STEP >= NWORDS
  pfaWeightsOfW(x, b, r, THREAD_WEIGHTS, wrap, wrap1, w0, w1);
}
#endif
void pfaWeights(u32 x, u32 g, BigTabFP32 THREAD_WEIGHTS, F2 *w0, F2 *w1) {
  u32 b = g % PFA_BH;
  pfaWeightsOf(x, b, (g % PFA + PFA - (x * PFA_BH + b) % PFA) * PFA_LINV % PFA, THREAD_WEIGHTS, w0, w1);
}
#if WAVEFRONT_R2
#if HYBRID_WEIGHT_TABLE
#if (H7_WEIGHT & 2) && HAS_PTX >= 700
// Each 32-lane warp spans one line, whose seven column-dependent
// scale factors can be broadcast from the first seven lanes.
F weightFromLane(F x, u32 lane) {
  u32 v;
  __asm("shfl.sync.idx.b32 %0, %1, %2, 0x001f, 0xffffffff;" : "=r"(v) : "r"(as_uint(x)), "r"(lane));
  return as_float(v);
}
#endif
void pfaWeightsPacked(u32 lowMe, u32 i, u32 line, BigTabFP32 table, u32 packed, F2 *w0, F2 *w1) {
#if AXIS_WEIGHT
  const u32 x=lowMe+i*G_W;
  const u32 off=WIDTH+BIG_HEIGHT+WIDTH*BIG_HEIGHT*(HYBRID_WEIGHT_TABLE==3?1:0)/2+WIDTH*BIG_HEIGHT/2;
  F2 col=TFLOAD(&table[off+x]);
  F2 row=TFLOAD(&table[off+2*WIDTH+line]);
#if AXIS_WEIGHT & 4
  F2 w=U2(col.x*row.x,col.y*row.y);
#else
  F2 w=fancyMul(col,row);
#endif
#if AXIS_WEIGHT & 2
  F2 other=TFLOAD(&table[off+WIDTH+x]);
#if AXIS_WEIGHT & 4
  F2 z=U2(other.x*row.x,other.y*row.y);
#else
  F2 z=fancyMul(other,row);
#endif
#ifdef FASTFP_SCALE
  const u32 inv=(FASTFP_SCALE<<23);
#else
  const u32 inv=0;
#endif
#if AXIS_WEIGHT & 8
  const u32 da=(packed&HPW_WRAP)<<11;
  const u32 db=(packed&HPW_WRAP1)<<10;
  *w0=U2(as_float((as_uint(w.x)+da)-inv),as_float(as_uint(w.y)-da));
  *w1=U2(as_float((as_uint(z.x)+db)-inv),as_float(as_uint(z.y)-db));
#else
  const bool wa=(packed&HPW_WRAP)!=0,wb=(packed&HPW_WRAP1)!=0;
  const float a=as_float(as_uint(1.0f)-inv);
  *w0=U2(w.x*(wa?a+a:a),optionalHalve(w.y,wa));
  *w1=U2(z.x*(wb?a+a:a),optionalHalve(z.y,wb));
#endif
#endif
#else
  u32 x = lowMe + i * G_W, b = line % PFA_BH;
#if H7_ROW == 1 || H7_ROW == 2
  u32 r = hpwField(packed, 20, 3);
#elif H7_ROW == 3 || H7_ROW == 4
  // With 512 == 1 (mod 7), the PFA row is floor(line/512) - x (mod 7).
  u32 r = pfaRowI((line / 512 + 7 - lowMe % 7) % 7, i);
#else
  u32 r = pfaRowI(pfaRow0(lowMe, line), i);
#endif
#if (H7_WEIGHT & 2) && HAS_PTX >= 700
  const u32 t=min(lowMe&7,6u);
#if H7_ROW == 2 || H7_ROW == 3
  F2 v=TFLOAD(&table[WIDTH+BIG_HEIGHT+WIDTH*BIG_HEIGHT+b*8+t]);
#else
  F2 v=TFLOAD(&table[WIDTH+b+PFA_BH*t]);
#endif
  F2 w=fancyMul(TFLOAD(&table[x]),U2(weightFromLane(v.x,r),weightFromLane(v.y,r)));
#else
#if H7_ROW == 2 || H7_ROW == 3
  F2 w = fancyMul(TFLOAD(&table[x]), TFLOAD(&table[WIDTH + BIG_HEIGHT + WIDTH * BIG_HEIGHT + b * 8 + r]));
#else
  F2 w = fancyMul(TFLOAD(&table[x]), TFLOAD(&table[WIDTH + b + PFA_BH * r]));
#endif
#endif
#endif
#if !(AXIS_WEIGHT&2)
#if (FASTFP&2)
  const u32 da=(packed & HPW_WRAP)<<11;
  const u32 db=(packed & HPW_WRAP1)<<10;
  #if FASTFP_SCALE
  const u32 shift=(FASTFP_SCALE<<23);
 #else
  const u32 shift=0;
 #endif
  w=U2(as_float((as_uint(w.x)+da)-shift),as_float(as_uint(w.y)-da));
  *w0=w;
  *w1=U2(as_float(as_uint(fancyMul(w.x,IWEIGHT_STEP))+db),as_float(as_uint(fancyMul(w.y,WEIGHT_STEP))-db));
#else
 #if FASTFP_SCALE==32
  w.x*=2.3283064365386962890625e-10f;
 #elif FASTFP_SCALE==61
  w.x*=4.3368086899420177360298112034798e-19f;
 #endif
#if (H7_WEIGHT & 5)
  // All four factors are normal. Scaling either side of the FMA
  // by an integral power of two gives identical rounded results.
  u32 d0=packed & (1u<<23), d1=(packed>>1)&(1u<<23);
#if (H7_WEIGHT & 4)
  F2 v1=U2(fancyMul(w.x,IWEIGHT_STEP),fancyMul(w.y,WEIGHT_STEP));
  d1 += d0;
#endif
  w=U2(as_float(as_uint(w.x)+d0),as_float(as_uint(w.y)-d0));
  *w0=w;
#if !(H7_WEIGHT & 4)
  F2 v1=U2(fancyMul(w.x,IWEIGHT_STEP),fancyMul(w.y,WEIGHT_STEP));
#endif
  *w1=U2(as_float(as_uint(v1.x)+d1),as_float(as_uint(v1.y)-d1));
#else
  bool wrap = (packed & HPW_WRAP) != 0, wrap1 = (packed & HPW_WRAP1) != 0;
  w = U2(optionalDouble(w.x, wrap), optionalHalve(w.y, wrap));
  *w0 = w;
  *w1 = U2(optionalDouble(fancyMul(w.x, IWEIGHT_STEP), wrap1), optionalHalve(fancyMul(w.y, WEIGHT_STEP), wrap1));
#endif
#endif
#endif
}
#endif

void pfaWeightsI(u32 lowMe, u32 i, u32 g, BigTabFP32 THREAD_WEIGHTS, F2 *w0, F2 *w1) {
  pfaWeightsOf(lowMe + i * G_W, g % PFA_BH, pfaRowI(pfaRow0(lowMe, g), i), THREAD_WEIGHTS, w0, w1);
#else
void pfaWeightsI(u32 lowMe, u32 i, u32 g, BigTabFP32 THREAD_WEIGHTS, F2 *w0, F2 *w1) {
  pfaWeightsOf(lowMe + i * G_W, g % PFA_BH, pfaRowI(pfaRow0(lowMe, g), i), THREAD_WEIGHTS, w0, w1);
}
void pfaWeightsIW(u32 lowMe, u32 i, u32 g, BigTabFP32 THREAD_WEIGHTS, bool wrap, bool wrap1, F2 *w0, F2 *w1) {
  pfaWeightsOfW(lowMe + i * G_W, g % PFA_BH, pfaRowI(pfaRow0(lowMe, g), i), THREAD_WEIGHTS, wrap, wrap1, w0, w1);
#endif
}
#endif

#if FFT_FP64
// FFT64 carryFused's big-word test value (fracBits + FRAC_BPW_HI, as without PFA) of the first word of its i-th pair, from pair 0's
#if WAVEFRONT_R2
u32 pfaFracBitsI(u32 lowMe, u32 i, u32 g) {
  return fracBits(2 * ((lowMe + i * G_W) * PFA_BH + g % PFA_BH + PFA_L * pfaRowI(pfaRow0(lowMe, g), i))) + FRAC_BPW_HI;
}
#else
// (pfaFrac32, r0 = pfaRow0):  fracBits(k) is the top half of k * FRAC_BPW mod 2^64, minus one, so pair i's is pair 0's plus the top half of
// a compile-time step, one of two as pfaRowI wraps or not (the wrap is NWORDS words fewer, pfaFrac32Wrap).  A select and a 32-bit add
// instead of pfaRowI and a fracBits.
// The sum misses the carry out of the bottom halves, one per add, so it is up to 2 short of the exact value and never over.  That never
// changes a big-word test:  the value of word k is (1 - (k * (E % NWORDS) mod NWORDS) / NWORDS) * 2^32 - 1, apart by 2^32 / NWORDS (over
// 500) for the different residues, and the only words whose value is near an edge of the tests are the last two (the ties of FRAC_BPW,
// see clDefines), whose values are just below the wrap at 2^32:  lowering them is safe, raising them would not be.
#define PFA_FRAC64 (((u64) FRAC_BPW_HI << 32) | FRAC_BPW_LO)
u32 pfaFrac32(u32 lowMe, u32 g, u32 r0) { return fracBits(2 * (lowMe * PFA_BH + g % PFA_BH + PFA_L * r0)) + FRAC_BPW_HI; }
// pfaFrac32 less NWORDS words, as an add (of -NWORDS words' frac mod 2^64) so that it too can only fall short
u32 pfaFrac32Wrap(u32 f0) { return f0 + (u32) ((0 - (u64) (2 * PFA_L * PFA) * PFA_FRAC64) >> 32); }
u32 pfaFracBitsStep32(u32 f0, u32 f0Wrap, u32 r0, u32 i) {
  u32 ci = (PFA - i * (G_W * PFA_BH % PFA * PFA_LINV % PFA) % PFA) % PFA;     // pfaRowI's step
  return (r0 >= PFA - ci ? f0Wrap : f0) + (u32) (((u64) (2 * (i * G_W * PFA_BH + PFA_L * ci)) * PFA_FRAC64) >> 32);
}

// The weight and inverse weight ratios, minus one, of carryFused's pair i to its pair 0 (the host's PFA_FWSTEP / PFA_IWSTEP):  one
// fancyMul and an optionalHalve / optionalDouble per pair as without PFA, instead of pfaWeightsI's two table loads and two fancyMuls
#if defined(PFA_FWSTEP)                                                        // FFT64 only, not the PFA hybrids
T pfaFWeightStep(u32 i) { const T tab[NW] = PFA_FWSTEP; return tab[i]; }
T pfaIWeightStep(u32 i) { const T tab[NW] = PFA_IWSTEP; return tab[i]; }
#endif
#endif

// The FP64 weights are kept in [2, 4) (inverse weights in [1, 2)), which optionalHalve / optionalDouble restore from the value.
void pfaWeightsOf(u32 x, u32 b, u32 r, BigTab THREAD_WEIGHTS, T2 *w0, T2 *w1) {
  T2 w = fancyMul(TFLOAD(&THREAD_WEIGHTS[x]), TFLOAD(&THREAD_WEIGHTS[WIDTH + b + PFA_BH * r]));
  w = U2(optionalDouble(w.x), optionalHalve(w.y));
  *w0 = w;
  *w1 = U2(optionalDouble(fancyMul(w.x, IWEIGHT_STEP)), optionalHalve(fancyMul(w.y, WEIGHT_STEP)));
}
void pfaWeights(u32 x, u32 g, BigTab THREAD_WEIGHTS, T2 *w0, T2 *w1) {
  u32 b = g % PFA_BH;
  pfaWeightsOf(x, b, (g % PFA + PFA - (x * PFA_BH + b) % PFA) * PFA_LINV % PFA, THREAD_WEIGHTS, w0, w1);
}
void pfaWeightsI(u32 lowMe, u32 i, u32 g, BigTab THREAD_WEIGHTS, T2 *w0, T2 *w1) {
  pfaWeightsOf(lowMe + i * G_W, g % PFA_BH, pfaRowI(pfaRow0(lowMe, g), i), THREAD_WEIGHTS, w0, w1);
}
#endif
#endif
