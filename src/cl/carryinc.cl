// Copyright (C) Mihai Preda

// This file is included with different definitions for iCARRY.  iCARRY is all possible datatypes for CFCarry in carryFused.

/***************************************************************************/
/*  From the FFT data, construct a value to normalize and carry propagate  */
/***************************************************************************/

#if FFT_TYPE == FFT64

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i64 OVERLOAD weightAndCarryOne(T u, T invWeight, iCARRY inCarry, float* maxROE, int sloppy_result_is_acceptable) {

#if !MUL3

  // Convert carry into RNDVAL + carry.
  int2 tmp = as_int2((i64) inCarry); tmp.y += as_int2(RNDVAL).y;
  double RNDVALCarry = as_double(tmp);

  // Apply inverse weight and RNDVAL+carry
  double d = fma(u, invWeight, RNDVALCarry);

  // Optionally calculate roundoff error
  float roundoff = fabs((float) fma(u, invWeight, RNDVALCarry - d));
  *maxROE = max(*maxROE, roundoff);

  // Convert to long (for CARRY32 case we don't need to strip off the RNDVAL bits).
  // The CARRY32 carryStep reads the carry from bits [nBits, nBits+32), and RNDVAL sets bit 51 iff the value is >= 0.  Below 19 bpw
  // that window stays under bit 51.  At 19 bpw a big word's window is [20,52): flipping bit 51 turns it into the sign bit of the
  // value as a 52-bit two's complement integer (the bits above it are never read).
  if (sloppy_result_is_acceptable) return (EXP / NWORDS >= 19) ? as_long(d) ^ ((i64) 1 << 51) : as_long(d);
  else return RNDVALdoubleToLong(d);

#else  // We cannot add in the carry until after the mul by 3

  // Apply inverse weight and RNDVAL
  double d = fma(u, invWeight, RNDVAL);

  // Optionally calculate roundoff error
  float roundoff = fabs((float) fma(u, -invWeight, d - RNDVAL));
  *maxROE = max(*maxROE, roundoff);

  // Convert to long, mul by 3, and add carry
  return RNDVALdoubleToLong(d) * 3 + inCarry;

#endif
}

/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#elif FFT_TYPE == FFT32

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer.  Handle MUL3.
i32 OVERLOAD weightAndCarryOne(F u, F invWeight, iCARRY inCarry, float* maxROE, int sloppy_result_is_acceptable) {

#if !MUL3

  // Convert carry into RNDVAL + carry.
  float RNDVALCarry = as_float(as_int(RNDVAL) + inCarry);                       // GWBUG - just the float arithmetic?  s.b. fast

  // Apply inverse weight and RNDVAL+carry
  float d = fma(u, invWeight, RNDVALCarry);

  // Optionally calculate roundoff error
  float roundoff = fabs(fma(u, invWeight, RNDVALCarry - d));
  *maxROE = max(*maxROE, roundoff);

  // Convert to int
  return RNDVALfloatToInt(d);

#else  // We cannot add in the carry until after the mul by 3

  // Apply inverse weight and RNDVAL
  float d = fma(u, invWeight, RNDVAL);

  // Optionally calculate roundoff error
  float roundoff = fabs(fma(u, -invWeight, d - RNDVAL));
  *maxROE = max(*maxROE, roundoff);

  // Convert to int, mul by 3, and add carry
  return RNDVALfloatToInt(d) * 3 + inCarry;

#endif
}

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#elif FFT_TYPE == FFT31

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i64 OVERLOAD weightAndCarryOne(Z31 u, u32 invWeight, iCARRY inCarry, u32* maxROE) {

  // Apply inverse weight
  u = shr(u, invWeight);

  // Convert input to balanced representation
  i32 value = get_balanced_Z31(u);

  // Optionally calculate roundoff error as proximity to M31/2.
  u32 roundoff = (u32) abs(value);
  *maxROE = max(*maxROE, roundoff);

  // Mul by 3 and add carry
#if MUL3
  return (i64)value * 3 + inCarry;
#endif
  return value + inCarry;
}

/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#elif FFT_TYPE == FFT61

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i64 OVERLOAD weightAndCarryOne(Z61 u, u32 invWeight, iCARRY inCarry, u32* maxROE) {

  // Apply inverse weight
  u = shr(u, invWeight);

  // Convert input to balanced representation
  i64 value = get_balanced_Z61(u);

  // Optionally calculate roundoff error as proximity to M61/2.  28 bits of accuracy should be sufficient.
  u32 roundoff = (u32) abs((i32) hi32(value));
  *maxROE = max(*maxROE, roundoff);

  // Mul by 3 and add carry
#if MUL3
  value *= 3;
#endif
  return value + inCarry;
}

/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP64 & GF(M31^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT6431

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i96 OVERLOAD weightAndCarryOne(T u, Z31 u31, T invWeight, u32 m31_invWeight, bool hasInCarry, iCARRY inCarry, float* maxROE) {

  // Apply inverse weight and get the Z31 data
  u31 = shr(u31, m31_invWeight);
  u32 n31 = u31;                                // May be M31 (zero): n64 below is then one less and n64 * M31 + n31 the same

  // The final result must be n31 mod M31.  Use FP64 data to calculate this value.
  u = fma(u, invWeight, - (double) n31);                               // This should be close to a multiple of M31
  double uInt = fma(u, 4.656612875245796924105750827168e-10, RNDVAL);  // Divide by M31 and round to int
  i64 n64 = RNDVALdoubleToLong(uInt);

  // Optionally calculate roundoff error
  float roundoff = (float) fabs(fma(u, 4.656612875245796924105750827168e-10, RNDVAL - uInt));
  *maxROE = max(*maxROE, roundoff);

  // Compute the value using i96 math
  i64 vhi = n64 >> 33;
  u64 vlo = ((u64)n64 << 31) | n31;
  i96 value = make_i96(vhi, vlo);                   // (n64 << 31) + n31
  value = sub(value, n64);                          // n64 * M31 + n31

  // Mul by 3 and add carry
#if MUL3
  value = add(value, add(value, value));
#endif
  if (hasInCarry) value = add(value, inCarry);
  return value;
}

/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP32 & GF(M31^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT3231

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i64 OVERLOAD weightAndCarryOne(F uF, Z31 u31, F F2_invWeight, u32 m31_invWeight, iCARRY inCarry, float* maxROE) {

  // Apply inverse weight and get the Z31 data
  u31 = shr(u31, m31_invWeight);
  u32 n31 = u31;                                // May be M31 (zero): nF below is then one less and nF * M31 + n31 the same

  // The final result must be n31 mod M31.  Use FP32 data to calculate this value.
  uF = fma(uF, F2_invWeight, - (float) n31);                              // This should be close to a multiple of M31
  float uFint = fma(uF, 4.656612875245796924105750827168e-10f, RNDVAL);   // Divide by M31 and round to int
  i32 nF = RNDVALfloatToInt(uFint);

  i64 v = (((i64) nF << 31) | n31) - nF;         // nF * M31 + n31

  // Optionally calculate roundoff error
  float roundoff = fabs(fma(uF, 4.656612875245796924105750827168e-10f, RNDVAL - uFint));
  *maxROE = max(*maxROE, roundoff);

  // Mul by 3 and add carry
#if MUL3
  v = v * 3;
#endif
  return v + inCarry;
}

/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP32 & GF(M61^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT3261

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i96 OVERLOAD weightAndCarryOne(F uF, Z61 u61, F F2_invWeight, u32 m61_invWeight, bool hasInCarry, iCARRY inCarry, float* maxROE) {

  // Apply inverse weight and get the Z61 data
  u61 = shr(u61, m61_invWeight);
  u64 n61 = get_Z61(u61);

  // The final result mod M61 must be n61.  Use FP32 data to calculate how many multiples of M61 need to be added to n61.
  float n61f = (float)hi32(n61) * -4294967296.0f;                           // Estimate -n61 as a float.
  uF = fma(uF, F2_invWeight, n61f);                                         // This should be close to an integer multiple of M61
  float uFint = fma(uF, 4.3368086899420177360298112034798e-19f, RNDVAL);    // Divide by M61 and round to int
  i32 nF = RNDVALfloatToInt(uFint);

  // Optionally calculate roundoff error
  float roundoff = fabs(fma(uF, 4.3368086899420177360298112034798e-19f, RNDVAL - uFint));
  *maxROE = max(*maxROE, roundoff);

#if WAVEFRONT_R2
#if CARRY_FOLD3261 < 0 || CARRY_FOLD3261 > 1
#error CARRY_FOLD3261 must be in 0..1
#endif
#if CARRY_FOLD3261 && EXP / NWORDS >= 32
  // Valid signed22-bit nF gives |coefficient|<2^82. With >=32-bit words,
  // |carry|<2^54 is invariant, including MUL3 and unsigned sloppy words.
  // Thus combining the carry below stays in signed64. The FP32 estimate,
  // NTT residues and normalization are unchanged.
#if !MUL3
  i64 delta = (i64) nF;
  if (hasInCarry) delta -= inCarry;
  return sub(make_i96(nF >> 3, ((u64) nF << 61) | n61), delta);
#else
  const i32 q = nF * 3;
  i64 tail = (i64) (n61 * 3) - q;
  if (hasInCarry) tail += inCarry;
  return add(make_i96(q >> 3, (u64) q << 61), tail);
#endif
#else
  // Compute the value using i96 math
  i32 vhi = nF >> 3;
  u64 vlo = ((u64)nF << 61) | n61;
  i96 value = make_i96(vhi, vlo);               // (nF << 61) + n61
  value = sub(value, nF);                       // nF * M61 + n61

  // Mul by 3 and add carry
#if MUL3
  value = add(value, add(value, value));
#endif
  if (hasInCarry) value = add(value, inCarry);
  return value;
#endif
#else
  // Compute the value using i96 math
  i32 vhi = nF >> 3;
  u64 vlo = ((u64)nF << 61) | n61;
  i96 value = make_i96(vhi, vlo);               // (nF << 61) + n61
  value = sub(value, nF);                       // nF * M61 + n61

  // Mul by 3 and add carry
#if MUL3
  value = add(value, add(value, value));
#endif
  if (hasInCarry) value = add(value, inCarry);
  return value;
#endif
}

/**************************************************************************/
/*    Similar to above, but for an NTT based on GF(M31^2)*GF(M61^2)       */
/**************************************************************************/

#elif FFT_TYPE == FFT3161

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i96 OVERLOAD weightAndCarryOne(Z31 u31, Z61 u61, u32 m31_invWeight, u32 m61_invWeight, bool hasInCarry, iCARRY inCarry, u32* maxROE) {

  // Apply inverse weights
  u31 = shr(u31, m31_invWeight);
  u61 = shr(u61, m61_invWeight);

  // Use chinese remainder theorem to create a 92-bit result.  Loosely copied from Yves Gallot's mersenne2 program.
  // n31 may be M31, the other representation of zero: the CRT then computes n61 - 1 and n61 * M31 + n31 below is the same.
  u32 n31 = u31;
  u61 += make_u64(hi32(M61), lo32(M61) - n31);   // u61 - u31
  u61 += shl(u61, 31);                           // u61 + (u61 << 31)

  // The resulting value will be n61 * M31 + n31 with n61 the balanced value of u61 (-M61/2 to M61/2), so that a value larger than
  // ~M31*M61/2 is returned as a negative value.
  i64 n61 = balancedModM61(u61);

  // Optionally calculate roundoff error as proximity to M61/2.  28 bits of accuracy should be sufficient.
  u32 roundoff = (u32) abs((i32)hi32(n61));
  *maxROE = max(*maxROE, roundoff);

  // Compute the value using i96 math
  i64 vhi = n61 >> 1;
  u32 vlo = ((u32)n61 << 31) | n31;
  i96 value = make_i96(vhi, vlo);                // (n61 << 31) + n31
  value = sub(value, n61);                       // n61 * M31 + n31

  // Mul by 3 and add carry
#if MUL3
  value = add(value, add(value, value));
#endif
  if (hasInCarry) value = add(value, inCarry);
  return value;
}

/******************************************************************************/
/*  Similar to above, but for a hybrid FFT based on FP32*GF(M31^2)*GF(M61^2)  */
/******************************************************************************/

#elif FFT_TYPE == FFT323161

// Apply inverse weight, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
i128 OVERLOAD weightAndCarryOne(F uF, Z31 u31, Z61 u61, F F2_invWeight, u32 m31_invWeight, u32 m61_invWeight, bool hasInCarry, iCARRY inCarry, float* maxROE) {

  // Apply inverse weights
  u31 = shr(u31, m31_invWeight);
  u61 = shr(u61, m61_invWeight);
#if WAVEFRONT_R2
#if CRT_HYBRID_ORDER < 0 || CRT_HYBRID_ORDER > 2
#error CRT_HYBRID_ORDER must be in 0..2
#endif
#if CRT_HYBRID_ORDER
  // Q^{-1}=-2 mod P, P=M31, Q=M61. r+t*Q has the two NTT residues.
  // Unlike the two-field centered CRT, the FP32 quotient completes a signed
  // 64-bit coefficient q=nF*P+t before any i128 reconstruction.
  const u64 r = get_Z61(u61);
#if H7_CRT
  // In this kernel u31 already represents twice the unweighted residue.
  // Q = 2^61 - 1, P = 2^31 - 1. For 0 <= r < Q, fold 2r at bit 31.
  // The sum fits in 0..2P-1, and the subtractions below wrap in u32.
  const u32 twiceR = (u32) (r >> 30) + (((u32) r << 1) & M31);
#if H7_CRT == 1
  const u32 diff = min(twiceR, twiceR - M31) - u31;
  const i32 t = (i32) min(diff, diff + M31);
#else
  const u32 diff = (twiceR - u31) + (twiceR < u31 ? M31 : 0);
  const i32 t = (i32) min(diff, diff - M31);
#endif
#else
  const Z31 tResidue = shl(sub(make_Z31((i64) r), u31), 1);
#if CRT_HYBRID_ORDER == 1
  const i32 t = (i32) get_Z31(tResidue);
#else
  const i32 t = get_balanced_Z31(tResidue);
#endif
#endif
  const float estimate = (float) t * -2305843009213693952.0f;
  const float remainder = fma(uF, F2_invWeight, estimate);
  const float nearest = fma(remainder, 2.0194839183061857038255724444152e-28f, RNDVAL);
  const i32 nF = RNDVALfloatToInt(nearest);
  const i64 q = (i64) nF * 2147483647LL + t;
#if !MUL3
  // q*Q+r = q*2^61+r-q. r has only61 bits; OR is exact, even for q<0.
  const i128 result = crtPlusCarry(q >> 3, ((u64) q << 61) | r, q, hasInCarry, inCarry);
#else
  const i64 q3 = q * 3;
  i128 result = add(make_i128(q3 >> 3, (u64) q3 << 61), (i64) (r * 3) - q3);
  if (hasInCarry) result = add(result, inCarry);
#endif
  const float roundoff = fabs(fma(remainder, 2.0194839183061857038255724444152e-28f, RNDVAL - nearest));
  *maxROE = max(*maxROE, roundoff);
  return result;
#else
  // Use chinese remainder theorem to create a 92-bit result.  Loosely copied from Yves Gallot's mersenne2 program.
  // n31 may be M31 and n61 a little over M61, other representations of the same values: the CRT and nF below compensate.
  u32 n31 = u31;
  u61 += make_u64(hi32(M61), lo32(M61) - n31);       // u61 - u31
  u61 += shl(u61, 31);                               // u61 + (u61 << 31)
  u64 n61 = modM61(u61);
  // Let's call the 92-bit CRT result n3161.  At this point, n3161 = n61 * M31 + n31.

  // The final result mod M31*M61 must be n3161.  Use FP32 data to calculate how many multiples of M31*M61 need to be added to n3161.
  float n3161f = (float)hi32(n61) * -9223372036854775808.0f;               // Estimate -n3161 as a float.  -n61 << 31 should be close enough.
  uF = fma(uF, F2_invWeight, n3161f);                                      // This should be close to an integer multiple of M31*M61
  float uFint = fma(uF, 2.0194839183061857038255724444152e-28f, RNDVAL);   // Divide by M31*M61 and round to int
  i32 nF = RNDVALfloatToInt(uFint);

  // The final result will be nF * M31*M61 + n3161.  Rearranging to use as few 128-bit and 64-bit ops as possible:
  // = nF * M61 * M31 + n61 * M31 + n31
  // = (nF * M61 + n61) * M31 + n31
  // = ((nF << 61) - nF + n61) * M31 + n31
  // = (((nF << 61) - nF + n61) << 31) - ((nF << 61) - nF + n61) + n31
  // = (nF << 92) + ((n61 - nF) << 31) - (nF << 61) - (n61 - nF) + n31
  // = (nF << 92) - (nF << 61) + ((n61 - nF) << 31) - (n61 - nF) + n31
  // = (((nF << 31) - nF) << 61) + ((n61 - nF) << 31) - (n61 - nF) + n31
  // = (((nF << 32) - nF*2) << 60) + ((n61 - nF) << 31) - (n61 - nF) + n31

  // Since -(nF << 61) = -((nF << 30) << 31), the middle terms can be combined before shifting:
  // = (nF << 92) + ((n61 - nF - (nF << 30)) << 31) - (n61 - nF) + n31

  // Compute x = (n61 - nF) and x2 = x - (nF << 30), which still fits in an i64
  i64 x = (i64)n61 - nF;
  i64 x2 = x - ((i64)nF << 30);
#if !MUL3
  // Put the parts together and add the carry.  The low 31 bits of x2 << 31 are zero, so n31 is or'ed in, and nF << 92 only touches the
  // high 64 bits.
  i128 v = crtPlusCarry((x2 >> 33) + ((i64)nF << 28), (x2 << 31) | n31, x, hasInCarry, inCarry);
#else
  // Mul by 3.  Tripling the parts is cheaper than tripling the i128, and each still fits: 3 * x2 and 3 * (n31 - x) are below 2^63.
  i64 x2_3 = x2 * 3;
  i128 v = add(make_i128((x2_3 >> 33) + ((i64)(nF * 3) << 28), x2_3 << 31), ((i64)n31 - x) * 3);
  if (hasInCarry) v = add(v, inCarry);
#endif

  // Optionally calculate roundoff error
  float roundoff = fabs(fma(uF, 2.0194839183061857038255724444152e-28f, RNDVAL - uFint));
  *maxROE = max(*maxROE, roundoff);

  return v;
#endif
#else
  // Use chinese remainder theorem to create a 92-bit result.  Loosely copied from Yves Gallot's mersenne2 program.
  // n31 may be M31 and n61 a little over M61, other representations of the same values: the CRT and nF below compensate.
  u32 n31 = u31;
  u61 += make_u64(hi32(M61), lo32(M61) - n31);       // u61 - u31
  u61 += shl(u61, 31);                               // u61 + (u61 << 31)
  u64 n61 = modM61(u61);
  // Let's call the 92-bit CRT result n3161.  At this point, n3161 = n61 * M31 + n31.

  // The final result mod M31*M61 must be n3161.  Use FP32 data to calculate how many multiples of M31*M61 need to be added to n3161.
  float n3161f = (float)hi32(n61) * -9223372036854775808.0f;               // Estimate -n3161 as a float.  -n61 << 31 should be close enough.
  uF = fma(uF, F2_invWeight, n3161f);                                      // This should be close to an integer multiple of M31*M61
  float uFint = fma(uF, 2.0194839183061857038255724444152e-28f, RNDVAL);   // Divide by M31*M61 and round to int
  i32 nF = RNDVALfloatToInt(uFint);

  // The final result will be nF * M31*M61 + n3161.  Rearranging to use as few 128-bit and 64-bit ops as possible:
  // = nF * M61 * M31 + n61 * M31 + n31
  // = (nF * M61 + n61) * M31 + n31
  // = ((nF << 61) - nF + n61) * M31 + n31
  // = (((nF << 61) - nF + n61) << 31) - ((nF << 61) - nF + n61) + n31
  // = (nF << 92) + ((n61 - nF) << 31) - (nF << 61) - (n61 - nF) + n31
  // = (nF << 92) - (nF << 61) + ((n61 - nF) << 31) - (n61 - nF) + n31
  // = (((nF << 31) - nF) << 61) + ((n61 - nF) << 31) - (n61 - nF) + n31
  // = (((nF << 32) - nF*2) << 60) + ((n61 - nF) << 31) - (n61 - nF) + n31

  // Since -(nF << 61) = -((nF << 30) << 31), the middle terms can be combined before shifting:
  // = (nF << 92) + ((n61 - nF - (nF << 30)) << 31) - (n61 - nF) + n31

  // Compute x = (n61 - nF) and x2 = x - (nF << 30), which still fits in an i64
  i64 x = (i64)n61 - nF;
  i64 x2 = x - ((i64)nF << 30);
#if !MUL3
  // Put the parts together and add the carry.  The low 31 bits of x2 << 31 are zero, so n31 is or'ed in, and nF << 92 only touches the
  // high 64 bits.
  i128 v = crtPlusCarry((x2 >> 33) + ((i64)nF << 28), (x2 << 31) | n31, x, hasInCarry, inCarry);
#else
  // Mul by 3.  Tripling the parts is cheaper than tripling the i128, and each still fits: 3 * x2 and 3 * (n31 - x) are below 2^63.
  i64 x2_3 = x2 * 3;
  i128 v = add(make_i128((x2_3 >> 33) + ((i64)(nF * 3) << 28), x2_3 << 31), ((i64)n31 - x) * 3);
  if (hasInCarry) v = add(v, inCarry);
#endif

  // Optionally calculate roundoff error
  float roundoff = fabs(fma(uF, 2.0194839183061857038255724444152e-28f, RNDVAL - uFint));
  *maxROE = max(*maxROE, roundoff);

  return v;
#endif
}

#else
error - missing weightAndCarryOne implementation
#endif


#if !ICARRY_I96
Word2 OVERLOAD carryFinal(Word2 u, iCARRY inCarry, bool b1) {
  iCARRY tmpCarry;
#if ZM
  // ZEROMEAN: balance x exactly with a tie direction taken from y's low bit (carryFused's words are never stored, so the
  // representative need not be canonical).  y stays as it is: u.y += tmpCarry (~Bernoulli 1/2) already makes it ~zero-mean.
  u32 h = (u32) (u.y & 1);
  u.x = carryStep(zmSub(u.x + inCarry, h), &tmpCarry, b1) + (Word) h;
#else
  u.x = carryStepSignedSloppy(u.x + inCarry, &tmpCarry, b1);
#endif
  u.y += tmpCarry;
  return u;
}
#else
// A 96-bit carry is a struct, so it is added with add(i96, i64).  The carry out of the first word is small enough for an i64.
// Like the i64 version (whose carryStepSignedSloppy is carryStep) the word is balanced exactly.
Word2 OVERLOAD carryFinal(Word2 u, iCARRY inCarry, bool b1) {
  i64 tmpCarry;
#if ZM
  u32 h = (u32) (u.y & 1);
  u.x = carryStep(zmSub(add(inCarry, (i64) u.x), h), &tmpCarry, b1) + (Word) h;
#else
  u.x = carryStep(add(inCarry, (i64) u.x), &tmpCarry, b1);
#endif
  u.y += tmpCarry;
  return u;
}
#endif

/*******************************************************************************************/
/*  Original FP64 version to start the carry propagation process for a pair of FFT values  */
/*******************************************************************************************/

#if FFT_TYPE == FFT64

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(T2 u, T2 invWeight, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(u.x, invWeight.x, inCarry, maxROE, sizeof(midCarry) == 4);
  Word a = carryStep(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(u.y, invWeight.y, midCarry, maxROE, sizeof(midCarry) == 4);
  Word b = carryStep(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(T2 u, T2 invWeight, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(u.x, invWeight.x, inCarry, maxROE, sizeof(midCarry) == 4);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(u.y, invWeight.y, midCarry, maxROE, sizeof(midCarry) == 4);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#elif FFT_TYPE == FFT32

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(F2 u, F2 invWeight, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax, u32 zmj) {
  iCARRY midCarry;
  u32 zh = zmPair(zmj);   // x and y tie bits (ZEROMEAN)
  i32 tmp1 = weightAndCarryOne(u.x, invWeight.x, inCarry, maxROE, sizeof(midCarry) == 4);
  Word a = CARRYSTEP_ZM(tmp1, &midCarry, b1, zh);
  i32 tmp2 = weightAndCarryOne(u.y, invWeight.y, midCarry, maxROE, sizeof(midCarry) == 4);
  Word b = CARRYSTEP_ZM(tmp2, outCarry, b2, zh >> 1);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(F2 u, F2 invWeight, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i32 tmp1 = weightAndCarryOne(u.x, invWeight.x, inCarry, maxROE, sizeof(midCarry) == 4);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i32 tmp2 = weightAndCarryOne(u.y, invWeight.y, midCarry, maxROE, sizeof(midCarry) == 4);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#elif FFT_TYPE == FFT31

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(GF31 u, u32 invWeight1, u32 invWeight2, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, u32* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(u.x, invWeight1, inCarry, maxROE);
  Word a = carryStep(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(u.y, invWeight2, midCarry, maxROE);
  Word b = carryStep(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(GF31 u, u32 invWeight1, u32 invWeight2, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, u32* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(u.x, invWeight1, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(u.y, invWeight2, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#elif FFT_TYPE == FFT61

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(GF61 u, u32 invWeight1, u32 invWeight2, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, u32* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(u.x, invWeight1, inCarry, maxROE);
  Word a = carryStep(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(u.y, invWeight2, midCarry, maxROE);
  Word b = carryStep(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(GF61 u, u32 invWeight1, u32 invWeight2, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, u32* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(u.x, invWeight1, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(u.y, invWeight2, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP64 & GF(M31^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT6431

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(T2 u, GF31 u31, T invWeight1, T invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                  bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i96 tmp1 = weightAndCarryOne(u.x, u31.x, invWeight1, m31_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStep(tmp1, &midCarry, b1);
  i96 tmp2 = weightAndCarryOne(u.y, u31.y, invWeight2, m31_invWeight2, true, midCarry, maxROE);
  Word b = carryStep(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(T2 u, GF31 u31, T invWeight1, T invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                        bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i96 tmp1 = weightAndCarryOne(u.x, u31.x, invWeight1, m31_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i96 tmp2 = weightAndCarryOne(u.y, u31.y, invWeight2, m31_invWeight2, true, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP32 & GF(M31^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT3231

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(F2 uF, GF31 u31, F invWeight1, F invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                  iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax, u32 zmj) {
  iCARRY midCarry;
  u32 zh = zmPair(zmj);   // x and y tie bits (ZEROMEAN)
  i64 tmp1 = weightAndCarryOne(uF.x, u31.x, invWeight1, m31_invWeight1, inCarry, maxROE);
  Word a = CARRYSTEP_ZM(tmp1, &midCarry, b1, zh);
  i64 tmp2 = weightAndCarryOne(uF.y, u31.y, invWeight2, m31_invWeight2, midCarry, maxROE);
  Word b = CARRYSTEP_ZM(tmp2, outCarry, b2, zh >> 1);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(F2 uF, GF31 u31, F invWeight1, F invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                        iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i64 tmp1 = weightAndCarryOne(uF.x, u31.x, invWeight1, m31_invWeight1, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i64 tmp2 = weightAndCarryOne(uF.y, u31.y, invWeight2, m31_invWeight2, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP32 & GF(M61^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT3261

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(F2 uF, GF61 u61, F invWeight1, F invWeight2, u32 m61_invWeight1, u32 m61_invWeight2,
                                  bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax, u32 zmj) {
  iCARRY midCarry;
  u32 zh = zmPair(zmj);   // x and y tie bits (ZEROMEAN)
  i96 tmp1 = weightAndCarryOne(uF.x, u61.x, invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = CARRYSTEP_ZM(tmp1, &midCarry, b1, zh);
  i96 tmp2 = weightAndCarryOne(uF.y, u61.y, invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = CARRYSTEP_ZM(tmp2, outCarry, b2, zh >> 1);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

#if WAVEFRONT_R2
#if CARRY_FAST2 && !ICARRY_I96 && !MUL3 && !LL && EXP / NWORDS >= 33 && EXP / NWORDS < 60
// As in weightAndCarryOne, V = r + q*(2^61-1). The FP32 rounding,
// canonical residue and diagnostic calculation are bit-identical.
typedef struct {i64 r; i32 q;} Pair3261;
Pair3261 parts3261(F x,Z61 y,F t,u32 k,float* maxROE) {
  const u64 r=get_Z61(shr(y,k));
#if FASTFP_SCALE==32
  const float d=fma(x,t,-(float)hi32(r));
  const float b=fma(d,1.86264514923095703125e-9f,RNDVAL);
  i32 q=RNDVALfloatToInt(b);
  *maxROE=max(*maxROE,fabs(fma(d,1.86264514923095703125e-9f,RNDVAL-b)));
#else
  const float d=fma(x,t,(float)hi32(r)*-4294967296.0f);
  const float b=fma(d,4.3368086899420177360298112034798e-19f,RNDVAL);
  i32 q=RNDVALfloatToInt(b);
  *maxROE=max(*maxROE,fabs(fma(d,4.3368086899420177360298112034798e-19f,RNDVAL-b)));
#endif
  Pair3261 z={(i64)r,q};
  return z;
}
#endif
#endif
// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(F2 uF, GF61 u61, F invWeight1, F invWeight2, u32 m61_invWeight1, u32 m61_invWeight2,
                                        bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
#if WAVEFRONT_R2
#if CARRY_FAST2 && !ICARRY_I96 && !MUL3 && !LL && EXP / NWORDS >= 33 && EXP / NWORDS < 60
  // |q|<2^22 and digit widths >=33 imply |carry|<2^52.
  // Hence the signed low component after carry fits comfortably in i64.
  const Pair3261 v=parts3261(uF.x,u61.x,invWeight1,m61_invWeight1,maxROE);
  const Pair3261 w=parts3261(uF.y,u61.y,invWeight2,m61_invWeight2,maxROE);
  const u32 d=EXP/NWORDS+1,n=bitlen(b1),m=bitlen(b2);
  const i64 lo0=v.r-(i64)v.q+(hasInCarry ? inCarry : 0);
  const i64 a=(i64)ulowFixedBits((u64)lo0,d);
#if CARRY_FAST2 == 2
  const i64 midCarry=(i64)(((u64)v.q<<(61-n))+(u64)((lo0-a)>>n));
#else
  const u64 coarse=((u64)v.q<<(61-d))+(u64)(lo0>>d);
  const i64 midCarry=(i64)(coarse<<(d-n));
#endif
  const i64 lo1=w.r-(i64)w.q+midCarry;
  const i32 whi=lowBits((i32)hi32(lo1),m-32);
  const i64 b=as_long((int2)(lo32(lo1),whi));
#if CARRY_FAST2 == 3
  *outCarry=(i64)(((u64)w.q<<(61-m))+(u64)((lo1-b)>>m));
#else
  const i32 small=((i32)hi32(lo1)-whi)>>(m-32);
  *outCarry=(i64)(((u64)w.q<<(61-m))+(u64)(i64)small);
#endif
#else
  iCARRY midCarry;
  i96 tmp1 = weightAndCarryOne(uF.x, u61.x, invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i96 tmp2 = weightAndCarryOne(uF.y, u61.y, invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
#endif
#else
  iCARRY midCarry;
  i96 tmp1 = weightAndCarryOne(uF.x, u61.x, invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i96 tmp2 = weightAndCarryOne(uF.y, u61.y, invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
#endif
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}


/**************************************************************************/
/*    Similar to above, but for an NTT based on GF(M31^2)*GF(M61^2)       */
/**************************************************************************/

#elif FFT_TYPE == FFT3161

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(GF31 u31, GF61 u61, u32 m31_invWeight1, u32 m31_invWeight2, u32 m61_invWeight1, u32 m61_invWeight2,
                                  bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, u32* maxROE, float* carryMax) {
  iCARRY midCarry;
  i96 tmp1 = weightAndCarryOne(u31.x, u61.x, m31_invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStep(tmp1, &midCarry, b1);
  i96 tmp2 = weightAndCarryOne(u31.y, u61.y, m31_invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = carryStep(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
Word2 OVERLOAD weightAndCarryPairSloppy(GF31 u31, GF61 u61, u32 m31_invWeight1, u32 m31_invWeight2, u32 m61_invWeight1, u32 m61_invWeight2,
                                        bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, u32* maxROE, float* carryMax) {
  iCARRY midCarry;
  i96 tmp1 = weightAndCarryOne(u31.x, u61.x, m31_invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i96 tmp2 = weightAndCarryOne(u31.y, u61.y, m31_invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

/******************************************************************************/
/*  Similar to above, but for a hybrid FFT based on FP32*GF(M31^2)*GF(M61^2)  */
/******************************************************************************/

#elif FFT_TYPE == FFT323161

// Apply inverse weights, add in optional carry, calculate roundoff error, convert to integer. Handle MUL3.
// Then propagate carries through two words.  Generate the output carry.
Word2 OVERLOAD weightAndCarryPair(F2 uF, GF31 u31, GF61 u61, F invWeight1, F invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                  u32 m61_invWeight1, u32 m61_invWeight2, bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax, u32 zmj) {
  iCARRY midCarry;
  u32 zh = zmPair(zmj);   // x and y tie bits (ZEROMEAN)
  i128 tmp1 = weightAndCarryOne(uF.x, u31.x, u61.x, invWeight1, m31_invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = CARRYSTEP_ZM(tmp1, &midCarry, b1, zh);
  i128 tmp2 = weightAndCarryOne(uF.y, u31.y, u61.y, invWeight2, m31_invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = CARRYSTEP_ZM(tmp2, outCarry, b2, zh >> 1);
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

// Like weightAndCarryPair except that a strictly accurate calculation of the first Word and carry is not required.  Second word may also be sloppy.
#if WAVEFRONT_R2
#if H7_CARRY && CRT_HYBRID_ORDER == 1 && !ICARRY_I96 && !MUL3 && !LL && EXP / NWORDS >= 33 && EXP / NWORDS < 60

#if FASTBITS && CUDA_BACKEND && HAS_PTX>=1200 && H7_CARRY>=2 && !ICARRY_I96 && !MUL3 && !LL && EXP/NWORDS>=33 && EXP/NWORDS<60
#define FASTBITS_ON 1
u32 cfFunnel(u32 a,u32 b,u32 k) {
  u32 v;
  __asm("shf.r.wrap.b32 %0,%1,%2,%3;":"=r"(v):"r"(a),"r"(b),"r"(k));
  return v;
}
// x is at most P+7. Replicate the 61-bit string in four registers.
// If x >= 2^61, lo(x) is at most 6. Adding the carry only changes
// bits 0..2 in each copy, including the three bits at the top of d.
// The retained output never uses bit 122.
Z61 cfRotateIn(Z61 x,u32 k) {
  const u32 l=lo32(x),h=hi32(x);
  const u32 a=l+(h>>29),d=h+(l<<29),c=(u32)(x>>3),e=h>>3;
#if FASTBITS&32
  const u32 u=cfFunnel(k>=32?d:a,k>=32?c:d,k);
  const u32 v=cfFunnel(k>=32?c:d,k>=32?e:c,k);
#else
  const u32 t0=cfFunnel(a,d,k),t1=cfFunnel(d,c,k),t2=cfFunnel(c,e,k);
  const u32 u=k>=32?t1:t0,v=k>=32?t2:t1;
#endif
  return make_u64(v&0x1fffffffu,u);
}
Z61 cfRotateOut(i64 x,u32 k) {
  // The arithmetic shift corrects negative digits by minus one.
  const u64 y=((u64)x+(u64)(x>>63))&M61;
  const u32 a=lo32(y),h=hi32(y), d=h+(a<<29),c=(u32)(y>>3),e=h>>3;
  const u32 t0=cfFunnel(a,d,k),t1=cfFunnel(d,c,k),t2=cfFunnel(c,e,k);
  return make_u64((k>=32?t2:t1)&0x1fffffffu,k>=32?t1:t0);
}
Z31 cfReduce31(i64 x) {
  // Work modulo 2^31-1. Add P to the upper limb iff it
  // is negative. The sum stays between 0 and 2P.
  const u32 h=(u32)(x>>31);
  const u32 t=((u32)x&M31)+(h&M31)-(h>>31);
  return min(t,t-M31);
}
#endif
typedef struct {u64 r; i64 q;} H7Parts;
H7Parts h7Parts(F uF,Z31 u31,Z61 u61,F F2_invWeight,u32 k31,u32 k61,float* maxROE) {
  u31=shr(u31,k31);
#if FASTBITS_ON && (FASTBITS&1)
  u61=cfRotateIn(u61,k61);
#elif GF61_ROT & 2
  // The inverse transform may output a slightly redundant residue.
  u61=rot61Weight(get_Z61(u61),k61);
#else
  u61=shr(u61,k61);
#endif
#if H7_CARRY >= 2
  // For u61 in 0..Q+7, any rotate lies in 0..Q+7: the excess
  // rotates to the most significant k bits, with at most 7 left over.
  // V = q Q + r for any representative r. Select a signed t via
  //   (r >> 30) - 2u31 mod P, then add ((2r)&P) - P.
  // Both summands before the subtraction are in 0..P, so |t| <= P.
  // Q^-1 = -2 mod P. q = nF P + t agrees with both residues.
  const u64 r = u61;
#if !H7_CRT
  u31=shl(u31,1);
#endif
  const u32 diff=(u32)(r>>30)-u31;
  const u32 t0=min(diff,diff+M31)+(((u32)r<<1)&M31);
  const i32 t=(i32)(t0-M31);
#else
  const u64 r = get_Z61(u61);
#if H7_CRT
  // In this kernel u31 already represents twice the unweighted residue.
  // Q = 2^61 - 1, P = 2^31 - 1. For 0 <= r < Q, fold 2r at bit 31.
  // The sum fits in 0..2P-1, and the subtractions below wrap in u32.
  const u32 twiceR = (u32) (r >> 30) + (((u32) r << 1) & M31);
#if H7_CRT == 1
  const u32 diff = min(twiceR, twiceR - M31) - u31;
  const i32 t = (i32) min(diff, diff + M31);
#else
  const u32 diff = (twiceR - u31) + (twiceR < u31 ? M31 : 0);
  const i32 t = (i32) min(diff, diff - M31);
#endif
#else
  const Z31 tResidue = shl(sub(make_Z31((i64) r), u31), 1);
#if CRT_HYBRID_ORDER == 1
  const i32 t = (i32) get_Z31(tResidue);
#else
  const i32 t = get_balanced_Z31(tResidue);
#endif
#endif
#endif
#if FASTFP_SCALE==61
  const float estimate = -(float)t;
  const float remainder = fma(uF, F2_invWeight, estimate);
  const float nearest = fma(remainder, 4.656612873077392578125e-10f, RNDVAL);
  const i32 nF = RNDVALfloatToInt(nearest);
#if CUDA_BACKEND && HAS_PTX>=1200 && (FASTFP&4)
  i32 one92;
  __asm("mov.u32 %0,%%nctaid.z;" : "=r"(one92));
  const u32 m92=((u32)one92<<31)-1;
  i64 q;
#if FASTBITS_ON && (FASTBITS&4)
  // t0=t+M31 is unsigned and fits one register.
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(q):"r"(nF-1),"r"(m92),"l"((u64)t0));
#else
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(q):"r"(nF),"r"(m92),"l"((i64)t));
#endif
#else
  const i64 q = (i64) nF * 2147483647LL + t;
#endif
  const float roundoff = fabs(fma(remainder, 4.656612873077392578125e-10f, RNDVAL - nearest));
#else
  const float estimate = (float) t * -2305843009213693952.0f;
  const float remainder = fma(uF, F2_invWeight, estimate);
  const float nearest = fma(remainder, 2.0194839183061857038255724444152e-28f, RNDVAL);
  const i32 nF = RNDVALfloatToInt(nearest);
#if CUDA_BACKEND && HAS_PTX>=1200 && (FASTFP&4)
  i32 one92;
  __asm("mov.u32 %0,%%nctaid.z;" : "=r"(one92));
  const u32 m92=((u32)one92<<31)-1;
  i64 q;
#if FASTBITS_ON && (FASTBITS&4)
  // t0=t+M31 is unsigned and fits one register.
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(q):"r"(nF-1),"r"(m92),"l"((u64)t0));
#else
  __asm("mad.wide.s32 %0,%1,%2,%3;" : "=l"(q):"r"(nF),"r"(m92),"l"((i64)t));
#endif
#else
  const i64 q = (i64) nF * 2147483647LL + t;
#endif
  const float roundoff = fabs(fma(remainder, 2.0194839183061857038255724444152e-28f, RNDVAL - nearest));
#endif
  *maxROE = max(*maxROE, roundoff);
  H7Parts parts={r,q};
  return parts;
}
#endif
Word2 OVERLOAD weightAndCarryPairSloppy(F2 uF, GF31 u31, GF61 u61, F invWeight1, F invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                        u32 m61_invWeight1, u32 m61_invWeight2, bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
#if H7_CARRY && CRT_HYBRID_ORDER == 1 && !ICARRY_I96 && !MUL3 && !LL && EXP / NWORDS >= 33 && EXP / NWORDS < 60
  // V = r + q*(2^61-1). Split an incoming carry c at bit 61:
  // V+c = (q+floor(c/2^61))*2^61 + r-q+(c mod 2^61).
  // The low sum fits i64. Keep the same unbalanced first word as
  // carryStepUnsignedSloppy, and the same balanced second word.
  const H7Parts v=h7Parts(uF.x,u31.x,u61.x,invWeight1,m31_invWeight1,m61_invWeight1,maxROE);
  const H7Parts w=h7Parts(uF.y,u31.y,u61.y,invWeight2,m31_invWeight2,m61_invWeight2,maxROE);
  const u32 n=bitlen(b1), m=bitlen(b2);
  const i64 c0=hasInCarry ? inCarry : 0;
  const i64 lo0=(i64)v.r-v.q+(i64)((u64)c0&M61);
  const i64 hi0=v.q+(c0>>61);
  const i64 a=(i64)ulowFixedBits((u64)lo0,EXP/NWORDS+1);
#if H7_CARRY >= 3
  // The first remainder has a fixed D+1 bits. Split at D+1,
  // then double its quotient exactly when the first word is short.
  const u32 wmax=EXP/NWORDS+1;
  const u64 coarse=((u64)hi0<<(61-wmax))+(u64)(lo0>>wmax);
  const i64 midCarry=(i64)(coarse<<(wmax-n));
#else
  const i64 midCarry=(i64)(((u64)hi0<<(61-n))+(u64)((lo0-a)>>n));
#endif
  const i64 lo1=(i64)w.r-w.q+(i64)((u64)midCarry&M61);
  const i64 hi1=w.q+(midCarry>>61);
  const i32 whi=lowBits((i32)hi32(lo1),m-32);
  const i64 b=as_long((int2)(lo32(lo1),whi));
#if H7_CARRY >= 3
  // The low 32 bits cancel. The signed difference of high limbs
  // fits i32 (|q| < 2^54, r and the masked carry are at most 2^61+6).
#if FASTBITS_ON && (FASTBITS&8)
  // |q| <= 2^52 + 2^31.  The masked carry is in [0,2^61).
  // Including the half word in hi32(lo1) stays inside int32_t.
  const i32 small=((i32)hi32(lo1)+(1<<(m-33)))>>(m-32);
#else
  const i32 small=((i32)hi32(lo1)-whi)>>(m-32);
#endif
  *outCarry=(i64)(((u64)hi1<<(61-m))+(u64)(i64)small);
#else
  *outCarry=(i64)(((u64)hi1<<(61-m))+(u64)((lo1-b)>>m));
#endif
#else
  iCARRY midCarry;
  i128 tmp1 = weightAndCarryOne(uF.x, u31.x, u61.x, invWeight1, m31_invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i128 tmp2 = weightAndCarryOne(uF.y, u31.y, u61.y, invWeight2, m31_invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
#endif
#else
Word2 OVERLOAD weightAndCarryPairSloppy(F2 uF, GF31 u31, GF61 u61, F invWeight1, F invWeight2, u32 m31_invWeight1, u32 m31_invWeight2,
                                        u32 m61_invWeight1, u32 m61_invWeight2, bool hasInCarry, iCARRY inCarry, bool b1, bool b2, iCARRY *outCarry, float* maxROE, float* carryMax) {
  iCARRY midCarry;
  i128 tmp1 = weightAndCarryOne(uF.x, u31.x, u61.x, invWeight1, m31_invWeight1, m61_invWeight1, hasInCarry, inCarry, maxROE);
  Word a = carryStepUnsignedSloppy(tmp1, &midCarry, b1);
  i128 tmp2 = weightAndCarryOne(uF.y, u31.y, u61.y, invWeight2, m31_invWeight2, m61_invWeight2, true, midCarry, maxROE);
  Word b = carryStepSignedSloppy(tmp2, outCarry, b2);
#endif
  *carryMax = max(*carryMax, max(boundCarry(midCarry), boundCarry(*outCarry)));
  return (Word2) (a, b);
}

#else
error - missing weightAndCarryPair implementation
#endif
