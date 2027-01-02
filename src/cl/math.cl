// Copyright (C) Mihai Preda

#pragma once

// Access parts of a 64-bit value

u32 OVERLOAD lo32(u64 x) { return (u32)x; }
u32 OVERLOAD hi32(u64 x) { union { uint2 ui2; u64 ul; } u; u.ul = x; return u.ui2.y; }
u32 OVERLOAD lo32(i64 x) { return (u32)x; }
u32 OVERLOAD hi32(i64 x) { union { uint2 ui2; u64 ul; } u; u.ul = x; return u.ui2.y; }

u64 OVERLOAD make_u64(u32 hi, u32 lo) { union { uint2 ui2; u64 ul; } u; u.ui2.x = lo; u.ui2.y = hi; return u.ul; }
i64 OVERLOAD make_i64(i32 hi, u32 lo) { union { uint2 ui2; u64 ul; } u; u.ui2.x = lo; u.ui2.y = hi; return u.ul; }

// A primitive partial implementation of an i96 integer type
// NOTE: the two-argument constructors use two different conventions, distinguished only by the type of "lo":
//       make_i96(hi, u32 lo) places hi at bit 32 (value = hi * 2^32 + lo)
//       make_i96(hi, u64 lo) places hi at bit 64 (value = hi * 2^64 + lo)
//       Every implementation below must provide both, or a caller passing a u32 "lo" silently
//       widens to the bit-64 form.
#if 1
// An all 32-bit implementation.  The add and subtract routines desperately need to use ASM with add.cc and sub.cc PTX instructions.
// This version might be best on AMD and Intel if we can generate add-with-carry instructions.
typedef struct { i32 hi32; u32 mid32; u32 lo32; } i96;
i96 OVERLOAD make_i96(i64 v) { i96 val; val.lo32 = lo32(v); val.mid32 = hi32(v); val.hi32 = (i32)val.mid32 >> 31; return val; }
i96 OVERLOAD make_i96(i32 v) { i96 val; val.lo32 = v; val.mid32 = val.hi32 = (i32)val.lo32 >> 31; return val; }
i96 OVERLOAD make_i96(i64 hi, u32 lo) { i96 val; val.hi32 = hi32(hi); val.mid32 = lo32(hi); val.lo32 = lo; return val; }
i96 OVERLOAD make_i96(i64 hi, u64 lo) { i96 val; val.hi32 = hi; val.mid32 = hi32(lo); val.lo32 = lo32(lo); return val; }
i96 OVERLOAD make_i96(i32 hi, u64 lo) { i96 val; val.hi32 = hi; val.mid32 = hi32(lo); val.lo32 = lo32(lo); return val; }
u32 i96_hi32(i96 val) { return val.hi32; }
u32 i96_mid32(i96 val) { return val.mid32; }
u32 i96_lo32(i96 val) { return val.lo32; }
u64 i96_lo64(i96 val) { return as_ulong((uint2)(val.lo32, val.mid32)); }
u64 i96_hi64(i96 val) { return as_ulong((uint2)(val.mid32, val.hi32)); }
i96 OVERLOAD add(i96 a, i96 b) {
  i96 val;
#if HAS_PTX >= 200        // Carry instructions requires sm_20 support or higher
  __asm("add.cc.u32  %0, %3, %6;\n\t"
        "addc.cc.u32 %1, %4, %7;\n\t"
        "addc.u32    %2, %5, %8;"
        : "=r"(val.lo32), "=r"(val.mid32), "=r"(val.hi32)
        : "r"(a.lo32), "r"(a.mid32), "r"(a.hi32), "r"(b.lo32), "r"(b.mid32), "r"(b.hi32));
#else
  u64 alo64 = as_ulong((uint2)(a.lo32, a.mid32)); u64 blo64 = as_ulong((uint2)(b.lo32, b.mid32)); u64 lo64 = alo64 + blo64;
  val.lo32 = lo32(lo64); val.mid32 = hi32(lo64); val.hi32 = a.hi32 + b.hi32 + (lo64 < alo64);
#endif
  return val;
}
i96 OVERLOAD add(i96 a, i64 b) { return add(a, make_i96(b)); }
i96 OVERLOAD sub(i96 a, i96 b) {
  i96 val;
#if HAS_PTX >= 200        // Carry instructions requires sm_20 support or higher
  __asm("sub.cc.u32  %0, %3, %6;\n\t"
        "subc.cc.u32 %1, %4, %7;\n\t"
        "subc.u32    %2, %5, %8;"
        : "=r"(val.lo32), "=r"(val.mid32), "=r"(val.hi32)
        : "r"(a.lo32), "r"(a.mid32), "r"(a.hi32), "r"(b.lo32), "r"(b.mid32), "r"(b.hi32));
#else
  u64 alo64 = as_ulong((uint2)(a.lo32, a.mid32)); u64 blo64 = as_ulong((uint2)(b.lo32, b.mid32)); u64 lo64 = alo64 - blo64;
  val.lo32 = lo32(lo64); val.mid32 = hi32(lo64); val.hi32 = a.hi32 - b.hi32 - (lo64 > alo64);
#endif
  return val;
}
i96 OVERLOAD sub(i96 a, i64 b) { return sub(a, make_i96(b)); }
i96 OVERLOAD sub(i96 a, i32 b) { return sub(a, make_i96(b)); }
#elif defined(__SIZEOF_INT128__)
// An i128 implementation.  This might use more GPU registers.  nVidia likes this version.
typedef struct { __int128 x; } i96;
i96 OVERLOAD make_i96(i64 v) { i96 val; val.x = v; return val; }
i96 OVERLOAD make_i96(i32 v) { i96 val; val.x = v; return val; }
i96 OVERLOAD make_i96(i64 hi, u32 lo) { i96 val; val.x = ((__int128)hi << 32) + lo; return val; }
i96 OVERLOAD make_i96(i64 hi, u64 lo) { i96 val; val.x = ((unsigned __int128)hi << 64) + lo; return val; }
i96 OVERLOAD make_i96(i32 hi, u64 lo) { return make_i96((i64)hi, lo); }
u32 i96_hi32(i96 val) { return (unsigned __int128)val.x >> 64; }
u32 i96_mid32(i96 val) { return hi32((u64)val.x); }
u32 i96_lo32(i96 val) { return val.x; }
u64 i96_lo64(i96 val) { return val.x; }
u64 i96_hi64(i96 val) { return (unsigned __int128)val.x >> 32; }
i96 OVERLOAD add(i96 a, i96 b) { i96 val; val.x = a.x + b.x; return val; }
i96 OVERLOAD add(i96 a, i64 b) { return add(a, make_i96(b)); }
i96 OVERLOAD sub(i96 a, i96 b) { i96 val; val.x = a.x - b.x; return val; }
i96 OVERLOAD sub(i96 a, i64 b) { return sub(a, make_i96(b)); }
i96 OVERLOAD sub(i96 a, i32 b) { return sub(a, make_i96(b)); }
#elif 1
// A u64 lo32, u32 hi32 implementation.  This too would benefit from add with carry instructions.
// On nVidia, the clang optimizer kept the hi32 value as 64-bits!
typedef struct { u64 lo64; u32 hi32; } i96;
i96 OVERLOAD make_i96(i64 v) { i96 val; val.hi32 = v >> 63, val.lo64 = v; return val; }
i96 OVERLOAD make_i96(i32 v) { return make_i96((i64)v); }
i96 OVERLOAD make_i96(i64 hi, u32 lo) { i96 val; val.hi32 = (u64)hi >> 32, val.lo64 = ((u64)hi << 32) | lo; return val; }
i96 OVERLOAD make_i96(i64 hi, u64 lo) { i96 val; val.hi32 = hi, val.lo64 = lo; return val; }
i96 OVERLOAD make_i96(i32 hi, u64 lo) { i96 val; val.hi32 = hi, val.lo64 = lo; return val; }
u32 i96_hi32(i96 val) { return val.hi32; }
u32 i96_mid32(i96 val) { return hi32(val.lo64); }
u32 i96_lo32(i96 val) { return val.lo64; }
u64 i96_lo64(i96 val) { return val.lo64; }
u64 i96_hi64(i96 val) { return make_u64(val.hi32, i96_mid32(val)); }
i96 OVERLOAD add(i96 a, i96 b) { i96 val; val.lo64 = a.lo64 + b.lo64; val.hi32 = a.hi32 + b.hi32 + (val.lo64 < a.lo64); return val; }
i96 OVERLOAD add(i96 a, i64 b) { return add(a, make_i96(b)); }
i96 OVERLOAD sub(i96 a, i96 b) { i96 val; val.lo64 = a.lo64 - b.lo64; val.hi32 = a.hi32 - b.hi32 - (val.lo64 > a.lo64); return val; }
i96 OVERLOAD sub(i96 a, i64 b) { return sub(a, make_i96(b)); }
i96 OVERLOAD sub(i96 a, i32 b) { return sub(a, make_i96(b)); }
#endif

// A primitive partial implementation of an i128 and u128 integer type
#if defined(__SIZEOF_INT128__) && !NO_INT128
typedef struct { __int128 x; } i128;
typedef struct { unsigned __int128 x; } u128;
i128 OVERLOAD make_i128(i64 hi, u64 lo) { i128 val; val.x = ((__int128)hi << 64) | lo; return val; }
i128 OVERLOAD make_i128(u64 hi, u64 lo) { i128 val; val.x = ((__int128)hi << 64) | lo; return val; }
u64 i128_lo64(i128 val) { return val.x; }
u64 i128_hi64(i128 val) { return val.x >> 64; }
u64 i128_shrlo64(i128 val, u32 bits) { return val.x >> bits; }
i96 i128_shr96(i128 val, u32 bits) { __int128 v = val.x >> bits; return make_i96((i32) (v >> 64), (u64) v); }
i128 OVERLOAD i128_masklo64(i128 a, u64 m) { i128 val; val.x = a.x & (((__int128)0xFFFFFFFFFFFFFFFFu << 64) | m); return val; }
i128 OVERLOAD add(i128 a, i128 b) { i128 val; val.x = a.x + b.x; return val; }
i128 OVERLOAD add(i128 a, u64 b) { i128 val; val.x = a.x + (__int128)b; return val; }
i128 OVERLOAD add(i128 a, i64 b) { i128 val; val.x = a.x + (__int128)b; return val; }
i128 OVERLOAD sub(i128 a, u64 b) { i128 val; val.x = a.x - (__int128)b; return val; }
i128 OVERLOAD sub(i128 a, i64 b) { i128 val; val.x = a.x - (__int128)b; return val; }
u128 OVERLOAD make_u128(u64 hi, u64 lo) { u128 val; val.x = ((unsigned __int128)hi << 64) | lo; return val; }
u64 u128_lo64(u128 val) { return val.x; }
u64 u128_hi64(u128 val) { return val.x >> 64; }
u64 u128_shrlo64(u128 val, u32 bits) { return val.x >> bits; }
u128 OVERLOAD add(u128 a, u128 b) { u128 val; val.x = a.x + b.x; return val; }
#else           // UNTESTED!
typedef struct { i64 hi64; u64 lo64; } i128;
typedef struct { u64 hi64; u64 lo64; } u128;
i128 OVERLOAD make_i128(i64 hi, u64 lo) { i128 val; val.hi64 = hi; val.lo64 = lo; return val; }
i128 OVERLOAD make_i128(u64 hi, u64 lo) { i128 val; val.hi64 = hi; val.lo64 = lo; return val; }
u64 i128_lo64(i128 val) { return val.lo64; }
u64 i128_hi64(i128 val) { return val.hi64; }
u64 i128_shrlo64(i128 val, u32 bits) { return (val.hi64 << (64 - bits)) | (val.lo64 >> bits); }
i96 i128_shr96(i128 val, u32 bits) { return make_i96((i32) (val.hi64 >> bits), i128_shrlo64(val, bits)); }
i128 OVERLOAD i128_masklo64(i128 a, u64 m) { i128 val; val.lo64 = a.lo64 & m; val.hi64 = a.hi64; return val; }
i128 OVERLOAD add(i128 a, i128 b) { i128 val; val.lo64 = a.lo64 + b.lo64; val.hi64 = a.hi64 + b.hi64 + (val.lo64 < a.lo64); return val; }
i128 OVERLOAD add(i128 a, u64 b) { i128 val; val.lo64 = a.lo64 + b; val.hi64 = a.hi64 + (val.lo64 < a.lo64); return val; }
i128 OVERLOAD add(i128 a, i64 b) { i128 val; val.lo64 = a.lo64 + b; val.hi64 = a.hi64 + (b >> 63) + (val.lo64 < a.lo64); return val; }
i128 OVERLOAD sub(i128 a, u64 b) { i128 val; val.lo64 = a.lo64 - b; val.hi64 = a.hi64 - (val.lo64 > a.lo64); return val; }
i128 OVERLOAD sub(i128 a, i64 b) { i128 val; val.lo64 = a.lo64 - (u64)b; val.hi64 = a.hi64 - (b >> 63) - (val.lo64 > a.lo64); return val; }
u128 OVERLOAD make_u128(u64 hi, u64 lo) { u128 val; val.hi64 = hi; val.lo64 = lo; return val; }
u64 u128_lo64(u128 val) { return val.lo64; }
u64 u128_hi64(u128 val) { return val.hi64; }
u64 u128_shrlo64(u128 val, u32 bits) { return (val.hi64 << (64 - bits)) | (val.lo64 >> bits); }
u128 OVERLOAD add(u128 a, u128 b) { u128 val; val.lo64 = a.lo64 + b.lo64; val.hi64 = a.hi64 + b.hi64 + (val.lo64 < a.lo64); return val; }
#endif

// Widen an i96 to i128 (used for 96-bit carries)
i128 OVERLOAD make_i128(i96 v) { return make_i128((i64) (i32) i96_hi32(v), i96_lo64(v)); }
i128 OVERLOAD add(i128 a, i96 b) { return add(a, make_i128(b)); }

// Select based on sign of first argument.  This generates less PTX code, but is no faster on 5xxx GPUs
i32 select32(i32 a, i32 b, i32 c) {
#if HAS_PTX >= 100        // slct instruction requires sm_10 support or higher
  i32 res;
  __asm("slct.s32.s32 %0, %2, %3, %1;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
  return res;
#else
  return a >= 0 ? b : c;
#endif
}

// Optionally add a constant value if first arg is negative.
i32 OVERLOAD optional_add(i32 a, const i32 b) {
#if HAS_PTX >= 100        // setp/add instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.lt.s32 %%p, %0, 0;\n\t"    // a < 0
        " @%%p add.s32 %0, %0, %1;}"      // if (a < 0) a = a + b
        : "+r"(a) : "n"(b));
#else
  if (a < 0) a = a + b;
#endif
  return a;
}

// Optionally subtract a constant value if first arg is negative.
i32 OVERLOAD optional_sub(i32 a, const i32 b) {
#if HAS_PTX >= 100        // setp/sub instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.lt.s32 %%p, %0, 0;\n\t"    // a < 0
        " @%%p sub.s32 %0, %0, %1;}"      // if (a < 0) a = a - b
        : "+r"(a) : "n"(b));
#else
  if (a < 0) a = a - b;
#endif
  return a;
}

// Optionally subtract a constant value if first arg is greater than value.
i32 OVERLOAD optional_mod(i32 a, const i32 b) {
#if HAS_PTX >= 100        // setp/sub instruction requires sm_10 support or higher  // Not faster on 5xxx GPUs (too small a gain to measure??)
  __asm("{.reg .pred %%p;\n\t"
        " setp.ge.s32 %%p, %0, %1;\n\t"   // a > b
        " @%%p sub.s32 %0, %0, %1;}"      // if (a > b) a = a - b
        : "+r"(a) : "n"(b));
#else
  if (a >= b) a = a - b;
#endif
  return a;
}

#define M61 ((((Z61) 1) << 61) - 1)

// Optionally add a constant value if first arg is negative.
i64 OVERLOAD optional_addM61(i64 a) {
#if HAS_PTX >= 100        // setp/add instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.lt.s64 %%p, %0, 0;\n\t"                  // a < 0
        " @%%p add.s64 %0, %0, 2305843009213693951;}"   // if (a < 0) a = a + M61
        : "+l"(a));
#else
  if (a < 0) a = a + M61;
#endif
  return a;
}

// Optionally add a constant value if first arg is negative.
i64 OVERLOAD optional_add(i64 a, const i64 b) {
#if HAS_PTX >= 100        // setp/add instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.lt.s64 %%p, %0, 0;\n\t"    // a < 0
        " @%%p add.s64 %0, %0, %1;}"      // if (a < 0) a = a + b
        : "+l"(a) : "l"(b));              // It would be nice if there was an asm constraint to indicate a 64-bit constant
#else
  if (a < 0) a = a + b;
#endif
  return a;
}

// Optionally subtract constant c from a if a >= b.
u64 OVERLOAD optional_sub(u64 a, const u64 b, const u64 c) {
#if HAS_PTX >= 100        // setp/sub instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.ge.u64 %%p, %0, %1;\n\t"   // a >= b
        " @%%p sub.u64 %0, %0, %2;}"      // if (a >= b) a = a - c
        : "+l"(a) : "l"(b), "l"(c));      // It would be nice if there was an asm constraint to indicate a 64-bit constant
#else
  if (a >= b) a = a - c;
#endif
  return a;
}
i64 OVERLOAD optional_sub(i64 a, const i64 b, const i64 c) {
#if HAS_PTX >= 100        // setp/sub instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.ge.s64 %%p, %0, %1;\n\t"   // a >= b
        " @%%p sub.s64 %0, %0, %2;}"      // if (a >= b) a = a - c
        : "+l"(a) : "l"(b), "l"(c));      // It would be nice if there was an asm constraint to indicate a 64-bit constant
#else
  if (a >= b) a = a - c;
#endif
  return a;
}

// Optionally subtract constant c from a if hi32(a) >= b.
u64 OVERLOAD optional_sub(u64 a, const u32 b, const u64 c) {
#if HAS_PTX >= 100        // setp/sub instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.ge.u32 %%p, %1, %2;\n\t"   // hi32(a) >= b
        " @%%p sub.u64 %0, %0, %3;}"      // if (hi32(a) >= b) a = a - c
        : "+l"(a) : "r"((u32)hi32(a)), "n"(b), "l"(c));
#else
  if ((u32)hi32(a) >= b) a = a - c;
#endif
  return a;
}
i64 OVERLOAD optional_sub(i64 a, const i32 b, const i64 c) {
#if HAS_PTX >= 100        // setp/sub instruction requires sm_10 support or higher
  __asm("{.reg .pred %%p;\n\t"
        " setp.ge.s32 %%p, %1, %2;\n\t"   // hi32(a) >= b
        " @%%p sub.s64 %0, %0, %3;}"      // if (hi32(a) >= b) a = a - c
        : "+l"(a) : "r"((i32)hi32(a)), "n"(b), "l"(c));
#else
  if ((i32)hi32(a) >= b) a = a - c;
#endif
  return a;
}

// Multiply and add primitives

u64 OVERLOAD mul3264(u32 a, u64 b) {            // 3 32-bit multiplies (instead of 4 for a u32 * u64 multiply)
  u32 blo = lo32(b);
  u32 bhi = hi32(b);
  return make_u64(mul_hi(a, blo) + a * bhi, a * blo);
}

u64 OVERLOAD mad32(u32 a, u32 b, u32 c) {
#if HAS_PTX >= 200        // mad instruction requires sm_20 support or higher           // Same speed on TitanV, any gain may be too small to measure
  u32 reslo, reshi;
  __asm("mad.lo.cc.u32 %0, %2, %3, %4;\n\t"
        "madc.hi.u32   %1, %2, %3, 0;" : "=r"(reslo), "=r"(reshi) : "r"(a), "r"(b), "r"(c));
  return as_ulong((uint2)(reslo, reshi));
#else
  return (u64)a * (u64)b + c;
#endif
}

u64 OVERLOAD mad32(u32 a, u32 b, u64 c) {
#if HAS_PTX >= 200        // mad instruction requires sm_20 support or higher          // Same speed on TitanV, any gain may be too small to measure
  u32 reslo, reshi;
  __asm("mad.lo.cc.u32 %0, %2, %3, %4;\n\t"
        "madc.hi.u32   %1, %2, %3, %5;" : "=r"(reslo), "=r"(reshi) : "r"(a), "r"(b), "r"(lo32(c)), "r"(hi32(c)));
  return as_ulong((uint2)(reslo, reshi));
#else
  return (u64)a * (u64)b + c;
#endif
}

// Multiply to u64s creating a u128.  This inline mysteriously speeds up PRPLL by 2%.  Verified on RTX 3xxx through RTX 5xxx GPUs, both CUDA 12 and CUDA 13.
// The generated PTX code is nearly identical with DISABLE_MUL64.  It must somehow trigger different/weird PTXAS optimization decisions.
// Future CUDA releases may make this inline unnecessary.
u128 OVERLOAD mul64(u64 a, u64 b) {
#if !DISABLE_MUL64 && HAS_PTX >= 100            // mul instruction requires sm_10 support or higher
  u64 reslo, reshi;
  __asm("mul.lo.u64    %0, %2, %3;\n\t"
        "mul.hi.u64    %1, %2, %3;" : "=l"(reslo), "=l"(reshi) : "l"(a), "l"(b));
  return make_u128(reshi, reslo);
#elif ENABLE_ALT_MUL64 && HAS_PTX >= 200        // mad instruction requires sm_20 support or higher.  This is slower than the above.
  uint2 a2 = as_uint2(a);
  uint2 b2 = as_uint2(b);
  uint2 rlo2, rhi2;
  __asm("mul.lo.u32     %0, %4, %6;\n\t"
        "mul.hi.u32     %1, %4, %6;\n\t"
        "mul.lo.u32     %2, %5, %7;\n\t"
        "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
        "madc.hi.u32    %3, %5, %7, 0;\n\t"
        "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
        "madc.hi.cc.u32 %2, %4, %7, %2;\n\t"
        "addc.u32       %3, %3, 0;"
        : "=r"(rlo2.x), "=r"(rlo2.y), "=r"(rhi2.x), "=r"(rhi2.y)
        : "r"(a2.x), "r"(a2.y), "r"(b2.x), "r"(b2.y));
  return make_u128((u64)as_ulong(rhi2), (u64)as_ulong(rlo2));
#else    // Four u32*u32 partial products, one v_mad_u64_u32 each on AMD; mul_hi(a, b) + a * b formed the cross terms twice
  u32 al = (u32) a, ah = (u32) (a >> 32), bl = (u32) b, bh = (u32) (b >> 32);
  u64 ll = (u64) al * bl;
  u64 lh = (u64) al * bh + (ll >> 32);
  u64 hl = (u64) ah * bl + (u32) lh;
  u64 hh = (u64) ah * bh + (lh >> 32) + (hl >> 32);
  return make_u128(hh, (hl << 32) | (u32) ll);
#endif
}

// mul64 when a + b < 2^64 (as integers).  The middle sum ah * bl + al * bh + hi32(al * bl) is then below a + b, so it fits in 64 bits and
// is built in one 64-bit accumulator through v_mad_u64_u32's addend.  ROCm emits 4 mads, 1 move and one 64-bit add (it adds hi32(al * bl)
// last) instead of 4 mads, 3 moves and a 64-bit add.
u128 OVERLOAD mul64s(u64 a, u64 b) {
#if HAS_PTX
  return mul64(a, b);
#else
  u32 al = (u32) a, ah = (u32) (a >> 32), bl = (u32) b, bh = (u32) (b >> 32);
  u64 ll = (u64) al * bl;
  u64 mid = (u64) ah * bl + ((u64) al * bh + (ll >> 32));
  u64 hh = (u64) ah * bh + (mid >> 32);
  return make_u128(hh, (mid << 32) | (u32) ll);
#endif
}

u128 OVERLOAD mad64(u64 a, u64 b, u64 c) {
#if ENABLE_MAD64 && HAS_PTX >= 200        // mad instruction requires sm_20 support or higher    // Slower on TitanV and mobile 4070, don't understand why
  u64 reslo, reshi;
  __asm("mad.lo.cc.u64 %0, %2, %3, %4;\n\t"
        "madc.hi.u64   %1, %2, %3, 0;" : "=l"(reslo), "=l"(reshi) : "l"(a), "l"(b), "l"(c));
  return make_u128(reshi, reslo);
#elif HAS_PTX >= 200        // mad instruction requires sm_20 support or higher       // Faster on TitanV.  No difference on mobile 4070.  Much cleaner PTX code generated.
  uint2 a2 = as_uint2(a);
  uint2 b2 = as_uint2(b);
  uint2 c2 = as_uint2(c);
  uint2 rlo2, rhi2;
  __asm("mad.lo.cc.u32  %0, %4, %6, %8;\n\t"
        "madc.hi.cc.u32 %1, %4, %6, %9;\n\t"
        "madc.lo.cc.u32 %2, %5, %7, 0;\n\t"
        "madc.hi.u32    %3, %5, %7, 0;\n\t"
        "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
        "addc.u32       %3, %3, 0;\n\t"
        "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
        "madc.hi.cc.u32 %2, %4, %7, %2;\n\t"
        "addc.u32       %3, %3, 0;"
        : "=r"(rlo2.x), "=r"(rlo2.y), "=r"(rhi2.x), "=r"(rhi2.y)
        : "r"(a2.x), "r"(a2.y), "r"(b2.x), "r"(b2.y), "r"(c2.x), "r"(c2.y));
  return make_u128((u64)as_ulong(rhi2), (u64)as_ulong(rlo2));
#elif METAL_BACKEND
  u32 al = (u32) a, ah = (u32) (a >> 32), bl = (u32) b, bh = (u32) (b >> 32);
  u64 ll = (u64) al * bl + (u32) c;
  u64 lh = (u64) al * bh + ((ll >> 32) + (u32) (c >> 32));
  u64 hl = (u64) ah * bl + (u32) lh;
  u64 hh = (u64) ah * bh + ((lh >> 32) + (hl >> 32));
  return make_u128(hh, (hl << 32) | (u32) ll);
#else
  return add(mul64(a, b), make_u128(0, c));
#endif
}

u128 OVERLOAD mad64(u64 a, u64 b, u128 c) {
#if ENABLE_MAD64 && HAS_PTX >= 200        // mad instruction requires sm_20 support or higher  // Slower on TitanV and mobile 4070, don't understand why
  u64 reslo, reshi;
  __asm("mad.lo.cc.u64 %0, %2, %3, %4;\n\t"
        "madc.hi.u64   %1, %2, %3, %5;" : "=l"(reslo), "=l"(reshi) : "l"(a), "l"(b), "l"(u128_lo64(c)), "l"(u128_hi64(c)));
  return make_u128(reshi, reslo);
#elif HAS_PTX >= 200        // mad instruction requires sm_20 support or higher     // Faster on TitanV.  No difference on mobile 4070.  Much cleaner PTX code generated.
  uint2 a2 = as_uint2(a);
  uint2 b2 = as_uint2(b);
  uint2 clo2 = as_uint2(u128_lo64(c));
  uint2 chi2 = as_uint2(u128_hi64(c));
  uint2 rlo2, rhi2;
  __asm("mad.lo.cc.u32  %0, %4, %6, %8;\n\t"
        "madc.hi.cc.u32 %1, %4, %6, %9;\n\t"
        "madc.lo.cc.u32 %2, %5, %7, %10;\n\t"
        "madc.hi.u32    %3, %5, %7, %11;\n\t"
        "mad.lo.cc.u32  %1, %5, %6, %1;\n\t"
        "madc.hi.cc.u32 %2, %5, %6, %2;\n\t"
        "addc.u32       %3, %3, 0;\n\t"
        "mad.lo.cc.u32  %1, %4, %7, %1;\n\t"
        "madc.hi.cc.u32 %2, %4, %7, %2;\n\t"
        "addc.u32       %3, %3, 0;"
        : "=r"(rlo2.x), "=r"(rlo2.y), "=r"(rhi2.x), "=r"(rhi2.y)
        : "r"(a2.x), "r"(a2.y), "r"(b2.x), "r"(b2.y), "r"(clo2.x), "r"(clo2.y), "r"(chi2.x), "r"(chi2.y));
  return make_u128((u64)as_ulong(rhi2), (u64)as_ulong(rlo2));
#elif METAL_BACKEND
  // No 64-bit compares:  each product has room for two more u32s, so c goes in with the partial products
  u32 al = (u32) a, ah = (u32) (a >> 32), bl = (u32) b, bh = (u32) (b >> 32);
  u64 ll = (u64) al * bl + (u32) u128_lo64(c);
  u64 lh = (u64) al * bh + ((ll >> 32) + (u32) (u128_lo64(c) >> 32));
  u64 hl = (u64) ah * bl + (u32) lh;
  u64 hh = (u64) ah * bh + ((lh >> 32) + (hl >> 32)) + u128_hi64(c);
  return make_u128(hh, (hl << 32) | (u32) ll);
#else
  return add(mul64(a, b), c);
#endif
}

// mad64 when a + b < 2^64, see mul64s
u128 OVERLOAD mad64s(u64 a, u64 b, u64 c) {
#if HAS_PTX
  return mad64(a, b, c);
#elif METAL_BACKEND
  u32 al = (u32) a, ah = (u32) (a >> 32), bl = (u32) b, bh = (u32) (b >> 32);
  u64 ll = (u64) al * bl + (u32) c;
  u64 mid = (u64) ah * bl + ((u64) al * bh + ((ll >> 32) + (u32) (c >> 32)));
  u64 hh = (u64) ah * bh + (mid >> 32);
  return make_u128(hh, (mid << 32) | (u32) ll);
#else
  return add(mul64s(a, b), make_u128(0, c));
#endif
}
u128 OVERLOAD mad64s(u64 a, u64 b, u128 c) {
#if HAS_PTX
  return mad64(a, b, c);
#elif METAL_BACKEND
  u32 al = (u32) a, ah = (u32) (a >> 32), bl = (u32) b, bh = (u32) (b >> 32);
  u64 ll = (u64) al * bl + (u32) u128_lo64(c);
  u64 mid = (u64) ah * bl + ((u64) al * bh + ((ll >> 32) + (u32) (u128_lo64(c) >> 32)));
  u64 hh = (u64) ah * bh + (mid >> 32) + u128_hi64(c);
  return make_u128(hh, (mid << 32) | (u32) ll);
#else
  return add(mul64s(a, b), c);
#endif
}

// The X2 family of macros and SWAP are #defines because OpenCL does not allow pass by reference.
// With NTT support added, we need to turn these macros into overloaded routines.
#define X2(a, b)              X2_internal(&(a), &(b))                 // a = a + b, b = a - b
#define X2t4(a, b)            X2t4_internal(&(a), &(b))               // X2(a, mul_t4(b))
#define X2t4_mul_t4(a, b)     X2t4_mul_t4_internal(&(a), &(b))        // X2(a, mul_t4(b)), b = mul_t4(b)
#define X2conjb(a, b)         X2conjb_internal(&(a), &(b))            // X2(a, conjugate(b))
#define X2_mul_t4(a, b)       X2_mul_t4_internal(&(a), &(b))          // X2(a, b), b = mul_t4(b)
#define X2_mul_t8(a, b)       X2_mul_t8_internal(&(a), &(b))          // X2(a, b), b = mul_t8(b)
#define X2_mul_3t8(a, b)      X2_mul_3t8_internal(&(a), &(b))         // X2(a, b), b = mul_3t8(b)
#define X2_conjb(a, b)        X2_conjb_internal(&(a), &(b))           // X2(a, b), b = conjugate(b)
// Macros for GF31 only.  They leave results unnormalized ("quick signed"), see add_qs.
#define X2_qs(a, b)           X2_qs_internal(&(a), &(b))              // X2(a, b), both quick signed
#define X2_bqs(a, b)          X2_bqs_internal(&(a), &(b))             // X2(a, b), only b quick signed
#define X2conjb_qs(a, b)      X2conjb_qs_internal(&(a), &(b))         // X2conjb(a, b), both quick signed
#define X2t4_qs(a, b)         X2t4_qs_internal(&(a), &(b))            // X2t4(a, b), both quick signed
#define SWAP(a, b)            SWAP_internal(&(a), &(b))               // a = b, b = a
#define SWAP_XY(a)            U2((a).y, (a).x)                        // Swap real and imaginary components of a
// Macros for FP64 and FP32 only.  They allow some optimizations using FMA.  NOTE: "ad" stands for "apply delayed" mul (see partial_cmul).
#define X2ad(a, b, d)         X2ad_internal(&(a), &(b), d)            // b = d * b, X2(a, b)
#define X2t4ad(a, b, d)       X2t4ad_internal(&(a), &(b), d)          // b = mul_t4(b), b = d * b, X2(a, b)
#define X2ad_mul_t4(a, b, d)  X2ad_mul_t4_internal(&(a), &(b), d)     // b = d * b, X2(a, b), b = mul_t4(b)

// shufl_and_fft2's radix-2 step: lanes lowMe < halfWG add, the others subtract.  halfWG (WG / 2) is a multiple of the wavefront size
// whenever shufl_and_fft2 is used (1K and 2K with RADIX 8), so the choice is the same for every lane of a wave.  On AMD, reading
// lowMe from the first lane tells the compiler so: the floating point types then do fma(b, +-1, a) with the sign in a scalar
// register, which is exact and so bit-identical to the add or sub.  Compared with the plain if/else, that removes an exec-mask
// branch per element (RDNA) or computing both results plus v_cndmask (GCN).  The integer types do the same with an xor mask (see their addsubq).
bool lowHalf(u32 lowMe, u32 halfWG) {
#if AMDGPU                       // AMD's OpenCL compilers are clang, which has __has_builtin
#if __has_builtin(__builtin_amdgcn_readfirstlane)
  if (halfWG % WAVEFRONT == 0) { return (u32) __builtin_amdgcn_readfirstlane((int) lowMe) < halfWG; }
#endif
#endif
  return lowMe < halfWG;
}

#if FFT_FP64

T OVERLOAD add(T a, T b) { return a + b; }
T2 OVERLOAD add(T2 a, T2 b) { return U2(add(a.x, b.x), add(a.y, b.y)); }
T OVERLOAD sub(T a, T b) { return a - b; }
T2 OVERLOAD sub(T2 a, T2 b) { return U2(sub(a.x, b.x), sub(a.y, b.y)); }

T2 OVERLOAD conjugate(T2 a) { return U2(a.x, -a.y); }

// Multiply by 2 without using floating point instructions.  This is a little sloppy as an input of zero returns 2^-1022.
// WARNING:  Use of this macro *may* cause the rocm optimizer to fail to recognize common sub-expressions built on the returned result.
T OVERLOAD mul2(T a) { return as_double(as_ulong(a) + (u64)0x0010000000000000u); /* Bump exponent by 1 */; }
T2 OVERLOAD mul2(T2 a) { return U2(mul2(a.x), mul2(a.y)); }

// Multiply by -2 without using floating point instructions.  This is a little sloppy as an input of zero returns -2^-1022.
// WARNING:  Use of this macro *may* cause the rocm optimizer to fail to recognize common sub-expressions built on the returned result.
T OVERLOAD mulminus2(T a) { return as_double(as_ulong(a) + (u64)0x8010000000000000u); /* Bump exponent by 1, flip sign bit */; }
T2 OVERLOAD mulminus2(T2 a) { return U2(mulminus2(a.x), mulminus2(a.y)); }

// a * (b + 1) == a * b + a
T OVERLOAD fancyMul(T a, T b)   { return fma(a, b, a); }
T2 OVERLOAD fancyMul(T2 a, T2 b) { return U2(fancyMul(a.x, b.x), fancyMul(a.y, b.y)); }

// Square a complex number
T2 OVERLOAD csq(T2 a) { return U2(fma(a.x, a.x, - a.y * a.y), mul2(a.x) * a.y); }
// a^2 + c
T2 OVERLOAD csqa(T2 a, T2 c) { return U2(fma(a.x, a.x, fma(a.y, -a.y, c.x)), fma(mul2(a.x), a.y, c.y)); }
// Same as csq(a), -a
T2 OVERLOAD csq_neg(T2 a) { return U2(fma(-a.x, a.x, a.y * a.y), mulminus2(a.x) * a.y); }                               // NOT USED

// Complex multiply
T2 OVERLOAD cmul(T2 a, T2 b) { return U2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x)); }

T2 OVERLOAD cfma(T2 a, T2 b, T2 c) { return U2(fma(a.x, b.x, fma(a.y, -b.y, c.x)), fma(a.y, b.x, fma(a.x, b.y, c.y))); }

T2 OVERLOAD cmul_by_conjugate(T2 a, T2 b) { return cmul(a, conjugate(b)); }

// Multiply a by b and conjugate(b).  This saves 2 multiplies.
void OVERLOAD cmul_a_by_b_and_conjb(T2 *res1, T2 *res2, T2 a, T2 b) {
  T axbx = a.x * b.x;
  T aybx = a.y * b.x;
  res1->x = fma(a.y, -b.y, axbx), res1->y = fma(a.x,  b.y, aybx);
  res2->x = fma(a.y,  b.y, axbx), res2->y = fma(a.x, -b.y, aybx);
}

// Square a (cos,sin) complex number.  Fancy squaring returns a fancy value.  Defancy squares a fancy number returning a non-fancy number.
T2 OVERLOAD csqTrig(T2 a) { T two_ay = mul2(a.y); return U2(fma(-two_ay, a.y, 1), a.x * two_ay); }
T2 csqTrigFancy(T2 a) { T two_ay = mul2(a.y); return U2(-two_ay * a.y, fma(a.x, two_ay, two_ay)); }
T2 csqTrigDefancy(T2 a) { T two_ay = mul2(a.y); return U2(fma (-two_ay, a.y, 1), fma(a.x, two_ay, two_ay)); }

// Cube a complex number w (cos,sin) given w^2 and w.  The squared input can be either fancy or not fancy.
// Fancy cCube takes a fancy w argument and returns a fancy value.  Defancy takes a fancy w argument and returns a non-fancy value.
T2 OVERLOAD ccubeTrig(T2 sq, T2 w) { T tmp = mul2(sq.y); return U2(fma(tmp, -w.y, w.x), fma(tmp, w.x, -w.y)); }
T2 ccubeTrigFancy(T2 sq, T2 w) { T tmp = mul2(sq.y); return U2(fma(tmp, -w.y, w.x), fma(tmp, w.x, tmp - w.y)); }
T2 ccubeTrigDefancy(T2 sq, T2 w) { T tmp = mul2(sq.y); T wx = w.x + 1; return U2(fma(tmp, -w.y, wx), fma(tmp, wx, -w.y)); }

// Complex a * (b + 1)
// Useful for mul with twiddles of small angles, where the real part is stored with the -1 trick for increased precision
T2 cmulFancy(T2 a, T2 b) { return cfma(a, b, a); }

// Multiply a by fancy b and conjugate(fancy b).  This saves 2 FMAs.
void cmul_a_by_fancyb_and_conjfancyb(T2 *res1, T2 *res2, T2 a, T2 b) {
  T axbx = fma(a.x, b.x, a.x);
  T aybx = fma(a.y, b.x, a.y);
  res1->x = fma(a.y, -b.y, axbx), res1->y = fma(a.x,  b.y, aybx);
  res2->x = fma(a.y,  b.y, axbx), res2->y = fma(a.x, -b.y, aybx);
}

T2 OVERLOAD mul_t4(T2 a)  { return U2(-a.y, a.x); } // i.e. a * i

T2 OVERLOAD mul_t8(T2 a)  { // mul(a, U2(1, 1)) * (T)(M_SQRT1_2); }
  // One mul, two FMAs
  T ay = a.y * M_SQRT1_2;
  return U2(fma(a.x, M_SQRT1_2, -ay), fma(a.x, M_SQRT1_2, ay));
// Two adds, two muls
//  return U2(a.x - a.y, a.x + a.y) * M_SQRT1_2;
}

T2 OVERLOAD mul_3t8(T2 a) { // mul(a, U2(-1, 1)) * (T)(M_SQRT1_2); }
  // One mul, two FMAs
  T ay = a.y * M_SQRT1_2;
  return U2(fma(-a.x, M_SQRT1_2, -ay), fma(a.x, M_SQRT1_2, -ay));
// Two adds, two muls
//  return U2(-(a.x + a.y), a.x - a.y) * M_SQRT1_2;
}

// Return a+b and a-b
void OVERLOAD X2_internal(T2 *a, T2 *b) { T2 t = *a; *a = t + *b; *b = t - *b; }

// Same as X2(a, mul_t4(b))
void OVERLOAD X2t4_internal(T2 *a, T2 *b) { T by = b->y; b->y = sub(a->y, b->x); a->y = add(a->y, b->x); b->x = add(a->x, by); a->x = sub(a->x, by); }

// Same as X2(a, mul_t4(b)), b = mul_t4(b)
void OVERLOAD X2t4_mul_t4_internal(T2 *a, T2 *b) { T2 t = *a; a->x = sub(a->x, b->y); a->y = add(a->y, b->x); b->x = sub(b->x, t.y); b->y = add(t.x, b->y); }

// Same as X2(a, conjugate(b))
void OVERLOAD X2conjb_internal(T2 *a, T2 *b) { T2 t = *a; a->x = a->x + b->x; a->y = a->y - b->y; b->x = t.x - b->x; b->y = t.y + b->y; }

// Same as X2(a, b), b = mul_t4(b)
void OVERLOAD X2_mul_t4_internal(T2 *a, T2 *b) { T by = b->y; b->y = sub(a->x, b->x); a->x = add(a->x, b->x); b->x = sub(by, a->y); a->y = add(a->y, by); }

// Same as X2(a, b), b = conjugate(b)
void OVERLOAD X2_conjb_internal(T2 *a, T2 *b) { T2 t = *a; *a = t + *b; b->x = t.x - b->x; b->y = b->y - t.y; }

void OVERLOAD SWAP_internal(T2 *a, T2 *b) { T2 t = *a; *a = *b; *b = t; }

T2 fmaT2(T a, T2 b, T2 c) { return fma(U2(a, a), b, c); }

// a = c + sin * d; b = c - sin * d;
#define fma_addsub(a, b, sin, c, d) { T2 t = c + sin * d; b = c - sin * d; a = t; }

T2 OVERLOAD addsub(T2 a) { return U2(a.x + a.y, a.x - a.y); }

// computes 2*(a.x*b.x+a.y*b.y) + i*2*(a.x*b.y+a.y*b.x)
// which happens to be the cyclical convolution (a.x, a.y)x(b.x, b.y) * 2
T2 OVERLOAD foo2(T2 a, T2 b) { a = addsub(a); b = addsub(b); return addsub(U2(RE(a) * RE(b), IM(a) * IM(b))); }

// computes 2*[x^2+y^2 + i*(2*x*y)]. i.e. 2 * cyclical autoconvolution of (x, y)
T2 OVERLOAD foo(T2 a) { return foo2(a, a); }

// Partial complex-multiply that delays the mul-by-cosine so it can be part of an FMA.
// We're trying to calculate u * U2(cosine,sine).  Instead calculate u * U2(1,sine/cosine).
// real = (u.x - u.y*sine_over_cosine) * cosine
// imag = (u.x*sine_over_cosine + u.y) * cosine
T2 partial_cmul(T2 u, T sine_over_cosine) {
  return U2(fma(-u.y, sine_over_cosine, u.x), fma(u.x, sine_over_cosine, u.y));
}

T2 mul_t8_delayed(T2 a) { return U2(a.x - a.y, a.x + a.y); }            // Apply mul by M_SQRT1_2 later
T2 mul_3t8_delayed(T2 a) { return U2(-(a.x + a.y), a.x - a.y); }        // Apply mul by M_SQRT1_2 later.  Alternatively, use mul_t8_delayed and mul by i*M_SQRT1_2 later.

// Compute a + d * b and a - d * b
void OVERLOAD X2ad_internal(T2 *a, T2 *b, T d) { T2 t = *a; a->x = fma(d, b->x, a->x); a->y = fma(d, b->y, a->y); b->x = fma(-d, b->x, t.x); b->y = fma(-d, b->y, t.y); }
void OVERLOAD X2ad_internal(T2 *a, T2 *b, T2 d) { T2 t = *a; a->x = fma(d.x, b->x, a->x); a->y = fma(d.y, b->y, a->y); b->x = fma(-d.x, b->x, t.x); b->y = fma(-d.y, b->y, t.y); }
void X2t4ad_internal(T2 *a, T2 *b, T d) { T bx = b->x; b->x = fma(d, b->y, a->x); a->x = fma(b->y, -d, a->x); b->y = fma(-d, bx, a->y); a->y = fma(bx, d, a->y); }
void X2ad_mul_t4_internal(T2 *a, T2 *b, T d) { T by = b->y; b->y = fma(-d, b->x, a->x); a->x = fma(b->x, d, a->x); b->x = -fma(-d, by, a->y); a->y = fma(by, d, a->y); }

// Create "quick" routines for compatibility with shufl_and_fft2 and the GF61 data type.

T OVERLOAD addq(T a, T b) { return add(a, b); }
T OVERLOAD subq(T a, T b) { return sub(a, b); }
T2 OVERLOAD addq(T2 a, T2 b) { return add(a, b); }
T2 OVERLOAD subq(T2 a, T2 b) { return sub(a, b); }
// a + mul * b.  With mul from addsubMul:  a + b in lanes lowMe < halfWG, a - b in the others.
T OVERLOAD addsubMul(T unused, u32 lowMe, u32 halfWG) { return lowHalf(lowMe, halfWG) ? 1.0 : -1.0; }
T OVERLOAD addsubq(T a, T b, u32 lowMe, u32 halfWG, T mul) { return fma(b, mul, a); }
T2 OVERLOAD addsubq(T2 a, T2 b, u32 lowMe, u32 halfWG, T mul) { return U2(fma(b.x, mul, a.x), fma(b.y, mul, a.y)); }

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

F OVERLOAD add(F a, F b) { return a + b; }
F2 OVERLOAD add(F2 a, F2 b) { return U2(add(a.x, b.x), add(a.y, b.y)); }
F OVERLOAD sub(F a, F b) { return a - b; }
F2 OVERLOAD sub(F2 a, F2 b) { return U2(sub(a.x, b.x), sub(a.y, b.y)); }

F2 OVERLOAD conjugate(F2 a) { return U2(a.x, -a.y); }

// Multiply by 2 without using floating point instructions.  This is a little sloppy as an input of zero returns 2^-126.
F OVERLOAD mul2(F a) { return a + a; }  //{ int tmp = as_int(a); tmp += 0x00800000; /* Bump exponent by 1 */ return (as_float(tmp)); }
F2 OVERLOAD mul2(F2 a) { return U2(mul2(a.x), mul2(a.y)); }

// Multiply by -2 without using floating point instructions.  This is a little sloppy as an input of zero returns -2^-126.
F OVERLOAD mulminus2(F a) { return -2.0f * a; } //{ int tmp = as_int(a); tmp += 0x80800000; /* Bump exponent by 1, flip sign bit */ return (as_float(tmp)); }
F2 OVERLOAD mulminus2(F2 a) { return U2(mulminus2(a.x), mulminus2(a.y)); }

// a * (b + 1) == a * b + a
F OVERLOAD fancyMul(F a, F b)   { return fma(a, b, a); }
F2 OVERLOAD fancyMul(F2 a, F2 b) { return U2(fancyMul(a.x, b.x), fancyMul(a.y, b.y)); }

// Square a complex number
F2 OVERLOAD csq(F2 a) { return U2(fma(a.x, a.x, - a.y * a.y), mul2(a.x) * a.y); }
// a^2 + c
F2 OVERLOAD csqa(F2 a, F2 c) { return U2(fma(a.x, a.x, fma(a.y, -a.y, c.x)), fma(mul2(a.x), a.y, c.y)); }
// Same as csq(a), -a
F2 OVERLOAD csq_neg(F2 a) { return U2(fma(-a.x, a.x, a.y * a.y), mulminus2(a.x) * a.y); }                               // NOT USED

// Complex multiply
F2 OVERLOAD cmul(F2 a, F2 b) { return U2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x)); }

F2 OVERLOAD cfma(F2 a, F2 b, F2 c) { return U2(fma(a.x, b.x, fma(a.y, -b.y, c.x)), fma(a.y, b.x, fma(a.x, b.y, c.y))); }

F2 OVERLOAD cmul_by_conjugate(F2 a, F2 b) { return cmul(a, conjugate(b)); }

// Multiply a by b and conjugate(b).  This saves 2 multiplies.
void OVERLOAD cmul_a_by_b_and_conjb(F2 *res1, F2 *res2, F2 a, F2 b) {
  F axbx = a.x * b.x;
  F aybx = a.y * b.x;
  res1->x = fma(a.y, -b.y, axbx), res1->y = fma(a.x,  b.y, aybx);
  res2->x = fma(a.y,  b.y, axbx), res2->y = fma(a.x, -b.y, aybx);
}

// Square a (cos,sin) complex number.  Fancy squaring returns a fancy value.  Defancy squares a fancy number returning a non-fancy number.
F2 OVERLOAD csqTrig(F2 a) { F two_ay = mul2(a.y); return U2(fma(-two_ay, a.y, 1), a.x * two_ay); }
F2 csqTrigFancy(F2 a) { F two_ay = mul2(a.y); return U2(-two_ay * a.y, fma(a.x, two_ay, two_ay)); }
F2 csqTrigDefancy(F2 a) { F two_ay = mul2(a.y); return U2(fma (-two_ay, a.y, 1), fma(a.x, two_ay, two_ay)); }

// Cube a complex number w (cos,sin) given w^2 and w.  The squared input can be either fancy or not fancy.
// Fancy cCube takes a fancy w argument and returns a fancy value.  Defancy takes a fancy w argument and returns a non-fancy value.
F2 OVERLOAD ccubeTrig(F2 sq, F2 w) { F tmp = mul2(sq.y); return U2(fma(tmp, -w.y, w.x), fma(tmp, w.x, -w.y)); }
F2 ccubeTrigFancy(F2 sq, F2 w) { F tmp = mul2(sq.y); return U2(fma(tmp, -w.y, w.x), fma(tmp, w.x, tmp - w.y)); }
F2 ccubeTrigDefancy(F2 sq, F2 w) { F tmp = mul2(sq.y); F wx = w.x + 1; return U2(fma(tmp, -w.y, wx), fma(tmp, wx, -w.y)); }

// Complex a * (b + 1)
// Useful for mul with twiddles of small angles, where the real part is stored with the -1 trick for increased precision
F2 cmulFancy(F2 a, F2 b) { return cfma(a, b, a); }

// Multiply a by fancy b and conjugate(fancy b).  This saves 2 FMAs.
void cmul_a_by_fancyb_and_conjfancyb(F2 *res1, F2 *res2, F2 a, F2 b) {
  F axbx = fma(a.x, b.x, a.x);
  F aybx = fma(a.y, b.x, a.y);
  res1->x = fma(a.y, -b.y, axbx), res1->y = fma(a.x,  b.y, aybx);
  res2->x = fma(a.y,  b.y, axbx), res2->y = fma(a.x, -b.y, aybx);
}

F2 OVERLOAD mul_t4(F2 a)  { return U2(-a.y, a.x); } // i.e. a * i

F2 OVERLOAD mul_t8(F2 a)  { // mul(a, U2(1, 1)) * (F)(M_SQRT1_2); }
  // One mul, two FMAs
  F ay = a.y * M_SQRT1_2_F;
  return U2(fma(a.x, M_SQRT1_2_F, -ay), fma(a.x, M_SQRT1_2_F, ay));
// Two adds, two muls
//  return U2(a.x - a.y, a.x + a.y) * M_SQRT1_2;
}

F2 OVERLOAD mul_3t8(F2 a) { // mul(a, U2(-1, 1)) * (F)(M_SQRT1_2); }
  // One mul, two FMAs
  F ay = a.y * M_SQRT1_2_F;
  return U2(fma(-a.x, M_SQRT1_2_F, -ay), fma(a.x, M_SQRT1_2_F, -ay));
// Two adds, two muls
//  return U2(-(a.x + a.y), a.x - a.y) * M_SQRT1_2;
}

// Return a+b and a-b
void OVERLOAD X2_internal(F2 *a, F2 *b) { F2 t = *a; *a = t + *b; *b = t - *b; }

// Same as X2(a, mul_t4(b))
void OVERLOAD X2t4_internal(F2 *a, F2 *b) { F by = b->y; b->y = sub(a->y, b->x); a->y = add(a->y, b->x); b->x = add(a->x, by); a->x = sub(a->x, by); }

// Same as X2(a, mul_t4(b)), b = mul_t4(b)
void OVERLOAD X2t4_mul_t4_internal(F2 *a, F2 *b) { F2 t = *a; a->x = sub(a->x, b->y); a->y = add(a->y, b->x); b->x = sub(b->x, t.y); b->y = add(t.x, b->y); }

// Same as X2(a, conjugate(b))
void OVERLOAD X2conjb_internal(F2 *a, F2 *b) { F2 t = *a; a->x = a->x + b->x; a->y = a->y - b->y; b->x = t.x - b->x; b->y = t.y + b->y; }

// Same as X2(a, b), b = mul_t4(b)
void OVERLOAD X2_mul_t4_internal(F2 *a, F2 *b) { F by = b->y; b->y = sub(a->x, b->x); a->x = add(a->x, b->x); b->x = sub(by, a->y); a->y = add(a->y, by); }

// Same as X2(a, b), b = conjugate(b)
void OVERLOAD X2_conjb_internal(F2 *a, F2 *b) { F2 t = *a; *a = t + *b; b->x = t.x - b->x; b->y = b->y - t.y; }

void OVERLOAD SWAP_internal(F2 *a, F2 *b) { F2 t = *a; *a = *b; *b = t; }

F2 fmaT2(F a, F2 b, F2 c) { return fma(U2(a, a), b, c); }

// a = c + sin * d; b = c - sin * d;
#define fma_addsub(a, b, sin, c, d) { F2 t = c + sin * d; b = c - sin * d; a = t; }

F2 OVERLOAD addsub(F2 a) { return U2(a.x + a.y, a.x - a.y); }

// computes 2*(a.x*b.x+a.y*b.y) + i*2*(a.x*b.y+a.y*b.x)
// which happens to be the cyclical convolution (a.x, a.y)x(b.x, b.y) * 2
F2 OVERLOAD foo2(F2 a, F2 b) { a = addsub(a); b = addsub(b); return addsub(U2(RE(a) * RE(b), IM(a) * IM(b))); }

// computes 2*[x^2+y^2 + i*(2*x*y)]. i.e. 2 * cyclical autoconvolution of (x, y)
F2 OVERLOAD foo(F2 a) { return foo2(a, a); }

// Partial complex-multiply that delays the mul-by-cosine so it can be part of an FMA.
// We're trying to calculate u * U2(cosine,sine).  Instead calculate u * U2(1,sine/cosine).
// real = (u.x - u.y*sine_over_cosine) * cosine
// imag = (u.x*sine_over_cosine + u.y) * cosine
F2 partial_cmul(F2 u, F sine_over_cosine) {
  return U2(fma(-u.y, sine_over_cosine, u.x), fma(u.x, sine_over_cosine, u.y));
}

F2 mul_t8_delayed(F2 a) { return U2(a.x - a.y, a.x + a.y); }            // Apply mul by M_SQRT1_2 later
F2 mul_3t8_delayed(F2 a) { return U2(-(a.x + a.y), a.x - a.y); }        // Apply mul by M_SQRT1_2 later.  Alternatively, use mul_t8_delayed and mul by i*M_SQRT1_2 later.

// Compute a + d * b and a - d * b
void OVERLOAD X2ad_internal(F2 *a, F2 *b, F d) { F2 t = *a; a->x = fma(d, b->x, a->x); a->y = fma(d, b->y, a->y); b->x = fma(-d, b->x, t.x); b->y = fma(-d, b->y, t.y); }
void OVERLOAD X2ad_internal(F2 *a, F2 *b, F2 d) { F2 t = *a; a->x = fma(d.x, b->x, a->x); a->y = fma(d.y, b->y, a->y); b->x = fma(-d.x, b->x, t.x); b->y = fma(-d.y, b->y, t.y); }
void X2t4ad_internal(F2 *a, F2 *b, F d) { F bx = b->x; b->x = fma(d, b->y, a->x); a->x = fma(b->y, -d, a->x); b->y = fma(-d, bx, a->y); a->y = fma(bx, d, a->y); }
void X2ad_mul_t4_internal(F2 *a, F2 *b, F d) { F by = b->y; b->y = fma(-d, b->x, a->x); a->x = fma(b->x, d, a->x); b->x = -fma(-d, by, a->y); a->y = fma(by, d, a->y); }

// Create "quick" routines for compatibility with shufl_and_fft2 and the GF61 data type.

F OVERLOAD addq(F a, F b) { return add(a, b); }
F OVERLOAD subq(F a, F b) { return sub(a, b); }
F2 OVERLOAD addq(F2 a, F2 b) { return add(a, b); }
F2 OVERLOAD subq(F2 a, F2 b) { return sub(a, b); }
// a + mul * b, see FP64's
F OVERLOAD addsubMul(F unused, u32 lowMe, u32 halfWG) { return lowHalf(lowMe, halfWG) ? 1.0f : -1.0f; }
F OVERLOAD addsubq(F a, F b, u32 lowMe, u32 halfWG, F mul) { return fma(b, mul, a); }
F2 OVERLOAD addsubq(F2 a, F2 b, u32 lowMe, u32 halfWG, F mul) { return U2(fma(b.x, mul, a.x), fma(b.y, mul, a.y)); }

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31                                                                          // This version is a little sloppy.  Returns values in 0..M31 range.

// bits in reduced mod M.
#define M31 ((((Z31) 1) << 31) - 1)

// Internal routines to return value in 0..M31 range.
// Another possible form for future architectures:  with h = a >> 31, (a & M31) + h = a - h * M31 = a + h * 0x80000001 (mod 2^32), a shift and an IMAD
// (a + h * 0x7FFFFFFF for a signed input).  On nVidia an IMAD runs on the FMA pipe and LOP3/SHF/LEA/IADD3 on the ALU pipe.  Timed on an
// RTX 5080 (sm_120) in Oct 2026 it tied MODM31=1/2:  sm_120's ISETP/SEL/IADD issue on either pipe, so MODM31=1/2 already balance the pipes.
// (Getting h from mul.hi(a, 2) instead of a shift was slower:  IMAD.HI is half rate on sm_120.)
#if MODM31 == 0
Z31 OVERLOAD modM31(Z31 a) { return (a & M31) + (a >> 31); }                          // Assumes a is not 0xFFFFFFFF (which would return 0x80000000)
Z31 OVERLOAD modM31(i32 a) { return (a & M31) + (a >> 31); }                          // Assumes a is not 0x80000000 (which would return 0xFFFFFFFF)
#elif MODM31 == 1
Z31 OVERLOAD modM31(Z31 a) { i32 alt = a + 0x80000001; return select32(a, a, alt); }  // Assumes a is not 0xFFFFFFFF (which would return 0x80000000)
Z31 OVERLOAD modM31(i32 a) { i32 alt = a - 0x80000001; return select32(a, a, alt); }  // Assumes a is not 0x80000000 (which would return 0xFFFFFFFF)
#elif MODM31 == 2
Z31 OVERLOAD modM31(Z31 a) { return optional_add((i32)a, 0x80000001); }               // Assumes a is not 0xFFFFFFFF (which would return 0x80000000)
Z31 OVERLOAD modM31(i32 a) { return optional_sub(a, 0x80000001); }                    // Assumes a is not 0x80000000 (which would return 0xFFFFFFFF)
#else // MODM31 == 3
// The reduction Stwo and Plonky3 use for M31:  one subtract and an unsigned min (v_min_u32 is full rate on AMD).  A below M31 wraps a - M31 above a.
Z31 OVERLOAD modM31(Z31 a) { return min(a, a - M31); }                                 // Assumes a is not 0xFFFFFFFF (which would return 0x80000000)
Z31 OVERLOAD modM31(i32 a) { return min((u32) a, (u32) a + M31); }                     // Assumes a is not 0x80000000 (which would return 0x80000000)
#endif

Z31 OVERLOAD modM31(u64 a) {                                          // a must be less than 0xFFFFFFFF7FFFFFFF
  u32 alo = a & M31;
  u32 amid = (a >> 31) & M31;
  u32 ahi = a >> 62;
  return modM31(ahi + amid + alo);                                    // 32-bit overflow does not occur due to restrictions on input
}
Z31 OVERLOAD modM31(u64 a, u32 maxbits) {
  if (maxbits <= 62) {
    u32 alo = lo32(a) & M31;            // 31 bits
    u32 ahi = hi32(a + a);              // 31 bits
    return modM31(ahi + alo);
  }
  else if (maxbits == 63) {
    u32 alo = lo32(a) & M31;            // 31 bits
    u32 ahi = hi32(a + a);              // 32 bits
    return modM31(modM31(ahi) + alo);
  }
  return modM31(a);
}
Z31 OVERLOAD modM31(i64 a) {                                          // abs(a) must be less than 0x7FFFFFFF80000000
  u32 alo = a & M31;
  u32 amid = ((u64) a >> 31) & M31;                                   // Unsigned shift might be faster than signed shift
  u32 ahi = a >> 62;                                                  // Sign extend the top bits
  return modM31(ahi + amid + alo);                                    // This is where caller must assure a 32-bit overflow does not occur
}

Z31 OVERLOAD neg(Z31 a) { return M31 - a; }                           // GWBUG: Examine all callers to see if neg call can be avoided
GF31 OVERLOAD neg(GF31 a) { return U2(neg(a.x), neg(a.y)); }

Z31 OVERLOAD add(Z31 a, Z31 b) { return modM31(a + b); }
GF31 OVERLOAD add(GF31 a, GF31 b) { return U2(add(a.x, b.x), add(a.y, b.y)); }

Z31 OVERLOAD sub(Z31 a, Z31 b) { return modM31((i32)(a - b)); }
GF31 OVERLOAD sub(GF31 a, GF31 b) { return U2(sub(a.x, b.x), sub(a.y, b.y)); }

Z31 OVERLOAD make_Z31(i32 a) { return (Z31) (a < 0 ? a + M31 : a); }    // Handles signed values of a
Z31 OVERLOAD make_Z31(u32 a) { return (Z31) (a); }                      // a must be in range of 0 .. M31-1
Z31 OVERLOAD make_Z31(i64 a) {                                          // Handles range -2^61..2^61
  u32 alo = (u32)a & M31;
  i32 ahi = (i32)((u64)a >> 31);                                        // Unsigned shift might be faster than signed shift
  ahi = optional_add(ahi, M31);                                         // Make ahi positive
  return modM31((u32)ahi + alo);
}

u32 get_Z31(Z31 a) { return a == M31 ? 0 : a; }                         // Get value in range 0 to M31-1
i32 get_balanced_Z31(Z31 a) { return (a & 0xC0000000) ? (i32) a - M31 : (i32) a; }  // Get balanced value in range -M31/2 to M31/2

// Assumes k reduced mod 31.
Z31 OVERLOAD shr(Z31 a, u32 k) { return (a >> k) + ((a << (31 - k)) & M31); }
GF31 OVERLOAD shr(GF31 a, u32 k) { return U2(shr(a.x, k), shr(a.y, k)); }
Z31 OVERLOAD shl(Z31 a, u32 k) { return shr(a, 31 - k); }
GF31 OVERLOAD shl(GF31 a, u32 k) { return U2(shl(a.x, k), shl(a.y, k)); }

// Exact versions of shr/shl:  the true 31-bit rotate, result 0..M31, no epsilon.  The input MUST be fully reduced
// (0..M31) -- unlike shr/shl these do not tolerate a redundant input.  (a >> k) covers bits 0..30-k and
// ((a << (31-k)) & M31) covers bits 31-k..30, so the two are disjoint and can be OR'd instead of added.  There is
// no 64-bit carry to save as there is for Z61, but the compiler can fold the M31 mask into an OR as one
// three-input logic op (LOP3, v_and_or_b32) where it cannot fold a mask into an add:  3 SASS instructions
// instead of 4, on every nVidia architecture from sm_70 through sm_120.
Z31 OVERLOAD shrExact(Z31 a, u32 k) { return (a >> k) | ((a << (31 - k)) & M31); }
GF31 OVERLOAD shrExact(GF31 a, u32 k) { return U2(shrExact(a.x, k), shrExact(a.y, k)); }
Z31 OVERLOAD shlExact(Z31 a, u32 k) { return shrExact(a, 31 - k); }
GF31 OVERLOAD shlExact(GF31 a, u32 k) { return U2(shlExact(a.x, k), shlExact(a.y, k)); }

// make_weightedZ31(w, k) == shlExact(make_Z31(w), k):  apply an NTT weight of 2^k to a balanced integer word.
// For a 32-bit word the fusion drops make_Z31's compare and select:  w + M31 is (u32) w - 1 with bit 31 cleared,
// so make_Z31(i32) is a sign broadcast, an add and an AND.  (The AND is needed only by shrExact's >> half; the
// << half cannot see the input's bit 31, which can only reach bits >= 31 of (w << k).)
// For a 64-bit word there is nothing to fuse:  make_Z31(i64) is already a three-limb fold mod M31 and the weight
// must be applied to the reduced value, so the only saving there is shlExact's, one instruction per word.
// Measured in carryFused's own SASS for FFT6431 at 512:8:512, which applies no weight but this one:  3136 -> 3120
// instructions on sm_70, and the whole difference is a single opcode delta, IMAD.IADD -16 (W=512 puts 16 words in
// a thread).  See make_weightedZ61 below for why sm_120 is sent back to the unfused code.
Z31 OVERLOAD make_weightedZ31(i32 w, u32 k) {
  if (HAS_PTX >= 1200) { return shl(make_Z31(w), k); }
  return shlExact(((u32) w + (u32) (w >> 31)) & M31, k);
}
Z31 OVERLOAD make_weightedZ31(i64 w, u32 k) {                                    // w in range -2^61 .. 2^61
  if (HAS_PTX >= 1200) { return shl(make_Z31(w), k); }
  return shlExact(make_Z31(w), k);
}
GF31 OVERLOAD make_weightedZ31(int2 w, u32 k0, u32 k1) { return U2(make_weightedZ31(w.x, k0), make_weightedZ31(w.y, k1)); }
GF31 OVERLOAD make_weightedZ31(long2 w, u32 k0, u32 k1) { return U2(make_weightedZ31(w.x, k0), make_weightedZ31(w.y, k1)); }

Z31 OVERLOAD mul(Z31 a, Z31 b) { u64 t = a * (u64) b; return modM31(t, 62); }
GF31 OVERLOAD mul(GF31 a, Z31 b) { return U2(mul(a.x, b), mul(a.y, b)); }    // Both components times a scalar

// a * b for a constant b (0 <= b < M31), with b + b folded at compile time as in cmul_const:  r = a * 2b is 2 times the true product T, so
// T = hi32(r) * 2^31 + lo32(r) / 2 == hi32(r) + (lo32(r) >> 1).  r <= M31 * (2 M31 - 2) < 2^63, so hi32(r) <= 0x7FFFFFFE and the sum is at most
// 0xFFFFFFFD:  one modM31, and no masking or shift across the 32-bit word boundary as in mul's modM31(t, 62).
Z31 OVERLOAD mul_const(Z31 a, Z31 b) { u64 r = a * (u64) (b + b); return modM31(hi32(r) + (lo32(r) >> 1)); }
GF31 OVERLOAD mul_const(GF31 a, Z31 b) { return U2(mul_const(a.x, b), mul_const(a.y, b)); }

// Multiply by 2
Z31 OVERLOAD mul2(Z31 a) { return add(a, a); }
GF31 OVERLOAD mul2(GF31 a) { return U2(mul2(a.x), mul2(a.y)); }

// Return conjugate of a
GF31 OVERLOAD conjugate(GF31 a) { return U2(a.x, neg(a.y)); }

// a^2 plus an addend:  csq itself passes 0, and the four rotations csq_add, csq_sub, csq_addi and csq_subi below pass the
// components of c.  addReal and addImag are each in [0, M31].
//
// Both components are formed from centered factors, which halves the reduction work (ported from the R2 fork's TAIL_MIXED31).
// Real:  x^2 - y^2 = (x+y)(x-y), and with both factors centered, |x+y-M31| + |x-y| <= M31 bounds the signed product by
// M31^2/4.  Biasing by a multiple of M31 just above M31^2/4 makes it non-negative in 62 bits, which modM31 folds with one
// reduction instead of the 63-bit form's two -- and the addend rides along inside the bias for free.
// Imag:  doubling both centered factors gives (2x-M31)(2y-M31) = 4xy (mod M31), and halving twice over is a shift of the low
// limb, exact because both factors are odd and so is the bias, leaving the low limb even.
GF31 OVERLOAD csqAddends(GF31 a, u32 addReal, u32 addImag) {
  i32 sum = as_int(a.x + a.y - M31);                                      // Centered, abs value at most M31
  i32 difference = as_int(a.x - a.y);                                     // Centered, and abs(sum) + abs(difference) <= M31
  i64 bias = make_i64(0x10000000, 0x5fffffffu + addReal);                 // 2^60 + 3 * 2^29 - 1 is a multiple of M31
  u32 real = modM31((u64) (bias + (i64) sum * difference), 62);

  i32 x = as_int(a.x + a.x - M31);                                        // Centered and odd
  i32 y = as_int(a.y + a.y - M31);
  u64 doubled = (u64) (make_i64(0x3fffffff, addImag + addImag + 1u) + (i64) x * y);
  u32 imag = modM31((lo32(doubled) >> 1) + hi32(doubled));                // The low limb is even:  halving it is exact

  return U2(real, imag);
}

// Complex square.  input, output 31 bits.  The centered form above beats both a.x^2 - a.y^2 and an uncentered (a.x+a.y)(a.x-a.y).
GF31 OVERLOAD csq(GF31 a) { return csqAddends(a, 0, 0); }

// a^2 + c
GF31 OVERLOAD csq_add(GF31 a, GF31 c) { return csqAddends(a, c.x, c.y); }

// a^2 - c
GF31 OVERLOAD csq_sub(GF31 a, GF31 c) { return csqAddends(a, neg(c.x), neg(c.y)); }

// a^2 + i*c
GF31 OVERLOAD csq_addi(GF31 a, GF31 c) { return csqAddends(a, neg(c.y), c.x); }

// a^2 - i*c
GF31 OVERLOAD csq_subi(GF31 a, GF31 c) { return csqAddends(a, c.y, neg(c.x)); }

// Complex mul
#if 0                                           // One less negation, requires signed shifts.  Seems microscopically faster on TitanV.
GF31 OVERLOAD cmul(GF31 a, GF31 b) {
  u64 k1 = b.x * (u64) (a.x + a.y);             // 63-bit value, max = 7FFF FFFE 0000 0002
  u64 k2 = a.x * (u64) (b.y + neg(b.x));
  u64 k3 = a.y * (u64) (b.y + b.x);
  i64 k1k3 = k1 - k3;                           // signed 63-bit value, absolute value <= 7FFF FFFE 0000 0002
  u64 k1k2 = k1 + k2;                           // unsigned 64-bit value, max = FFFF FFFC 0000 0004
  return U2(modM31(k1k3), modM31(k1k2));
}
#elif 0
GF31 OVERLOAD cmul(GF31 a, GF31 b) {
  u32 negbx = neg(b.x);                         // Negate and add b values as much as possible in case b is used several times (as in a chainmul)
  u64 k1 = b.x * (u64)(a.x + a.y);              // 63-bit value, max = 7FFF FFFE 0000 0002
  u64 k1k2 = mad32(a.x, b.y + negbx, k1);       // unsigned 64-bit value, max = FFFF FFFC 0000 0004
  u64 k1k3 = mad32(a.y, neg(b.y) + negbx, k1);  // unsigned 64-bit value, max = FFFF FFFC 0000 0004
  return U2(modM31(k1k3), modM31(k1k2));
}
#else                                           // Straight forward 4 multiply version
GF31 OVERLOAD cmul(GF31 a, GF31 b) {
  u64 ayby = (u64) a.y * (u64) neg(b.y);
  u64 aybx = (u64) a.y * (u64) b.x;
  u64 r = mad32(a.x, b.x, ayby);                // Max value is 2*M31^2 = 7FFF FFFE 0000 0002
  u64 i = mad32(a.x, b.y, aybx);                // Max value is 2*M31^2 = 7FFF FFFE 0000 0002
  return U2(modM31(r, 63), modM31(i, 63));
}
#endif

// "Quick signed" (qs) values:  a Z31 / GF31 holding a signed 32-bit number in -M31..M31 (two's complement) that has not been normalized.  Ordinary
// values, 0..M31, are also valid quick signed values.  A butterfly whose outputs go straight into a complex mul need not normalize them:  add_qs
// and sub_qs leave that to cmul_qsin.  Only one such layer is possible, a second add or sub would overflow 32 bits.
// Naming:  a routine ending in _qs outputs quick signed values (an fft or X2 may leave some outputs normalized, its comment says which), one with _qsin in
// its name accepts them as input.  Without either, a routine takes and returns normalized values, 0..M31.
Z31 OVERLOAD add_qs(Z31 a, Z31 b) { return a + b - M31; }               // a, b in 0..M31.  Subtracting M31 centers the result
GF31 OVERLOAD add_qs(GF31 a, GF31 b) { return U2(add_qs(a.x, b.x), add_qs(a.y, b.y)); }
Z31 OVERLOAD sub_qs(Z31 a, Z31 b) { return a - b; }                     // a, b in 0..M31
GF31 OVERLOAD sub_qs(GF31 a, GF31 b) { return U2(sub_qs(a.x, b.x), sub_qs(a.y, b.y)); }
Z31 OVERLOAD mul2_qs(Z31 a) { return add_qs(a, a); }                    // 2 * a, a in 0..M31.  The result is odd (see mul2_cmul)
GF31 OVERLOAD mul2_qs(GF31 a) { return add_qs(a, a); }

// Twiddles for cmul_qsin are stored doubled and balanced ("2x"):  b (0..M31) becomes the even number 2 b or 2 b - 2 M31, whichever is in -(M31-1)..M31-1.
// The small trig tables for fft_WIDTH / fft_HEIGHT and the middle trig tables are stored that way, except the ones middleMul2 and pfaTwiddle(Inv) read a
// complex mul's first factor from, see genSmallTrigGF31 and genMiddleTrigGF31.  twiddle2x converts a twiddle computed at run time.  b >= 2^30 needs
// 2 b - 2 M31 = 2 b + 2 (mod 2^32), hence 2 * (b + (b >> 30)).
Z31 OVERLOAD twiddle2x(Z31 b) { return (b + (b >> 30)) << 1; }
GF31 OVERLOAD twiddle2x(GF31 b) { return U2(twiddle2x(b.x), twiddle2x(b.y)); }

// The same for a quick signed b.  The result is in -2^31..M31-1:  b = -2^30 gives -2^31, which has no negative in 32 bits:  multiply by it with cmul_nega_qsin.
Z31 OVERLOAD twiddle2x_qsin(Z31 b) { return (b + (as_int(b) >> 30) + (b >> 31)) << 1; }
GF31 OVERLOAD twiddle2x_qsin(GF31 b) { return U2(twiddle2x_qsin(b.x), twiddle2x_qsin(b.y)); }

// a * c + b * d as a signed 64-bit value.  Bounds for quick signed a, b and |c|, |d| <= 2^31:  abs(r) <= 2 * M31 * 2^31 = 2^63 - 2^32, so hi32(r) is in -M31..M31.
i64 OVERLOAD dot_qsin(Z31 a, Z31 c, Z31 b, Z31 d) { return (i64) as_int(a) * as_int(c) + (i64) as_int(b) * as_int(d); }

// a * c - b * d, same bounds.  On nVidia the subtract is free, IMAD.WIDE can negate its 64-bit addend.  Elsewhere d is negated, so there d must not be -2^31.
i64 OVERLOAD dotsub_qsin(Z31 a, Z31 c, Z31 b, Z31 d) {
  if (NVIDIAGPU) return (i64) as_int(a) * as_int(c) - (i64) as_int(b) * as_int(d);
  return dot_qsin(a, c, b, -d);
}

// Half of an even dot_qsin mod M31:  r / 2 == hi32(r) * 2^31 + lo32(r) / 2 == hi32(r) + (lo32(r) >> 1), with no shift across the 32-bit word boundary.
// fold2 returns 0..M31.  fold2_qs brings hi32(r) to -M31..0 instead of 0..M31, for the same cost, and then needs no reduction after the add.
Z31 OVERLOAD fold2(i64 r) { return modM31(modM31(as_int(hi32((u64) r))) + (lo32((u64) r) >> 1)); }
#if MODM31 == 0
Z31 OVERLOAD foldhi_qs(i32 a) { return (a | 0x80000000) + (a >> 31) + 1; }     // a - M31 if a >= 0, else a
#else
Z31 OVERLOAD foldhi_qs(i32 a) { i32 alt = a - M31; return select32(a, alt, a); }
#endif
Z31 OVERLOAD fold2_qs(i64 r) { return foldhi_qs(as_int(hi32((u64) r))) + (lo32((u64) r) >> 1); }

// Complex mul of a quick signed a by b, where b2x is b in the doubled, balanced form, -M31..M31, made by twiddle2x.  b2x must not be an ordinary GF31 value.
GF31 OVERLOAD cmul_qsin(GF31 a, GF31 b2x) { return U2(fold2(dotsub_qsin(a.x, b2x.x, a.y, b2x.y)), fold2(dot_qsin(a.x, b2x.y, a.y, b2x.x))); }
GF31 OVERLOAD cmul_qsin_qs(GF31 a, GF31 b2x) { return U2(fold2_qs(dotsub_qsin(a.x, b2x.x, a.y, b2x.y)), fold2_qs(dot_qsin(a.x, b2x.y, a.y, b2x.x))); }

// cmul_qsin for a b2x from twiddle2x_qsin, whose y can be -2^31:  where dotsub_qsin negates a factor, it must be a.y
GF31 OVERLOAD cmul_nega_qsin(GF31 a, GF31 b2x) { return U2(fold2(dotsub_qsin(a.x, b2x.x, b2x.y, a.y)), fold2(dot_qsin(a.x, b2x.y, a.y, b2x.x))); }

// Complex mul of a quick signed a by a constant b, 0..M31 (an ordinary GF31 value, its doubled, balanced form is computed at compile time)
GF31 OVERLOAD cmul_const_qsin(GF31 a, GF31 b) { return cmul_qsin(a, twiddle2x(b)); }

// 2 * a * b, a and b in 0..M31.  The four factors are 2 a - M31 and 2 b - M31, whose product is 4 a b;  cmul_qsin halves that.  All are odd, so each sum of two
// products is even as fold2 requires.  csq computes the same factors, so in onePairSq they are free.
GF31 OVERLOAD mul2_cmul(GF31 a, GF31 b) { return cmul_qsin(mul2_qs(a), mul2_qs(b)); }

// mul with (0, 1). (twiddle of tau/4, sqrt(-1) aka "i").
GF31 OVERLOAD mul_t4(GF31 a) { return U2(neg(a.y), a.x); }                                              // GWBUG:  Can caller use a version that does not negate real?

// mul with (2^15, 2^15). (twiddle of tau/8 aka sqrt(i)). Note: 2 * (+/-2^15)^2 == 1 (mod M31).
GF31 OVERLOAD mul_t8(GF31 a) { return U2(shl(sub(a.x, a.y), 15), shl(add(a.x, a.y), 15)); }

// mul with (-2^15, 2^15). (twiddle of 3*tau/8).
GF31 OVERLOAD mul_3t8(GF31 a) { return U2(shl(neg(add(a.x, a.y)), 15), shl(sub(a.x, a.y), 15)); }

// Return a+b and a-b
void OVERLOAD X2_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = add(t, *b); *b = sub(t, *b); }
void OVERLOAD X2_qs_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = add_qs(t, *b); *b = sub_qs(t, *b); }
void OVERLOAD X2_bqs_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = add(t, *b); *b = sub_qs(t, *b); }

// Same as X2(a, mul_t4(b))
void OVERLOAD X2t4_internal(GF31 *a, GF31 *b) { Z31 by = b->y; b->y = sub(a->y, b->x); a->y = add(a->y, b->x); b->x = add(a->x, by); a->x = sub(a->x, by); }

void OVERLOAD X2t4_qs_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = U2(sub_qs(t.x, b->y), add_qs(t.y, b->x)); *b = U2(add_qs(t.x, b->y), sub_qs(t.y, b->x)); }

// Same as X2(a, conjugate(b))
void OVERLOAD X2conjb_internal(GF31 *a, GF31 *b) { GF31 t = *a; a->x = add(a->x, b->x); a->y = sub(a->y, b->y); b->x = sub(t.x, b->x); b->y = add(t.y, b->y); }

void OVERLOAD X2conjb_qs_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = U2(add_qs(t.x, b->x), sub_qs(t.y, b->y)); *b = U2(sub_qs(t.x, b->x), add_qs(t.y, b->y)); }

// Same as X2(a, b), b = mul_t4(b)
void OVERLOAD X2_mul_t4_internal(GF31 *a, GF31 *b) { Z31 by = b->y; b->y = sub(a->x, b->x); a->x = add(a->x, b->x); b->x = sub(by, a->y); a->y = add(a->y, by); }

// Same as X2(a, b), b = mul_t8(b)
void OVERLOAD X2_mul_t8_internal(GF31 *a, GF31 *b) { X2(*a, *b); *b = mul_t8(*b); }

// Same as X2(a, b), b = mul_3t8(b)
void OVERLOAD X2_mul_3t8_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = add(t, *b); t = sub(*b, t); *b = shl(U2(add(t.x, t.y), sub(t.y, t.x)), 15); }

// Same as X2(a, b), b = conjugate(b)
void OVERLOAD X2_conjb_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = add(t, *b); b->x = sub(t.x, b->x); b->y = sub(b->y, t.y); }

void OVERLOAD SWAP_internal(GF31 *a, GF31 *b) { GF31 t = *a; *a = *b; *b = t; }

GF31 OVERLOAD addsub(GF31 a) { return U2(add(a.x, a.y), sub(a.x, a.y)); }
GF31 OVERLOAD foo2(GF31 a, GF31 b) { a = addsub(a); b = addsub(b); return addsub(U2(mul(RE(a), RE(b)), mul(IM(a), IM(b)))); }
GF31 OVERLOAD foo(GF31 a) { return foo2(a, a); }

// Create "quick" routines for compatibility with shufl_and_fft2 and the GF61 data type.

Z31 OVERLOAD addq(Z31 a, Z31 b) { return add(a, b); }
Z31 OVERLOAD subq(Z31 a, Z31 b) { return sub(a, b); }
#if AMDGPU && WAVEFRONT == 32     // RDNA: the plain if/else timed faster on an RX 7900 XTX than the xor form below; wave64 (GCN) and nVidia use that
Z31 OVERLOAD addsubq(Z31 a, Z31 b, u32 lowMe, u32 halfWG) { if (lowMe < halfWG) return addq(a, b); else return subq(a, b); }
#else
// b ^ M31 is M31 - b, so a - b is a + (b ^ M31) mod M31.  The xor mask (0 or M31) is hidden from the optimizer:  otherwise it turns this back
// into a select between b and M31 - b (or into both results and a select) for every element.
Z31 OVERLOAD addsubq(Z31 a, Z31 b, u32 lowMe, u32 halfWG) {
  u32 mask = lowHalf(lowMe, halfWG) ? 0 : M31;
  OPAQUE(mask);
  return addq(a, b ^ mask);
}
#endif
GF31 OVERLOAD addq(GF31 a, GF31 b) { return add(a, b); }
GF31 OVERLOAD subq(GF31 a, GF31 b) { return sub(a, b); }
GF31 OVERLOAD addsubq(GF31 a, GF31 b, u32 lowMe, u32 halfWG) { return U2(addsubq(a.x, b.x, lowMe, halfWG), addsubq(a.y, b.y, lowMe, halfWG)); }
// The 32-bit shufl_and_fft2 passes a multiplier for b, which only FP32 uses
Z31 OVERLOAD addsubMul(Z31 unused, u32 lowMe, u32 halfWG) { return 0; }
Z31 OVERLOAD addsubq(Z31 a, Z31 b, u32 lowMe, u32 halfWG, Z31 mul) { return addsubq(a, b, lowMe, halfWG); }
GF31 OVERLOAD addsubq(GF31 a, GF31 b, u32 lowMe, u32 halfWG, Z31 mul) { return addsubq(a, b, lowMe, halfWG); }

// Quick (unreduced) GF31 arithmetic for the radix-PFA DFTs (fftN.cl).  A Z31q holds a sum of products below 0xFFFFFFFF7FFFFFFF, modM31(u64)'s
// limit, reduced once by modM31.  Structs, so these overloads cannot collide with Z61's / GF61's u64 / ulong2 ones.
typedef struct { u64 v; } Z31q;
typedef struct { Z31q x, y; } GF31q;

Z31q OVERLOAD makeZ31q(u64 v) { Z31q r; r.v = v; return r; }
GF31q OVERLOAD makeGF31q(Z31q x, Z31q y) { GF31q r; r.x = x; r.y = y; return r; }
GF31q OVERLOAD makeGF31q(u64 x, u64 y) { return makeGF31q(makeZ31q(x), makeZ31q(y)); }

// x * c for a constant c (x in 0..M31).  A c above negAbove is folded to (M31 - x) * (M31 - c), which costs a subtract but keeps the product
// below M31 * (M31 - c); otherwise the product is below M31 * c.  The default negAbove of M31/2 keeps every product below M31 * M31/2 < 2^61.
// A caller whose row sums have room passes a larger negAbove (M31 = never fold) to save the subtracts.  The branch is resolved at compile time.
Z31q OVERLOAD mulq(Z31 x, Z31 c, Z31 negAbove) { return makeZ31q(c > negAbove ? (u64)(M31 - x) * (M31 - c) : (u64) x * c); }
Z31q OVERLOAD mulq(Z31 x, Z31 c) { return mulq(x, c, M31 / 2); }
GF31q OVERLOAD mulq(GF31 a, Z31 c, Z31 negAbove) { return makeGF31q(mulq(a.x, c, negAbove), mulq(a.y, c, negAbove)); }
GF31q OVERLOAD mulq(GF31 a, Z31 c) { return mulq(a, c, M31 / 2); }

// acc + x * c, acc unreduced or a Z31.  negAbove as in mulq.
Z31q OVERLOAD madq(Z31 x, Z31 c, Z31q acc, Z31 negAbove) { return makeZ31q(acc.v + mulq(x, c, negAbove).v); }
Z31q OVERLOAD madq(Z31 x, Z31 c, Z31 acc, Z31 negAbove) { return makeZ31q(acc + mulq(x, c, negAbove).v); }
GF31q OVERLOAD madq(GF31 a, Z31 c, GF31q acc, Z31 negAbove) { return makeGF31q(madq(a.x, c, acc.x, negAbove), madq(a.y, c, acc.y, negAbove)); }
GF31q OVERLOAD madq(GF31 a, Z31 c, GF31 acc, Z31 negAbove) { return makeGF31q(madq(a.x, c, acc.x, negAbove), madq(a.y, c, acc.y, negAbove)); }
Z31q OVERLOAD madq(Z31 x, Z31 c, Z31q acc) { return madq(x, c, acc, M31 / 2); }
Z31q OVERLOAD madq(Z31 x, Z31 c, Z31 acc) { return madq(x, c, acc, M31 / 2); }
GF31q OVERLOAD madq(GF31 a, Z31 c, GF31q acc) { return madq(a, c, acc, M31 / 2); }
GF31q OVERLOAD madq(GF31 a, Z31 c, GF31 acc) { return madq(a, c, acc, M31 / 2); }

// a + b and a - b.  subq adds M31 * 2^32, a multiple of M31:  the caller keeps b <= M31 * 2^32 and both results below 0xFFFFFFFF7FFFFFFF.
Z31q OVERLOAD addq(Z31q a, Z31q b) { return makeZ31q(a.v + b.v); }
Z31q OVERLOAD subq(Z31q a, Z31q b) { return makeZ31q(a.v + ((u64) M31 << 32) - b.v); }
GF31q OVERLOAD addq(GF31q a, GF31q b) { return makeGF31q(addq(a.x, b.x), addq(a.y, b.y)); }
GF31q OVERLOAD subq(GF31q a, GF31q b) { return makeGF31q(subq(a.x, b.x), subq(a.y, b.y)); }

// Signed differences for the radix-PFA DFTs, from X2_bqs.  mulq_qsin / madq_qsin multiply such a difference by a signed constant (balanced, |c| <= M31/2) with a signed 32x32 -> 64 multiply
// (IMAD.WIDE on nVidia, v_mad_i64_i32 on AMD):  |x * c| <= M31 * |c|, and the sum is a signed GF31q in two's complement.  The caller adds
// a multiple of M31, at least the sum's magnitude, to the other operand once (into the shared base), so that addq(a, b) and subqs(a, b)
// = a - b are both in 0..0xFFFFFFFF7FFFFFFF.
Z31q OVERLOAD mulq_qsin(Z31 x, i32 c) { return makeZ31q((u64) ((i64) (i32) x * c)); }
Z31q OVERLOAD madq_qsin(Z31 x, i32 c, Z31q acc) { return makeZ31q(acc.v + (u64) ((i64) (i32) x * c)); }
GF31q OVERLOAD mulq_qsin(GF31 a, i32 c) { return makeGF31q(mulq_qsin(a.x, c), mulq_qsin(a.y, c)); }
GF31q OVERLOAD madq_qsin(GF31 a, i32 c, GF31q acc) { return makeGF31q(madq_qsin(a.x, c, acc.x), madq_qsin(a.y, c, acc.y)); }
Z31q OVERLOAD subqs(Z31q a, Z31q b) { return makeZ31q(a.v - b.v); }
GF31q OVERLOAD subqs(GF31q a, GF31q b) { return makeGF31q(subqs(a.x, b.x), subqs(a.y, b.y)); }

// Hides a row's partial sum from the optimizer.  Without it, NVVM (LLVM's reassociation) adds a row's products together first and the shared
// base (cbase) after, as a separate 64-bit add per row, instead of keeping the base as the first IMAD.WIDE's addend.  Likewise for u0 + K:
// without it, NVVM multiplies with u0 as the addend and adds K after, as a separate 64-bit add.
GF31q OVERLOAD opaque(GF31q a) { OPAQUE_U64(a.x.v); OPAQUE_U64(a.y.v); return a; }

Z31 OVERLOAD modM31(Z31q a) { return modM31(a.v); }
GF31 OVERLOAD modM31(GF31q a) { return U2(modM31(a.x), modM31(a.y)); }

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

// a + b and a - b for the sums that feed the multiplies of csqq and the cmuls.  sm_120 has a 64-bit add (IADD.64), but it takes a slot on both
// integer pipes; a 32-bit add and an add with carry each go to whichever pipe is free.  Not for the butterflies:  there this was slower
// on a 5080 (tailSquareGF61 grew by 17% in instructions).
#if HAS_PTX >= 1200
Z61 OVERLOAD add32x2(Z61 a, Z61 b) {
  uint2 x = as_uint2(a), y = as_uint2(b), r;
  __asm("add.cc.u32  %0, %2, %4;\n\t"
        "addc.u32    %1, %3, %5;" : "=&r"(r.x), "=r"(r.y) : "r"(x.x), "r"(x.y), "r"(y.x), "r"(y.y));
  return as_ulong(r);
}
Z61 OVERLOAD sub32x2(Z61 a, Z61 b) {
  uint2 x = as_uint2(a), y = as_uint2(b), r;
  __asm("sub.cc.u32  %0, %2, %4;\n\t"
        "subc.u32    %1, %3, %5;" : "=&r"(r.x), "=r"(r.y) : "r"(x.x), "r"(x.y), "r"(y.x), "r"(y.y));
  return as_ulong(r);
}
#else
Z61 OVERLOAD add32x2(Z61 a, Z61 b) { return a + b; }
Z61 OVERLOAD sub32x2(Z61 a, Z61 b) { return a - b; }
#endif

Z61 OVERLOAD make_Z61(i32 a) { return (Z61) optional_addM61((i64) a); }           // Handles all values of a
Z61 OVERLOAD make_Z61(i64 a) { return (Z61) optional_addM61(a); }                 // a must be in range of -M61 .. M61-1
Z61 OVERLOAD make_Z61(u32 a) { return (Z61) (a); }                                // Handles all values of a
Z61 OVERLOAD make_Z61(u64 a) { return (Z61) (a); }                                // a must be in range of 0 .. M61-1

// Philosophy: This Z61/GF61 implementation uses faster, sloppier mod M61 reduction where the end result is in the range 0..M61+epsilon.
// This implementation also handles subtractions by adding enough M61s to make a value positive.  This allows us to always deal with positive intermediate results.
// However, a long string of subtracts (example, fft8 does 3 subtracts before mod M61 will be better off using the quick routines and negative intermediate results).
// The mul routine (and csq and cmul) must use only positive values as __int128 multiply is very slow.

u64 OVERLOAD get_Z61(Z61 a) { Z61 m = a - M61; return (m & (Z61) 0x8000000000000000u) ? a : m; }        // Get value in range 0 to M61-1
i64 OVERLOAD get_balanced_Z61(Z61 a) { return (hi32(a) >= 0x10000000) ? (i64)(a - M61) : (i64)a; }  // Get balanced value in range -M61/2 to M61/2

// Internal routine to bring Z61 value into the range 0..M61+epsilon
Z61 OVERLOAD modM61(Z61 a) {
#if HAS_PTX >= 1200
  // (a & M61) + (a >> 61) with top = a >> 61:  the high word less top << 29 is hi + top * 0xE0000000 (mod 2^32), so a shift, an add with
  // carry out, and an IMAD with carry in.  On sm_120 that is one ALU op, one FMA-pipe op and one that issues on either pipe, instead of an
  // AND and the add of top bits on the ALU pipe.  Slower on TitanV (up to 2.5%):  ptxas does better there with plain code it can merge.
  uint2 r = as_uint2(a);
  u32 top;
  __asm("shr.b32     %2, %1, 29;\n\t"
        "add.cc.u32  %0, %0, %2;\n\t"
        "madc.lo.u32 %1, %2, 3758096384, %1;" : "+r"(r.x), "+r"(r.y), "=r"(top));
  return as_ulong(r);
#else
  return (a & M61) + (a >> 61);
#endif
}
GF61 OVERLOAD modM61(GF61 a) { return U2(modM61(a.x), modM61(a.y)); }
// get_balanced_Z61(modM61(a)) without get_balanced_Z61's compare and selects: reduce a + 2^60 and take 2^60 off again (both only touch the
// high word).  Gives -2^60..2^60+epsilon, the right representative for any value well inside -M61/2..M61/2.  a must be below 2^63 - 2^60.
// Cheaper than get_balanced_Z61 only when the modM61 is needed anyway.
i64 OVERLOAD balancedModM61(Z61 a) { return (i64) modM61(a + ((u64) 1 << 60)) - ((i64) 1 << 60); }
// Internal routine to negate a value by adding the specified number of M61s -- no mod M61 reduction
Z61 OVERLOAD neg(Z61 a, const u32 m61_count) { return m61_count * M61 - a; }
GF61 OVERLOAD neg(GF61 a, const u32 m61_count) { return U2(neg(a.x, m61_count), neg(a.y, m61_count)); }

Z61 OVERLOAD add(Z61 a, Z61 b) { return modM61(a + b); }
GF61 OVERLOAD add(GF61 a, GF61 b) { return U2(add(a.x, b.x), add(a.y, b.y)); }

Z61 OVERLOAD sub(Z61 a, Z61 b) { return modM61(a + neg(b, 2)); }
GF61 OVERLOAD sub(GF61 a, GF61 b) { return U2(sub(a.x, b.x), sub(a.y, b.y)); }

Z61 OVERLOAD neg(Z61 a) { return modM61(neg(a, 2)); }                // GWBUG: Examine all callers to see if neg call can be avoided
GF61 OVERLOAD neg(GF61 a) { return U2(neg(a.x), neg(a.y)); }

// Make a value less negative.  Caller uses this to allow future "quick" calls.  This routine either adds m61_count*M61 to a if it is negative
// or does modM61 if that's cheaper.  On TitanV, modM61 is cheaper.  On RTX 5080, optional_add is cheaper.
// fft8_16a and fft8_16b call this on -2-..2+ values with a m61_count of 2 -- expecting a return in the range 0-..2+.  modM61 needs to add
// (m61_count+1)*M61 to guarantee a positive value to reduce (and the input's upper bound plus m61_count+1 must stay below 8 M61s).  The 0..1+
// returned range is a subset of the range the caller is expecting.
Z61 OVERLOAD lessneg(Z61 a, const u32 m61_count) { return HAS_PTX >= 1200 ? (Z61) optional_add((i64) a, m61_count * M61) : modM61(a + (m61_count + 1) * M61); }
GF61 OVERLOAD lessneg(GF61 a, const u32 m61_count) { return U2(lessneg(a.x, m61_count), lessneg(a.y, m61_count)); }

// Assumes k reduced mod 61.
Z61 OVERLOAD shr(Z61 a, u32 k) { return (a >> k) + ((a << (61 - k)) & M61); }            // Return range 0..M61+2^(61-k), can handle 64-bit inputs but small k is big epsilon
GF61 OVERLOAD shr(GF61 a, u32 k) { return U2(shr(a.x, k), shr(a.y, k)); }
Z61 OVERLOAD shl(Z61 a, u32 k) { return shr(a, 61 - k); }                                // Return range 0..M61+2^k, can handle 64-bit inputs but large k yields big epsilon
//Z61 OVERLOAD shl(Z61 a, u32 k) { return modM61(a << k) + ((a >> (64 - k)) << 3); }     // Return range 0..M61+2^k, can handle 64-bit inputs but large k is big epsilon
//Z61 OVERLOAD shl(Z61 a, u32 k) { return modM61((a << k) + ((a >> (64 - k)) << 3)); }   // Return range 0..M61+epsilon, input must be M61+epsilon a full 62-bit value can overflow
GF61 OVERLOAD shl(GF61 a, u32 k) { return U2(shl(a.x, k), shl(a.y, k)); }

// Exact versions of shr/shl:  the true 61-bit rotate, result 0..M61, no epsilon.  The input MUST be fully reduced
// (0..M61) -- unlike shr/shl these do not tolerate a redundant input, and are wrong by the excess when given one.
// (a >> k) covers bits 0..60-k and ((a << (61-k)) & M61) covers bits 61-k..60, so the two are disjoint and can be
// OR'd instead of added.  That drops the 64-bit carry propagation (IADD3.cc + IMAD.X on nVidia before Blackwell,
// v_add_co + v_addc on AMD) and lets the compiler fold the high word's M61 mask into the combine as one
// three-input logic op (LOP3 / v_and_or_b32).  Counted in SASS: 7 instructions vs shr/shl's 8 on sm_70 through
// sm_90, and 7 vs 7 on sm_120, where the add is a single IADD.64 -- and there the OR form trades that dual-pipe
// IADD for an ALU-pipe-only LOP3, which measured slower, so make_weightedZ31/61 do not use these on Blackwell.
Z61 OVERLOAD shrExact(Z61 a, u32 k) { return (a >> k) | ((a << (61 - k)) & M61); }
GF61 OVERLOAD shrExact(GF61 a, u32 k) { return U2(shrExact(a.x, k), shrExact(a.y, k)); }
Z61 OVERLOAD shlExact(Z61 a, u32 k) { return shrExact(a, 61 - k); }
GF61 OVERLOAD shlExact(GF61 a, u32 k) { return U2(shlExact(a.x, k), shlExact(a.y, k)); }

// make_weightedZ61(w, k) == shlExact(make_Z61(w), k):  apply an NTT weight of 2^k to a balanced integer word.
// Fusing the two allows some optimizations.  For w < 0, w + M61 is exactly (u32) w - 1 in the low word and
// 0x1fffffff in the high word, so make_Z61(i32) collapses to a sign broadcast, an add and an AND -- no compare
// and no selects.  For a 64-bit word the same identity is w - (w < 0) = w + (w >> 63), then one AND; the AND is
// needed only by the >> half, since ((w + sign) << k) & M61 does not depend on the input's bits 61..63.
// Counted in carryFused's own SASS, not estimated:  the PTX -v 10 dumps, reassembled with ptxas, with W=512 so
// that a thread holds 16 words and every opcode delta comes out a multiple of 16.  Per word the i64 form drops
// make_Z61's ISETP and optional_addM61's two SELs, and the shift's IADD3.X + IMAD.X carry pair, for two LOP3 and
// a LEA.HI.SX32 sign-broadcast pair:  3 instructions per word.  FFT3161 at 512:7:512 applies both a Z31 and a
// Z61 weight to every word and goes 4904 -> 4840 on sm_70, with registers unchanged and no spilling.  sm_75 saves
// the same 64, sm_80/86/89 save 56, and sm_90 24 -- that last figure from the sm_70 PTX reassembled for sm_90, so
// indicative only, as carryfused.cl has a HAS_PTX >= 900 gate a native build would take.  The i32 form (FFT61
// only) saves 4 per word, as it also loses the i32->Z61 widening.
//
// The optimization does not pay on Blackwell, hence the HAS_PTX >= 1200 branches, which is the old code.  Non-nVidia
// GPUs also use the old code as noisy Radeon Pro VII timings showed no gains.  Besides, Radeon Pro VII only uses
// FP64 FFTs.
Z61 OVERLOAD make_weightedZ61(i32 w, u32 k) {
  if (HAS_PTX >= 1200) { return shl(make_Z61(w), k); }                           // Blackwell
  if (!HAS_PTX) { return shl(make_Z61(w), k); }                                  // Not an nVidia GPU
  u32 sign = (u32) (w >> 31);                                                    // 0 or 0xffffffff
  return shlExact(make_u64(sign & 0x1fffffff, (u32) w + sign), k);               // == make_Z61(w), three 32-bit ops
}
Z61 OVERLOAD make_weightedZ61(i64 w, u32 k) {                                    // w must be in range -M61 .. M61-1
  if (HAS_PTX >= 1200) { return shl(make_Z61(w), k); }                           // Blackwell
  if (!HAS_PTX) { return shl(make_Z61(w), k); }                                  // Not an nVidia GPU
  return shlExact(((Z61) w + (Z61) (w >> 63)) & M61, k);
}
GF61 OVERLOAD make_weightedZ61(int2 w, u32 k0, u32 k1) { return U2(make_weightedZ61(w.x, k0), make_weightedZ61(w.y, k1)); }
GF61 OVERLOAD make_weightedZ61(long2 w, u32 k0, u32 k1) { return U2(make_weightedZ61(w.x, k0), make_weightedZ61(w.y, k1)); }

// Maybe we can make shl faster
Z61 OVERLOAD shl30(Z61 a) {
#if TRY_SHL30 && HAS_PTX >= 320        // shf instruction requires sm_32 support or higher
  uint2 b = as_uint2(a);
  uint2 r, tmp;
  __asm("shf.r.clamp.b32 %0, %4, %5, 31;\n\t"                   // High 32 bits (wrap to LSW)
        "shr.b32         %1, %5, 31;\n\t"                       // This is needed unless we can assume highest bit is zero (wrap to MSW)
        "and.b32         %2, %4, 2147483647;\n\t"               // Low 31 bits
        "shr.b32         %3, %2, 2;\n\t"                        // Shift left 30 (29 bits end up in MSW)
        "shl.b32         %2, %2, 30;\n\t"                       // Shift left 30 (2 bits end up in LSW)
        "add.cc.u32      %0, %0, %2;\n\t"
        "addc.u32        %1, %1, %3;"                           // Use if highest bit may not be zero
      //"addc.u32        %1, 0, %3;"                            // Use if highest bit is assumed to be zero
        : "=r"(r.x), "=r"(r.y), "=r"(tmp.x), "=r"(tmp.y) : "r"(b.x), "r"(b.y) : );
  return as_ulong(r);
#else
  return shl(a, 30);
#endif
}
GF61 OVERLOAD shl30(GF61 a) { return U2(shl30(a.x), shl30(a.y)); }

// Maybe we can make shl faster
Z61 OVERLOAD shl31(Z61 a) {
#if TRY_SHL31 && HAS_PTX >= 320        // shf instruction requires sm_32 support or higher
  uint2 b = as_uint2(a);
  uint2 r, tmp;
  __asm("shf.r.clamp.b32 %0, %4, %5, 30;\n\t"                   // High 32 bits (wrap to LSW)
      //"shr.b32         %1, %5, 30;\n\t"                       // Assume highest 2 bits are zero (wrap to MSW)
        "and.b32         %2, %4, 1073741823;\n\t"               // Low 30 bits
        "shr.b32         %3, %2, 1;\n\t"                        // Shift left 31 (29 bits end up in MSW)
        "shl.b32         %2, %2, 31;\n\t"                       // Shift left 31 (1 bit ends up in LSW)
        "add.cc.u32      %0, %0, %2;\n\t"
      //"addc.u32        %1, %1, %3;"                           // Use if highest 2 bits may not be zero
        "addc.u32        %1, 0, %3;"
        : "=r"(r.x), "=r"(r.y), "=r"(tmp.x), "=r"(tmp.y) : "r"(b.x), "r"(b.y) : );
  return as_ulong(r);
#else
  return shl(a, 31);
#endif
}
GF61 OVERLOAD shl31(GF61 a) { return U2(shl31(a.x), shl31(a.y)); }

u64 OVERLOAD weakModM61(u128 a, u32 num_bits) {
// Funnel shifts plus a 32-bit carry chain in one asm block, so ptxas neither builds register pairs for 64-bit adds (IADD.64, which on
// sm_120 takes a slot on both the ALU and FMA pipes, plus zero-filling moves) nor splits a << 3 into shift + or:  5 instructions for
// <= 125 bits, 7 for 128 bits.  The carry-chain adds can issue on either pipe.
#if HAS_PTX >= 320        // shf instruction requires sm_32 support or higher
  uint2 l = as_uint2(u128_lo64(a));
  uint2 h = as_uint2(u128_hi64(a));
  uint2 r;
  if (num_bits <= 125) {          // (a & M61) + (a >> 61); a >> 61 fits in 64 bits.  Caller insures the sum does not overflow.
    __asm("{.reg .u32 f0, f1, m;\n\t"
          "shf.l.clamp.b32 f0, %3, %4, 3;\n\t"       // bits 61..92 of a
          "shf.l.clamp.b32 f1, %4, %5, 3;\n\t"       // bits 93..124
          "and.b32         m, %3, 536870911;\n\t"    // bits 32..60
          "add.cc.u32      %0, %2, f0;\n\t"
          "addc.u32        %1, m, f1;}"
          : "=r"(r.x), "=r"(r.y) : "r"(l.x), "r"(l.y), "r"(h.x), "r"(h.y));
  } else {                        // (a & M61) + ((a >> 61) & M61) + (a >> 122):  max value is 2*M61 + 63
    __asm("{.reg .u32 f0, f1, m, t;\n\t"
          "shf.l.clamp.b32 f0, %3, %4, 3;\n\t"       // bits 61..92 of a
          "shf.l.clamp.b32 f1, %4, %5, 3;\n\t"       // bits 93..124
          "shr.b32         t, %5, 26;\n\t"           // bits 122..127
          "and.b32         m, %3, 536870911;\n\t"    // bits 32..60
          "and.b32         f1, f1, 536870911;\n\t"   // bits 93..121
          "add.cc.u32      %0, %2, f0;\n\t"
          "addc.u32        %1, m, f1;\n\t"
          "add.cc.u32      %0, %0, t;\n\t"
          "addc.u32        %1, %1, 0;}"
          : "=r"(r.x), "=r"(r.y) : "r"(l.x), "r"(l.y), "r"(h.x), "r"(h.y));
  }
  return as_ulong(r);
#elif METAL_BACKEND
  // Avoid 64-bit shifts across 32-bit register pairs on Apple Silicon GPUs
  uint2 l = as_uint2(u128_lo64(a)), h = as_uint2(u128_hi64(a));
  u32 f0 = (h.x << 3) | (l.y >> 29), f1 = (h.y << 3) | (h.x >> 29);
  u64 lo61 = as_ulong((uint2)(l.x, l.y & 0x1FFFFFFFu));
  if (num_bits <= 125) return lo61 + as_ulong((uint2)(f0, f1));
  return lo61 + as_ulong((uint2)(f0, f1 & 0x1FFFFFFFu)) + (h.y >> 26);

#elif AMDGPU && defined(__has_builtin) && __has_builtin(__builtin_amdgcn_alignbit)
  // The same sums with a >> 61 from two funnel shifts of the 32-bit halves (v_alignbit_b32) instead of a 64-bit shift (v_lshlrev_b64,
  // slower than a 32-bit op on RDNA3), a 32-bit shift and an or
  uint2 l = as_uint2(u128_lo64(a)), h = as_uint2(u128_hi64(a));
  u32 f0 = __builtin_amdgcn_alignbit(h.x, l.y, 29), f1 = __builtin_amdgcn_alignbit(h.y, h.x, 29);    // bits 61..92, 93..124
  u64 lo61 = as_ulong((uint2)(l.x, l.y & 0x1FFFFFFF));
  if (num_bits <= 125) return lo61 + as_ulong((uint2)(f0, f1));
  return lo61 + as_ulong((uint2)(f0, f1 & 0x1FFFFFFF)) + (h.y >> 26);
#else
  u64 lo = u128_lo64(a), hi = u128_hi64(a);
  u64 lo61 = lo & M61;                                  // Max value is M61
  if (num_bits <= 125) {
     hi = (hi << 3) + (lo >> 61);
     return lo61 + hi;                                  // Caller must insure this does not overflow
  } else {
     u64 hi61 = ((hi << 3) + (lo >> 61)) & M61;         // Max value is M61
     return lo61 + hi61 + (hi >> 58);                   // Max value is 2*M61 + epsilon
  }
#endif
}

// weakModM61(a / 8, 125) for a multiple of 8:  a / 8 = hi * 2^61 + (lo >> 3), so the result is hi + (lo >> 3) -- bit for bit what the 125-bit
// weakModM61 returns for a / 8, without its AND.  A product has the form when one factor is a constant or table value stored times 8 (below
// 2^61 before the shift, so nothing is lost).  Idea from cphysics2001's scaledot fork and Mark Rose's pull #201.
u64 OVERLOAD weakModM61x8(u128 a) {
#if HAS_PTX >= 320        // shf instruction requires sm_32 support or higher
  uint2 l = as_uint2(u128_lo64(a));
  uint2 h = as_uint2(u128_hi64(a));
  uint2 r;
  __asm("{.reg .u32 f0, f1;\n\t"
        "shf.r.clamp.b32 f0, %2, %3, 3;\n\t"       // bits 3..34 of a
        "shr.b32         f1, %3, 3;\n\t"           // bits 35..63
        "add.cc.u32      %0, %4, f0;\n\t"
        "addc.u32        %1, %5, f1;}"
        : "=r"(r.x), "=r"(r.y) : "r"(l.x), "r"(l.y), "r"(h.x), "r"(h.y));
  return as_ulong(r);
#elif AMDGPU && defined(__has_builtin) && __has_builtin(__builtin_amdgcn_alignbit)
  uint2 l = as_uint2(u128_lo64(a));
  return u128_hi64(a) + as_ulong((uint2)(__builtin_amdgcn_alignbit(l.y, l.x, 3), l.y >> 3));
#elif METAL_BACKEND
  uint2 l = as_uint2(u128_lo64(a));
  return u128_hi64(a) + as_ulong((uint2)((l.y << 29) | (l.x >> 3), l.y >> 3));
#else
  return u128_hi64(a) + (u128_lo64(a) >> 3);
#endif
}
// A constant below 2^61, times 8 for weakModM61x8
#define X8(c) ((u64) (c) << 3)

// weakModM61(a / 4, 125) for a multiple of 4 below 2^126:  a / 4 = hi * 2^62 + (lo >> 2), so the result is 2 * hi + (lo >> 2), 0..2^63.6.  One
// instruction more than weakModM61x8 and one less than weakModM61(a, 125) on NVIDIA.  For twiddles stored times 4 (CMUL61, see cmul4).
u64 OVERLOAD weakModM61x4(u128 a) {
#if HAS_PTX >= 320        // shf instruction requires sm_32 support or higher.  Hi << 1 by a funnel shift:  ptxas makes it a LEA plus LEA.HI.X
  uint2 l = as_uint2(u128_lo64(a));
  uint2 h = as_uint2(u128_hi64(a));
  uint2 r;
  __asm("{.reg .u32 f0, f1, g0, g1;\n\t"
        "shf.r.clamp.b32 f0, %2, %3, 2;\n\t"       // bits 2..33 of a
        "shr.b32         f1, %3, 2;\n\t"           // bits 34..63
        "shf.l.clamp.b32 g1, %4, %5, 1;\n\t"
        "shl.b32         g0, %4, 1;\n\t"
        "add.cc.u32      %0, g0, f0;\n\t"
        "addc.u32        %1, g1, f1;}"
        : "=r"(r.x), "=r"(r.y) : "r"(l.x), "r"(l.y), "r"(h.x), "r"(h.y));
  return as_ulong(r);
#else                     // On gfx906 the 64-bit shifts take fewer instructions than funnel shifts of the halves
  return (u128_hi64(a) << 1) + (u128_lo64(a) >> 2);
#endif
}
// A constant below 2^61, times 4 for weakModM61x4
#define X4(c) ((u64) (c) << 2)

// Returns a * b not modded by M61.  Max value of result depends on the m61_counts of the inputs.
// Let n = (a_m61_count - 1) * (b_m61_count - 1).  This is the maximum value in the highest 6 bits of a * b.
// If n <= 6 result will be at most (n+1)*M61+epsilon.
// If n > 6 result will be at most 2*M61+epsilon.
Z61 OVERLOAD weakMul(Z61 a, Z61 b, const u32 a_m61_count, const u32 b_m61_count) {
#if METAL_BACKEND
  // For inputs < 2*M61 (< 2^62), 31-bit + 31-bit uint split uses 3 zero-extended 32x32->64 products
  // and folds (a1*b1)*2^62 == 2*(a1*b1) mod M61 directly without 128-bit carry chains.
  if (a_m61_count == 2 && b_m61_count == 2) {
    u32 a0 = (u32)a & 0x7FFFFFFFu, a1 = (u32)(a >> 31);
    u32 b0 = (u32)b & 0x7FFFFFFFu, b1 = (u32)(b >> 31);
    u64 p0 = (u64)a0 * b0;
    u64 p1 = (u64)a0 * b1 + (u64)a1 * b0;
    u64 p2 = ((u64)a1 * b1) << 1;
    u64 p1_mod = ((u64)(p1 & 0x3FFFFFFFu) << 31) + (p1 >> 30);
    u64 s = (p0 & M61) + (p0 >> 61) + p1_mod + p2;
    return (s & M61) + (s >> 61);
  }
#endif
  u128 ab = (a_m61_count + b_m61_count <= 9) ? mul64s(a, b) : mul64(a, b);                               // Max value is (a_m61_count - 1) * (b_m61_count - 1) * M61^2 + epsilon
  if ((a_m61_count - 1) * (b_m61_count - 1) <= 6) {
    return weakModM61(ab, 125);                         // Max value is ((a_m61_count - 1) * (b_m61_count - 1) + 1) * M61 + epsilon
  } else {
    return weakModM61(ab, 128);                         // Max value is 2*M61 + epsilon
  }
}
Z61 OVERLOAD weakMulAdd(Z61 a, Z61 b, u64 c, const u32 a_m61_count, const u32 b_m61_count) {
  u128 ab = (a_m61_count + b_m61_count <= 9) ? mad64s(a, b, c) : mad64(a, b, c);  // Max value is (a_m61_count - 1) * (b_m61_count - 1) * M61^2 + epsilon
  if ((a_m61_count - 1) * (b_m61_count - 1) <= 6) {
    return weakModM61(ab, 125);                         // Max value is ((a_m61_count - 1) * (b_m61_count - 1) + 1) * M61 + epsilon
  } else {
    return weakModM61(ab, 128);                         // Max value is 2*M61 + epsilon
  }
}
Z61 OVERLOAD weakMulAdd(Z61 a, Z61 b, u128 c, const u32 a_m61_count, const u32 b_m61_count) {  // Max c value assumed to be 2*M61^2+epsilon
  u128 ab = (a_m61_count + b_m61_count <= 9) ? mad64s(a, b, c) : mad64(a, b, c);  // Max value is ((a_m61_count - 1) * (b_m61_count - 1) + 2) * M61^2 + epsilon
  if ((a_m61_count - 1) * (b_m61_count - 1) + 2 <= 6) {
    return weakModM61(ab, 125);                         // Max value is ((a_m61_count - 1) * (b_m61_count - 1) + 3) * M61 + epsilon
  } else {
    return weakModM61(ab, 128);                         // Max value is 2*M61 + epsilon
  }
}

Z61 OVERLOAD mul(Z61 a, Z61 b) { return modM61(weakMul(a, b, 2, 2)); }
GF61 OVERLOAD mul(GF61 a, Z61 b) { return U2(mul(a.x, b), mul(a.y, b)); }    // Both components times a scalar

// Not named fma(): declaring a user overload of fma() hides the OpenCL builtin
// fma(float,float,float), so in a build with both FFT_FP32 and NTT_GF61 the float call sites
// (chainMul4() in fftbase.cl, for one) resolve to this overload instead, convert their float
// arguments to ulong, and return ulong2 where float2 is expected. This overload has no call
// sites, so the name is free to change.
Z61 OVERLOAD fmaZ61(Z61 a, Z61 b, Z61 c) { return modM61(weakMulAdd(a, b, c, 2, 2)); }

// Multiply by 2
Z61 OVERLOAD mul2(Z61 a) { return add(a, a); }
GF61 OVERLOAD mul2(GF61 a) { return U2(mul2(a.x), mul2(a.y)); }

// Return conjugate of a
GF61 OVERLOAD conjugate(GF61 a) { return U2(a.x, neg(a.y)); }

// Complex square. Uses (a + i*b)^2 == ((a+b)*(a-b) + i*2*a*b).
GF61 OVERLOAD csqq(GF61 a, u32 x_m61_count, u32 y_m61_count) {
  if (x_m61_count + y_m61_count >= 9) { a = modM61(a), x_m61_count = 2, y_m61_count = 2; }  // This used to be a recursive call to csqq, but then CUDA compiler won't inline
  Z61 re = weakMul(add32x2(a.x, a.y), add32x2(a.x, neg(a.y, y_m61_count)), x_m61_count + y_m61_count - 1, x_m61_count + y_m61_count);
  Z61 im = (x_m61_count <= y_m61_count) ? weakMul(a.x + a.x, a.y, x_m61_count + x_m61_count - 1, y_m61_count) :
                                          weakMul(a.x, a.y + a.y, x_m61_count, y_m61_count + y_m61_count - 1);
  return U2(re, im);
}
GF61 OVERLOAD csqq(GF61 a, const u32 m61_count) { return csqq(a, m61_count, m61_count); }
GF61 OVERLOAD csq(GF61 a, const u32 x_m61_count, const u32 y_m61_count) { return modM61(csqq(a, x_m61_count, y_m61_count)); }
GF61 OVERLOAD csq(GF61 a, const u32 m61_count) { return csq(a, m61_count, m61_count); }
GF61 OVERLOAD csq(GF61 a) { return csq(a, 2); }

// a^2 + c
GF61 OVERLOAD csqaq(GF61 a, GF61 c, u32 x_m61_count, u32 y_m61_count) {
  if (x_m61_count + y_m61_count >= 9) { a = modM61(a), x_m61_count = 2, y_m61_count = 2; }  // This used to be a recursive call to csqaq, but then CUDA compiler won't inline
  Z61 re = weakMulAdd(a.x + a.y, a.x + neg(a.y, y_m61_count), c.x, x_m61_count + y_m61_count - 1, x_m61_count + y_m61_count);
  Z61 im = (x_m61_count <= y_m61_count) ? weakMulAdd(a.x + a.x, a.y, c.y, x_m61_count + x_m61_count - 1, y_m61_count) :
                                          weakMulAdd(a.x, a.y + a.y, c.y, x_m61_count, y_m61_count + y_m61_count - 1);
  return U2(re, im);
}
GF61 OVERLOAD csqaq(GF61 a, GF61 c, const u32 m61_count) { return csqaq(a, c, m61_count, m61_count); }

// -a^2 + c, quick.  -(x + i*y)^2 = (y + x)*(y - x) - i*2xy: one neg(x) serves both products, so this costs what csqaq does.
GF61 OVERLOAD csqnaq(GF61 a, GF61 c, u32 x_m61_count, u32 y_m61_count) {
  if (x_m61_count + y_m61_count >= 9) { a = modM61(a), x_m61_count = 2, y_m61_count = 2; }
  Z61 negx = neg(a.x, x_m61_count);                                   // M61-..x_m61_count*M61
  Z61 re = weakMulAdd(a.y + a.x, a.y + negx, c.x, x_m61_count + y_m61_count - 1, x_m61_count + y_m61_count);
  Z61 im = weakMulAdd(negx, a.y + a.y, c.y, x_m61_count + 1, y_m61_count + y_m61_count - 1);
  return U2(re, im);
}
GF61 OVERLOAD csqnaq(GF61 a, GF61 c, const u32 m61_count) { return csqnaq(a, c, m61_count, m61_count); }
GF61 OVERLOAD csqa(GF61 a, GF61 c, const u32 x_m61_count, const u32 y_m61_count) { return modM61(csqaq(a, c, x_m61_count, y_m61_count)); }
GF61 OVERLOAD csqa(GF61 a, GF61 c, const u32 m61_count) { return csqa(a, c, m61_count, m61_count); }
GF61 OVERLOAD csqa(GF61 a, GF61 c) { return csqa(a, c, 2); }

// Complex mul
#if 1
// cmul given b.x and b's two Karatsuba terms pre = (b.y - b.x, -(b.y + b.x)) as 0..pre_m61_count-1 times M61 plus epsilon.  The GF61 twiddle
// tables store them reduced (pre_m61_count = 2, see tabMul); cmul makes them with neg(), which leaves 0..3+ (pre_m61_count = 4).
GF61 OVERLOAD cmulPre(GF61 a, Z61 bx, GF61 pre, const u32 pre_m61_count) {
  u128 k1 = mul64s(bx, add32x2(a.x, a.y));                    // max value is 2*M61^2+epsilon
  Z61 k1k2 = weakMulAdd(a.x, pre.x, k1, 2, pre_m61_count);    // max value is 4*M61+epsilon with pre_m61_count = 2, 6*M61+epsilon with 4
  Z61 k1k3 = weakMulAdd(a.y, pre.y, k1, 2, pre_m61_count);
  return U2(modM61(k1k3), modM61(k1k2));
}
GF61 OVERLOAD cmul(GF61 a, GF61 b) { return cmulPre(a, b.x, U2(b.y + neg(b.x, 2), neg(b.y + b.x, 3)), 4); }
// cmulPre with b.x and the two terms each stored times 8 (and below M61 before that):  the same sums times 8, reduced by weakModM61x8.  Same
// results and ranges as cmulPre with pre_m61_count = 2.  The products need the full mul64:  bx8 is not small enough for mul64s.
GF61 OVERLOAD cmulPre8(GF61 a, Z61 bx8, GF61 pre8) {
  u128 k1 = mul64(bx8, add32x2(a.x, a.y));                    // max value is 8 * (2*M61^2+epsilon)
  Z61 k1k2 = weakModM61x8(mad64(a.x, pre8.x, k1));            // max value is 4*M61+epsilon
  Z61 k1k3 = weakModM61x8(mad64(a.y, pre8.y, k1));
  return U2(modM61(k1k3), modM61(k1k2));
}
// cmulPre with b.x and the two terms each stored times 4 (and below M61 before that) and a doubled:  the sums are 8 times
// cmulPre's, so the cheap x8 reduction hi + (lo >> 3) applies while the factors stay small enough for mul64s and mad64s (cheaper on AMD).
// From Mark Rose's pull #201.  Bounds for a.x, a.y <= M61+7:  2 a.x + 4 K < 2^64; 2 (a.x + a.y) can pass 2^63, but its high word is then
// 2^31 with a low word <= 24, which keeps mul64s's middle sum below 2^64 (the high word of 4 b.x is below 2^31); each sum is below 2^127;
// the reduction is below 2^63 + 2^61.  The reduction is plain C:  on gfx906 one 64-bit shift takes fewer instructions than funnel shifts.
GF61 OVERLOAD cmulPre4(GF61 a, Z61 bx4, GF61 pre4) {
  Z61 x2 = a.x + a.x, y2 = a.y + a.y;
  u128 k1 = mul64s(x2 + y2, bx4);
  u128 k1k2 = mad64s(x2, pre4.x, k1), k1k3 = mad64s(y2, pre4.y, k1);
  return U2(modM61(u128_hi64(k1k3) + (u128_lo64(k1k3) >> 3)), modM61(u128_hi64(k1k2) + (u128_lo64(k1k2) >> 3)));
}
// cmul by a twiddle stored times 4 (b.x, b.y below M61 before that):  the Karatsuba terms made from it as in cmul,
// 4 (b.y - b.x) + 4 M61 and 8 M61 - 4 (b.x + b.y), are below 2^64; the sums of products are 4 times cmul's.  The term products need the full
// mad64 (mad64s on NVIDIA is the same):  a term near 2^64 is too large for mad64s.
GF61 OVERLOAD cmul4(GF61 a, GF61 b4) {
  Z61 t1 = add32x2(b4.y, sub32x2(X4(M61), b4.x)), t2 = sub32x2(X8(M61), add32x2(b4.x, b4.y));
  u128 k1 = mul64s(b4.x, add32x2(a.x, a.y));                  // max value is 4 * (2*M61^2+epsilon)
  Z61 k1k2 = weakModM61x4(mad64(a.x, t1, k1));                // max value is 2^63.6
  Z61 k1k3 = weakModM61x4(mad64(a.y, t2, k1));
  return U2(modM61(k1k3), modM61(k1k2));
}
// a times a twiddle b read from a table, stored as CMUL61 says (see base.cl):  b alone, or b with its Karatsuba terms pre
GF61 OVERLOAD cmulTwid(GF61 a, GF61 b) { return CMUL61_ONE == 1 ? cmul4(a, b) : cmul(a, b); }
GF61 OVERLOAD cmulTwid(GF61 a, GF61 b, GF61 pre) {
  return CMUL61_K == 1 ? cmulPre8(a, b.x, pre) : CMUL61_K == 2 ? cmulPre4(a, b.x, pre) : cmulPre(a, b.x, pre, 2);
}
// a times trig[i], with its Karatsuba terms read from trig[i + pre] if karatsuba (the table's CMUL61WHERE digit)
GF61 OVERLOAD cmulTwid(GF61 a, TrigGF61 trig, u32 i, u32 pre, bool karatsuba) {
  GF61 w = TFLOAD(&trig[i]);
  return karatsuba ? cmulTwid(a, w, TFLOAD(&trig[i + pre])) : cmulTwid(a, w);
}
#else
GF61 OVERLOAD cmul(GF61 a, GF61 b) {
  u128 ayby = mul64(a.y, neg(b.y, 2));                        // max value is 2*M61^2+epsilon
  u128 r = mad64(a.x, b.x, ayby);                             // max value is 3*M61^2+epsilon
  u128 aybx = mul64(a.y, b.x);                                // max value is 1*M61^2+epsilon
  u128 i = mad64(a.x, b.y, aybx);                             // max value is 2*M61^2+epsilon
  return U2(add(u128_lo64(r) & M61, u128_shrlo64(r, 61)), add(u128_lo64(i) & M61, u128_shrlo64(i, 61)));
}
#endif

// a + i*b 
GF61 OVERLOAD addi(GF61 a, GF61 b) { return U2(sub(a.x, b.y), add(a.y, b.x)); }
// a - i*b 
GF61 OVERLOAD subi(GF61 a, GF61 b) { return U2(add(a.x, b.y), sub(a.y, b.x)); }

// mul with (0, 1). (twiddle of tau/4, sqrt(-1) aka "i").
GF61 OVERLOAD mul_t4(GF61 a) { return U2(neg(a.y), a.x); }                                      // GWBUG:  Can caller use a version that does not negate real?

// mul with (-2^30, -2^30). (twiddle of tau/8 aka sqrt(i)). Note: 2 * (+/-2^30)^2 == 1 (mod M61).
GF61 OVERLOAD mul_t8(GF61 a, const u32 m61_count) { return shl30(U2(a.y + neg(a.x, m61_count), neg(a.x + a.y, 2 * m61_count - 1))); }
GF61 OVERLOAD mul_t8(GF61 a) { return mul_t8(a, 2); }

// mul with (2^30, -2^30). (twiddle of 3*tau/8).
GF61 OVERLOAD mul_3t8(GF61 a, const u32 m61_count) { return shl30(U2(a.x + a.y, a.y + neg(a.x, m61_count))); }
GF61 OVERLOAD mul_3t8(GF61 a) { return mul_3t8(a, 2); }

// mul with twiddles of (1,3,5,7,9)*tau/16
// Define C1 = 22027337052962166, S1 = 1693317751237720973, negC1 = M61 - C1, negS1 = M61 - S1.
// Twiddle for 1t16 is U2(C1, S1), 3t16 is U2(S1, C1), 5t16 is U2(negS1, C1), 7t16 is U2(negC1, S1), 9t16 is U2(negC1, negS1).
#if TRY_SQRT2
// NOTE: C1/S1 = SQRT2 + 1 and S1/C1 = SQRT2 - 1.  This lets us compute the cmul in two steps.  For example, mul_t16 can be (a * U2(1, S1/C1)) * C1.
// Mul by SQRT2 is a mul by -2^31 which is done with a shift rather than a multiply.  This reduces the total number of 64-bit multiplies (but shifts aren't cheap either).
// As a bonus, C1 is a 55-bit value which means a modM61 reduction after weakMul should not be necessary.
GF61 OVERLOAD mul_t16(GF61 a) {
   // a * U2(1, S1/C1) = axbx - ayby, axby + aybx
   //                  = ax - (ay * (SQRT2 - 1)), ax * (SQRT2 - 1) + ay
   //                  = ax - ay * SQRT2 + ay, ax * SQRT2 - ax + ay
   GF61 a_negsqrt2 = shl31(a);      // Mul by (2^31 = -SQRT2)
   return U2(weakMul(a.x + a_negsqrt2.y + a.y, (Z61) 22027337052962166u, 2, 2), weakMul(neg(a_negsqrt2.x + a.x, 3) + a.y, (Z61) 22027337052962166u, 2, 2));
}
GF61 OVERLOAD mul_3t16(GF61 a) {
   // a * U2(S1/C1, 1) = axbx - ayby, axby + aybx
   //                  = ax * (SQRT2 - 1) - ay, ax + ay * (SQRT2 - 1)
   //                  = ax * SQRT2 - ax - ay, ax + ay * SQRT2 - ay
   GF61 a_negsqrt2 = shl31(a);      // Mul by (2^31 = -SQRT2)
   return U2(weakMul(neg(a_negsqrt2.x + a.x + a.y, 4), (Z61) 22027337052962166u, 2, 2), weakMul(a.x + neg(a_negsqrt2.y + a.y, 3), (Z61) 22027337052962166u, 2, 2));
}
GF61 OVERLOAD mul_5t16(GF61 a) {
   // a * U2(-S1/C1, 1) = axbx - ayby, axby + aybx
   //                   = ax * -(SQRT2 - 1) - ay, ax + ay * -(SQRT2 - 1)
   //                   = -ax * SQRT2 + ax - ay, ax - ay * SQRT2 + ay
   GF61 a_negsqrt2 = shl31(a);      // Mul by (2^31 = -SQRT2)
   return U2(weakMul(a_negsqrt2.x + a.x + neg(a.y, 2), (Z61) 22027337052962166u, 2, 2), weakMul(a.x + a_negsqrt2.y + a.y, (Z61) 22027337052962166u, 2, 2));
}
GF61 OVERLOAD mul_7t16(GF61 a) {
   // a * U2(-1, S1/C1) = axbx - ayby, axby + aybx
   //                   = -ax - (ay * (SQRT2 - 1)), ax * (SQRT2 - 1) - ay
   //                   = -ax - ay * SQRT2 + ay, ax * SQRT2 - ax - ay
   GF61 a_negsqrt2 = shl31(a);      // Mul by (2^31 = -SQRT2)
   return U2(weakMul(neg(a.x, 2) + a_negsqrt2.y + a.y, (Z61) 22027337052962166u, 2, 2), weakMul(neg(a_negsqrt2.x + a.x + a.y, 4), (Z61) 22027337052962166u, 2, 2));
}
GF61 OVERLOAD mul_9t16(GF61 a) {
   // a * U2(-1, -S1/C1) = axbx - ayby, axby + aybx
   //                    = -ax - (ay * -(SQRT2 - 1)), ax * -(SQRT2 - 1) - ay
   //                    = -ax + ay * SQRT2 - ay, -ax * SQRT2 + ax - ay
   GF61 a_negsqrt2 = shl31(a);      // Mul by (2^31 = -SQRT2)
   return U2(weakMul(neg(a.x + a_negsqrt2.y + a.y, 4), (Z61) 22027337052962166u, 2, 2), weakMul(a_negsqrt2.x + a.x + neg(a.y, 2), (Z61) 22027337052962166u, 2, 2));
}
#else
GF61 OVERLOAD mul_t16(GF61 a) { return cmul(a, U2((Z61) 22027337052962166u, (Z61) 1693317751237720973u)); }
GF61 OVERLOAD mul_3t16(GF61 a) { return cmul(a, U2((Z61) 1693317751237720973u, (Z61) 22027337052962166u)); }
GF61 OVERLOAD mul_5t16(GF61 a) { return cmul(a, U2(M61 - (Z61) 1693317751237720973u, (Z61) 22027337052962166u)); }
GF61 OVERLOAD mul_7t16(GF61 a) { return cmul(a, U2(M61 - (Z61) 22027337052962166u, (Z61) 1693317751237720973u)); }
GF61 OVERLOAD mul_9t16(GF61 a) { return cmul(a, U2(M61 - (Z61) 22027337052962166u, M61 - (Z61) 1693317751237720973u)); }
#endif

// Quick (no final modM61) multiply by the 16th root of unity w = (C1, S1), for fft8_16b (which gets w^3 and w^9 from it too).  Karatsuba's
// shared product k1 = C1 * (a.x + a.y) is tiny because C1 is (0.0096 M61), and the other constants come out non-negative (M61 - S1 - C1 =
// 0.256 M61, S1 - C1 = 0.725 M61), so the outputs need no modM61.  Inputs 0..1+; outputs 0..1.28+, 0..1.74+.
#define T16C1  ((Z61) 22027337052962166u)
#define T16S1  ((Z61) 1693317751237720973u)
GF61 OVERLOAD mul_t16q(GF61 a) {         // k1 = C1 * (ax + ay):  re = k1 + ay * (M61 - S1 - C1) is 0..1.28+,  im = k1 + ax * (S1 - C1) is 0..1.74+
  // The constants are stored times 8, so each sum is 8 times the unscaled one and weakModM61x8 returns exactly what weakModM61(sum, 125)
  // returns for the unscaled sum.  mul64s and mad64s apply:  a.x and a.y are modM61 outputs (0..1+), so each factor plus its constant times
  // 8 is below 2^64 (the closest is a.x + 8 (S1 - C1), with 1.2 M61 to spare).
  u128 k1 = mul64s(X8(T16C1), a.x + a.y);
  return U2(weakModM61x8(mad64s(a.y, X8(M61 - T16S1 - T16C1), k1)), weakModM61x8(mad64s(a.x, X8(T16S1 - T16C1), k1)));
}

// Return a+b and a-b
void OVERLOAD X2_internal(GF61 *a, GF61 *b) { GF61 t = *a; *a = add(t, *b); *b = sub(t, *b); }

// Same as X2(a, mul_t4(b))
void OVERLOAD X2t4_internal(GF61 *a, GF61 *b) { Z61 by = b->y; b->y = sub(a->y, b->x); a->y = add(a->y, b->x); b->x = add(a->x, by); a->x = sub(a->x, by); }

// Same as X2(a, conjugate(b))
void OVERLOAD X2conjb_internal(GF61 *a, GF61 *b) { GF61 t = *a; a->x = add(a->x, b->x); a->y = sub(a->y, b->y); b->x = sub(t.x, b->x); b->y = add(t.y, b->y); }

// Same as X2(a, b), b = mul_t4(b)
void OVERLOAD X2_mul_t4_internal(GF61 *a, GF61 *b) { Z61 by = b->y; b->y = sub(a->x, b->x); a->x = add(a->x, b->x); b->x = sub(by, a->y); a->y = add(a->y, by); }

// Same as X2(a, b), b = mul_t8(b)
void OVERLOAD X2_mul_t8_internal(GF61 *a, GF61 *b) { GF61 t = *a; *a = add(t, *b); t = *b + neg(t, 2); *b = shl30(U2(t.x + neg(t.y, 4), t.x + t.y)); }

// Same as X2(a, b), b = mul_3t8(b)
void OVERLOAD X2_mul_3t8_internal(GF61 *a, GF61 *b) { GF61 t = *a; *a = add(t, *b); *b = t + neg(*b, 2); *b = mul_3t8(*b, 4); }

// Same as X2(a, b), b = conjugate(b)
void OVERLOAD X2_conjb_internal(GF61 *a, GF61 *b) { GF61 t = *a; *a = add(t, *b); b->x = sub(t.x, b->x); b->y = sub(b->y, t.y); }

void OVERLOAD SWAP_internal(GF61 *a, GF61 *b) { GF61 t = *a; *a = *b; *b = t; }

GF61 OVERLOAD addsub(GF61 a) { return U2(add(a.x, a.y), sub(a.x, a.y)); }
GF61 OVERLOAD foo2(GF61 a, GF61 b) { a = addsub(a); b = addsub(b); return addsub(U2(mul(RE(a), RE(b)), mul(IM(a), IM(b)))); }
GF61 OVERLOAD foo(GF61 a) { return foo2(a, a); }

// The following routines can be used to reduce mod M61 operations by carefully tracking the range of intermediate results which can be negative.
// This reduces the number of m61_count*M61 addition operations too.  By tracking ranges of intermediate results, the caller knows how many M61s
// need to be added to make result positive prior to the final modM61.  In function names, "q" stands for quick (no modM61).

Z61 OVERLOAD addq(Z61 a, Z61 b) { return a + b; }
Z61 OVERLOAD subq(Z61 a, Z61 b) { return a - b; }
#if AMDGPU      // AMD: the plain if/else is cheaper than the xor form below (which adds instructions and, with INPLACE=2, drops tailSquareGF61 to 12 waves on gfx1100)
Z61 OVERLOAD addsubq(Z61 a, Z61 b, u32 lowMe, u32 halfWG) { if (lowMe < halfWG) return addq(a, b); else return subq(a, b); }
#else
// a + b for the low half, a - b = a + ~b + 1 (wrapping exactly as subq does) for the high half.  The mask is hidden from the optimizer as in Z31's.
Z61 OVERLOAD addsubq(Z61 a, Z61 b, u32 lowMe, u32 halfWG) {
  u32 mask = lowHalf(lowMe, halfWG) ? 0 : ~0u;
  OPAQUE(mask);
  Z61 const m = ((Z61) mask << 32) | mask;
  return a + (b ^ m) + (m & 1);
}
#endif
GF61 OVERLOAD addq(GF61 a, GF61 b) { return a + b; }
GF61 OVERLOAD subq(GF61 a, GF61 b) { return a - b; }
GF61 OVERLOAD addsubq(GF61 a, GF61 b, u32 lowMe, u32 halfWG) { return U2(addsubq(a.x, b.x, lowMe, halfWG), addsubq(a.y, b.y, lowMe, halfWG)); }
// The 64-bit shufl_and_fft2 passes a multiplier for b, which only FP64 uses
Z61 OVERLOAD addsubMul(Z61 unused, u32 lowMe, u32 halfWG) { return 0; }
Z61 OVERLOAD addsubq(Z61 a, Z61 b, u32 lowMe, u32 halfWG, Z61 mul) { return addsubq(a, b, lowMe, halfWG); }
GF61 OVERLOAD addsubq(GF61 a, GF61 b, u32 lowMe, u32 halfWG, Z61 mul) { return addsubq(a, b, lowMe, halfWG); }
// Add m61_count * M61 (to make a later subtraction's result positive).  i32, not u32, so an int literal is an exact match rather than ambiguous with addq(Z61, Z61)
Z61 OVERLOAD addq(Z61 a, const i32 m61_count) { return a + m61_count * M61; }
GF61 OVERLOAD addq(GF61 a, const i32 m61_count) { return U2(addq(a.x, m61_count), addq(a.y, m61_count)); }
GF61 OVERLOAD addiq(GF61 a, GF61 b) { return U2(a.x - b.y, a.y + b.x); }
GF61 OVERLOAD subiq(GF61 a, GF61 b) { return U2(a.x + b.y, a.y - b.x); }

void OVERLOAD X2q(GF61 *a, GF61 *b) { GF61 t = *a; *a = t + *b; *b = t - *b; }
void OVERLOAD X2qp(GF61 *a, GF61 *b) { GF61 t = *a; *a = t + *b; *b = t + neg(*b, 2); }   // X2q with the difference + 2 M61, positive for future multiplies
void OVERLOAD X2qt4(GF61 *a, GF61 *b) { Z61 by = b->y; b->y = a->y - b->x; a->y = a->y + b->x; b->x = a->x + by; a->x = a->x - by; }
void OVERLOAD X2qconjb(GF61 *a, GF61 *b) { GF61 t = *a; a->x += b->x; a->y -= b->y; b->x = t.x - b->x; b->y = t.y + b->y; }
void OVERLOAD X2q_mul_t4(GF61 *a, GF61 *b) { Z61 by = b->y; b->y = a->x - b->x; a->x = a->x + b->x; b->x = by - a->y; a->y = a->y + by; }
void OVERLOAD X2q_conjb(GF61 *a, GF61 *b) { GF61 t = *a; *a = t + *b; b->x = t.x - b->x; b->y = b->y - t.y; }
// X2q(a, -b), then b = conjugate(b):  a = a - b, b = conjugate(a + b).  ("t2": b times the 2nd root of unity, -1, before the X2.)
// b.y comes out negated (u64 wraps); the caller's modM61q count covers it.
void OVERLOAD X2qt2_conjb(GF61 *a, GF61 *b) { GF61 t = *a; *a = t - *b; b->x = t.x + b->x; b->y = -(t.y + b->y); }

GF61 OVERLOAD mul_t8q(GF61 a, const u32 m61_count) { return shl30(U2(m61_count * M61 + (a.y - a.x), m61_count * M61 - (a.x + a.y))); }
GF61 OVERLOAD mul_3t8q(GF61 a, const u32 m61_count) { return shl30(U2(m61_count * M61 + a.x + a.y, m61_count * M61 + (a.y - a.x))); }

Z61 OVERLOAD optsubqu(Z61 a, const u32 m61_limit, const u32 m61_count) { return optional_sub((u64)a, (u32)(m61_limit << (61 - 32)), (u64)(m61_count * M61)); }
GF61 OVERLOAD optsubqu(GF61 a, const u32 m61_limit, const u32 m61_count) { return U2(optsubqu(a.x, m61_limit, m61_count), optsubqu(a.y, m61_limit, m61_count)); }
Z61 OVERLOAD optsubqs(Z61 a, const u32 m61_limit, const u32 m61_count) { return optional_sub((i64)a, (i32)(m61_limit << (61 - 32)), (i64)(m61_count * M61)); }
GF61 OVERLOAD optsubqs(GF61 a, const u32 m61_limit, const u32 m61_count) { return U2(optsubqs(a.x, m61_limit, m61_count), optsubqs(a.y, m61_limit, m61_count)); }
// m61_count may be negative when the caller knows the true value of a + m61_count * M61 is in 0..2^64 (the u64 additions wrap harmlessly)
GF61 OVERLOAD modM61q(GF61 a, const i32 m61_count) { if (m61_count) { a.x += m61_count * M61; a.y += m61_count * M61; } return modM61(a); }
GF61 OVERLOAD modM61q(GF61 a, const u32 m61_count_x, const u32 m61_count_y) { if (m61_count_x) a.x += m61_count_x * M61; if (m61_count_y) a.y += m61_count_y * M61; return modM61(a); }

// Quick (unreduced) GF61 arithmetic for the radix-PFA DFTs (fftN.cl), as GF31's above.  A Z61q holds a 128-bit sum of products of quick Z61s
// (each below 2^64) and constants, reduced once by weakModM61q.  Structs, so these overloads cannot collide with other u128 ones.
typedef struct { u128 v; } Z61q;
typedef struct { Z61q x, y; } GF61q;

Z61q OVERLOAD makeZ61q(u128 v) { Z61q r; r.v = v; return r; }
GF61q OVERLOAD makeGF61q(Z61q x, Z61q y) { GF61q r; r.x = x; r.y = y; return r; }

// Q61X8:  the constants are stored times 8 (as with CMUL61's tens digit 1, nVidia's default), so each sum is 8 times the true one and
// weakModM61x8 returns bit for bit what weakModM61(true sum, 125) does, two instructions fewer on nVidia.  Only for sums whose true value
// is below 7 M61^2 (n <= 7):  times 8 a 128-bit one would overflow, so a row reduced with n > 7 is built with x8 = false.  Unscaled, the
// products use mul64s/mad64s:  a quick value (below 4 M61) plus a constant (below M61) is below 2^64.  Scaled they need the full ones
// (the same on nVidia).
#define Q61X8 (CMUL61_K == 1)

// x * c, x a quick Z61 (non-negative)
Z61q OVERLOAD mulq(Z61 x, Z61 c, const bool x8) { return makeZ61q(x8 ? mul64(x, X8(c)) : mul64s(x, c)); }
Z61q OVERLOAD mulq(Z61 x, Z61 c) { return mulq(x, c, Q61X8); }
GF61q OVERLOAD mulq(GF61 a, Z61 c, const bool x8) { return makeGF61q(mulq(a.x, c, x8), mulq(a.y, c, x8)); }
GF61q OVERLOAD mulq(GF61 a, Z61 c) { return mulq(a, c, Q61X8); }

// acc + x * c, acc unreduced (scaled as the row) or a Z61 (scaled here:  it may pass 2^61, so times 8 it takes 128 bits)
Z61q OVERLOAD madq(Z61 x, Z61 c, Z61q acc, const bool x8) { return makeZ61q(x8 ? mad64(x, X8(c), acc.v) : mad64s(x, c, acc.v)); }
Z61q OVERLOAD madq(Z61 x, Z61 c, Z61 acc, const bool x8) {
  return makeZ61q(x8 ? mad64(x, X8(c), make_u128(acc >> 61, acc << 3)) : mad64s(x, c, acc));
}
Z61q OVERLOAD madq(Z61 x, Z61 c, Z61q acc) { return madq(x, c, acc, Q61X8); }
Z61q OVERLOAD madq(Z61 x, Z61 c, Z61 acc) { return madq(x, c, acc, Q61X8); }
GF61q OVERLOAD madq(GF61 a, Z61 c, GF61q acc, const bool x8) { return makeGF61q(madq(a.x, c, acc.x, x8), madq(a.y, c, acc.y, x8)); }
GF61q OVERLOAD madq(GF61 a, Z61 c, GF61 acc, const bool x8) { return makeGF61q(madq(a.x, c, acc.x, x8), madq(a.y, c, acc.y, x8)); }
GF61q OVERLOAD madq(GF61 a, Z61 c, GF61q acc) { return madq(a, c, acc, Q61X8); }
GF61q OVERLOAD madq(GF61 a, Z61 c, GF61 acc) { return madq(a, c, acc, Q61X8); }

// The caller passes n indicating the true sum is below n * M61^2.  n <= 7 uses the cheaper 125-bit weakModM61 (weakModM61x8 on a Q61X8
// sum), result below (n + 1) * M61; a larger n uses the 128-bit one on an unscaled sum, result below 3 * M61.
Z61 OVERLOAD weakModM61q(Z61q a, const u32 n) { return Q61X8 && n <= 7 ? weakModM61x8(a.v) : weakModM61(a.v, n <= 7 ? 125 : 128); }
GF61 OVERLOAD weakModM61q(GF61q a, const u32 n) { return U2(weakModM61q(a.x, n), weakModM61q(a.y, n)); }

// A quick GF61 value (any a below 2^64) times a constant below M61, each component reduced to less than M61 above a * c / M61 (plus epsilon)
GF61 OVERLOAD weakMulC(GF61 a, const Z61 c) { return U2(weakModM61x8(mul64(a.x, X8(c))), weakModM61x8(mul64(a.y, X8(c)))); }

#endif
