// Copyright (C) Mihai Preda

#include "math.cl"
#include "trig.cl"

#if MIDDLE == 3
#include "fft3.cl"
#elif MIDDLE == 4
#include "fft4.cl"
#elif MIDDLE == 5
#include "fft5.cl"
#elif MIDDLE == 6
#include "fft6.cl"
#elif MIDDLE == 7
#include "fft7.cl"
#elif MIDDLE == 8
#include "fft8.cl"
#elif MIDDLE == 9
#include "fft9.cl"
#elif MIDDLE == 10
#include "fft10.cl"
#elif MIDDLE == 11
#include "fft11.cl"
#elif MIDDLE == 12
#include "fft12.cl"
#include "fft4.cl"           // PFA uses the GF fft4 (fft12.cl only includes it for FP64)
#elif MIDDLE == 13
#include "fft13.cl"
#elif MIDDLE == 14
#include "fft14.cl"
#elif MIDDLE == 15
#include "fft15.cl"
#elif MIDDLE == 16
#include "fft16.cl"
#endif

#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && FFT_VARIANT_M == 0
#define MM_CHAIN 0
#define MM2_CHAIN 0
#endif

#if WAVEFRONT_R2
#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && (FFT_VARIANT_M == 1 || FFT_VARIANT_M == 3)     // 3 is PFA, which uses neither
#define MM_CHAIN 1
#define MM2_CHAIN 2
#endif

// Middle variant 2 reads the FP64 twiddles from tables (no FP32 version: there it is variant 1)
#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && FFT_VARIANT_M == 2
#if FFT_FP64
#define MM_CHAIN 2
#define MM2_CHAIN 3
#else
#define MM_CHAIN 1
#define MM2_CHAIN 2
#endif
#endif
#else
#if !defined(MM_CHAIN) && !defined(MM2_CHAIN) && FFT_VARIANT_M == 1
#define MM_CHAIN 1
#define MM2_CHAIN 2
#endif
#endif

// Apply the twiddles needed after fft_MIDDLE and before fft_HEIGHT in forward FFT.
// Also used after fft_HEIGHT and before fft_MIDDLE in inverse FFT.

#define WADD(i, w) u[i] = cmul(u[i], w)
#define WSUB(i, w) u[i] = cmul_by_conjugate(u[i], w)
#define WADDF(i, w) u[i] = cmulFancy(u[i], w)
#define WSUBF(i, w) u[i] = cmulFancy(u[i], conjugate(w))

// The LDS write (p1idx) and read (p2idx) element indices of this thread for middleShuffle's partial transpose: the plain transpose
// writes at (me % blockSize) * (workgroupSize / blockSize) + me / blockSize, which conflicts badly at the default IN_SIZEX/OUT_SIZEX.
// The "diagonal" address outer*BIG + (inner + k*outer) % BIG, where BIG/ROWS are blockSize and workgroupSize/blockSize in whichever
// order is larger, "outer" is whichever of row/col has the smaller range, and k is 1 (square) or 2 (2:1 ratio), moves the same values
// without bank conflicts, for 4-byte as well as whole 8-byte elements (verified by simulation).  Other ratios fall back to the plain
// transpose.
#if WAVEFRONT_R2
void middleShuffleIdx(u32 workgroupSize, u32 blockSize, u32 *p1idx, u32 *p2idx) {
  u32 me = get_local_id(0);
#else
void middleShuffleIdxMe(u32 me, u32 workgroupSize, u32 blockSize, u32 *p1idx, u32 *p2idx) {
#endif
  u32 ROWS = workgroupSize / blockSize;
  u32 row = me / blockSize, col = me % blockSize;
  u32 row_w = me % ROWS, col_w = me / ROWS;
  if (blockSize == 2 * ROWS) {
    *p1idx = row * blockSize + (col + 2 * row) % blockSize;
    *p2idx = row_w * blockSize + (col_w + 2 * row_w) % blockSize;
  } else if (ROWS == 2 * blockSize) {
    *p1idx = col * ROWS + (row + 2 * col) % ROWS;
    *p2idx = col_w * ROWS + (row_w + 2 * col_w) % ROWS;
  } else if (blockSize == ROWS) {
    *p1idx = row * blockSize + (col + row) % blockSize;
    *p2idx = row_w * blockSize + (col_w + row_w) % blockSize;
  } else {
    *p1idx = col * ROWS + row;
    *p2idx = me;
  }
#if !WAVEFRONT_R2
}

void middleShuffleIdx(u32 workgroupSize, u32 blockSize, u32 *p1idx, u32 *p2idx) {
  middleShuffleIdxMe(get_local_id(0), workgroupSize, blockSize, p1idx, p2idx);
#endif
}

// The LDS row that middleShuffle writes u[i] to.  PFA fftMiddleOut passes pfaRows: pfaMiddleOut leaves out its rotation of the rows
// by t, and writing u[i] to row pfaInIndex(i, y) puts each value on the line the rotation would have given it (see pfaInIndex).
#define SHUFFLE_ROW(i) (pfaRows ? MIDDLE_IN_INDEX(i, y) : (i))

#if FFT_FP64

void OVERLOAD fft2(T2* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(T2 *u) {
#if WAVEFRONT_R2
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 3
  fft3(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 5
  fft5(u);
#elif MIDDLE == 6
  fft6(u);
#elif MIDDLE == 7
  fft7(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 9
  fft9(u);
#elif MIDDLE == 10
  fft10(u);
#elif MIDDLE == 11
  fft11(u);
#elif MIDDLE == 12
  fft12(u);
#elif MIDDLE == 13
  fft13(u);
#elif MIDDLE == 14
  fft14(u);
#elif MIDDLE == 15
  fft15(u);
#elif MIDDLE == 16
  fft16(u);
#elif MIDDLE == 17
  fft17(u);
#elif MIDDLE == 19
  fft19(u);
#elif MIDDLE == 21
  fft21(u);
#elif MIDDLE == 25
  fft25(u);
#elif MIDDLE == 33
  fft33(u);
#else
#error UNRECOGNIZED MIDDLE
#endif
#else
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 3
  fft3(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 5
  fft5(u);
#elif MIDDLE == 6
  fft6(u);
#elif MIDDLE == 7
  fft7(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 9
  fft9(u);
#elif MIDDLE == 10
  fft10(u);
#elif MIDDLE == 11
  fft11(u);
#elif MIDDLE == 12
  fft12(u);
#elif MIDDLE == 13
  fft13(u);
#elif MIDDLE == 14
  fft14(u);
#elif MIDDLE == 15
  fft15(u);
#elif MIDDLE == 16
  fft16(u);
#else
#error UNRECOGNIZED MIDDLE
#endif
#endif
}

// Keep in sync with TrigBufCache.cpp, see comment there.
#define SHARP_MIDDLE 5

void OVERLOAD middleMul(T2 *u, u32 s, Trig trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

  if (WIDTH == SMALL_HEIGHT) trig += SMALL_HEIGHT;     // In this case we can share the MiddleMul2 trig table.  Skip over the MiddleMul trig table.
  T2 w = TFLOAD(&trig[s]);           // s / BIG_HEIGHT

#if WAVEFRONT_R2
#if MM_CHAIN == 2
  // Every twiddle is one correctly rounded table value:  w^k for 1 < k < MIDDLE is at tab[(k - 2) * SMALL_HEIGHT + s], see genMiddleTrigFP64
  Trig tab = trig + (WIDTH == SMALL_HEIGHT ? SMALL_HEIGHT : 2 * SMALL_HEIGHT) + WIDTH;
  if (MIDDLE < SHARP_MIDDLE) { WADD(1, w); } else { WADDF(1, w); }
  for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, TFLOAD(&tab[(k - 2) * SMALL_HEIGHT + s])); }
#else
  if (MIDDLE < SHARP_MIDDLE) {
    WADD(1, w);
#if MM_CHAIN == 0
    T2 base = csqTrig(w);
    for (u32 k = 2; k < MIDDLE; ++k) {
      WADD(k, base);
      base = cmul(base, w);
    }
#elif MM_CHAIN == 1
    for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, slowTrig_N(WIDTH * k * s, WIDTH * k * SMALL_HEIGHT)); }
#else
#error MM_CHAIN must be 0 or 1
#endif

  } else { // MIDDLE >= 5

#if MM_CHAIN == 0
    WADDF(1, w);
    T2 base;
    base = csqTrigFancy(w);
    WADDF(2, base);
    base = ccubeTrigFancy(base, w);
    WADDF(3, base);
    base.x += 1;

    for (u32 k = 4; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif 0 && MM_CHAIN == 1        // This is fewer F64 ops, but may be slower on Radeon 7 -- probably the optimizer being weird.  It also has somewhat worse Z.
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      T2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    T2 w2;
    if ((MIDDLE - 2) % 3 > 0) {
      w2 = csqTrigFancy(w);
      WADDF(2, w2);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      T2 w3 = ccubeTrigFancy(w2, w);
      WADDF(3, w3);
    }

#elif MM_CHAIN == 1
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      T2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    if ((MIDDLE - 2) % 3 > 0) {
      WADDF(2, w);
      WADDF(2, w);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      WADDF(3, w);
      WADDF(3, csqTrigFancy(w));
    }
#else
#error MM_CHAIN must be 0, 1 or 2.
#endif
  }
#endif
#else
  if (MIDDLE < SHARP_MIDDLE) {
    WADD(1, w);
#if MM_CHAIN == 0
    T2 base = csqTrig(w);
    for (u32 k = 2; k < MIDDLE; ++k) {
      WADD(k, base);
      base = cmul(base, w);
    }
#elif MM_CHAIN == 1
    for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, slowTrig_N(WIDTH * k * s, WIDTH * k * SMALL_HEIGHT)); }
#else
#error MM_CHAIN must be 0 or 1
#endif

  } else { // MIDDLE >= 5

#if MM_CHAIN == 0
    WADDF(1, w);
    T2 base;
    base = csqTrigFancy(w);
    WADDF(2, base);
    base = ccubeTrigFancy(base, w);
    WADDF(3, base);
    base.x += 1;

    for (u32 k = 4; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif 0 && MM_CHAIN == 1        // This is fewer F64 ops, but may be slower on Radeon 7 -- probably the optimizer being weird.  It also has somewhat worse Z.
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      T2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    T2 w2;
    if ((MIDDLE - 2) % 3 > 0) {
      w2 = csqTrigFancy(w);
      WADDF(2, w2);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      T2 w3 = ccubeTrigFancy(w2, w);
      WADDF(3, w3);
    }

#elif MM_CHAIN == 1
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      T2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    if ((MIDDLE - 2) % 3 > 0) {
      WADDF(2, w);
      WADDF(2, w);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      WADDF(3, w);
      WADDF(3, csqTrigFancy(w));
    }
#else
#error MM_CHAIN must be 0 or 1.
#endif
  }
#endif
}

void OVERLOAD middleMul2(T2 *u, u32 x, u32 y, double factor, Trig trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  if (MIDDLE == 1) {
    WADD(0, slowTrig_N(x * y, ND) * factor);
    return;
  }

  trig += SMALL_HEIGHT;          // Skip over the MiddleMul trig table
  T2 w = TFLOAD(&trig[x]);       // x / (MIDDLE * WIDTH)

#if WAVEFRONT_R2
#if MM2_CHAIN == 3
  // One slowTrig for x * y / ND, times correctly rounded table values for the x * SMALL_HEIGHT * k / ND part:  w^k for 1 < k < MIDDLE
  // is at tab[(k - 2) * WIDTH + x], see genMiddleTrigFP64
  Trig tab = trig + WIDTH + (MIDDLE - 1) * SMALL_HEIGHT;
  T2 base = slowTrig_N(x * y, ND / MIDDLE) * factor;
  WADD(0, base);
  WADD(1, MIDDLE < SHARP_MIDDLE ? cmul(base, w) : cmulFancy(base, w));
  for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, cmul(base, TFLOAD(&tab[(k - 2) * WIDTH + x]))); }
#else
  if (MIDDLE < SHARP_MIDDLE) {
    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    for (u32 k = 0; k < MIDDLE; ++k) { WADD(k, base); }
    WSUB(0, w);
    if (MIDDLE > 2) { WADD(2, w); }
    if (MIDDLE > 3) { WADD(3, w); WADD(3, w); }

  } else { // MIDDLE >= 5
    // T2 w = slowTrig_N(x * SMALL_HEIGHT, ND / MIDDLE);

#if 0                                   // Slower on Radeon 7, but proves the concept for use in GF61.  Might be worthwhile on poor FP64 GPUs

    Trig trig2 = trig + WIDTH;          // Skip over the first MiddleMul2 trig table
    u32 desired_root = x * y;
    T2 base = cmulFancy(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig[desired_root / SMALL_HEIGHT])) * factor;   //Optimization to do: put multiply by factor in trig2 table

    WADD(0, base);
    for (u32 k = 1; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif AMDGPU && MM2_CHAIN == 0          // Oddly, Radeon 7 is faster with this version that uses more F64 ops

    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    WADD(0, base);
    WADD(1, base);

    for (u32 k = 2; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }
    WSUBF(0, w);

#elif MM2_CHAIN == 0

    u32 mid = MIDDLE / 2;
    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
    WADD(mid, base);

    T2 basehi, baselo;
    cmul_a_by_fancyb_and_conjfancyb(&basehi, &baselo, base, w);
    WADD(mid-1, baselo);
    WADD(mid+1, basehi);

    for (int i = mid-2; i >= 0; --i) {
      baselo = cmulFancy(baselo, conjugate(w));
      WADD(i, baselo);
    }

    for (int i = mid+2; i < MIDDLE; ++i) {
      basehi = cmulFancy(basehi, w);
      WADD(i, basehi);
    }

#elif MM2_CHAIN == 1
    u32 cnt = 1;
    for (u32 start = 0, sz = (MIDDLE - start + cnt - 1) / cnt; cnt > 0; --cnt, start += sz) {
      if (start + sz > MIDDLE) { --sz; }
      u32 n = (sz - 1) / 2;
      u32 mid = start + n;

      T2 base1 = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
      WADD(mid, base1);

      T2 base2 = base1;
      for (u32 i = 1; i <= n; ++i) {
        base1 = cmulFancy(base1, conjugate(w));
        WADD(mid - i, base1);

        base2 = cmulFancy(base2, w);
        WADD(mid + i, base2);
      }
      if (!(sz & 1)) {
        base2 = cmulFancy(base2, w);
        WADD(mid + n + 1, base2);
      }
    }

#elif MM2_CHAIN == 2
    // A loop with a compile-time trip count (not an endless loop left with break): the compiler must unroll it fully to index u[]
    // with constants.  Otherwise u[] goes to local memory -- at MIDDLE=8 that made fftMiddleIn/Out 2.8x slower on a TITAN V.
    T2 base, base_minus1, base_plus1;
    for (u32 i = 1; i <= MIDDLE; i += 3) {
      if (i-1 == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        WADD(i-1, base_minus1);
      } else if (i == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        base = cmulFancy(base_minus1, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
      } else {
        base = slowTrig_N(x * y + x * SMALL_HEIGHT * i, ND / MIDDLE * (i + 1)) * factor;
        cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
        WADD(i+1, base_plus1);
      }
    }
#else
#error MM2_CHAIN must be 0, 1, 2 or 3.
#endif
  }
#endif
#else
  if (MIDDLE < SHARP_MIDDLE) {
    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    for (u32 k = 0; k < MIDDLE; ++k) { WADD(k, base); }
    WSUB(0, w);
    if (MIDDLE > 2) { WADD(2, w); }
    if (MIDDLE > 3) { WADD(3, w); WADD(3, w); }

  } else { // MIDDLE >= 5
    // T2 w = slowTrig_N(x * SMALL_HEIGHT, ND / MIDDLE);

#if 0                                   // Slower on Radeon 7, but proves the concept for use in GF61.  Might be worthwhile on poor FP64 GPUs

    Trig trig2 = trig + WIDTH;          // Skip over the first MiddleMul2 trig table
    u32 desired_root = x * y;
    T2 base = cmulFancy(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig[desired_root / SMALL_HEIGHT])) * factor;   //Optimization to do: put multiply by factor in trig2 table

    WADD(0, base);
    for (u32 k = 1; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif AMDGPU && MM2_CHAIN == 0          // Oddly, Radeon 7 is faster with this version that uses more F64 ops

    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    WADD(0, base);
    WADD(1, base);

    for (u32 k = 2; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }
    WSUBF(0, w);

#elif MM2_CHAIN == 0

    u32 mid = MIDDLE / 2;
    T2 base = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
    WADD(mid, base);

    T2 basehi, baselo;
    cmul_a_by_fancyb_and_conjfancyb(&basehi, &baselo, base, w);
    WADD(mid-1, baselo);
    WADD(mid+1, basehi);

    for (int i = mid-2; i >= 0; --i) {
      baselo = cmulFancy(baselo, conjugate(w));
      WADD(i, baselo);
    }

    for (int i = mid+2; i < MIDDLE; ++i) {
      basehi = cmulFancy(basehi, w);
      WADD(i, basehi);
    }

#elif MM2_CHAIN == 1
    u32 cnt = 1;
    for (u32 start = 0, sz = (MIDDLE - start + cnt - 1) / cnt; cnt > 0; --cnt, start += sz) {
      if (start + sz > MIDDLE) { --sz; }
      u32 n = (sz - 1) / 2;
      u32 mid = start + n;

      T2 base1 = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
      WADD(mid, base1);

      T2 base2 = base1;
      for (u32 i = 1; i <= n; ++i) {
        base1 = cmulFancy(base1, conjugate(w));
        WADD(mid - i, base1);

        base2 = cmulFancy(base2, w);
        WADD(mid + i, base2);
      }
      if (!(sz & 1)) {
        base2 = cmulFancy(base2, w);
        WADD(mid + n + 1, base2);
      }
    }

#elif MM2_CHAIN == 2
    // A loop with a compile-time trip count (not an endless loop left with break): the compiler must unroll it fully to index u[]
    // with constants.  Otherwise u[] goes to local memory -- at MIDDLE=8 that made fftMiddleIn/Out 2.8x slower on a TITAN V.
    T2 base, base_minus1, base_plus1;
    for (u32 i = 1; i <= MIDDLE; i += 3) {
      if (i-1 == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        WADD(i-1, base_minus1);
      } else if (i == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        base = cmulFancy(base_minus1, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
      } else {
        base = slowTrig_N(x * y + x * SMALL_HEIGHT * i, ND / MIDDLE * (i + 1)) * factor;
        cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
        WADD(i+1, base_plus1);
      }
    }
#else
#error MM2_CHAIN must be 0, 1 or 2.
#endif
  }
#endif
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local T *lds, T2 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
  if (MIDDLE <= 8) {
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local T *p1 = lds + p1idx;
    local T *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
  } else {
    // Half the LDS of the MIDDLE <= 8 case: move 4-byte pieces.  middleShuffleIdx's diagonal addressing is conflict-free for both.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local int *p1 = ((local int*) lds) + p1idx;
    local int *p2 = ((local int*) lds) + p2idx;
    int4 *pu = (int4 *)u;

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].y = p2[workgroupSize * i]; }
    bar();

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].z; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].z = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].w; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].w = p2[workgroupSize * i]; }
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global T2 *out, T2 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place TILE64 x TILE64 transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local T2 *lds, T2 *u) {
  u32 me = get_local_id(0);
#if WAVEFRONT_R2
  u32 y = me / INPLACE_TILE;
  u32 x = me % INPLACE_TILE;

  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE + y ^ x];
#else
  u32 y = me / TILE64;
  u32 x = me % TILE64;

  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * TILE64 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * TILE64 + y] = u[i];"
    bar();
    u[i] = lds[y * TILE64 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * TILE64 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * TILE64 + y ^ x];
#endif
  }
}


#if PFA

// The FP side of a PFA middle step (hybrid FFT/NTT types), as pfaMiddleIn / pfaMiddleOut for GF61 below.  The PFA-th root of unity
// w = e^(2*pi*i/PFA) is complex and on the unit circle, so the inverse radix-PFA is the forward one on SWAP_XY'd data, as for the
// binary parts of the transform.
// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN, which all use w = e^(2*pi*i/N)
void OVERLOAD pfaDftR(T2 *a) {
#if WAVEFRONT_R2
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 25
  fft25(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
#else
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 13
  fft13(a);
#elif PFA == 15
  fft15(a);
#else
#error PFA
#endif
#endif
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(T2 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    T2 r[PFA];
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The twiddle w^(x*b) of a row, w a root of order PFA_L, from the PFA middle trig table (see genMiddleTrigFP64 and pfaTwiddle for GF61)
T2 OVERLOAD pfaTwiddle(u32 x, u32 b, Trig trig) {
  return slowTrig_N(x * b * PFA, ND);              // On the fly as in non-PFA middleMul2 (faster than the two table loads):  w has order ND / PFA
}

// The middle step of a row: radix-PFA_M2 and the twiddles w^(WIDTH*y*k), see pfaRowMiddle for GF61
// The row twiddles w^(WIDTH*y*k) for 0 < k < PFA_M2, each loaded from the table just before its multiply.  Not chained (t, t^2, t^3
// from one load as middleMul):  at MIDDLE 12 that cost ROEavg 0.116 vs 0.110.
void OVERLOAD pfaRowTwiddles(T2 *u, u32 y, Trig mm) {
#if WAVEFRONT_R2
#if PFA_M2 > 2
  T2 t = TFLOAD(&mm[y]);
  u[1] = cmul(u[1], t);
  T2 tk = csqTrig(t);
  for (u32 k = 2; k < PFA_M2; ++k) {
    u[k] = cmul(u[k], tk);
    if (k + 1 < PFA_M2) { tk = cmul(tk, t); }
  }
#else
  for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); }
#endif
#else
  for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); }
#endif
}

void OVERLOAD pfaRowMiddle(T2 *u, u32 y, Trig trig, bool inverse) {
#if PFA_M2 > 1
  Trig mm = trig + PFA_BH;
  if (inverse) { pfaRowTwiddles(u, y, mm); }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { pfaRowTwiddles(u, y, mm); }
#endif
}

// fftMiddleIn for PFA, see pfaMiddleIn for GF61
void OVERLOAD pfaMiddleIn(T2 *u, u32 x, u32 y, Trig trig) {
#if WAVEFRONT_R2
#if PFA_M2 > 2                                   // Chained, w0 * s^m2 with s = w^(x * SMALL_HEIGHT):  2 slowTrig_N instead of PFA_M2
  T2 w = pfaTwiddle(x, y, trig);
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  T2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 a[PFA];                                   // readMiddleInLine did the rotation by t (see pfaInIndex)
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}

// fftMiddleOut for PFA on the SWAP_XY'd data of the inverse transform, see pfaMiddleOut for GF61.  factor is the stock
// normalization (NWORDS includes the factor PFA of the radix-PFA).
void OVERLOAD pfaMiddleOut(T2 *u, u32 x, u32 y, T factor, Trig trig, bool rotate) {
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    T2 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaDftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
#if WAVEFRONT_R2
#if PFA_M2 > 2                                   // Chained, as pfaMiddleIn
  T2 w = pfaTwiddle(x, y, trig) * factor;
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  T2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig) * factor;
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    T2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig) * factor;
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
}

#endif

#endif


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#if FFT_FP32

void OVERLOAD fft2(F2* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(F2 *u) {
#if WAVEFRONT_R2
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 3
  fft3(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 5
  fft5(u);
#elif MIDDLE == 6
  fft6(u);
#elif MIDDLE == 7
  fft7(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 9
  fft9(u);
#elif MIDDLE == 10
  fft10(u);
#elif MIDDLE == 11
  fft11(u);
#elif MIDDLE == 12
  fft12(u);
#elif MIDDLE == 13
  fft13(u);
#elif MIDDLE == 14
  fft14(u);
#elif MIDDLE == 15
  fft15(u);
#elif MIDDLE == 16
  fft16(u);
#elif MIDDLE == 17
  fft17(u);
#elif MIDDLE == 19
  fft19(u);
#elif MIDDLE == 21
  fft21(u);
#elif MIDDLE == 25
  fft25(u);
#elif MIDDLE == 33
  fft33(u);
#else
#error UNRECOGNIZED MIDDLE
#endif
#else
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 3
  fft3(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 5
  fft5(u);
#elif MIDDLE == 6
  fft6(u);
#elif MIDDLE == 7
  fft7(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 9
  fft9(u);
#elif MIDDLE == 10
  fft10(u);
#elif MIDDLE == 11
  fft11(u);
#elif MIDDLE == 12
  fft12(u);
#elif MIDDLE == 13
  fft13(u);
#elif MIDDLE == 14
  fft14(u);
#elif MIDDLE == 15
  fft15(u);
#elif MIDDLE == 16
  fft16(u);
#else
#error UNRECOGNIZED MIDDLE
#endif
#endif
}

// Keep in sync with TrigBufCache.cpp, see comment there.
#define SHARP_MIDDLE 5

void OVERLOAD middleMul(F2 *u, u32 s, TrigFP32 trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

  if (WIDTH == SMALL_HEIGHT) trig += SMALL_HEIGHT;     // In this case we can share the MiddleMul2 trig table.  Skip over the MiddleMul trig table.
  F2 w = TFLOAD(&trig[s]);           // s / BIG_HEIGHT

  if (MIDDLE < SHARP_MIDDLE) {
    WADD(1, w);
#if MM_CHAIN == 0
    F2 base = csqTrig(w);
    for (u32 k = 2; k < MIDDLE; ++k) {
      WADD(k, base);
      base = cmul(base, w);
    }
#elif MM_CHAIN == 1
    for (u32 k = 2; k < MIDDLE; ++k) { WADD(k, slowTrig_N(WIDTH * k * s, WIDTH * k * SMALL_HEIGHT)); }
#else
#error MM_CHAIN must be 0 or 1
#endif

  } else { // MIDDLE >= 5

#if MM_CHAIN == 0
    WADDF(1, w);
    F2 base;
    base = csqTrigFancy(w);
    WADDF(2, base);
    base = ccubeTrigFancy(base, w);
    WADDF(3, base);
    base.x += 1;

    for (u32 k = 4; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif 0 && MM_CHAIN == 1        // This is fewer F64 ops, but may be slower on Radeon 7 -- probably the optimizer being weird.  It also has somewhat worse Z.
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      F2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    F2 w2;
    if ((MIDDLE - 2) % 3 > 0) {
      w2 = csqTrigFancy(w);
      WADDF(2, w2);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      F2 w3 = ccubeTrigFancy(w2, w);
      WADDF(3, w3);
    }

#elif MM_CHAIN == 1
    for (u32 k = 3 + (MIDDLE - 2) % 3; k < MIDDLE; k += 3) {
      F2 base, base_minus1, base_plus1;
      base = slowTrig_N(WIDTH * k * s, WIDTH * SMALL_HEIGHT * k);
      cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
      WADD(k-1, base_minus1);
      WADD(k,   base);
      WADD(k+1, base_plus1);
    }

    WADDF(1, w);

    if ((MIDDLE - 2) % 3 > 0) {
      WADDF(2, w);
      WADDF(2, w);
    }

    if ((MIDDLE - 2) % 3 == 2) {
      WADDF(3, w);
      WADDF(3, csqTrigFancy(w));
    }
#else
#error MM_CHAIN must be 0 or 1.
#endif
  }
}

void OVERLOAD middleMul2(F2 *u, u32 x, u32 y, float factor, TrigFP32 trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  if (MIDDLE == 1) {
    WADD(0, slowTrig_N(x * y, ND) * factor);
    return;
  }

  trig += SMALL_HEIGHT;     // Skip over the MiddleMul trig table
  F2 w = TFLOAD(&trig[x]);           // x / (MIDDLE * WIDTH)

  if (MIDDLE < SHARP_MIDDLE) {
    F2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    for (u32 k = 0; k < MIDDLE; ++k) { WADD(k, base); }
    WSUB(0, w);
    if (MIDDLE > 2) { WADD(2, w); }
    if (MIDDLE > 3) { WADD(3, w); WADD(3, w); }

  } else { // MIDDLE >= 5
    // F2 w = slowTrig_N(x * SMALL_HEIGHT, ND / MIDDLE);

#if 0                                   // Slower on Radeon 7, but proves the concept for use in GF61.  Might be worthwhile on poor FP64 GPUs

    TrigFP32 trig2 = trig + WIDTH;          // Skip over the first MiddleMul2 trig table
    u32 desired_root = x * y;
    F2 base = cmulFancy(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig[desired_root / SMALL_HEIGHT])) * factor;   //Optimization to do: put multiply by factor in trig2 table

    WADD(0, base);
    for (u32 k = 1; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }

#elif AMDGPU && MM2_CHAIN == 0          // Oddly, Radeon 7 is faster with this version that uses more F64 ops

    F2 base = slowTrig_N(x * y + x * SMALL_HEIGHT, ND / MIDDLE * 2) * factor;
    WADD(0, base);
    WADD(1, base);

    for (u32 k = 2; k < MIDDLE; ++k) {
      base = cmulFancy(base, w);
      WADD(k, base);
    }
    WSUBF(0, w);

#elif MM2_CHAIN == 0

    u32 mid = MIDDLE / 2;
    F2 base = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
    WADD(mid, base);

    F2 basehi, baselo;
    cmul_a_by_fancyb_and_conjfancyb(&basehi, &baselo, base, w);
    WADD(mid-1, baselo);
    WADD(mid+1, basehi);

    for (int i = mid-2; i >= 0; --i) {
      baselo = cmulFancy(baselo, conjugate(w));
      WADD(i, baselo);
    }

    for (int i = mid+2; i < MIDDLE; ++i) {
      basehi = cmulFancy(basehi, w);
      WADD(i, basehi);
    }

#elif MM2_CHAIN == 1
    u32 cnt = 1;
    for (u32 start = 0, sz = (MIDDLE - start + cnt - 1) / cnt; cnt > 0; --cnt, start += sz) {
      if (start + sz > MIDDLE) { --sz; }
      u32 n = (sz - 1) / 2;
      u32 mid = start + n;

      F2 base1 = slowTrig_N(x * y + x * SMALL_HEIGHT * mid, ND / MIDDLE * (mid + 1)) * factor;
      WADD(mid, base1);

      F2 base2 = base1;
      for (u32 i = 1; i <= n; ++i) {
        base1 = cmulFancy(base1, conjugate(w));
        WADD(mid - i, base1);

        base2 = cmulFancy(base2, w);
        WADD(mid + i, base2);
      }
      if (!(sz & 1)) {
        base2 = cmulFancy(base2, w);
        WADD(mid + n + 1, base2);
      }
    }

#elif MM2_CHAIN == 2
    // A compile-time trip count so that the loop is fully unrolled and u[] stays in registers, see the FP64 middleMul2
    F2 base, base_minus1, base_plus1;
    for (u32 i = 1; i <= MIDDLE; i += 3) {
      if (i-1 == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        WADD(i-1, base_minus1);
      } else if (i == MIDDLE-1) {
        base_minus1 = slowTrig_N(x * y + x * SMALL_HEIGHT * (i - 1), ND / MIDDLE * i) * factor;
        base = cmulFancy(base_minus1, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
      } else {
        base = slowTrig_N(x * y + x * SMALL_HEIGHT * i, ND / MIDDLE * (i + 1)) * factor;
        cmul_a_by_fancyb_and_conjfancyb(&base_plus1, &base_minus1, base, w);
        WADD(i-1, base_minus1);
        WADD(i,   base);
        WADD(i+1, base_plus1);
      }
    }
#else
#error MM2_CHAIN must be 0, 1 or 2.
#endif
  }
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local F *lds, F2 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
  if (MIDDLE <= 16) {
    // Diagonal addressing, conflict-free at the default IN_SIZEX/OUT_SIZEX (see middleShuffleIdx)
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local F *p1 = lds + p1idx;
    local F *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
#if WAVEFRONT_R2
#if INPLACE && H7_X32 == 2
    // The second source column equals this thread's first destination.
    // Each thread alone owns all MIDDLE rows there. Swapping p1 and p2
    // transposes in the other direction and saves the middle barrier.
    for (int i = 0; i < MIDDLE; ++i) { p2[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p1[workgroupSize * i]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  } else {
    // Half the LDS of the MIDDLE <= 16 case (as the FP64 version above MIDDLE=8): each component in two passes of half the elements.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local F *p1 = lds + p1idx;
    local F *p2 = lds + p2idx;
    const u32 nh = (MIDDLE + 1) / 2;
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].x; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * (i - nh)]; }
    bar();
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].y = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].y; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * (i - nh)]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global F2 *out, F2 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place TILE32 x TILE32 transpose during fftMiddleIn/Out
#if WAVEFRONT_R2
#ifndef XBUF32
#define XBUF32 1
#endif
void OVERLOAD middleShuffle(local F2 *lds, F2 *u) {
#if XBUF32 > 1
  // Each chunk reads the inverse permutation of the one it writes.
  // Its reader is the *only* writer of this slot in the next chunk.
  // No read-complete barrier is required, including for a partial tail.
  const u32 n=INPLACE_TILE,area=n*n;
  const u32 x=get_local_id(0)%n,y=get_local_id(0)/n;
  const u32 a=(x*n+y)^x,b=(y*n+x)^y;
#pragma unroll
  for(u32 j=0;j<MIDDLE;j+=XBUF32) {
    const u32 w=((j/XBUF32)&1)?b:a,r=((j/XBUF32)&1)?a:b;
#pragma unroll
    for(u32 k=0;k<XBUF32;++k) if(j+k<MIDDLE)lds[k*area+w]=u[j+k];
    bar();
#pragma unroll
    for(u32 k=0;k<XBUF32;++k) if(j+k<MIDDLE)u[j+k]=lds[k*area+r];
  }
#else
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE;
  u32 x = me % INPLACE_TILE;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE + y ^ x];
  }
#endif
#else
void OVERLOAD middleShuffle(local F2 *lds, F2 *u) {
  u32 me = get_local_id(0);
  u32 y = me / TILE32;
  u32 x = me % TILE32;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * TILE32 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * TILE32 + y] = u[i];"
    bar();
    u[i] = lds[y * TILE32 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * TILE32 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * TILE32 + y ^ x];
  }
#endif
}

#if PFA

// The FP side of a PFA middle step (hybrid FFT/NTT types), as pfaMiddleIn / pfaMiddleOut for GF61 below.  The PFA-th root of unity
// w = e^(2*pi*i/PFA) is complex and on the unit circle, so the inverse radix-PFA is the forward one on SWAP_XY'd data, as for the
// binary parts of the transform.
// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN, which all use w = e^(2*pi*i/N)
void OVERLOAD pfaDftR(F2 *a) {
#if WAVEFRONT_R2
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 25
  fft25(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
#else
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#else
#error PFA
#endif
#endif
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(F2 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    F2 r[PFA];
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The twiddle w^(x*b) of a row, w a root of order PFA_L, from the PFA middle trig table (see genMiddleTrigFP32 and pfaTwiddle for GF61)
F2 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigFP32 trig) {
  return slowTrig_N(x * b * PFA, ND);              // On the fly as in non-PFA middleMul2 (faster than the two table loads):  w has order ND / PFA
}

// The middle step of a row: radix-PFA_M2 and the twiddles w^(WIDTH*y*k), see pfaRowMiddle for GF61
// The row twiddles w^(WIDTH*y*k) for 0 < k < PFA_M2, each loaded from the table just before its multiply.  Not chained (t, t^2, t^3...
// from one load), which costs round-off for no measurable gain in speed.
void OVERLOAD pfaRowTwiddles(F2 *u, u32 y, TrigFP32 mm) {
#if WAVEFRONT_R2
#if PFA_M2 > 2
  F2 t = TFLOAD(&mm[y]);
  u[1] = cmul(u[1], t);
  F2 tk = csqTrig(t);
  for (u32 k = 2; k < PFA_M2; ++k) {
    u[k] = cmul(u[k], tk);
    if (k + 1 < PFA_M2) { tk = cmul(tk, t); }
  }
#else
  for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); }
#endif
#else
  for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); }
#endif
}

void OVERLOAD pfaRowMiddle(F2 *u, u32 y, TrigFP32 trig, bool inverse) {
#if PFA_M2 > 1
  TrigFP32 mm = trig + PFA_BH;
  if (inverse) { pfaRowTwiddles(u, y, mm); }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { pfaRowTwiddles(u, y, mm); }
#endif
}

// fftMiddleIn for PFA, see pfaMiddleIn for GF61
void OVERLOAD pfaMiddleIn(F2 *u, u32 x, u32 y, TrigFP32 trig) {
#if WAVEFRONT_R2
#if PFA_M2 > 2                                   // Chained, w0 * s^m2 with s = w^(x * SMALL_HEIGHT):  2 slowTrig_N instead of PFA_M2
  F2 w = pfaTwiddle(x, y, trig);
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  F2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 a[PFA];                                   // readMiddleInLine did the rotation by t (see pfaInIndex)
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}

// fftMiddleOut for PFA on the SWAP_XY'd data of the inverse transform, see pfaMiddleOut for GF61.  factor is the stock
// normalization (NWORDS includes the factor PFA of the radix-PFA).
void OVERLOAD pfaMiddleOut(F2 *u, u32 x, u32 y, F factor, TrigFP32 trig, bool rotate) {
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    F2 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaDftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
#if WAVEFRONT_R2
#if PFA_M2 > 2                                   // Chained, as pfaMiddleIn
  F2 w = pfaTwiddle(x, y, trig) * factor;
  for (u32 j = 0; j < PFA; ++j) { u[PFA_M2 * j] = cmul(u[PFA_M2 * j], w); }
  F2 s = slowTrig_N(x * SMALL_HEIGHT * PFA, ND);   // made here, just before its first use
  for (u32 m2 = 1; m2 < PFA_M2; ++m2) {
    w = cmul(w, s);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig) * factor;
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    F2 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig) * factor;
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
}

#endif

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#if NTT_GF31
#if WAVEFRONT_R2

#if QR25 && NTT_GF31
// In middle-out, reverse the two nonconstant ternary rows.  We
// normalize the factor 3 in the inverse DWT instead of this stage.
template<int Q> DUAL_FN void qthree(int2* u,bool inverse) {
  const int w=-9938402;
  const int2 a=u[0],b=u[2],c=u[4],d=qsub(b,c);
  const int2 r=make_int2(rdq<Q>((long long)d.x*w),rdq<Q>((long long)d.y*w));
  u[0]=qadd(a,qadd(b,c));
  u[inverse?4:2]=qadd(qsub(a,c),r);
  u[inverse?2:4]=qsub(qsub(a,b),r);
}
template<int Q> DUAL_FN void qrow(int2* u,int2 w,bool inverse) {
  const int2 a=u[0],b=inverse?qmul<Q>(u[1],w):u[1];
  u[0]=inverse?qadd(a,b):shortq<Q>(qadd(a,b));
  u[1]=inverse?qsub(a,b):qmul<Q>(qsub(a,b),w);
}
template<int Q> DUAL_FN int2 qroot(u32 x,u32 y,TrigGF31 t,bool inverse) {
  const u32 a=inverse?286720+(x&15)*1024+y:270336+y*16+(x&15);
  const u32 b=inverse?335872+(x>>4)*1024+y:303104+y*32+(x>>4);
  return qmul<Q>(qpick<Q>(TFLOAD(&t[a])),qpick<Q>(TFLOAD(&t[b])));
}
template<int Q> DUAL_FN void qmiddle(int2* u,u32 x,u32 y,TrigGF31 t,bool inverse) {
  const int2 row=qpick<Q>(TFLOAD(&t[512+y]));
  const int2 t0=qroot<Q>(x,y,t,inverse);
  const u32 bit=TFLOAD(&t[368640+y]).x;
  const u32 offset=(inverse?370176:369152)+bit*512+x;
  const int2 t1=qmul<Q>(t0,qpick<Q>(TFLOAD(&t[offset])));
  if(inverse) {
#pragma unroll
    for(int i=0;i<6;i+=2)qrow<Q>(u+i,row,true);
  } else {
#pragma unroll
    for(int i=0;i<6;i++)u[i]=qmul<Q>(u[i],(i&1)?t1:t0);
  }
  qthree<Q>(u,inverse);qthree<Q>(u+1,inverse);
  if(inverse) {
#pragma unroll
    for(int i=0;i<6;i++)u[i]=qmul<Q>(u[i],(i&1)?t1:t0);
  } else {
#pragma unroll
    for(int i=0;i<6;i+=2)qrow<Q>(u+i,row,false);
  }
}
DUAL_FN void runQMiddle(GF31* u,u32 x,u32 y,TrigGF31 t,bool inverse) {
  int2 s[6];
#pragma unroll
  for(int i=0;i<6;++i){s[i]=qpick<DQ0>(u[i]);}
  qmiddle<DQ0>(s,x,y,t,inverse);
#pragma unroll
  for(int i=0;i<6;++i)u[i]=qpack(s[i]);
}
#endif

#endif

void OVERLOAD fft2(GF31* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(GF31 *u) {
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 16
  fft16(u);
#elif PFA
  // Not used: PFA's radix-PFA is done by pfaMiddleIn / pfaMiddleOut
#else
#error UNRECOGNIZED MIDDLE
#endif
}

// GF31 twiddles in the middle trig table are stored times 2 unless MIDDLE_CHAIN31 is set, see cmulScaled and genMiddleTrigGF31
#if WAVEFRONT_R2
#define MIDDLE_TRIG31_SCALED (SMALL_HEIGHT * MIDDLE + WIDTH)
#else
#define WADDS(i, w2) u[i] = cmulScaled(u[i], w2)
#endif

void OVERLOAD middleMul(GF31 *u, u32 s, TrigGF31 trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

#if !MIDDLE_CHAIN31           // Read all trig values from memory

  for (u32 k = 1; k < MIDDLE; ++k) {
#if WAVEFRONT_R2
#if AMDGPU
    u[k] = cmulScaled(u[k], TFLOAD(&trig[MIDDLE_TRIG31_SCALED + s]));
#else
    WADD(k, TFLOAD(&trig[s]));
#endif
#else
    WADDS(k, TFLOAD(&trig[s]));
#endif
    s += SMALL_HEIGHT;
  }

#else

  // The powers of w (MIDDLE is 2, 4, 8 or 16): w^2 (and w^4, w^6 for MIDDLE 8) squared, w^3 cubed, w^5, w^7 as the pair w^6 * w, w^6 / w
  GF31 w = TFLOAD(&trig[s]);         // s / BIG_HEIGHT
  WADD(1, w);
  if (MIDDLE == 2) return;
  GF31 w2 = csqTrig(w), w3 = ccubeTrig(w2, w);
  WADD(2, w2);
  WADD(3, w3);
  if (MIDDLE == 4) return;
  if (MIDDLE == 8) {
    GF31 w4 = csqTrig(w2), w6 = csqTrig(w3), w5, w7;
    cmul_a_by_b_and_conjb(&w7, &w5, w6, w);
    WADD(4, w4);
    WADD(5, w5);
    WADD(6, w6);
    WADD(7, w7);
    return;
  }
  // MIDDLE == 16: a serial chain.  With u[16] live, computing the powers by squaring and pairing holds several at once and costs dozens of
  // registers (fftMiddleIn 100 -> 136 on sm_120).
  GF31 base = w3;
  for (u32 k = 4; k < MIDDLE; ++k) {
    base = cmul(base, w);
    WADD(k, base);
  }

#endif

}

#if PFA

// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN (GF31 section), w = the root of pfaRootOfUnity
void OVERLOAD pfaDftR(GF31 *a) {
#if WAVEFRONT_R2
#if PFA == 3
  fft3(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
#else
#if PFA == 3
  fft3(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#else
#error PFA
#endif
#endif
}

// The inverse DFT (up to a factor PFA) is the forward one with its outputs 1..PFA-1 reversed
void OVERLOAD pfaIdftR(GF31 *a) {
  pfaDftR(a);
  for (u32 k = 1; k <= (PFA - 1) / 2; ++k) { SWAP(a[k], a[PFA - k]); }
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(GF31 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    GF31 r[PFA];
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The middle trig table for PFA, see genMiddleTrigGF31.  With w a root of order PFA_L (a row) and b < PFA_BH a binary line:
//   at 0:                            trig2[k] = w^k for k < PFA_BH
//   at PFA_BH:                       the middleMul twiddles of a row, w^(WIDTH*y*k) at (k - 1) * SMALL_HEIGHT + y for k < PFA_M2
//   at SMALL_HEIGHT * (2*PFA_M2 - 1): trig2[k] / PFA for k < PFA_BH (GF31, GF61:  fftMiddleOut's normalization, see pfaTwiddleInv)
//   at SMALL_HEIGHT * (MIDDLE - 1):  trig1[k] = w^(PFA_BH*k) for k < WIDTH
// The twiddle w^(x*b) between the width step and the middle step of a row:
#if WAVEFRONT_R2
#ifndef PFA_TABLE_IN
#define PFA_TABLE_IN 1
#endif
#ifndef PFA_TABLE_OUT
#define PFA_TABLE_OUT 1
#endif
#if PFA_TABLE31 && (WIDTH!=512 || SMALL_HEIGHT!=512 || (MIDDLE!=6 && MIDDLE!=7))
#error Incompatible PFA shape
#endif
GF31 pfaQuarter31(u32 x,u32 b,TrigGF31 trig,u32 inverse){
  u32 k=x*b,quarter=WIDTH*PFA_BH/4;
  GF31 a=TFLOAD(&trig[PFA_PRE31_OFFSET+2*WIDTH*PFA_BH+inverse*quarter+k%quarter]);
  u32 t=k/quarter;
  if(t&1)a=U2(M31-a.y,a.x);
  if(t&2)a=U2(M31-a.x,M31-a.y);
  return a;
}
GF31 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigGF31 trig) {
#if PFA_TABLE31 == 3 && PFA_TABLE_IN
  return pfaQuarter31(x,b,trig,0);
#elif PFA_TABLE31 && PFA_TABLE_IN
  return TFLOAD(&trig[PFA_PRE31_OFFSET+b*WIDTH+x]);
#else
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}
// pfaTwiddle times 1/PFA (fftMiddleOut's normalization) from the copy of trig2 times 1/PFA at SMALL_HEIGHT * (2 * PFA_M2 - 1)
GF31 OVERLOAD pfaTwiddleInv(u32 x, u32 b, TrigGF31 trig) {
#if PFA_TABLE31 == 3 && PFA_TABLE_OUT
  return pfaQuarter31(x,b,trig,1);
#elif PFA_TABLE31 && PFA_TABLE_OUT
  return TFLOAD(&trig[PFA_PRE31_OFFSET+WIDTH*PFA_BH+x*PFA_BH+b]);
#else
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF31 trig2inv = trig + SMALL_HEIGHT * (2 * PFA_M2 - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig2inv[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
#else
GF31 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigGF31 trig) {
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
}
// pfaTwiddle times 1/PFA (fftMiddleOut's normalization) from the copy of trig2 times 1/PFA at SMALL_HEIGHT * (2 * PFA_M2 - 1)
GF31 OVERLOAD pfaTwiddleInv(u32 x, u32 b, TrigGF31 trig) {
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF31 trig2inv = trig + SMALL_HEIGHT * (2 * PFA_M2 - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig2inv[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}

// The middle step of a row: radix-PFA_M2 on u[0..PFA_M2-1], then the twiddles w^(WIDTH*y*k), as fft_MIDDLE + middleMul of a
// stock MIDDLE=PFA_M2 transform.  On SWAP_XY'd data (fftMiddleOut) the same code computes the inverse, in reverse order.
#if WAVEFRONT_R2

#if SIX31 && CUDA_BACKEND && HAS_PTX>=1200 && PFA==3 && PFA_M2==2 && WIDTH==512 && SMALL_HEIGHT==512 && (PFA_BH%3)==1
#define SIX31_ON 1
u32 row31A(u32 a,u32 b) {
  u32 c;
  __asm("{.reg .u32 t; add.cc.u32 t,%1,%2; addc.u32 t,t,0; addc.u32 %0,t,0;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
u32 row31S(u32 a,u32 b) {
  u32 c;
  // (-1)+1=0. Splitting the constants this way makes ptxas
  // combine both subtractions of the same borrow in one IADD3.X.
  __asm("{.reg .u32 t; sub.cc.u32 t,%1,%2; subc.u32 t,t,4294967295; subc.u32 %0,t,1;}"
        :"=r"(c):"r"(a),"r"(b));
  return c;
}
void row31B(GF31 *a,GF31 *b) {
  const GF31 x=*a,y=*b;
  *a=U2(row31A(x.x,y.x),row31A(x.y,y.y));
  *b=U2(row31S(x.x,y.x),row31S(x.y,y.y));
}
// The odd inputs r and i lie in [-P,P]. The constants c and d are
// congruent to the twiddle, with equal parity and |c|+|d| <= P.
// Therefore the product plus P*2^31 is even, within [P,2^63).
u32 row31D(i32 r,i32 c,i32 i,i32 d) {
  u64 v;
  const u64 bias=(u64)M31<<31;
#if 0
  v=(u64)((i64)r*c+(i64)i*d+(i64)bias);
#else
  __asm("{.reg .s64 t; mad.wide.s32 t,%1,%2,%5; mad.wide.s32 %0,%3,%4,t;}"
        :"=l"(v):"r"(r),"r"(c),"r"(i),"r"(d),"l"(bias));
#endif
  return row31A(lo32(v),hi32(v)<<1);
}
GF31 row31M(GF31 z,GF31 w) {
  const i32 x=(i32)(z.x-M31),y=(i32)(z.y-M31),c=(i32)w.x,d=(i32)w.y;
#if SIX31&32
  return U2(row31D(x,c,-y,d),row31D(x,d,y,c));
#else
  return U2(row31D(x,c,y,-d),row31D(x,d,y,c));
#endif
}

GF31 row31Add(GF31 a,GF31 b) {
  return U2(row31A(a.x,b.x),row31A(a.y,b.y));
}
GF31 row31Sub(GF31 a,GF31 b) {
  return U2(row31S(a.x,b.x),row31S(a.y,b.y));
}
u32 row31TakeW(u32 a) {
#if SIX31 & 16
  const u64 w=1513477735u;
#else
  const u64 w=M31-1513477735u;
#endif
  const u64 z=a*w;
  return row31A(lo32(z),hi32(z)<<1);
}
void row31Tri(GF31 *u) {
  const GF31 a=u[0],b=u[2],c=u[4];
#if SIX31 & 16
  const GF31 d=row31Sub(b,c);
#else
  const GF31 d=row31Sub(c,b);
#endif
  const GF31 r=U2(row31TakeW(d.x),row31TakeW(d.y));
  u[0]=row31Add(a,row31Add(b,c));
  u[2]=row31Add(row31Sub(a,c),r);
  u[4]=row31Sub(row31Sub(a,b),r);
}
GF31 row31Twice(GF31 v) { return U2(v.x<<1,v.y<<1); }
GF31 row31Half(GF31 v) { return U2(v.x>>1,v.y>>1); }
GF31 row31Prepare(GF31 b){
  const bool m=((b.x^b.y)&1)!=0;
  const bool q=b.x+b.y>M31;
  return U2(b.x-((m?b.x>b.y:q)?M31:0u),b.y-((m?b.y>b.x:q)?M31:0u));
}
void row31Row6(GF31 *u,u32 x,u32 y,TrigGF31 trig,bool inverse,bool rotate) {
  const u32 sz=WIDTH*PFA_BH, off=PFA_PRE31_OFFSET+sz*5/2;
  const GF31 w=TFLOAD(&trig[off+sz*2+y]);
  if(!inverse){
#pragma unroll
    for(u32 m=0;m<2;++m) {
      const u32 b=y+SMALL_HEIGHT*m;
#if SIX31 & 4
      const GF31 coeff=TFLOAD(&trig[off+b*WIDTH+x]);
#elif SIX31 & 8
      const GF31 coeff=pfaTwiddle(x,b,trig);
#else
      const GF31 coeff=row31Prepare(pfaTwiddle(x,b,trig));
#endif
#pragma unroll
      for(u32 j=m;j<6;j+=2) {
#if (SIX31 & 8) && !(SIX31 & 4)
        u[j]=row31Twice(cmul(u[j],coeff));
#else
        u[j]=row31M(row31Twice(u[j]),coeff);
#endif
      }
    }
  } else {
#pragma unroll
    for(u32 j=0;j<6;++j)u[j]=row31Twice(u[j]);
#pragma unroll
    for(u32 j=1;j<6;j+=2)u[j]=row31M(u[j],w);
  }
  row31Tri(u); row31Tri(u+1);
#pragma unroll
  for(u32 j=0;j<6;j+=2)row31B(u+j,u+j+1);
  if (!inverse){
#pragma unroll
    for(u32 j=1;j<6;j+=2)u[j]=row31M(u[j],w);
#pragma unroll
    for(u32 j=0;j<6;++j)u[j]=row31Half(u[j]);
  }else{
#pragma unroll
    for(u32 m=0;m<2;++m){
      const u32 b=y+SMALL_HEIGHT*m;
      GF31 a[3]={u[m],u[m+4],u[m+2]};
      if(rotate)pfaRotate(a,b%3,false);
#if SIX31 & 4
      const GF31 coeff=TFLOAD(&trig[off+sz+x*PFA_BH+b]);
#elif SIX31 & 8
      const GF31 coeff=pfaTwiddleInv(x,b,trig);
#else
      const GF31 coeff=row31Prepare(pfaTwiddleInv(x,b,trig));
#endif
#pragma unroll
      for(u32 j=0;j<3;++j){
#if (SIX31 & 8) && !(SIX31 & 4)
        u[m+2*j]=cmul(row31Half(a[j]),coeff);
#else
        u[m+2*j]=row31Half(row31M(a[j],coeff));
#endif
      }
    }
  }
}
#endif
#endif
void OVERLOAD pfaRowMiddle(GF31 *u, u32 y, TrigGF31 trig, bool inverse) {
#if PFA_M2 > 1
  TrigGF31 mm = trig + PFA_BH;
  if (inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
  if (!inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#endif
}

// fftMiddleIn for PFA: x is the width frequency, y the height position.  u[m] holds line pfaInIndex(m, y)*SMALL_HEIGHT + y
// (binary middle index m % PFA_M2), see pfaInIndex.  On output u[km + PFA_M2*k3] is row frequency k3, middle frequency km.
#if WAVEFRONT_R2
#if SCALE31_PFA && (PFA_TABLE31 != 1 || !PFA_TABLE_IN || !PFA_TABLE_OUT)
#error Scaled GF31 PFA requires the canonical full forward/inverse tables
#endif
void OVERLOAD pfaMiddleIn(GF31 *u, u32 x, u32 y, TrigGF31 trig) {
#if SIX31_ON && (SIX31 & 1)
  row31Row6(u,x,y,trig,false,false);
#else
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF31 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
#if SCALE31_PFA & 1
    // The full host table is canonical. Double once and reuse for all seven rows.
#if GF31_CENTER & 4
    GF31 w2=centerPrep31(w);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=center31Cmul(u[m2+PFA_M2*j],w2);
#else
    GF31 w2=U2(w.x+w.x,w.y+w.y);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale31Cmul(u[m2+PFA_M2*j],w2);
#endif
#else
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF31 a[PFA];
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
#endif
#else
void OVERLOAD pfaMiddleIn(GF31 *u, u32 x, u32 y, TrigGF31 trig) {
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF31 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF31 a[PFA];
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
#endif
}

// fftMiddleOut for PFA, the inverse of pfaMiddleIn on the SWAP_XY'd data of the inverse transform.  The binary parts of the
// inverse are forward transforms (conjugating a unit-circle root inverts it), but the root of unity of the radix-PFA is in Z/pZ
// and is its own conjugate, so the inverse radix-PFA is an explicit inverse DFT.  1/PFA is folded into the row twiddle
// (multiplying by an element of Z/pZ commutes with SWAP_XY), which leaves a power-of-two scale for the carry step to shift out.
void OVERLOAD pfaMiddleOut(GF31 *u, u32 x, u32 y, TrigGF31 trig, bool rotate) {
#if WAVEFRONT_R2
#if SIX31_ON && (SIX31 & 2)
  row31Row6(u,x,y,trig,true,rotate);
#else
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF31 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF31 w = pfaTwiddleInv(x, y + SMALL_HEIGHT * m2, trig);
#if SCALE31_PFA & 2
    // The full host table is canonical. Double once and reuse for all seven rows.
#if GF31_CENTER & 4
    GF31 w2=centerPrep31(w);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=center31Cmul(u[m2+PFA_M2*j],w2);
#else
    GF31 w2=U2(w.x+w.x,w.y+w.y);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale31Cmul(u[m2+PFA_M2*j],w2);
#endif
#else
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
#endif
#else
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF31 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF31 w = pfaTwiddleInv(x, y + SMALL_HEIGHT * m2, trig);
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
  }
#endif
}

#endif

void OVERLOAD middleMul2(GF31 *u, u32 x, u32 y, TrigGF31 trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  // First trig table comes after the MiddleMul trig table.  Second trig table comes after the first MiddleMul2 trig table.
  TrigGF31 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF31 trig2 = trig1 + WIDTH;
  // The first trig table can be shared with MiddleMul trig table if WIDTH = HEIGHT.
  if (WIDTH == SMALL_HEIGHT) trig1 = trig;

#if WAVEFRONT_R2
#if AMDGPU
  // The chain's table twiddles times 2 (see genMiddleTrigGF31 and cmulScaled)
  GF31 w2 = TFLOAD(&trig1[MIDDLE_TRIG31_SCALED + x]);         // x / (MIDDLE * WIDTH)
  u32 desired_root = x * y;
  GF31 base = cmulScaled(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[MIDDLE_TRIG31_SCALED + desired_root / SMALL_HEIGHT]));
#else
  GF31 w = TFLOAD(&trig1[x]);         // x / (MIDDLE * WIDTH)
  u32 desired_root = x * y;
  GF31 base = cmul(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[desired_root / SMALL_HEIGHT]));
#endif

  WADD(0, base);
  for (u32 k = 1; k < MIDDLE; ++k) {
#if AMDGPU
    base = cmulScaled(base, w2);
#else
    base = cmul(base, w);
#endif
#else
  GF31 w = TFLOAD(&trig1[x]);         // x / (MIDDLE * WIDTH), times 2 unless MIDDLE_CHAIN31.  trig2 is not scaled
  u32 desired_root = x * y;
  GF31 base = MIDDLE_CHAIN31 ? cmul(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[desired_root / SMALL_HEIGHT])) :
                               cmulScaled(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[desired_root / SMALL_HEIGHT]));

  WADD(0, base);
  for (u32 k = 1; k < MIDDLE; ++k) {
    base = MIDDLE_CHAIN31 ? cmul(base, w) : cmulScaled(base, w);
#endif
    WADD(k, base);
  }
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local Z31 *lds, GF31 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
  if (MIDDLE <= 16) {
    // Diagonal addressing, conflict-free at the default IN_SIZEX/OUT_SIZEX (see middleShuffleIdx)
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local Z31 *p1 = lds + p1idx;
    local Z31 *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
#if WAVEFRONT_R2
#if INPLACE && H7_X31
    // The second source column equals this thread's first destination.
    // Each thread alone owns all MIDDLE rows there. Swapping p1 and p2
    // transposes in the other direction and saves the middle barrier.
    for (int i = 0; i < MIDDLE; ++i) { p2[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p1[workgroupSize * i]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  } else {
    // Half the LDS of the MIDDLE <= 16 case (as the FP64 version above MIDDLE=8): each component in two passes of half the elements.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local Z31 *p1 = lds + p1idx;
    local Z31 *p2 = lds + p2idx;
    const u32 nh = (MIDDLE + 1) / 2;
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].x; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * (i - nh)]; }
    bar();
    for (int i = 0; i < nh; ++i) { p1[i * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < nh; ++i) { u[i].y = p2[workgroupSize * i]; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { p1[(i - nh) * workgroupSize] = u[i].y; }
    bar();
    for (int i = nh; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * (i - nh)]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global GF31 *out, GF31 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place TILE32 x TILE32 transpose during fftMiddleIn/Out
#if WAVEFRONT_R2

// All middle rows are written before the barrier, so a row permutation
// can be encoded in LDS addresses instead of a register select network.
void middleShuffleTile31(local GF31 *lds, GF31 *u, bool rotate, u32 heightPos) {
  u32 p1,p2; middleShuffleIdx((INPLACE_TILE31*INPLACE_TILE31),INPLACE_TILE31,&p1,&p2);
#if NTT_PARITY_TILE(NTT_TRANSPOSE31)
  // The read index of phase 0 becomes this lane's write index in phase 1.
  // Other lanes own different columns, so no inter-phase overwrite can
  // race a pending read. Each parity class is closed under pfaInIndex.
  const u32 tileArea = INPLACE_TILE31 * INPLACE_TILE31;
  for (u32 parity = 0; parity < 2; ++parity) {
    const u32 writeIndex = parity ? p2 : p1;
    const u32 readIndex = parity ? p1 : p2;
    for (u32 j = 0; j < MIDDLE / 2; ++j) {
      const u32 i = 2 * j + parity;
      const u32 row = rotate ? MIDDLE_IN_INDEX(i, heightPos) / 2 : j;
      lds[row * tileArea + writeIndex] = u[i];
    }
    bar();
    for (u32 j = 0; j < MIDDLE / 2; ++j) u[2 * j + parity] = lds[j * tileArea + readIndex];
  }
#else
  for (u32 i=0;i<MIDDLE;++i) {
    u32 row=rotate ? MIDDLE_IN_INDEX(i,heightPos) : i;
    lds[row*(INPLACE_TILE31*INPLACE_TILE31)+p1]=u[i];
  }
  bar();
  for (u32 i=0;i<MIDDLE;++i) u[i]=lds[i*(INPLACE_TILE31*INPLACE_TILE31)+p2];
#endif
}

#ifndef XBUF31
#define XBUF31 1
#endif
void OVERLOAD middleShuffle(local GF31 *lds, GF31 *u) {
#if XBUF31 > 1
  // Each chunk reads the inverse permutation of the one it writes.
  // Its reader is the *only* writer of this slot in the next chunk.
  // No read-complete barrier is required, including for a partial tail.
  const u32 n=INPLACE_TILE31,area=n*n;
  const u32 x=get_local_id(0)%n,y=get_local_id(0)/n;
  const u32 a=(x*n+y)^x,b=(y*n+x)^y;
#pragma unroll
  for(u32 j=0;j<MIDDLE;j+=XBUF31) {
    const u32 w=((j/XBUF31)&1)?b:a,r=((j/XBUF31)&1)?a:b;
#pragma unroll
    for(u32 k=0;k<XBUF31;++k) if(j+k<MIDDLE)lds[k*area+w]=u[j+k];
    bar();
#pragma unroll
    for(u32 k=0;k<XBUF31;++k) if(j+k<MIDDLE)u[j+k]=lds[k*area+r];
  }
#else
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE31;
  u32 x = me % INPLACE_TILE31;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE31 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE31 + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE31 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE31 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE31 + y ^ x];
  }
#endif
#else
void OVERLOAD middleShuffle(local GF31 *lds, GF31 *u) {
  u32 me = get_local_id(0);
  u32 y = me / TILE32;
  u32 x = me % TILE32;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * TILE32 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * TILE32 + y] = u[i];"
    bar();
    u[i] = lds[y * TILE32 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * TILE32 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * TILE32 + y ^ x];
  }
#endif
}

#endif


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#if NTT_GF61

void OVERLOAD fft2(GF61* u) { X2(u[0], u[1]); }

void OVERLOAD fft_MIDDLE(GF61 *u) {
#if MIDDLE == 1
  // Do nothing
#elif MIDDLE == 2
  fft2(u);
#elif MIDDLE == 4
  fft4(u);
#elif MIDDLE == 8
  fft8(u);
#elif MIDDLE == 16
  fft16(u);
#elif PFA
  // Not used: PFA's radix-PFA is done by pfaMiddleIn / pfaMiddleOut
#else
#error UNRECOGNIZED MIDDLE
#endif
}

// The Karatsuba terms of the middle table's twiddle trig[k] are at trig[MIDDLE_PRE61 + k], read where CMUL61WHERE says so (see
// genMiddleTrigGF61)
#if WAVEFRONT_R2
#define MIDDLE_TRIG61_SCALED (SMALL_HEIGHT * MIDDLE + WIDTH)
#define MIDDLE_TRIG61_B4 (MIDDLE_TRIG61_SCALED + SMALL_HEIGHT * (MIDDLE - 1) + WIDTH)
// Not at MIDDLE >= 16 with INPLACE=0:  there the larger table costs more than the shorter cmuls save (RX 7900 XTX); in place it pays
#define MIDDLE_SCALED61 (AMDGPU && !(MIDDLE_KERNEL && MIDDLE >= 16 && INPLACE == 0))
#else
#define MIDDLE_PRE61 (SMALL_HEIGHT * MIDDLE + WIDTH)
#endif

void OVERLOAD middleMul(GF61 *u, u32 s, TrigGF61 trig) {
  assert(s < SMALL_HEIGHT);
  if (MIDDLE == 1) return;

#if !MIDDLE_CHAIN61           // Read all trig values from memory

  // Left to itself ROCm keeps this loop and the one in middleMul2 rolled at MIDDLE=16, which puts u[] in scratch
  #pragma unroll
  for (u32 k = 1; k < MIDDLE; ++k) {
#if WAVEFRONT_R2
#if MIDDLE_SCALED61
    u[k] = cmulScaled(u[k], TFLOAD(&trig[MIDDLE_TRIG61_B4 + s]), TFLOAD(&trig[MIDDLE_TRIG61_SCALED + s]));
#else
    WADD(k, TFLOAD(&trig[s]));
#endif
#else
    u[k] = cmulTwid(u[k], trig, s, MIDDLE_PRE61, CMUL61_MID);
#endif
    s += SMALL_HEIGHT;
  }

#else

  // The powers of w (MIDDLE is 2, 4, 8 or 16): w^2 (and w^4, w^6 for MIDDLE 8) squared, w^3 cubed, w^5, w^7 as the pair w^6 * w, w^6 / w
  GF61 w = TFLOAD(&trig[s]);         // s / BIG_HEIGHT
  WADD(1, w);
  if (MIDDLE == 2) return;
  GF61 w2 = csqTrig(w), w3 = ccubeTrig(w2, w);
  WADD(2, w2);
  WADD(3, w3);
  if (MIDDLE == 4) return;
  if (MIDDLE == 8) {
    GF61 w4 = csqTrig(w2), w6 = csqTrig(w3), w5, w7;
    cmul_a_by_b_and_conjb(&w7, &w5, w6, w);
    WADD(4, w4);
    WADD(5, w5);
    WADD(6, w6);
    WADD(7, w7);
    return;
  }
  // MIDDLE == 16: a serial chain.  With u[16] live, computing the powers by squaring and pairing holds several at once and costs dozens of
  // registers (fftMiddleIn 100 -> 136 on sm_120).
  GF61 base = w3;
  for (u32 k = 4; k < MIDDLE; ++k) {
    base = cmul(base, w);
    WADD(k, base);
  }

#endif

}

#if PFA

// Forward PFA-point DFT, y_j = sum_k a_k w^(jk) in natural order: the hand-tuned fftN (GF61 section), w = the root of pfaRootOfUnity
void OVERLOAD pfaDftR(GF61 *a) {
#if WAVEFRONT_R2
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#elif PFA == 21
  fft21(a);
#elif PFA == 25
  fft25(a);
#elif PFA == 33
  fft33(a);
#else
#error PFA
#endif
#else
#if PFA == 3
  fft3(a);
#elif PFA == 5
  fft5(a);
#elif PFA == 7
  fft7(a);
#elif PFA == 9
  fft9(a);
#elif PFA == 11
  fft11(a);
#elif PFA == 15
  fft15(a);
#else
#error PFA
#endif
#endif
}

// The inverse DFT (up to a factor PFA) is the forward one with its outputs 1..PFA-1 reversed
void OVERLOAD pfaIdftR(GF61 *a) {
  pfaDftR(a);
  for (u32 k = 1; k <= (PFA - 1) / 2; ++k) { SWAP(a[k], a[PFA - k]); }
}

// Rotate a[0..PFA-1] by a run-time amount t < PFA: right (a[i] = a[i - t]) or left (a[i] = a[i + t]), one select per bit of t
void OVERLOAD pfaRotate(GF61 *a, u32 t, bool right) {
  for (u32 bit = 1; bit < PFA; bit *= 2) {
    GF61 r[PFA];
#if HAS_ASM && PFA >= 9    // Select values, not addresses: else LLVM loads a[] at a selected index, which keeps a[] in scratch
    for (u32 i = 0; i < PFA; ++i) { OPAQUE(a[i].x); OPAQUE(a[i].y); }
#endif
    for (u32 i = 0; i < PFA; ++i) { r[i] = (t & bit) ? a[(i + (right ? PFA - bit : bit)) % PFA] : a[i]; }
    for (u32 i = 0; i < PFA; ++i) { a[i] = r[i]; }
  }
}

// The middle trig table for PFA, see genMiddleTrigGF61.  With w a root of order PFA_L (a row) and b < PFA_BH a binary line:
//   at 0:                            trig2[k] = w^k for k < PFA_BH
//   at PFA_BH:                       the middleMul twiddles of a row, w^(WIDTH*y*k) at (k - 1) * SMALL_HEIGHT + y for k < PFA_M2
//   at SMALL_HEIGHT * (2*PFA_M2 - 1): trig2[k] / PFA for k < PFA_BH (GF31, GF61:  fftMiddleOut's normalization, see pfaTwiddleInv)
//   at SMALL_HEIGHT * (MIDDLE - 1):  trig1[k] = w^(PFA_BH*k) for k < WIDTH
// The twiddle w^(x*b) between the width step and the middle step of a row:
#if WAVEFRONT_R2
#ifndef PFA_TABLE_IN
#define PFA_TABLE_IN 1
#endif
#ifndef PFA_TABLE_OUT
#define PFA_TABLE_OUT 1
#endif
#if (PFA_TABLE61 || PFA_DEFER61 || SCALE61_PFA) && (WIDTH!=512 || SMALL_HEIGHT!=512 || (MIDDLE!=6 && MIDDLE!=7 && MIDDLE!=9))
#error Incompatible PFA shape
#endif

#if WIDE_MID && CUDA_BACKEND && HAS_PTX>=1200 && WIDTH==512 && SMALL_HEIGHT==512 && (MIDDLE==6 || MIDDLE==7 || MIDDLE==9)
#define WIDE_MID_OK 1
// b = s+2^30 t, balanced within +/-2^29 and +/-2^30.
// a = x+2^32 h, so ab=D+2^30 C where
// D=xs+2ht, C=xt+4hs. For the two successive terms the
// diagonal is bounded by 2.5*2^61 and |C| by 3.5*2^61.
u64 wmStep(i32 x,i32 y,u64 z){
  u64 v;
  __asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(x),"r"(y),"l"(z));
  return v;
}
GF61 wmProduct(u64 a,u64 b,GF61 z){
  const i32 x=(i32)a,h=(i32)hi32(a+0x80000000ull);
  const i32 s=(i32)b,t=hi32(b);
#if WIDE_MID&4
  const u64 d=wmStep(x,s,wmStep(h,(u32)t*2u,z.x));
  const u64 c=wmStep(h,(u32)s*4u,wmStep(x,t,z.y));
#else
  const u64 d=wmStep(h,(u32)t*2u,wmStep(x,s,z.x));
  const u64 c=wmStep(x,t,wmStep(h,(u32)s*4u,z.y));
#endif
  return U2(d,c);
}
u64 wmFinish(GF61 r,u32 one){
  const u64 v=wmStep(hi32(r.y),one+one,r.x);
  u64 z;
  __asm("mad.wide.u32 %0,%1,%2,%3;":"=l"(z):"r"(lo32(r.y)),"r"(one<<30),"l"(v));
  return modM61(z);
}
GF61 wmCmul(GF61 a,u64 b,GF61 pre) {
  u32 one;
  __asm("mov.u32 %0,%%nctaid.z;":"=r"(one));
  const GF61 z=wmProduct(a.x+a.y,b,U2(3*M61,(u64)0));
  return U2(wmFinish(wmProduct(a.y,pre.y,z),one),wmFinish(wmProduct(a.x,pre.x,z),one));
}
u64 wmPack(u64 b) {
  if(b>=M61)b-=M61;
  const u64 a=b>=((1ull<<60)-(1ull<<29))?b-M61:b;
  const u32 s=(i32)(lo32(a)<<2)>>2;
  return make_u64((u32)((a+(1ull<<29))>>30),s);
}
#endif

#if SIX61 && (!(SIX61 & 4) || WIDE_MID_OK) && CUDA_BACKEND && HAS_PTX>=1200 && PFA==3 && PFA_M2==2 && WIDTH==512 && SMALL_HEIGHT==512 && (PFA_BH%3)==1
#define SIX61_ON 1
// Bind a 3-point transform to the binary row butterfly before
// reducing. The two dimensions commute once the row twiddle
// is moved to its outside edge. Outputs are unsigned bit patterns
// of possibly negative sums until the last, biased reduction.
void weakTri61(GF61 *a) {
  const u64 c=(M61-1669582390241348315ull)<<3;
  const GF61 d=a[4]+U2(2*M61,2*M61)-a[2];
  const GF61 r=U2(scale61Fold(mul64(d.x,c)),scale61Fold(mul64(d.y,c)));
  const GF61 x=a[0],y=a[2],z=a[4];
  a[0]=x+y+z;
  a[2]=x-z+r;
  a[4]=x-y-r;
}
void mergeTri61(GF61 *u) {
  weakTri61(u);
  weakTri61(u+1);
#pragma unroll
  for(u32 j=0;j<3;++j){
    const u64 sb=(j==0?0u:j==1?2u:6u)*M61;
    const GF61 a=u[j*2],b=u[j*2+1];
#if SIX61 & 16
    const GF61 d=a+U2(4*M61,4*M61);
    u[j*2]  =modM61(d+(b+U2(sb-4*M61,sb-4*M61)));
    u[j*2+1]=modM61(d-b);
#else
    u[j*2]  =modM61(a+b+U2(sb,sb));
    u[j*2+1]=modM61(a-b+U2(4*M61,4*M61));
#endif
  }
}
void edgeTri61(GF61 *u,u32 y,TrigGF61 trig) {
  const GF61 w=TFLOAD(&trig[PFA_BH+y]);
#if UM61_ON
#pragma unroll
  for(u32 j=1;j<6;j+=2) u[j]=umTwiddle(u[j],w);
#elif SIX61 & 4
  const u64 bx=wmPack(w.x);
  const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
  for(u32 j=1;j<6;j+=2)u[j]=wmCmul(u[j],bx,pre);
#elif SIX61 & 8
  const u64 wp=w.y+M61-w.x, wn=2*M61-w.x-w.y;
  const GF61 b=U2(w.x<<3,(u64)0);
  const GF61 pre=U2(min(wp,wp-M61)<<3,min(wn,wn-M61)<<3);
#pragma unroll
  for(u32 j=1;j<6;j+=2)u[j]=scale61Cmul(u[j],b,pre);
#else
#pragma unroll
  for(u32 j=1;j<6;j+=2)u[j]=cmul(u[j],w);
#endif
}
#endif
GF61 pfaQuarter61(u32 x,u32 b,TrigGF61 trig,u32 inverse) {
  u32 k=x*b,quarter=WIDTH*PFA_BH/4;
  TrigGF61 address=trig+PFA_PRE61_OFFSET+4*WIDTH*PFA_BH+inverse*quarter+k%quarter;
#if PFA_QLOAD == 1
  GF61 a=LOAD(address);
#elif PFA_QLOAD == 2
  GF61 a=L2LOAD(address);
#else
  GF61 a=TFLOAD(address);
#endif
  u32 turn=k/quarter;
  // These roots are in0..M; choosing M forzero is valid for the existing cmul.
  if(turn&1)a=U2(M61-a.y,a.x);
  if(turn&2)a=U2(M61-a.x,M61-a.y);
  return a;
}
GF61 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigGF61 trig) {
#if PFA_TABLE61 == 3 && PFA_TABLE_IN
  return pfaQuarter61(x,b,trig,0);
#elif PFA_TABLE61 && PFA_TABLE_IN
  // Inverse calls swapx/y; use the symmetric table's transposed coordinate
  // so adjacent physicalx lanes still read adjacent values.
  return TFLOAD(&trig[PFA_PRE61_OFFSET+b*WIDTH+x]);
#else
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
}
// pfaTwiddle times 1/PFA (fftMiddleOut's normalization) from the copy of trig2 times 1/PFA at SMALL_HEIGHT * (2 * PFA_M2 - 1)
GF61 OVERLOAD pfaTwiddleInv(u32 x, u32 b, TrigGF61 trig) {
#if PFA_TABLE61 == 3 && PFA_TABLE_OUT
  return pfaQuarter61(x,b,trig,1);
#elif PFA_TABLE61 && PFA_TABLE_OUT
  // Inverse calls swapx/y; use the symmetric table's transposed coordinate
  // so adjacent physicalx lanes still read adjacent values.
  return TFLOAD(&trig[PFA_PRE61_OFFSET+WIDTH*PFA_BH+x*PFA_BH+b]);
#else
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF61 trig2inv = trig + SMALL_HEIGHT * (2 * PFA_M2 - 1);
  u32 desired_root = x * b;
  return cmul(TFLOAD(&trig2inv[desired_root % PFA_BH]), TFLOAD(&trig1[desired_root / PFA_BH]));
#endif
#else
GF61 OVERLOAD pfaTwiddle(u32 x, u32 b, TrigGF61 trig) {
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  u32 desired_root = x * b;
  return cmulTwid(TFLOAD(&trig[desired_root % PFA_BH]), trig1, desired_root / PFA_BH, MIDDLE_PRE61, CMUL61_MID2);
}
// pfaTwiddle times 1/PFA (fftMiddleOut's normalization) from the copy of trig2 times 1/PFA at SMALL_HEIGHT * (2 * PFA_M2 - 1)
GF61 OVERLOAD pfaTwiddleInv(u32 x, u32 b, TrigGF61 trig) {
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF61 trig2inv = trig + SMALL_HEIGHT * (2 * PFA_M2 - 1);
  u32 desired_root = x * b;
  return cmulTwid(TFLOAD(&trig2inv[desired_root % PFA_BH]), trig1, desired_root / PFA_BH, MIDDLE_PRE61, CMUL61_MID2);
#endif
}

// The middle step of a row: radix-PFA_M2 on u[0..PFA_M2-1], then the twiddles w^(WIDTH*y*k), as fft_MIDDLE + middleMul of a
// stock MIDDLE=PFA_M2 transform.  On SWAP_XY'd data (fftMiddleOut) the same code computes the inverse, in reverse order.
void OVERLOAD pfaRowMiddle(GF61 *u, u32 y, TrigGF61 trig, bool inverse) {
#if PFA_M2 > 1
  TrigGF61 mm = trig + PFA_BH;
#if WAVEFRONT_R2
  if (inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#else
  if (inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmulTwid(u[k], mm, (k - 1) * SMALL_HEIGHT + y, MIDDLE_PRE61, CMUL61_MID); } }
#endif
#if PFA_M2 == 2
  X2(u[0], u[1]);
#else
  fft4(u);
#endif
#if WAVEFRONT_R2
  if (!inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmul(u[k], TFLOAD(&mm[(k - 1) * SMALL_HEIGHT + y])); } }
#else
  if (!inverse) { for (u32 k = 1; k < PFA_M2; ++k) { u[k] = cmulTwid(u[k], mm, (k - 1) * SMALL_HEIGHT + y, MIDDLE_PRE61, CMUL61_MID); } }
#endif
#endif
}

// MIDDLE 10, 12 and 14 (PFA_M2 > 1) on AMD:  rolled m2 and k3 loops index u[] at run time, which puts it in scratch (176-240 bytes on
// gfx1100 and gfx906), so every loop is unrolled.  Unrolled, fftMiddleOut interleaves the columns and hoists their twiddle loads until it
// needs up to 2.5x the registers (gfx1100 MIDDLE 14: 98 -> 244 VGPRs), and so does fftMiddleIn at MIDDLE 14 on gfx906 (past the 128-VGPR
// cliff).  There each column applies its twiddle in the radix-PFA pass, and PFA_FENCE at the start of each column (and before the rows)
// keeps the columns apart; y passes through it so that the column's twiddle loads stay after it.  Elsewhere the fence costs about 1 %.
#if WAVEFRONT_R2
#define PFA_M2_UNROLL (HAS_ASM && PFA_M2 > 1 && MIDDLE > 8)
#if PFA_M2_UNROLL
#define PFA_UNROLL _Pragma("unroll")
#define PFA_FENCE(b) do { for (u32 i = 0; i < MIDDLE; ++i) { OPAQUE(u[i].x); OPAQUE(u[i].y); } OPAQUE(b); } while (0)
#else
#define PFA_UNROLL
#endif

// fftMiddleIn for PFA: x is the width frequency, y the height position.  u[m] holds line pfaInIndex(m, y)*SMALL_HEIGHT + y
// (binary middle index m % PFA_M2), see pfaInIndex.  On output u[km + PFA_M2*k3] is row frequency k3, middle frequency km.
#if PFA_M2_UNROLL && PFA >= 7
void OVERLOAD pfaMiddleIn(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
  #pragma unroll
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 yf = y;
    PFA_FENCE(yf);
    GF61 w = pfaTwiddle(x, yf + SMALL_HEIGHT * m2, trig);                // The same for all rows
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF61 a[PFA];
    #pragma unroll
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = cmul(u[m2 + PFA_M2 * j], w); }
    pfaDftR(a);
    #pragma unroll
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  u32 yf = y;
  PFA_FENCE(yf);
  #pragma unroll
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}
#else
void OVERLOAD pfaMiddleIn(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
#if PFA_DEFER61 && PFA_M2!=1
#error The twiddle cannot cross the binary row transform
#endif
#if !PFA_DEFER61
  PFA_UNROLL
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF61 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
#if WIDE_MID_OK && (WIDE_MID & 1)
    const u64 bx=wmPack(w.x);
    const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=wmCmul(u[m2+PFA_M2*j],bx,pre);
#elif (SCALE61_PFA & 1) || (PFA_TABLE61 == 2 && PFA_TABLE_IN)
    GF61 d=TFLOAD(&trig[PFA_PRE61_OFFSET+2*WIDTH*PFA_BH+(y+m2*SMALL_HEIGHT)*WIDTH+x]);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale61Cmul(u[m2+PFA_M2*j],U2(w.x<<3,(u64)0),d);
#else
#if PFA >= 9    // A rolled loop indexes u[] at run time, which puts it in scratch (below 9 the kernels have none either way)
    #pragma unroll
#else
    PFA_UNROLL
#endif
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
#endif
#if SIX61_ON && (SIX61 & 1)
  mergeTri61(u);
  edgeTri61(u,y,trig);
#else
  PFA_UNROLL
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF61 a[PFA];
    PFA_UNROLL
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = u[m2 + PFA_M2 * j]; }
    pfaDftR(a);
    PFA_UNROLL
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  PFA_UNROLL
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
#endif
#if PFA_DEFER61
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF61 w = pfaTwiddle(x, y + SMALL_HEIGHT * m2, trig);                 // The same for all rows
#if WIDE_MID_OK && (WIDE_MID & 1)
    const u64 bx=wmPack(w.x);
    const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=wmCmul(u[m2+PFA_M2*j],bx,pre);
#elif (SCALE61_PFA & 1) || (PFA_TABLE61 == 2 && PFA_TABLE_IN)
    GF61 d=TFLOAD(&trig[PFA_PRE61_OFFSET+2*WIDTH*PFA_BH+(y+m2*SMALL_HEIGHT)*WIDTH+x]);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale61Cmul(u[m2+PFA_M2*j],U2(w.x<<3,(u64)0),d);
#else
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
#endif

}
#endif
#else
#if (HAS_ASM && PFA_M2 > 1 && MIDDLE > 8)
#define PFA_FENCE(b) do { for (u32 i = 0; i < MIDDLE; ++i) { OPAQUE(u[i].x); OPAQUE(u[i].y); } OPAQUE(b); } while (0)
#else
#define PFA_FENCE(b)
#endif

// fftMiddleIn for PFA: x is the width frequency, y the height position.  u[m] holds line pfaInIndex(m, y)*SMALL_HEIGHT + y
// (binary middle index m % PFA_M2), see pfaInIndex.  On output u[km + PFA_M2*k3] is row frequency k3, middle frequency km.
void OVERLOAD pfaMiddleIn(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
  #pragma unroll
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 yf = y;
    PFA_FENCE(yf);
    GF61 w = pfaTwiddle(x, yf + SMALL_HEIGHT * m2, trig);                // The same for all rows
    // Put the rows in order: a fixed permutation (readMiddleInLine did the rotation by t = (m2*SMALL_HEIGHT + y) % PFA, see pfaInIndex)
    GF61 a[PFA];
    #pragma unroll
    for (u32 j = 0; j < PFA; ++j) { a[j * (PFA_BH % PFA) % PFA] = cmul(u[m2 + PFA_M2 * j], w); }
    pfaDftR(a);
    #pragma unroll
    for (u32 k3 = 0; k3 < PFA; ++k3) { u[m2 + PFA_M2 * k3] = a[k3]; }
  }
  PFA_FENCE(y);
  #pragma unroll
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, false); }
}
#endif

// fftMiddleOut for PFA, the inverse of pfaMiddleIn on the SWAP_XY'd data of the inverse transform.  The binary parts of the
// inverse are forward transforms (conjugating a unit-circle root inverts it), but the root of unity of the radix-PFA is in Z/pZ
// and is its own conjugate, so the inverse radix-PFA is an explicit inverse DFT.  1/PFA is folded into the row twiddle
// (multiplying by an element of Z/pZ commutes with SWAP_XY), which leaves a power-of-two scale for the carry step to shift out.
#if WAVEFRONT_R2
#if PFA_M2_UNROLL
void OVERLOAD pfaMiddleOut(GF61 *u, u32 x, u32 y, TrigGF61 trig, bool rotate) {
  #pragma unroll
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  #pragma unroll
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 yf = y;
    PFA_FENCE(yf);
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF61 a[PFA];
    #pragma unroll
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    GF61 w = pfaTwiddleInv(x, yf + SMALL_HEIGHT * m2, trig);
    #pragma unroll
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(a[j * (PFA_BH % PFA) % PFA], w); }
  }
}
#else
void OVERLOAD pfaMiddleOut(GF61 *u, u32 x, u32 y, TrigGF61 trig, bool rotate) {
#if SIX61_ON && (SIX61 & 2)
  edgeTri61(u,y,trig);
  mergeTri61(u);
#pragma unroll
  for (u32 m2=0;m2<2;++m2) {
    GF61 a[3]={u[m2],u[4+m2],u[2+m2]};
    if(rotate)pfaRotate(a,(m2*SMALL_HEIGHT+y)%3,false);
#pragma unroll
    for(u32 j=0;j<3;++j)u[m2+2*j]=a[j];
  }
#else
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF61 a[PFA];
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = a[j * (PFA_BH % PFA) % PFA]; }
  }
#endif
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    GF61 w = pfaTwiddleInv(x, y + SMALL_HEIGHT * m2, trig);
#if WIDE_MID_OK && (WIDE_MID & 2)
    const u64 bx=wmPack(w.x);
    const GF61 pre=U2(wmPack(w.y+M61-w.x),wmPack(2*M61-w.x-w.y));
#pragma unroll
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=wmCmul(u[m2+PFA_M2*j],bx,pre);
#elif (SCALE61_PFA & 2) || (PFA_TABLE61 == 2 && PFA_TABLE_OUT)
    GF61 d=TFLOAD(&trig[PFA_PRE61_OFFSET+3*WIDTH*PFA_BH+x*PFA_BH+y+m2*SMALL_HEIGHT]);
    for(u32 j=0;j<PFA;++j)u[m2+PFA_M2*j]=scale61Cmul(u[m2+PFA_M2*j],U2(w.x<<3,(u64)0),d);
#else
#if PFA >= 9    // A rolled loop indexes u[] at run time, which puts it in scratch (below 9 the kernels have none either way)
    #pragma unroll
#endif
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(u[m2 + PFA_M2 * j], w); }
#endif
  }
}
#endif
#else
void OVERLOAD pfaMiddleOut(GF61 *u, u32 x, u32 y, TrigGF61 trig, bool rotate) {
  #pragma unroll
  for (u32 k3 = 0; k3 < PFA; ++k3) { pfaRowMiddle(u + PFA_M2 * k3, y, trig, true); }
  #pragma unroll
  for (u32 m2 = 0; m2 < PFA_M2; ++m2) {
    u32 yf = y;
    PFA_FENCE(yf);
    u32 t = (m2 * SMALL_HEIGHT + y) % PFA;
    GF61 a[PFA];
    #pragma unroll
    for (u32 k3 = 0; k3 < PFA; ++k3) { a[k3] = u[m2 + PFA_M2 * k3]; }
    pfaIdftR(a);
    if (rotate) { pfaRotate(a, t, false); }       // Else middleShuffle does it (see SHUFFLE_ROW)
    GF61 w = pfaTwiddleInv(x, yf + SMALL_HEIGHT * m2, trig);
    #pragma unroll
    for (u32 j = 0; j < PFA; ++j) { u[m2 + PFA_M2 * j] = cmul(a[j * (PFA_BH % PFA) % PFA], w); }
  }
}
#endif

#endif

void OVERLOAD middleMul2(GF61 *u, u32 x, u32 y, TrigGF61 trig) {
  assert(x < WIDTH);
  assert(y < SMALL_HEIGHT);

  // First trig table comes after the MiddleMul trig table.  Second trig table comes after the first MiddleMul2 trig table.
  TrigGF61 trig1 = trig + SMALL_HEIGHT * (MIDDLE - 1);
  TrigGF61 trig2 = trig1 + WIDTH;
  // The first trig table can be shared with MiddleMul trig table if WIDTH = HEIGHT and both are stored alike (see genMiddleTrigGF61).
#if WAVEFRONT_R2
  if (WIDTH == SMALL_HEIGHT) trig1 = trig;

  GF61 w = TFLOAD(&trig1[x]);                      // x / (MIDDLE * WIDTH)
  u32 desired_root = x * y;
#if MIDDLE_SCALED61
  // The chain's table twiddles by their scaled Karatsuba terms (see genMiddleTrigGF61 and cmulScaled)
  GF61 wK4 = TFLOAD(&trig1[MIDDLE_TRIG61_SCALED + x]), wB4 = TFLOAD(&trig1[MIDDLE_TRIG61_B4 + x]);
  GF61 base = cmulScaled(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[MIDDLE_TRIG61_B4 + desired_root / SMALL_HEIGHT]),
                         TFLOAD(&trig1[MIDDLE_TRIG61_SCALED + desired_root / SMALL_HEIGHT]));
#else
  GF61 base = cmul(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), TFLOAD(&trig1[desired_root / SMALL_HEIGHT]));
#endif
#else
  if (WIDTH == SMALL_HEIGHT && !MIDDLE_CHAIN61 && CMUL61_MID == CMUL61_MID2) trig1 = trig;

  GF61 w = TFLOAD(&trig1[x]);                      // x / (MIDDLE * WIDTH)
  GF61 wpre = CMUL61_MID2 ? TFLOAD(&trig1[MIDDLE_PRE61 + x]) : U2((Z61) 0, (Z61) 0);
  u32 desired_root = x * y;
  GF61 base = cmulTwid(TFLOAD(&trig2[desired_root % SMALL_HEIGHT]), trig1, desired_root / SMALL_HEIGHT, MIDDLE_PRE61, CMUL61_MID2);
#endif

  WADD(0, base);
  #pragma unroll
  for (u32 k = 1; k < MIDDLE; ++k) {
#if WAVEFRONT_R2
#if MIDDLE_SCALED61
    base = cmulScaled(base, wB4, wK4);
#else
    base = cmul(base, w);
#endif
#else
    base = CMUL61_MID2 ? cmulTwid(base, w, wpre) : cmulTwid(base, w);
#endif
    WADD(k, base);
  }
}

// Do a partial transpose during fftMiddleIn/Out
void OVERLOAD middleShuffle(local Z61 *lds, GF61 *u, u32 workgroupSize, u32 blockSize, bool pfaRows, u32 y) {
  u32 me = get_local_id(0);
#if WAVEFRONT_R2
#if INPLACE && H7_X61 && MIDDLE == 9
  if (true) {
#else
  if (MIDDLE <= 8) {
#endif
#else
  if (MIDDLE <= 8) {
#endif
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local Z61 *p1 = lds + p1idx;
    local Z61 *p2 = lds + p2idx;
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].x = p2[workgroupSize * i]; }
#if WAVEFRONT_R2
#if INPLACE && H7_X61
    // The second source column equals this thread's first destination.
    // Each thread alone owns all MIDDLE rows there. Swapping p1 and p2
    // transposes in the other direction and saves the middle barrier.
    for (int i = 0; i < MIDDLE; ++i) { p2[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p1[workgroupSize * i]; }
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
#else
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = u[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { u[i].y = p2[workgroupSize * i]; }
#endif
  } else {
    // Half the LDS of the MIDDLE <= 8 case: move 4-byte pieces, see middleShuffleIdx.
    u32 p1idx, p2idx;
    middleShuffleIdx(workgroupSize, blockSize, &p1idx, &p2idx);
    local int *p1 = ((local int*) lds) + p1idx;
    local int *p2 = ((local int*) lds) + p2idx;
    int4 *pu = (int4 *)u;

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].x; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].x = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].y; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].y = p2[workgroupSize * i]; }
    bar();

    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].z; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].z = p2[workgroupSize * i]; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { p1[SHUFFLE_ROW(i) * workgroupSize] = pu[i].w; }
    bar();
    for (int i = 0; i < MIDDLE; ++i) { pu[i].w = p2[workgroupSize * i]; }
  }
}

// Do a partial transpose during fftMiddleIn/Out and write the results to global memory
void OVERLOAD middleShuffleWrite(global GF61 *out, GF61 *u, u32 workgroupSize, u32 blockSize) {
  u32 me = get_local_id(0);
  out += (me % blockSize) * (workgroupSize / blockSize) + me / blockSize;
  for (int i = 0; i < MIDDLE; ++i) { out[i * workgroupSize] = u[i]; }
}

// Do an in-place TILE64 x TILE64 transpose during fftMiddleIn/Out
#if WAVEFRONT_R2

// All middle rows are written before the barrier, so a row permutation
// can be encoded in LDS addresses instead of a register select network.
void middleShuffleTile61(local GF61 *lds, GF61 *u, bool rotate, u32 heightPos) {
  u32 p1,p2; middleShuffleIdx((INPLACE_TILE61*INPLACE_TILE61),INPLACE_TILE61,&p1,&p2);
#if NTT_PARITY_TILE(NTT_TRANSPOSE61)
  // The read index of phase 0 becomes this lane's write index in phase 1.
  // Other lanes own different columns, so no inter-phase overwrite can
  // race a pending read. Each parity class is closed under pfaInIndex.
  const u32 tileArea = INPLACE_TILE61 * INPLACE_TILE61;
  for (u32 parity = 0; parity < 2; ++parity) {
    const u32 writeIndex = parity ? p2 : p1;
    const u32 readIndex = parity ? p1 : p2;
    for (u32 j = 0; j < MIDDLE / 2; ++j) {
      const u32 i = 2 * j + parity;
      const u32 row = rotate ? MIDDLE_IN_INDEX(i, heightPos) / 2 : j;
      lds[row * tileArea + writeIndex] = u[i];
    }
    bar();
    for (u32 j = 0; j < MIDDLE / 2; ++j) u[2 * j + parity] = lds[j * tileArea + readIndex];
  }
#else
  for (u32 i=0;i<MIDDLE;++i) {
    u32 row=rotate ? MIDDLE_IN_INDEX(i,heightPos) : i;
    lds[row*(INPLACE_TILE61*INPLACE_TILE61)+p1]=u[i];
  }
  bar();
  for (u32 i=0;i<MIDDLE;++i) u[i]=lds[i*(INPLACE_TILE61*INPLACE_TILE61)+p2];
#endif
}

#ifndef XBUF61
#define XBUF61 1
#endif
void OVERLOAD middleShuffle(local GF61 *lds, GF61 *u) {
#if XBUF61 > 1
  // Each chunk reads the inverse permutation of the one it writes.
  // Its reader is the *only* writer of this slot in the next chunk.
  // No read-complete barrier is required, including for a partial tail.
  const u32 n=INPLACE_TILE61,area=n*n;
  const u32 x=get_local_id(0)%n,y=get_local_id(0)/n;
  const u32 a=(x*n+y)^x,b=(y*n+x)^y;
#pragma unroll
  for(u32 j=0;j<MIDDLE;j+=XBUF61) {
    const u32 w=((j/XBUF61)&1)?b:a,r=((j/XBUF61)&1)?a:b;
#pragma unroll
    for(u32 k=0;k<XBUF61;++k) if(j+k<MIDDLE)lds[k*area+w]=u[j+k];
    bar();
#pragma unroll
    for(u32 k=0;k<XBUF61;++k) if(j+k<MIDDLE)u[j+k]=lds[k*area+r];
  }
#else
  u32 me = get_local_id(0);
  u32 y = me / INPLACE_TILE61;
  u32 x = me % INPLACE_TILE61;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * INPLACE_TILE61 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * INPLACE_TILE61 + y] = u[i];"
    bar();
    u[i] = lds[y * INPLACE_TILE61 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * INPLACE_TILE61 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * INPLACE_TILE61 + y ^ x];
  }
#endif
#else
void OVERLOAD middleShuffle(local GF61 *lds, GF61 *u) {
  u32 me = get_local_id(0);
  u32 y = me / TILE64;
  u32 x = me % TILE64;
  for (int i = 0; i < MIDDLE; ++i) {
    lds[x * TILE64 + y ^ x] = u[i];         // Swizzling with XOR should reduce LDS bank conflicts, formerly "lds[x * TILE64 + y] = u[i];"
    bar();
    u[i] = lds[y * TILE64 + x ^ y];         // Formerly "u[i] = lds[me];"
    if (++i == MIDDLE) break;
    lds[y * TILE64 + x ^ y] = u[i];
    bar();
    u[i] = lds[x * TILE64 + y ^ x];
  }
#endif
}

#endif


#undef WADD
#undef WADDF
#undef WSUB
#undef WSUBF
