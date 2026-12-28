// Copyright Mihai Preda

#include <cstring>
#include "TrigBufCache.h"
#include "clwrap.h"

enum {
SAVE_ONE_MORE_WIDTH_MUL =  0,      // I want to make saving the only option -- but rocm optimizer is inexplicably making it slower in carryfused
SAVE_ONE_MORE_HEIGHT_MUL = 1      // In tailSquare this is the fastest option
};

#define _USE_MATH_DEFINES
#include <cmath>

#ifndef M_PIl
#define M_PIl 3.141592653589793238462643383279502884L
#endif

#ifndef M_PI
#define M_PI 3.1415926535897931
#endif

static_assert(sizeof(double2) == 16, "size double2");

// For small angles, return "fancy" cos - 1 for increased precision
double2 root1Fancy(u32 N, u32 k) {
  assert(!(N&7));
  assert(k < N);
  assert(k < N/4);

  long double const angle = M_PIl * k / (N / 2);
  return {double(cosl(angle) - 1), double(sinl(angle))};
}

static double trigNorm(double c, double s) { return c * c + s * s; }
static double trigError(double c, double s) { return abs(trigNorm(c, s) - 1.0); }

// Round trig long double to double as to satisfy c^2 + s^2 == 1 as best as possible
static double2 roundTrig(long double lc, long double ls) {
  double const c1 = lc;
  double const c2 = nexttoward(c1, lc);
  double const s1 = ls;
  double const s2 = nexttoward(s1, ls);

  double c = c1;
  double s = s1;
  for (double const tryC : {c1, c2}) {
    for (double const tryS : {s1, s2}) {
      if (trigError(tryC, tryS) < trigError(c, s)) {
        c = tryC;
        s = tryS;
      }
    }
  }
  return {c, s};
}

// Returns the primitive root of unity of order N, to the power k.
double2 root1(u32 N, u32 k) {
  assert(k < N);
  if (k >= N/2) {
    auto [c, s] = root1(N, k - N/2);
    return {-c, -s};
  } if (k > N/4) {
    auto [c, s] = root1(N, N/2 - k);
    return {-c, s};
  } if (k > N/8) {
    auto [c, s] = root1(N, N/4 - k);
    return {s, c};
  } 
    assert(k <= N/8);

    long double angle = M_PIl * k / (N / 2);

#if 1
    return roundTrig(cosl(angle), sinl(angle));
#else
    double c = cos(double(angle)), s = sin(double(angle));
    if ((c * c + s * s == 1.0)) {
      return {c, s};
    } else {
      return {double(cosl(angle)), double(sinl(angle))};
    }
#endif
 
}

// Epsilon value, 2^-250, should have an exact representation as a double.  Used to avoid divide-by-zero in root1over.
const double epsilon = 5.5271478752604445602472651921923E-76;  // Protect against divide by zero

// Returns the primitive root of unity of order N, to the power k.  Returned format is cosine, sine/cosine.
static double2 root1over(u32 N, u32 k) {
  assert(k < N);

  long double const angle = M_PIl * k / (N / 2);
  double c = cos(angle);
  long double s = sinl(angle);

  if (c > -1.0e-15 && c < 1.0e-15) c = epsilon;
  s = s / c;
  return {c, double(s)};
}

// Returns the primitive root of unity of order N, to the power k.  Returns only the cosine value.
static double root1cos(u32 N, u32 k) {
  assert(k < N);

  long double const angle = M_PIl * k / (N / 2);
  double c = cos(angle);

  if (c > -1.0e-15 && c < 1.0e-15) c = epsilon;
  return c;
}

// Returns the primitive root of unity of order N, to the power k.  Returns only the cosine value divided by another cosine value.
static double root1cosover(u32 N, u32 k, double over) {
  assert(k < N);

  long double const angle = M_PIl * k / (N / 2);
  long double c = cosl(angle);

  if (c > -1.0e-15 && c < 1.0e-15) c = epsilon;
  return double(c / over);
}

static const constexpr bool LOG_TRIG_ALLOC = false;

// Interleave two lines of trig values so that AMD GPUs can use global_load_dwordx4 instructions
static void T2shuffle(u32 size, u32 radix, u32 line, vector<double> &tab) {
  vector<double> line1, line2;
  u32 const line_size = size / radix;
  for (u32 col = 0; col < line_size; ++col) {
    line1.push_back(tab[line*line_size + col]);
    line2.push_back(tab[(line+1)*line_size + col]);
  }
  for (u32 col = 0; col < line_size; ++col) {
    tab[line*line_size + 2*col] = line1[col];
    tab[line*line_size + 2*col + 1] = line2[col];
  }
}

static vector<double2> genSmallTrigFP64(u32 size, u32 radix) {
  if (LOG_TRIG_ALLOC) { log("genSmallTrigFP64(%u, %u)\n", size, radix); }
  u32 const WG = size / radix;
  vector<double2> tab;

  // New SIZE=256, RADIX=8 which is really mixed radix-4 and radix-8.  This is for a 4 * 8 * 8 implementation.
  if (size == 256 && radix == 8) {
    for (u32 line = 1; line < radix/2; ++line) {
      for (u32 col = 0; col < WG*2; ++col) {
        tab.push_back(0 && radix / line >= 8 ? root1Fancy(size, col * line) : root1(size, col * line));
      }
    }
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += 4) {
        tab.push_back(0 && radix / line >= 8 ? root1Fancy(size, col * line) : root1(size, col * line));
      }
    }
  }

  // original fft_WIDTH and fft_HEIGHT
  else {
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        tab.push_back(radix / line >= 8 ? root1Fancy(size, col * line) : root1(size, col * line));
      }
    }

    // SIZE=2K, RADIX=8 is performed as 8 * 16 * 16.  The twiddles after its middle radix-16 step (see tabMul16_2K) are 15 lines
    // of 16 values, line j (j = 1..15) holding w256^(col*j).  They fit in the space left after the standard 7 lines of WG values.
    if (size == 2048 && radix == 8) {
      for (u32 line = 1; line < 16; ++line) {
        for (u32 col = 0; col < 16; ++col) {
          tab.push_back(root1(size, 8 * col * line));
        }
      }
    }
  }
  tab.resize(size);

// New fft_WIDTH and fft_HEIGHT
// We need two versions of trig values.  One where we save one more mul and one where we don't.
// In theory, we should always use save one more mul but the rocm optimizer is doing something weird in fft_WIDTH.

  for (u32 save_one_more_mul = 0; save_one_more_mul <= 1; ++save_one_more_mul) {
    vector<double> tab1;
    if (save_one_more_mul) tab.resize(3*size);

    // Sine/cosine values for first fft4 or fft8
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        double2 const root = root1over(size, col * line);
        tab1.push_back(root.second);
      }
    }

    // Sine/cosine values for later fft4 or fft8
    for (u32 line = 0; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += radix) {
        double2 const root = root1over(size, col * line);
        tab1.push_back(root.second);
      }
    }

    // Cosine values for first fft4 or fft8 (output in post-shufl order)
//TODO: Examine why when sine is 0.0 cosine is not 1.0 or -1.0 (printf is outputting 0.999... and -0.999...)
    for (u32 grp = 0; grp < WG; ++grp) {
      u32 const line = grp / (WG/radix);  // Output "line" number, where each line multiplies a different u[i].  There are radix lines.  Each line has WG values.
      for (u32 col = 0; col < radix; ++col) {
        double divide_by = 1.0;
        // Compute cosine3 / cosine1
        if ((radix == 4 && line == 3) || (radix == 8 && save_one_more_mul && line == 3)) { 
          divide_by = root1cos(size, col * (grp - 2*(WG/radix)));
        }
        // Compute cosine5 / cosine1, cosine6 / cosine2, cosine7 / cosine3
        if (radix == 8 && ((save_one_more_mul && line == 5) || line == 6 || line == 7)) { 
          divide_by = root1cos(size, col * (grp - 4*(WG/radix)));
        }
        tab1.push_back(root1cosover(size, col * grp, divide_by));
      }
    }

    // Cosine values for later fft4 or fft8 (output in post-shufl order).  Similar to cosines above but output every radix-th value.
    for (u32 grp = 0; grp < radix; ++grp) {
      for (u32 col = 0; col < WG; col += radix) {
        u32 const line = col / (WG/radix);
        double divide_by = 1.0;
        // Compute cosine3 / cosine1
        if ((radix == 4 && line == 3) || (radix == 8 && save_one_more_mul && line == 3)) { 
          divide_by = root1cos(size, grp * (col - 2*(WG/radix)));
        }
        // Compute cosine5 / cosine1, cosine6 / cosine2, cosine7 / cosine3
        if (radix == 8 && ((save_one_more_mul && line == 5) || line == 6 || line == 7)) { 
          divide_by = root1cos(size, grp * (col - 4*(WG/radix)));
        }
        tab1.push_back(root1cosover(size, grp * col, divide_by));
      }
    }

    // Interleave first fft4 or fft8 trig values for faster AMD GPU access
    for (u32 i = 0; i < radix-2; i += 2) T2shuffle(size, radix, i, tab1);
    for (u32 i = radix; i < 2*radix; i += 2) T2shuffle(size, radix, i, tab1);

    // Convert to a vector of double2
    for (u32 i = 0; i < tab1.size(); i += 2) tab.emplace_back(tab1[i], tab1[i+1]);
  }

  tab.resize(5*size);
  return tab;
}

// The tail trig values of a PFA FP tail (FP64 or the FP part of a hybrid), see pfaTailTrig in tailutil.cl.  Tail line kx + PFA_TW*k3
// has t^2 = w^k3 * v^(kx + PFA_TW*ky), root1(ND, pfaFpTailTrigBase(line) + ky * WIDTH * MIDDLE).  The entries are in launch order, so
// that a kernel finds them from its group id alone:  region A one per tailSquare / tailMul group g (two when double-wide:  line_u, then
// line_v), region B one per tailSquareZero group which.  TAIL_TRIGS 1 stores a base row (ky * WIDTH * MIDDLE, small angles, fancy) and
// one multiplier per entry (any angle, plain), TAIL_TRIGS 0 all the values.
template<typename T2>
static void appendPfaTailTrig(vector<T2>& tab, u32 tail_trigs, u32 width, u32 middle, u32 height, u32 radix, bool tail_single_wide,
                              T2 (*rootPlain)(u32, u32), T2 (*rootFancy)(u32, u32)) {
  u32 const R = FFTShape::pfaRadix(middle), TW = width * (middle / R), L = width * height * (middle / R);
  u32 const ND = width * middle * height, H = width * middle, G_H = height / radix;
  auto base = [&](u32 line) { return (line / TW * L + R * (line % TW)) % ND; };
  auto partner = [&](u32 line) { return (R - line / TW) % R * TW + (TW - line % TW) % TW; };
  auto fpTailLine = [&](u32 g) { return g < TW / 2 - 1 ? 1 + g : (1 + (g - (TW / 2 - 1)) / (TW - 1)) * TW + 1 + (g - (TW / 2 - 1)) % (TW - 1); };
  u32 const P = TW / 2 - 1 + (R - 1) / 2 * (TW - 1), zeroGroups = 2 + (R - 1) / 2;
  vector<u32> lines;                                            // The line of each entry
  for (u32 g = 0; g < H / 2; ++g) {                             // Region A, see pfaFpTailLineAll
    u32 const u = g < P ? fpTailLine(g) : (g - P) * TW;
    lines.push_back(u);
    if (!tail_single_wide) { lines.push_back(u ? partner(u) : TW / 2); }
  }
  for (u32 which = 0; which < zeroGroups; ++which) {           // Region B, see pfaFpTailZeroLine
    lines.push_back(which == zeroGroups - 1 ? TW / 2 : which * TW);
  }
  if (tail_trigs == 1) {
    for (u32 me = 0; me < G_H; ++me) { tab.push_back(rootFancy(ND, H * me)); }
    for (u32 line : lines) { tab.push_back(rootPlain(ND, base(line))); }
  }
  if (tail_trigs == 0) {
    for (u32 line : lines) {
      for (u32 me = 0; me < G_H; ++me) { tab.push_back(rootPlain(ND, (base(line) + H * me) % ND)); }
    }
  }
}

// Generate the small trig values for fft_HEIGHT plus optionally trig values used in pairSq.
static vector<double2> genSmallTrigComboFP64(Args *args, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide, bool pfa) {
  if (LOG_TRIG_ALLOC) { log("genSmallTrigComboFP64(%u, %u)\n", size, radix); }

  vector<double2> tab = genSmallTrigFP64(size, radix);

  u32 const tail_trigs = args->value("TAIL_TRIGS", 2);                   // Default is calculating from scratch, no memory accesses
  if (pfa) {
    appendPfaTailTrig<double2>(tab, tail_trigs, width, middle, size, radix, tail_single_wide, root1, root1Fancy);
    return tab;
  }

  // From tailSquare pre-calculate some or all of these:  T2 trig = slowTrig_N(line + H * lowMe, ND / NH * 2);
  if (tail_trigs == 1) {          // Some trig values in memory, some are computed with a complex multiply.  Best option on a Radeon VII.
    u32 const height = size;
    // Output line 0 trig values to be read by every u,v pair of lines
    for (u32 me = 0; me < height / radix; ++me) {
      tab.push_back(root1(width * middle * height, width * middle * me));
    }
    // Output the one or two T2 multipliers to be read by one u,v pair of lines
    for (u32 line = 0; line <= width * middle / 2; ++line) {
      tab.push_back(root1Fancy(width * middle * height, line));
      if (!tail_single_wide) tab.push_back(root1Fancy(width * middle * height, line ? width * middle - line : width * middle / 2));
    }
  }
  if (tail_trigs == 0) {          // All trig values read from memory.  Best option for GPUs with lousy DP performance.
    u32 const height = size;
    for (u32 u = 0; u <= width * middle / 2; ++u) {
      for (u32 v = 0; std::cmp_less(v , (tail_single_wide ? 1 : 2)); ++v) {
        u32 const line = (v == 0) ? u : (u ? width * middle - u : width * middle / 2);
        for (u32 me = 0; me < height / radix; ++me) {
          tab.push_back(root1(width * middle * height, line + width * middle * me));
        }
      }
    }
  }

  return tab;
}

// starting from a MIDDLE of 5 we consider angles in [0, 2Pi/MIDDLE] as worth storing with the
// cos-1 "fancy" trick.
enum {
SHARP_MIDDLE = 5
};

static vector<double2> genMiddleTrigFP64(u32 smallH, u32 middle, u32 width) {
  if (LOG_TRIG_ALLOC) { log("genMiddleTrigFP64(%u, %u, %u)\n", smallH, middle, width); }
  vector<double2> tab;
  if (middle == 1) {
    tab.resize(1);
  } else {
    if (middle < SHARP_MIDDLE) {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1(smallH * middle, k)); }
      for (u32 k = 0; k < width; ++k)  { tab.push_back(root1(middle * width, k)); }
      for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1(width * middle * smallH, k)); }
    } else {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1Fancy(smallH * middle, k)); }
      for (u32 k = 0; k < width; ++k)  { tab.push_back(root1Fancy(middle * width, k)); }
      for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1(width * middle * smallH, k)); }
    }
  }
  return tab;
}


/**************************************************************************/
/*           Similar to above, but for an FFT based on floats             */
/**************************************************************************/

// For small angles, return "fancy" cos - 1 for increased precision
float2 root1FancyFP32(u32 N, u32 k) {
  assert(!(N&7));
  assert(k < N);
  assert(k < N/4);

  double const angle = M_PI * k / (N / 2);
  return {float(cos(angle) - 1), float(sin(angle))};
}

#ifdef METAL_BACKEND
// volatile: keeps clang on arm64 from fusing this into an FMA, which biases roundTrig's choices and raises the ROE
static float trigNorm(float c, float s) { volatile float const cc = c * c, ss = s * s; return cc + ss; }
#else
static float trigNorm(float c, float s) { return c * c + s * s; }
#endif
static float trigError(float c, float s) { return abs(trigNorm(c, s) - 1.0f); }

// Round trig double to float as to satisfy c^2 + s^2 == 1 as best as possible
static float2 roundTrig(double lc, double ls) {
  float const c1 = float(lc);
  float const c2 = nexttoward(c1, lc);
  float const s1 = float(ls);
  float const s2 = nexttoward(s1, ls);

  float c = c1;
  float s = s1;
  for (float const tryC : {c1, c2}) {
    for (float const tryS : {s1, s2}) {
      if (trigError(tryC, tryS) < trigError(c, s)) {
        c = tryC;
        s = tryS;
      }
    }
  }
  return {c, s};
}

// Returns the primitive root of unity of order N, to the power k.
float2 root1FP32(u32 N, u32 k) {
  assert(k < N);
  if (k >= N/2) {
    auto [c, s] = root1FP32(N, k - N/2);
    return {-c, -s};
  } if (k > N/4) {
    auto [c, s] = root1FP32(N, N/2 - k);
    return {-c, s};
  } if (k > N/8) {
    auto [c, s] = root1FP32(N, N/4 - k);
    return {s, c};
  } 
    assert(k <= N/8);

    double angle = M_PI * k / (N / 2);
    return roundTrig(cos(angle), sin(angle));
 
}

// Epsilon value, 2^-50, should have an exact representation as a float.  Used to avoid divide-by-zero in root1overFP32.
const double epsilonFP32 = 8.8817841970012523233890533447266e-16;  // Protect against divide by zero

// Returns the primitive root of unity of order N, to the power k.  Returned format is cosine, sine/cosine.
static float2 root1overFP32(u32 N, u32 k) {
  assert(k < N);

  double const angle = M_PI * k / (N / 2);
  double c = cos(angle);
  double s = sin(angle);

  if (c > -1.0e-15 && c < 1.0e-15) c = epsilonFP32;
  s = s / c;
  return {float(c), float(s)};
}

// Returns the primitive root of unity of order N, to the power k.  Returns only the cosine value.
static float root1cosFP32(u32 N, u32 k) {
  assert(k < N);

  double const angle = M_PI * k / (N / 2);
  double c = cos(angle);

  if (c > -1.0e-15 && c < 1.0e-15) c = epsilonFP32;
  return float(c);
}

// Returns the primitive root of unity of order N, to the power k.  Returns only the cosine value divided by another cosine value.
static float root1cosoverFP32(u32 N, u32 k, double over) {
  assert(k < N);

  double const angle = M_PI * k / (N / 2);
  double c = cos(angle);

  if (c > -1.0e-15 && c < 1.0e-15) c = epsilonFP32;
  return float(c / over);
}

// Interleave two lines of trig values so that AMD GPUs can use global_load_dwordx4 instructions
static void F2shuffle(u32 size, u32 radix, u32 line, vector<float> &tab) {
  vector<float> line1, line2;
  u32 const line_size = size / radix;
  for (u32 col = 0; col < line_size; ++col) {
    line1.push_back(tab[line*line_size + col]);
    line2.push_back(tab[(line+1)*line_size + col]);
  }
  for (u32 col = 0; col < line_size; ++col) {
    tab[line*line_size + 2*col] = line1[col];
    tab[line*line_size + 2*col + 1] = line2[col];
  }
}

static vector<float2> genSmallTrigFP32(u32 size, u32 radix) {
  u32 const WG = size / radix;
  vector<float2> tab;

  // New SIZE=256, RADIX=8 which is really mixed radix-4 and radix-8.  This is for a 4 * 8 * 8 implementation.
  if (size == 256 && radix == 8) {
    for (u32 line = 1; line < radix/2; ++line) {
      for (u32 col = 0; col < WG*2; ++col) {
        tab.push_back(0 && radix / line >= 8 ? root1FancyFP32(size, col * line) : root1FP32(size, col * line));
      }
    }
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += 4) {
        tab.push_back(0 && radix / line >= 8 ? root1FancyFP32(size, col * line) : root1FP32(size, col * line));
      }
    }
  }

  // original fft_WIDTH and fft_HEIGHT
  else {
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        tab.push_back(radix / line >= 8 ? root1FancyFP32(size, col * line) : root1FP32(size, col * line));
      }
    }

    // SIZE=2K, RADIX=8 is performed as 8 * 16 * 16.  The twiddles after its middle radix-16 step (see tabMul16_2K) are 15 lines
    // of 16 values, line j (j = 1..15) holding w256^(col*j).  They fit in the space left after the standard 7 lines of WG values.
    if (size == 2048 && radix == 8) {
      for (u32 line = 1; line < 16; ++line) {
        for (u32 col = 0; col < 16; ++col) {
          tab.push_back(root1FP32(size, 8 * col * line));
        }
      }
    }
  }
  tab.resize(size);

// New fft_WIDTH and fft_HEIGHT
// We need two versions of trig values.  One where we save one more mul and one where we don't.
// In theory, we should always use save one more mul but the rocm optimizer is doing something weird in fft_WIDTH.

  for (u32 save_one_more_mul = 0; save_one_more_mul <= 1; ++save_one_more_mul) {
    vector<float> tab1;
    if (save_one_more_mul) tab.resize(3*size);

    // Sine/cosine values for first fft4 or fft8
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        float2 const root = root1overFP32(size, col * line);
        tab1.push_back(root.second);
      }
    }

    // Sine/cosine values for later fft4 or fft8
    for (u32 line = 0; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += radix) {
        float2 const root = root1overFP32(size, col * line);
        tab1.push_back(root.second);
      }
    }

    // Cosine values for first fft4 or fft8 (output in post-shufl order)
    for (u32 grp = 0; grp < WG; ++grp) {
      u32 const line = grp / (WG/radix);  // Output "line" number, where each line multiplies a different u[i].  There are radix lines.  Each line has WG values.
      for (u32 col = 0; col < radix; ++col) {
        float divide_by = 1.0;
        // Compute cosine3 / cosine1
        if ((radix == 4 && line == 3) || (radix == 8 && save_one_more_mul && line == 3)) {
          divide_by = root1cosFP32(size, col * (grp - 2*(WG/radix)));
        }
        // Compute cosine5 / cosine1, cosine6 / cosine2, cosine7 / cosine3
        if (radix == 8 && ((save_one_more_mul && line == 5) || line == 6 || line == 7)) {
          divide_by = root1cosFP32(size, col * (grp - 4*(WG/radix)));
        }
        tab1.push_back(root1cosoverFP32(size, col * grp, divide_by));
      }
    }

    // Cosine values for later fft4 or fft8 (output in post-shufl order).  Similar to cosines above but output every radix-th value.
    for (u32 grp = 0; grp < radix; ++grp) {
      for (u32 col = 0; col < WG; col += radix) {
        u32 const line = col / (WG/radix);
        double divide_by = 1.0;
        // Compute cosine3 / cosine1
        if ((radix == 4 && line == 3) || (radix == 8 && save_one_more_mul && line == 3)) {
          divide_by = root1cosFP32(size, grp * (col - 2*(WG/radix)));
        }
        // Compute cosine5 / cosine1, cosine6 / cosine2, cosine7 / cosine3
        if (radix == 8 && ((save_one_more_mul && line == 5) || line == 6 || line == 7)) {
          divide_by = root1cosFP32(size, grp * (col - 4*(WG/radix)));
        }
        tab1.push_back(root1cosoverFP32(size, grp * col, divide_by));
      }
    }

    // Interleave first fft4 or fft8 trig values for faster AMD GPU access
    for (u32 i = 0; i < radix-2; i += 2) F2shuffle(size, radix, i, tab1);
    for (u32 i = radix; i < 2*radix; i += 2) F2shuffle(size, radix, i, tab1);

    // Convert to a vector of float2
    for (u32 i = 0; i < tab1.size(); i += 2) tab.emplace_back(tab1[i], tab1[i+1]);
  }

  tab.resize(5*size);
  return tab;
}

// Generate the small trig values for fft_HEIGHT plus optionally trig values used in pairSq.
static vector<float2> genSmallTrigComboFP32(Args *args, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide, bool pfa) {
  vector<float2> tab = genSmallTrigFP32(size, radix);

  u32 const tail_trigs = args->value("TAIL_TRIGS32", 2);          // Default is calculating from scratch, no memory accesses
  if (pfa) {
    appendPfaTailTrig<float2>(tab, tail_trigs, width, middle, size, radix, tail_single_wide, root1FP32, root1FancyFP32);
    return tab;
  }

  // From tailSquare pre-calculate some or all of these:  F2 trig = slowTrig_N(line + H * lowMe, ND / NH * 2);
  if (tail_trigs == 1) {          // Some trig values in memory, some are computed with a complex multiply.
    u32 const height = size;
    // Output line 0 trig values to be read by every u,v pair of lines
    for (u32 me = 0; me < height / radix; ++me) {
      tab.push_back(root1FP32(width * middle * height, width * middle * me));
    }
    // Output the one or two F2 multipliers to be read by one u,v pair of lines
    for (u32 line = 0; line <= width * middle / 2; ++line) {
      tab.push_back(root1FancyFP32(width * middle * height, line));
      if (!tail_single_wide) tab.push_back(root1FancyFP32(width * middle * height, line ? width * middle - line : width * middle / 2));
    }
  }
  if (tail_trigs == 0) {          // All trig values read from memory.  Best option for GPUs with lousy FP performance?
    u32 const height = size;
    for (u32 u = 0; u <= width * middle / 2; ++u) {
      for (u32 v = 0; std::cmp_less(v , (tail_single_wide ? 1 : 2)); ++v) {
        u32 const line = (v == 0) ? u : (u ? width * middle - u : width * middle / 2);
        for (u32 me = 0; me < height / radix; ++me) {
          tab.push_back(root1FP32(width * middle * height, line + width * middle * me));
        }
      }
    }
  }

  return tab;
}

static vector<float2> genMiddleTrigFP32(u32 smallH, u32 middle, u32 width) {
  vector<float2> tab;
  if (middle == 1) {
    tab.resize(1);
  } else {
    if (middle < SHARP_MIDDLE) {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1FP32(smallH * middle, k)); }
      for (u32 k = 0; k < width; ++k)  { tab.push_back(root1FP32(middle * width, k)); }
      for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1FP32(width * middle * smallH, k)); }
    } else {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1FancyFP32(smallH * middle, k)); }
      for (u32 k = 0; k < width; ++k)  { tab.push_back(root1FancyFP32(middle * width, k)); }
      for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1FP32(width * middle * smallH, k)); }
    }
  }
  return tab;
}


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

// Z31 and GF31 code copied from Yves Gallot's mersenne2 program

// Z/{2^31 - 1}Z: the prime field of order p = 2^31 - 1
class Z31
{
private:
        static const uint32_t _p = (uint32_t(1) << 31) - 1;
        uint32_t _n;    // 0 <= n < p

        static uint32_t _add(const uint32_t a, const uint32_t b)
        {
                const uint32_t t = a + b;
                return t - ((t >= _p) ? _p : 0);
        }

        static uint32_t _sub(const uint32_t a, const uint32_t b)
        {
                const uint32_t t = a - b;
                return t + ((a < b) ? _p : 0);
        }

        static uint32_t _mul(const uint32_t a, const uint32_t b)
        {
                const uint64_t t = a * uint64_t(b);
                return _add(uint32_t(t) & _p, uint32_t(t >> 31));
        }

public:
        Z31() = default;
        explicit Z31(const uint32_t n) : _n(n) {}

        [[nodiscard]] uint32_t get() const { return _n; }

        bool operator!=(const Z31 & rhs) const { return (_n != rhs._n); }

        // Z31 neg() const { return Z31((_n == 0) ? 0 : _p - _n); }
        // Z31 half() const { return Z31(((_n % 2 == 0) ? _n : (_n + _p)) / 2); }

        Z31 operator+(const Z31 & rhs) const { return Z31(_add(_n, rhs._n)); }
        Z31 operator-(const Z31 & rhs) const { return Z31(_sub(_n, rhs._n)); }
        Z31 operator*(const Z31 & rhs) const { return Z31(_mul(_n, rhs._n)); }

        [[nodiscard]] Z31 sqr() const { return Z31(_mul(_n, _n)); }
};


// GF((2^31 - 1)^2): the prime field of order p^2, p = 2^31 - 1
class GF31
{
private:
        Z31 _s0, _s1;
        // a primitive root of order 2^32 which is a root of (0, 1).
        static const uint64_t _h_order = uint64_t(1) << 32;
        static const uint32_t _h_0 = 7735u, _h_1 = 748621u;

public:
        GF31() = default;
        explicit GF31(const Z31 & s0, const Z31 & s1) : _s0(s0), _s1(s1) {}
        explicit GF31(const uint32_t n0, const uint32_t n1) : _s0(n0), _s1(n1) {}

        [[nodiscard]] const Z31 & s0() const { return _s0; }
        [[nodiscard]] const Z31 & s1() const { return _s1; }

        GF31 operator+(const GF31 & rhs) const { return GF31(_s0 + rhs._s0, _s1 + rhs._s1); }
        GF31 operator-(const GF31 & rhs) const { return GF31(_s0 - rhs._s0, _s1 - rhs._s1); }

        [[nodiscard]] GF31 sqr() const { const Z31 t = _s0 * _s1; return GF31(_s0.sqr() - _s1.sqr(), t + t); }
        [[nodiscard]] GF31 mul(const GF31 & rhs) const { return GF31(_s0 * rhs._s0 - _s1 * rhs._s1, _s1 * rhs._s0 + _s0 * rhs._s1); }

        [[nodiscard]] GF31 pow(const uint64_t e) const
        {
                if (e == 0) return GF31(1u, 0u);
                GF31 r = GF31(1u, 0u), y = *this;
                for (uint64_t i = e; i != 1; i /= 2) { if (i % 2 != 0) r = r.mul(y); y = y.sqr(); }
                return r.mul(y);
        }

        static GF31 root_one(const size_t n) { return GF31(Z31(_h_0), Z31(_h_1)).pow(_h_order / n); }
        static uint8_t log2_root_two(const size_t n) { return uint8_t(((uint64_t(1) << 30) / n) % 31); }
};

// Returns the primitive root of unity of order N, to the power k.
static uint2 root1GF31(GF31 root1N, u32 k) {
  GF31 const x = root1N.pow(k);
  return { x.s0().get(), x.s1().get() };
}
uint2 root1GF31(u32 N, u32 k) {
  assert(k < N);
  GF31 const root1N = GF31::root_one(N);
  return root1GF31(root1N, k);
}

// TABMUL_CHAIN31 and MIDDLE_CHAIN31 chains multiply by powers computed from the table's twiddle, so their tables keep it as is.  Otherwise
// the twiddles are stored times 2 for cmulScaled (math.cl).
static bool chainTablesGF31(Args *args, bool middle) { return args->value(middle ? "MIDDLE_CHAIN31" : "TABMUL_CHAIN31", 0) != 0; }

static vector<uint2> genSmallTrigGF31(u32 size, u32 radix, bool chain) {
  u32 const WG = size / radix;
  vector<uint2> tab;
  GF31 const root1size = GF31::root_one(size);

  // New SIZE=256, RADIX=8 which is really mixed radix-4 and radix-8.  This is for a 4 * 8 * 8 implementation.
  if (size == 256 && radix == 8) {
    for (u32 line = 1; line < radix/2; ++line) {
      for (u32 col = 0; col < WG*2; ++col) {
        tab.push_back(root1GF31(root1size, col * line));
      }
    }
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += 4) {
        tab.push_back(root1GF31(root1size, col * line));
      }
    }
  }

  // Standard roots
  else {
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        tab.push_back(root1GF31(root1size, col * line));
      }
    }

    // SIZE=2K, RADIX=8 is performed as 8 * 16 * 16.  The twiddles after its middle radix-16 step (see tabMul16_2K) are 15 lines
    // of 16 values, line j (j = 1..15) holding w256^(col*j).  They fit in the space left after the standard 7 lines of WG values.
    if (size == 2048 && radix == 8) {
      for (u32 line = 1; line < 16; ++line) {
        for (u32 col = 0; col < 16; ++col) {
          tab.push_back(root1GF31(root1size, 8 * col * line));
        }
      }
    }
  }

  tab.resize(size);
  if (!chain) { for (uint2& b : tab) { b = uint2{2 * b.first, 2 * b.second}; } }          // Stored times 2, see cmulScaled in math.cl
  return tab;
}

// Generate the small trig values for fft_HEIGHT plus optionally trig values used in pairSq.

static vector<uint2> genSmallTrigComboGF31(Args *args, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {
  vector<uint2> tab = genSmallTrigGF31(size, radix, chainTablesGF31(args, false));

  u32 const tail_trigs = args->value("TAIL_TRIGS31", 0);          // Default is reading all trigs from memory

  // PFA (MIDDLE = R * 2^k on an NTT), see genSmallTrigComboGF61
  if (middle & (middle - 1)) {
    u32 const height = size;
    u32 const R = middle / (middle & (~middle + 1));      // The odd part of middle, PFA
    width *= middle / R;                // PFA_TW: the tail lines of a row
    GF31 const v = GF31::root_one(width * height);
    GF31 const wR = GF31(Z31(pfaRootOfUnity(31, R)), Z31(0));
    auto trig = [&](u32 k3, u32 k) { GF31 const t = wR.pow(k3).mul(v.pow(k)); return uint2{t.s0().get(), t.s1().get()}; };
    if (tail_trigs >= 1) {
      for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(0, width * me)); }
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          tab.push_back(trig(k3, u));
          if (!tail_single_wide) tab.push_back(trig(k3, u ? width - u : width / 2));
        }
      }
    }
    if (tail_trigs == 0) {
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          for (u32 v2 = 0; v2 < (tail_single_wide ? 1u : 2u); ++v2) {
            u32 const line = (v2 == 0) ? u : (u ? width - u : width / 2);
            for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(k3, line + width * me)); }
          }
        }
      }
    }
    return tab;
  }

  // From tailSquareGF31 pre-calculate some or all of these:  GF31 trig = slowTrigGF31(line + H * lowMe, ND / NH * 2);
  u32 const height = size;
  GF31 const root1wmh = GF31::root_one(width * middle * height);
  if (tail_trigs >= 1) {          // Some trig values in memory, some are computed with a complex multiply.  Best option on a Radeon VII.
    // Output line 0 trig values to be read by every u,v pair of lines
    for (u32 me = 0; me < height / radix; ++me) {
      tab.push_back(root1GF31(root1wmh, width * middle * me));
    }
    // Output the one or two GF31 multipliers to be read by one u,v pair of lines
    for (u32 line = 0; line <= width * middle / 2; ++line) {
      tab.push_back(root1GF31(root1wmh, line));
      if (!tail_single_wide) tab.push_back(root1GF31(root1wmh, line ? width * middle - line : width * middle / 2));
    }
  }
  if (tail_trigs == 0) {          // All trig values read from memory.  Best option for GPUs with great memory performance.
    for (u32 u = 0; u <= width * middle / 2; ++u) {
      for (u32 v = 0; std::cmp_less(v , (tail_single_wide ? 1 : 2)); ++v) {
        u32 const line = (v == 0) ? u : (u ? width * middle - u : width * middle / 2);
        for (u32 me = 0; me < height / radix; ++me) {
          tab.push_back(root1GF31(root1wmh, line + width * middle * me));
        }
      }
    }
  }

  return tab;
}

static vector<uint2> genMiddleTrigGF31(u32 smallH, u32 middle, u32 width, bool chain) {
  vector<uint2> tab;
  if (middle & (middle - 1)) {
    // PFA, see genMiddleTrigGF61
    u32 const m2 = middle & (~middle + 1), bh = smallH * m2;     // m2: the power-of-two part of middle
    GF31 const root1wbh = GF31::root_one(width * bh);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(root1GF31(root1wbh, k)); }
    GF31 const root1bh = GF31::root_one(bh);
    for (u32 k = 1; k < m2; ++k) {
      for (u32 y = 0; y < smallH; ++y) { tab.push_back(root1GF31(root1bh, y * k)); }
    }
    // A copy of the first table times 1/PFA, for pfaMiddleOut (see pfaTwiddleInv), in the space up to smallH * (middle - 1)
    u32 const R = middle / m2;
    u64 const invR = pfaPowMod(31, R, (1u << 31) - 3);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(tab[k]); tab.back().first = pfaMulMod(31, tab[k].first, invR); tab.back().second = pfaMulMod(31, tab[k].second, invR); }
    tab.resize(smallH * (middle - 1));
    GF31 const root1w = GF31::root_one(width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF31(root1w, k)); }
  } else {
    GF31 const root1hm = GF31::root_one(smallH * middle);
    for (u32 m = 1; m < middle; ++m) {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1GF31(root1hm, k * m)); }
    }
    GF31 const root1mw = GF31::root_one(middle * width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF31(root1mw, k)); }
    // The twiddles middleMul and middleMul2 multiply by (the tables before the last smallH values) are stored times 2 unless chain, see cmulScaled in math.cl
    if (!chain) { for (uint2& b : tab) { b = uint2{2 * b.first, 2 * b.second}; } }
    GF31 const root1wmh = GF31::root_one(width * middle * smallH);
    for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1GF31(root1wmh, k)); }
  }
  return tab;
}


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

// Z61 and GF61 code copied from Yves Gallot's mersenne2 program

// Z/{2^61 - 1}Z: the prime field of order p = 2^61 - 1
class Z61
{
private:
        static const uint64_t _p = (uint64_t(1) << 61) - 1;
        uint64_t _n;    // 0 <= n < p

        static uint64_t _add(const uint64_t a, const uint64_t b)
        {
                const uint64_t t = a + b;
                return t - ((t >= _p) ? _p : 0);
        }

        static uint64_t _sub(const uint64_t a, const uint64_t b)
        {
                const uint64_t t = a - b;
                return t + ((a < b) ? _p : 0);
        }

        static uint64_t _mul(const uint64_t a, const uint64_t b)
        {
                const u128 t = a * u128(b);
                const auto lo = uint64_t(t), hi = uint64_t(t >> 64);
                const uint64_t lo61 = lo & _p, hi61 = (lo >> 61) | (hi << 3);
                return _add(lo61, hi61);
        }

public:
        Z61() = default;
        explicit Z61(const uint64_t n) : _n(n) {}

        [[nodiscard]] uint64_t get() const { return _n; }

        bool operator!=(const Z61 & rhs) const { return (_n != rhs._n); }

        Z61 operator+(const Z61 & rhs) const { return Z61(_add(_n, rhs._n)); }
        Z61 operator-(const Z61 & rhs) const { return Z61(_sub(_n, rhs._n)); }
        Z61 operator*(const Z61 & rhs) const { return Z61(_mul(_n, rhs._n)); }

        [[nodiscard]] Z61 sqr() const { return Z61(_mul(_n, _n)); }
};

// GF((2^61 - 1)^2): the prime field of order p^2, p = 2^61 - 1
class GF61
{
private:
        Z61 _s0, _s1;
        // Primitive root of order 2^62 which is a root of (0, 1).  This root corresponds to 2*pi*i*j/N in FFTs.  PRPLL FFTs use this root.  Thanks, Yves!
        static const uint64_t _h_0 = 264036120304204ull, _h_1 = 4677669021635377ull;
        // Primitive root of order 2^62 which is a root of (0, -1).  This root corresponds to -2*pi*i*j/N in FFTs.
        //static const uint64_t _h_0 = 481139922016222ull, _h_1 = 814659809902011ull;
        static const uint64_t _h_order = uint64_t(1) << 62;

public:
        GF61() = default;
        explicit GF61(const Z61 & s0, const Z61 & s1) : _s0(s0), _s1(s1) {}
        explicit GF61(const uint64_t n0, const uint64_t n1) : _s0(n0), _s1(n1) {}

        [[nodiscard]] const Z61 & s0() const { return _s0; }
        [[nodiscard]] const Z61 & s1() const { return _s1; }

        GF61 operator+(const GF61 & rhs) const { return GF61(_s0 + rhs._s0, _s1 + rhs._s1); }
        GF61 operator-(const GF61 & rhs) const { return GF61(_s0 - rhs._s0, _s1 - rhs._s1); }

        [[nodiscard]] GF61 sqr() const { const Z61 t = _s0 * _s1; return GF61(_s0.sqr() - _s1.sqr(), t + t); }
        [[nodiscard]] GF61 mul(const GF61 & rhs) const { return GF61(_s0 * rhs._s0 - _s1 * rhs._s1, _s1 * rhs._s0 + _s0 * rhs._s1); }

        [[nodiscard]] GF61 pow(const uint64_t e) const
        {
                if (e == 0) return GF61(1u, 0u);
                GF61 r = GF61(1u, 0u), y = *this;
                for (uint64_t i = e; i != 1; i /= 2) { if (i % 2 != 0) r = r.mul(y); y = y.sqr(); }
                return r.mul(y);
        }

        static GF61 root_one(const size_t n) { return GF61(Z61(_h_0), Z61(_h_1)).pow(_h_order / n); }
        static uint8_t log2_root_two(const size_t n) { return uint8_t(((uint64_t(1) << 60) / n) % 61); }
};

// Returns the primitive root of unity of order N, to the power k.
static ulong2 root1GF61(GF61 root1N, u32 k) {
  GF61 const x = root1N.pow(k);
  return { x.s0().get(), x.s1().get() };
}
ulong2 root1GF61(u32 N, u32 k) {
  assert(k < N);
  GF61 const root1N = GF61::root_one(N);
  return root1GF61(root1N, k);
}

// How a GF61 twiddle table section is stored (CMUL61 and CMUL61WHERE in base.cl):  read alone 0 as is, 1 times 4 (cmul4);  read with the
// Karatsuba terms 2 as is (cmulPre), 3 b.x and the terms times 8 (cmulPre8), 4 b.x and the terms times 4 (cmulPre4).  place is the
// section's CMUL61WHERE digit (1, 10 or 100), terms_ok false where the kernels read the twiddles alone regardless.
static u32 formatGF61(Args *args, bool amd, u32 place, bool terms_ok = true) {
  u32 const cmul61 = args->value("CMUL61", cmul61Default(amd));
  bool const terms = terms_ok && args->value("CMUL61WHERE", cmul61WhereDefault(amd)) / place % 10 != 0;
  u32 const k = cmul61 / 10 % 10;
  return terms ? (k == 1 ? 3 : k == 2 ? 4 : 2) : (cmul61 % 10 == 1 ? 1 : 0);
}
// The width and height tables:  as is with TABMUL_CHAIN61=1 (chainMul needs the twiddles as is)
static u32 tabFormatGF61(Args *args, bool amd) { return args->value("TABMUL_CHAIN61", 0) == 1 ? 0 : formatGF61(args, amd, 1); }
// The tail line multipliers, read alone and only with TAIL_TRIGS61 >= 1
static u32 tailFormatGF61(Args *args, bool amd) { return args->value("TAIL_TRIGS61", 0) >= 1 ? formatGF61(args, amd, 1, false) : 0; }

// Stores tab[k], begin <= k < end, in format fmt (see formatGF61).  The formats with Karatsuba terms put those of tab[k],
// (b.y - b.x, -(b.x + b.y)) reduced to 0..M61-1 before any scaling, at tab[pre + k - begin].
static void formatTableGF61(vector<ulong2>& tab, u32 begin, u32 end, u32 pre, u32 fmt) {
  u64 const M61 = (u64(1) << 61) - 1;
  if (fmt >= 2 && tab.size() < pre + end - begin) { tab.resize(pre + end - begin); }
  u32 const sh = fmt == 1 || fmt == 4 ? 2 : fmt == 3 ? 3 : 0;
  for (u32 k = begin; k < end; ++k) {
    u64 const bx = tab[k].first % M61, by = tab[k].second % M61;
    if (fmt == 1) { tab[k] = ulong2{bx << sh, by << sh}; }
    if (fmt >= 2) {
      u64 const sum = (bx + by) % M61;
      tab[pre + k - begin] = ulong2{(by >= bx ? by - bx : by + M61 - bx) << sh, (sum ? M61 - sum : 0) << sh};
      tab[k].first = bx << sh;
    }
  }
}

static vector<ulong2> genSmallTrigGF61(u32 size, u32 radix, u32 fmt) {
  u32 const WG = size / radix;
  vector<ulong2> tab;
  GF61 const root1size = GF61::root_one(size);

  // New SIZE=256, RADIX=8 which is really mixed radix-4 and radix-8.  This is for a 4 * 8 * 8 implementation.
  if (size == 256 && radix == 8) {
    for (u32 line = 1; line < radix/2; ++line) {
      for (u32 col = 0; col < WG*2; ++col) {
        tab.push_back(root1GF61(root1size, col * line));
      }
    }
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += 4) {
        tab.push_back(root1GF61(root1size, col * line));
      }
    }
  }

  // Standard roots
  else {
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        tab.push_back(root1GF61(root1size, col * line));
      }
    }

    // SIZE=2K, RADIX=8 is performed as 8 * 16 * 16.  The twiddles after its middle radix-16 step (see tabMul16_2K) are 15 lines
    // of 16 values, line j (j = 1..15) holding w256^(col*j).  They fit in the space left after the standard 7 lines of WG values.
    if (size == 2048 && radix == 8) {
      for (u32 line = 1; line < 16; ++line) {
        for (u32 col = 0; col < 16; ++col) {
          tab.push_back(root1GF61(root1size, 8 * col * line));
        }
      }
    }
  }

  // Second half:  the Karatsuba terms of the first half's twiddles, for the formats that read them (tabMul's cmulTwid)
  u32 const n = tab.size();
  assert(n <= size);
  tab.resize(2 * size);
  formatTableGF61(tab, 0, n, size, fmt);
  return tab;
}

// Generate the small trig values for fft_HEIGHT plus optionally trig values used in pairSq.
u64 pfaMulMod(u32 q, u64 a, u64 b) {     // a, b < p = 2^q - 1, q = 31 or 61.  Portable: no __int128 (MSVC), Mersenne reduction as Z61::_mul.
  u64 const p = (u64(1) << q) - 1;
  u128 const t = a * u128(b);
  u64 const lo = uint64_t(t), hi = uint64_t(t >> 64);
  u64 r = (lo & p) + ((lo >> q) | (hi << (64 - q)));    // < 2p
  return r >= p ? r - p : r;
}
u64 pfaPowMod(u32 q, u64 a, u64 e) { u64 r = 1; for (; e; e /= 2, a = pfaMulMod(q, a, a)) { if (e & 1) { r = pfaMulMod(q, r, a); } } return r; }
u64 pfaRootOfUnity(u32 q, u32 R) {
  u64 const p = (u64(1) << q) - 1;
  assert((p - 1) % R == 0);
  return pfaPowMod(q, q == 61 ? 37 : 7, (p - 1) / R);
}

static vector<ulong2> genSmallTrigComboRawGF61(Args *args, vector<ulong2> tab, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {

  u32 const tail_trigs = args->value("TAIL_TRIGS61", 0);          // Default is reading all trigs from memory

  // PFA (MIDDLE = R * 2^k on an NTT, R = 3, 7, 9, 11, and 5, 15 without M31): with TW = width * middle/R the tail line kx + TW*k3 holds the frequencies
  // (k3, kx + TW*ky) and t^2 = w^k3 * v^(kx + TW*ky), w the R-th root of unity of the radix-R and v a root of order TW*height.
  // Each k3 gets the lines kx = 0..TW/2, mirroring the stock lines 0..H/2.
  if (middle & (middle - 1)) {
    u32 const height = size;
    u32 const R = middle / (middle & (~middle + 1));      // The odd part of middle, PFA
    width *= middle / R;                // PFA_TW: the tail lines of a row
    GF61 const v = GF61::root_one(width * height);
    GF61 const wR = GF61(Z61(pfaRootOfUnity(61, R)), Z61(0));
    auto trig = [&](u32 k3, u32 k) { GF61 const t = wR.pow(k3).mul(v.pow(k)); return ulong2{t.s0().get(), t.s1().get()}; };
    if (tail_trigs >= 1) {
      for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(0, width * me)); }
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          tab.push_back(trig(k3, u));
          if (!tail_single_wide) tab.push_back(trig(k3, u ? width - u : width / 2));
        }
      }
    }
    if (tail_trigs == 0) {
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          for (u32 v2 = 0; v2 < (tail_single_wide ? 1u : 2u); ++v2) {
            u32 const line = (v2 == 0) ? u : (u ? width - u : width / 2);
            for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(k3, line + width * me)); }
          }
        }
      }
    }
    return tab;
  }

  // From tailSquareGF61 pre-calculate some or all of these:  GF61 trig = slowTrigGF61(line + H * lowMe, ND / NH * 2);
  u32 const height = size;
  GF61 const root1wmh = GF61::root_one(width * middle * height);
  if (tail_trigs >= 1) {          // Some trig values in memory, some are computed with a complex multiply.  Best option on a Radeon VII.
    // Output line 0 trig values to be read by every u,v pair of lines
    for (u32 me = 0; me < height / radix; ++me) {
      tab.push_back(root1GF61(root1wmh, width * middle * me));
    }
    // Output the one or two GF61 multipliers to be read by one u,v pair of lines
    for (u32 line = 0; line <= width * middle / 2; ++line) {
      tab.push_back(root1GF61(root1wmh, line));
      if (!tail_single_wide) tab.push_back(root1GF61(root1wmh, line ? width * middle - line : width * middle / 2));
    }
  }
  if (tail_trigs == 0) {          // All trig values read from memory.  Best option for GPUs with great memory performance.
    for (u32 u = 0; u <= width * middle / 2; ++u) {
      for (u32 v = 0; std::cmp_less(v , (tail_single_wide ? 1 : 2)); ++v) {
        u32 const line = (v == 0) ? u : (u ? width * middle - u : width * middle / 2);
        for (u32 me = 0; me < height / radix; ++me) {
          tab.push_back(root1GF61(root1wmh, line + width * middle * me));
        }
      }
    }
  }

  return tab;
}

// The tail line multipliers (TAIL_TRIGS61 >= 1) follow the height table and line 0's G_H trig values (always read alone)
static vector<ulong2> genSmallTrigComboGF61(Args *args, bool amd, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {
  vector<ulong2> tab = genSmallTrigComboRawGF61(args, genSmallTrigGF61(size, radix, tabFormatGF61(args, amd)), width, middle, size, radix, tail_single_wide);
  u32 const mstart = 2 * size + size / radix;
  if (tab.size() > mstart) { formatTableGF61(tab, mstart, tab.size(), 0, tailFormatGF61(args, amd)); }
  return tab;
}

// The middle table sections read by middleMul and pfaRowMiddle (as is when middleMul chains), and by middleMul2 and pfaTwiddle(Inv)
static u32 midFormatGF61(Args *args, bool amd, bool pfa) {
  bool const chain = args->value("MIDDLE_CHAIN61", 0) != 0;
  return chain && !pfa ? 0 : formatGF61(args, amd, 10, !chain);
}
static u32 mid2FormatGF61(Args *args, bool amd) { return formatGF61(args, amd, 100); }

static vector<ulong2> genMiddleTrigGF61(u32 smallH, u32 middle, u32 width, u32 fmt, u32 fmt2) {
  vector<ulong2> tab;
  if (middle & (middle - 1)) {
    // PFA, see pfaTwiddle.  A row has bh = smallH * m2 lines and w is a root of order width*bh:
    //   trig2[k] = w^k for k < bh, then the row's middleMul twiddles w^(width*y*k) for 0 < k < middle/R and y < smallH,
    //   then trig2 times 1/R (bh entries, for pfaMiddleOut), then at smallH * (middle - 1): trig1[k] = w^(bh*k) for k < width
    u32 const m2 = middle & (~middle + 1), bh = smallH * m2;     // m2: the power-of-two part of middle
    GF61 const root1wbh = GF61::root_one(width * bh);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(root1GF61(root1wbh, k)); }
    GF61 const root1bh = GF61::root_one(bh);
    for (u32 k = 1; k < m2; ++k) {
      for (u32 y = 0; y < smallH; ++y) { tab.push_back(root1GF61(root1bh, y * k)); }
    }
    // A copy of the first table times 1/PFA, for pfaMiddleOut (see pfaTwiddleInv), in the space up to smallH * (middle - 1)
    u32 const R = middle / m2;
    u64 const invR = pfaPowMod(61, R, (u64(1) << 61) - 3);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(tab[k]); tab.back().first = pfaMulMod(61, tab[k].first, invR); tab.back().second = pfaMulMod(61, tab[k].second, invR); }
    tab.resize(smallH * (middle - 1));
    GF61 const root1w = GF61::root_one(width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF61(root1w, k)); }
    // The twiddles pfaRowMiddle and pfaTwiddle(Inv) multiply by, the Karatsuba terms of entry k at smallH * middle + width + k (MIDDLE_PRE61)
    u32 const pre = smallH * middle + width;
    formatTableGF61(tab, bh, bh + smallH * (m2 - 1), pre + bh, fmt);
    formatTableGF61(tab, smallH * (middle - 1), smallH * (middle - 1) + width, pre + smallH * (middle - 1), fmt2);
  } else {
    GF61 const root1hm = GF61::root_one(smallH * middle);
    for (u32 m = 1; m < middle; ++m) {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1GF61(root1hm, k * m)); }
    }
    GF61 const root1mw = GF61::root_one(middle * width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF61(root1mw, k)); }
    GF61 const root1wmh = GF61::root_one(width * middle * smallH);
    for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1GF61(root1wmh, k)); }
    // The twiddles middleMul and middleMul2 multiply by, the Karatsuba terms of entry k at smallH * middle + width + k (MIDDLE_PRE61)
    u32 const pre = smallH * middle + width;
    formatTableGF61(tab, 0, smallH * (middle - 1), pre, fmt);
    formatTableGF61(tab, smallH * (middle - 1), smallH * (middle - 1) + width, pre + smallH * (middle - 1), fmt2);
  }
  return tab;
}


/**********************************************************/
/*  Build all the needed trig values into one big buffer  */
/**********************************************************/

static vector<double2> genSmallTrig(FFTConfig fft, u32 size, u32 radix, bool chain31, u32 fmt61) {
  vector<double2> tab;
  size_t tabsize;

  if (fft.FFT_FP64) {
    tab = genSmallTrigFP64(size, radix);
    tab.resize(SMALLTRIG_FP64_SIZE(size, 0, 0, 0, 0));
  }

  if (fft.FFT_FP32) {
    vector<float2> tab1 = genSmallTrigFP32(size, radix);
    tab1.resize(SMALLTRIG_FP32_SIZE(size, 0, 0, 0, 0));
    // Append tab1 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab1.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab1.data(), tab1.size() * 2 * sizeof(float));
  }

  if (fft.NTT_GF31) {
    vector<uint2> tab2 = genSmallTrigGF31(size, radix, chain31);
    tab2.resize(SMALLTRIG_GF31_SIZE(size, 0, 0, 0, 0));
    // Append tab2 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab2.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab2.data(), tab2.size() * 2 * sizeof(uint));
  }

  if (fft.NTT_GF61) {
    vector<ulong2> tab3 = genSmallTrigGF61(size, radix, fmt61);
    tab3.resize(SMALLTRIG_GF61_SIZE(size, 0, 0, 0, 0));
    // Append tab3 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab3.size());
    memcpy((double *) tab.data() + tabsize * 2, tab3.data(), tab3.size() * 2 * sizeof(ulong));
  }

  return tab;
}

static vector<double2> genSmallTrigCombo(Args *args, bool amd, FFTConfig fft, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {
  vector<double2> tab;
  size_t tabsize;

  if (fft.FFT_FP64) {
    tab = genSmallTrigComboFP64(args, width, middle, size, radix, tail_single_wide, fft.isPfa());
    tab.resize(SMALLTRIGCOMBO_FP64_SIZE(width, middle, size, radix));
  }

  if (fft.FFT_FP32) {
    vector<float2> tab1 = genSmallTrigComboFP32(args, width, middle, size, radix, tail_single_wide, fft.isPfa());
    tab1.resize(SMALLTRIGCOMBO_FP32_SIZE(width, middle, size, radix));
    // Append tab1 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab1.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab1.data(), tab1.size() * 2 * sizeof(float));
  }

  if (fft.NTT_GF31) {
    vector<uint2> tab2 = genSmallTrigComboGF31(args, width, middle, size, radix, tail_single_wide);
    tab2.resize(SMALLTRIGCOMBO_GF31_SIZE(width, middle, size, radix));
    // Append tab2 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab2.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab2.data(), tab2.size() * 2 * sizeof(uint));
  }

  if (fft.NTT_GF61) {
    vector<ulong2> tab3 = genSmallTrigComboGF61(args, amd, width, middle, size, radix, tail_single_wide);
    tab3.resize(SMALLTRIGCOMBO_GF61_SIZE(width, middle, size, radix));
    // Append tab3 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab3.size());
    memcpy((double *) tab.data() + tabsize * 2, tab3.data(), tab3.size() * 2 * sizeof(ulong));
  }

  return tab;
}

// The FP middle trig table of a PFA hybrid, as genMiddleTrigGF61's PFA layout (see pfaTwiddle in fft-middle.cl).  A row has
// bh = smallH * m2 lines and w is a root of order width * bh:  w^k for k < bh, then the row's middleMul twiddles w^(width*y*k) for
// 0 < k < m2 and y < smallH, then at smallH * (middle - 1): w^(bh*k) for k < width.
template<typename T2, typename Root>
static vector<T2> genPfaMiddleTrigFP(u32 smallH, u32 middle, u32 width, Root root) {
  vector<T2> tab;
  u32 const m2 = middle & (~middle + 1), bh = smallH * m2;     // m2: the power-of-two part of middle
  for (u32 k = 0; k < bh; ++k) { tab.push_back(root(width * bh, k)); }
  for (u32 k = 1; k < m2; ++k) {
    for (u32 y = 0; y < smallH; ++y) { tab.push_back(root(bh, y * k)); }
  }
  tab.resize(smallH * (middle - 1));
  for (u32 k = 0; k < width; ++k) { tab.push_back(root(width, k)); }
  return tab;
}

static vector<double2> genMiddleTrig(FFTConfig fft, u32 smallH, u32 middle, u32 width, bool chain31, u32 fmt61, u32 fmt61b, u32 msplit) {
  vector<double2> tab;
  size_t tabsize;

  if (fft.FFT_FP64) {
    tab = fft.isPfa() ? genPfaMiddleTrigFP<double2>(smallH, middle, width, root1) : genMiddleTrigFP64(smallH, middle, width);
    tab.resize(MIDDLETRIG_FP64_SIZE(width, middle, smallH));
  }

  if (fft.FFT_FP32) {
    vector<float2> tab1 = fft.isPfa() ? genPfaMiddleTrigFP<float2>(smallH, middle, width, root1FP32) : genMiddleTrigFP32(smallH, middle, width);
    tab1.resize(MIDDLETRIG_FP32_SIZE(width, middle, smallH));
    // Append tab1 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab1.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab1.data(), tab1.size() * 2 * sizeof(float));
  }

  if (fft.NTT_GF31) {
    vector<uint2> tab2 = genMiddleTrigGF31(smallH, middle, width, chain31);
    tab2.resize(MIDDLETRIG_GF31_SIZE(width, middle, smallH));
    // Append tab2 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab2.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab2.data(), tab2.size() * 2 * sizeof(uint));
  }

  if (fft.NTT_GF61) {
    vector<ulong2> tab3 = genMiddleTrigGF61(smallH, middle, width, fmt61, fmt61b);
    if (tab3.size() < MIDDLETRIG_GF61_SIZE(width, middle, smallH)) { tab3.resize(MIDDLETRIG_GF61_SIZE(width, middle, smallH)); }   // Terms may follow:  no part follows the GF61 one
    // Append tab3 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab3.size());
    memcpy((double *) tab.data() + tabsize * 2, tab3.data(), tab3.size() * 2 * sizeof(ulong));
  }

  // MSPLIT:  the split type's middleMul2 table (see msplitTrig)
  if (msplit) {
    MsplitTrig const o = msplitTrig(width, middle, smallH, fft.FFT_FP64, fft.FFT_FP32, fft.NTT_GF31, fft.NTT_GF61, msplit);
    assert(tab.size() <= o.end);
    tab.resize(o.end);
    u32 const ms = middle == 9 ? 3 : 4;
    // root(MS * W, k), k < W, then root(MS * H, k), k < H, as "fancy" (cos - 1, sin):  angles up to 2 pi / MS (root1Fancy wants
    // less than pi / 2)
    auto const fancy = [ms](u32 n, u32 k) { long double const a = M_PIl * 2 * k / (ms * n); return pair{cosl(a) - 1, sinl(a)}; };
    if (o.fp64) {
      for (u32 k = 0; k < width; ++k)  { auto [c, sn] = fancy(width, k);  tab[o.fp64 + k] = double2{double(c), double(sn)}; }
      for (u32 k = 0; k < smallH; ++k) { auto [c, sn] = fancy(smallH, k); tab[o.fp64 + width + k] = double2{double(c), double(sn)}; }
    }
    if (o.gf61) {
      vector<ulong2> t;
      for (u32 k = 0; k < ms * width; ++k) { t.push_back(root1GF61(middle * width, k)); }
      t.resize(2 * ms * width);
      formatTableGF61(t, 0, ms * width, ms * width, fmt61b);
      memcpy((double *) (tab.data() + o.gf61), t.data(), t.size() * sizeof(ulong2));
    }
  }

  return tab;
}


/********************************************************/
/*        Code to manage a cache of trigBuffers         */
/********************************************************/

// Each field of the key is one "is this number type in use" flag and that type's TAIL_TRIGS setting.  They
// need separate bits: added together, as they used to be, a type in use with TAIL_TRIGS=n is indistinguishable
// from that type unused with TAIL_TRIGS=n+1, and a TAIL_TRIGS of 3 or more carries into the neighbouring
// field.  Two Gpus in one process can then share a cached table generated for the other one's number type,
// which is silently wrong twiddles -- caught, if at all, only by the Gerbicz check.
#define make_key_field(b, tt) (((((b) != 0) << 3) | ((tt) & 7)))
// ch is the GF31 table setting (chainTablesGF31):  the twiddles are stored times 2 or not
#define make_key_part(b,tt,b31,tt31,b32,tt32,b61,tt61,tk,ch) \
  ((((((((((make_key_field(b, tt) << 4) | make_key_field(b31, tt31)) << 4) | make_key_field(b32, tt32)) << 4) | make_key_field(b61, tt61)) << 1) | ((tk) != 0)) << 1) | ((ch) != 0))

// Extra coefficient layouts used by the SM 12.0 wavefront FFTs.
static uint2 rawTwiddle31(uint2 b) {
  auto twice=[](u32 x) { return 2u*(x-(x>0x3fffffffu?0x7fffffffu:0u)); };
  return {twice(b.first),twice(b.second)};
}

static uint2 centeredGF31(uint2 b) {
  constexpr u32 p=0x7fffffff;
  auto ev=[](u32 x) {
    constexpr u32 m=0x7fffffff;
    if (x>=m) x-=m;
    return x-(x&1u)*m;
  };
  return uint2{ev(b.first+p-b.second),ev(b.first+b.second)};
}

// The inverse of the sum/difference map applied to two even
// representatives gives same-parity signed coordinates in a diamond.
static uint2 evenTwiddle31(uint2 b) {
  const auto z=centeredGF31(b);
  const int64_t a=int32_t(z.first),c=int32_t(z.second);
  return {u32((a+c)/2),u32((c-a)/2)};
}

static uint2 scaledGF31(uint2 b) { return uint2{2 * b.first, 2 * b.second}; }

static vector<uint2> waveSmallTrigGF31(u32 size, u32 radix) {
  u32 const WG = size / radix;
  vector<uint2> tab;
  GF31 const root1size = GF31::root_one(size);

  // New SIZE=256, RADIX=8 which is really mixed radix-4 and radix-8.  This is for a 4 * 8 * 8 implementation.
  if (size == 256 && radix == 8) {
    for (u32 line = 1; line < radix/2; ++line) {
      for (u32 col = 0; col < WG*2; ++col) {
        tab.push_back(root1GF31(root1size, col * line));
      }
    }
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += 4) {
        tab.push_back(root1GF31(root1size, col * line));
      }
    }
  }

  // Standard roots
  else {
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        tab.push_back(root1GF31(root1size, col * line));
      }
    }

    // SIZE=2K, RADIX=8 is performed as 8 * 16 * 16.  The twiddles after its middle radix-16 step (see tabMul16_2K) are 15 lines
    // of 16 values, line j (j = 1..15) holding w256^(col*j).  They fit in the space left after the standard 7 lines of WG values.
    if (size == 2048 && radix == 8) {
      for (u32 line = 1; line < 16; ++line) {
        for (u32 col = 0; col < 16; ++col) {
          tab.push_back(root1GF31(root1size, 8 * col * line));
        }
      }
    }
  }

  // Second half:  each twiddle above times 2 (see cmulScaled in math.cl), read on AMD by tabMul, tabMul16 and tabMul8_4a/b
  u32 const n = tab.size();
  tab.resize(2 * size);
  for (u32 k = 0; k < n; ++k) { tab[size + k] = scaledGF31(tab[k]); }
  return tab;
}

// Generate the small trig values for fft_HEIGHT plus optionally trig values used in pairSq.

static vector<uint2> waveSmallTrigComboGF31(Args *args, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {
  vector<uint2> tab = waveSmallTrigGF31(size, radix);

  u32 const tail_trigs = args->value("TAIL_TRIGS31", 0);          // Default is reading all trigs from memory

  // PFA (MIDDLE = R * 2^k on an NTT), see genSmallTrigComboGF61
  if (middle & (middle - 1)) {
    u32 const height = size;
    u32 const R = middle / (middle & (~middle + 1));      // The odd part of middle, PFA
    width *= middle / R;                // PFA_TW: the tail lines of a row
    GF31 const v = GF31::root_one(width * height);
    GF31 const wR = GF31(Z31(pfaRootOfUnity(31, R)), Z31(0));
    auto trig = [&](u32 k3, u32 k) { GF31 const t = wR.pow(k3).mul(v.pow(k)); return uint2{t.s0().get(), t.s1().get()}; };
    if (tail_trigs >= 1) {
      for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(0, width * me)); }
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          tab.push_back(trig(k3, u));
          if (!tail_single_wide) tab.push_back(trig(k3, u ? width - u : width / 2));
        }
      }
    }
    if (tail_trigs == 0) {
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          for (u32 v2 = 0; v2 < (tail_single_wide ? 1u : 2u); ++v2) {
            u32 const line = (v2 == 0) ? u : (u ? width - u : width / 2);
            for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(k3, line + width * me)); }
          }
        }
      }
    }
    return tab;
  }

  // From tailSquareGF31 pre-calculate some or all of these:  GF31 trig = slowTrigGF31(line + H * lowMe, ND / NH * 2);
  u32 const height = size;
  GF31 const root1wmh = GF31::root_one(width * middle * height);
  if (tail_trigs >= 1) {          // Some trig values in memory, some are computed with a complex multiply.  Best option on a Radeon VII.
    // Output line 0 trig values to be read by every u,v pair of lines
    for (u32 me = 0; me < height / radix; ++me) {
      tab.push_back(root1GF31(root1wmh, width * middle * me));
    }
    // Output the one or two GF31 multipliers to be read by one u,v pair of lines
    for (u32 line = 0; line <= width * middle / 2; ++line) {
      tab.push_back(root1GF31(root1wmh, line));
      if (!tail_single_wide) tab.push_back(root1GF31(root1wmh, line ? width * middle - line : width * middle / 2));
    }
  }
  if (tail_trigs == 0) {          // All trig values read from memory.  Best option for GPUs with great memory performance.
    for (u32 u = 0; u <= width * middle / 2; ++u) {
      for (u32 v = 0; std::cmp_less(v , (tail_single_wide ? 1 : 2)); ++v) {
        u32 const line = (v == 0) ? u : (u ? width * middle - u : width * middle / 2);
        for (u32 me = 0; me < height / radix; ++me) {
          tab.push_back(root1GF31(root1wmh, line + width * middle * me));
        }
      }
    }
  }

  return tab;
}

static vector<uint2> waveMiddleTrigGF31(u32 smallH, u32 middle, u32 width) {
  vector<uint2> tab;
  if (middle & (middle - 1)) {
    // PFA, see genMiddleTrigGF61
    u32 const m2 = middle & (~middle + 1), bh = smallH * m2;     // m2: the power-of-two part of middle
    GF31 const root1wbh = GF31::root_one(width * bh);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(root1GF31(root1wbh, k)); }
    GF31 const root1bh = GF31::root_one(bh);
    for (u32 k = 1; k < m2; ++k) {
      for (u32 y = 0; y < smallH; ++y) { tab.push_back(root1GF31(root1bh, y * k)); }
    }
    // A copy of the first table times 1/PFA, for pfaMiddleOut (see pfaTwiddleInv), in the space up to smallH * (middle - 1)
    u32 const R = middle / m2;
    u64 const invR = pfaPowMod(31, R, (1u << 31) - 3);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(tab[k]); tab.back().first = pfaMulMod(31, tab[k].first, invR); tab.back().second = pfaMulMod(31, tab[k].second, invR); }
    tab.resize(smallH * (middle - 1));
    GF31 const root1w = GF31::root_one(width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF31(root1w, k)); }
  } else {
    GF31 const root1hm = GF31::root_one(smallH * middle);
    for (u32 m = 1; m < middle; ++m) {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1GF31(root1hm, k * m)); }
    }
    GF31 const root1mw = GF31::root_one(middle * width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF31(root1mw, k)); }
    GF31 const root1wmh = GF31::root_one(width * middle * smallH);
    for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1GF31(root1wmh, k)); }
    // Then the middleMul and middleMul2 twiddles (the first smallH * (middle - 1) + width entries) times 2, read on AMD by cmulScaled
    u32 const n = smallH * (middle - 1) + width;
    for (u32 k = 0; k < n; ++k) { tab.push_back(scaledGF31(tab[k])); }
  }
  return tab;
}


// The scaled terms of a GF61 twiddle b that the GF61 trig tables store for cmulScaled (math.cl):  4 times cmul's Karatsuba terms reduced,
// (4 ((b.y - b.x) mod M61), 4 ((-b.x - b.y) mod M61)), and (4 b.x, 0).  All below 2^63.
static u64 reduceM61(u64 a) { u64 const M61 = (u64(1) << 61) - 1; return a >= M61 ? a - M61 : a; }
static ulong2 scaledKaratsubaGF61(ulong2 b) {
  u64 const M61 = (u64(1) << 61) - 1;
  u64 const bx = reduceM61(b.first), by = reduceM61(b.second);
  return ulong2{4 * reduceM61(by + M61 - bx), 4 * reduceM61(2 * M61 - reduceM61(bx + by))};
}
static ulong2 scaledXGF61(ulong2 b) { return ulong2{4 * reduceM61(b.first), 0}; }

static vector<ulong2> waveSmallTrigGF61(u32 size, u32 radix) {
  u32 const WG = size / radix;
  vector<ulong2> tab;
  GF61 const root1size = GF61::root_one(size);

  // New SIZE=256, RADIX=8 which is really mixed radix-4 and radix-8.  This is for a 4 * 8 * 8 implementation.
  if (size == 256 && radix == 8) {
    for (u32 line = 1; line < radix/2; ++line) {
      for (u32 col = 0; col < WG*2; ++col) {
        tab.push_back(root1GF61(root1size, col * line));
      }
    }
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; col += 4) {
        tab.push_back(root1GF61(root1size, col * line));
      }
    }
  }

  // Standard roots
  else {
    for (u32 line = 1; line < radix; ++line) {
      for (u32 col = 0; col < WG; ++col) {
        tab.push_back(root1GF61(root1size, col * line));
      }
    }

    // SIZE=2K, RADIX=8 is performed as 8 * 16 * 16.  The twiddles after its middle radix-16 step (see tabMul16_2K) are 15 lines
    // of 16 values, line j (j = 1..15) holding w256^(col*j).  They fit in the space left after the standard 7 lines of WG values.
    if (size == 2048 && radix == 8) {
      for (u32 line = 1; line < 16; ++line) {
        for (u32 col = 0; col < 16; ++col) {
          tab.push_back(root1GF61(root1size, 8 * col * line));
        }
      }
    }
  }

  // Second and third part (size entries each):  for each twiddle b above, its scaled Karatsuba terms and its scaled b.x, read on AMD by
  // cmulScaled (tabMul, tabMul16, tabMul8_4a/b)
  u32 const n = tab.size();
  tab.resize(3 * size);
  for (u32 k = 0; k < n; ++k) { tab[size + k] = scaledKaratsubaGF61(tab[k]); tab[2 * size + k] = scaledXGF61(tab[k]); }
  return tab;
}

// Generate the small trig values for fft_HEIGHT plus optionally trig values used in pairSq.
static vector<ulong2> waveSmallTrigComboGF61(Args *args, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {
  vector<ulong2> tab = waveSmallTrigGF61(size, radix);

  u32 const tail_trigs = args->value("TAIL_TRIGS61", 0);          // Default is reading all trigs from memory

  // PFA (MIDDLE = R * 2^k on an NTT, R = 3, 7, 9, 11, and 5, 15 without M31): with TW = width * middle/R the tail line kx + TW*k3 holds the frequencies
  // (k3, kx + TW*ky) and t^2 = w^k3 * v^(kx + TW*ky), w the R-th root of unity of the radix-R and v a root of order TW*height.
  // Each k3 gets the lines kx = 0..TW/2, mirroring the stock lines 0..H/2.
  if (middle & (middle - 1)) {
    u32 const height = size;
    u32 const R = middle / (middle & (~middle + 1));      // The odd part of middle, PFA
    width *= middle / R;                // PFA_TW: the tail lines of a row
    GF61 const v = GF61::root_one(width * height);
    GF61 const wR = GF61(Z61(pfaRootOfUnity(61, R)), Z61(0));
    auto trig = [&](u32 k3, u32 k) { GF61 const t = wR.pow(k3).mul(v.pow(k)); return ulong2{t.s0().get(), t.s1().get()}; };
    if (tail_trigs >= 1) {
      for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(0, width * me)); }
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          tab.push_back(trig(k3, u));
          if (!tail_single_wide) tab.push_back(trig(k3, u ? width - u : width / 2));
        }
      }
    }
    if (tail_trigs == 0) {
      for (u32 k3 = 0; k3 < R; ++k3) {
        for (u32 u = 0; u <= width / 2; ++u) {
          for (u32 v2 = 0; v2 < (tail_single_wide ? 1u : 2u); ++v2) {
            u32 const line = (v2 == 0) ? u : (u ? width - u : width / 2);
            for (u32 me = 0; me < height / radix; ++me) { tab.push_back(trig(k3, line + width * me)); }
          }
        }
      }
    }
    return tab;
  }

  // From tailSquareGF61 pre-calculate some or all of these:  GF61 trig = slowTrigGF61(line + H * lowMe, ND / NH * 2);
  u32 const height = size;
  GF61 const root1wmh = GF61::root_one(width * middle * height);
  if (tail_trigs >= 1) {          // Some trig values in memory, some are computed with a complex multiply.  Best option on a Radeon VII.
    // Output line 0 trig values to be read by every u,v pair of lines
    for (u32 me = 0; me < height / radix; ++me) {
      tab.push_back(root1GF61(root1wmh, width * middle * me));
    }
    // Output the one or two GF61 multipliers to be read by one u,v pair of lines
    for (u32 line = 0; line <= width * middle / 2; ++line) {
      tab.push_back(root1GF61(root1wmh, line));
      if (!tail_single_wide) tab.push_back(root1GF61(root1wmh, line ? width * middle - line : width * middle / 2));
    }
  }
  if (tail_trigs == 0) {          // All trig values read from memory.  Best option for GPUs with great memory performance.
    for (u32 u = 0; u <= width * middle / 2; ++u) {
      for (u32 v = 0; std::cmp_less(v , (tail_single_wide ? 1 : 2)); ++v) {
        u32 const line = (v == 0) ? u : (u ? width * middle - u : width * middle / 2);
        for (u32 me = 0; me < height / radix; ++me) {
          tab.push_back(root1GF61(root1wmh, line + width * middle * me));
        }
      }
    }
  }

  return tab;
}

static vector<ulong2> waveMiddleTrigGF61(u32 smallH, u32 middle, u32 width) {
  vector<ulong2> tab;
  if (middle & (middle - 1)) {
    // PFA, see pfaTwiddle.  A row has bh = smallH * m2 lines and w is a root of order width*bh:
    //   trig2[k] = w^k for k < bh, then the row's middleMul twiddles w^(width*y*k) for 0 < k < middle/R and y < smallH,
    //   then trig2 times 1/R (bh entries, for pfaMiddleOut), then at smallH * (middle - 1): trig1[k] = w^(bh*k) for k < width
    u32 const m2 = middle & (~middle + 1), bh = smallH * m2;     // m2: the power-of-two part of middle
    GF61 const root1wbh = GF61::root_one(width * bh);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(root1GF61(root1wbh, k)); }
    GF61 const root1bh = GF61::root_one(bh);
    for (u32 k = 1; k < m2; ++k) {
      for (u32 y = 0; y < smallH; ++y) { tab.push_back(root1GF61(root1bh, y * k)); }
    }
    // A copy of the first table times 1/PFA, for pfaMiddleOut (see pfaTwiddleInv), in the space up to smallH * (middle - 1)
    u32 const R = middle / m2;
    u64 const invR = pfaPowMod(61, R, (u64(1) << 61) - 3);
    for (u32 k = 0; k < bh; ++k) { tab.push_back(tab[k]); tab.back().first = pfaMulMod(61, tab[k].first, invR); tab.back().second = pfaMulMod(61, tab[k].second, invR); }
    tab.resize(smallH * (middle - 1));
    GF61 const root1w = GF61::root_one(width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF61(root1w, k)); }
  } else {
    GF61 const root1hm = GF61::root_one(smallH * middle);
    for (u32 m = 1; m < middle; ++m) {
      for (u32 k = 0; k < smallH; ++k) { tab.push_back(root1GF61(root1hm, k * m)); }
    }
    GF61 const root1mw = GF61::root_one(middle * width);
    for (u32 k = 0; k < width; ++k)  { tab.push_back(root1GF61(root1mw, k)); }
    GF61 const root1wmh = GF61::root_one(width * middle * smallH);
    for (u32 k = 0; k < smallH; ++k)  { tab.push_back(root1GF61(root1wmh, k)); }
    // Then the scaled Karatsuba terms and the scaled b.x of the middleMul and middleMul2 twiddles (the first smallH * (middle - 1) + width
    // entries), read on AMD by cmulScaled (not at MIDDLE >= 16 with INPLACE=0, see MIDDLE_SCALED61)
    u32 const n = smallH * (middle - 1) + width;
    for (u32 k = 0; k < n; ++k) { tab.push_back(scaledKaratsubaGF61(tab[k])); }
    for (u32 k = 0; k < n; ++k) { tab.push_back(scaledXGF61(tab[k])); }
  }
  return tab;
}
static vector<double2> waveSmallTrigCombo(Args *args, FFTConfig fft, u32 width, u32 middle, u32 size, u32 radix, bool tail_single_wide) {
  vector<double2> tab;
  size_t tabsize;

  if (fft.FFT_FP32) {
    vector<float2> tab1 = genSmallTrigComboFP32(args, width, middle, size, radix, tail_single_wide, false);
    tab1.resize(SMALLTRIGCOMBO_FP32_SIZE(width, middle, size, radix));
    // Append tab1 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab1.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab1.data(), tab1.size() * 2 * sizeof(float));
  }

  if (fft.NTT_GF31) {
    vector<uint2> tab2 = waveSmallTrigComboGF31(args, width, middle, size, radix, tail_single_wide);
    tab2.resize(WAVE_SMALLTRIGCOMBO_GF31_SIZE(width, middle, size, radix));
    if(size==512 && radix==8) {
      size_t const off=WAVE_SMALLTRIGCOMBO_GF31_BASE(width, middle, size, radix);
      for(size_t k=0;k<7*64;++k) {
        auto b=tab2[k];tab2[off+k]={2*b.first,2*b.second};
        tab2[off+512+k]=centeredGF31(b);
        tab2[off+1024+k]=rawTwiddle31(b);
        tab2[off+1536+k]=evenTwiddle31(b);
      }
    }
    // Append tab2 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab2.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab2.data(), tab2.size() * 2 * sizeof(uint));
  }

  if (fft.NTT_GF61) {
    vector<ulong2> tab3 = waveSmallTrigComboGF61(args, width, middle, size, radix, tail_single_wide);
    tab3.resize(WAVE_SMALLTRIGCOMBO_GF61_SIZE(width, middle, size, radix));
    // Append independently of runtime flags: identical allocations/cache keys.
    // Preserve all original offsets (including PFA tail tables).
    if(size==512 && radix==8) {
      size_t const off=tab3.size();u64 const q=(u64(1)<<61)-1;
      tab3.resize(off+2*7*64+7*32);
      for(size_t k=0;k<7*64;++k) {
        auto b=tab3[k];u64 bx=b.first%q,by=b.second%q;
        tab3[off+k]={8*((by+q-bx)%q),8*((2*q-bx-by)%q)};
        tab3[off+7*64+k]={8*bx,0};
        // Extra tightly packed scalar coefficients; previous layouts stay intact.
        if(k&1) tab3[off+2*7*64+k/2].second=8*bx;
        else tab3[off+2*7*64+k/2].first=8*bx;
      }
    }

    // Append tab3 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab3.size());
    memcpy((double *) tab.data() + tabsize * 2, tab3.data(), tab3.size() * 2 * sizeof(ulong));
  }

  return tab;
}
static vector<double2> waveMiddleTrig(FFTConfig fft, u32 smallH, u32 middle, u32 width) {
  vector<double2> tab;
  size_t tabsize;

  if (fft.FFT_FP32) {
    vector<float2> tab1 = fft.isPfa() ? genPfaMiddleTrigFP<float2>(smallH, middle, width, root1FP32) : genMiddleTrigFP32(smallH, middle, width);
    tab1.resize(MIDDLETRIG_FP32_SIZE(width, middle, smallH));
    // Append tab1 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab1.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab1.data(), tab1.size() * 2 * sizeof(float));
  }

  if (fft.NTT_GF31) {
    vector<uint2> tab2 = waveMiddleTrigGF31(smallH, middle, width);
    tab2.resize(WAVE_MIDDLETRIG_GF31_SIZE(width, middle, smallH));
    if(width==512 && smallH==512 && (middle==7 || middle==6)){
      u32 const m2=middle & -middle, bh=smallH*m2, radix=middle/m2;

      size_t const off=WAVE_MIDDLETRIG_GF31_BASE(width,middle,smallH),count=size_t(width)*bh;
      vector<uint2> values(count);GF31 const step=GF31::root_one(count);GF31 current(1,0);
      for(size_t k=0;k<count;++k){values[k]={current.s0().get(),current.s1().get()};current=current.mul(step);}
      u32 const inv=pfaPowMod(31,radix,(u64(1)<<31)-3);
      for(u32 y=0;y<bh;++y)for(u32 x=0;x<width;++x){
        size_t const k=size_t(y)*width+x, i=size_t(x)*bh+y;auto a=values[size_t(x)*y];
        tab2[off+k]=a;tab2[off+count+i]={u32(pfaMulMod(31,a.first,inv)),u32(pfaMulMod(31,a.second,inv))};
        if(middle==6) {
          const size_t addr=off+5*count/2;
          tab2[addr+k]=evenTwiddle31(a);
          tab2[addr+count+i]=evenTwiddle31(tab2[off+count+i]);
          if(x==0&&y<smallH)tab2[addr+2*count+y]=evenTwiddle31(tab2[bh+y]);
        }
      }
      for(size_t k=0;k<count/4;++k){
        auto a=values[k];tab2[off+2*count+k]=a;
        tab2[off+2*count+count/4+k]={u32(pfaMulMod(31,a.first,inv)),u32(pfaMulMod(31,a.second,inv))};
      }
    }

    // Append tab2 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab2.size() / 2);
    memcpy((double *) tab.data() + tabsize * 2, tab2.data(), tab2.size() * 2 * sizeof(uint));
  }

  if (fft.NTT_GF61) {
    vector<ulong2> tab3 = waveMiddleTrigGF61(smallH, middle, width);
    tab3.resize(WAVE_MIDDLETRIG_GF61_SIZE(width, middle, smallH));
    // Research tables are present regardless of runtime mode, so the existing
    // shape cache key stays valid. Original table and all field offsets remain.
    if (width==512 && smallH==512 && (middle==7 || middle==6 || middle==9)) {
      u32 const m2=middle & -middle, bh=smallH*m2, radix=middle/m2;

      size_t const off=tab3.size(), count=size_t(width)*bh;
      vector<ulong2> values(count);
      GF61 const step=GF61::root_one(count);GF61 current(1,0);
      for(size_t k=0;k<count;++k){values[k]={current.s0().get(),current.s1().get()};current=current.mul(step);}
      u64 const mod=(u64(1)<<61)-1,inv=pfaPowMod(61,radix,mod-2);
      tab3.resize(off+4*count+count/2);
      for(size_t k=0;k<count/4;++k){
        auto a=values[k];tab3[off+4*count+k]=a;
        tab3[off+4*count+count/4+k]={pfaMulMod(61,a.first,inv),pfaMulMod(61,a.second,inv)};
      }
      for(u32 y=0;y<bh;++y)for(u32 x=0;x<width;++x){
        size_t const k=size_t(y)*width+x, i=size_t(x)*bh+y;auto a=values[size_t(x)*y];
        ulong2 b={pfaMulMod(61,a.first,inv),pfaMulMod(61,a.second,inv)};
        tab3[off+k]=a;tab3[off+count+i]=b;
        tab3[off+2*count+k]={8*((a.second+mod-a.first)%mod),8*((2*mod-a.second-a.first)%mod)};
        tab3[off+3*count+i]={8*((b.second+mod-b.first)%mod),8*((2*mod-b.second-b.first)%mod)};
      }
    }

    // Append tab3 to tab
    tabsize = tab.size();
    tab.resize(tabsize + tab3.size());
    memcpy((double *) tab.data() + tabsize * 2, tab3.data(), tab3.size() * 2 * sizeof(ulong));
  }

  return tab;
}


TrigBufCache::~TrigBufCache() = default;

TrigPtr TrigBufCache::smallTrig(Args *args, FFTConfig fft, u32 width, u32 nW, u32 middle, u32 height, u32 nH, bool tail_single_wide) {
  if (args->value("WAVEFRONT_R2", 0)) { return smallTrigCombo(args, fft, width, middle, height, nH, tail_single_wide); }
  std::scoped_lock const lock{mut};
  auto& m = small;
  TrigPtr p{};

  u32 const tail_trigs = args->value("TAIL_TRIGS", 2);                 // Default is calculating FP64 trigs from scratch, no memory accesses
  u32 const tail_trigs31 = args->value("TAIL_TRIGS31", 2);             // Default is reading GF31 trigs from memory
  u32 const tail_trigs32 = args->value("TAIL_TRIGS32", 2);             // Default is calculating FP32 trigs from scratch, no memory accesses
  u32 const tail_trigs61 = args->value("TAIL_TRIGS61", 2);             // Default is reading GF61 trigs from memory
  bool const chain31 = chainTablesGF31(args, false);
  bool const amd = isAmdGpu(context->deviceId());
  u32 const fmt61 = fft.NTT_GF61 ? tabFormatGF61(args, amd) : 0, fmt61tail = fft.NTT_GF61 ? tailFormatGF61(args, amd) : 0;
  u32 const key_part = (u32(args->value("WAVEFRONT_R2", 0) != 0) << 31) | make_key_part(fft.FFT_FP64, tail_trigs, fft.NTT_GF31, tail_trigs31, fft.FFT_FP32, tail_trigs32, fft.NTT_GF61, tail_trigs61, tail_single_wide, chain31)
                       | fmt61 << 21 | fmt61tail << 24     // How the GF61 width/height twiddles and tail multipliers are stored
                       | u32(fft.isPfa()) << 20;     // PFA lays out the FP tail trig values differently (a 212 and a 232 FFT64 share the shape)

  // See if there is an existing smallTrigCombo that we can return (using only a subset of the data)
  // In theory, we could match any smallTrigCombo where width matches.  However, SMALLTRIG_GF31_SIZE wouldn't be able to figure out the size.
  // In practice, those cases will likely never arise.
  if (width == height && nW == nH) {
    decay_t<decltype(m)>::key_type const key{height, nH, width, middle, key_part};
    auto it = m.find(key);
    if (it != m.end() && (p = it->second.lock())) return p;
  }

  // See if there is an existing non-combo smallTrig that we can return
  decay_t<decltype(m)>::key_type const key{width, nW, 0, 0, key_part}; 
  auto it = m.find(key);
  if (it != m.end() && (p = it->second.lock())) return p;

  // Create a new non-combo
  p = make_shared<TrigBuf>(context, genSmallTrig(fft, width, nW, chain31, fmt61));
  m[key] = p;
  smallCache.add(p);
  return p;
}

TrigPtr TrigBufCache::smallTrigCombo(Args *args, FFTConfig fft, u32 width, u32 middle, u32 height, u32 nH, bool tail_single_wide) {
  u32 const tail_trigs = args->value("TAIL_TRIGS", 2);                 // Default is calculating FP64 trigs from scratch, no memory accesses
  u32 const tail_trigs31 = args->value("TAIL_TRIGS31", 2);             // Default is reading GF31 trigs from memory
  u32 const tail_trigs32 = args->value("TAIL_TRIGS32", 2);             // Default is calculating FP32 trigs from scratch, no memory accesses
  u32 const tail_trigs61 = args->value("TAIL_TRIGS61", 2);             // Default is reading GF61 trigs from memory
  bool const chain31 = chainTablesGF31(args, false);
  bool const amd = isAmdGpu(context->deviceId());
  u32 const fmt61 = fft.NTT_GF61 ? tabFormatGF61(args, amd) : 0, fmt61tail = fft.NTT_GF61 ? tailFormatGF61(args, amd) : 0;
  u32 const key_part = (u32(args->value("WAVEFRONT_R2", 0) != 0) << 31) | make_key_part(fft.FFT_FP64, tail_trigs, fft.NTT_GF31, tail_trigs31, fft.FFT_FP32, tail_trigs32, fft.NTT_GF61, tail_trigs61, tail_single_wide, chain31)
                       | fmt61 << 21 | fmt61tail << 24     // How the GF61 width/height twiddles and tail multipliers are stored
                       | u32(fft.isPfa()) << 20;     // PFA lays out the FP tail trig values differently (a 212 and a 232 FFT64 share the shape)

  // If there are no pre-computed trig values we might be able to share this trig table with fft_WIDTH
  if (((tail_trigs == 2 && fft.FFT_FP64) || (tail_trigs32 == 2 && fft.FFT_FP32)) && !fft.NTT_GF31 && !fft.NTT_GF61)
    return smallTrig(args, fft, height, nH, middle, height, nH, tail_single_wide);

  std::scoped_lock const lock{mut};
  auto& m = small;
  decay_t<decltype(m)>::key_type const key{height, nH, width, middle, key_part};

  TrigPtr p{};
  auto it = m.find(key);
  if (it == m.end() || !(p = it->second.lock())) {
    p = make_shared<TrigBuf>(context, args->value("WAVEFRONT_R2", 0) ? waveSmallTrigCombo(args, fft, width, middle, height, nH, tail_single_wide) : genSmallTrigCombo(args, amd, fft, width, middle, height, nH, tail_single_wide));
    m[key] = p;
    smallCache.add(p);
  }
  return p;
}

TrigPtr TrigBufCache::middleTrig(Args *args, FFTConfig fft, u32 SMALL_H, u32 MIDDLE, u32 width, u32 msplit) {
  std::scoped_lock const lock{mut};
  auto& m = middle;
  bool const chain31 = chainTablesGF31(args, true);
  bool const amd = isAmdGpu(context->deviceId());
  u32 const fmt61 = fft.NTT_GF61 ? midFormatGF61(args, amd, fft.isPfa()) : 0, fmt61b = fft.NTT_GF61 ? mid2FormatGF61(args, amd) : 0;
  u32 const key_part = (u32(args->value("WAVEFRONT_R2", 0) != 0) << 31) | make_key_part(fft.FFT_FP64, 0, fft.NTT_GF31, 0, fft.FFT_FP32, 0, fft.NTT_GF61, 0, fft.isPfa(), chain31)   // FFT64 may or may not be PFA
                       | fmt61 << 20 | fmt61b << 23        // How the GF61 twiddles are stored
                       | msplit << 27;                      // MSPLIT's tables (see msplitTrig)
  decay_t<decltype(m)>::key_type const key{SMALL_H, MIDDLE, width, key_part};

  TrigPtr p{};
  auto it = m.find(key);
  if (it == m.end() || !(p = it->second.lock())) {
    p = make_shared<TrigBuf>(context, args->value("WAVEFRONT_R2", 0) ? waveMiddleTrig(fft, SMALL_H, MIDDLE, width) : genMiddleTrig(fft, SMALL_H, MIDDLE, width, chain31, fmt61, fmt61b, msplit));
    m[key] = p;
    middleCache.add(p);
  }
  return p;
}
