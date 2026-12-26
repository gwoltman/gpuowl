// Copyright (C) Mihai Preda and George Woltman

#include "Pm1.h"
#include "File.h"
#include "CycleFile.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <span>
#include <thread>

namespace pm1 {

namespace {

// A natural number as little-endian 32-bit words with no leading zero word (zero is the empty vector).
using Nat = vector<u32>;

void trim(Nat& a) {
  while (!a.empty() && a.back() == 0) { a.pop_back(); }
}

// The products work on 64-bit limbs, on views (std::span) of the operands and of the result, so that Karatsuba copies nothing.
using Limbs = vector<u64>;
using LimbsIn = std::span<const u64>;
using LimbsOut = std::span<u64>;

void trim(Limbs& a) {
  while (!a.empty() && a.back() == 0) { a.pop_back(); }
}

LimbsIn trimmed(LimbsIn a) {
  while (!a.empty() && a.back() == 0) { a = a.first(a.size() - 1); }
  return a;
}

// r += x, which must fit in r
void addTo(LimbsOut r, LimbsIn x) {
  u64 carry = 0;
  size_t i = 0;
  for (; i < x.size(); ++i) {
    u64 const t = r[i] + x[i];
    u64 const sum = t + carry;
    carry = u64(t < x[i]) + u64(sum < t);
    r[i] = sum;
  }
  for (; carry; ++i) { carry = ++r[i] == 0; }
}

// r -= x; requires r >= x
void subtractFrom(LimbsOut r, LimbsIn x) {
  u64 borrow = 0;
  size_t i = 0;
  for (; i < x.size(); ++i) {
    u64 const t = r[i] - x[i];
    u64 const nextBorrow = u64(r[i] < x[i]) + u64(t < borrow);
    r[i] = t - borrow;
    borrow = nextBorrow;
  }
  for (; borrow; ++i) { borrow = r[i]-- == 0; }
}

// r = |x - y| for r.size() >= the sizes of x and y; returns whether x < y
bool absDiff(LimbsOut r, LimbsIn x, LimbsIn y) {
  x = trimmed(x);
  y = trimmed(y);
  bool const less = x.size() != y.size() ? x.size() < y.size()
                                         : std::lexicographical_compare(x.rbegin(), x.rend(), y.rbegin(), y.rend());
  if (less) { std::swap(x, y); }
  std::ranges::fill(std::ranges::copy(x, r.begin()).out, r.end(), u64(0));
  subtractFrom(r, y);
  return less;
}

constexpr size_t KARATSUBA = 32;

// The scratch that mulTo needs for operands of up to n limbs:  2 m for this level, m = (n + 1) / 2, then the larger of 2 m + 1 and
// the next level's
constexpr size_t scratchSize(size_t n) { return 4 * n + 256; }

// r = a b, all a.size() + b.size() limbs of it.  r and scratch must not overlap the operands.
void mulTo(LimbsOut r, LimbsIn a, LimbsIn b, LimbsOut scratch) {
  assert(r.size() == a.size() + b.size());
  if (a.size() < b.size()) { std::swap(a, b); }

  if (b.size() < KARATSUBA) {
    std::ranges::fill(r, u64(0));
    for (size_t i = 0; i < b.size(); ++i) {
      u64 carry = 0;
      for (size_t j = 0; j < a.size(); ++j) {
        u128 const t = u128(b[i]) * a[j] + r[i + j] + carry;
        r[i + j] = u64(t);
        carry = u64(t >> 64);
      }
      r[i + a.size()] = carry;
    }
    return;
  }

  size_t const m = (a.size() + 1) / 2;
  LimbsIn const a0 = a.first(m), a1 = a.subspan(m);

  if (b.size() <= m) {      // a0 b + (a1 b << m)
    mulTo(r.first(m + b.size()), a0, b, scratch);
    LimbsOut const high = scratch.first(a1.size() + b.size());
    mulTo(high, a1, b, scratch.subspan(high.size()));
    std::ranges::fill(r.subspan(m + b.size()), u64(0));
    addTo(r.subspan(m), high);
    return;
  }

  // z0 = a0 b0, z2 = a1 b1;  the middle a0 b1 + a1 b0 is z0 + z2 - (a0 - a1) (b0 - b1)
  LimbsIn const b0 = b.first(m), b1 = b.subspan(m);
  LimbsOut const diffs = scratch.first(2 * m), rest = scratch.subspan(2 * m);
  bool const negative = absDiff(r.first(m), a0, a1) != absDiff(r.subspan(m, m), b0, b1);
  mulTo(diffs, r.first(m), r.subspan(m, m), rest);

  LimbsOut const z0 = r.first(2 * m), z2 = r.subspan(2 * m);
  mulTo(z0, a0, b0, rest);
  mulTo(z2, a1, b1, rest);

  LimbsOut const middle = rest.first(2 * m + 1);
  std::ranges::copy(z0, middle.begin());
  middle.back() = 0;
  addTo(middle, z2);
  if (negative) { addTo(middle, diffs); } else { subtractFrom(middle, diffs); }
  addTo(r.subspan(m), trimmed(middle));
}

Limbs mul(LimbsIn a, LimbsIn b) {
  Limbs r(a.size() + b.size());
  Limbs scratch(scratchSize(std::max(a.size(), b.size())));
  mulTo(r, a, b, scratch);
  trim(r);
  return r;
}

Limbs toLimbs(const Nat& a) {
  Limbs r((a.size() + 1) / 2);
  for (size_t i = 0; i < a.size(); ++i) { r[i / 2] |= u64(a[i]) << (32 * (i % 2)); }
  return r;
}

Nat toNat(LimbsIn a) {
  Nat r(2 * a.size());
  for (size_t i = 0; i < a.size(); ++i) { r[2 * i] = u32(a[i]); r[2 * i + 1] = u32(a[i] >> 32); }
  trim(r);
  return r;
}

Nat square(const Nat& a) {
  Limbs const x = toLimbs(a);
  return toNat(mul(x, x));
}

// a mod m for m != 0: Knuth's algorithm D on 32-bit limbs
Nat modNat(const Nat& a, const Nat& m) {
  size_t const n = m.size();
  if (a.size() < n) { return a; }
  if (n == 1) {
    u64 r = 0;
    for (size_t i = a.size(); i-- > 0;) { r = ((r << 32) | a[i]) % m[0]; }
    Nat out{u32(r)};
    trim(out);
    return out;
  }
  unsigned s = 0;
  for (u32 t = m.back(); !(t & 0x80000000u); t <<= 1) { ++s; }
  Nat vn(n), un(a.size() + 1);
  for (size_t i = n - 1; i > 0; --i) { vn[i] = (m[i] << s) | (s ? m[i - 1] >> (32 - s) : 0); }
  vn[0] = m[0] << s;
  un[a.size()] = s ? a.back() >> (32 - s) : 0;
  for (size_t i = a.size() - 1; i > 0; --i) { un[i] = (a[i] << s) | (s ? a[i - 1] >> (32 - s) : 0); }
  un[0] = a[0] << s;
  for (size_t j = a.size() - n + 1; j-- > 0;) {
    u64 const num = (u64(un[j + n]) << 32) | un[j + n - 1];
    u64 qhat = num / vn[n - 1];
    u64 rhat = num % vn[n - 1];
    while (qhat >> 32 || qhat * vn[n - 2] > ((rhat << 32) | un[j + n - 2])) {
      --qhat;
      rhat += vn[n - 1];
      if (rhat >> 32) { break; }
    }
    i64 borrow = 0;
    u64 carry = 0;
    for (size_t i = 0; i < n; ++i) {
      u64 const prod = qhat * vn[i] + carry;
      carry = prod >> 32;
      i64 const t = i64(un[i + j]) - borrow - i64(prod & 0xFFFFFFFFu);
      un[i + j] = u32(t);
      borrow = t < 0 ? 1 : 0;
    }
    i64 const t = i64(un[j + n]) - borrow - i64(carry);
    un[j + n] = u32(t);
    if (t < 0) {
      u64 c = 0;
      for (size_t i = 0; i < n; ++i) {
        u64 const sum = u64(un[i + j]) + vn[i] + c;
        un[i + j] = u32(sum);
        c = sum >> 32;
      }
      un[j + n] += u32(c);
    }
  }
  Nat r(n);
  for (size_t i = 0; i < n; ++i) { r[i] = (un[i] >> s) | (s ? u32(u64(un[i + 1]) << (32 - s)) : 0); }
  trim(r);
  return r;
}

Nat doubled(const Nat& a) {
  Nat r(a.size() + 1);
  u32 carry = 0;
  for (size_t i = 0; i < a.size(); ++i) { r[i] = (a[i] << 1) | carry; carry = a[i] >> 31; }
  r[a.size()] = carry;
  trim(r);
  return r;
}

}  // namespace

vector<u32> stage1Exponent(u64 p, u64 B1) {
  // Leaves: 2p, then the prime powers packed into 64 bits each.  Merging the leaves pairwise (a balanced tree) keeps the operands
  // of every multiplication about equal in size.
  vector<Limbs> level;
  level.push_back({2 * p});

  u64 pack = 1;
  forEachPrime(2, B1, [&](u64 q) {
    u64 power = q;
    u64 const max = B1 / q;
    while (power <= max) { power *= q; }                // the largest power of q that is <= B1
    if (pack > UINT64_MAX / power) {
      level.push_back({pack});
      pack = power;
    } else {
      pack *= power;
    }
  });
  if (pack != 1) { level.push_back({pack}); }

  while (level.size() > 1) {
    vector<Limbs> next;
    next.reserve((level.size() + 1) / 2);
    for (size_t i = 0; i + 1 < level.size(); i += 2) { next.push_back(mul(level[i], level[i + 1])); }
    if (level.size() % 2) { next.push_back(std::move(level.back())); }
    level = std::move(next);
  }
  return toNat(level.front());
}

vector<u32> stage1ExponentCached(const fs::path& dir, u64 p, u64 B1) {
  static constexpr const char *HEADER = "OWL P1EXP 1 N=1*2^%" PRIu64 "-1 B1=%" PRIu64 " words=%" PRIu64 "\n";
  fs::path const path = dir / ("B1-" + to_string(B1) + ".exp");
  if (File fi = File::openRead(path); fi) {
    u64 fileP{}, fileB1{}, nWords{};
    string const header = fi.readLine();
    if (sscanf(header.c_str(), HEADER, &fileP, &fileB1, &nWords) == 3 && fileP == p && fileB1 == B1 && nWords && nWords < (u64(1) << 32)) {
      try {
        vector<u32> words = fi.readChecked<u32>(nWords);
        if (words.back()) { return words; }
      } catch (const CRCError&) {
      } catch (const ReadError&) {
      }
    }
    log("Recomputing the P-1 exponent: '%s' is not valid\n", path.string().c_str());
  }

  vector<u32> words = stage1Exponent(p, B1);
  try {
    CycleFile fo{path};
    fo->printf(HEADER, p, B1, u64(words.size()));
    fo->writeChecked(words);
  } catch (const std::exception& e) {
    log("Can't write '%s' (%s); continuing without it\n", path.string().c_str(), e.what());
  }
  return words;
}

namespace {
constexpr const char* GCD1_HEADER = "OWL P1GCD 1 N=1*2^%" PRIu64 "-1 B1=%" PRIu64 " res64=%016" PRIx64 " crc=%08x no factor\n";
fs::path gcd1Path(const fs::path& dir, u64 B1) { return dir / ("B1-" + to_string(B1) + ".gcd1"); }
}

bool stage1GcdFoundNone(const fs::path& dir, u64 p, u64 B1, const vector<u32>& x) {
  File fi = File::openRead(gcd1Path(dir, B1));
  if (!fi) { return false; }
  char want[160];
  snprintf(want, sizeof(want), GCD1_HEADER, p, B1, res64(x), crc32(x));
  try {
    return fi.readLine() == want;
  } catch (const ReadError&) {
    return false;      // a damaged file:  the GCD runs again
  }
}

void stage1GcdMarkNone(const fs::path& dir, u64 p, u64 B1, const vector<u32>& x) {
  try {
    CycleFile fo{gcd1Path(dir, B1)};
    fo->printf(GCD1_HEADER, p, B1, res64(x), crc32(x));
  } catch (const std::exception& e) {
    log("Can't write '%s' (%s); continuing without it\n", gcd1Path(dir, B1).string().c_str(), e.what());
  }
}

void addBits(vector<u32>& acc, const vector<u32>& words, u64 lo, u32 len) {
  if (acc.size() < (len + 31) / 32 + 1) { acc.resize((len + 31) / 32 + 1, 0); }
  u64 carry = 0;
  size_t i = 0;
  for (u32 done = 0; done < len; done += 32, ++i) {
    u32 chunk = 0;
    u32 const n = std::min(32u, len - done);
    for (u32 b = 0; b < n; ++b) {
      if (testBit(words, lo + done + b)) { chunk |= u32(1) << b; }
    }
    u64 const t = u64(acc[i]) + chunk + carry;
    acc[i] = u32(t);
    carry = t >> 32;
  }
  for (; carry; ++i) {
    if (i == acc.size()) { acc.push_back(0); }
    u64 const t = u64(acc[i]) + carry;
    acc[i] = u32(t);
    carry = t >> 32;
  }
}

u64 shiftRight64(const vector<u32>& acc, u32 shift) {
  u64 r = 0;
  for (u64 i = shift; i < 32 * u64(acc.size()); ++i) {
    if (testBit(acc, i)) {
      assert(i - shift < 64);
      r |= u64(1) << (i - shift);
    }
  }
  return r;
}

string toDecimal(const vector<u32>& words) {
  vector<u32> n = words;
  while (!n.empty() && n.back() == 0) { n.pop_back(); }
  if (n.empty()) { return "0"; }
  vector<u32> chunks;    // base 10^9, least significant first
  while (!n.empty()) {
    u64 rem = 0;
    for (size_t i = n.size(); i-- > 0;) {
      u64 const cur = (rem << 32) | n[i];
      n[i] = u32(cur / 1'000'000'000);
      rem = cur % 1'000'000'000;
    }
    chunks.push_back(u32(rem));
    while (!n.empty() && n.back() == 0) { n.pop_back(); }
  }
  string s = to_string(chunks.back());
  char buf[16];
  for (size_t i = chunks.size() - 1; i-- > 0;) {
    snprintf(buf, sizeof(buf), "%09u", chunks[i]);
    s += buf;
  }
  return s;
}

bool isOne(const vector<u32>& words) {
  if (words.empty() || words[0] != 1) { return false; }
  for (size_t i = 1; i < words.size(); ++i) { if (words[i]) { return false; } }
  return true;
}

namespace {

// a b mod m, for m < 2^126, by doubling (only additions and shifts, so it also works with MSVC's U128)
u128 mulMod(u128 a, u128 b, u128 m) {
  u128 r = 0;
  for (int i = 127; i >= 0; --i) {
    r = r + r;
    if (r >= m) { r = r - m; }
    if (((b >> i) & 1) != 0) {
      r = r + a;
      if (r >= m) { r = r - m; }
    }
  }
  return r;
}

u128 powMod(u128 a, u128 e, u128 m) {
  u128 r = 1;
  for (int i = 127; i >= 0; --i) {
    r = mulMod(r, r, m);
    if (((e >> i) & 1) != 0) { r = mulMod(r, a, m); }
  }
  return r;
}

}

int isProbablePrime(const vector<u32>& w) {
  vector<u32> words = w;
  while (!words.empty() && words.back() == 0) { words.pop_back(); }
  if (bitLength(words) > 126) { return -1; }
  u128 n = 0;
  for (size_t i = words.size(); i-- > 0;) { n = (n << 32) + words[i]; }
  if (n < 2) { return 0; }
  if (n == 2) { return 1; }
  if ((n & 1) == 0) { return 0; }
  static constexpr u32 BASES[] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
  for (u32 q : BASES) {
    if (n == q) { return 1; }
    u64 rem = 0;
    for (size_t i = words.size(); i-- > 0;) { rem = ((rem << 32) | words[i]) % q; }
    if (rem == 0) { return 0; }
  }
  u128 d = n - 1;
  int s = 0;
  while ((d & 1) == 0) { d = d >> 1; ++s; }
  for (u32 a : BASES) {
    u128 x = powMod(a, d, n);
    if (x == 1 || x == n - 1) { continue; }
    bool composite = true;
    for (int i = 1; i < s && composite; ++i) {
      x = mulMod(x, x, n);
      if (x == n - 1) { composite = false; }
    }
    if (composite) { return 0; }
  }
  return 1;
}

int dividesMersenne(const vector<u32>& words, u64 p) {
  constexpr u64 MAX_BITS = u64(1) << 17;
  Nat g = words;
  trim(g);
  if (g.empty()) { return 0; }
  if (g.size() == 1 && g[0] == 1) { return 1; }
  if (bitLength(g) > MAX_BITS) { return -1; }
  int top = 63;
  while (top >= 0 && !((p >> top) & 1)) { --top; }
  Nat r{1};                                       // 2^p mod g by left-to-right binary exponentiation: log2(p) squarings
  for (int b = top; b >= 0; --b) {
    r = modNat(square(r), g);
    if ((p >> b) & 1) { r = modNat(doubled(r), g); }
  }
  return r.size() == 1 && r[0] == 1 ? 1 : 0;
}

u64 bitLength(const vector<u32>& words) {
  if (words.empty()) { return 0; }
  u64 bits = 32 * (words.size() - 1);
  for (u32 top = words.back(); top; top >>= 1) { ++bits; }
  return bits;
}

bool testBit(const vector<u32>& words, u64 i) {
  return i / 32 < words.size() && ((words[i / 32] >> (i % 32)) & 1);
}

vector<string> gcdFactor(const vector<u32>& g, int stage, u64 p) {
  if (isOne(g)) { return {}; }
  string const f = toDecimal(g);
  int const divides = dividesMersenne(g, p);
  if (divides == 0) {
    log("P-1 stage %d: the GCD returned %s, which does not divide 2^%" PRIu64 " - 1: a GPU error, not reporting it\n", stage, f.c_str(), p);
    throw "P-1 GCD result is not a factor";
  }
  int const prime = isProbablePrime(g);
  log("P-1 found a factor in stage %d: %s (%" PRIu64 " bits, %s%s)\n", stage, f.c_str(), bitLength(g),
      prime == 1 ? "prime" : prime == 0 ? "composite: a product of factors, not split" : "too large to test for primality here",
      divides == 1 ? ", divides 2^p-1" : ", not checked against 2^p-1");
  return {f};
}

string mprimeSaveName(u64 p) {
  char buf[48];
  if (p < 80000000) {
    snprintf(buf, sizeof(buf), "p%07" PRIu64, p % 10000000);
    if (p >= 10000000) { buf[1] = char('A' + (p / 1000000) - 10); }                           // buf[1] ranges from A-Y
    if (p >= 35000000) { char const c = buf[1]; buf[1] = buf[2]; buf[2] = char(c - 25); }     // buf[2] ranges from A-Z
    if (p >= 61000000) { char const c = buf[2]; buf[2] = buf[3]; buf[3] = char(c - 25); }     // buf[3] ranges from B-T
  } else {
    snprintf(buf, sizeof(buf), "p%" PRIu64, p);
  }
  buf[0] = 'm';                                                                               // a P-1 savefile
  return buf;
}

namespace {

// The bytes of a Prime95 save file (little-endian) and its running checksum, as write_uint32 / write_uint64 / write_giant sum them.
class SaveBytes {
  vector<char> bytes;
  u32 sum{};

  void raw(const void* p, size_t n) { bytes.insert(bytes.end(), static_cast<const char*>(p), static_cast<const char*>(p) + n); }

public:
  void headerU32(u32 x)       { raw(&x, 4); }       // header fields are not part of the checksum
  void headerDouble(double x) { raw(&x, 8); }
  void headerBytes(const void* p, size_t n) { raw(p, n); }

  void u32v(u32 x) { raw(&x, 4); sum += x; }
  void u64v(u64 x) { raw(&x, 8); sum += u32((x >> 32) + x); }

  // write_giant: the word count (summed by write_long, and again explicitly), then the words, each summed
  void giant(const vector<u32>& g) {
    u32 const len = u32(g.size());
    u32v(len);
    raw(g.data(), g.size() * 4);
    sum += len;
    for (u32 w : g) { sum += w; }
  }

  static constexpr size_t CHECKSUM_OFFSET = 48;
  void finish() { std::memcpy(bytes.data() + CHECKSUM_OFFSET, &sum, 4); }
  const vector<char>& data() const { return bytes; }
};

}  // namespace

void writeMprimeStage1(const fs::path& dir, u64 p, u64 B1, const vector<u32>& x) {
  constexpr u32 MAGIC = 0x317a394b;            // PM1_MAGICNUM
  constexpr u32 VERSION = 8;                   // PM1_VERSION of Prime95 30.10 to 31.06
  constexpr u32 STATE_DONE = 5;                // PM1_STATE_DONE

  vector<u32> g = x;
  trim(g);
  if (g.empty()) { throw "mprime savefile: the stage 1 residue is zero"; }

  SaveBytes f;
  // write_header: magic, version, K, B, N, C, 10 stage characters and 2 pad bytes, percent complete, checksum slot
  f.headerU32(MAGIC);
  f.headerU32(VERSION);
  f.headerDouble(1.0);                         // K
  f.headerU32(2);                              // B
  f.headerU32(u32(p));                         // N
  f.headerU32(u32(i32(-1)));                   // C
  char stage[12] = "S5";
  f.headerBytes(stage, 12);
  f.headerDouble(1.0);                         // percent complete
  f.headerU32(0);                              // checksum, filled in by finish()

  f.u32v(STATE_DONE);
  f.u64v(B1);                                  // B_done
  f.u64v(B1);                                  // C_done:  stage 2 has not started
  f.u32v(1);                                   // have_x
  f.giant(g);
  f.finish();

  fs::path const path = dir / mprimeSaveName(p);
  fs::path const tmp = fs::path(path.string() + ".new");
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out.write(f.data().data(), std::streamsize(f.data().size()));
    out.flush();
    if (!out) { throw "mprime savefile: can't write " + tmp.string(); }
  }
  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) { throw "mprime savefile: can't rename to " + path.string() + ": " + ec.message(); }
}

string mprimePminus1Line(const string& AID, u64 p, u64 B1, u64 B2) {
  string line = "Pminus1=";
  if (!AID.empty() && AID != "N/A") { line += AID + ','; }
  line += "1,2," + to_string(p) + ",-1," + to_string(B1) + ',' + to_string(B2) + '\n';
  return line;
}

void appendMprimeWork(const fs::path& dir, const string& line) {
  File::append(dir / "worktodo.add", line);
}

string mlucasSaveName(u64 p) { return "p" + to_string(p); }

string mlucasStaleFile(const fs::path& dir, u64 p) {
  string const base = mlucasSaveName(p);
  for (const string& name : {base, "q" + to_string(p), base + ".s2", base + ".stat"}) {
    std::error_code ec;
    if (fs::exists(dir / name, ec)) { return name; }
  }
  return {};
}

namespace {

// words (little-endian 32-bit) mod 2^k - 1, for 32 < k < 64:  as 2^k = 1, multiplying by 2^32 rotates the k bits.  The result is
// in [0, 2^k - 2], as Mlucas's mi64_div_by_scalar64 gives it.
u64 modMersenne(const vector<u32>& words, u32 k) {
  u64 const m = (u64(1) << k) - 1;
  u64 r = 0;
  for (size_t i = words.size(); i-- > 0;) {
    r = (((r & ((u64(1) << (k - 32)) - 1)) << 32) | (r >> (k - 32))) + words[i];
    while (r >= m) { r -= m; }
  }
  return r;
}

}  // namespace

namespace {

// Writes bytes to path through a ".new" file and a rename, so that a reader never sees half a file
void writeFileAtomic(const fs::path& path, const vector<char>& bytes, const char* what) {
  fs::path const tmp = fs::path(path.string() + ".new");
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
    out.flush();
    if (!out) { throw string(what) + ": can't write " + tmp.string(); }
  }
  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) { throw string(what) + ": can't rename to " + path.string() + ": " + ec.message(); }
}

void putLE(vector<char>& f, u64 v, u32 nBytes) {
  for (u32 i = 0; i < nBytes; ++i) { f.push_back(char(v >> (8 * i))); }
}

}  // namespace

void writeMlucasStage1(const fs::path& dir, u64 p, u64 B1, const vector<u32>& E, const vector<u32>& x) {
  constexpr u8 TEST_TYPE_PM1 = 3;
  constexpr u8 MODULUS_TYPE_MERSENNE = 1;

  if (bitLength(x) == 0 || isOne(x)) { throw "Mlucas savefile: the stage 1 residue is 0 or 1"; }
  if (bitLength(x) > p) { throw "Mlucas savefile: the stage 1 residue has more than p bits"; }
  if (B1 < MLUCAS_MIN_B1 || B1 > MLUCAS_MAX_B1) { throw "Mlucas savefile: B1 out of Mlucas's range"; }
  // The left-to-right steps of the powering:  the bits of E below its leading one (Mlucas's PM1_S1_PROD_BITS)
  u64 const nBits = bitLength(E) - 1;
  if (nBits < 2 || nBits > 0xffffffffu) { throw "Mlucas savefile: stage 1 exponent out of range"; }

  // p<p>.s1_prod (pm1.c read_pm1_s1_prod):  Mlucas reads its stage 1 product from this file when its B1 matches, and takes the
  // iteration count of stage 1 from it.  Mlucas's own product is not ours (its prime-power loop runs a few primes past B1, and the
  // primes of released versions up to 21.0.2 include base-2 pseudoprimes such as 561), so the savefile's iteration count would not
  // match it; with this file Mlucas works with our E.  Test type, modulus type, B1 (4 bytes), nBits (4 bytes), E without its
  // leading bit and bit-reversed (bit j is bit nBits - 1 - j of E) in (nBits + 7) / 8 bytes, then the sum of its 64-bit limbs.
  {
    vector<char> f;
    putLE(f, TEST_TYPE_PM1, 1);
    putLE(f, MODULUS_TYPE_MERSENNE, 1);
    putLE(f, B1, 4);
    putLE(f, nBits, 4);
    u64 const nBytes = (nBits + 7) / 8;
    vector<u64> limbs((nBytes + 7) / 8);
    for (u64 j = 0; j < nBits; ++j) {
      if (testBit(E, nBits - 1 - j)) { limbs[j / 64] |= u64(1) << (j % 64); }
    }
    u64 sum = 0;
    for (u64 limb : limbs) { sum += limb; }
    for (u64 i = 0; i < nBytes; ++i) { f.push_back(char(limbs[i / 8] >> (8 * (i % 8)))); }
    putLE(f, sum, 8);
    writeFileAtomic(dir / (mlucasSaveName(p) + ".s1_prod"), f, "Mlucas stage 1 product file");
  }

  // p<p> (Mlucas.c read_ppm1_savefiles), the savefile of a finished stage 1:  nsquares = PM1_S1_PROD_BITS makes Mlucas take
  // stage 1 as done ("already done -- proceeding to stage 2"); a smaller one would make it go on with stage 1.
  vector<char> f;
  putLE(f, TEST_TYPE_PM1, 1);
  putLE(f, MODULUS_TYPE_MERSENNE, 1);
  putLE(f, nBits, 8);                // nsquares
  u64 const nBytes = (p + 7) / 8;
  for (u64 i = 0; i < nBytes; ++i) { f.push_back(char(i / 4 < x.size() ? x[i / 4] >> (8 * (i % 4)) : 0)); }
  putLE(f, (x.size() > 1 ? u64(x[1]) << 32 : 0) | x[0], 8);    // Res64
  putLE(f, modMersenne(x, 35), 5);   // Res35m1
  putLE(f, modMersenne(x, 36), 5);   // Res36m1
  putLE(f, 0, 3);                    // FFT length in K:  0 lets Mlucas use its default
  putLE(f, 0, 8);                    // residue shift:  Mlucas runs P-1 unshifted
  putLE(f, 0, 4);                    // roundoff error count
  putLE(f, 0, 4);                    // Gerbicz error count (Mlucas's P-1 stage 1 has no Gerbicz check)
  writeFileAtomic(dir / mlucasSaveName(p), f, "Mlucas savefile");
}

void appendMlucasWork(const fs::path& dir, const string& line) {
  fs::path const path = dir / "worktodo.txt";
  // A hand-edited worktodo.txt may lack its final newline:  the line must not be glued to the last one
  bool newline = false;
  {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (in && in.tellg() > 0) {
      in.seekg(-1, std::ios::end);
      newline = in.get() != '\n';
    }
  }
  File::append(path, (newline ? "\n" : "") + line);
}

// ---- Stage 2 plan ----

const vector<u32>& stage2Ds() {
  // Multiples of 30, 210 and 2310 (the most primes per D, as D / phi(D) is the density of the primes in the classes coprime to D), and
  // 330, 462:  small D for a small table (phi(30) / 2 = 4 entries), large D for few k steps
  static const vector<u32> Ds{30, 60, 90, 120, 150, 180, 210, 330, 420, 462, 630, 660, 840, 990, 1050, 1260, 1470, 1680, 1890, 2310,
                              2520, 3150, 4620, 6930, 9240};
  return Ds;
}

static u32 gcd32(u32 a, u32 b) {
  while (b) { u32 const t = a % b; a = b; b = t; }
  return a;
}

bool stage2DFits(u32 D, u64 B1) {
  u32 d = D;
  for (u32 q = 2; q <= d; ++q) {
    if (d % q == 0) {
      if (q > B1) { return false; }
      while (d % q == 0) { d /= q; }
    }
  }
  return true;
}

// The residues in [1, D) coprime to D, increasing (kept:  the bounds model asks for the same few D many times, on several threads).  Each
// thread keeps the last D it asked for, which it then reads without the lock (the cache's entries are never moved or removed).
static const vector<u32>& coprimeResidues(u32 D) {
  thread_local u32 lastD = 0;
  thread_local const vector<u32>* last = nullptr;
  if (last && D == lastD) { return *last; }
  static std::mutex mutex;
  static std::map<u32, vector<u32>> cache;
  std::lock_guard lock{mutex};
  auto it = cache.find(D);
  if (it == cache.end()) {
    vector<u32> rs;
    for (u32 r = 1; r < D; ++r) { if (gcd32(r, D) == 1) { rs.push_back(r); } }
    it = cache.emplace(D, std::move(rs)).first;
  }
  lastD = D;
  last = &it->second;
  return *last;
}

u32 stage2TableSize(u32 D, u32 M) {
  const vector<u32>& rs = coprimeResidues(D);
  return u32((M / D) * rs.size() + (std::lower_bound(rs.begin(), rs.end(), M % D) - rs.begin()));
}

u32 stage2MaxM(u32 D, u64 n) {
  const vector<u32>& rs = coprimeResidues(D);
  if (n < rs.size() / 2) { return 0; }
  // e = the n-th element of S (1-based); M = e + 1 holds exactly the first n, and so does every M up to the next element:  e + 1 is the
  // canonical one (at least D/2, which holds the phi(D) / 2 elements below D/2)
  u64 const e = (n - 1) / rs.size() * D + rs[(n - 1) % rs.size()];
  return u32(std::min<u64>(std::max<u64>(e + 1, D / 2), u64(1) << 31));
}

namespace {

// Pending primes of one class pair:  all of one class c (the invariant of the sweep), oldest first, each prime q as its quotient
// a = q / 2D (q = 2D a + c)
struct Pending {
  vector<u32> a;
  u32 head = 0;
  u32 c = 0;                // the class of the pending primes, when there are any
  bool empty() const { return head == a.size(); }
  u32 front() const { return a[head]; }
  void pop() { if (++head == a.size()) { a.clear(); head = 0; } }
  void push(u32 x) { a.push_back(x); }
};

}

void planWindow(const Stage2Plan& plan, u64 w, Stage2Window& out) {
  u64 const D = plan.D, M = plan.M, twoD = 2 * D;
  u32 const D32 = plan.D, twoD32 = 2 * plan.D;
  out.w = w;
  out.kLo = plan.kBegin + w * plan.kWindow;
  out.kHi = std::min(plan.kEnd, out.kLo + plan.kWindow);
  out.nPrimes = out.nPairs = out.nCross = out.nZero = 0;
  u64 const nK = out.kHi - out.kLo;

  // The primes q with round(q / D) in [kLo, kHi):  q in [kLo D - D/2, kHi D - D/2).  The two primes of a pair are in one window, so
  // is their midpoint kD:  every item of the window has its k in [kLo, kHi).
  u64 const lo = std::max(plan.B1 + 1, out.kLo * D >= D / 2 ? out.kLo * D - D / 2 : 0);
  u64 const hi = std::min(plan.B2, out.kHi * D - D / 2 - 1);

  vector<u64> items;      // (k - kLo) << 32 | table index
  vector<Pending> pending(D);
  // A single q = 2D a + c:  k = round(q / D) = 2a + round(c / D) with c < 2D, and n = |q - kD| = |c - (k - 2a) D|
  auto const single = [&](u64 a, u32 c) {
    u32 const t = c + D32 / 2;
    u32 const j = u32(t >= D32) + u32(t >= twoD32);
    u64 const k = 2 * a + j;
    u32 const n = c > j * D32 ? c - j * D32 : j * D32 - c;
    assert(k == (twoD * a + c + D / 2) / D && n < D / 2 && n < M && plan.indexOf[(n - 1) / 2] != u32(-1) && k >= out.kLo && k < out.kHi);
    out.nZero += k == 0;
    items.push_back(((k - out.kLo) << 32) | plan.indexOf[(n - 1) / 2]);
  };
  // The primes come in increasing order:  q = 2D a + c is kept up to date from the previous prime, without a division
  u64 a = 0, prev = 0;
  u32 c = 0;
  forEachPrime(lo, hi, [&](u64 q) {
    ++out.nPrimes;
    if (!prev) {
      a = q / twoD;
      c = u32(q % twoD);
    } else {
      c += u32(q - prev);
      while (c >= twoD32) { c -= twoD32; ++a; }
    }
    prev = q;
    assert(q == twoD * a + c);
    Pending& p = pending[std::min(c, twoD32 - c)];
    while (!p.empty() && twoD * p.front() + p.c + 2 * M <= q) {      // out of reach of q and of every later prime:  a single
      single(p.front(), p.c);
      p.pop();
    }
    if (!p.empty() && p.c != c) {
      // q2 = 2D a2 + (2D - c), the other class of the pair:  q + q2 = 2D (a + a2 + 1)
      u64 const a2 = p.front();
      p.pop();
      u64 const q2 = twoD * a2 + (twoD32 - c);
      u64 const k = a + a2 + 1;
      u64 const n = (q - q2) / 2;
      assert(k == (q + q2) / twoD && (q + q2) % twoD == 0 && n < M && plan.indexOf[(n - 1) / 2] != u32(-1) && k >= out.kLo && k < out.kHi);
      ++out.nPairs;
      out.nCross += n > D / 2;
      items.push_back(((k - out.kLo) << 32) | plan.indexOf[(n - 1) / 2]);
    } else {
      if (p.empty()) { p.c = c; }
      p.push(u32(a));
    }
  });
  for (Pending& p : pending) {
    for (; !p.empty(); p.pop()) { single(p.front(), p.c); }
  }

  // By k (counting sort; within a k, in the order found)
  out.start.assign(nK + 1, 0);
  for (u64 it : items) { ++out.start[(it >> 32) + 1]; }
  for (u64 i = 0; i < nK; ++i) { out.start[i + 1] += out.start[i]; }
  out.idx.resize(items.size());
  vector<u32> pos(out.start.begin(), out.start.end() - 1);
  for (u64 it : items) { out.idx[pos[it >> 32]++] = u32(it); }
}

Stage2Plan planStage2(u64 B1, u64 B2, u32 D, u32 M, u64 kWindow) {
  assert(D % 2 == 0 && stage2DFits(D, B1) && B1 < B2 && B2 <= (u64(1) << 32) - 8192 && M >= D / 2);

  Stage2Plan plan;
  plan.B1 = B1;
  plan.B2 = B2;
  plan.D = D;
  plan.M = M;
  plan.indexOf.assign((M + 1) / 2, u32(-1));
  for (u32 n = 1; n < M; n += 2) {
    if (gcd32(n % D, D) == 1) {
      plan.indexOf[(n - 1) / 2] = u32(plan.ns.size());
      plan.ns.push_back(n);
    }
  }

  // k = round(q / D) of the primes q in (B1, B2]:  the singles' k; a pair's k is its midpoint / D, between its primes'
  plan.kBegin = (B1 + 1 + D / 2) / D;
  plan.kEnd = (B2 + D / 2) / D + 1;
  plan.kWindow = kWindow ? kWindow : std::max<u64>(((u64(1) << 22) + D - 1) / D, 512 * ((2 * u64(M) + D - 1) / D));
  u64 const nWindows = (plan.kEnd - plan.kBegin + plan.kWindow - 1) / plan.kWindow;

  // The windows are independent of each other:  counted on up to PLAN_THREADS threads (this one too), each taking the next window not
  // yet taken, then summed in window order.  The plan is only read meanwhile.
  struct Counts { u64 needed, primes, pairs, cross, zero; };
  vector<Counts> counts(nWindows);
  std::atomic<u64> nextW{0};
  std::exception_ptr error;
  std::mutex errorMutex;
  auto const work = [&] {
    try {
      Stage2Window win;
      for (u64 w; (w = nextW++) < nWindows; ) {
        planWindow(plan, w, win);
        counts[w] = {win.idx.size(), win.nPrimes, win.nPairs, win.nCross, win.nZero};
      }
    } catch (...) {
      std::scoped_lock const lock{errorMutex};
      if (!error) { error = std::current_exception(); }
      nextW = nWindows;
    }
  };
  constexpr u32 PLAN_THREADS = 8;
  u32 const nThreads = u32(std::min<u64>({nWindows, std::max(1u, std::thread::hardware_concurrency()), PLAN_THREADS}));
  {
    vector<std::jthread> helpers;
    for (u32 i = 1; i < nThreads; ++i) { helpers.emplace_back(work); }
    work();
  }   // the helpers join here
  if (error) { std::rethrow_exception(error); }

  plan.windowNeeded.reserve(nWindows);
  for (const Counts& n : counts) {
    plan.windowNeeded.push_back(u32(n.needed));
    plan.nPrimes += n.primes;
    plan.nPairs += n.pairs;
    plan.nNeeded += n.needed;
    plan.nCross += n.cross;
    plan.nZero += n.zero;
  }
  assert(plan.nNeeded + plan.nPairs == plan.nPrimes);
  return plan;
}

}  // namespace pm1
