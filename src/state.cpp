// Copyright 2017 Mihai Preda.

#include "state.h"
#include <cassert>
#include <concepts>
#include <span>

static i64 lowBits(i64 u, int bits) { return (u << (64 - bits)) >> (64 - bits); }

namespace {

// bitlen(N, E, p) for p = 0, 1, 2, ... in turn.  extra(p) = step * p % N is kept as a running sum, so there is no 64-bit division per word.
class BitLens {
  u32 const N, step, small;
  u32 extra = 0;

public:
  BitLens(u32 N, u64 E) : N{N}, step{::step(N, E)}, small{u32(E / N)} {}

  u32 next() {
    u32 const sum = extra + step;       // below 2 N
    bool const big = sum < N;
    extra = big ? sum : sum - N;
    return small + big;
  }
};

// Holds up to 31 bits left over plus one word:  64 bits do for words of up to 32 bits, the bigger words of some NTT types need 128
template<typename T> concept BitAccumulator = std::same_as<T, u64> || std::same_as<T, u128>;

template<BitAccumulator Acc>
void compactInto(std::span<const Word> data, u64 E, std::span<u32> out) {
  BitLens lens{u32(data.size()), E};
  Acc acc = 0;
  u32 have = 0;            // bits in acc, below 32 between words
  size_t pos = 0;
  i64 carry = 0;

  for (Word const word : data) {
    u32 const len = lens.next();
    // Be careful adding in the carry -- it could overflow a 32-bit word.  Convert value into desired unsigned range.
    i64 const v = i64(word) + carry;
    carry = v >> len;
    acc += Acc(u64(v) & ((u64(1) << len) - 1)) << have;
    have += len;
    if constexpr (std::same_as<Acc, u64>) {
      // At most one word is complete.  Whether it is, is a coin toss for the branch predictor, so store always and advance if it is.
      out[pos] = u32(acc);
      u32 const full = have >> 5;
      pos += full;
      acc >>= 32 * full;
      have &= 31;
    } else {
      for (; have >= 32; have -= 32) {
        out[pos++] = u32(u64(acc));
        acc >>= 32;
      }
    }
  }

  assert(have && pos + 1 == out.size());
  out[pos] = u32(u64(acc));

  for (size_t p = 0; carry; ++p) {       // 2^E == 1:  what leaves the top word comes back at word 0
    i64 const v = i64(out[p]) + carry;
    out[p] = u32(v);
    carry = v >> 32;
  }
}

// PACKED:  two 32-bit words in each element of out, as the GPU has them, the even one in the low half
template<BitAccumulator Acc, bool PACKED>
void expandInto(std::span<const u32> in, u32 N, u64 E, std::span<Word> out) {
  assert(out.size() == (PACKED ? N / 2 : N));
  BitLens lens{N, E};
  Acc bits = 0;
  u32 size = 0;
  auto it = in.begin();
  u32 p = 0;

  auto const popSigned = [&](u32 len) {
    assert(size >= len);
    i64 const b = lowBits(i64(u64(bits)), len);
    size -= len;
    bits >>= len;
    bits += Acc(u64(b < 0));       // carry fixup
    return Word(b);
  };

  auto const put = [&](Word w) {
    if constexpr (!PACKED) {
      out[p] = w;
    } else if (p % 2) {
      out[p / 2] |= Word(u64(w) << 32);
    } else {
      out[p / 2] = u32(w);
    }
  };

  if constexpr (std::same_as<Acc, u64>) {
    // A word needs at most one refill.  Without a branch on it (see compactInto), as long as there is a next input word to read.
    for (; p < N && it != in.end(); ++p) {
      u32 const len = lens.next();
      u32 const refill = size < len;
      bits += (u64(*it) & (0 - u64(refill))) << size;
      size += 32 * refill;
      it += refill;
      put(popSigned(len));
    }
  }
  for (; p < N; ++p) {
    u32 const len = lens.next();
    for (; size < len; size += 32) {
      assert(it != in.end());
      bits += Acc(u64(*it++)) << size;
    }
    put(popSigned(len));
  }

  assert(it == in.end());
  assert(size == 32 - E % 32);
  assert(bits == 0 || bits == 1);
  // carry wrap-around
  if constexpr (PACKED) {
    out[0] = Word((u64(out[0]) & ~u64(0xffffffff)) | u32(u32(out[0]) + u32(u64(bits))));
  } else {
    out[0] += u32(u64(bits));
  }
}

} // namespace

std::vector<u32> compactBits(const vector<Word> &dataVect, u64 E) {
  if (dataVect.empty()) { return {}; } // Indicating all zero

  std::vector<u32> out((E - 1) / 32 + 1);
  if (E / dataVect.size() < 32) { compactInto<u64>(dataVect, E, out); } else { compactInto<u128>(dataVect, E, out); }
  return out;
}

// The tie bit of word j:  bit 0 of the lowbias32 hash of the word index (zmLb in carryutil.cl, which must agree)
static u32 zmLb(u32 j) { j ^= j >> 16; j *= 0x7feb352du; j ^= j >> 15; j *= 0x846ca68bu; j ^= j >> 16; return j & 1; }

void zeroMeanWords(vector<Word>& words, u64 E) {
  u32 const N = u32(words.size());
  for (int pass = 0; pass < 8; ++pass) {
    i64 carry = 0;
    BitLens lens{N, E};
    for (u32 p = 0; p < N; ++p) {
      u32 const len = lens.next();
      i64 const radix = i64(1) << len, lo = zmLb(p) ? 1 - radix / 2 : -radix / 2;
      i64 v = i64(words[p]) + carry;
      carry = 0;
      if (v < lo) { v += radix; carry = -1; }
      else if (v >= lo + radix) { v -= radix; carry = 1; }
      words[p] = (Word) v;
    }
    if (!carry) { return; }
    words[0] += (Word) carry;     // 2^E == 1: what leaves the top word comes back at word 0
  }
}

vector<Word> expandBits(const vector<u32> &compactBits, u32 N, u64 E) {
  assert(E % 32 != 0);

  std::vector<Word> out(N);
  if (E / N < 32) { expandInto<u64, false>(compactBits, N, E, out); } else { expandInto<u128, false>(compactBits, N, E, out); }
  return out;
}

vector<Word> expandBitsPacked(const vector<u32> &compactBits, u32 N, u64 E) {
  assert(E % 32 != 0 && N % 2 == 0 && E / N < 32);

  std::vector<Word> out(N / 2);
  expandInto<u64, true>(compactBits, N, E, out);
  return out;
}
