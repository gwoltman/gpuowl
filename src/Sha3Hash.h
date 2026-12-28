// Copyright Mihai Preda

#pragma once

#include "sha3.h"

#include <array>
#include <bit>
#include <cstring>

class Sha3Hash {
  SHA3Context context;
  static const constexpr int SIZE_BITS = 256;

  void clear() { SHA3Init(&context, SIZE_BITS); }
  
public:
  Sha3Hash() { clear(); }

  void update(const void* data, u32 size) { SHA3Update(&context, reinterpret_cast<const unsigned char*>(data), size); }
  
  array<u64, 4> finish() && {
    static_assert(std::endian::native == std::endian::little);
    array<u64, 4> result{};
    std::memcpy(result.data(), SHA3Final(&context), sizeof(result));
    return result;
  }
};

#include "Hash.h"
using SHA3 = Hash<Sha3Hash>;
