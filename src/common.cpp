// GpuOwl Mersenne primality tester; Copyright (C) 2017-2018 Mihai Preda.

#include "common.h"

#include <cstdio>
#include <sstream>
#include <iomanip>

string hex(u64 x) {
  ostringstream out{};
  out << setbase(16) << setfill('0') << setw(16) << x;
  return out.str();
}

std::string rstripNewline(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) { s.pop_back(); }
  return s;
}

namespace {

// Standard CRC-32 (reflected polynomial 0xEDB88320), eight bytes per step ("slicing by 8").
// t[0][b] is the CRC of byte b; t[k][b] is the CRC of byte b followed by k zero bytes.
struct CrcTable { u32 t[8][256]; };

constexpr CrcTable makeCrcTable() {
  CrcTable tab{};
  for (u32 b = 0; b < 256; ++b) {
    u32 c = b;
    for (int i = 0; i < 8; ++i) { c = (c & 1) ? (c >> 1) ^ 0xEDB88320 : (c >> 1); }
    tab.t[0][b] = c;
  }
  for (int k = 1; k < 8; ++k) {
    for (u32 b = 0; b < 256; ++b) {
      u32 c = tab.t[k - 1][b];
      tab.t[k][b] = tab.t[0][c & 0xff] ^ (c >> 8);
    }
  }
  return tab;
}

constexpr CrcTable crcTable = makeCrcTable();

// Words are assembled from bytes, so the result does not depend on the host's endianness.
constexpr u32 crc32Bytes(const unsigned char *p, size_t size) {
  const auto &t = crcTable.t;
  u32 crc = ~0u;
  for (; size >= 8; p += 8, size -= 8) {
    u32 a = crc ^ (u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24));
    u32 b = u32(p[4]) | (u32(p[5]) << 8) | (u32(p[6]) << 16) | (u32(p[7]) << 24);
    crc = t[7][a & 0xff] ^ t[6][(a >> 8) & 0xff] ^ t[5][(a >> 16) & 0xff] ^ t[4][a >> 24]
        ^ t[3][b & 0xff] ^ t[2][(b >> 8) & 0xff] ^ t[1][(b >> 16) & 0xff] ^ t[0][b >> 24];
  }
  for (; size > 0; ++p, --size) { crc = t[0][(crc ^ *p) & 0xff] ^ (crc >> 8); }
  return ~crc;
}

constexpr unsigned char crcCheck[] = "123456789";
static_assert(crc32Bytes(crcCheck, 9) == 0xCBF43926, "CRC-32 check value");

} // namespace

u32 crc32(const void *data, size_t size) {
  return crc32Bytes(static_cast<const unsigned char *>(data), size);
}

string formatBound(u32 b) {
  if (b >= 1'000'000 && b % 1'000'000 == 0) {
    return to_string(b / 1'000'000) + 'M';
  } if (b >= 500'000 && b % 100'000 == 0) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.1fM", float(b) / 1'000'000);
    return buf;
  } 
    return to_string(b);
 
}
