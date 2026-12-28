#include "metal_preprocess.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <poll.h>
#include <ranges>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

extern "C" char** environ;

namespace fs = std::filesystem;

// Pre-include header fed to `clang -E` to map OpenCL C tokens before macro expansion
static const char* OPENCL_PRE_H = R"pre(
#define METAL_BACKEND 1
#define OVERLOAD
#define __global device
#define global device
#define __local threadgroup
#define local threadgroup
#define __constant constant
#define restrict __restrict
#define __restrict__ __restrict
#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2
#define memory_order_relaxed 0
#define memory_order_acquire 1
#define memory_order_release 2
#define memory_scope_device 0

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#ifndef M_SQRT2
#define M_SQRT2 1.41421356237309504880f
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440f
#endif
#ifndef M_SQRT1_2_F
#define M_SQRT1_2_F 0.70710678118654752440f
#endif

#define get_local_id(d)            ((uint)((d) == 0 ? _mtl_wi.lid : _mtl_wi.lid1))
#define get_group_id(d)            ((uint)((d) == 0 ? _mtl_wi.gid0 : _mtl_wi.gid1))
#define get_local_size(d)          ((uint)((d) == 0 ? _mtl_wi.lsz0 : _mtl_wi.lsz1))
#define get_enqueued_local_size(d) get_local_size(d)
#define get_global_id(d)           ((uint)((d) == 0 ? _mtl_wi.ggid0 : _mtl_wi.ggid1))
#define get_global_size(d)         ((uint)((d) == 0 ? _mtl_wi.gsz0 : _mtl_wi.gsz1))
#define get_num_groups(d)          ((uint)((d) == 0 ? _mtl_wi.numg0 : _mtl_wi.numg1))

#define barrier(flags)             ocl_barrier(flags)
#define mem_fence(flags)           ocl_mem_fence(flags)
#define read_mem_fence(flags)      ocl_mem_fence(flags)
#define write_mem_fence(flags)     ocl_mem_fence(flags)
#define atomic_work_item_fence(flags, order, scope) ocl_atomic_fence(flags)

#define atomic_store(p, v)                        ocl_atomic_store(p, v)
#define atomic_store_explicit(p, v, order, scope) ocl_atomic_store(p, v)
#define atomic_load_explicit(p, order, scope)     ocl_atomic_load(p)
#define atomic_add(p, v)                          ocl_atomic_add(p, v)
#define atomic_max(p, v)                          ocl_atomic_max(p, v)
#define atomic_cmpxchg(p, cmp, val)               ocl_atomic_cmpxchg(p, cmp, val)
)pre";

// Real MSL runtime header prepended to the final Metal translation unit
static const char* OPENCL_COMPAT_METAL_H = R"msl(
#include <metal_stdlib>
using namespace metal;

inline void ocl_barrier(int flags) {
  if (flags & 2) {
    threadgroup_barrier(mem_flags::mem_device);
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// atomic_thread_fence and thread_scope need MSL 3.2 (macOS 15) on Apple silicon.  The host compiles a probe kernel
// once per device (metalHasDeviceFence in clwrap_metal.mm) and defines PRPLL_DEVICE_FENCE=1 only where it builds.
// Without it the fences are empty:  on Metal only carryFused's cross-threadgroup hand-off needs them (the base.cl
// mem_fence calls are compiled for AMD and nVidia only), and the host then uses long carry instead of carryFused.
inline void ocl_mem_fence(int flags) {
#if PRPLL_DEVICE_FENCE
  if (flags & 2) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  } else if (flags & 1) {
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
  }
#else
  (void)flags;
#endif
}

inline void ocl_atomic_fence(int) {
#if PRPLL_DEVICE_FENCE
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
}

inline void ocl_atomic_store(device atomic_uint* p, uint v) {
  atomic_store_explicit(p, v, memory_order_relaxed);
}
inline void ocl_atomic_store(device uint* p, uint v) {
  atomic_store_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline void ocl_atomic_store(device int* p, int v) {
  atomic_store_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

inline uint ocl_atomic_load(const device atomic_uint* p) {
  return atomic_load_explicit(p, memory_order_relaxed);
}
inline uint ocl_atomic_load(const device uint* p) {
  return atomic_load_explicit(reinterpret_cast<const device atomic_uint*>(p), memory_order_relaxed);
}

inline uint ocl_atomic_add(device uint* p, uint v) {
  return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline int ocl_atomic_add(device int* p, int v) {
  return atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

inline uint ocl_atomic_max(device uint* p, uint v) {
  return atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline int ocl_atomic_max(device int* p, int v) {
  return atomic_fetch_max_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

// MSL has only the weak form, which may fail although *p == cmp.  Returning cmp then would tell the caller that val was stored
// (fftbase.cl takes a lock with this), so try again.
inline int ocl_atomic_cmpxchg(threadgroup int* p, int cmp, int val) {
  int seen;
  do {
    seen = cmp;
    if (atomic_compare_exchange_weak_explicit(
            reinterpret_cast<threadgroup atomic_int*>(p), &seen, val, memory_order_relaxed, memory_order_relaxed)) { return cmp; }
  } while (seen == cmp);
  return seen;
}

inline uint  mul_hi(uint a, uint b)   { return mulhi(a, b); }
inline int   mul_hi(int a, int b)     { return mulhi(a, b); }
inline ulong mul_hi(ulong a, ulong b) { return mulhi(a, b); }
inline long  mul_hi(long a, long b)   { return mulhi(a, b); }
inline uint  mad_hi(uint a, uint b, uint c) { return mulhi(a, b) + c; }

template <typename Src> inline uint2  as_uint2(Src v)  { return as_type<uint2>(v); }
template <typename Src> inline int2   as_int2(Src v)   { return as_type<int2>(v); }
template <typename Src> inline int4   as_int4(Src v)   { return as_type<int4>(v); }
template <typename Src> inline ulong  as_ulong(Src v)  { return as_type<ulong>(v); }
template <typename Src> inline long   as_long(Src v)   { return as_type<long>(v); }
template <typename Src> inline ulong2 as_ulong2(Src v) { return as_type<ulong2>(v); }
template <typename Src> inline float  as_float(Src v)  { return as_type<float>(v); }
template <typename Src> inline int    as_int(Src v)    { return as_type<int>(v); }
template <typename Src> inline uint   as_uint(Src v)   { return as_type<uint>(v); }
)msl";

// Increase this when a change to the code below changes the MSL it produces: cached kernels of another version are not used.
// The two headers above need no increase, their text is part of the id.
static constexpr int TRANSLATOR_VERSION = 3;

static uint64_t fnv1a64(std::string_view s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

std::string metalTranslatorId() {
  return std::to_string(TRANSLATOR_VERSION) + '-' + std::to_string(fnv1a64(OPENCL_PRE_H)) + '-' + std::to_string(fnv1a64(OPENCL_COMPAT_METAL_H));
}

static void replaceAll(std::string& s, std::string_view from, std::string_view to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

// Pre-clean raw .cl text before clang -E
static std::string preCleanOpenCL(const std::string& src) {
  std::istringstream in(src);
  std::ostringstream out;
  std::string line;
  while (std::getline(in, line)) {
    size_t first = line.find_first_not_of(" \t");
    if (first != std::string::npos) {
      std::string_view trimmed(line.data() + first, line.size() - first);
      if (trimmed.starts_with("#pragma OPENCL") || trimmed.starts_with("#pragma clang diagnostic")) {
        out << "\n";
        continue;
      }
      if (trimmed.starts_with("#define OVERLOAD ")) {
        out << "#define OVERLOAD\n";
        continue;
      }
      if (trimmed.starts_with("#define KERNEL(x)")) {
        out << "#define KERNEL(x) __MTL_KERNEL__(x) void\n";
        continue;
      }
      if (trimmed.starts_with("#define assert(")) {
        out << "#define assert(condition)\n";
        continue;
      }
      if (trimmed.starts_with("kernel void ")) {
        out << "__MTL_KERNEL__(64) void " << trimmed.substr(12) << "\n";
        continue;
      }
      if (trimmed.starts_with("kernel __attribute__")) {
        size_t vpos = line.find("void ");
        if (vpos != std::string::npos) {
          std::string wgExpr = "64";
          size_t rpos = line.find("reqd_work_group_size");
          if (rpos != std::string::npos && rpos < vpos) {
            size_t openP = line.find('(', rpos + 20);
            if (openP != std::string::npos && openP < vpos) {
              int depth = 1;
              size_t p = openP + 1;
              while (p < vpos && depth > 0) {
                if (line[p] == '(') ++depth;
                else if (line[p] == ')') --depth;
                ++p;
              }
              if (depth == 0) {
                std::string_view args(line.data() + openP + 1, (p - 1) - (openP + 1));
                std::string prod;
                int ad = 0;
                size_t seg = 0;
                auto appendDim = [&](std::string_view d) {
                  size_t a = 0, b = d.size();
                  while (a < b && std::isspace((unsigned char)d[a])) ++a;
                  while (b > a && std::isspace((unsigned char)d[b - 1])) --b;
                  if (a < b) {
                    if (!prod.empty()) prod += " * ";
                    prod += "(";
                    prod.append(d.substr(a, b - a));
                    prod += ")";
                  }
                };
                for (size_t k = 0; k < args.size(); ++k) {
                  if (args[k] == '(') ++ad;
                  else if (args[k] == ')') --ad;
                  else if (args[k] == ',' && ad == 0) {
                    appendDim(args.substr(seg, k - seg));
                    seg = k + 1;
                  }
                }
                appendDim(args.substr(seg));
                if (!prod.empty()) wgExpr = std::move(prod);
              }
            }
          }
          out << "__MTL_KERNEL__(" << wgExpr << ") " << line.substr(vpos) << "\n";
          continue;
        }
      }
    }
    replaceAll(line, "__has_builtin(__builtin_nontemporal_load)", "0");
    replaceAll(line, "__has_builtin(__builtin_nontemporal_store)", "0");
    replaceAll(line, "void local *", "local void *");
    replaceAll(line, "void global *", "global void *");
    replaceAll(line, ".a[0]", ".a.x");
    replaceAll(line, ".a[1]", ".a.y");
    replaceAll(line, "union { uint2 a;", "union { struct { uint x, y; } a;");
    out << line << "\n";
  }
  return out.str();
}

// Simple recursive-descent constant integer evaluator for KERNEL(expr) after macro expansion
namespace {
  struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
      return std::hash<std::string_view>{}(sv);
    }
  };
  
  using StringSet = std::unordered_set<std::string, TransparentStringHash, std::equal_to<>>;
  
  struct ConstEval {
  std::string_view s;
  size_t p{0};
  void skipWs() { while (p < s.size() && std::isspace((unsigned char)s[p])) ++p; }
  int64_t parsePrimary() {
    skipWs();
    if (p < s.size() && s[p] == '(') {
      ++p;
      int64_t v = parseTernary();
      skipWs();
      if (p < s.size() && s[p] == ')') ++p;
      return v;
    }
    if (p < s.size() && (s[p] == '+' || s[p] == '-' || s[p] == '~' || s[p] == '!')) {
      char op = s[p++];
      int64_t v = parsePrimary();
      return op == '-' ? -v : op == '~' ? ~v : op == '!' ? !v : v;
    }
    int64_t val = 0;
    if (p + 2 < s.size() && s[p] == '0' && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
      p += 2;
      while (p < s.size() && std::isxdigit((unsigned char)s[p])) {
        char c = s[p++];
        val = (val << 4) | (std::isdigit((unsigned char)c) ? c - '0' : (std::tolower((unsigned char)c) - 'a' + 10));
      }
    } else {
      while (p < s.size() && std::isdigit((unsigned char)s[p])) { val = val * 10 + (s[p++] - '0'); }
    }
    while (p < s.size() && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) ++p;
    return val;
  }
  int64_t parseMul() {
    int64_t v = parsePrimary();
    while (true) {
      skipWs();
      if (p < s.size() && (s[p] == '*' || s[p] == '/' || s[p] == '%')) {
        char op = s[p++];
        int64_t r = parsePrimary();
        v = (op == '*') ? (v * r) : (op == '/') ? (r ? v / r : 0) : (r ? v % r : 0);
      } else break;
    }
    return v;
  }
  int64_t parseAdd() {
    int64_t v = parseMul();
    while (true) {
      skipWs();
      if (p < s.size() && (s[p] == '+' || s[p] == '-')) {
        char op = s[p++];
        int64_t r = parseMul();
        v = (op == '+') ? (v + r) : (v - r);
      } else break;
    }
    return v;
  }
  int64_t parseShift() {
    int64_t v = parseAdd();
    while (true) {
      skipWs();
      if (p + 1 < s.size() && s[p] == '<' && s[p + 1] == '<') { p += 2; v <<= parseAdd(); }
      else if (p + 1 < s.size() && s[p] == '>' && s[p + 1] == '>') { p += 2; v >>= parseAdd(); }
      else break;
    }
    return v;
  }
  int64_t parseCmp() {
    int64_t v = parseShift();
    while (true) {
      skipWs();
      if (p + 1 < s.size() && s[p] == '<' && s[p + 1] == '=') { p += 2; v = v <= parseShift(); }
      else if (p + 1 < s.size() && s[p] == '>' && s[p + 1] == '=') { p += 2; v = v >= parseShift(); }
      else if (p + 1 < s.size() && s[p] == '=' && s[p + 1] == '=') { p += 2; v = v == parseShift(); }
      else if (p + 1 < s.size() && s[p] == '!' && s[p + 1] == '=') { p += 2; v = v != parseShift(); }
      else if (p < s.size() && s[p] == '<' && (p + 1 == s.size() || s[p + 1] != '<')) { ++p; v = v < parseShift(); }
      else if (p < s.size() && s[p] == '>' && (p + 1 == s.size() || s[p + 1] != '>')) { ++p; v = v > parseShift(); }
      else break;
    }
    return v;
  }
  int64_t parseTernary() {
    int64_t c = parseCmp();
    skipWs();
    if (p < s.size() && s[p] == '?') {
      ++p;
      int64_t t = parseTernary();
      skipWs();
      if (p < s.size() && s[p] == ':') ++p;
      int64_t f = parseTernary();
      return c ? t : f;
    }
    return c;
  }
};

static int evalConstExpr(std::string_view expr) {
  ConstEval ev{expr, 0};
  int64_t v = ev.parseTernary();
  ev.skipWs();
  // Not a guess: with a wrong size the kernel would run and compute garbage
  if (ev.p != expr.size() || v <= 0 || v > 65536) {
    throw std::runtime_error("Can't evaluate the workgroup size '" + std::string(expr) + "'");
  }
  return int(v);
}

static bool isIdentChar(char c) {
  return std::isalnum((unsigned char)c) || c == '_';
}

// Convert OpenCL vector casts `(ulong2)(a, b)` -> `ulong2(a, b)` and double literals `1.0` -> `1.0f`
static std::string cleanTokensForMSL(const std::string& s) {
  static constexpr std::array<std::string_view, 12> vecTypes = {
    "float2", "int2", "uint2", "long2", "ulong2", "int4", "uint4",
    "Word2", "T2", "F2", "GF31", "GF61"
  };

  std::string out;
  out.reserve(s.size() + 256);
  size_t i = 0, n = s.size();

  while (i < n) {
    if (s[i] == '#' && (i == 0 || s[i - 1] == '\n')) {
      while (i < n && s[i] != '\n') out += s[i++];
      continue;
    }
    if (s[i] == '"') {
      out += s[i++];
      while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) out += s[i++]; out += s[i++]; }
      if (i < n) out += s[i++];
      continue;
    }
    // Check `(VecType)(` or `(VecType){`
    if (s[i] == '(') {
      size_t j = i + 1;
      while (j < n && s[j] == ' ') ++j;
      size_t idStart = j;
      while (j < n && isIdentChar(s[j])) ++j;
      std::string_view name(s.data() + idStart, j - idStart);
      while (j < n && s[j] == ' ') ++j;
      if (!name.empty() && j < n && s[j] == ')' && std::ranges::find(vecTypes, name) != vecTypes.end()) {
        size_t after = j + 1;
        while (after < n && s[after] == ' ') ++after;
        if (after < n && s[after] == '(') {
          out.append(name);
          i = after;
          continue;
        }
        if (after < n && s[after] == '{') {
          out.append(name);
          out += '(';
          i = after + 1;
          int depth = 1;
          while (i < n && depth > 0) {
            if (s[i] == '{') { ++depth; out += s[i++]; }
            else if (s[i] == '}') {
              --depth;
              out += (depth == 0) ? ')' : '}';
              ++i;
            } else {
              out += s[i++];
            }
          }
          continue;
        }
      }
    }
    // Leading-dot float literal `.5` -> `.5f`
    if (s[i] == '.' && i + 1 < n && std::isdigit((unsigned char)s[i + 1]) &&
        (i == 0 || (!isIdentChar(s[i - 1]) && s[i - 1] != '.'))) {
      size_t start = i++;
      while (i < n && std::isdigit((unsigned char)s[i])) ++i;
      if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
        while (i < n && std::isdigit((unsigned char)s[i])) ++i;
      }
      size_t sufStart = i;
      while (i < n && isIdentChar(s[i])) ++i;
      out.append(s, start, i - start);
      if (i == sufStart) out += 'f';
      continue;
    }
    // Numeric literals starting with a digit: append 'f' to unsuffixed floats
    if (std::isdigit((unsigned char)s[i]) && (i == 0 || !isIdentChar(s[i - 1]))) {
      size_t start = i;
      if (i + 1 < n && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
        i += 2;
        bool isHexFloat = false;
        while (i < n && (std::isxdigit((unsigned char)s[i]) || s[i] == '.')) {
          if (s[i] == '.') isHexFloat = true;
          ++i;
        }
        if (i < n && (s[i] == 'p' || s[i] == 'P')) {
          isHexFloat = true;
          ++i;
          if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
          while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        }
        size_t sufStart = i;
        while (i < n && isIdentChar(s[i])) ++i;
        out.append(s, start, i - start);
        if (isHexFloat && i == sufStart) out += 'f';
        continue;
      } else {
        bool isFloat = false;
        while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        if (i < n && s[i] == '.' && (i + 1 < n && (std::isdigit((unsigned char)s[i + 1]) || !isIdentChar(s[i + 1])))) {
          isFloat = true;
          ++i;
          while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
          isFloat = true;
          ++i;
          if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
          while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        }
        size_t sufStart = i;
        while (i < n && isIdentChar(s[i])) ++i;
        out.append(s, start, i - start);
        if (isFloat && i == sufStart) out += 'f';
        continue;
      }
    }
    out += s[i++];
  }

  replaceAll(out, "constant const ", "constant ");
  replaceAll(out, "const constant ", "constant ");
  replaceAll(out, "volatile threadgroup ", "threadgroup ");
  replaceAll(out, "threadgroup volatile ", "threadgroup ");
  // Fold literal dimension checks from OPENCL_PRE_H so unused dimensions (e.g. dim 1 in 1D kernels) are not referenced.
  replaceAll(out, "(0) == 0 ? _mtl_wi.lid : _mtl_wi.lid1", "_mtl_wi.lid");
  replaceAll(out, "(1) == 0 ? _mtl_wi.lid : _mtl_wi.lid1", "_mtl_wi.lid1");
  replaceAll(out, "(0) == 0 ? _mtl_wi.gid0 : _mtl_wi.gid1", "_mtl_wi.gid0");
  replaceAll(out, "(1) == 0 ? _mtl_wi.gid0 : _mtl_wi.gid1", "_mtl_wi.gid1");
  replaceAll(out, "(0) == 0 ? _mtl_wi.lsz0 : _mtl_wi.lsz1", "_mtl_wi.lsz0");
  replaceAll(out, "(1) == 0 ? _mtl_wi.lsz0 : _mtl_wi.lsz1", "_mtl_wi.lsz1");
  replaceAll(out, "(0) == 0 ? _mtl_wi.ggid0 : _mtl_wi.ggid1", "_mtl_wi.ggid0");
  replaceAll(out, "(1) == 0 ? _mtl_wi.ggid0 : _mtl_wi.ggid1", "_mtl_wi.ggid1");
  replaceAll(out, "(0) == 0 ? _mtl_wi.gsz0 : _mtl_wi.gsz1", "_mtl_wi.gsz0");
  replaceAll(out, "(1) == 0 ? _mtl_wi.gsz0 : _mtl_wi.gsz1", "_mtl_wi.gsz1");
  replaceAll(out, "(0) == 0 ? _mtl_wi.numg0 : _mtl_wi.numg1", "_mtl_wi.numg0");
  replaceAll(out, "(1) == 0 ? _mtl_wi.numg0 : _mtl_wi.numg1", "_mtl_wi.numg1");
  return out;
}

static std::string trim(std::string_view sv) {
  size_t a = 0, b = sv.size();
  while (a < b && std::isspace((unsigned char)sv[a])) ++a;
  while (b > a && std::isspace((unsigned char)sv[b - 1])) --b;
  return std::string(sv.substr(a, b - a));
}

static bool containsIdentifier(std::string_view body, std::string_view ident) {
  size_t pos = 0;
  while ((pos = body.find(ident, pos)) != std::string_view::npos) {
    bool leftOk  = (pos == 0) || !isIdentChar(body[pos - 1]);
    bool rightOk = (pos + ident.size() >= body.size()) || !isIdentChar(body[pos + ident.size()]);
    if (leftOk && rightOk) return true;
    pos += ident.size();
  }
  return false;
}

enum WiBit : uint16_t {
  WI_LID   = 1 << 0,
  WI_LID1  = 1 << 1,
  WI_LSZ0  = 1 << 2,
  WI_LSZ1  = 1 << 3,
  WI_GID0  = 1 << 4,
  WI_GID1  = 1 << 5,
  WI_GSZ0  = 1 << 6,
  WI_GSZ1  = 1 << 7,
  WI_GGID0 = 1 << 8,
  WI_GGID1 = 1 << 9,
  WI_NUMG0 = 1 << 10,
  WI_NUMG1 = 1 << 11,
};

static uint16_t scanWiMask(std::string_view body) {
  uint16_t mask = 0;
  if (body.find("_mtl_wi") == std::string_view::npos) return 0;
  if (containsIdentifier(body, "_mtl_wi.lid"))   mask |= WI_LID;
  if (containsIdentifier(body, "_mtl_wi.lid1"))  mask |= WI_LID1;
  if (containsIdentifier(body, "_mtl_wi.lsz0"))  mask |= WI_LSZ0;
  if (containsIdentifier(body, "_mtl_wi.lsz1"))  mask |= WI_LSZ1;
  if (containsIdentifier(body, "_mtl_wi.gid0"))  mask |= WI_GID0;
  if (containsIdentifier(body, "_mtl_wi.gid1"))  mask |= WI_GID1;
  if (containsIdentifier(body, "_mtl_wi.gsz0"))  mask |= WI_GSZ0;
  if (containsIdentifier(body, "_mtl_wi.gsz1"))  mask |= WI_GSZ1;
  if (containsIdentifier(body, "_mtl_wi.ggid0")) mask |= WI_GGID0;
  if (containsIdentifier(body, "_mtl_wi.ggid1")) mask |= WI_GGID1;
  if (containsIdentifier(body, "_mtl_wi.numg0")) mask |= WI_NUMG0;
  if (containsIdentifier(body, "_mtl_wi.numg1")) mask |= WI_NUMG1;
  return mask;
}

static bool callsFunction(std::string_view body, std::string_view fn) {
  size_t pos = 0;
  while ((pos = body.find(fn, pos)) != std::string_view::npos) {
    bool leftOk = (pos == 0) || (!isIdentChar(body[pos - 1]) && body[pos - 1] != '.' && body[pos - 1] != '>');
    size_t after = pos + fn.size();
    bool rightOk = (after >= body.size()) || !isIdentChar(body[after]);
    if (leftOk && rightOk) {
      while (after < body.size() && std::isspace((unsigned char)body[after])) ++after;
      if (after < body.size() && body[after] == '(') return true;
    }
    pos += fn.size();
  }
  return false;
}

// Qualify unqualified local pointer declarations `int4 *pu = ...` and casts `(int4 *)u` inside bodies
static std::string qualifyBodyPointers(std::string_view sv,
                                       const StringSet& pointerTypedefs) {
  static constexpr std::array<std::string_view, 19> skipWords = {
      "return", "else", "case", "goto", "break", "continue",
      "if", "for", "while", "do", "switch",
      "device", "threadgroup", "constant", "thread",
      "typedef", "struct", "union", "enum"
  };

  std::string out;
  out.reserve(sv.size() + 128);
  size_t i = 0, n = sv.size();
  bool atStmtStart = true;

  while (i < n) {
    if (std::isspace((unsigned char)sv[i])) {
      out += sv[i++];
      continue;
    }
    if (sv[i] == '"') {
      atStmtStart = false;
      out += sv[i++];
      while (i < n && sv[i] != '"') { if (sv[i] == '\\' && i + 1 < n) out += sv[i++]; out += sv[i++]; }
      if (i < n) out += sv[i++];
      continue;
    }
    if (sv[i] == '#' && (i == 0 || sv[i - 1] == '\n')) {
      while (i < n && sv[i] != '\n') out += sv[i++];
      atStmtStart = true;
      continue;
    }
    if (sv[i] == ';' || sv[i] == '{' || sv[i] == '}') {
      out += sv[i++];
      atStmtStart = true;
      continue;
    }

    // 1. Check C-style pointer cast `(TypeTokens *)` -> `(thread TypeTokens *)`
    if (sv[i] == '(') {
      size_t j = i + 1;
      while (j < n && std::isspace((unsigned char)sv[j])) ++j;
      bool hasAddrSpace = false;
      int identCount = 0;
      while (j < n && isIdentChar(sv[j]) && !std::isdigit((unsigned char)sv[j])) {
        size_t ws = j;
        while (j < n && isIdentChar(sv[j])) ++j;
        std::string_view tok(sv.data() + ws, j - ws);
        if (tok == "device" || tok == "threadgroup" || tok == "constant" || tok == "thread" ||
            pointerTypedefs.contains(tok)) {
          hasAddrSpace = true;
        }
        ++identCount;
        while (j < n && std::isspace((unsigned char)sv[j])) ++j;
      }
      if (identCount > 0 && j < n && sv[j] == '*') {
        size_t k = j + 1;
        while (k < n && std::isspace((unsigned char)sv[k])) ++k;
        if (k + 5 <= n && sv.substr(k, 5) == "const" && (k + 5 == n || !isIdentChar(sv[k + 5]))) {
          k += 5;
          while (k < n && std::isspace((unsigned char)sv[k])) ++k;
        }
        if (k < n && sv[k] == ')') {
          if (!hasAddrSpace) {
            out += "(thread ";
            size_t afterOpen = i + 1;
            while (afterOpen < n && std::isspace((unsigned char)sv[afterOpen])) ++afterOpen;
            out.append(sv.substr(afterOpen, k - afterOpen + 1));
          } else {
            out.append(sv.substr(i, k - i + 1));
          }
          i = k + 1;
          atStmtStart = false;
          continue;
        }
      }
      out += sv[i++];
      atStmtStart = false;
      continue;
    }

    // 2. Check statement-start local pointer variable declaration `Type *var` -> `thread Type *var`
    if (atStmtStart && isIdentChar(sv[i]) && !std::isdigit((unsigned char)sv[i])) {
      size_t j = i;
      bool bad = false;
      int identCount = 0;
      while (j < n && isIdentChar(sv[j]) && !std::isdigit((unsigned char)sv[j])) {
        size_t ws = j;
        while (j < n && isIdentChar(sv[j])) ++j;
        std::string_view tok(sv.data() + ws, j - ws);
        if (std::ranges::find(skipWords, tok) != skipWords.end() || pointerTypedefs.contains(tok)) {
          bad = true;
          break;
        }
        ++identCount;
        while (j < n && std::isspace((unsigned char)sv[j])) ++j;
      }
      if (!bad && identCount > 0 && j < n && sv[j] == '*' && (j + 1 >= n || sv[j + 1] != '=')) {
        size_t k = j + 1;
        while (k < n && (std::isspace((unsigned char)sv[k]) || sv[k] == '*')) ++k;
        if (k < n && isIdentChar(sv[k]) && !std::isdigit((unsigned char)sv[k])) {
          while (k < n && isIdentChar(sv[k])) ++k;
          while (k < n && std::isspace((unsigned char)sv[k])) ++k;
          if (k < n && (sv[k] == '=' || sv[k] == ';' || sv[k] == ',' || sv[k] == '[')) {
            out += "thread ";
            out.append(sv.substr(i, j - i));
            i = j;
            atStmtStart = false;
            continue;
          }
        }
      }
    }

    if (isIdentChar(sv[i])) {
      size_t start = i;
      while (i < n && isIdentChar(sv[i])) ++i;
      std::string_view tok(sv.data() + start, i - start);
      out.append(tok);
      atStmtStart = (tok == "else");
      continue;
    }

    out += sv[i++];
    atStmtStart = false;
  }
  return out;
}

static std::string rewriteCallsInRange(std::string_view sv, const StringSet& needsWi) {
  std::string out;
  out.reserve(sv.size() + 64);
  size_t i = 0, n = sv.size();
  while (i < n) {
    if (sv[i] == '"') {
      out += sv[i++];
      while (i < n && sv[i] != '"') { if (sv[i] == '\\' && i + 1 < n) out += sv[i++]; out += sv[i++]; }
      if (i < n) out += sv[i++];
      continue;
    }
    if (isIdentChar(sv[i]) && !std::isdigit((unsigned char)sv[i])) {
      bool memberAccess = (i > 0 && (sv[i - 1] == '.' || sv[i - 1] == '>'));
      size_t start = i;
      while (i < n && isIdentChar(sv[i])) ++i;
      std::string_view ident = sv.substr(start, i - start);
      if (!memberAccess && needsWi.contains(ident)) {
        size_t j = i;
        while (j < n && std::isspace((unsigned char)sv[j])) ++j;
        if (j < n && sv[j] == '(') {
          size_t openP = j;
          int depth = 1;
          ++j;
          while (j < n && depth > 0) {
            if (sv[j] == '"') { ++j; while (j < n && sv[j] != '"') { if (sv[j] == '\\') ++j; ++j; } }
            else if (sv[j] == '(') ++depth;
            else if (sv[j] == ')') --depth;
            ++j;
          }
          size_t closeP = j - 1;
          std::string inner = rewriteCallsInRange(sv.substr(openP + 1, closeP - openP - 1), needsWi);
          std::string trimmedInner = trim(inner);
          out += ident;
          if (trimmedInner.empty()) {
            out += "(_mtl_wi)";
          } else {
            out += "(" + inner + ", _mtl_wi)";
          }
          i = j;
          continue;
        }
      }
      out += ident;
      continue;
    }
    out += sv[i++];
  }
  return out;
}

struct TopItem {
  enum Kind { RAW, PROTO, FUNC, KERNEL } kind{RAW};
  std::string rawText;
  std::string prefix;
  std::string name;
  std::string params;
  std::string body;
  int wgSize{256};
};

static std::vector<std::string> splitParams(std::string_view params) {
  std::vector<std::string> res;
  std::string t = trim(params);
  if (t.empty() || t == "void") return res;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < params.size(); ++i) {
    if (params[i] == '(') ++depth;
    else if (params[i] == ')') --depth;
    else if (params[i] == ',' && depth == 0) {
      res.push_back(trim(params.substr(start, i - start)));
      start = i + 1;
    }
  }
  res.push_back(trim(params.substr(start)));
  return res;
}

} // namespace

static MetalTranslatedProgram translateFlatC(const std::string& flatSrc) {
  std::string s = cleanTokensForMSL(flatSrc);
  std::vector<TopItem> items;
  StringSet pointerTypedefs;

  size_t i = 0, n = s.size();
  while (i < n) {
    while (i < n && std::isspace((unsigned char)s[i])) ++i;
    if (i >= n) break;

    if (s[i] == '#') {
      size_t start = i;
      while (i < n && s[i] != '\n') ++i;
      if (i < n) ++i;
      items.push_back({TopItem::RAW, s.substr(start, i - start), {}, {}, {}, {}, 0});
      continue;
    }

    size_t stmtStart = i;
    int braceDepth = 0, parenDepth = 0;
    size_t topOpenBrace = std::string::npos, topCloseBrace = std::string::npos;

    while (i < n) {
      char c = s[i];
      if (c == '"') {
        ++i;
        while (i < n && s[i] != '"') { if (s[i] == '\\') ++i; ++i; }
        if (i < n) ++i;
        continue;
      }
      if (c == '(') ++parenDepth;
      else if (c == ')') --parenDepth;
      else if (c == '{') {
        if (braceDepth == 0) topOpenBrace = i;
        ++braceDepth;
      } else if (c == '}') {
        --braceDepth;
        if (braceDepth == 0) {
          topCloseBrace = i;
          size_t k = i + 1;
          while (k < n && std::isspace((unsigned char)s[k])) ++k;
          if (k < n && s[k] == ';') {
            i = k + 1;
          } else {
            ++i;
          }
          break;
        }
      } else if (c == ';' && braceDepth == 0 && parenDepth == 0) {
        ++i;
        break;
      }
      ++i;
    }

    std::string_view chunk(s.data() + stmtStart, i - stmtStart);

    // Check if function/kernel definition (has `{` preceded by `)`)
    if (topOpenBrace != std::string::npos && topCloseBrace != std::string::npos) {
      size_t back = topOpenBrace;
      while (back > stmtStart && std::isspace((unsigned char)s[back - 1])) --back;
      if (back > stmtStart && s[back - 1] == ')') {
        size_t closeP = back - 1;
        int pd = 1;
        size_t openP = closeP;
        while (openP > stmtStart && pd > 0) {
          --openP;
          if (s[openP] == ')') ++pd;
          else if (s[openP] == '(') --pd;
        }
        if (pd == 0) {
          size_t nameEnd = openP;
          while (nameEnd > stmtStart && std::isspace((unsigned char)s[nameEnd - 1])) --nameEnd;
          size_t nameStart = nameEnd;
          while (nameStart > stmtStart && isIdentChar(s[nameStart - 1])) --nameStart;

          std::string fnName = s.substr(nameStart, nameEnd - nameStart);
          std::string prefix = trim(std::string_view(s.data() + stmtStart, nameStart - stmtStart));
          std::string params = s.substr(openP + 1, closeP - openP - 1);
          std::string body   = s.substr(topOpenBrace + 1, topCloseBrace - topOpenBrace - 1);

          size_t km = prefix.find("__MTL_KERNEL__(");
          if (km != std::string::npos) {
            size_t exprStart = km + 15;
            int kd = 1;
            size_t kp = exprStart;
            while (kp < prefix.size() && kd > 0) {
              if (prefix[kp] == '(') ++kd;
              else if (prefix[kp] == ')') --kd;
              ++kp;
            }
            std::string expr = prefix.substr(exprStart, kp - 1 - exprStart);
            int wg = evalConstExpr(expr);
            items.push_back({TopItem::KERNEL, {}, prefix, fnName, params, body, wg});
            continue;
          } else if (!fnName.empty()) {
            items.push_back({TopItem::FUNC, {}, prefix, fnName, params, body, 0});
            continue;
          }
        }
      }
    } else {
      std::string tc = trim(chunk);
      if (tc.starts_with("typedef ") && tc.find('{') == std::string::npos && tc.find('*') != std::string::npos) {
        size_t endId = tc.size() - 1;
        while (endId > 0 && std::isspace((unsigned char)tc[endId - 1])) --endId;
        size_t startId = endId;
        while (startId > 0 && isIdentChar(tc[startId - 1])) --startId;
        if (endId > startId) {
          pointerTypedefs.insert(tc.substr(startId, endId - startId));
        }
      } else if (!tc.starts_with("typedef ") && !tc.starts_with("struct ") &&
                 !tc.starts_with("union ") && !tc.starts_with("enum ") &&
                 tc.ends_with(");")) {
        size_t closeP = tc.size() - 2;
        int pd = 1;
        size_t openP = closeP;
        while (openP > 0 && pd > 0) {
          --openP;
          if (tc[openP] == ')') ++pd;
          else if (tc[openP] == '(') --pd;
        }
        if (pd == 0) {
          size_t nameEnd = openP;
          while (nameEnd > 0 && std::isspace((unsigned char)tc[nameEnd - 1])) --nameEnd;
          size_t nameStart = nameEnd;
          while (nameStart > 0 && isIdentChar(tc[nameStart - 1])) --nameStart;
          std::string fnName = tc.substr(nameStart, nameEnd - nameStart);
          if (!fnName.empty()) {
            std::string prefix = trim(std::string_view(tc.data(), nameStart));
            std::string params = tc.substr(openP + 1, closeP - openP - 1);
            items.push_back({TopItem::PROTO, {}, prefix, fnName, params, {}, 0});
            continue;
          }
        }
      }
    }

    items.push_back({TopItem::RAW, std::string(chunk) + "\n", {}, {}, {}, {}, 0});
  }

  // Fixed-point pass: track which _mtl_wi fields each helper function transitively uses
  std::unordered_map<std::string, uint16_t, TransparentStringHash, std::equal_to<>> funcWiMask;
  for (const auto& it : items) {
    if (it.kind == TopItem::FUNC) {
      if (uint16_t m = scanWiMask(it.body)) funcWiMask[it.name] |= m;
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto& it : items) {
      if (it.kind == TopItem::FUNC) {
        uint16_t cur = 0;
        if (auto f = funcWiMask.find(it.name); f != funcWiMask.end()) cur = f->second;
        uint16_t next = cur;
        for (const auto& [callee, cmask] : funcWiMask) {
          if ((cmask & ~next) && callsFunction(it.body, callee)) {
            next |= cmask;
          }
        }
        if (next != cur) {
          funcWiMask[it.name] = next;
          changed = true;
        }
      }
    }
  }
  StringSet needsWi;
  uint16_t unitWiMask = 0;
  for (const auto& [fname, mask] : funcWiMask) {
    if (mask) {
      needsWi.insert(fname);
      unitWiMask |= mask;
    }
  }
  std::vector<uint16_t> kernelWiMasks(items.size(), 0);
  for (size_t idx = 0; idx < items.size(); ++idx) {
    if (items[idx].kind == TopItem::KERNEL) {
      uint16_t kMask = scanWiMask(items[idx].body);
      for (const auto& [callee, cmask] : funcWiMask) {
        if ((cmask & ~kMask) && callsFunction(items[idx].body, callee)) {
          kMask |= cmask;
        }
      }
      kernelWiMasks[idx] = kMask;
      unitWiMask |= kMask;
    }
  }

  auto qualifyHelperParams = [&](std::string_view rawParams, bool addWi) -> std::string {
    auto plist = splitParams(rawParams);
    std::ostringstream oss;
    for (size_t idx = 0; idx < plist.size(); ++idx) {
      if (idx > 0) oss << ", ";
      std::string decl = plist[idx];
      if (decl.find('*') != std::string::npos &&
          !containsIdentifier(decl, "device") &&
          !containsIdentifier(decl, "threadgroup") &&
          !containsIdentifier(decl, "constant") &&
          !containsIdentifier(decl, "thread")) {
        bool hasPtrTypedef = false;
        for (const auto& pt : pointerTypedefs) {
          if (containsIdentifier(decl, pt)) { hasPtrTypedef = true; break; }
        }
        if (!hasPtrTypedef) decl = "thread " + decl;
      }
      oss << decl;
    }
    if (addWi) {
      if (!plist.empty()) oss << ", ";
      oss << "const thread _MtlWorkItem& _mtl_wi";
    }
    return oss.str();
  };

  auto qualifyHelperReturn = [&](const std::string& pref) -> std::string {
    if (pref.find('*') != std::string::npos &&
        !containsIdentifier(pref, "device") &&
        !containsIdentifier(pref, "threadgroup") &&
        !containsIdentifier(pref, "constant") &&
        !containsIdentifier(pref, "thread")) {
      bool hasPtrTypedef = false;
      for (const auto& pt : pointerTypedefs) {
        if (containsIdentifier(pref, pt)) { hasPtrTypedef = true; break; }
      }
      if (!hasPtrTypedef) return "thread " + pref;
    }
    return pref;
  };

  MetalTranslatedProgram result;
  std::ostringstream out;
  out << OPENCL_COMPAT_METAL_H << "\n";
  if (unitWiMask) {
    // Emit only the fields referenced in this translation unit; lid and lsz fit in ushort (wgSize <= 1024).
    out << "struct _MtlWorkItem {\n";
    if (unitWiMask & WI_LID)   out << "  ushort lid;\n";
    if (unitWiMask & WI_LID1)  out << "  ushort lid1;\n";
    if (unitWiMask & WI_LSZ0)  out << "  ushort lsz0;\n";
    if (unitWiMask & WI_LSZ1)  out << "  ushort lsz1;\n";
    if (unitWiMask & WI_GID0)  out << "  uint gid0;\n";
    if (unitWiMask & WI_GID1)  out << "  uint gid1;\n";
    if (unitWiMask & WI_GSZ0)  out << "  uint gsz0;\n";
    if (unitWiMask & WI_GSZ1)  out << "  uint gsz1;\n";
    if (unitWiMask & WI_GGID0) out << "  uint ggid0;\n";
    if (unitWiMask & WI_GGID1) out << "  uint ggid1;\n";
    if (unitWiMask & WI_NUMG0) out << "  uint numg0;\n";
    if (unitWiMask & WI_NUMG1) out << "  uint numg1;\n";
    out << "};\n\n";
  }

  for (size_t itemIdx = 0; itemIdx < items.size(); ++itemIdx) {
    const auto& it = items[itemIdx];
    if (it.kind == TopItem::RAW) {
      out << it.rawText;
    } else if (it.kind == TopItem::PROTO) {
      std::string pref = qualifyHelperReturn(it.prefix);
      std::string p = qualifyHelperParams(it.params, needsWi.contains(it.name));
      out << pref << " " << it.name << "(" << p << ");\n";
    } else if (it.kind == TopItem::FUNC) {
      std::string pref = qualifyHelperReturn(it.prefix);
      bool addWi = needsWi.contains(it.name);
      std::string p = qualifyHelperParams(it.params, addWi);
      std::string b = qualifyBodyPointers(it.body, pointerTypedefs);
      if (addWi) b = rewriteCallsInRange(b, needsWi);
      out << pref << " " << it.name << "(" << p << ") {" << b << "}\n";
    } else if (it.kind == TopItem::KERNEL) {
      result.kernelWgSizes[it.name] = it.wgSize;
      auto plist = splitParams(it.params);
      uint64_t bufMask = 0;
      std::ostringstream kparams, kprologue;

      for (size_t idx = 0; idx < plist.size(); ++idx) {
        if (idx > 0) kparams << ", ";
        const std::string& decl = plist[idx];

        size_t nameEnd = decl.size();
        while (nameEnd > 0 && std::isspace((unsigned char)decl[nameEnd - 1])) --nameEnd;
        size_t nameStart = nameEnd;
        while (nameStart > 0 && isIdentChar(decl[nameStart - 1])) --nameStart;
        std::string pname = decl.substr(nameStart, nameEnd - nameStart);
        std::string ptype = trim(std::string_view(decl.data(), nameStart));

        bool isPtr = (decl.find('*') != std::string::npos);
        if (!isPtr) {
          for (const auto& pt : pointerTypedefs) {
            if (containsIdentifier(ptype, pt)) { isPtr = true; break; }
          }
        }

        if (isPtr) {
          bufMask |= (1ULL << idx);
          std::string fixedDecl = decl;
          if (!containsIdentifier(fixedDecl, "device") && !containsIdentifier(fixedDecl, "constant") &&
              fixedDecl.find('*') != std::string::npos) {
            fixedDecl = "device " + fixedDecl;
          }
          kparams << fixedDecl << " [[buffer(" << idx << ")]]";
        } else {
          if (ptype.starts_with("const ")) ptype = trim(ptype.substr(6));
          kparams << "constant " << ptype << "& _karg_" << pname << " [[buffer(" << idx << ")]]";
          kprologue << "  " << ptype << " " << pname << " = _karg_" << pname << ";\n";
        }
      }

      result.kernelBufMasks[it.name] = bufMask;
      result.kernelNumArgs[it.name] = int(plist.size());
      uint16_t const kMask = kernelWiMasks[itemIdx];
      bool hasParam = !plist.empty();
      auto addStageIn = [&](const char* decl) {
        if (hasParam) kparams << ", ";
        kparams << decl;
        hasParam = true;
      };
      if (kMask & WI_LID1)       addStageIn("ushort2 _mtl_lid [[thread_position_in_threadgroup]]");
      else if (kMask & WI_LID)   addStageIn("ushort _mtl_lid [[thread_position_in_threadgroup]]");
      if (kMask & WI_LSZ1)       addStageIn("ushort2 _mtl_lsz [[threads_per_threadgroup]]");
      else if (kMask & WI_LSZ0)  addStageIn("ushort _mtl_lsz [[threads_per_threadgroup]]");
      if (kMask & WI_GID1)       addStageIn("uint2 _mtl_gid [[threadgroup_position_in_grid]]");
      else if (kMask & WI_GID0)  addStageIn("uint _mtl_gid [[threadgroup_position_in_grid]]");
      if (kMask & WI_GSZ1)       addStageIn("uint2 _mtl_gsz [[threads_per_grid]]");
      else if (kMask & WI_GSZ0)  addStageIn("uint _mtl_gsz [[threads_per_grid]]");
      if (kMask & WI_GGID1)      addStageIn("uint2 _mtl_ggid [[thread_position_in_grid]]");
      else if (kMask & WI_GGID0) addStageIn("uint _mtl_ggid [[thread_position_in_grid]]");
      if (kMask & WI_NUMG1)      addStageIn("uint2 _mtl_numg [[threadgroups_per_grid]]");
      else if (kMask & WI_NUMG0) addStageIn("uint _mtl_numg [[threadgroups_per_grid]]");

      std::string b = qualifyBodyPointers(it.body, pointerTypedefs);
      b = rewriteCallsInRange(b, needsWi);
      out << "[[max_total_threads_per_threadgroup(" << it.wgSize << ")]]\n"
          << "kernel void " << it.name << "(" << kparams.str() << ") {\n";
      if (kMask) {
        out << "  const _MtlWorkItem _mtl_wi = {";
        bool firstField = true;
        auto addField = [&](const char* val) {
          if (!firstField) out << ", ";
          out << val;
          firstField = false;
        };
        if (unitWiMask & WI_LID)   addField((kMask & WI_LID1)  ? "_mtl_lid.x"  : (kMask & WI_LID)   ? "_mtl_lid"  : "0");
        if (unitWiMask & WI_LID1)  addField((kMask & WI_LID1)  ? "_mtl_lid.y"  : "0");
        if (unitWiMask & WI_LSZ0)  addField((kMask & WI_LSZ1)  ? "_mtl_lsz.x"  : (kMask & WI_LSZ0)  ? "_mtl_lsz"  : "0");
        if (unitWiMask & WI_LSZ1)  addField((kMask & WI_LSZ1)  ? "_mtl_lsz.y"  : "0");
        if (unitWiMask & WI_GID0)  addField((kMask & WI_GID1)  ? "_mtl_gid.x"  : (kMask & WI_GID0)  ? "_mtl_gid"  : "0");
        if (unitWiMask & WI_GID1)  addField((kMask & WI_GID1)  ? "_mtl_gid.y"  : "0");
        if (unitWiMask & WI_GSZ0)  addField((kMask & WI_GSZ1)  ? "_mtl_gsz.x"  : (kMask & WI_GSZ0)  ? "_mtl_gsz"  : "0");
        if (unitWiMask & WI_GSZ1)  addField((kMask & WI_GSZ1)  ? "_mtl_gsz.y"  : "0");
        if (unitWiMask & WI_GGID0) addField((kMask & WI_GGID1) ? "_mtl_ggid.x" : (kMask & WI_GGID0) ? "_mtl_ggid" : "0");
        if (unitWiMask & WI_GGID1) addField((kMask & WI_GGID1) ? "_mtl_ggid.y" : "0");
        if (unitWiMask & WI_NUMG0) addField((kMask & WI_NUMG1) ? "_mtl_numg.x" : (kMask & WI_NUMG0) ? "_mtl_numg" : "0");
        if (unitWiMask & WI_NUMG1) addField((kMask & WI_NUMG1) ? "_mtl_numg.y" : "0");
        out << "};\n";
      }
      out << kprologue.str()
          << b << "\n}\n";
    }
  }

  result.mslSource = out.str();
  return result;
}

// The directory for the files clang reads and writes, removed when the process exits.  A fresh one from mkdtemp:  a name made from
// the PID can be left over from an earlier run, and its headers, perhaps of another version, would then be used as they are.
namespace {
struct TempDir {
  fs::path path;
  TempDir() { create(); }
  void create() {
    std::string name = (fs::temp_directory_path() / "prpll_mtl_XXXXXX").string();
    if (!mkdtemp(name.data())) { throw std::runtime_error("Can't create the temporary directory " + name + ": " + strerror(errno)); }
    path = name;
  }
  ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};
}

// Throws if the file could not be written whole (e.g. a full disk): clang would read what is there.
static void writeFile(const fs::path& path, std::string_view text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
  f.close();
  if (!f) {
    std::error_code ec;
    fs::remove(path, ec);
    throw std::runtime_error("Can't write " + path.string());
  }
}

namespace {
struct ScopedFd {
  int fd{-1};
  ScopedFd() = default;
  ~ScopedFd() { close(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  void close() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

struct SpawnActions {
  posix_spawn_file_actions_t raw{};
  bool valid{false};
  SpawnActions() {
    if (int err = posix_spawn_file_actions_init(&raw); err != 0) {
      throw std::runtime_error(std::string("posix_spawn_file_actions_init failed: ") + strerror(err));
    }
    valid = true;
  }
  ~SpawnActions() { if (valid) posix_spawn_file_actions_destroy(&raw); }
  SpawnActions(const SpawnActions&) = delete;
  SpawnActions& operator=(const SpawnActions&) = delete;
};

struct SpawnAttr {
  posix_spawnattr_t raw{};
  bool valid{false};
  SpawnAttr() {
    if (int err = posix_spawnattr_init(&raw); err != 0) {
      throw std::runtime_error(std::string("posix_spawnattr_init failed: ") + strerror(err));
    }
    valid = true;
  }
  ~SpawnAttr() { if (valid) posix_spawnattr_destroy(&raw); }
  SpawnAttr(const SpawnAttr&) = delete;
  SpawnAttr& operator=(const SpawnAttr&) = delete;
};
} // namespace

static void makeCloexecPipe(ScopedFd& rd, ScopedFd& wr) {
  int fds[2];
  if (::pipe(fds) != 0) {
    throw std::runtime_error(std::string("pipe() failed: ") + strerror(errno));
  }
  rd.fd = fds[0];
  wr.fd = fds[1];
  ::fcntl(rd.fd, F_SETFD, FD_CLOEXEC);
  ::fcntl(wr.fd, F_SETFD, FD_CLOEXEC);
}

static bool hasXcodeCLT() {
  SpawnActions actions;
  SpawnAttr attr;
  posix_spawn_file_actions_addopen(&actions.raw, STDIN_FILENO,  "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_addopen(&actions.raw, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addopen(&actions.raw, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
  posix_spawnattr_setflags(&attr.raw, POSIX_SPAWN_CLOEXEC_DEFAULT);
#endif
  char prog[] = "/usr/bin/xcode-select";
  char arg1[] = "-p";
  char* argv[] = {prog, arg1, nullptr};
  pid_t pid = -1;
  if (posix_spawn(&pid, prog, &actions.raw, &attr.raw, argv, environ) != 0) {
    return false;
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return false;
  }
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// Spawns clang directly without /bin/sh or temporary files, streaming cleaned source over stdin and reading stdout/stderr via poll().
static std::string runClangPreprocess(std::vector<std::string>& args, std::string_view input) {
  ScopedFd inRd, inWr, outRd, outWr, errRd, errWr;
  makeCloexecPipe(inRd, inWr);
  makeCloexecPipe(outRd, outWr);
  makeCloexecPipe(errRd, errWr);

  SpawnActions actions;
  SpawnAttr attr;
  auto checkSpawn = [](const char* what, int err) {
    if (err != 0) throw std::runtime_error(std::string(what) + " failed: " + strerror(err));
  };
  checkSpawn("posix_spawn_file_actions_adddup2(stdin)",  posix_spawn_file_actions_adddup2(&actions.raw, inRd.fd, STDIN_FILENO));
  checkSpawn("posix_spawn_file_actions_adddup2(stdout)", posix_spawn_file_actions_adddup2(&actions.raw, outWr.fd, STDOUT_FILENO));
  checkSpawn("posix_spawn_file_actions_adddup2(stderr)", posix_spawn_file_actions_adddup2(&actions.raw, errWr.fd, STDERR_FILENO));
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
  // Atomically close every FD not targeted by file_actions above, preventing concurrent compile threads from leaking pipe FDs.
  checkSpawn("posix_spawnattr_setflags", posix_spawnattr_setflags(&attr.raw, POSIX_SPAWN_CLOEXEC_DEFAULT));
#endif

  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);

  pid_t pid = -1;
  checkSpawn("posix_spawn(/usr/bin/clang)", posix_spawn(&pid, args[0].c_str(), &actions.raw, &attr.raw, argv.data(), environ));

  inRd.close();
  outWr.close();
  errWr.close();

  auto setNonBlock = [](int fd) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
  };
  if (input.empty()) {
    inWr.close();
  } else {
#ifdef F_SETNOSIGPIPE
    ::fcntl(inWr.fd, F_SETNOSIGPIPE, 1);
#endif
    setNonBlock(inWr.fd);
  }
  setNonBlock(outRd.fd);
  setNonBlock(errRd.fd);

  std::string outText;
  std::string errText;
  outText.reserve(std::max<size_t>(input.size() * 2, 65536));

  size_t inOff = 0;
  char buf[16384];
  int pollErr = 0;

  auto drainRead = [&](ScopedFd& fd, std::string& dst, short revents) {
    if (revents & (POLLIN | POLLHUP | POLLERR)) {
      while (true) {
        ssize_t n = ::read(fd.fd, buf, sizeof(buf));
        if (n > 0) {
          dst.append(buf, size_t(n));
        } else if (n == 0) {
          fd.close();
          break;
        } else if (errno == EINTR) {
          continue;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        } else {
          fd.close();
          break;
        }
      }
    } else if (revents & POLLNVAL) {
      fd.close();
    }
  };

  while (inWr.fd >= 0 || outRd.fd >= 0 || errRd.fd >= 0) {
    struct pollfd pfds[3];
    nfds_t nfds = 0;
    int inIdx = -1, outIdx = -1, errIdx = -1;
    if (inWr.fd >= 0)  { inIdx  = int(nfds); pfds[nfds++] = {inWr.fd,  POLLOUT, 0}; }
    if (outRd.fd >= 0) { outIdx = int(nfds); pfds[nfds++] = {outRd.fd, POLLIN,  0}; }
    if (errRd.fd >= 0) { errIdx = int(nfds); pfds[nfds++] = {errRd.fd, POLLIN,  0}; }

    int rc = ::poll(pfds, nfds, -1);
    if (rc < 0) {
      if (errno == EINTR) continue;
      pollErr = errno;
      inWr.close();
      outRd.close();
      errRd.close();
      break;
    }

    if (inIdx >= 0) {
      short rev = pfds[inIdx].revents;
      if (rev & (POLLERR | POLLHUP | POLLNVAL)) {
        inWr.close();
      } else if (rev & POLLOUT) {
        while (inOff < input.size()) {
          ssize_t n = ::write(inWr.fd, input.data() + inOff, input.size() - inOff);
          if (n > 0) {
            inOff += size_t(n);
          } else if (n < 0 && errno == EINTR) {
            continue;
          } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
          } else {
            inWr.close();
            break;
          }
        }
        if (inWr.fd >= 0 && inOff >= input.size()) {
          inWr.close();
        }
      }
    }
    if (outIdx >= 0) drainRead(outRd, outText, pfds[outIdx].revents);
    if (errIdx >= 0) drainRead(errRd, errText, pfds[errIdx].revents);
  }

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      throw std::runtime_error(std::string("waitpid() failed: ") + strerror(errno));
    }
  }
  if (pollErr != 0) {
    throw std::runtime_error(std::string("poll() failed during clang -E: ") + strerror(pollErr));
  }
  if ((WIFSIGNALED(status) && WTERMSIG(status) == SIGINT) ||
      (WIFEXITED(status) && WEXITSTATUS(status) == 130)) {
    throw std::runtime_error("Interrupted by SIGINT");
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    throw std::runtime_error("clang -E preprocessing failed:\n" + errText);
  }
  return outText;
}

MetalTranslatedProgram compileOpenCLToMSL(
    const std::string& mainSource,
    const std::string& options,
    const std::vector<std::pair<std::string, std::string>>& headers)
{
  static std::mutex dirMutex;

  {
    static std::once_flag cltCheckOnce;
    std::call_once(cltCheckOnce, [] {
      if (!hasXcodeCLT()) {
        fprintf(stderr,
                "\nError: Apple Command Line Tools (clang) are required to run the Metal build of PRPLL.\n"
                "Install them by running:\n\n"
                "    xcode-select --install\n\n"
                "Then run PRPLL again.\n");
        std::exit(1);
      }
    });
  }
  static TempDir tempDir;
  fs::path baseDir;
  {
    std::lock_guard<std::mutex> lk(dirMutex);
    // A run can last for weeks, and something may have cleaned up the temporary files since the last compile
    if (!fs::is_directory(tempDir.path)) { tempDir.create(); }
    baseDir = tempDir.path;
    if (fs::path const pre = baseDir / "opencl_pre.h"; !fs::exists(pre)) { writeFile(pre, OPENCL_PRE_H); }
    for (const auto& [hName, hSrc] : headers) {
      fs::path hp = baseDir / hName;
      if (!fs::exists(hp)) {
        fs::create_directories(hp.parent_path());
        writeFile(hp, preCleanOpenCL(hSrc));
      }
    }
  }

  std::string cleanedMain = preCleanOpenCL(mainSource);

  std::vector<std::string> argv = {
    "/usr/bin/clang", "-E", "-P", "-x", "c", "-nostdinc", "-w",
    "-U__SIZEOF_INT128__", "-DNO_INT128=1", "-DMETAL_BACKEND=1", "-DNO_ASM=1",
    "-I", baseDir.string(),
    "-include", (baseDir / "opencl_pre.h").string(),
  };

  std::istringstream iss(options);
  std::string tok;
  while (iss >> tok) {
    if (tok == "-D") {
      std::string next;
      if (iss >> next) {
        argv.push_back(std::move(tok));
        argv.push_back(std::move(next));
      }
    } else if (tok.starts_with("-D")) {
      argv.push_back(std::move(tok));
    }
  }
  argv.push_back("-");

  std::string preprocessed = runClangPreprocess(argv, cleanedMain);
  return translateFlatC(preprocessed);
}