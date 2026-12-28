// Copyright (C) Mihai Preda and George Woltman

#pragma once

// What a kernel's source looks like to the compiler for a given set of -D options:  the key by which the tuners reuse compiled kernels.
//
// Every kernel is compiled with all the options of its FFT, but the text of most kernels does not depend on most of them:  TAIL_KERNELS
// only changes the tail kernels, EXP only the ones that carry or weight.  A key made from the options themselves compiles all of them
// again whenever one option changes.  KernelSources instead walks the source as the C preprocessor would (#include, #if, #define) and
// collects
//   - the lines that are active, and
//   - the definition of each macro that an active line names, directly or through other macros, and any later change of it.
// Two option sets for which these are the same give the compiler the same tokens, so the same kernel.
//
// The walk does not expand macros in the text, and never has to be exact to be safe:  where it can't tell what the compiler will do, it
// takes in more.  A condition on something only the compiler knows (__has_builtin, cl_khr_fp64, __CUDA_ARCH__) counts as unknown, all
// the branches it may select are collected, and so are the macros it names.  At worst two equal kernels get different keys and one is
// compiled again.  Anything the walk can't parse makes it give up (no key), and the caller uses the options.

#include "common.h"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

class KernelSources {
  struct Impl;
  std::unique_ptr<const Impl> impl;

public:
  // files:  {name, text} of everything a kernel file can #include.
  // prologue:  the file that the backend puts before every kernel file (CUDA:  the compatibility header), "" for none.
  // predefined:  the -D options that the backend itself puts before the given ones (Metal).
  KernelSources(const std::vector<std::pair<std::string, std::string>>& files, std::string_view prologue = {}, std::string_view predefined = {});
  ~KernelSources();

  KernelSources(const KernelSources&) = delete;
  KernelSources& operator=(const KernelSources&) = delete;

  // A hash of what the compiler sees of fileName with these compiler options, and of the options other than -D.  None if the walk
  // gives up.  Thread safe.
  [[nodiscard]] std::optional<std::array<u64, 4>> hash(const std::string& fileName, const std::string& options) const;
};
