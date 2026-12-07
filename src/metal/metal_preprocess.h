#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct MetalTranslatedProgram {
  std::string mslSource;
  std::map<std::string, int, std::less<>> kernelWgSizes;
  std::map<std::string, uint64_t, std::less<>> kernelBufMasks;
};

MetalTranslatedProgram compileOpenCLToMSL(
    const std::string& mainSource,
    const std::string& options,
    const std::vector<std::pair<std::string, std::string>>& headers);