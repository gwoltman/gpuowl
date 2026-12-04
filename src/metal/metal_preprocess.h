#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct MetalTranslatedProgram {
  std::string mslSource;
  std::map<std::string, int> kernelWgSizes;
  std::map<std::string, uint64_t> kernelBufMasks;
};

MetalTranslatedProgram compileOpenCLToMSL(
    const std::string& mainSource,
    const std::string& options,
    const std::vector<std::pair<std::string, std::string>>& headers);