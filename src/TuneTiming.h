// Reuse only checked, recent samples of the same complete configuration.
#pragma once
#include <cmath>
#include <map>
#include <string>
#include <utility>
using TuneTimingConfig = std::map<std::string, std::string>;
inline TuneTimingConfig tuneTimingIdentity(TuneTimingConfig values, bool cuda, unsigned middle) {
  auto value = [&](const char* key, int fallback) {
    auto it = values.find(key); return it == values.end() ? fallback : std::stoi(it->second);
  };
  if (cuda) {
    if (!value("GRAPHS", 1)) {
      for (const char* k : {"GRAPH_BATCH","GRAPH_TAIL","GRAPH_PRIORITY","GRAPH_ORDER"}) values.erase(k);
    } else if (value("GRAPH_BATCH", 1) <= 1) {
      for (const char* k : {"GRAPH_TAIL","GRAPH_PRIORITY","GRAPH_ORDER"}) values.erase(k);
    }
    if (!value("PDL", 0)) values.erase("PDL_EARLY");
    if (!value("L2PERSIST", 0)) values.erase("L2PERSISTPCT");
  }
  if (!value("MULTI_Q", 0)) values.erase("FIELD_QUEUES");
  // Only fft7.cl consumes this macro; power-of-two stages use radix 4/8.
  if (middle % 7) values.erase("SCALE61_DOT7");
  return values;
}
class TuneTimingCache {
  struct Sample { double cost, finished; };
  std::map<std::pair<TuneTimingConfig,int>,Sample> samples_;
public:
  unsigned requests=0, measured=0, reused=0;
  template<class Clock, class Measure>
  double time(const TuneTimingConfig& config, int quick, bool fresh, bool enabled, Clock clock, Measure measure) {
    ++requests;
    auto key=std::make_pair(config,quick);
    const double now=clock();
    if(enabled && !fresh) {
      auto it=samples_.find(key);
      if(it!=samples_.end() && now>=it->second.finished && now-it->second.finished<=15.0) {
        ++reused; return it->second.cost;
      }
    }
    ++measured;
    double cost=measure();
    if(enabled && std::isfinite(cost)) {
      if(samples_.size()>=512) samples_.erase(samples_.begin());
      samples_[std::move(key)]={cost,clock()};
    } else {
      samples_.erase(key); // A failed fresh sample invalidates any earlier success.
    }
    return cost;
  }
};
