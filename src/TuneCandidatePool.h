// A search pool is not the cost/capacity frontier used for production selection.
#pragma once
#include <cmath>
#include <set>
#include <string>
#include <utility>
#include <vector>

template<class Entry> class TuneCandidatePool {
  std::vector<Entry> entries_;
  std::set<std::string> specs_;
  size_t completed_ = 0;
public:
  bool add(const Entry& entry) {
    if (!std::isfinite(entry.cost) || !specs_.insert(entry.fft.spec()).second) return false;
    entries_.push_back(entry);
    return true;
  }
  const std::vector<Entry>& entries() const { return entries_; }
  size_t completed() const { return completed_; }
  std::vector<Entry> frontier(const std::vector<Entry>& previous) const {
    std::vector<Entry> result;
    for (const auto& e : previous) if (!specs_.contains(e.fft.spec())) e.update(result);
    for (const auto& e : entries_) e.update(result);
    return result;
  }
  template<class Refine, class Save> void refineAll(Refine refine, Save save) {
    // Never use the evolving frontier to decide which candidate receives a turn.
    save(*this);
    while (completed_ < entries_.size()) {
      Entry next = refine(entries_[completed_], completed_, entries_.size());
      if (std::isfinite(next.cost)) entries_[completed_] = std::move(next);
      ++completed_;
      save(*this);
    }
  }
};
