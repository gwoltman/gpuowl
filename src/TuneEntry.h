// Copyright (C) Mihai Preda

#pragma once

#include "FFTConfig.h"

#include <vector>

class Args;

// A file of TuneEntry lines:  PRP's tune.txt (cost = us per squaring)
struct TuneFile {
  const char* name;

  [[nodiscard]] u64 maxExp(const FFTConfig& fft) const { return fft.maxExp(); }
};

inline constexpr TuneFile PRP_TUNE{"tune.txt"};

class TuneEntry {
public:
  double cost;
  FFTConfig fft;
  vector<KeyVal> uses;     // -use settings for this FFT alone, from the end of its tune.txt line

  bool update(std::vector<TuneEntry>&, const TuneFile& tf = PRP_TUNE) const;
  [[nodiscard]] bool willUpdate(const vector<TuneEntry>&, const TuneFile& tf = PRP_TUNE) const;

  static vector<TuneEntry> readTuneFile(const Args& args, const TuneFile& tf = PRP_TUNE);
  // Whether the file has a line for exactly this FFT, and that line's settings
  static bool hasLineFor(const Args& args, const FFTConfig& fft, const TuneFile& tf, vector<KeyVal>* uses);
  static vector<KeyVal> usesFor(const Args& args, const FFTConfig& fft, const TuneFile& tf = PRP_TUNE);
  static void writeTuneFile(const vector<TuneEntry>&, const TuneFile& tf = PRP_TUNE);
};
