// Copyright (C) Mihai Preda.

#include "Proof.h"
#include "Sha3Hash.h"
#include "MD5.h"
#include "Gpu.h"

#include <algorithm>
#include <bit>
#include <utility>
#include <vector>
#include <string>
#include <cassert>
#include <filesystem>
#include <future>
#include <cinttypes>

static_assert(std::endian::native == std::endian::little, "Byte order must be Little Endian");

namespace proof {

array<u64, 4> hashWords(u64 E, const Words& words) {
  return std::move(SHA3{}.update(words.data(), u32((E-1)/8+1))).finish();
}

array<u64, 4> hashWords(u64 E, array<u64, 4> prefix, const Words& words) {
  return std::move(SHA3{}.update(prefix).update(words.data(), u32((E-1)/8+1))).finish();
}

string fileHash(const fs::path& filePath) {
  File fi = File::openReadThrow(filePath);
  alignas(64) char buf[64 * 1024];
  MD5 h;
  size_t size = 0;
  while ((size = fi.readUpTo(buf, sizeof(buf)))) { h.update(buf, u32(size)); }
  return std::move(h).finish();
}

ProofInfo getInfo(const fs::path& proofFile) {
  string const hash = proof::fileHash(proofFile);
  File fi = File::openReadThrow(proofFile);
  u64 E = 0;
  u32 power = 0;
  char c = 0;
  if (fi.scanf(Proof::HEADER_v2, &power, &E, &c) != 3 || c != '\n') {
    log("Proof file '%s' has invalid header\n", proofFile.string().c_str());
    throw "Invalid proof header";
  }
  return {.power=power, .exp=E, .md5=hash};
}

}

// ---- Proof ----

fs::path Proof::file(const fs::path& proofDir) const {
  string const strE = to_string(E);
  u32 const power = u32(middles.size());
  return proofDir / (strE + '-' + to_string(power) + ".proof");  
}

void Proof::save(const fs::path& proofFile) const {
  File const fo = File::openWrite(proofFile);
  u32 const power = u32(middles.size());
  fo.printf(HEADER_v2, power, E, '\n');
  fo.write(B.data(), (E-1)/8+1);
  for (const Words& w : middles) { fo.write(w.data(), (E-1)/8+1); }
}

Proof Proof::load(const fs::path& path) {
  File fi = File::openReadThrow(path);
  u64 E = 0;
  u32 power = 0;
  char c = 0;
  if (fi.scanf(HEADER_v2, &power, &E, &c) != 3 || c != '\n') {
    log("Proof file '%s' has invalid header\n", path.string().c_str());
    throw "Invalid proof header";
  }
  u32 const nBytes = u32((E - 1) / 8 + 1);
  Words const B = fi.readBytesLE(nBytes);
  vector<Words> middles;
  middles.reserve(power);
for (u32 i = 0; i < power; ++i) { middles.push_back(fi.readBytesLE(nBytes)); }
  return {.E=E, .B=B, .middles=middles};
}

bool Proof::verify(Gpu *gpu, const vector<u64>& hashes) const {
  // log("B         %016" PRIx64 "\n", res64(B));
  // for (u32 i = 0; i < middles.size(); ++i) { log("Middle[%u] %016" PRIx64 "\n", i, res64(middles[i])); }

  u32 const power = u32(middles.size());
  assert(power > 0);

  bool const isPrime = (B == makeWords(E, 9));

  Words A{makeWords(E, 3)};
  Words B{this->B};

  auto hash = proof::hashWords(E, B);

  u64 span = E;
  for (u32 i = 0; i < power; ++i, span = (span + 1) / 2) {
    const Words& M = middles[i];
    hash = proof::hashWords(E, hash, M);
    u64 const h = hash[0];
    
    if (hashes.size() > i && h != hashes.at(i)) {
      log("proof [%u] : hash expected %016" PRIx64 " != %016" PRIx64 "\n", i, hashes[i], h);
      return false;
    }

    bool const doSquareB = span % 2;
    B = gpu->expMul(M, h, B, doSquareB);
    A = gpu->expMul(A, h, M, false);

    if (gpu->args.verbose) { log("proof [%u] : A %016" PRIx64 ", B %016" PRIx64 ", h %016" PRIx64 "\n", i, res64(A), res64(B), h); }
  }
    
  log("proof verification: doing %" PRIu64 " iterations\n", span);
  A = gpu->expExp2(A, u32(span));

  bool const ok = (A == B);
  if (ok) {
    log("proof: %" PRIu64 " proved %s\n", E, isPrime ? "probable prime" : "composite");
  } else {
    log("proof: invalid (%016" PRIx64 " expected %016" PRIx64 ")\n", res64(A), res64(B));
  }
  return ok;
}

// ---- ProofSet ----

ProofSet::ProofSet(u64 E, u32 power)
  : E{E}, power{power} {

  assert(E & 1); // E is supposed to be prime
  if (power <= 0 || power > 13) {
    log("Invalid proof power: %u\n", power);
    throw "Invalid proof power";
  }

  fs::create_directories(proofPath(E));

  rebuildPoints();
}

void ProofSet::rebuildPoints() {
  points.clear();
  points.reserve((1u << power) + 1);
  points.push_back(0);
  u32 p;
  u64 span;
  for (p = 0, span = (E + 1) / 2; p < power; ++p, span = (span + 1) / 2) {
    for (u32 i = 0, end = u32(points.size()); i < end; ++i) {
      points.push_back(points[i] + span);
    }
  }

  assert(u32(points.size()) == (1u << power));
  assert(points.front() == 0);

  points.front() = E;
  std::ranges::sort(points);

  assert(u32(points.size()) == (1u << power));
  assert(points.back() == E);

  points.push_back(u64(-1LL)); // guard element
  cacheIt = points.begin();

  for ([[maybe_unused]] u64 const p : points) {
    assert(p > E || isInPoints(E, power, p));
  }
}

void ProofSet::reducePower() {
  assert(power > 0);
  --power;
  rebuildPoints();
}

bool ProofSet::isInPoints(u64 E, u32 power, u64 k) {
  if (k == E) { return true; } // special-case E
  u64 start = 0;
  u32 p;
  u64 span;
  for (p = 0, span = (E + 1) / 2; p < power; ++p, span = (span + 1) / 2) {
    assert(k >= start);
    if (k > start + span) {
      start += span;
    } else if (k == start + span) {
      return true;
    }
  }
  return false;
}

bool ProofSet::canDo(u64 E, u32 power, u64 currentK) {
  assert(power > 0 && power <= 13);
  return ProofSet{E, power}.isValidTo(currentK);
}

u32 ProofSet::bestPower(u64 E) {
  // Best proof powers assuming no disk space concern.
  // We increment power by 1 for each fourfold increase of the exponent.
  // The values below produce power=10 at wavefront, and power=11 at 100Mdigits:
  // power=10 from 60M to 240M, power=11 from 240M up.

  assert(E > 0);
  // log2(x)/2 is log4(x)
  int power = int(10 + floor(log2(double(E) / 60e6) / 2));
  if (power > 13) power = 13;
  assert(power >= 2);
  return power;
}

double ProofSet::diskUsageGB(u64 E, u32 power) {
  //  -3 because convert exponent bits to bytes
  // -30 because convert bytes to GB
  // +power because needs 2^power residues for proof generation
  // and 5% on top
  return power ? ldexp(E, -33 + int(power)) * 1.05 : 0.0;
}

u32 ProofSet::effectivePower(u64 E, u32 power, u64 currentK) {
  for (u32 p = power; p > 0; --p) {
    // log("validating proof residues for power %u\n", p);
    if (canDo(E, p, currentK)) { return p; }
  }
  return 0;
}
    
bool ProofSet::fileExists(u64 k) const {
  return File::size(proofPath(E) / to_string(k)) == (E / 32 + 2) * 4;
}

bool ProofSet::isValidTo(u64 limitK) const {
  auto it = std::ranges::upper_bound(points, limitK);

  if (it == points.begin()) {
    return true;
  }

  --it;
  try {
    load(*it);
  } catch (...) {
    return false;
  }

  while (it != points.begin()) {
    if (!fileExists(*--it)) { return false; }
  }
  
  return true;
}

u64 ProofSet::next(u64 k) const {
  if (*cacheIt <= k || (cacheIt > points.begin() && *prev(cacheIt) > k)) {
    cacheIt = std::ranges::upper_bound(points, k);
  }
  return *cacheIt;
}

void ProofSet::save(u64 E, [[maybe_unused]] u32 power, u64 k, const Words& words) {
  assert(k && k <= E);
  assert(isInPoints(E, power, k));

  fs::path const path = proofPath(E) / to_string(k);

  // Write the point and read it back, in release builds too: a write can fail after fwrite() returned (e.g. the
  // disk fills up when the buffer is flushed on close), and a bad point would otherwise only show at proof time.
  // One retry covers a transient failure; a second failure is reported to the caller, which must not let the
  // PRP test continue past this iteration with a missing proof residue.
  for (int attempt = 1; ; ++attempt) {
    string why;
    try {
      File::openWrite(path).writeChecked(words);
      if (load(E, power, k) == words) { return; }
      why = "read back differs";
    } catch (const FileError& e) {
      why = e.what();
    } catch (const fs::filesystem_error& e) {
      why = e.what();
    }
    log("Proof point %" PRIu64 " of %" PRIu64 " could not be written to '%s' (%s)%s\n",
        k, E, path.string().c_str(), why.c_str(), attempt == 1 ? ", retrying" : "");
    if (attempt == 2) { throw WriteError{path.string()}; }
  }
}

Words ProofSet::load(u64 E, [[maybe_unused]] u32 power, u64 k) {
  assert(k && k <= E);
  assert(isInPoints(E, power, k));
  return File::openReadThrow(proofPath(E) / to_string(k)).readChecked<u32>(E/32 + 1);
}

std::pair<Proof, vector<u64>> ProofSet::computeProof(Gpu *gpu) const {
  Words B = load(E);
  Words const A = makeWords(E, 3);

  vector<Words> middles;
  vector<u64> hashes;
  middles.reserve(power);
  hashes.reserve(power);

  auto hash = proof::hashWords(E, B);

  vector<Buffer<Word>> bufVect = gpu->makeBufVector(power);

  // The points in the order the loop below takes them, level after level.  Each is read from disk (and its CRC checked) on another
  // thread while this one hands the one before it to the GPU:  without that, after each even i (no expMul queued) the GPU waited for
  // the disk, 2^(power - 1) times in a proof.  The loads do not depend on the hashes, so they run ahead across the levels too.
  vector<u64> order;
  for (u32 p = 0; p < power; ++p) {
    u32 const s = (1u << (power - p - 1));
    for (u32 i = 0; i < (1u << p); ++i) { order.push_back(points[s * (i * 2 + 1) - 1]); }
  }
  size_t nextLoad = 0;
  LogLink const link = logLink();      // a load's log lines (a missing file, a CRC mismatch) go to this worker's log, with its context
  auto const loadNext = [&] {
    u64 const k = order[nextLoad++];
    return std::async(std::launch::async, [this, k, link] { LogLinkScope const logScope{link}; return load(k); });
  };
  std::future<Words> pending;
  if (!order.empty()) { pending = loadNext(); }

  for (u32 p = 0; p < power; ++p) {
    auto bufIt = bufVect.begin();
    assert(p == hashes.size());
    for (u32 i = 0; i < (1u << p); ++i) {
      Words const w = pending.get();
      if (nextLoad < order.size()) { pending = loadNext(); }
      gpu->writeIn(*bufIt++, w);
      for (u32 k = 0, trailingOnes = u32(std::countr_one(i)); k < trailingOnes; ++k) {
        assert(k <= p - 1);
        --bufIt;
        u64 const h = hashes[p - 1 - k];
        gpu->expMul(*(bufIt - 1), h, *bufIt);
      }
    }
    assert(bufIt == bufVect.begin() + 1);
    Words const w = gpu->readAndCompress(bufVect.front());
    if (w.empty()) { throw "Read ZERO during proof generation"; }
    middles.push_back(w);
    hash = proof::hashWords(E, hash, middles.back());
    hashes.push_back(hash[0]);

    log("proof [%u] : M %016" PRIx64 ", h %016" PRIx64 "\n", p, res64(middles.back()), hashes.back());
  }
  return {Proof{.E=E, .B=std::move(B), .middles=std::move(middles)}, hashes};
}
