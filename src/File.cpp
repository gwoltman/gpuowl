// Copyright (C) Mihai Preda

#include "File.h"
#include <cerrno>
#include <filesystem>
#include <system_error>
#include <utility>

using namespace std;

File::File(const std::filesystem::path& path, const string& mode, bool throwOnError)
  : readOnly{mode == "rb"}, name{path.string()} {
  assert(readOnly || throwOnError);

  f = fopen(name.c_str(), mode.c_str());
  if (!f && throwOnError) {
    error_code const ec{errno, generic_category()};     // before log(), which may change errno
    log("Can't open '%s' (mode '%s'): %s\n", name.c_str(), mode.c_str(), ec.message().c_str());
    throw(fs::filesystem_error("can't open file"s, path, ec));
  }

  if (mode == "ab") {
    assert(f);
//#if HAS_SETLINEBUF
//    setlinebuf(f);
//#endif
    // tdulcet's suggested portable replacement for the lines above
    setvbuf(f, nullptr, _IONBF, 0);
  }
}

File::~File() {
  if (!f) { return; }

  if (!readOnly) { datasync(); }

  fclose(f);
  f = nullptr;
}

u64 File::size(const fs::path &name) {
  error_code dummy;
  return filesystem::file_size(name, dummy);
}

File& File::operator=(File&& other)  noexcept {
  assert(this != &other);
  this->~File();
  new (this) File(std::move(other));
  return *this;
}
