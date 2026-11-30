// Copyright (C) Mihai Preda

#include "common.h"

#include <filesystem>

inline fs::path operator+(fs::path p, const std::string& tail) {
  p += tail;
  return p;
}

u64 fileSize(const fs::path& path);

void fancyRename(const fs::path& src, const fs::path& dst);

bool deleteLine(const fs::path& path, const string& targetLine, u64 initialSize = 0);

// Append a newline-ended line to a text file.  A file whose last line has no newline (hand-edited) gets one first, so that the
// line is not glued to it.
void appendLine(const fs::path& path, const string& line);
