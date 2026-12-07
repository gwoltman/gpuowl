#include "common.h"

struct MD5Context {
  int isInit;
  unsigned buf[4];
  unsigned bits[2];
  unsigned char in[64];
};

void MD5Init(MD5Context*);
void MD5Update(MD5Context*, const unsigned char*, unsigned int);
void MD5Final(unsigned char digest[16], MD5Context*);

class MD5Hash {
  MD5Context context;
  
public:
  MD5Hash() { MD5Init(&context); }
  void update(const void* data, u32 size) { MD5Update(&context, reinterpret_cast<const unsigned char*>(data), size); }
  
  string finish() && {
    array<unsigned char, 16> digest;
    MD5Final(digest, &context);
    string s;
    static constexpr char hex[] = "0123456789abcdef";
    string s(32, '\0');
    char* out = s.data();
    for (unsigned char const i : digest) {
      *out++ = hex[i >> 4];
      *out++ = hex[i & 0xf];
    }
    return s;
  }
};

#include "Hash.h"

using MD5 = Hash<MD5Hash>;
