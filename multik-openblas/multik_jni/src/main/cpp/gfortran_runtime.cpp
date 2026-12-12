#include <cstddef>
#include <cstring>

#if defined(_WIN32)
#define MK_HIDDEN_USED __attribute__((used))
#else
#define MK_HIDDEN_USED __attribute__((used, visibility("hidden")))
#endif

// Called by OpenBLAS's gfortran-compiled LAPACK; defined here so that linking does not need libgfortran.
extern "C" MK_HIDDEN_USED void _gfortran_concat_string(size_t destlen, char *dest,
                                                       size_t len1, const char *s1,
                                                       size_t len2, const char *s2) {
  if (len1 >= destlen) {
    std::memcpy(dest, s1, destlen);
    return;
  }
  std::memcpy(dest, s1, len1);
  dest += len1;
  destlen -= len1;
  if (len2 >= destlen) {
    std::memcpy(dest, s2, destlen);
    return;
  }
  std::memcpy(dest, s2, len2);
  std::memset(dest + len2, ' ', destlen - len2);
}
