/* The compiler may turn loops into these calls; on a bare watch there is no C library to supply them. */
#include <stddef.h>
__attribute__((no_builtin)) void *memset(void *d, int v, size_t n) {
  volatile unsigned char *p = d; while (n--) *p++ = (unsigned char)v; return d;
}
__attribute__((no_builtin)) void *memcpy(void *d, const void *s, size_t n) {
  volatile unsigned char *p = d; const unsigned char *q = s; while (n--) *p++ = *q++; return d;
}
