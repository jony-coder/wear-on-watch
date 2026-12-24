#ifndef ENGINE_H
#define ENGINE_H
#include <stdint.h>

typedef struct {
  const int8_t *w;      /* [out][k][in]: `in` last, so the inner loop reads memory in order */
  const int32_t *b;
  const float *m;       /* rescale factor per filter */
  int in, out, stride;
} conv_t;

/* raw: samples x channels accelerometer values. logits: one int32 per class. Returns the class. */
int har_predict(const float *raw, int32_t *logits);
#endif
