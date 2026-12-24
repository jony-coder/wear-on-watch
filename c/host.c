/* Runs the engine on this computer: reads raw float32 windows from stdin, writes logits to stdout. */
#include <stdio.h>
#include "engine.h"
#include "model.h"

int main(void) {
  static float raw[SAMPLES * CHANNELS];
  int32_t logits[CLASSES];
  while (fread(raw, sizeof raw, 1, stdin) == 1) {
    har_predict(raw, logits);
    fwrite(logits, sizeof logits, 1, stdout);
  }
  return 0;
}
