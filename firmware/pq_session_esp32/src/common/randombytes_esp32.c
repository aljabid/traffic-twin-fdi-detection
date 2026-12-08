// PQClean randombytes() on the ESP32 hardware random number generator.
#include <esp_random.h>
#include "randombytes.h"

int randombytes(uint8_t *output, size_t n) {
    esp_fill_random(output, n);
    return 0;
}
