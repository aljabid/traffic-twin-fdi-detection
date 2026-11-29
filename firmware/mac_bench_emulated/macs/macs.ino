#include <Crypto.h>
#include <SHA256.h>
#include <BLAKE2s.h>
#include <AES.h>
#include <OMAC.h>
#include <string.h>

uint8_t message[64], digest[32], key[32] = {1};
const int RUNS = 50;

void setup() {
  for (int i = 0; i < 64; i++) message[i] = i * 7 + 3;
  DDRB = 0xFF;
  PORTB = 1;
  for (int r = 0; r < RUNS; r++) { SHA256 h; h.update(message, 64); h.finalize(digest, 32); }
  PORTB = 0;
  PORTB = 2;
  for (int r = 0; r < RUNS; r++) { SHA256 h; h.resetHMAC(key, 32); h.update(message, 64); h.finalizeHMAC(key, 32, digest, 32); }
  PORTB = 0;
  PORTB = 3;
  for (int r = 0; r < RUNS; r++) { BLAKE2s h; h.reset(key, 32, 16); h.update(message, 64); h.finalize(digest, 16); }
  PORTB = 0;
  PORTB = 4;
  for (int r = 0; r < RUNS; r++) {
    AES128 aes; OMAC omac; omac.setBlockCipher(&aes); aes.setKey(key, 16);
    omac.initFirst(digest); omac.update(digest, message, 64); omac.finalize(digest);
  }
  PORTB = 0;
  PORTB = 0xFF;
}
void loop() {}
