extern "C" {
#include "api.h"
int crypto_aead_encrypt(unsigned char* c, unsigned long long* clen, const unsigned char* m, unsigned long long mlen,
                        const unsigned char* ad, unsigned long long adlen, const unsigned char* nsec,
                        const unsigned char* npub, const unsigned char* k);
}
uint8_t message[64], tag[16], nonce[16] = {2}, key[16] = {1};
const int RUNS = 50;

void setup() {
  for (int i = 0; i < 64; i++) message[i] = i * 7 + 3;
  DDRB = 0xFF;
  unsigned long long clen;
  PORTB = 5;
  for (int r = 0; r < RUNS; r++) { crypto_aead_encrypt(tag, &clen, message, 0, message, 64, 0, nonce, key); }
  PORTB = 0;
  PORTB = 0xFF;
}
void loop() {}
