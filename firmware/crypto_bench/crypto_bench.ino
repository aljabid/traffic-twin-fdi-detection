#include <uECC.h>
#include <Crypto.h>
#include <SHA256.h>

const uECC_Curve_t* curve = uECC_secp256r1();
uint8_t privateKey[32], publicKey[64], digest[32], signature[64], message[64];
unsigned int failures;

static int rng(uint8_t* dest, unsigned size) {
  while (size--) { uint8_t v = 0; for (int i = 0; i < 8; i++) v = (v << 1) ^ (analogRead(A5) & 1) ^ (micros() & 1) ^ random(2); *dest++ = v; }
  return 1;
}

void report(const char* op, int runs, unsigned long total, unsigned long mn, unsigned long mx) {
  Serial.print("R,"); Serial.print(op); Serial.print(','); Serial.print(runs); Serial.print(',');
  Serial.print(total / 1000.0 / runs, 3); Serial.print(','); Serial.print(mn / 1000.0, 3); Serial.print(','); Serial.println(mx / 1000.0, 3);
}

template <typename F> bool bench(const char* op, int runs, F f) {
  unsigned long total = 0, mn = 0xFFFFFFFF, mx = 0;
  int ok = 0;
  for (int i = 0; i < runs; i++) {
    unsigned long t = micros(); bool valid = f(); unsigned long d = micros() - t;
    if (!valid) continue;
    ok++; total += d; if (d < mn) mn = d; if (d > mx) mx = d;
  }
  if (ok < runs) {
    failures += runs - ok;
    Serial.print("FAIL,"); Serial.print(op); Serial.print(','); Serial.print(runs - ok); Serial.print(','); Serial.println(runs);
  }
  if (ok > 0) report(op, ok, total, mn, mx);
  return ok == runs;
}

bool skip(const char* op) {
  Serial.print("SKIP,"); Serial.println(op);
  failures++;
  return false;
}

void setup() {
  Serial.begin(115200);
  randomSeed(analogRead(A5));
  uECC_set_rng(&rng);
  for (int i = 0; i < 64; i++) message[i] = i * 7 + 3;
  Serial.println("# crypto bench start");
  bench("sha256_64B", 1000, [] { SHA256 h; h.update(message, 64); h.finalize(digest, 32); return true; });
  bench("hmac_sha256_64B", 1000, [] { SHA256 h; uint8_t key[32] = {1}; h.resetHMAC(key, 32); h.update(message, 64); h.finalizeHMAC(key, 32, digest, 32); return true; });
  bool ready = bench("ecdsa_p256_keygen", 5, [] { return uECC_make_key(publicKey, privateKey, curve) == 1; });
  { SHA256 h; h.update(message, 64); h.finalize(digest, 32); }
  ready = ready ? bench("ecdsa_p256_sign", 20, [] { return uECC_sign(privateKey, digest, 32, signature, curve) == 1; }) : skip("ecdsa_p256_sign");
  if (ready) bench("ecdsa_p256_verify", 20, [] { return uECC_verify(publicKey, digest, 32, signature, curve) == 1; });
  else skip("ecdsa_p256_verify");
  Serial.print("# crypto bench done, failures "); Serial.println(failures);
}

void loop() {}
