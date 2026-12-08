#include <Preferences.h>
#include <mbedtls/sha256.h>
#include <esp_timer.h>
extern "C" {
#include "src/mlkem768/api.h"
#include "src/mldsa65/api.h"
}

SET_LOOP_TASK_STACK_SIZE(96 * 1024);

#ifndef NODE_TX_PIN
#define NODE_TX_PIN 17
#endif
#ifndef NODE_RX_PIN
#define NODE_RX_PIN 16
#endif

static uint8_t dsaPublic[PQCLEAN_MLDSA65_CLEAN_CRYPTO_PUBLICKEYBYTES];
static uint8_t dsaSecret[PQCLEAN_MLDSA65_CLEAN_CRYPTO_SECRETKEYBYTES];
static uint8_t signature[PQCLEAN_MLDSA65_CLEAN_CRYPTO_BYTES];
static uint8_t kemPublic[PQCLEAN_MLKEM768_CLEAN_CRYPTO_PUBLICKEYBYTES];
static uint8_t ciphertext[PQCLEAN_MLKEM768_CLEAN_CRYPTO_CIPHERTEXTBYTES];
static uint8_t secret[PQCLEAN_MLKEM768_CLEAN_CRYPTO_BYTES];
static uint8_t signedText[160];
static char hexOut[2 * PQCLEAN_MLDSA65_CLEAN_CRYPTO_BYTES + 1];
Preferences store;

void toHex(const uint8_t* data, size_t n) {
  static const char digits[] = "0123456789abcdef";
  for (size_t i = 0; i < n; i++) { hexOut[2 * i] = digits[data[i] >> 4]; hexOut[2 * i + 1] = digits[data[i] & 15]; }
  hexOut[2 * n] = '\0';
}

bool fromHex(const String& text, uint8_t* out, size_t n) {
  if (text.length() != 2 * n) return false;
  for (size_t i = 0; i < n; i++) {
    char pair[3] = {text[2 * i], text[2 * i + 1], '\0'};
    char* end;
    out[i] = (uint8_t)strtoul(pair, &end, 16);
    if (*end != '\0') return false;
  }
  return true;
}

bool loadKeys() {
  store.begin("scs-pq", true);
  size_t a = store.getBytes("pk", dsaPublic, sizeof dsaPublic);
  size_t b = store.getBytes("sk", dsaSecret, sizeof dsaSecret);
  store.end();
  return a == sizeof dsaPublic && b == sizeof dsaSecret;
}

void makeKeys() {
  PQCLEAN_MLDSA65_CLEAN_crypto_sign_keypair(dsaPublic, dsaSecret);
  store.begin("scs-pq", false);
  store.putBytes("pk", dsaPublic, sizeof dsaPublic);
  store.putBytes("sk", dsaSecret, sizeof dsaSecret);
  store.end();
}

void handshake(const String& device, const String& session, const String& publicHex) {
  if (device.length() == 0 || device.length() > 15 || session.length() == 0 || session.length() > 10 ||
      !fromHex(publicHex, kemPublic, sizeof kemPublic)) {
    Serial.println("ERR,malformed");
    return;
  }
  if (!loadKeys()) { Serial.println("ERR,not provisioned"); return; }
  int64_t t0 = esp_timer_get_time();
  if (PQCLEAN_MLKEM768_CLEAN_crypto_kem_enc(ciphertext, secret, kemPublic) != 0) { Serial.println("ERR,kem"); return; }
  int64_t t1 = esp_timer_get_time();
  size_t n = 0;
  memcpy(signedText, "SCS-PQ1", 7); n = 7;
  memcpy(signedText + n, device.c_str(), device.length()); n += device.length();
  signedText[n++] = ',';
  memcpy(signedText + n, session.c_str(), session.length()); n += session.length();
  mbedtls_sha256(kemPublic, sizeof kemPublic, signedText + n, 0); n += 32;
  mbedtls_sha256(ciphertext, sizeof ciphertext, signedText + n, 0); n += 32;
  size_t signatureLength = 0;
  if (PQCLEAN_MLDSA65_CLEAN_crypto_sign_signature(signature, &signatureLength, signedText, n, dsaSecret) != 0) {
    Serial.println("ERR,sign");
    return;
  }
  int64_t t2 = esp_timer_get_time();
  uint8_t material[6 + sizeof secret + 32], key[32];
  memcpy(material, "SCS-K1", 6);
  memcpy(material + 6, secret, sizeof secret);
  mbedtls_sha256(signedText, n, material + 6 + sizeof secret, 0);
  mbedtls_sha256(material, sizeof material, key, 0);
  toHex(key, 16);
  Serial2.print("K,"); Serial2.print(session); Serial2.print(','); Serial2.println(hexOut);
  memset(secret, 0, sizeof secret); memset(material, 0, sizeof material); memset(key, 0, sizeof key);
  Serial.print("HS,");
  toHex(ciphertext, sizeof ciphertext); Serial.print(hexOut); Serial.print(',');
  toHex(signature, signatureLength); Serial.print(hexOut); Serial.print(',');
  Serial.print((long)(t1 - t0)); Serial.print(','); Serial.println((long)(t2 - t1));
}

void setup() {
  Serial.setRxBufferSize(4096);
  Serial.begin(115200);
  Serial.setTimeout(3000);
  Serial2.begin(115200, SERIAL_8N1, NODE_RX_PIN, NODE_TX_PIN);
  Serial.println("# pq session co-processor ready");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line == "P") {
    if (!loadKeys()) makeKeys();
    toHex(dsaPublic, sizeof dsaPublic);
    Serial.print("PK,"); Serial.println(hexOut);
  } else if (line.startsWith("H,")) {
    int a = line.indexOf(',', 2), b = a < 0 ? -1 : line.indexOf(',', a + 1);
    if (a < 0 || b < 0) { Serial.println("ERR,malformed"); return; }
    handshake(line.substring(2, a), line.substring(a + 1, b), line.substring(b + 1));
  } else if (line.length()) {
    Serial.println("ERR,unknown command");
  }
}
