#include <mbedtls/sha256.h>
#include <mbedtls/md.h>
#include <mbedtls/ecdsa.h>
#include <esp_random.h>
#include <esp_heap_caps.h>
extern "C" {
#include "src/mlkem768/api.h"
#include "src/mldsa65/api.h"
}

const uint32_t TASK_STACK = 104 * 1024;
const int DSA_SIGNS = 1000;
uint8_t message[64], digest[32], hmacKey[32];
SemaphoreHandle_t groupDone;
uint32_t peakStack;
uint32_t failures;
uint32_t* cycleTimes;
StaticTask_t taskBuffer;
StackType_t* taskStack;

void out(const char* fmt, ...) {
  char buf[192];
  va_list args;
  va_start(args, fmt);
  vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  Serial.print(buf);
}

static int rng(void*, unsigned char* out, size_t n) { esp_fill_random(out, n); return 0; }

static int cmp(const void* a, const void* b) {
  uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
  return (x > y) - (x < y);
}

void report(const char* op, int runs, int attempts) {
  if (runs < attempts) out("FAIL,%s,%d,%d\n", op, attempts - runs, attempts);
  failures += attempts - runs;
  if (runs == 0) return;
  uint64_t total = 0;
  for (int i = 0; i < runs; i++) total += cycleTimes[i];
  qsort(cycleTimes, runs, sizeof(uint32_t), cmp);
  int p99 = (99 * (runs - 1) + 50) / 100;
  out("R,%s,%d,%lu,%lu,%lu,%lu,%lu\n", op, runs, (unsigned long)(total / runs), (unsigned long)cycleTimes[0],
      (unsigned long)cycleTimes[runs - 1], (unsigned long)cycleTimes[runs / 2], (unsigned long)cycleTimes[p99]);
}

template <typename P, typename F, typename C> bool bench(const char* op, int runs, P prepare, F f, C check) {
  int ok = 0;
  for (int i = 0; i < runs; i++) {
    prepare();
    uint32_t t = ESP.getCycleCount();
    int result = f();
    uint32_t elapsed = ESP.getCycleCount() - t;
    if (result == 0 && check()) cycleTimes[ok++] = elapsed;
    if (i % 50 == 49) vTaskDelay(1);
  }
  report(op, ok, runs);
  return ok == runs;
}

template <typename F> bool bench(const char* op, int runs, F f) {
  return bench(op, runs, [] {}, f, [] { return true; });
}

bool skip(const char* op) {
  out("SKIP,%s\n", op);
  failures++;
  return false;
}

void groupSymmetric() {
  bench("sha256_64B", 1000, [] { return mbedtls_sha256(message, 64, digest, 0); });
  const mbedtls_md_info_t* md = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
  if (md == NULL) { skip("hmac_sha256_64B"); return; }
  bench("hmac_sha256_64B", 1000, [md] { return mbedtls_md_hmac(md, hmacKey, 32, message, 64, digest); });
}

void groupEcdsa() {
  mbedtls_ecdsa_context ctx;
  mbedtls_ecdsa_init(&ctx);
  static uint8_t sig[MBEDTLS_ECDSA_MAX_LEN];
  static size_t sigLen;
  bool ready = bench("ecdsa_p256_keygen", 20, [&ctx] { mbedtls_ecdsa_free(&ctx); mbedtls_ecdsa_init(&ctx);
                                                        return mbedtls_ecdsa_genkey(&ctx, MBEDTLS_ECP_DP_SECP256R1, rng, NULL); });
  ready = ready && mbedtls_sha256(message, 64, digest, 0) == 0;
  ready = ready ? bench("ecdsa_p256_sign", 200, [&ctx] { return mbedtls_ecdsa_write_signature(&ctx, MBEDTLS_MD_SHA256, digest, 32, sig,
                                                                                              sizeof(sig), &sigLen, rng, NULL); })
                : skip("ecdsa_p256_sign");
  if (ready) bench("ecdsa_p256_verify", 200, [&ctx] { return mbedtls_ecdsa_read_signature(&ctx, digest, 32, sig, sigLen); });
  else skip("ecdsa_p256_verify");
  mbedtls_ecdsa_free(&ctx);
}

void groupMlKem() {
  static uint8_t pk[PQCLEAN_MLKEM768_CLEAN_CRYPTO_PUBLICKEYBYTES], sk[PQCLEAN_MLKEM768_CLEAN_CRYPTO_SECRETKEYBYTES],
      ct[PQCLEAN_MLKEM768_CLEAN_CRYPTO_CIPHERTEXTBYTES], ss1[32], ss2[32];
  bool ready = bench("mlkem768_keygen", 1000, [] { return PQCLEAN_MLKEM768_CLEAN_crypto_kem_keypair(pk, sk); });
  ready = ready ? bench("mlkem768_encaps", 1000, [] { return PQCLEAN_MLKEM768_CLEAN_crypto_kem_enc(ct, ss1, pk); })
                : skip("mlkem768_encaps");
  if (ready) bench("mlkem768_decaps", 1000, [] { memset(ss2, 0, 32); },
                   [] { return PQCLEAN_MLKEM768_CLEAN_crypto_kem_dec(ss2, ct, sk); },
                   [] { return memcmp(ss1, ss2, 32) == 0; });
  else skip("mlkem768_decaps");
}

void groupMlDsa() {
  static uint8_t pk[PQCLEAN_MLDSA65_CLEAN_CRYPTO_PUBLICKEYBYTES], sk[PQCLEAN_MLDSA65_CLEAN_CRYPTO_SECRETKEYBYTES],
      sig[PQCLEAN_MLDSA65_CLEAN_CRYPTO_BYTES];
  static size_t sigLen;
  bool ready = bench("mldsa65_keygen", 100, [] { return PQCLEAN_MLDSA65_CLEAN_crypto_sign_keypair(pk, sk); });
  if (ready) {
    ready = bench("mldsa65_sign", DSA_SIGNS, [] { esp_fill_random(message, 64); },
                  [] { return PQCLEAN_MLDSA65_CLEAN_crypto_sign_signature(sig, &sigLen, message, 64, sk); },
                  [] { return PQCLEAN_MLDSA65_CLEAN_crypto_sign_verify(sig, sigLen, message, 64, pk) == 0; });
    if (ready) for (int i = 0; i < DSA_SIGNS; i++) out("S,%d,%lu\n", i, (unsigned long)cycleTimes[i]);
  } else {
    skip("mldsa65_sign");
  }
  if (ready) bench("mldsa65_verify", 1000, [] { return PQCLEAN_MLDSA65_CLEAN_crypto_sign_verify(sig, sigLen, message, 64, pk); });
  else skip("mldsa65_verify");
}

void (*currentGroup)();

void groupTask(void*) {
  currentGroup();
  peakStack = TASK_STACK - uxTaskGetStackHighWaterMark(NULL);
  xSemaphoreGive(groupDone);
  vTaskDelete(NULL);
}

void runGroup(const char* name, void (*g)()) {
  currentGroup = g;
  if (xTaskCreateStaticPinnedToCore(groupTask, name, TASK_STACK, NULL, 1, taskStack, &taskBuffer, 1) == NULL) {
    skip(name);
    return;
  }
  xSemaphoreTake(groupDone, portMAX_DELAY);
  delay(200);
  out("STACK,%s,%u\n", name, peakStack);
}

void setup() {
  Serial.begin(115200);
  delay(2000);
  groupDone = xSemaphoreCreateBinary();
  taskStack = (StackType_t*)heap_caps_malloc(TASK_STACK, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  cycleTimes = (uint32_t*)malloc(DSA_SIGNS * sizeof(uint32_t));
  if (groupDone == NULL || taskStack == NULL || cycleTimes == NULL) {
    out("ERROR,out of memory: semaphore %d, stack %d, timings %d\n", groupDone != NULL, taskStack != NULL,
        cycleTimes != NULL);
    if (groupDone != NULL) vSemaphoreDelete(groupDone);
    heap_caps_free(taskStack);
    free(cycleTimes);
    return;
  }
  for (int i = 0; i < 64; i++) message[i] = i * 7 + 3;
  for (int i = 0; i < 32; i++) hmacKey[i] = i + 1;
  out("# crypto bench start: %s rev %d, %u MHz, free heap %u, largest block %u\n", ESP.getChipModel(),
                ESP.getChipRevision(), getCpuFrequencyMhz(), ESP.getFreeHeap(),
                heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  out("CLOCK,%u\n", getCpuFrequencyMhz());
  runGroup("symmetric", groupSymmetric);
  runGroup("ecdsa", groupEcdsa);
  runGroup("mlkem768", groupMlKem);
  runGroup("mldsa65", groupMlDsa);
  out("# min free heap %u\n", ESP.getMinFreeHeap());
  out("# crypto bench done, failures %lu\n", (unsigned long)failures);
}

void loop() { delay(1000); }
