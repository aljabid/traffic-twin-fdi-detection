#include <Wire.h>
#include <SPI.h>
#include <RTClib.h>
#include <MFRC522.h>
#include <Keypad.h>
#include <LiquidCrystal.h>
#include <EEPROM.h>
extern "C" {
#include "api.h"
int crypto_aead_encrypt(unsigned char* c, unsigned long long* clen, const unsigned char* m, unsigned long long mlen,
                        const unsigned char* ad, unsigned long long adlen, const unsigned char* nsec,
                        const unsigned char* npub, const unsigned char* k);
}

// PLACEHOLDER. The key used on the bench in version 1.2.0 was published by mistake and is revoked.
// Choose a new random 16-byte key, keep it out of version control, and enter the same key in configs/bench_node_keys.json.
const uint8_t DEVICE_KEY[16] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
uint8_t sessionKey[16];
uint32_t session = 0, counter = 0;
bool keyed = true;
#ifdef SESSION_KEY_UART
char keyLine[64];
uint8_t keyLength = 0;
unsigned long lastWaiting = 0;

bool takeKey(const char* text) {
  if (strncmp(text, "K,", 2) != 0) return false;
  char* end;
  unsigned long next = strtoul(text + 2, &end, 10);
  if (*end != ',' || strlen(end + 1) != 32) return false;
  uint8_t fresh[16];
  for (int i = 0; i < 16; i++) {
    char pair[3] = {end[1 + 2 * i], end[2 + 2 * i], '\0'};
    char* stop;
    fresh[i] = (uint8_t)strtoul(pair, &stop, 16);
    if (*stop != '\0') return false;
  }
  memcpy(sessionKey, fresh, 16);
  session = next;
  counter = 0;
  keyed = true;
  return true;
}
#endif
unsigned long lastMacMicros = 0;
char line[112];

const uint8_t TRIG_PIN = 10, ECHO_PIN = 9;
const uint8_t LDR_PIN = A0;
const uint8_t BUZZER_PIN = 6, RED_LED = 13, GREEN_LED = 12;
const uint8_t RFID_SS = 53, RFID_RST = 5;
LiquidCrystal lcd(7, 8, 22, 24, 26, 28);
const byte ROWS = 4, COLS = 4;
char KEYS[ROWS][COLS] = {{'1','2','3','A'}, {'4','5','6','B'}, {'7','8','9','C'}, {'*','0','#','D'}};
byte ROW_PINS[ROWS] = {30, 32, 34, 36};
byte COL_PINS[COLS] = {38, 40, 42, 44};
Keypad keypad = Keypad(makeKeymap(KEYS), ROW_PINS, COL_PINS, ROWS, COLS);
RTC_DS1307 rtc;
MFRC522 rfid(RFID_SS, RFID_RST);

const unsigned long PERIOD_MS = 100;
const int LDR_SHADOW_MARGIN = 120;
float ldrBase = -1;
const float TIME_SHIFT_S = 5.0;

char deviceId[16] = "A1";
#ifndef SPOOF_ID
#define SPOOF_ID "FAKE"
#endif
const char FAKE_ID[] = SPOOF_ID;
int attack = 0;
bool rtcFound = false;
const unsigned long NO_RTC_EPOCH = 1760000000UL;
float lastDistance = -1;
unsigned long lastReport = 0, samples = 0, blocked = 0;

float readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW); delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH); delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  unsigned long echo = pulseIn(ECHO_PIN, HIGH, 30000UL);
  return echo == 0 ? -1.0 : echo * 0.0343 / 2.0;
}

void readCard() {
  if (!rfid.PICC_IsNewCardPresent() || !rfid.PICC_ReadCardSerial()) return;
  char buf[16]; buf[0] = '\0';
  for (byte i = 0; i < rfid.uid.size && i < 7; i++) {
    char hex[3]; sprintf(hex, "%02X", rfid.uid.uidByte[i]); strcat(buf, hex);
  }
  strncpy(deviceId, buf, sizeof(deviceId) - 1);
  rfid.PICC_HaltA();
  lcd.setCursor(0, 0); lcd.print("ID "); lcd.print(deviceId); lcd.print("      ");
}

void showAttack() {
  const char* names[] = {"genuine      ", "congestion   ", "clear road   ", "time shift   ", "identity     "};
  lcd.setCursor(0, 1); lcd.print("tx: "); lcd.print(names[attack]);
}

void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT); pinMode(ECHO_PIN, INPUT); pinMode(LDR_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT); pinMode(RED_LED, OUTPUT); pinMode(GREEN_LED, OUTPUT);
  lcd.begin(16, 2); lcd.print("SCS sensor node");
  Wire.begin();
  rtcFound = rtc.begin();
  if (!rtcFound) { lcd.setCursor(0, 1); lcd.print("RTC missing"); }
  else if (!rtc.isrunning()) rtc.adjust(DateTime(F(__DATE__), F(__TIME__)));
  SPI.begin(); rfid.PCD_Init();
  memcpy(sessionKey, DEVICE_KEY, 16);
  EEPROM.get(0, session);
  session += 1;
  EEPROM.put(0, session);
  Serial.print("# node ready, session "); Serial.println(session);
#ifdef SESSION_KEY_UART
  Serial1.begin(115200);
  keyed = false;
  lcd.setCursor(0, 0); lcd.print("wait PQ session ");
#endif
  showAttack();
}

void loop() {

  samples++;
  int light = analogRead(LDR_PIN);
  if (ldrBase < 0 || light < ldrBase) ldrBase = light;
  if (light > ldrBase + LDR_SHADOW_MARGIN) blocked++;
  else ldrBase += (light - ldrBase) * 0.0005;
  char key = keypad.getKey();
  if (key >= '0' && key <= '4') { attack = key - '0'; showAttack(); }
  readCard();
  while (Serial.available()) {
    char verdict = Serial.read();
    if (verdict >= '0' && verdict <= '4') { attack = verdict - '0'; showAttack(); }
    if (verdict == 'A') { digitalWrite(RED_LED, HIGH); digitalWrite(GREEN_LED, LOW); tone(BUZZER_PIN, 2000, 80);
                          lcd.setCursor(12, 0); lcd.print("ALRM"); }
    if (verdict == 'N') { digitalWrite(RED_LED, LOW); digitalWrite(GREEN_LED, HIGH); lcd.setCursor(12, 0); lcd.print("    "); }
  }

#ifdef SESSION_KEY_UART
  while (Serial1.available()) {
    char c = Serial1.read();
    if (c == '\r') continue;
    if (c == 'K') keyLength = 0;
    if (c != '\n') { if (keyLength < sizeof(keyLine) - 1) keyLine[keyLength++] = c; continue; }
    keyLine[keyLength] = '\0';
    keyLength = 0;
    if (takeKey(keyLine)) {
      Serial.print("# session key received, session "); Serial.println(session);
      lcd.setCursor(0, 0); lcd.print("PQ session ok   ");
    }
  }
#endif
  unsigned long now = millis();
  if (now - lastReport < PERIOD_MS) return;
#ifdef SESSION_KEY_UART
  if (!keyed) {
    if (now - lastWaiting > 2000) { Serial.println("# waiting for a session key"); lastWaiting = now; }
    return;
  }
#endif
  float dt = (lastReport == 0) ? PERIOD_MS / 1000.0 : (now - lastReport) / 1000.0;
  lastReport = now;

  float distance = readDistanceCm();
  if (distance < 0) distance = (lastDistance < 0) ? 0 : lastDistance;
  float speedKmh = (lastDistance < 0) ? 0 : fabs(distance - lastDistance) / dt * 0.036;
  lastDistance = distance;
  float occupancy = samples ? (float)blocked / samples : 0;
  samples = blocked = 0;
  unsigned long rtcSeconds = rtcFound ? rtc.now().unixtime() : NO_RTC_EPOCH + now / 1000UL;
  const char* id = deviceId;

  if (attack == 1) { speedKmh *= 0.2; occupancy = min(1.0f, occupancy + 0.45f); }
  if (attack == 2) { speedKmh += 3.0; occupancy = max(0.0f, occupancy - 0.35f); }
  if (attack == 3) { rtcSeconds += (unsigned long)TIME_SHIFT_S; }
  if (attack == 4) { id = FAKE_ID; }

  char p[12], v[12], o[12];
  dtostrf(distance, 1, 1, p); dtostrf(speedKmh, 1, 3, v); dtostrf(occupancy, 1, 3, o);
  counter++;
  int n = snprintf(line, sizeof(line), "T,%s,%lu,%lu,%s,%s,%s,%d,%lu,%lu", id, now, rtcSeconds, p, v, o, attack,
                   (unsigned long)session, (unsigned long)counter);
  uint8_t nonce[16] = {0}, tag[16];
  memcpy(nonce, &session, 4);
  memcpy(nonce + 8, &counter, 4);
  unsigned long long clen;
  unsigned long t0 = micros();
  crypto_aead_encrypt(tag, &clen, (const uint8_t*)line, 0, (const uint8_t*)line, n, 0, nonce, sessionKey);
  lastMacMicros = micros() - t0;
  Serial.print(line); Serial.print(',');
  for (int i = 0; i < 16; i++) { if (tag[i] < 16) Serial.print('0'); Serial.print(tag[i], HEX); }
  Serial.println();
  if (counter % 50 == 0) { Serial.print("# mac_us,"); Serial.println(lastMacMicros); }
}
