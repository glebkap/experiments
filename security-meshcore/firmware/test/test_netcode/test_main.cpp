// Строки «код сети» и «секретный ключ сети».
#include <unity.h>

#include <string.h>

#include "netcode.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static NetCode sample() {
  NetCode c;
  for (int i = 0; i < 32; i++) c.base_pub[i] = (uint8_t)(i * 7 + 3);
  c.freq_khz = 868950; c.bw_hz100 = 1250; c.sf = 9; c.cr = 5; c.tx_dbm = 14;
  return c;
}

// Независимый кодировщик base32 для сборки «чужих» строк в тестах.
static void b32(const uint8_t* d, size_t n, char* out) {
  static const char A[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
  uint32_t acc = 0; int bits = 0; size_t o = 0;
  for (size_t i = 0; i < n; i++) {
    acc = (acc << 8) | d[i]; bits += 8;
    while (bits >= 5) { out[o++] = A[(acc >> (bits - 5)) & 31]; bits -= 5; }
  }
  if (bits > 0) out[o++] = A[(acc << (5 - bits)) & 31];
  out[o] = 0;
}

// Двоичный код сети с произвольными полями и верной CRC -> строка SMN1-…
static void rawNetString(uint8_t sf, uint8_t cr, char* out) {
  NetCode c = sample();
  uint8_t b[43];
  memcpy(b, c.base_pub, 32);
  b[32] = c.freq_khz & 0xFF; b[33] = (c.freq_khz >> 8) & 0xFF;
  b[34] = (c.freq_khz >> 16) & 0xFF; b[35] = (c.freq_khz >> 24) & 0xFF;
  b[36] = c.bw_hz100 & 0xFF; b[37] = c.bw_hz100 >> 8;
  b[38] = sf; b[39] = cr; b[40] = (uint8_t)c.tx_dbm;
  uint16_t crc = crc16Ccitt(b, 41);
  b[41] = crc & 0xFF; b[42] = crc >> 8;
  strcpy(out, "SMN1-");
  b32(b, 43, out + 5);
}

void test_crc_check_value() {
  TEST_ASSERT_EQUAL_HEX16(0x29B1, crc16Ccitt((const uint8_t*)"123456789", 9));
}

void test_roundtrip() {
  NetCode c = sample(), r;
  char s[128];
  size_t n = formatNetCode(c, s, sizeof s);
  TEST_ASSERT_EQUAL(kNetCodeStrLen, n);
  TEST_ASSERT_EQUAL(n, strlen(s));
  TEST_ASSERT_EQUAL_INT(0, strncmp(s, "SMN1-", 5));
  memset(&r, 0, sizeof r);
  TEST_ASSERT_TRUE(parseNetCode(s, &r));
  TEST_ASSERT_EQUAL_MEMORY(c.base_pub, r.base_pub, 32);
  TEST_ASSERT_EQUAL_UINT32(868950, r.freq_khz);
  TEST_ASSERT_EQUAL_UINT16(1250, r.bw_hz100);
  TEST_ASSERT_EQUAL_UINT8(9, r.sf);
  TEST_ASSERT_EQUAL_UINT8(5, r.cr);
  TEST_ASSERT_EQUAL_INT8(14, r.tx_dbm);
}

void test_negative_tx_roundtrip() {
  NetCode c = sample(), r;
  c.tx_dbm = -9;
  char s[128];
  TEST_ASSERT_TRUE(formatNetCode(c, s, sizeof s) > 0);
  TEST_ASSERT_TRUE(parseNetCode(s, &r));
  TEST_ASSERT_EQUAL_INT8(-9, r.tx_dbm);
}

void test_typo_rejected() {
  NetCode c = sample(), r;
  char s[128];
  formatNetCode(c, s, sizeof s);
  for (size_t i = 5; i < strlen(s); i++) {
    char t[128]; strcpy(t, s);
    t[i] = (t[i] == 'A') ? 'B' : 'A';
    TEST_ASSERT_FALSE(parseNetCode(t, &r));
  }
}

void test_lowercase_and_spaces_accepted() {
  NetCode c = sample(), r;
  char s[128], t[256];
  formatNetCode(c, s, sizeof s);
  size_t o = 0;
  t[o++] = ' '; t[o++] = '\t';
  for (size_t i = 0; s[i]; i++) {
    char ch = s[i];
    if (i >= 5) { if (ch >= 'A' && ch <= 'Z') ch = (char)(ch + 32); }
    else if (i == 1) ch = 'm';   // префикс без учёта регистра
    t[o++] = ch;
    if (i >= 5 && (i - 5) % 5 == 4) t[o++] = (i % 2) ? ' ' : '-';
  }
  t[o++] = '\n'; t[o] = 0;
  TEST_ASSERT_TRUE(parseNetCode(t, &r));
  TEST_ASSERT_EQUAL_MEMORY(c.base_pub, r.base_pub, 32);
  TEST_ASSERT_EQUAL_UINT32(868950, r.freq_khz);
}

void test_wrong_prefix_rejected() {
  uint8_t priv[32]; for (int i = 0; i < 32; i++) priv[i] = (uint8_t)i;
  char s[128]; NetCode r;
  TEST_ASSERT_TRUE(formatSecret(priv, s, sizeof s) > 0);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  NetCode c = sample(); uint8_t p2[32];
  formatNetCode(c, s, sizeof s);
  TEST_ASSERT_FALSE(parseSecret(s, p2));
}

void test_out_of_range_rejected() {
  char s[128]; NetCode r;
  rawNetString(9, 5, s);
  TEST_ASSERT_TRUE(parseNetCode(s, &r));       // контроль: сборка верна
  rawNetString(13, 5, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  rawNetString(4, 5, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  rawNetString(9, 9, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  rawNetString(9, 4, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
}

void test_format_rejects_out_of_range_fields() {
  char s[128];
  NetCode c = sample(); c.sf = 13;
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));
  c = sample(); c.cr = 4;
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));
  c = sample(); c.bw_hz100 = 1000;
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));
  c = sample(); c.freq_khz = 100000;
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));
  c = sample(); c.freq_khz = 960001;
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));
}

void test_bad_input_shapes() {
  NetCode r; char s[128];
  NetCode c = sample();
  formatNetCode(c, s, sizeof s);
  TEST_ASSERT_FALSE(parseNetCode(nullptr, &r));
  TEST_ASSERT_FALSE(parseNetCode("", &r));
  TEST_ASSERT_FALSE(parseNetCode("SMN1-", &r));
  char t[160];
  strcpy(t, s); t[strlen(t) - 1] = 0;          // короче
  TEST_ASSERT_FALSE(parseNetCode(t, &r));
  strcpy(t, s); strcat(t, "A");                // длиннее
  TEST_ASSERT_FALSE(parseNetCode(t, &r));
  strcpy(t, s); t[10] = '1';                   // символ вне алфавита
  TEST_ASSERT_FALSE(parseNetCode(t, &r));
  strcpy(t, s); t[10] = '!';
  TEST_ASSERT_FALSE(parseNetCode(t, &r));
  strcpy(t, s); t[strlen(t) - 1] = (t[strlen(t) - 1] == 'A') ? 'B' : 'A';   // ненулевые хвостовые биты / CRC
  TEST_ASSERT_FALSE(parseNetCode(t, &r));
}

void test_secret_roundtrip() {
  uint8_t p[32], q[32]; char s[128];
  for (int i = 0; i < 32; i++) p[i] = (uint8_t)(255 - i * 5);
  size_t n = formatSecret(p, s, sizeof s);
  TEST_ASSERT_EQUAL(kSecretStrLen, n);
  TEST_ASSERT_EQUAL_INT(0, strncmp(s, "SMS1-", 5));
  memset(q, 0, 32);
  TEST_ASSERT_TRUE(parseSecret(s, q));
  TEST_ASSERT_EQUAL_MEMORY(p, q, 32);
  s[20] = (s[20] == 'A') ? 'B' : 'A';
  TEST_ASSERT_FALSE(parseSecret(s, q));
}

void test_small_buffer_returns_zero() {
  NetCode c = sample(); char s[128];
  uint8_t p[32] = {1};
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, kNetCodeStrLen));       // нет места под NUL
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, 0));
  TEST_ASSERT_EQUAL(kNetCodeStrLen, formatNetCode(c, s, kNetCodeStrLen + 1));
  TEST_ASSERT_EQUAL(0, formatSecret(p, s, kSecretStrLen));
  TEST_ASSERT_EQUAL(kSecretStrLen, formatSecret(p, s, kSecretStrLen + 1));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_crc_check_value);
  RUN_TEST(test_roundtrip);
  RUN_TEST(test_negative_tx_roundtrip);
  RUN_TEST(test_typo_rejected);
  RUN_TEST(test_lowercase_and_spaces_accepted);
  RUN_TEST(test_wrong_prefix_rejected);
  RUN_TEST(test_out_of_range_rejected);
  RUN_TEST(test_format_rejects_out_of_range_fields);
  RUN_TEST(test_bad_input_shapes);
  RUN_TEST(test_secret_roundtrip);
  RUN_TEST(test_small_buffer_returns_zero);
  return UNITY_END();
}
