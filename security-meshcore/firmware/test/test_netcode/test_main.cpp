// Строки «код сети» и «секретный ключ сети».
#include <unity.h>

#include <initializer_list>
#include <stdio.h>
#include <string.h>

#include "netcode.h"
#include "noise_ik.h"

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
static void rawNet(uint32_t freq, uint16_t bw, uint8_t sf, uint8_t cr, char* out) {
  NetCode c = sample();
  uint8_t b[43];
  memcpy(b, c.base_pub, 32);
  b[32] = freq & 0xFF; b[33] = (freq >> 8) & 0xFF;
  b[34] = (freq >> 16) & 0xFF; b[35] = (freq >> 24) & 0xFF;
  b[36] = bw & 0xFF; b[37] = bw >> 8;
  b[38] = sf; b[39] = cr; b[40] = (uint8_t)c.tx_dbm;
  uint16_t crc = crc16Ccitt(b, 41);
  b[41] = crc & 0xFF; b[42] = crc >> 8;
  strcpy(out, "SMN1-");
  b32(b, 43, out + 5);
}

static void rawNetString(uint8_t sf, uint8_t cr, char* out) { rawNet(868950, 1250, sf, cr, out); }

// Символ base32 с установленным младшим битом (для неиспользуемых хвостовых битов).
static char setLowBit(char ch) {
  static const char A[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
  int v = (int)(strchr(A, ch) - A);
  return A[v | 1];
}

static void unhex(const char* h, uint8_t* out, size_t n) {
  for (size_t i = 0; i < n; i++) {
    unsigned v;
    sscanf(h + 2 * i, "%2x", &v);
    out[i] = (uint8_t)v;
  }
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
  r = {};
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

// Общие примеры с tools/tests/vectors.json (строки получены из этой реализации).
// Литералы здесь и там должны совпадать: меняются только вместе.
struct NetVec { const char* pub; uint32_t freq; uint16_t bw; uint8_t sf, cr; int8_t tx; uint8_t ph; const char* region; const char* str; };
static const NetVec kNetVecs[] = {
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", 868950, 1250, 9, 5, 14, 1, "",
     "SMN1-AAAQEAYEAUDAOCAJBIFQYDIOB4IBCEQTCQKRMFYYDENBWHA5DYPVMQQNADRAICIFB2LQS"},
    {"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", 150000, 625, 5, 8, -128, 1, "",
     "SMN1-7777777777777777777777777777777777777777777777777777ASICABYQEBIIQB672"},
    {"07a37cbc142093c8b755dc1b10e86cb426374ad16aa853ed0bdfc0b2b86d1c7c", 960000, 5000, 12, 6, 22, 1, "",
     "SMN1-A6RXZPAUECJ4RN2V3QNRB2DMWQTDOSWRNKUFH3IL37ALFODNDR6ABJQOACEBGDAGC3QW2"},
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", 433175, 2500, 7, 7, 0, 1, "",
     "SMN1-AAAQEAYEAUDAOCAJBIFQYDIOB4IBCEQTCQKRMFYYDENBWHA5DYPRPHAGADCASBYHACWD4"},
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", 868950, 1250, 9, 5, 14, 1, "#msk",
     "SMN1-AAAQEAYEAUDAOCAJBIFQYDIOB4IBCEQTCQKRMFYYDENBWHA5DYPVMQQNADRAICIFBYCCG3LTNOTUG"},
    {"07a37cbc142093c8b755dc1b10e86cb426374ad16aa853ed0bdfc0b2b86d1c7c", 868950, 1250, 9, 5, 14, 1, "#RU-Spb_01",
     "SMN1-A6RXZPAUECJ4RN2V3QNRB2DMWQTDOSWRNKUFH3IL37ALFODNDR6FMQQNADRAICIFBYFCGUSVFVJXAYS7GAYSVXA"},
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", 868856, 625, 7, 7, 14, 2, "",
     "SMN1-AAAQEAYEAUDAOCAJBIFQYDIOB4IBCEQTCQKRMFYYDENBWHA5DYP7QQINABYQEB2HB22TK"},
    {"07a37cbc142093c8b755dc1b10e86cb426374ad16aa853ed0bdfc0b2b86d1c7c", 868950, 1250, 9, 5, 14, 3, "#msk",
     "SMN1-A6RXZPAUECJ4RN2V3QNRB2DMWQTDOSWRNKUFH3IL37ALFODNDR6FMQQNADRAICMFBYCCG3LTNMKIG"},
};
struct SecVec { const char* priv; const char* pub; const char* str; };
static const SecVec kSecVecs[] = {
    {"0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20",
     "07a37cbc142093c8b755dc1b10e86cb426374ad16aa853ed0bdfc0b2b86d1c7c",
     "SMS1-AEBAGBAFAYDQQCIKBMGA2DQPCAIREEYUCULBOGAZDINRYHI6D4QBDQI"},
    {"0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186",
     "5e9d342b7ca9dd7483c1617c8d07c3e99bff21c855a89951e548c85df975b94d",
     "SMS1-BMYFK6U7YTUQ4M2YPWRMP3ARGZNYBJOK54KDSXUDVDG7EFZ4MGDECBY"},
};

void test_python_vectors() {
  for (const NetVec& v : kNetVecs) {
    NetCode c, r;
    unhex(v.pub, c.base_pub, 32);
    c.freq_khz = v.freq; c.bw_hz100 = v.bw; c.sf = v.sf; c.cr = v.cr; c.tx_dbm = v.tx;
    c.path_hash_size = v.ph;
    strncpy(c.region, v.region, sizeof c.region - 1);
    char s[kNetCodeMaxStrLen + 1];
    TEST_ASSERT_EQUAL(strlen(v.str), formatNetCode(c, s, sizeof s));
    TEST_ASSERT_EQUAL_STRING(v.str, s);
    TEST_ASSERT_TRUE(parseNetCode(v.str, &r));
    TEST_ASSERT_EQUAL_MEMORY(c.base_pub, r.base_pub, 32);
    TEST_ASSERT_EQUAL_UINT32(v.freq, r.freq_khz);
    TEST_ASSERT_EQUAL_UINT16(v.bw, r.bw_hz100);
    TEST_ASSERT_EQUAL_UINT8(v.sf, r.sf);
    TEST_ASSERT_EQUAL_UINT8(v.cr, r.cr);
    TEST_ASSERT_EQUAL_INT8(v.tx, r.tx_dbm);
    TEST_ASSERT_EQUAL_UINT8(v.ph, r.path_hash_size);
    TEST_ASSERT_EQUAL_STRING(v.region, r.region);
  }
  for (const SecVec& v : kSecVecs) {
    uint8_t priv[32], pub[32], q[32];
    unhex(v.priv, priv, 32);
    unhex(v.pub, pub, 32);
    char s[128];
    TEST_ASSERT_EQUAL(kSecretStrLen, formatSecret(priv, s, sizeof s));
    TEST_ASSERT_EQUAL_STRING(v.str, s);
    TEST_ASSERT_TRUE(parseSecret(v.str, q));
    TEST_ASSERT_EQUAL_MEMORY(priv, q, 32);
    KeyPair kp;
    keypairFromPriv(priv, &kp);
    TEST_ASSERT_EQUAL_MEMORY(pub, kp.pub, 32);
  }
}

// Ненулевой неиспользуемый бит в последнем символе при верной CRC декодированных байтов.
void test_nonzero_unused_bits_rejected() {
  NetCode c = sample(), r;
  char s[128];
  formatNetCode(c, s, sizeof s);   // 43 байта -> 69 символов, 1 лишний бит
  size_t n = strlen(s);
  TEST_ASSERT_TRUE(s[n - 1] != setLowBit(s[n - 1]));
  s[n - 1] = setLowBit(s[n - 1]);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));

  uint8_t p[32], q[32];
  for (int i = 0; i < 32; i++) p[i] = (uint8_t)(i * 11);
  formatSecret(p, s, sizeof s);    // 34 байта -> 55 символов, 3 лишних бита
  n = strlen(s);
  TEST_ASSERT_TRUE(s[n - 1] != setLowBit(s[n - 1]));
  s[n - 1] = setLowBit(s[n - 1]);
  TEST_ASSERT_FALSE(parseSecret(s, q));
}

void test_parse_rejects_bad_freq_and_bw() {
  char s[128]; NetCode r;
  rawNet(150000, 625, 9, 5, s);
  TEST_ASSERT_TRUE(parseNetCode(s, &r));       // контроль
  rawNet(149999, 1250, 9, 5, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  rawNet(960001, 1250, 9, 5, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  rawNet(868950, 1000, 9, 5, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  rawNet(868950, 0, 9, 5, s);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
}

void test_parse_secret_null() {
  uint8_t q[32];
  TEST_ASSERT_FALSE(parseSecret(nullptr, q));
}

void test_whitespace_inside_body_rejected() {
  NetCode c = sample(), r;
  char s[128], t[160];
  formatNetCode(c, s, sizeof s);
  for (const char* ws : {"\t", "\n", "\r"}) {
    strncpy(t, s, 20); t[20] = 0;
    strcat(t, ws);
    strcat(t, s + 20);
    TEST_ASSERT_FALSE(parseNetCode(t, &r));
  }
  uint8_t p[32] = {9}, q[32];
  formatSecret(p, s, sizeof s);
  strncpy(t, s, 20); t[20] = 0;
  strcat(t, "\t");
  strcat(t, s + 20);
  TEST_ASSERT_FALSE(parseSecret(t, q));
}

void test_output_untouched_on_failure() {
  NetCode c = sample(), r, before;
  char s[128];
  formatNetCode(c, s, sizeof s);
  s[20] = (s[20] == 'A') ? 'B' : 'A';
  memset((void*)&r, 0xAA, sizeof r);
  memcpy((void*)&before, (const void*)&r, sizeof r);
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
  TEST_ASSERT_EQUAL_MEMORY(&before, &r, sizeof r);

  uint8_t p[32] = {5}, q[32], qb[32];
  formatSecret(p, s, sizeof s);
  s[20] = (s[20] == 'A') ? 'B' : 'A';
  memset(q, 0xAA, 32);
  memcpy(qb, q, 32);
  TEST_ASSERT_FALSE(parseSecret(s, q));
  TEST_ASSERT_EQUAL_MEMORY(qb, q, 32);
}

// Двоичная запись кода сети (то же тело, что у SMN1-…, хранится во flash прибора).
void test_bin_roundtrip_matches_string_body() {
  NetCode c = sample(), r;
  uint8_t b[kNetCodeBinLen];
  TEST_ASSERT_EQUAL_UINT(43, kNetCodeBinLen);
  TEST_ASSERT_TRUE(encodeNetBin(c, b));
  TEST_ASSERT_TRUE(decodeNetBin(b, sizeof b, &r));
  TEST_ASSERT_EQUAL_MEMORY(c.base_pub, r.base_pub, 32);
  TEST_ASSERT_EQUAL_UINT32(c.freq_khz, r.freq_khz);
  TEST_ASSERT_EQUAL_UINT16(c.bw_hz100, r.bw_hz100);
  TEST_ASSERT_EQUAL_UINT8(c.sf, r.sf);
  TEST_ASSERT_EQUAL_UINT8(c.cr, r.cr);
  TEST_ASSERT_EQUAL_INT8(c.tx_dbm, r.tx_dbm);
  // Тело строки — base32 этих же байт.
  char want[128], got[128];
  memcpy(want, "SMN1-", 5);
  b32(b, sizeof b, want + 5);
  TEST_ASSERT_TRUE(formatNetCode(c, got, sizeof got) > 0);
  TEST_ASSERT_EQUAL_STRING(want, got);
  // Раскладка: freq LE32 с 32, bw LE16 с 36, sf, cr, tx, CRC LE16 с 41.
  TEST_ASSERT_EQUAL_HEX8(868950 & 0xFF, b[32]);
  TEST_ASSERT_EQUAL_HEX8(1250 & 0xFF, b[36]);
  TEST_ASSERT_EQUAL_UINT8(9, b[38]);
  TEST_ASSERT_EQUAL_UINT8(5, b[39]);
  TEST_ASSERT_EQUAL_UINT8(14, b[40]);
  uint16_t crc = crc16Ccitt(b, 41);
  TEST_ASSERT_EQUAL_HEX8(crc & 0xFF, b[41]);
  TEST_ASSERT_EQUAL_HEX8(crc >> 8, b[42]);
}

void test_bin_wrong_length_rejected() {
  NetCode c = sample(), r;
  uint8_t b[kNetCodeBinLen + 1];
  TEST_ASSERT_TRUE(encodeNetBin(c, b));
  memset((void*)&r, 0xAA, sizeof r);
  NetCode before = r;
  TEST_ASSERT_FALSE(decodeNetBin(b, kNetCodeBinLen - 1, &r));
  TEST_ASSERT_FALSE(decodeNetBin(b, kNetCodeBinLen + 1, &r));
  TEST_ASSERT_FALSE(decodeNetBin(b, 0, &r));
  TEST_ASSERT_FALSE(decodeNetBin(nullptr, kNetCodeBinLen, &r));
  TEST_ASSERT_FALSE(decodeNetBin(b, kNetCodeBinLen, nullptr));
  TEST_ASSERT_EQUAL_MEMORY(&before, &r, sizeof r);
}

void test_bin_corrupted_crc_rejected() {
  NetCode c = sample(), r;
  uint8_t b[kNetCodeBinLen];
  TEST_ASSERT_TRUE(encodeNetBin(c, b));
  b[42] ^= 0x01;
  TEST_ASSERT_FALSE(decodeNetBin(b, sizeof b, &r));
  b[42] ^= 0x01;
  b[5] ^= 0x80;   // испорчены данные, CRC прежняя
  TEST_ASSERT_FALSE(decodeNetBin(b, sizeof b, &r));
}

void test_bin_field_out_of_range_rejected() {
  NetCode c = sample(), r;
  uint8_t b[kNetCodeBinLen];
  TEST_ASSERT_TRUE(encodeNetBin(c, b));
  b[38] = 13;   // sf вне 5..12, CRC пересчитана
  uint16_t crc = crc16Ccitt(b, 41);
  b[41] = (uint8_t)crc;
  b[42] = (uint8_t)(crc >> 8);
  TEST_ASSERT_FALSE(decodeNetBin(b, sizeof b, &r));
  // Кодирование тоже отказывает и не пишет out.
  c.bw_hz100 = 1000;
  TEST_ASSERT_FALSE(netFieldsValid(c));
  uint8_t o[kNetCodeBinLen], ob[kNetCodeBinLen];
  memset(o, 0x5A, sizeof o);
  memcpy(ob, o, sizeof o);
  TEST_ASSERT_FALSE(encodeNetBin(c, o));
  TEST_ASSERT_EQUAL_MEMORY(ob, o, sizeof o);
  TEST_ASSERT_TRUE(netFieldsValid(sample()));
}

void test_region_normalize_and_roundtrip() {
  char reg[kMaxRegionLen + 1];
  TEST_ASSERT_TRUE(normalizeRegion("", reg));
  TEST_ASSERT_EQUAL_STRING("", reg);
  TEST_ASSERT_TRUE(normalizeRegion("   ", reg));
  TEST_ASSERT_EQUAL_STRING("", reg);
  TEST_ASSERT_TRUE(normalizeRegion("msk", reg));
  TEST_ASSERT_EQUAL_STRING("#msk", reg);
  TEST_ASSERT_TRUE(normalizeRegion("  #RU-Spb_01 \t", reg));
  TEST_ASSERT_EQUAL_STRING("#RU-Spb_01", reg);
  // Максимальная длина: '#' + 29 символов = 30.
  TEST_ASSERT_TRUE(normalizeRegion("12345678901234567890123456789", reg));
  TEST_ASSERT_EQUAL_UINT(30, strlen(reg));
  // Слишком длинно (31 с '#') или недопустимые символы — отказ, out не тронут.
  strcpy(reg, "#keep");
  TEST_ASSERT_FALSE(normalizeRegion("123456789012345678901234567890", reg));
  TEST_ASSERT_EQUAL_STRING("#keep", reg);
  TEST_ASSERT_FALSE(normalizeRegion("#", reg));
  TEST_ASSERT_FALSE(normalizeRegion("$priv", reg));
  TEST_ASSERT_FALSE(normalizeRegion("a b", reg));
  TEST_ASSERT_FALSE(normalizeRegion("a.b", reg));

  NetCode c = sample(), r;
  TEST_ASSERT_TRUE(normalizeRegion("test-reg_1", c.region));
  // Legacy 43-байтный encodeNetBin отвергает NetCode с регионом.
  uint8_t b43[kNetCodeBinLen];
  TEST_ASSERT_FALSE(encodeNetBin(c, b43));
  // Расширенный encodeNetBin кодирует в 44 + strlen(region) байт.
  uint8_t bv[kNetCodeMaxBinLen];
  size_t n = encodeNetBin(c, bv, sizeof bv);
  TEST_ASSERT_EQUAL_UINT(44 + strlen(c.region), n);
  TEST_ASSERT_TRUE(decodeNetBin(bv, n, &r));
  TEST_ASSERT_EQUAL_STRING("#test-reg_1", r.region);
  TEST_ASSERT_EQUAL_UINT32(c.freq_khz, r.freq_khz);
  // Порча CRC или длины региона отвергается.
  bv[n - 1] ^= 0x01;
  TEST_ASSERT_FALSE(decodeNetBin(bv, n, &r));
  bv[n - 1] ^= 0x01;
  TEST_ASSERT_FALSE(decodeNetBin(bv, n - 1, &r));

  // Строка SMN1-… с регионом (максимальной длины 30 символов).
  TEST_ASSERT_TRUE(normalizeRegion("12345678901234567890123456789", c.region));
  char s[kNetCodeMaxStrLen + 1];
  size_t sn = formatNetCode(c, s, sizeof s);
  TEST_ASSERT_EQUAL_UINT(kNetCodeMaxStrLen, sn);
  TEST_ASSERT_TRUE(parseNetCode(s, &r));
  TEST_ASSERT_EQUAL_STRING(c.region, r.region);
  // Опечатка в символе региона ловит CRC.
  s[sn - 5] = (s[sn - 5] == 'A') ? 'B' : 'A';
  TEST_ASSERT_FALSE(parseNetCode(s, &r));
}

void test_path_hash_size_roundtrip_and_reject_invalid() {
  NetCode c = sample(), r;
  for (uint8_t ph = 1; ph <= 3; ph++) {
    c.path_hash_size = ph;
    uint8_t b[kNetCodeBinLen];
    TEST_ASSERT_TRUE(encodeNetBin(c, b));
    TEST_ASSERT_TRUE(decodeNetBin(b, sizeof b, &r));
    TEST_ASSERT_EQUAL_UINT8(ph, r.path_hash_size);
    TEST_ASSERT_EQUAL_UINT8(c.cr, r.cr);

    char s[kNetCodeMaxStrLen + 1];
    TEST_ASSERT_EQUAL(kNetCodeStrLen, formatNetCode(c, s, sizeof s));
    TEST_ASSERT_TRUE(parseNetCode(s, &r));
    TEST_ASSERT_EQUAL_UINT8(ph, r.path_hash_size);
  }
  c.path_hash_size = 0;
  char s[kNetCodeMaxStrLen + 1];
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));
  c.path_hash_size = 4;
  TEST_ASSERT_EQUAL(0, formatNetCode(c, s, sizeof s));

  // Зарезервированные биты (0x10, 0x20) и mode=3 (0xC0) в байте 39 отвергаются при декодировании.
  c = sample();
  uint8_t b[kNetCodeBinLen];
  TEST_ASSERT_TRUE(encodeNetBin(c, b));
  for (uint8_t bad_mask : {(uint8_t)0x10, (uint8_t)0x20, (uint8_t)0xC0}) {
    uint8_t t[kNetCodeBinLen];
    memcpy(t, b, sizeof t);
    t[39] = (uint8_t)(c.cr | bad_mask);
    uint16_t crc = crc16Ccitt(t, 41);
    t[41] = (uint8_t)(crc & 0xFF);
    t[42] = (uint8_t)(crc >> 8);
    TEST_ASSERT_FALSE(decodeNetBin(t, sizeof t, &r));
  }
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
  RUN_TEST(test_python_vectors);
  RUN_TEST(test_nonzero_unused_bits_rejected);
  RUN_TEST(test_parse_rejects_bad_freq_and_bw);
  RUN_TEST(test_parse_secret_null);
  RUN_TEST(test_whitespace_inside_body_rejected);
  RUN_TEST(test_output_untouched_on_failure);
  RUN_TEST(test_bin_roundtrip_matches_string_body);
  RUN_TEST(test_bin_wrong_length_rejected);
  RUN_TEST(test_bin_corrupted_crc_rejected);
  RUN_TEST(test_bin_field_out_of_range_rejected);
  RUN_TEST(test_region_normalize_and_roundtrip);
  RUN_TEST(test_path_hash_size_roundtrip_and_reject_invalid);
  return UNITY_END();
}
