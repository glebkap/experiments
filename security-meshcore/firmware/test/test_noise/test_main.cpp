// Noise_IK_25519_ChaChaPoly_BLAKE2b и AEAD.
// Вектор — из cacophony (rweather/noise-c, tests/vector/cacophony.txt).
#include <unity.h>

#include <string.h>

#include "noise_ik.h"

using namespace sm;

void setUp() {}
void tearDown() {}

// --- Вектор Noise_IK_25519_ChaChaPoly_BLAKE2b ---
static const char* const V_PROLOGUE = "4a6f686e2047616c74";
static const char* const V_INIT_STATIC =
    "e61ef9919cde45dd5f82166404bd08e38bceb5dfdfded0a34c8df7ed542214d1";
static const char* const V_INIT_EPHEMERAL =
    "893e28b9dc6ca8d611ab664754b8ceb7bac5117349a4439a6b0569da977c464a";
static const char* const V_INIT_REMOTE_STATIC =
    "31e0303fd6418d2f8c0e78b91f22e8caed0fbe48656dcf4767e4834f701b8f62";
static const char* const V_RESP_STATIC =
    "4a3acbfdb163dec651dfa3194dece676d437029c62a408b4c5ea9114246e4893";
static const char* const V_RESP_EPHEMERAL =
    "bbdb4cdbd309f1a1f2e1456967fe288cadd6f712d65dc7b7793d5e63da6b375b";
static const char* const V_PAYLOAD1 = "4c756477696720766f6e204d69736573";
static const char* const V_CT1 =
    "ca35def5ae56cec33dc2036731ab14896bc4c75dbb07a61f879f8e3afa4c7944"
    "ba83a447b38c83e327ad936929812f624884847b7831e95e197b2f797088efdd"
    "2f88f1db7e1fb0e99c64419097af91cee64e470f4b6fcd9298ce0b56fe20f86e"
    "13bf70439c538e3602a7127af71a29cc";
static const char* const V_PAYLOAD2 = "4d757272617920526f746862617264";
static const char* const V_CT2 =
    "95ebc60d2b1fa672c1f46a8aa265ef51bfe38e7ccb39ec5be34069f144808843"
    "9f069b267a06b3de3ecb1043bcb098e9af91d9c64748d998c7b47890871571";
static const char* const V_PAYLOAD3 = "462e20412e20486179656b";
static const char* const V_CT3 = "cd54383060e7a28434cca27fb1cc524cfbabeb18181589df219d07";
static const char* const V_PAYLOAD4 = "4361726c204d656e676572";
static const char* const V_CT4 = "a856d3bf0246bfc476c655009cd1ed677b8dcc5b349ae8ef2a05f2";

static int nib(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

// Возвращает число байтов.
static size_t hex(const char* s, uint8_t* out) {
  size_t n = strlen(s) / 2;
  for (size_t i = 0; i < n; i++) out[i] = (uint8_t)(nib(s[2 * i]) * 16 + nib(s[2 * i + 1]));
  return n;
}

struct Vec {
  uint8_t prologue[16]; size_t prologue_len;
  KeyPair is, rs;
  uint8_t ie[32], re[32], rs_pub[32];
  uint8_t p1[32], ct1[160], p2[32], ct2[96];
  size_t p1_len, ct1_len, p2_len, ct2_len;
};

static Vec loadVec() {
  Vec v; uint8_t priv[32];
  v.prologue_len = hex(V_PROLOGUE, v.prologue);
  hex(V_INIT_STATIC, priv); keypairFromPriv(priv, &v.is);
  hex(V_RESP_STATIC, priv); keypairFromPriv(priv, &v.rs);
  hex(V_INIT_EPHEMERAL, v.ie);
  hex(V_RESP_EPHEMERAL, v.re);
  hex(V_INIT_REMOTE_STATIC, v.rs_pub);
  v.p1_len = hex(V_PAYLOAD1, v.p1); v.ct1_len = hex(V_CT1, v.ct1);
  v.p2_len = hex(V_PAYLOAD2, v.p2); v.ct2_len = hex(V_CT2, v.ct2);
  return v;
}

// Обе стороны после msg1 (инициатор записал, ответчик прочитал).
static void runMsg1(const Vec& v, NoiseIK* ini, NoiseIK* rsp, uint8_t* m1, size_t* m1_len) {
  ini->initInitiator(v.is, v.rs_pub, v.ie, v.prologue, v.prologue_len);
  rsp->initResponder(v.rs, v.re, v.prologue, v.prologue_len);
  *m1_len = ini->writeMsg1(v.p1, v.p1_len, m1);
  uint8_t ipub[32], pl[64]; size_t pl_len = 0;
  TEST_ASSERT_TRUE(rsp->readMsg1(m1, *m1_len, ipub, pl, &pl_len));
}

void test_vector_msg1_bytes_equal() {
  Vec v = loadVec();
  TEST_ASSERT_EQUAL_MEMORY(v.rs_pub, v.rs.pub, 32);   // keypairFromPriv(resp_static)

  NoiseIK ini, rsp;
  ini.initInitiator(v.is, v.rs_pub, v.ie, v.prologue, v.prologue_len);
  rsp.initResponder(v.rs, v.re, v.prologue, v.prologue_len);
  uint8_t m1[160];
  size_t n = ini.writeMsg1(v.p1, v.p1_len, m1);
  TEST_ASSERT_EQUAL(96 + v.p1_len, n);
  TEST_ASSERT_EQUAL(v.ct1_len, n);
  TEST_ASSERT_EQUAL_MEMORY(v.ct1, m1, n);

  uint8_t ipub[32], pl[64]; size_t pl_len = 0;
  TEST_ASSERT_TRUE(rsp.readMsg1(m1, n, ipub, pl, &pl_len));
  TEST_ASSERT_EQUAL(v.p1_len, pl_len);
  TEST_ASSERT_EQUAL_MEMORY(v.p1, pl, pl_len);
}

void test_vector_msg2_bytes_equal() {
  Vec v = loadVec();
  NoiseIK ini, rsp; uint8_t m1[160]; size_t m1_len;
  runMsg1(v, &ini, &rsp, m1, &m1_len);

  uint8_t m2[96];
  size_t n = rsp.writeMsg2(v.p2, v.p2_len, m2);
  TEST_ASSERT_EQUAL(48 + v.p2_len, n);
  TEST_ASSERT_EQUAL(v.ct2_len, n);
  TEST_ASSERT_EQUAL_MEMORY(v.ct2, m2, n);

  uint8_t pl[64]; size_t pl_len = 0;
  TEST_ASSERT_TRUE(ini.readMsg2(m2, n, pl, &pl_len));
  TEST_ASSERT_EQUAL(v.p2_len, pl_len);
  TEST_ASSERT_EQUAL_MEMORY(v.p2, pl, pl_len);
}

void test_vector_first_transport_equal() {
  Vec v = loadVec();
  NoiseIK ini, rsp; uint8_t m1[160]; size_t m1_len;
  runMsg1(v, &ini, &rsp, m1, &m1_len);
  uint8_t m2[96], pl[64]; size_t pl_len;
  size_t m2_len = rsp.writeMsg2(v.p2, v.p2_len, m2);
  TEST_ASSERT_TRUE(ini.readMsg2(m2, m2_len, pl, &pl_len));

  Ciphers ci, cr;
  ini.split(&ci);
  rsp.split(&cr);
  TEST_ASSERT_EQUAL_MEMORY(ci.i2r, cr.i2r, 32);
  TEST_ASSERT_EQUAL_MEMORY(ci.r2i, cr.r2i, 32);

  // Сообщение 3: инициатор -> ответчик, ключ i2r, nonce 0, пустые AD.
  uint8_t p3[32], ct3[64], out[64];
  size_t p3_len = hex(V_PAYLOAD3, p3), ct3_len = hex(V_CT3, ct3);
  TEST_ASSERT_EQUAL(ct3_len, aeadSeal(ci.i2r, 0, nullptr, 0, p3, p3_len, out));
  TEST_ASSERT_EQUAL_MEMORY(ct3, out, ct3_len);
  TEST_ASSERT_TRUE(aeadOpen(cr.i2r, 0, nullptr, 0, ct3, ct3_len, out));
  TEST_ASSERT_EQUAL_MEMORY(p3, out, p3_len);

  // Сообщение 4: ответчик -> инициатор, ключ r2i, nonce 0.
  uint8_t p4[32], ct4[64];
  size_t p4_len = hex(V_PAYLOAD4, p4), ct4_len = hex(V_CT4, ct4);
  TEST_ASSERT_EQUAL(ct4_len, aeadSeal(cr.r2i, 0, nullptr, 0, p4, p4_len, out));
  TEST_ASSERT_EQUAL_MEMORY(ct4, out, ct4_len);
}

void test_responder_learns_initiator_pub() {
  Vec v = loadVec();
  NoiseIK ini, rsp;
  ini.initInitiator(v.is, v.rs_pub, v.ie, v.prologue, v.prologue_len);
  rsp.initResponder(v.rs, v.re, v.prologue, v.prologue_len);
  uint8_t m1[160];
  size_t n = ini.writeMsg1(v.p1, v.p1_len, m1);
  uint8_t ipub[32] = {0}, pl[64]; size_t pl_len = 0;
  TEST_ASSERT_TRUE(rsp.readMsg1(m1, n, ipub, pl, &pl_len));
  TEST_ASSERT_EQUAL_MEMORY(v.is.pub, ipub, 32);
}

void test_wrong_responder_key_fails() {
  Vec v = loadVec();
  uint8_t other_priv[32]; KeyPair other;
  for (int i = 0; i < 32; i++) other_priv[i] = (uint8_t)(i + 1);
  keypairFromPriv(other_priv, &other);

  NoiseIK ini, rsp;
  ini.initInitiator(v.is, other.pub, v.ie, v.prologue, v.prologue_len);
  rsp.initResponder(v.rs, v.re, v.prologue, v.prologue_len);
  uint8_t m1[160];
  size_t n = ini.writeMsg1(v.p1, v.p1_len, m1);
  uint8_t ipub[32], pl[64]; size_t pl_len = 0;
  memset(ipub, 0xAA, 32);
  TEST_ASSERT_FALSE(rsp.readMsg1(m1, n, ipub, pl, &pl_len));
  for (int i = 0; i < 32; i++) TEST_ASSERT_EQUAL_HEX8(0xAA, ipub[i]);   // не тронут

  // Короткое сообщение и эфемерный ключ малого порядка (нулевой DH) — тоже отказ.
  rsp.initResponder(v.rs, v.re, v.prologue, v.prologue_len);
  TEST_ASSERT_FALSE(rsp.readMsg1(v.ct1, 95, ipub, pl, &pl_len));
  uint8_t bad[160];
  memcpy(bad, v.ct1, v.ct1_len);
  memset(bad, 0, 32);
  rsp.initResponder(v.rs, v.re, v.prologue, v.prologue_len);
  TEST_ASSERT_FALSE(rsp.readMsg1(bad, v.ct1_len, ipub, pl, &pl_len));
}

void test_tampered_msg2_fails() {
  Vec v = loadVec();
  NoiseIK ini, rsp; uint8_t m1[160]; size_t m1_len;
  runMsg1(v, &ini, &rsp, m1, &m1_len);
  uint8_t m2[96];
  size_t n = rsp.writeMsg2(v.p2, v.p2_len, m2);

  // Бит в эфемерном ключе, в шифротексте и в метке.
  // Неудача readMsg2 не портит состояние инициатора (поддельный msg2 не рвёт знакомство).
  const size_t pos[] = {0, 31, 32, 40, n - 16, n - 1};
  for (size_t k = 0; k < sizeof(pos) / sizeof(pos[0]); k++) {
    uint8_t bad[96], pl[64]; size_t pl_len = 0;
    memcpy(bad, m2, n);
    bad[pos[k]] ^= 0x01;
    TEST_ASSERT_FALSE(ini.readMsg2(bad, n, pl, &pl_len));
  }
  uint8_t pl[64]; size_t pl_len = 0;
  TEST_ASSERT_FALSE(ini.readMsg2(m2, 47, pl, &pl_len));   // короче 48
  // Эфемерный ключ ответчика малого порядка (нулевой DH).
  uint8_t zero_e[96];
  memcpy(zero_e, m2, n);
  memset(zero_e, 0, 32);
  TEST_ASSERT_FALSE(ini.readMsg2(zero_e, n, pl, &pl_len));
  TEST_ASSERT_TRUE(ini.readMsg2(m2, n, pl, &pl_len));     // целое всё ещё принимается
}

void test_aead_open_rejects_flipped_bit_in_ct_tag_ad() {
  uint8_t key[32], ad[5] = {1, 2, 3, 4, 5}, pt[20], ct[36], out[20];
  for (int i = 0; i < 32; i++) key[i] = (uint8_t)(0x40 + i);
  for (int i = 0; i < 20; i++) pt[i] = (uint8_t)i;
  TEST_ASSERT_EQUAL(36, aeadSeal(key, 7, ad, 5, pt, 20, ct));
  TEST_ASSERT_TRUE(aeadOpen(key, 7, ad, 5, ct, 36, out));
  TEST_ASSERT_EQUAL_MEMORY(pt, out, 20);
  TEST_ASSERT_FALSE(aeadOpen(key, 8, ad, 5, ct, 36, out));   // чужой nonce

  ct[3] ^= 0x80;                                            // шифротекст
  TEST_ASSERT_FALSE(aeadOpen(key, 7, ad, 5, ct, 36, out));
  ct[3] ^= 0x80;
  ct[30] ^= 0x01;                                           // метка
  TEST_ASSERT_FALSE(aeadOpen(key, 7, ad, 5, ct, 36, out));
  ct[30] ^= 0x01;
  ad[2] ^= 0x10;                                            // AD
  TEST_ASSERT_FALSE(aeadOpen(key, 7, ad, 5, ct, 36, out));
}

void test_aead_open_rejects_short() {
  uint8_t key[32] = {0}, ct[16], out[16];
  TEST_ASSERT_EQUAL(16, aeadSeal(key, 0, nullptr, 0, nullptr, 0, ct));
  TEST_ASSERT_TRUE(aeadOpen(key, 0, nullptr, 0, ct, 16, out));   // пустой текст
  TEST_ASSERT_FALSE(aeadOpen(key, 0, nullptr, 0, ct, 15, out));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_vector_msg1_bytes_equal);
  RUN_TEST(test_vector_msg2_bytes_equal);
  RUN_TEST(test_vector_first_transport_equal);
  RUN_TEST(test_responder_learns_initiator_pub);
  RUN_TEST(test_wrong_responder_key_fails);
  RUN_TEST(test_tampered_msg2_fails);
  RUN_TEST(test_aead_open_rejects_flipped_bit_in_ct_tag_ad);
  RUN_TEST(test_aead_open_rejects_short);
  return UNITY_END();
}
