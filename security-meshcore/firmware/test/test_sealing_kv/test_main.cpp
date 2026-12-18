// Шифрующая обёртка SealingKv: запись/чтение, случайный nonce, целостность, привязка к имени ключа.
#include <unity.h>

#include <string.h>

#include "../support/fakes.h"
#include "sealing_kv.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static void makeKey(uint8_t k[32], uint8_t seed) {
  for (size_t i = 0; i < 32; i++) k[i] = (uint8_t)(seed + i * 7);
}

void test_roundtrip_and_ciphertext_hides_plain() {
  MemKv raw;
  FakeRng rng(1);
  uint8_t k[32];
  makeKey(k, 0x11);
  SealingKv kv(raw, rng, k);

  const uint8_t secret[32] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                              17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
  TEST_ASSERT_TRUE(kv.put("devkey", secret, sizeof secret));

  // Во flash запись на kOverhead байт длиннее и не содержит открытый ключ.
  TEST_ASSERT_EQUAL(1, raw.data.count("devkey"));
  const auto& blob = raw.data["devkey"];
  TEST_ASSERT_EQUAL(sizeof(secret) + SealingKv::kOverhead, blob.size());
  TEST_ASSERT_EQUAL_MEMORY("SMK1", blob.data(), 4);
  TEST_ASSERT_NOT_EQUAL(0, memcmp(blob.data() + SealingKv::kOverhead, secret, sizeof secret));

  uint8_t out[64] = {};
  size_t len = 99;
  TEST_ASSERT_TRUE(kv.get("devkey", out, sizeof out, &len));
  TEST_ASSERT_EQUAL(sizeof secret, len);
  TEST_ASSERT_EQUAL_MEMORY(secret, out, sizeof secret);
}

void test_empty_blob_roundtrip() {
  MemKv raw;
  FakeRng rng(2);
  uint8_t k[32];
  makeKey(k, 0x22);
  SealingKv kv(raw, rng, k);

  TEST_ASSERT_TRUE(kv.put("empty", nullptr, 0));
  TEST_ASSERT_EQUAL(SealingKv::kOverhead, raw.data["empty"].size());
  size_t len = 55;
  TEST_ASSERT_TRUE(kv.get("empty", nullptr, 0, &len));
  TEST_ASSERT_EQUAL(0, len);
}

void test_fresh_nonce_each_put() {
  MemKv raw;
  FakeRng rng(3);
  uint8_t k[32];
  makeKey(k, 0x33);
  SealingKv kv(raw, rng, k);

  const uint8_t v[16] = {0xAA};
  TEST_ASSERT_TRUE(kv.put("k", v, sizeof v));
  auto first = raw.data["k"];
  TEST_ASSERT_TRUE(kv.put("k", v, sizeof v));
  auto second = raw.data["k"];
  TEST_ASSERT_EQUAL(first.size(), second.size());
  TEST_ASSERT_NOT_EQUAL(0, memcmp(first.data(), second.data(), first.size()));
}

void test_tamper_rejected() {
  MemKv raw;
  FakeRng rng(4);
  uint8_t k[32];
  makeKey(k, 0x44);
  SealingKv kv(raw, rng, k);

  const uint8_t v[20] = {9, 8, 7, 6, 5};
  TEST_ASSERT_TRUE(kv.put("objset", v, sizeof v));
  const auto good = raw.data["objset"];

  // Порча каждого байта (magic, nonce, mac, ciphertext) отвергается.
  for (size_t i = 0; i < good.size(); i++) {
    raw.data["objset"] = good;
    raw.data["objset"][i] ^= 0x01;
    uint8_t out[32];
    size_t len = 0;
    TEST_ASSERT_FALSE(kv.get("objset", out, sizeof out, &len));
  }
}

void test_key_swap_rejected_by_ad() {
  MemKv raw;
  FakeRng rng(5);
  uint8_t k[32];
  makeKey(k, 0x55);
  SealingKv kv(raw, rng, k);

  const uint8_t v[32] = {0x42};
  TEST_ASSERT_TRUE(kv.put("devkey", v, sizeof v));
  // Злоумышленник скопировал зашифрованный блоб под другим именем ключа.
  raw.data["basekey"] = raw.data["devkey"];

  uint8_t out[32];
  size_t len = 0;
  TEST_ASSERT_FALSE(kv.get("basekey", out, sizeof out, &len));
  TEST_ASSERT_TRUE(kv.get("devkey", out, sizeof out, &len));
}

void test_wrong_key_and_plaintext_rejected() {
  MemKv raw;
  FakeRng rng(6);
  uint8_t k1[32], k2[32];
  makeKey(k1, 0x66);
  makeKey(k2, 0x77);
  SealingKv kv1(raw, rng, k1);
  SealingKv kv2(raw, rng, k2);

  const uint8_t v[12] = {1, 2, 3};
  TEST_ASSERT_TRUE(kv1.put("x", v, sizeof v));
  uint8_t out[32];
  size_t len = 0;
  TEST_ASSERT_FALSE(kv2.get("x", out, sizeof out, &len));

  // Открытая запись во flash не принимается при включённом шифровании.
  raw.data["plain"].assign(v, v + sizeof v);
  TEST_ASSERT_FALSE(kv1.get("plain", out, sizeof out, &len));
}

void test_bounds_and_del() {
  MemKv raw;
  FakeRng rng(7);
  uint8_t k[32];
  makeKey(k, 0x88);
  SealingKv kv(raw, rng, k);

  uint8_t big[SealingKv::kMaxPlain + 1] = {};
  TEST_ASSERT_FALSE(kv.put("big", big, sizeof big));

  const uint8_t v[16] = {7};
  TEST_ASSERT_TRUE(kv.put("k", v, sizeof v));
  uint8_t small[8];
  size_t len = 0;
  TEST_ASSERT_FALSE(kv.get("k", small, sizeof small, &len));

  TEST_ASSERT_TRUE(kv.del("k"));
  uint8_t out[16];
  TEST_ASSERT_FALSE(kv.get("k", out, sizeof out, &len));
  TEST_ASSERT_FALSE(kv.del(nullptr));
  TEST_ASSERT_FALSE(kv.del(""));
  TEST_ASSERT_FALSE(kv.del("123456789012345678901234567890123"));  // 33 > kMaxKeyName

  // Точно kMaxPlain (512 Б) проходит туда-обратно.
  uint8_t full[SealingKv::kMaxPlain], full_out[SealingKv::kMaxPlain];
  for (size_t i = 0; i < sizeof full; i++) full[i] = (uint8_t)(i * 3 + 1);
  TEST_ASSERT_TRUE(kv.put("maxp", full, sizeof full));
  size_t flen = 0;
  TEST_ASSERT_TRUE(kv.get("maxp", full_out, sizeof full_out, &flen));
  TEST_ASSERT_EQUAL(sizeof full, flen);
  TEST_ASSERT_EQUAL_MEMORY(full, full_out, sizeof full);
}

void test_oversized_raw_len_from_inner_rejected() {
  struct LyingKv : KvStore {
    bool get(const char*, uint8_t* buf, size_t cap, size_t* len) override {
      if (cap >= 4) memcpy(buf, "SMK1", 4);
      *len = SealingKv::kOverhead + SealingKv::kMaxPlain + 64;  // больше sizeof(raw)
      return true;
    }
    bool put(const char*, const uint8_t*, size_t) override { return true; }
    bool del(const char*) override { return true; }
  } lying;
  FakeRng rng(8);
  uint8_t k[32];
  makeKey(k, 0x99);
  SealingKv kv(lying, rng, k);
  uint8_t out[SealingKv::kMaxPlain + 128];
  size_t len = 0;
  TEST_ASSERT_FALSE(kv.get("x", out, sizeof out, &len));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_roundtrip_and_ciphertext_hides_plain);
  RUN_TEST(test_empty_blob_roundtrip);
  RUN_TEST(test_fresh_nonce_each_put);
  RUN_TEST(test_tamper_rejected);
  RUN_TEST(test_key_swap_rejected_by_ad);
  RUN_TEST(test_wrong_key_and_plaintext_rejected);
  RUN_TEST(test_bounds_and_del);
  RUN_TEST(test_oversized_raw_len_from_inner_rejected);
  return UNITY_END();
}
