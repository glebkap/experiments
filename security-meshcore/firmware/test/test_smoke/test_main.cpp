// Проверка каркаса: Monocypher собирается и считает верно, заглушки работают.
#include <unity.h>

#include "monocypher.h"
#include "../support/fakes.h"

using namespace sm;

void setUp() {}
void tearDown() {}

void test_blake2b_known_answer() {   // BLAKE2b-512("abc"), RFC 7693, приложение A
  uint8_t h[64]; crypto_blake2b(h, 64, (const uint8_t*)"abc", 3);
  TEST_ASSERT_EQUAL_HEX8(0xBA, h[0]); TEST_ASSERT_EQUAL_HEX8(0x80, h[1]);
  TEST_ASSERT_EQUAL_HEX8(0x23, h[63]);
}

void test_memkv_roundtrip_and_fail_flag() {
  MemKv kv; uint8_t b[4]; size_t n;
  TEST_ASSERT_TRUE(kv.put("a", (const uint8_t*)"xyz", 3));
  TEST_ASSERT_TRUE(kv.get("a", b, sizeof b, &n)); TEST_ASSERT_EQUAL(3, n);
  kv.fail_puts = true; TEST_ASSERT_FALSE(kv.put("a", b, 1));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_blake2b_known_answer);
  RUN_TEST(test_memkv_roundtrip_and_fail_flag);
  return UNITY_END();
}
