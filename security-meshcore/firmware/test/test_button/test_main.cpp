// Тесты детектора жестов кнопки PRG (короткое, двойное, удержание 3 с, дребезг, переполнение).
#include <unity.h>

#include "button.h"

using namespace sm;

void setUp() {}
void tearDown() {}

void test_short_click_fires_after_double_gap() {
  Button b;
  TEST_ASSERT_FALSE(b.busy());
  // Нажатие + антидребезг
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 100));
  TEST_ASSERT_TRUE(b.busy());
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 130));  // stable down
  TEST_ASSERT_TRUE(b.pressed());
  // Отпускание + антидребезг
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 230));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 260));  // stable up, ждём окно double
  TEST_ASSERT_FALSE(b.pressed());
  TEST_ASSERT_TRUE(b.busy());
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 609));
  TEST_ASSERT_EQUAL(ButtonEvent::Short, b.poll(false, 610));
  TEST_ASSERT_FALSE(b.busy());
  // Повторно не срабатывает
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 700));
}

void test_double_click() {
  Button b;
  // Первый клик
  b.poll(true, 100);
  b.poll(true, 130);
  b.poll(false, 200);
  b.poll(false, 230);  // pending_click_
  // Второй клик в пределах 350 мс
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 350));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 380));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 450));
  TEST_ASSERT_EQUAL(ButtonEvent::Double, b.poll(false, 480));
  TEST_ASSERT_FALSE(b.busy());
  // После Double никаких хвостов Short
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 1000));
}

void test_long_hold_3s_and_progress() {
  Button b;
  b.poll(true, 1000);
  b.poll(true, 1030);  // down_ms_ = 1030
  TEST_ASSERT_FALSE(b.holding(1379));
  TEST_ASSERT_EQUAL_UINT8(0, b.holdPercent(1379));

  TEST_ASSERT_TRUE(b.holding(1380));  // +350 ms
  TEST_ASSERT_EQUAL_UINT8(0, b.holdPercent(1380));

  uint8_t mid = b.holdPercent(1030 + 350 + (3000 - 350) / 2);
  TEST_ASSERT_TRUE(mid >= 49 && mid <= 51);

  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 4029));
  TEST_ASSERT_EQUAL(ButtonEvent::LongHold, b.poll(true, 4030));
  // После срабатывания holding() гаснет, отпускание не даёт Short
  TEST_ASSERT_FALSE(b.holding(4100));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 4500));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 4600));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 4630));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 5200));
  TEST_ASSERT_FALSE(b.busy());
}

void test_cancelled_hold_does_not_fire_short() {
  Button b;
  b.poll(true, 100);
  b.poll(true, 130);
  TEST_ASSERT_TRUE(b.holding(1500));
  b.poll(false, 1500);
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 1530));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 2500));
  TEST_ASSERT_FALSE(b.busy());
}

void test_bounce_ignored() {
  Button b;
  b.poll(true, 100);
  b.poll(false, 115);  // < 30 ms
  b.poll(true, 120);
  b.poll(false, 140);  // < 30 ms
  TEST_ASSERT_FALSE(b.pressed());
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 1000));
  TEST_ASSERT_FALSE(b.busy());
}

void test_second_press_held_becomes_long_hold() {
  Button b;
  b.poll(true, 100);
  b.poll(true, 130);
  b.poll(false, 200);
  b.poll(false, 230);  // pending_click_
  // Второе нажатие удерживается 3 с
  b.poll(true, 350);
  b.poll(true, 380);
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(true, 3379));
  TEST_ASSERT_EQUAL(ButtonEvent::LongHold, b.poll(true, 3380));
  b.poll(false, 3500);
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 3530));
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, 4500));
}

void test_millis_wraparound() {
  Button b;
  uint32_t t = 0xFFFFFF00u;
  b.poll(true, t);
  b.poll(true, t + 30);
  b.poll(false, t + 130);
  b.poll(false, t + 160);
  TEST_ASSERT_EQUAL(ButtonEvent::None, b.poll(false, t + 160 + 349));
  TEST_ASSERT_EQUAL(ButtonEvent::Short, b.poll(false, t + 160 + 350));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_short_click_fires_after_double_gap);
  RUN_TEST(test_double_click);
  RUN_TEST(test_long_hold_3s_and_progress);
  RUN_TEST(test_cancelled_hold_does_not_fire_short);
  RUN_TEST(test_bounce_ignored);
  RUN_TEST(test_second_press_held_becomes_long_hold);
  RUN_TEST(test_millis_wraparound);
  return UNITY_END();
}
