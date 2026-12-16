// Строки Sur-Gard и обмен с ЦО.
#include <unity.h>

#include <string>

#include "../support/fakes.h"
#include "surgard.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static Event mk(uint8_t qual = QUAL_EVENT, uint16_t code = 130, uint8_t part = 1, uint16_t zone = 3) {
  Event e;
  e.evno = 1; e.qual = qual; e.code = code; e.part = part; e.zone = zone;
  return e;
}

static const std::string LINE = std::string("5011 180123E13001003") + "\x14";
static const std::string HB = std::string("1011           @    ") + "\x14";

static size_t count(const std::string& s, const std::string& sub) {
  size_t n = 0;
  for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + sub.size())) n++;
  return n;
}

// Первый контроль связи отправлен, окно ответа на него прошло, вывод очищен.
static void settle(SurgardLink& l, MemStream& s) {
  l.tick(0);
  l.tick(2000);
  s.out.clear();
}

void test_cid_line_exact() {
  uint8_t b[SG_LINE_LEN];
  TEST_ASSERT_EQUAL(21, formatCid(1, 1, 123, mk(), b));
  TEST_ASSERT_EQUAL_STRING_LEN(LINE.data(), b, 21);
}

void test_cid_restore_qualifier() {
  uint8_t b[SG_LINE_LEN];
  TEST_ASSERT_EQUAL(21, formatCid(1, 1, 123, mk(QUAL_RESTORE), b));
  TEST_ASSERT_EQUAL('R', b[11]);
}

void test_cid_rejects_bad_fields() {
  uint8_t b[SG_LINE_LEN];
  TEST_ASSERT_EQUAL(0, formatCid(100, 1, 1, mk(), b));
  TEST_ASSERT_EQUAL(0, formatCid(1, 10, 1, mk(), b));
  TEST_ASSERT_EQUAL(0, formatCid(1, 1, 10000, mk(), b));
  TEST_ASSERT_EQUAL(0, formatCid(1, 1, 1, mk(QUAL_EVENT, 1000), b));
  TEST_ASSERT_EQUAL(0, formatCid(1, 1, 1, mk(QUAL_EVENT, 130, 100), b));
  TEST_ASSERT_EQUAL(0, formatCid(1, 1, 1, mk(QUAL_EVENT, 130, 1, 1000), b));
  TEST_ASSERT_EQUAL(0, formatCid(1, 1, 1, mk(2), b));
  TEST_ASSERT_EQUAL(0, formatHeartbeat(100, 1, b));
  TEST_ASSERT_EQUAL(0, formatHeartbeat(1, 10, b));
}

void test_heartbeat_exact() {
  uint8_t b[SG_LINE_LEN];
  TEST_ASSERT_EQUAL(21, formatHeartbeat(1, 1, b));
  TEST_ASSERT_EQUAL_STRING_LEN(HB.data(), b, 21);
}

void test_ack_completes() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  TEST_ASSERT_TRUE(l.idle());
  l.send(123, mk());
  TEST_ASSERT_FALSE(l.idle());
  TEST_ASSERT_EQUAL_STRING(LINE.c_str(), s.out.c_str());
  TEST_ASSERT_FALSE(l.tick(2000));
  s.feed("\x06");
  TEST_ASSERT_TRUE(l.tick(2100));
  TEST_ASSERT_TRUE(l.idle());
  TEST_ASSERT_FALSE(l.tick(2200));
  TEST_ASSERT_EQUAL(1, count(s.out, LINE));
}

void test_nak_resends_immediately() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  l.send(123, mk());
  l.tick(2000);
  s.feed("\x15");
  TEST_ASSERT_FALSE(l.tick(2100));
  TEST_ASSERT_EQUAL(2, count(s.out, LINE));
  TEST_ASSERT_FALSE(l.idle());
  // таймер перезапущен: следующая запись через 2 с от повтора
  l.tick(4000);
  TEST_ASSERT_EQUAL(2, count(s.out, LINE));
  l.tick(4100);
  TEST_ASSERT_EQUAL(3, count(s.out, LINE));
}

void test_silence_resends_every_2s() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  l.send(123, mk());
  for (uint32_t t = 2000; t <= 9000; t += 1000) TEST_ASSERT_FALSE(l.tick(t));
  TEST_ASSERT_EQUAL(4, count(s.out, LINE));  // 2, 4, 6, 8 с
  TEST_ASSERT_FALSE(l.idle());
}

void test_heartbeat_every_30s_when_idle() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  l.tick(0);
  TEST_ASSERT_EQUAL(1, count(s.out, HB));
  l.tick(2000);
  TEST_ASSERT_TRUE(l.idle());
  l.tick(29999);
  TEST_ASSERT_EQUAL(1, count(s.out, HB));
  l.tick(30000);
  TEST_ASSERT_EQUAL(2, count(s.out, HB));
  l.tick(60000);
  TEST_ASSERT_EQUAL(3, count(s.out, HB));
}

void test_no_heartbeat_while_event_pending() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  l.send(123, mk());
  l.tick(2000);
  for (uint32_t t = 3000; t <= 40000; t += 1000) l.tick(t);
  TEST_ASSERT_EQUAL(0, count(s.out, HB));
  // просроченный контроль связи уходит сразу после завершения события
  s.feed("\x06");
  TEST_ASSERT_TRUE(l.tick(41000));
  TEST_ASSERT_EQUAL(1, count(s.out, HB));
}

void test_hb_reply_not_taken_as_event_ack() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  l.tick(0);  // контроль связи
  TEST_ASSERT_FALSE(l.idle());
  s.feed("\x06");
  TEST_ASSERT_FALSE(l.tick(100));
  TEST_ASSERT_TRUE(l.idle());
  s.feed("\x06");  // байт в idle отбрасывается
  l.tick(200);
  l.send(123, mk());
  TEST_ASSERT_FALSE(l.tick(300));
  TEST_ASSERT_FALSE(l.idle());
}

void test_junk_bytes_ignored() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  l.send(123, mk());
  l.tick(2000);
  s.feed(std::string("abc\x00\xFF\x14", 6));
  TEST_ASSERT_FALSE(l.tick(2500));
  TEST_ASSERT_FALSE(l.idle());
  TEST_ASSERT_EQUAL(1, count(s.out, LINE));
  // мусор не сдвигает таймер повтора
  l.tick(4000);
  TEST_ASSERT_EQUAL(2, count(s.out, LINE));
}

void test_unformattable_event_dropped() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  l.send(10000, mk());
  TEST_ASSERT_FALSE(l.idle());
  TEST_ASSERT_EQUAL(0, s.out.size());
  TEST_ASSERT_TRUE(l.tick(2100));
  TEST_ASSERT_TRUE(l.idle());
  TEST_ASSERT_FALSE(l.tick(2200));
}

void test_stale_ack_before_send_not_taken() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  s.feed("\x06");
  l.send(123, mk());
  TEST_ASSERT_FALSE(l.tick(2100));
  TEST_ASSERT_FALSE(l.idle());
  TEST_ASSERT_EQUAL(1, count(s.out, LINE));
}

void test_rejected_send_blocks_until_tick() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  settle(l, s);
  l.send(10000, mk());
  l.send(123, mk());  // игнорируется
  TEST_ASSERT_EQUAL(0, s.out.size());
  TEST_ASSERT_TRUE(l.tick(2100));
  TEST_ASSERT_TRUE(l.idle());
  l.send(123, mk());
  TEST_ASSERT_EQUAL(1, count(s.out, LINE));
}

// Новая строка (событие, контроль связи) — writeNew, повтор (после 0x15 и после 2 с) — write.
namespace {
struct CallLog : MemStream {
  std::string calls;   // по символу на запись: N — writeNew, R — write; h/e — контроль связи/событие
  size_t write(const uint8_t* p, size_t n) override {
    calls += 'R';
    calls += (n > 0 && p[0] == '1') ? 'h' : 'e';
    return MemStream::write(p, n);
  }
  size_t writeNew(const uint8_t* p, size_t n) override {
    calls += 'N';
    calls += (n > 0 && p[0] == '1') ? 'h' : 'e';
    return MemStream::write(p, n);
  }
};
}  // namespace

void test_new_lines_use_writeNew_repeats_use_write() {
  CallLog s;
  SurgardLink l(s, 1, 1);
  l.tick(0);                   // контроль связи
  s.feed("\x06");
  l.tick(100);
  l.send(123, mk());           // событие
  l.tick(200);
  s.feed("\x15");
  l.tick(300);                 // повтор после 0x15
  l.tick(2300);                // повтор после 2 с без ответа
  s.feed("\x06");
  TEST_ASSERT_TRUE(l.tick(2400));
  l.tick(30000);               // очередной контроль связи
  TEST_ASSERT_EQUAL_STRING("NhNeReReNh", s.calls.c_str());
}

void test_clock_wrap() {
  MemStream s;
  SurgardLink l(s, 1, 1);
  l.tick(0xFFFFFF00u);
  l.tick(0xFFFFFF00u + 2000);
  s.out.clear();
  l.send(123, mk());
  l.tick(0xFFFFFF00u + 2000);
  l.tick(0xFFFFFF00u + 4000);  // перешли через 2^32
  TEST_ASSERT_EQUAL(2, count(s.out, LINE));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_cid_line_exact);
  RUN_TEST(test_cid_restore_qualifier);
  RUN_TEST(test_cid_rejects_bad_fields);
  RUN_TEST(test_heartbeat_exact);
  RUN_TEST(test_ack_completes);
  RUN_TEST(test_nak_resends_immediately);
  RUN_TEST(test_silence_resends_every_2s);
  RUN_TEST(test_heartbeat_every_30s_when_idle);
  RUN_TEST(test_no_heartbeat_while_event_pending);
  RUN_TEST(test_hb_reply_not_taken_as_event_ack);
  RUN_TEST(test_junk_bytes_ignored);
  RUN_TEST(test_unformattable_event_dropped);
  RUN_TEST(test_stale_ack_before_send_not_taken);
  RUN_TEST(test_rejected_send_blocks_until_tick);
  RUN_TEST(test_new_lines_use_writeNew_repeats_use_write);
  RUN_TEST(test_clock_wrap);
  return UNITY_END();
}
