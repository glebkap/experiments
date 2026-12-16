// События, кодек отчёта и постоянная очередь события прибора.
#include <unity.h>

#include <string.h>
#include <vector>

#include "../support/fakes.h"
#include "events.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static Event mk(uint32_t evno, uint8_t qual = QUAL_EVENT, uint16_t code = 130, uint8_t part = 1,
                uint16_t zone = 5) {
  Event e;
  e.evno = evno; e.qual = qual; e.code = code; e.part = part; e.zone = zone;
  return e;
}

void test_report_roundtrip_8_events() {
  Event in[8];
  for (int i = 0; i < 8; i++)
    in[i] = mk(100 + i, (i & 1) ? QUAL_RESTORE : QUAL_EVENT, 100 + i * 100, i, 999 - i);
  uint8_t buf[REPORT_MAX_BYTES];
  size_t n = encodeReport(1234, 3700, in, 8, buf);
  TEST_ASSERT_EQUAL(5 + 10 * 8, n);
  TEST_ASSERT_EQUAL(0xD2, buf[0]);  // 1234 = 0x04D2, LE
  TEST_ASSERT_EQUAL(0x04, buf[1]);
  TEST_ASSERT_EQUAL(8, buf[4]);

  uint16_t obj = 0, batt = 0; Event out[REPORT_MAX_EVENTS]; size_t cnt = 0;
  TEST_ASSERT_TRUE(decodeReport(buf, n, &obj, &batt, out, &cnt));
  TEST_ASSERT_EQUAL(1234, obj);
  TEST_ASSERT_EQUAL(3700, batt);
  TEST_ASSERT_EQUAL(8, cnt);
  for (int i = 0; i < 8; i++) {
    TEST_ASSERT_EQUAL_UINT32(in[i].evno, out[i].evno);
    TEST_ASSERT_EQUAL(in[i].qual, out[i].qual);
    TEST_ASSERT_EQUAL(in[i].code, out[i].code);
    TEST_ASSERT_EQUAL(in[i].part, out[i].part);
    TEST_ASSERT_EQUAL(in[i].zone, out[i].zone);
  }
}

void test_empty_report_roundtrip() {
  uint8_t buf[REPORT_MAX_BYTES];
  TEST_ASSERT_EQUAL(5, encodeReport(7, 0, nullptr, 0, buf));
  uint16_t obj, batt; Event out[REPORT_MAX_EVENTS]; size_t cnt = 9;
  TEST_ASSERT_TRUE(decodeReport(buf, 5, &obj, &batt, out, &cnt));
  TEST_ASSERT_EQUAL(0, cnt);
}

// Собирает отчёт из одного события и подменяет одно поле.
static bool decodeOne(uint16_t object, const Event& e, size_t cnt_field = 1, int len_delta = 0) {
  Event in[1] = {mk(1)};
  uint8_t buf[REPORT_MAX_BYTES];
  encodeReport(1, 3000, in, 1, buf);
  buf[0] = object & 0xFF; buf[1] = object >> 8;
  buf[4] = (uint8_t)cnt_field;
  buf[5] = e.evno; buf[6] = e.evno >> 8; buf[7] = e.evno >> 16; buf[8] = e.evno >> 24;
  buf[9] = e.qual; buf[10] = e.code & 0xFF; buf[11] = e.code >> 8;
  buf[12] = e.part; buf[13] = e.zone & 0xFF; buf[14] = e.zone >> 8;
  uint16_t o, b; Event out[REPORT_MAX_EVENTS]; size_t c;
  return decodeReport(buf, 15 + len_delta, &o, &b, out, &c);
}

void test_decode_rejects_bad_fields() {
  TEST_ASSERT_TRUE(decodeOne(1, mk(1)));  // контроль: исходный отчёт верен
  TEST_ASSERT_FALSE(decodeOne(1, mk(1), 1, -1));   // короче
  TEST_ASSERT_FALSE(decodeOne(1, mk(1), 1, +1));   // длиннее
  TEST_ASSERT_FALSE(decodeOne(1, mk(1), 9));       // count > 8
  TEST_ASSERT_FALSE(decodeOne(0, mk(1)));          // object 0
  TEST_ASSERT_FALSE(decodeOne(10000, mk(1)));      // object 10000
  TEST_ASSERT_TRUE(decodeOne(9999, mk(1)));
  TEST_ASSERT_FALSE(decodeOne(1, mk(1, QUAL_EVENT, 99)));    // code < 100
  TEST_ASSERT_FALSE(decodeOne(1, mk(1, QUAL_EVENT, 1000)));  // code > 999
  TEST_ASSERT_FALSE(decodeOne(1, mk(1, 2)));                 // qual 2
  TEST_ASSERT_FALSE(decodeOne(1, mk(1, 0)));                 // qual 0
  TEST_ASSERT_FALSE(decodeOne(1, mk(1, QUAL_EVENT, 130, 100)));       // part > 99
  TEST_ASSERT_FALSE(decodeOne(1, mk(1, QUAL_EVENT, 130, 1, 1000)));   // zone > 999
  TEST_ASSERT_FALSE(decodeOne(1, mk(0)));                    // evno 0
  // Слишком короткий заголовок и пустой ввод.
  uint16_t o, b; Event out[REPORT_MAX_EVENTS]; size_t c;
  uint8_t z[4] = {1, 0, 0, 0};
  TEST_ASSERT_FALSE(decodeReport(z, 4, &o, &b, out, &c));
  TEST_ASSERT_FALSE(decodeReport(z, 0, &o, &b, out, &c));
}

void test_encode_rejects_bad_input() {
  Event in[9];
  for (int i = 0; i < 9; i++) in[i] = mk(i + 1);
  uint8_t buf[REPORT_MAX_BYTES];
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, in, 9, buf));
  TEST_ASSERT_EQUAL(0, encodeReport(0, 3000, in, 1, buf));
  TEST_ASSERT_EQUAL(0, encodeReport(10000, 3000, in, 1, buf));
  in[0].code = 99;
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, in, 1, buf));
  in[0] = mk(0);
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, in, 1, buf));
}

void test_evno_monotonic_across_restart() {
  MemKv kv;
  {
    EventQueue q(kv);
    TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 1));
    TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 130, 1, 2));
    TEST_ASSERT_EQUAL_UINT32(3, q.push(QUAL_RESTORE, 130, 1, 2));
  }
  EventQueue q2(kv);
  TEST_ASSERT_EQUAL(3, q2.size());
  TEST_ASSERT_EQUAL_UINT32(4, q2.push(QUAL_EVENT, 301, 0, 0));
  TEST_ASSERT_EQUAL(4, q2.size());
  Event e[4];
  TEST_ASSERT_EQUAL(4, q2.peek(e, 4));
  for (int i = 0; i < 4; i++) TEST_ASSERT_EQUAL_UINT32(i + 1, e[i].evno);
  TEST_ASSERT_EQUAL(QUAL_RESTORE, e[2].qual);
  TEST_ASSERT_EQUAL(301, e[3].code);
}

void test_evno_not_reused_after_ack_and_restart() {
  MemKv kv;
  {
    EventQueue q(kv);
    q.push(QUAL_EVENT, 130, 1, 1);
    q.push(QUAL_EVENT, 130, 1, 1);
    q.ackUpTo(2);
    TEST_ASSERT_EQUAL(0, q.size());
  }
  EventQueue q2(kv);
  TEST_ASSERT_EQUAL(0, q2.size());
  TEST_ASSERT_EQUAL_UINT32(3, q2.push(QUAL_EVENT, 130, 1, 1));
}

void test_ack_removes_prefix() {
  MemKv kv;
  EventQueue q(kv);
  for (int i = 0; i < 5; i++) q.push(QUAL_EVENT, 130, 1, i);
  q.ackUpTo(3);
  TEST_ASSERT_EQUAL(2, q.size());
  Event e[5];
  TEST_ASSERT_EQUAL(2, q.peek(e, 5));
  TEST_ASSERT_EQUAL_UINT32(4, e[0].evno);
  TEST_ASSERT_EQUAL_UINT32(5, e[1].evno);
  q.ackUpTo(3);  // повтор ничего не меняет
  TEST_ASSERT_EQUAL(2, q.size());
  q.ackUpTo(99);  // больше выданного: игнорируется
  TEST_ASSERT_EQUAL(2, q.size());
  // Состояние сохранено.
  EventQueue q2(kv);
  TEST_ASSERT_EQUAL(2, q2.size());
  TEST_ASSERT_EQUAL(1, q2.peek(e, 1));
  TEST_ASSERT_EQUAL_UINT32(4, e[0].evno);
  q.ackUpTo(5);
  TEST_ASSERT_EQUAL(0, q.size());
}

void test_ack_put_failure_still_removes() {
  MemKv kv;
  EventQueue q(kv);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_EVENT, 130, 1, 1);
  kv.fail_puts = true;
  q.ackUpTo(2);
  TEST_ASSERT_EQUAL(0, q.size());
  kv.fail_puts = false;
  EventQueue q2(kv);  // перезапуск: события вернутся
  TEST_ASSERT_EQUAL(2, q2.size());
}

void test_overflow_drops_oldest() {
  MemKv kv;
  EventQueue q(kv, 4);
  for (int i = 0; i < 5; i++) TEST_ASSERT_EQUAL_UINT32(i + 1, q.push(QUAL_EVENT, 130, 1, i));
  TEST_ASSERT_EQUAL(4, q.size());
  Event e[4];
  TEST_ASSERT_EQUAL(4, q.peek(e, 4));
  TEST_ASSERT_EQUAL_UINT32(2, e[0].evno);
  TEST_ASSERT_EQUAL_UINT32(5, e[3].evno);
}

void test_capacity_clamped_and_peek_max() {
  MemKv kv;
  EventQueue q(kv, 1000);  // зажимается до 32
  for (int i = 0; i < 40; i++) q.push(QUAL_EVENT, 130, 1, 1);
  TEST_ASSERT_EQUAL(32, q.size());
  Event e[3];
  TEST_ASSERT_EQUAL(3, q.peek(e, 3));
  TEST_ASSERT_EQUAL_UINT32(9, e[0].evno);
  TEST_ASSERT_EQUAL(0, q.peek(e, 0));
  MemKv kv2;
  EventQueue z(kv2, 0);  // зажимается до 1
  z.push(QUAL_EVENT, 130, 1, 1);
  z.push(QUAL_EVENT, 130, 1, 1);
  TEST_ASSERT_EQUAL(1, z.size());
}

void test_push_fails_when_store_fails() {
  MemKv kv;
  EventQueue q(kv);
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 1));
  kv.fail_puts = true;
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 1));
  TEST_ASSERT_EQUAL(1, q.size());
  kv.fail_puts = false;
  TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 130, 1, 1));  // счётчик не потерян
}

void test_push_fails_on_full_queue_keeps_state() {
  MemKv kv;
  EventQueue q(kv, 2);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_EVENT, 130, 1, 1);
  kv.fail_puts = true;
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 1));
  Event e[2];
  TEST_ASSERT_EQUAL(2, q.peek(e, 2));
  TEST_ASSERT_EQUAL_UINT32(1, e[0].evno);  // старое не вытеснено
}

void test_corrupt_blob_treated_as_missing() {
  MemKv kv;
  {
    EventQueue q(kv);
    q.push(QUAL_EVENT, 130, 1, 1);
    q.push(QUAL_EVENT, 130, 1, 1);
  }
  std::vector<uint8_t> good = kv.data["evq"];
  // неверная версия
  kv.data["evq"] = good; kv.data["evq"][0] ^= 0xFF;
  { EventQueue q(kv); TEST_ASSERT_EQUAL(0, q.size()); TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 1)); }
  // неверная длина
  kv.data["evq"] = good; kv.data["evq"].push_back(0);
  { EventQueue q(kv); TEST_ASSERT_EQUAL(0, q.size()); }
  // count больше 32
  kv.data["evq"] = good; kv.data["evq"][5] = 33;
  { EventQueue q(kv); TEST_ASSERT_EQUAL(0, q.size()); }
  // evno не возрастают (второй событие = первому)
  kv.data["evq"] = good;
  for (int i = 0; i < 4; i++) kv.data["evq"][6 + 10 + i] = kv.data["evq"][6 + i];
  { EventQueue q(kv); TEST_ASSERT_EQUAL(0, q.size()); }
  // evno больше сохранённого последнего
  kv.data["evq"] = good; kv.data["evq"][1] = 1;  // last = 1 при событиях 1, 2
  { EventQueue q(kv); TEST_ASSERT_EQUAL(0, q.size()); }
  // контроль: исходный блоб принимается
  kv.data["evq"] = good;
  { EventQueue q(kv); TEST_ASSERT_EQUAL(2, q.size()); }
}

void test_load_into_smaller_capacity_keeps_newest() {
  MemKv kv;
  {
    EventQueue q(kv, 8);
    for (int i = 0; i < 6; i++) q.push(QUAL_EVENT, 130, 1, 1);
  }
  EventQueue q(kv, 4);
  TEST_ASSERT_EQUAL(4, q.size());
  Event e[4];
  q.peek(e, 4);
  TEST_ASSERT_EQUAL_UINT32(3, e[0].evno);
  TEST_ASSERT_EQUAL_UINT32(7, q.push(QUAL_EVENT, 130, 1, 1));
}

void test_evno_counter_exhausted() {
  MemKv kv;
  {
    EventQueue q(kv);
    q.push(QUAL_EVENT, 130, 1, 1);
  }
  // Подменяем последний выданный evno на 0xFFFFFFFE (события нет в очереди: count = 0).
  std::vector<uint8_t> b = kv.data["evq"];
  b.resize(6);
  b[1] = 0xFE; b[2] = 0xFF; b[3] = 0xFF; b[4] = 0xFF; b[5] = 0;
  kv.data["evq"] = b;
  EventQueue q(kv);
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 1));
  TEST_ASSERT_EQUAL(0, q.size());
}

// Подтверждён номер больше выданного: очередь перенумеровывается с ack + 1 и записывается.
void test_resync_renumbers_and_persists() {
  MemKv kv;
  EventQueue q(kv);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_RESTORE, 120, 2, 7);
  q.push(QUAL_EVENT, 305, 0, 0);
  q.ackUpTo(1);
  TEST_ASSERT_EQUAL(2, q.size());
  TEST_ASSERT_FALSE(q.resyncAfter(3));   // не больше выданного — не рассинхронизация
  TEST_ASSERT_FALSE(q.resyncAfter(2));
  TEST_ASSERT_TRUE(q.resyncAfter(40));
  TEST_ASSERT_EQUAL_UINT32(42, q.lastEvno());
  Event e[2];
  TEST_ASSERT_EQUAL(2, q.peek(e, 2));
  TEST_ASSERT_EQUAL_UINT32(41, e[0].evno);
  TEST_ASSERT_EQUAL(QUAL_RESTORE, e[0].qual);
  TEST_ASSERT_EQUAL(120, e[0].code);
  TEST_ASSERT_EQUAL(2, e[0].part);
  TEST_ASSERT_EQUAL(7, e[0].zone);
  TEST_ASSERT_EQUAL_UINT32(42, e[1].evno);
  TEST_ASSERT_EQUAL(305, e[1].code);
  TEST_ASSERT_EQUAL_UINT32(43, q.push(QUAL_EVENT, 601, 0, 0));
  // После перезапуска — те же номера.
  EventQueue q2(kv);
  TEST_ASSERT_EQUAL(3, q2.size());
  TEST_ASSERT_EQUAL_UINT32(43, q2.lastEvno());
  Event f[3];
  q2.peek(f, 3);
  TEST_ASSERT_EQUAL_UINT32(41, f[0].evno);
  TEST_ASSERT_EQUAL_UINT32(43, f[2].evno);
  // Обычные подтверждения дальше работают по новым номерам.
  q2.ackUpTo(42);
  TEST_ASSERT_EQUAL(1, q2.size());
}

void test_resync_empty_queue_adopts_number() {
  MemKv kv;
  EventQueue q(kv);
  TEST_ASSERT_TRUE(q.resyncAfter(17));
  TEST_ASSERT_EQUAL(0, q.size());
  TEST_ASSERT_EQUAL_UINT32(17, q.lastEvno());
  EventQueue q2(kv);
  TEST_ASSERT_EQUAL_UINT32(18, q2.push(QUAL_EVENT, 130, 1, 1));
}

void test_resync_failure_changes_nothing() {
  MemKv kv;
  EventQueue q(kv);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_EVENT, 130, 1, 2);
  kv.fail_puts = true;
  TEST_ASSERT_FALSE(q.resyncAfter(10));
  kv.fail_puts = false;
  TEST_ASSERT_EQUAL_UINT32(2, q.lastEvno());
  Event e[1];
  q.peek(e, 1);
  TEST_ASSERT_EQUAL_UINT32(1, e[0].evno);
  // Новые номера не помещаются под 0xFFFFFFFE.
  TEST_ASSERT_FALSE(q.resyncAfter(0xFFFFFFFDu));
  TEST_ASSERT_FALSE(q.resyncAfter(0xFFFFFFFFu));
  TEST_ASSERT_TRUE(q.resyncAfter(0xFFFFFFFCu));
  TEST_ASSERT_EQUAL_UINT32(0xFFFFFFFEu, q.lastEvno());
}

// --- переполнение: тревоги вытесняются последними (решение владельца от 2026-12-16) ---

static std::vector<uint16_t> codes(const EventQueue& q) {
  Event e[EventQueue::kMaxQueue];
  size_t n = q.peek(e, EventQueue::kMaxQueue);
  std::vector<uint16_t> v;
  for (size_t i = 0; i < n; i++) v.push_back(e[i].code);
  return v;
}

static std::vector<uint32_t> evnos(const EventQueue& q) {
  Event e[EventQueue::kMaxQueue];
  size_t n = q.peek(e, EventQueue::kMaxQueue);
  std::vector<uint32_t> v;
  for (size_t i = 0; i < n; i++) v.push_back(e[i].evno);
  return v;
}

void test_service_class() {
  for (uint16_t c : {300, 302, 305, 333, 399, 600, 601, 602, 699}) TEST_ASSERT_TRUE(isServiceEvent(c));
  for (uint16_t c : {100, 110, 120, 130, 299, 400, 401, 407, 499, 570, 599, 700, 999})
    TEST_ASSERT_FALSE(isServiceEvent(c));
}

// Новый E602 заменяет стоящий в очереди: тот удаляется, новый — в конец с новым номером.
void test_periodic_test_replaces_queued_one() {
  MemKv kv;
  EventQueue q(kv);
  q.push(QUAL_EVENT, 130, 1, 1);   // 1
  q.push(QUAL_EVENT, 602, 0, 0);   // 2
  q.push(QUAL_EVENT, 120, 1, 2);   // 3
  size_t puts = kv.puts;
  TEST_ASSERT_EQUAL_UINT32(4, q.push(QUAL_EVENT, 602, 0, 0));
  TEST_ASSERT_EQUAL(puts + 1, kv.puts);   // одна запись на push
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 4}) == evnos(q));
  TEST_ASSERT_TRUE((std::vector<uint16_t>{130, 120, 602}) == codes(q));
  for (int i = 0; i < 50; i++) q.push(QUAL_EVENT, 602, 0, 0);
  TEST_ASSERT_TRUE((std::vector<uint16_t>{130, 120, 602}) == codes(q));
  TEST_ASSERT_EQUAL_UINT32(54, q.lastEvno());
  EventQueue q2(kv);   // записано
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 54}) == evnos(q2));
  // Отказ записи — прежний тест остаётся.
  kv.fail_puts = true;
  TEST_ASSERT_EQUAL_UINT32(0, q2.push(QUAL_EVENT, 602, 0, 0));
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 54}) == evnos(q2));
}

// Переполнение при тревоге: вытесняется самое старое служебное событие, без них — самое старое.
void test_overflow_alarm_evicts_oldest_service_first() {
  MemKv kv;
  EventQueue q(kv, 4);
  q.push(QUAL_EVENT, 130, 1, 1);     // 1
  q.push(QUAL_EVENT, 305, 0, 0);     // 2
  q.push(QUAL_RESTORE, 130, 1, 1);   // 3
  q.push(QUAL_EVENT, 302, 0, 0);     // 4
  size_t puts = kv.puts;
  TEST_ASSERT_EQUAL_UINT32(5, q.push(QUAL_EVENT, 120, 1, 2));
  TEST_ASSERT_EQUAL(puts + 1, kv.puts);
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 4, 5}) == evnos(q));
  TEST_ASSERT_EQUAL_UINT32(6, q.push(QUAL_EVENT, 401, 1, 0));   // снятие — класс тревог
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 5, 6}) == evnos(q));
  TEST_ASSERT_EQUAL_UINT32(7, q.push(QUAL_EVENT, 130, 1, 3));   // служебных нет — самое старое
  TEST_ASSERT_TRUE((std::vector<uint32_t>{3, 5, 6, 7}) == evnos(q));
  EventQueue q2(kv, 4);
  TEST_ASSERT_TRUE((std::vector<uint32_t>{3, 5, 6, 7}) == evnos(q2));
}

// Переполнение при служебном событии: вытесняется самое старое служебное.
void test_overflow_service_evicts_oldest_service() {
  MemKv kv;
  EventQueue q(kv, 4);
  q.push(QUAL_EVENT, 130, 1, 1);   // 1
  q.push(QUAL_EVENT, 301, 0, 0);   // 2
  q.push(QUAL_EVENT, 130, 1, 2);   // 3
  q.push(QUAL_EVENT, 602, 0, 0);   // 4
  TEST_ASSERT_EQUAL_UINT32(5, q.push(QUAL_EVENT, 601, 0, 0));
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 4, 5}) == evnos(q));
  TEST_ASSERT_EQUAL_UINT32(6, q.push(QUAL_RESTORE, 302, 0, 0));
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 3, 5, 6}) == evnos(q));
}

// Служебное событие тревогу не вытесняет: при очереди из одних тревог оно не ставится.
void test_overflow_service_not_queued_over_alarms() {
  MemKv kv;
  EventQueue q(kv, 3);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_RESTORE, 130, 1, 1);
  q.push(QUAL_EVENT, 110, 1, 2);
  std::vector<uint8_t> before = kv.data["evq"];
  size_t puts = kv.puts;
  for (uint16_t c : {305, 302, 602, 601, 350}) TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, c, 0, 0));
  TEST_ASSERT_EQUAL(puts, kv.puts);
  TEST_ASSERT_TRUE(before == kv.data["evq"]);
  TEST_ASSERT_EQUAL_UINT32(3, q.lastEvno());
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 2, 3}) == evnos(q));
  TEST_ASSERT_EQUAL_UINT32(4, q.push(QUAL_EVENT, 130, 1, 3));   // тревога — как прежде
  TEST_ASSERT_TRUE((std::vector<uint32_t>{2, 3, 4}) == evnos(q));
}

// Оставшийся предел: 40 тревог без служебных — 8 самых старых потеряны.
void test_40_alarms_lose_oldest_8() {
  MemKv kv;
  EventQueue q(kv);
  for (int i = 0; i < 40; i++) TEST_ASSERT_EQUAL_UINT32(i + 1, q.push(QUAL_EVENT, 130, 1, (uint16_t)(i + 1)));
  std::vector<uint32_t> v = evnos(q);
  TEST_ASSERT_EQUAL(32, v.size());
  for (size_t i = 0; i < 32; i++) TEST_ASSERT_EQUAL_UINT32(9 + i, v[i]);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_report_roundtrip_8_events);
  RUN_TEST(test_empty_report_roundtrip);
  RUN_TEST(test_decode_rejects_bad_fields);
  RUN_TEST(test_encode_rejects_bad_input);
  RUN_TEST(test_evno_monotonic_across_restart);
  RUN_TEST(test_evno_not_reused_after_ack_and_restart);
  RUN_TEST(test_ack_removes_prefix);
  RUN_TEST(test_ack_put_failure_still_removes);
  RUN_TEST(test_overflow_drops_oldest);
  RUN_TEST(test_capacity_clamped_and_peek_max);
  RUN_TEST(test_push_fails_when_store_fails);
  RUN_TEST(test_push_fails_on_full_queue_keeps_state);
  RUN_TEST(test_corrupt_blob_treated_as_missing);
  RUN_TEST(test_load_into_smaller_capacity_keeps_newest);
  RUN_TEST(test_evno_counter_exhausted);
  RUN_TEST(test_resync_renumbers_and_persists);
  RUN_TEST(test_resync_empty_queue_adopts_number);
  RUN_TEST(test_resync_failure_changes_nothing);
  RUN_TEST(test_service_class);
  RUN_TEST(test_periodic_test_replaces_queued_one);
  RUN_TEST(test_overflow_alarm_evicts_oldest_service_first);
  RUN_TEST(test_overflow_service_evicts_oldest_service);
  RUN_TEST(test_overflow_service_not_queued_over_alarms);
  RUN_TEST(test_40_alarms_lose_oldest_8);
  return UNITY_END();
}
