// События, кодек отчёта и постоянная очередь события прибора.
#include <unity.h>

#include <string.h>
#include <vector>

#include "../support/fakes.h"
#include "events.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static FakeRng g_rng(7);   // эпохи очередей тестов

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
  size_t n = encodeReport(1234, 3700, 0xA1B2C3D4u, in, 8, buf);
  TEST_ASSERT_EQUAL(9 + 10 * 8, n);
  TEST_ASSERT_EQUAL(0xD2, buf[0]);  // 1234 = 0x04D2, LE
  TEST_ASSERT_EQUAL(0x04, buf[1]);
  TEST_ASSERT_EQUAL_HEX8(0xD4, buf[4]);   // эпоха, LE
  TEST_ASSERT_EQUAL_HEX8(0xA1, buf[7]);
  TEST_ASSERT_EQUAL(8, buf[8]);

  uint16_t obj = 0, batt = 0; uint32_t ep = 0; Event out[REPORT_MAX_EVENTS]; size_t cnt = 0;
  TEST_ASSERT_TRUE(decodeReport(buf, n, &obj, &batt, &ep, out, &cnt));
  TEST_ASSERT_EQUAL(1234, obj);
  TEST_ASSERT_EQUAL(3700, batt);
  TEST_ASSERT_EQUAL_HEX32(0xA1B2C3D4u, ep);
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
  TEST_ASSERT_EQUAL(9, encodeReport(7, 0, 1, nullptr, 0, buf));
  uint16_t obj, batt; uint32_t ep; Event out[REPORT_MAX_EVENTS]; size_t cnt = 9;
  TEST_ASSERT_TRUE(decodeReport(buf, 9, &obj, &batt, &ep, out, &cnt));
  TEST_ASSERT_EQUAL(0, cnt);
}

// Собирает отчёт из одного события и подменяет одно поле.
static bool decodeOne(uint16_t object, const Event& e, size_t cnt_field = 1, int len_delta = 0,
                      uint32_t epoch = 5) {
  Event in[1] = {mk(1)};
  uint8_t buf[REPORT_MAX_BYTES];
  encodeReport(1, 3000, 5, in, 1, buf);
  buf[0] = object & 0xFF; buf[1] = object >> 8;
  buf[4] = epoch; buf[5] = epoch >> 8; buf[6] = epoch >> 16; buf[7] = epoch >> 24;
  buf[8] = (uint8_t)cnt_field;
  buf[9] = e.evno; buf[10] = e.evno >> 8; buf[11] = e.evno >> 16; buf[12] = e.evno >> 24;
  buf[13] = e.qual; buf[14] = e.code & 0xFF; buf[15] = e.code >> 8;
  buf[16] = e.part; buf[17] = e.zone & 0xFF; buf[18] = e.zone >> 8;
  uint16_t o, b; uint32_t ep; Event out[REPORT_MAX_EVENTS]; size_t c;
  return decodeReport(buf, 19 + len_delta, &o, &b, &ep, out, &c);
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
  TEST_ASSERT_FALSE(decodeOne(1, mk(1), 1, 0, 0));           // эпоха 0
  TEST_ASSERT_TRUE(decodeOne(1, mk(1), 1, 0, 0xFFFFFFFFu));
  // Слишком короткий заголовок и пустой ввод.
  uint16_t o, b; uint32_t ep; Event out[REPORT_MAX_EVENTS]; size_t c;
  uint8_t z[8] = {1, 0, 0, 0, 1, 0, 0, 0};
  TEST_ASSERT_FALSE(decodeReport(z, 8, &o, &b, &ep, out, &c));
  TEST_ASSERT_FALSE(decodeReport(z, 0, &o, &b, &ep, out, &c));
}

void test_encode_rejects_bad_input() {
  Event in[9];
  for (int i = 0; i < 9; i++) in[i] = mk(i + 1);
  uint8_t buf[REPORT_MAX_BYTES];
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, 1, in, 9, buf));
  TEST_ASSERT_EQUAL(0, encodeReport(0, 3000, 1, in, 1, buf));
  TEST_ASSERT_EQUAL(0, encodeReport(10000, 3000, 1, in, 1, buf));
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, 0, in, 1, buf));   // эпоха 0
  in[0].code = 99;
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, 1, in, 1, buf));
  in[0] = mk(0);
  TEST_ASSERT_EQUAL(0, encodeReport(1, 3000, 1, in, 1, buf));
}

void test_evno_monotonic_across_restart() {
  MemKv kv;
  {
    EventQueue q(kv, g_rng);
    TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 1));
    TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 130, 1, 2));
    TEST_ASSERT_EQUAL_UINT32(3, q.push(QUAL_RESTORE, 130, 1, 2));
  }
  EventQueue q2(kv, g_rng);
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
    EventQueue q(kv, g_rng);
    q.push(QUAL_EVENT, 130, 1, 1);
    q.push(QUAL_EVENT, 130, 1, 2);
    q.ackUpTo(2);
    TEST_ASSERT_EQUAL(0, q.size());
  }
  EventQueue q2(kv, g_rng);
  TEST_ASSERT_EQUAL(0, q2.size());
  TEST_ASSERT_EQUAL_UINT32(3, q2.push(QUAL_EVENT, 130, 1, 1));
}

void test_ack_removes_prefix() {
  MemKv kv;
  EventQueue q(kv, g_rng);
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
  EventQueue q2(kv, g_rng);
  TEST_ASSERT_EQUAL(2, q2.size());
  TEST_ASSERT_EQUAL(1, q2.peek(e, 1));
  TEST_ASSERT_EQUAL_UINT32(4, e[0].evno);
  q.ackUpTo(5);
  TEST_ASSERT_EQUAL(0, q.size());
}

void test_ack_put_failure_still_removes() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_EVENT, 130, 1, 2);
  kv.fail_puts = true;
  q.ackUpTo(2);
  TEST_ASSERT_EQUAL(0, q.size());
  kv.fail_puts = false;
  EventQueue q2(kv, g_rng);  // перезапуск: события вернутся
  TEST_ASSERT_EQUAL(2, q2.size());
}

void test_overflow_drops_oldest() {
  MemKv kv;
  EventQueue q(kv, g_rng, 4);
  for (int i = 0; i < 5; i++) TEST_ASSERT_EQUAL_UINT32(i + 1, q.push(QUAL_EVENT, 130, 1, i));
  TEST_ASSERT_EQUAL(4, q.size());
  Event e[4];
  TEST_ASSERT_EQUAL(4, q.peek(e, 4));
  TEST_ASSERT_EQUAL_UINT32(2, e[0].evno);
  TEST_ASSERT_EQUAL_UINT32(5, e[3].evno);
}

void test_capacity_clamped_and_peek_max() {
  MemKv kv;
  EventQueue q(kv, g_rng, 1000);  // зажимается до 32
  for (int i = 0; i < 40; i++) q.push(QUAL_EVENT, 130, 1, (uint16_t)(i + 1));
  TEST_ASSERT_EQUAL(32, q.size());
  Event e[3];
  TEST_ASSERT_EQUAL(3, q.peek(e, 3));
  TEST_ASSERT_EQUAL_UINT32(9, e[0].evno);
  TEST_ASSERT_EQUAL(0, q.peek(e, 0));
  MemKv kv2;
  EventQueue z(kv2, g_rng, 0);  // зажимается до 1
  z.push(QUAL_EVENT, 130, 1, 1);
  z.push(QUAL_EVENT, 130, 1, 2);
  TEST_ASSERT_EQUAL(1, z.size());
}

void test_push_fails_when_store_fails() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 1));
  kv.fail_puts = true;
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 2));
  TEST_ASSERT_EQUAL(1, q.size());
  kv.fail_puts = false;
  TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 130, 1, 2));  // счётчик не потерян
}

void test_push_fails_on_full_queue_keeps_state() {
  MemKv kv;
  EventQueue q(kv, g_rng, 2);
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_EVENT, 130, 1, 2);
  kv.fail_puts = true;
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 3));
  Event e[2];
  TEST_ASSERT_EQUAL(2, q.peek(e, 2));
  TEST_ASSERT_EQUAL_UINT32(1, e[0].evno);  // старое не вытеснено
}

void test_corrupt_blob_treated_as_missing() {
  MemKv kv;
  {
    EventQueue q(kv, g_rng);
    q.push(QUAL_EVENT, 130, 1, 1);
    q.push(QUAL_EVENT, 130, 1, 2);
  }
  std::vector<uint8_t> good = kv.data["evq"];
  // неверная версия
  kv.data["evq"] = good; kv.data["evq"][0] ^= 0xFF;
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(0, q.size()); TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 1)); }
  // неверная длина
  kv.data["evq"] = good; kv.data["evq"].push_back(0);
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(0, q.size()); }
  // count больше 32
  kv.data["evq"] = good; kv.data["evq"][9] = 33;
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(0, q.size()); }
  // evno не возрастают (второй событие = первому)
  kv.data["evq"] = good;
  for (int i = 0; i < 4; i++) kv.data["evq"][10 + 10 + i] = kv.data["evq"][10 + i];
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(0, q.size()); }
  // evno больше сохранённого последнего
  kv.data["evq"] = good; kv.data["evq"][5] = 1;  // last = 1 при событиях 1, 2
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(0, q.size()); }
  // эпоха 0
  kv.data["evq"] = good;
  for (int i = 1; i <= 4; i++) kv.data["evq"][i] = 0;
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(0, q.size()); TEST_ASSERT_TRUE(q.epoch() != 0); }
  // контроль: исходный блоб принимается
  kv.data["evq"] = good;
  { EventQueue q(kv, g_rng); TEST_ASSERT_EQUAL(2, q.size()); }
}

void test_load_into_smaller_capacity_keeps_newest() {
  MemKv kv;
  {
    EventQueue q(kv, g_rng, 8);
    for (int i = 0; i < 6; i++) q.push(QUAL_EVENT, 130, 1, (uint16_t)(i + 1));
  }
  EventQueue q(kv, g_rng, 4);
  TEST_ASSERT_EQUAL(4, q.size());
  Event e[4];
  q.peek(e, 4);
  TEST_ASSERT_EQUAL_UINT32(3, e[0].evno);
  TEST_ASSERT_EQUAL_UINT32(7, q.push(QUAL_EVENT, 130, 1, 7));
}

void test_evno_counter_exhausted() {
  MemKv kv;
  {
    EventQueue q(kv, g_rng);
    q.push(QUAL_EVENT, 130, 1, 1);
  }
  // Подменяем последний выданный evno на 0xFFFFFFFE (события нет в очереди: count = 0).
  std::vector<uint8_t> b = kv.data["evq"];
  b.resize(10);
  b[5] = 0xFE; b[6] = 0xFF; b[7] = 0xFF; b[8] = 0xFF; b[9] = 0;
  kv.data["evq"] = b;
  EventQueue q(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 1));
  TEST_ASSERT_EQUAL(0, q.size());
}

// Подтверждён номер больше выданного: очередь перенумеровывается с ack + 1 и записывается.
void test_resync_renumbers_and_persists() {
  MemKv kv;
  EventQueue q(kv, g_rng);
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
  EventQueue q2(kv, g_rng);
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
  EventQueue q(kv, g_rng);
  TEST_ASSERT_TRUE(q.resyncAfter(17));
  TEST_ASSERT_EQUAL(0, q.size());
  TEST_ASSERT_EQUAL_UINT32(17, q.lastEvno());
  EventQueue q2(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(18, q2.push(QUAL_EVENT, 130, 1, 1));
}

void test_resync_failure_changes_nothing() {
  MemKv kv;
  EventQueue q(kv, g_rng);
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

// --- повтор последнего недоставленного состояния зоны не ставится (решение владельца от 2026-12-16) ---

// Последнее событие той же зоны (код, раздел, зона) в очереди с тем же квалификатором: новое не
// ставится — 0, ни одной записи в kv, состояние прежнее.
void test_repeat_of_latest_undelivered_not_queued() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 130, 1, 6));   // другая зона между ними
  std::vector<uint8_t> before = kv.data["evq"];
  size_t puts = kv.puts;
  for (int i = 0; i < 40; i++) TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL(puts, kv.puts);
  TEST_ASSERT_TRUE(before == kv.data["evq"]);
  TEST_ASSERT_EQUAL_UINT32(2, q.lastEvno());
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 2}) == evnos(q));
  // Прежнее состояние и после перезапуска: следующий номер — 3.
  EventQueue q2(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(0, q2.push(QUAL_EVENT, 130, 1, 6));
  TEST_ASSERT_EQUAL_UINT32(3, q2.push(QUAL_EVENT, 120, 1, 6));
}

// Тревога — восстановление — тревога одной зоны: все три в очереди; повтор восстановления — нет.
void test_alarm_restore_alarm_all_queued() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_RESTORE, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_RESTORE, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(3, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(4, q.push(QUAL_RESTORE, 130, 1, 5));
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 2, 3, 4}) == evnos(q));
}

// Тот же код в другой зоне, в другом разделе, другой код в той же зоне — ставятся.
void test_same_code_other_zone_or_partition_queued() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 130, 1, 6));
  TEST_ASSERT_EQUAL_UINT32(3, q.push(QUAL_EVENT, 130, 2, 5));
  TEST_ASSERT_EQUAL_UINT32(4, q.push(QUAL_EVENT, 120, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 130, 2, 5));
  TEST_ASSERT_EQUAL(4, q.size());
}

// Стоявшее событие подтверждено (доставлено) — такое же ставится снова.
void test_repeat_queued_again_after_ack() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(2, q.push(QUAL_EVENT, 120, 1, 6));
  q.ackUpTo(1);
  TEST_ASSERT_EQUAL_UINT32(3, q.push(QUAL_EVENT, 130, 1, 5));
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 120, 1, 6));   // этот ещё не доставлен
  TEST_ASSERT_TRUE((std::vector<uint32_t>{2, 3}) == evnos(q));
}

// Периодический тест — частный случай: стоящий в очереди E602 остаётся, новый не ставится
// (ничего не удаляется и не пишется); после доставки следующий ставится.
void test_periodic_test_queued_once() {
  MemKv kv;
  EventQueue q(kv, g_rng);
  q.push(QUAL_EVENT, 130, 1, 1);   // 1
  q.push(QUAL_EVENT, 602, 0, 0);   // 2
  q.push(QUAL_EVENT, 120, 1, 2);   // 3
  std::vector<uint8_t> before = kv.data["evq"];
  size_t puts = kv.puts;
  for (int i = 0; i < 50; i++) TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 602, 0, 0));
  TEST_ASSERT_EQUAL(puts, kv.puts);
  TEST_ASSERT_TRUE(before == kv.data["evq"]);
  TEST_ASSERT_TRUE((std::vector<uint32_t>{1, 2, 3}) == evnos(q));
  TEST_ASSERT_TRUE((std::vector<uint16_t>{130, 602, 120}) == codes(q));
  TEST_ASSERT_EQUAL_UINT32(3, q.lastEvno());
  q.ackUpTo(2);
  TEST_ASSERT_EQUAL_UINT32(4, q.push(QUAL_EVENT, 602, 0, 0));
  TEST_ASSERT_EQUAL_UINT32(0, q.push(QUAL_EVENT, 602, 0, 0));
  TEST_ASSERT_TRUE((std::vector<uint32_t>{3, 4}) == evnos(q));
}

// Переполнение при тревоге: вытесняется самое старое служебное событие, без них — самое старое.
void test_overflow_alarm_evicts_oldest_service_first() {
  MemKv kv;
  EventQueue q(kv, g_rng, 4);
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
  EventQueue q2(kv, g_rng, 4);
  TEST_ASSERT_TRUE((std::vector<uint32_t>{3, 5, 6, 7}) == evnos(q2));
}

// Переполнение при служебном событии: вытесняется самое старое служебное.
void test_overflow_service_evicts_oldest_service() {
  MemKv kv;
  EventQueue q(kv, g_rng, 4);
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
  EventQueue q(kv, g_rng, 3);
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
  EventQueue q(kv, g_rng);
  for (int i = 0; i < 40; i++) TEST_ASSERT_EQUAL_UINT32(i + 1, q.push(QUAL_EVENT, 130, 1, (uint16_t)(i + 1)));
  std::vector<uint32_t> v = evnos(q);
  TEST_ASSERT_EQUAL(32, v.size());
  for (size_t i = 0; i < 32; i++) TEST_ASSERT_EQUAL_UINT32(9 + i, v[i]);
}

// --- эпоха нумерации ---

// Генератор с заданной последовательностью u32 (LE), затем нули.
struct SeqRng : Rng {
  std::vector<uint32_t> v;
  size_t i = 0;
  explicit SeqRng(std::vector<uint32_t> vals) : v(vals) {}
  void fill(uint8_t* buf, size_t n) override {
    for (size_t k = 0; k < n; k += 4) {
      uint32_t x = i < v.size() ? v[i++] : 0;
      for (size_t j = 0; j < 4 && k + j < n; j++) buf[k + j] = (uint8_t)(x >> (8 * j));
    }
  }
};

void test_epoch_created_persisted_and_kept() {
  MemKv kv;
  SeqRng r1({0, 0x12345678u});   // 0 — не эпоха, берётся следующее
  EventQueue q(kv, r1);
  TEST_ASSERT_EQUAL_HEX32(0x12345678u, q.epoch());
  TEST_ASSERT_EQUAL_UINT32(0, q.lastEvno());
  q.push(QUAL_EVENT, 130, 1, 1);
  q.push(QUAL_EVENT, 130, 1, 2);
  SeqRng r2({0x9999u});
  EventQueue q2(kv, r2);           // перезапуск: эпоха из записи
  TEST_ASSERT_EQUAL_HEX32(0x12345678u, q2.epoch());
  TEST_ASSERT_EQUAL(2, q2.size());
  TEST_ASSERT_TRUE(q2.clear());
  TEST_ASSERT_EQUAL_HEX32(0x12345678u, q2.epoch());
  EventQueue q3(kv, r2);
  TEST_ASSERT_EQUAL_HEX32(0x12345678u, q3.epoch());
  TEST_ASSERT_EQUAL_UINT32(2, q3.lastEvno());
  TEST_ASSERT_TRUE(q3.resyncAfter(10));
  TEST_ASSERT_EQUAL_HEX32(0x12345678u, q3.epoch());
  q3.ackUpTo(10);
  EventQueue q4(kv, r2);
  TEST_ASSERT_EQUAL_HEX32(0x12345678u, q4.epoch());
  TEST_ASSERT_EQUAL_UINT32(10, q4.lastEvno());
}

void test_lost_record_gets_new_epoch() {
  MemKv kv;
  SeqRng r1({0xAAAA0001u});
  {
    EventQueue q(kv, r1);
    q.push(QUAL_EVENT, 130, 1, 1);
    q.push(QUAL_EVENT, 130, 1, 2);
  }
  kv.del("evq");
  SeqRng r2({0xBBBB0002u});
  EventQueue q(kv, r2);
  TEST_ASSERT_EQUAL_HEX32(0xBBBB0002u, q.epoch());
  TEST_ASSERT_EQUAL(0, q.size());
  TEST_ASSERT_EQUAL_UINT32(1, q.push(QUAL_EVENT, 130, 1, 3));
  SeqRng r3({0xCCCC0003u});
  EventQueue q2(kv, r3);
  TEST_ASSERT_EQUAL_HEX32(0xBBBB0002u, q2.epoch());   // записана с событием
}

// Запись в прежней раскладке (версия 1, без эпохи) негодна: очередь пуста, номер 0, новая эпоха.
void test_old_layout_record_invalid() {
  MemKv kv;
  std::vector<uint8_t> b = {1, 2, 0, 0, 0, 2};   // версия 1 | last 2 | count 2
  for (uint8_t n = 1; n <= 2; n++) {
    uint8_t e[10] = {n, 0, 0, 0, QUAL_EVENT, 130, 0, 1, 1, 0};
    b.insert(b.end(), e, e + 10);
  }
  kv.data["evq"] = b;
  SeqRng r({0x0D0D0D0Du});
  EventQueue q(kv, r);
  TEST_ASSERT_EQUAL(0, q.size());
  TEST_ASSERT_EQUAL_UINT32(0, q.lastEvno());
  TEST_ASSERT_EQUAL_HEX32(0x0D0D0D0Du, q.epoch());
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
  RUN_TEST(test_repeat_of_latest_undelivered_not_queued);
  RUN_TEST(test_alarm_restore_alarm_all_queued);
  RUN_TEST(test_same_code_other_zone_or_partition_queued);
  RUN_TEST(test_repeat_queued_again_after_ack);
  RUN_TEST(test_periodic_test_queued_once);
  RUN_TEST(test_overflow_alarm_evicts_oldest_service_first);
  RUN_TEST(test_overflow_service_evicts_oldest_service);
  RUN_TEST(test_overflow_service_not_queued_over_alarms);
  RUN_TEST(test_40_alarms_lose_oldest_8);
  RUN_TEST(test_epoch_created_persisted_and_kept);
  RUN_TEST(test_lost_record_gets_new_epoch);
  RUN_TEST(test_old_layout_record_invalid);
  return UNITY_END();
}
