// Логика объектового прибора: расписание передач, события, таймеры.
#include <unity.h>

#include <string.h>
#include <memory>
#include <vector>

#include "../support/fakes.h"
#include "events.h"
#include "frames.h"
#include "noise_ik.h"
#include "object_core.h"
#include "session.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static FakeRng g_rng(9);   // эпохи временных EventQueue тестов

static KeyPair makeKeys(FakeRng& rng) {
  uint8_t priv[32];
  rng.fill(priv, 32);
  KeyPair kp;
  keypairFromPriv(priv, &kp);
  return kp;
}

static ObjectCfg defaultCfg() {
  ObjectCfg c{};
  c.object = 1234;
  c.test_period_min = 30;
  c.fast_retries = 4;
  c.batt_low_mv = 3300;
  c.screen_s = 0;
  for (size_t i = 0; i < INPUT_COUNT; i++) c.in[i].purpose = Purpose::Off;
  return c;
}

// Отчёт, принятый базовым.
struct Report {
  uint16_t batt_mv;
  uint32_t epoch;
  size_t count;
  Event ev[REPORT_MAX_EVENTS];
};

// Стенд: прибор, базовый (BaseSessions) и часы. Базовый отвечает, пока answers.
struct Rig {
  FakeRng key_rng{100}, base_rng{200}, dev_rng{300};
  KeyPair base_kp, dev_kp;
  BaseSessions base;
  FakeRadio radio;
  MemKv kv;
  bool seeded;                     // kv заполнен до создания прибора
  ObjectCore core;
  uint32_t now;
  bool answers = true;
  uint32_t ack_once = 0;           // не 0 — следующий ACK несёт этот номер (базовый помнит больший)
  uint32_t last_sid = 0;           // sid последнего принятого DATA
  size_t seen = 0;                 // кадры радио, уже обработанные стендом
  std::vector<uint32_t> times;     // момент отправки каждого кадра
  std::vector<Report> reports;

  explicit Rig(const ObjectCfg& cfg = defaultCfg(), uint32_t start = 1000,
               const std::vector<uint8_t>& evq = std::vector<uint8_t>(),
               uint32_t fast_ms = ObjectCore::kFastMs)
      : base_kp(makeKeys(key_rng)),
        dev_kp(makeKeys(dev_rng)),
        base(base_kp, base_rng),
        seeded(!evq.empty() && kv.put("evq", evq.data(), evq.size())),
        core(cfg, dev_kp, base_kp.pub, radio, dev_rng, kv, fast_ms),
        now(start) {}

  // Новые кадры прибора: отметить время, при answers передать базовому и вернуть ответ.
  void pump() {
    while (seen < radio.sent.size()) {
      std::vector<uint8_t> f = radio.sent[seen++];
      times.push_back(now);
      if (!answers) continue;
      uint8_t out[kMaxFrame], pt[kMaxPlain];
      size_t out_len = 0;
      RxData d;
      BaseSessions::Rx rx = base.onFrame(f.data(), f.size(), out, &out_len, pt, &d);
      if (rx == BaseSessions::Rx::Reply) {
        core.onFrame(out, out_len, now);
      } else if (rx == BaseSessions::Rx::Data) {
        Report r;
        uint16_t object = 0;
        TEST_ASSERT_TRUE(decodeReport(pt, d.pt_len, &object, &r.batt_mv, &r.epoch, r.ev, &r.count));
        TEST_ASSERT_EQUAL(1234, object);
        TEST_ASSERT_TRUE(r.count > 0);
        reports.push_back(r);
        last_sid = d.sid;
        uint32_t ack = ack_once != 0 ? ack_once : r.ev[r.count - 1].evno;
        ack_once = 0;
        size_t n = base.sealAck(d.sid, ack, out);
        TEST_ASSERT_TRUE(n > 0);
        core.onFrame(out, n, now);
      }
    }
  }

  // Пропустить ещё не обработанные кадры (базовый их «не слышал»).
  void drop() {
    while (seen < radio.sent.size()) {
      seen++;
      times.push_back(now);
    }
  }

  void begin() { core.begin(now); pump(); }
  void button() { core.onButton(now); pump(); }
  void battery(uint16_t mv) { core.onBattery(mv, now); pump(); }

  // Время идёт шагами по 100 мс, на каждом шаге tick.
  void run(uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += 100) {
      now += 100;
      core.tick(now);
      pump();
    }
  }

  uint8_t type(size_t i) const { return radio.sent[i][0]; }

  size_t countCode(uint16_t code) const {
    size_t k = 0;
    for (const Report& r : reports)
      for (size_t i = 0; i < r.count; i++)
        if (r.ev[i].code == code) k++;
    return k;
  }
};

static void expectEvent(const Event& e, uint8_t qual, uint16_t code) {
  TEST_ASSERT_EQUAL(qual, e.qual);
  TEST_ASSERT_EQUAL(code, e.code);
  TEST_ASSERT_EQUAL(0, e.part);
  TEST_ASSERT_EQUAL(0, e.zone);
}

// Рабочий сеанс с одним подтверждением, затем базовый замолкает и приходит новое событие:
// 4 DATA с быстрыми интервалами, затем HS1. Возвращает индекс первого кадра после события.
static size_t reachRehandshake(Rig& r) {
  r.begin();
  TEST_ASSERT_TRUE(r.core.status().ever_acked);
  r.answers = false;
  size_t first = r.radio.sent.size();
  r.button();
  r.run(41000);
  return first;
}

void test_restart_event_delivered_after_handshake() {
  Rig r;
  r.answers = false;
  r.begin();
  TEST_ASSERT_EQUAL(1, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(0));
  // HS1 доходит до базового: HS2, затем сразу DATA с E305.
  r.answers = true;
  r.seen = 0;
  r.times.clear();
  r.pump();
  TEST_ASSERT_EQUAL(2, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kData, r.type(1));
  TEST_ASSERT_EQUAL(1, r.reports.size());
  TEST_ASSERT_EQUAL(1, r.reports[0].count);
  expectEvent(r.reports[0].ev[0], QUAL_EVENT, 305);
  TEST_ASSERT_EQUAL(0, r.reports[0].batt_mv);  // показаний батареи ещё не было
  // Отчёт несёт эпоху очереди прибора (ту, что записана в evq).
  EventQueue q(r.kv, g_rng);
  TEST_ASSERT_TRUE(q.epoch() != 0);
  TEST_ASSERT_EQUAL_HEX32(q.epoch(), r.reports[0].epoch);
}

void test_ack_empties_queue() {
  Rig r;
  r.answers = false;
  r.begin();
  TEST_ASSERT_EQUAL(1, r.core.status().queued);
  TEST_ASSERT_FALSE(r.core.status().ever_acked);
  TEST_ASSERT_FALSE(r.core.status().link_ready);
  r.answers = true;
  r.seen = 0;
  r.times.clear();
  r.pump();
  ObjectStatus s = r.core.status();
  TEST_ASSERT_EQUAL(0, s.queued);
  TEST_ASSERT_TRUE(s.ever_acked);
  TEST_ASSERT_TRUE(s.link_ready);
  TEST_ASSERT_EQUAL_UINT32(r.now, s.last_ack_ms);
  // Очередь пуста — эфир молчит.
  size_t n = r.radio.sent.size();
  r.run(5 * 60000);
  TEST_ASSERT_EQUAL(n, r.radio.sent.size());
}

void test_fast_retries_then_rehandshake() {
  Rig r;
  size_t first = reachRehandshake(r);
  TEST_ASSERT_EQUAL(first + 5, r.radio.sent.size());
  for (size_t i = first; i < first + 4; i++) TEST_ASSERT_EQUAL_HEX8(kData, r.type(i));
  TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(first + 4));
  // Быстрые интервалы 8–10 с (плюс шаг часов 100 мс).
  for (size_t i = first + 1; i < first + 5; i++) {
    uint32_t gap = r.times[i] - r.times[i - 1];
    TEST_ASSERT_TRUE(gap >= 8000 && gap <= 10100);
  }
  TEST_ASSERT_FALSE(r.core.status().link_ready);
  TEST_ASSERT_EQUAL(1, r.core.status().queued);
}

void test_slow_retries_continue() {
  Rig r;
  reachRehandshake(r);
  size_t from = r.radio.sent.size() - 1;  // последний HS1 быстрой серии
  r.run(5 * 60000);
  size_t n = r.radio.sent.size() - from - 1;
  TEST_ASSERT_TRUE(n >= 4);
  for (size_t i = from + 1; i < r.radio.sent.size(); i++) {
    TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(i));
    uint32_t gap = r.times[i] - r.times[i - 1];
    TEST_ASSERT_TRUE(gap >= 60000 && gap <= 70100);
  }
  // Передачи не прекратились: последняя — не раньше 70 с до конца.
  TEST_ASSERT_TRUE(r.now - r.times.back() <= 70100);
}

void test_new_event_pulls_slow_retry_forward() {
  Rig r;
  reachRehandshake(r);
  // Дождаться первого редкого HS1.
  size_t last = r.radio.sent.size();
  for (int i = 0; i < 800 && r.radio.sent.size() == last; i++) r.run(100);
  TEST_ASSERT_EQUAL(last + 1, r.radio.sent.size());
  uint32_t t0 = r.times[last];
  TEST_ASSERT_EQUAL_UINT32(r.now, t0);
  r.run(1000);
  r.battery(3200);   // E302 (новый E601 повторил бы недоставленный и не ставился бы)
  TEST_ASSERT_EQUAL(last + 1, r.radio.sent.size());  // не раньше 8 с после прошлой передачи
  r.run(8000);
  TEST_ASSERT_EQUAL(last + 2, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(last + 1));
  uint32_t gap = r.times[last + 1] - t0;
  TEST_ASSERT_TRUE(gap >= 8000 && gap <= 8100);
  // Счётчик попыток не сброшен: дальше снова редкий интервал.
  r.run(58000);  // t0 + 67 с: до редкого повтора (t0 + 8 с + 60…70 с) рано
  TEST_ASSERT_EQUAL(last + 2, r.radio.sent.size());
  r.run(12000);
  TEST_ASSERT_EQUAL(last + 3, r.radio.sent.size());
}

void test_nosess_triggers_handshake_rate_limited() {
  Rig r;
  r.begin();
  TEST_ASSERT_EQUAL_HEX8(kData, r.type(r.radio.sent.size() - 1));
  // sid рабочего сеанса — из последнего DATA.
  uint8_t sid[4];
  memcpy(sid, r.radio.sent.back().data() + 2, 4);
  uint8_t ns[kMaxFrame];
  size_t nl = buildNoSess(sid, ns);
  r.answers = false;
  size_t n = r.radio.sent.size();
  r.core.onFrame(ns, nl, r.now);
  r.core.onFrame(ns, nl, r.now);
  r.pump();
  TEST_ASSERT_EQUAL(n + 1, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(n));
  r.run(59900);
  r.core.onFrame(ns, nl, r.now);
  r.pump();
  TEST_ASSERT_EQUAL(n + 1, r.radio.sent.size());
  r.run(100);
  r.core.onFrame(ns, nl, r.now);
  r.pump();
  TEST_ASSERT_EQUAL(n + 2, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(n + 1));
}

void test_periodic_test_event() {
  Rig r;
  r.begin();
  r.run(30 * 60000 - 100);
  TEST_ASSERT_EQUAL(0, r.countCode(602));
  r.run(100);
  TEST_ASSERT_EQUAL(1, r.countCode(602));
  const Report& rep = r.reports.back();
  TEST_ASSERT_EQUAL(1, rep.count);
  expectEvent(rep.ev[0], QUAL_EVENT, 602);
  r.run(30 * 60000);
  TEST_ASSERT_EQUAL(2, r.countCode(602));
}

void test_button_emits_601() {
  Rig r;
  r.begin();
  r.button();
  TEST_ASSERT_EQUAL(2, r.reports.size());
  TEST_ASSERT_EQUAL(1, r.reports[1].count);
  expectEvent(r.reports[1].ev[0], QUAL_EVENT, 601);
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
}

void test_battery_low_and_restore() {
  Rig r;
  r.begin();
  r.battery(3500);
  r.battery(3200);
  TEST_ASSERT_EQUAL(2, r.reports.size());
  expectEvent(r.reports[1].ev[0], QUAL_EVENT, 302);
  TEST_ASSERT_EQUAL(3200, r.reports[1].batt_mv);
  r.battery(3100);
  r.battery(3500);  // порог + 200 — ещё не восстановление
  TEST_ASSERT_EQUAL(2, r.reports.size());
  r.battery(3501);
  TEST_ASSERT_EQUAL(3, r.reports.size());
  expectEvent(r.reports[2].ev[0], QUAL_RESTORE, 302);
  TEST_ASSERT_EQUAL(3501, r.reports[2].batt_mv);
  r.battery(3200);  // снова низкое — снова E302
  TEST_ASSERT_EQUAL(4, r.reports.size());
  expectEvent(r.reports[3].ev[0], QUAL_EVENT, 302);

  // batt_low_mv == 0 — проверка выключена.
  ObjectCfg c = defaultCfg();
  c.batt_low_mv = 0;
  Rig q(c);
  q.begin();
  q.battery(100);
  q.battery(5000);
  TEST_ASSERT_EQUAL(1, q.reports.size());
}

static std::vector<uint8_t> evqBlob(const Event* ev, size_t n);

void test_report_carries_at_most_8_events() {
  // 9 тревог разных зон в восстановленной очереди, затем E305.
  Event ev[9];
  for (uint16_t i = 0; i < 9; i++) ev[i] = {(uint32_t)(i + 1), QUAL_EVENT, 130, 1, (uint16_t)(i + 1)};
  Rig r(defaultCfg(), 1000, evqBlob(ev, 9));
  r.answers = false;
  r.begin();
  TEST_ASSERT_EQUAL(10, r.core.status().queued);
  TEST_ASSERT_EQUAL(1, r.radio.sent.size());  // только HS1
  r.answers = true;
  r.seen = 0;
  r.times.clear();
  r.pump();
  TEST_ASSERT_EQUAL(2, r.reports.size());
  TEST_ASSERT_EQUAL(8, r.reports[0].count);
  TEST_ASSERT_EQUAL(2, r.reports[1].count);
  for (size_t i = 0; i < 8; i++) {
    TEST_ASSERT_EQUAL(130, r.reports[0].ev[i].code);
    TEST_ASSERT_EQUAL(i + 1, r.reports[0].ev[i].zone);
  }
  TEST_ASSERT_EQUAL(9, r.reports[1].ev[0].zone);
  expectEvent(r.reports[1].ev[1], QUAL_EVENT, 305);
  TEST_ASSERT_TRUE(r.reports[1].ev[0].evno > r.reports[0].ev[7].evno);
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
}

void test_timers_survive_millis_wraparound() {
  Rig r(defaultCfg(), 0xFFFF0000u);
  r.answers = false;
  r.begin();
  // 10 мин без ответа поверх переполнения: быстрые, затем редкие повторы.
  r.run(10 * 60000);
  TEST_ASSERT_TRUE(r.now < 0xFFFF0000u);  // часы перешли через 0
  size_t n = r.radio.sent.size();
  TEST_ASSERT_TRUE(n >= 5 + 7);
  for (size_t i = 1; i < n; i++) {
    TEST_ASSERT_EQUAL_HEX8(kHs1, r.type(i));
    uint32_t gap = r.times[i] - r.times[i - 1];
    if (i <= 4)
      TEST_ASSERT_TRUE(gap >= 8000 && gap <= 10100);
    else
      TEST_ASSERT_TRUE(gap >= 60000 && gap <= 70100);
  }
  TEST_ASSERT_TRUE(r.now - r.times.back() <= 70100);
  // Базовый снова слышит: всё накопленное доставляется, тесты идут каждые 30 мин от begin.
  r.answers = true;
  r.run(110 * 60000);
  TEST_ASSERT_EQUAL(1, r.countCode(305));
  TEST_ASSERT_EQUAL(4, r.countCode(602));
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
}

// Блоб очереди в формате EventQueue: версия 2 | эпоха u32 | последний evno u32 | count u8 | события.
static void put16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(v & 0xFF);
  b.push_back(v >> 8);
}
static void put32(std::vector<uint8_t>& b, uint32_t v) {
  put16(b, v & 0xFFFF);
  put16(b, v >> 16);
}
static std::vector<uint8_t> evqBlob(const Event* ev, size_t n) {
  std::vector<uint8_t> b;
  b.push_back(2);
  put32(b, 0x0E0E0E0Eu);
  put32(b, ev[n - 1].evno);
  b.push_back((uint8_t)n);
  for (size_t i = 0; i < n; i++) {
    put32(b, ev[i].evno);
    b.push_back(ev[i].qual);
    put16(b, ev[i].code);
    b.push_back(ev[i].part);
    put16(b, ev[i].zone);
  }
  return b;
}

void test_poison_event_does_not_block_queue() {
  // Испорченные события во главе и в середине восстановленной очереди.
  const Event ev[4] = {{1, QUAL_EVENT, 50, 0, 0},     // код < 100
                       {2, QUAL_EVENT, 130, 1, 5},
                       {3, QUAL_EVENT, 130, 1, 1000}, // зона > 999
                       {4, QUAL_EVENT, 120, 2, 7}};
  Rig r(defaultCfg(), 1000, evqBlob(ev, 4));
  TEST_ASSERT_EQUAL(4, r.core.status().queued);
  r.begin();
  TEST_ASSERT_EQUAL(2, r.reports.size());
  TEST_ASSERT_EQUAL(1, r.reports[0].count);
  TEST_ASSERT_EQUAL_UINT32(2, r.reports[0].ev[0].evno);
  TEST_ASSERT_EQUAL(2, r.reports[1].count);
  TEST_ASSERT_EQUAL_UINT32(4, r.reports[1].ev[0].evno);
  expectEvent(r.reports[1].ev[1], QUAL_EVENT, 305);
  TEST_ASSERT_EQUAL(0, r.core.status().queued);

  // Очередь только из негодного события: оно удаляется, эфир затихает.
  const Event bad[1] = {{1, QUAL_EVENT, 130, 100, 0}};  // раздел > 99
  ObjectCfg c = defaultCfg();
  Rig q(c, 1000, evqBlob(bad, 1));
  q.kv.fail_puts = true;  // E305 не записывается
  q.begin();
  q.run(60000);
  TEST_ASSERT_EQUAL(0, q.core.status().queued);
  TEST_ASSERT_EQUAL(0, q.radio.sent.size());

  // Негодное событие от входа (непроверенная зона 1000) не ставится в очередь.
  c.in[0].purpose = Purpose::Panic;
  c.in[0].contact = Contact::NO;
  c.in[0].zone = 1000;
  c.in[0].debounce_ms = 50;
  c.in[1] = c.in[0];
  c.in[1].zone = 5;
  Rig s(c);
  s.begin();
  for (uint16_t mv : {3300, 0}) {
    for (int i = 0; i < 5; i++) {
      s.core.onSample(0, mv, s.now);
      s.core.onSample(1, mv, s.now);
      s.pump();
      s.run(100);
    }
  }
  TEST_ASSERT_EQUAL(1, s.countCode(120));
  TEST_ASSERT_EQUAL(5, s.reports.back().ev[0].zone);
  TEST_ASSERT_EQUAL(0, s.core.status().queued);
}

void test_restored_queue_sent_when_boot_push_fails() {
  const Event ev[1] = {{7, QUAL_EVENT, 130, 1, 5}};
  Rig r(defaultCfg(), 1000, evqBlob(ev, 1));
  r.kv.fail_puts = true;
  r.begin();
  TEST_ASSERT_EQUAL(1, r.reports.size());
  TEST_ASSERT_EQUAL(1, r.reports[0].count);
  TEST_ASSERT_EQUAL_UINT32(7, r.reports[0].ev[0].evno);
  TEST_ASSERT_EQUAL(130, r.reports[0].ev[0].code);
  TEST_ASSERT_EQUAL(0, r.countCode(305));  // E305 потерян при отказе записи
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
}

void test_invalid_cfg_rejected() {
  ObjectCfg c = defaultCfg();
  TEST_ASSERT_TRUE(validObjectCfg(c));
  c.object = 0;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.object = 10000;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.object = 9999;
  TEST_ASSERT_TRUE(validObjectCfg(c));
  c.test_period_min = 0;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.test_period_min = 1441;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.test_period_min = 1440;
  c.fast_retries = 0;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.fast_retries = 9;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.fast_retries = 8;
  TEST_ASSERT_TRUE(validObjectCfg(c));
  c.in[2].purpose = Purpose::Burglary;  // zone 0 недопустима
  c.in[2].contact = Contact::NC;
  c.in[2].debounce_ms = 300;
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.in[2].zone = 3;
  TEST_ASSERT_TRUE(validObjectCfg(c));
}

// Два входа ArmKey в одном разделе: взятие/снятие стало бы зависеть от того, какой изменился
// последним, — такие настройки отклоняются. В разных разделах — можно.
void test_two_arm_keys_in_one_part_rejected() {
  ObjectCfg c = defaultCfg();
  for (uint8_t i : {1, 5}) {
    c.in[i].purpose = Purpose::ArmKey;
    c.in[i].contact = Contact::NC;
    c.in[i].zone = (uint16_t)(i + 1);
    c.in[i].part = 2;
    c.in[i].debounce_ms = 300;
  }
  TEST_ASSERT_FALSE(validObjectCfg(c));
  c.in[5].part = 3;
  TEST_ASSERT_TRUE(validObjectCfg(c));
  c.in[5].purpose = Purpose::Off;   // выключенный вход в том же разделе не мешает
  c.in[5].part = 2;
  TEST_ASSERT_TRUE(validObjectCfg(c));
}

// ACK, который ничего не удаляет из непустой очереди (повтор старого): меняется только время
// последней связи — без немедленной передачи, таймер повтора прежний.
void test_no_progress_ack_changes_only_contact_time() {
  Rig r;
  r.begin();                        // E305 (evno 1) доставлен
  r.answers = false;
  r.button();                       // E601 (evno 2) в DATA, базовый не слышит
  size_t n = r.radio.sent.size();
  uint32_t t_data = r.times.back();
  r.run(5000);
  uint8_t ack[kMaxFrame];
  size_t al = r.base.sealAck(r.last_sid, 1, ack);   // повтор подтверждения E305
  TEST_ASSERT_TRUE(al > 0);
  r.core.onFrame(ack, al, r.now);
  r.pump();
  TEST_ASSERT_EQUAL(n, r.radio.sent.size());
  TEST_ASSERT_EQUAL(1, r.core.status().queued);
  TEST_ASSERT_EQUAL_UINT32(r.now, r.core.status().last_ack_ms);
  for (int i = 0; i < 200 && r.radio.sent.size() == n; i++) r.run(100);
  TEST_ASSERT_EQUAL(n + 1, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kData, r.type(n));
  uint32_t gap = r.times[n] - t_data;   // от DATA, а не от ACK
  TEST_ASSERT_TRUE(gap >= 8000 && gap <= 10100);
}

// ACK с номером больше последнего выданного: нумерация отстала от базового. Очередь
// перенумеровывается с ack + 1 и сразу уходит, как после обычного ACK; эфир затихает.
void test_ack_ahead_of_numbering_resyncs_then_delivers() {
  const Event ev[2] = {{1, QUAL_EVENT, 130, 1, 5}, {2, QUAL_EVENT, 120, 2, 7}};
  Rig r(defaultCfg(), 1000, evqBlob(ev, 2));
  r.ack_once = 50;                  // базовый помнит номер 50 для этого ключа
  r.begin();                        // HS1, HS2, DATA [1, 2, 3], ACK 50, DATA [51, 52, 53], ACK 53
  TEST_ASSERT_EQUAL(2, r.reports.size());
  TEST_ASSERT_EQUAL_UINT32(1, r.reports[0].ev[0].evno);
  // Эпоха восстановленной очереди (из блоба) — в обоих отчётах, перенумерация её не меняет.
  TEST_ASSERT_EQUAL_HEX32(0x0E0E0E0Eu, r.reports[0].epoch);
  TEST_ASSERT_EQUAL_HEX32(0x0E0E0E0Eu, r.reports[1].epoch);
  const Report& rep = r.reports[1];
  TEST_ASSERT_EQUAL(3, rep.count);
  TEST_ASSERT_EQUAL_UINT32(51, rep.ev[0].evno);
  TEST_ASSERT_EQUAL(130, rep.ev[0].code);
  TEST_ASSERT_EQUAL(5, rep.ev[0].zone);
  TEST_ASSERT_EQUAL_UINT32(52, rep.ev[1].evno);
  TEST_ASSERT_EQUAL(120, rep.ev[1].code);
  TEST_ASSERT_EQUAL_UINT32(53, rep.ev[2].evno);
  expectEvent(rep.ev[2], QUAL_EVENT, 305);
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
  size_t n = r.radio.sent.size();
  r.run(60000);
  TEST_ASSERT_EQUAL(n, r.radio.sent.size());
  r.button();
  TEST_ASSERT_EQUAL_UINT32(54, r.reports.back().ev[0].evno);
}

// Запуск после самоперезапуска ради радио: E305 не ставится, восстановленная очередь уходит.
void test_begin_without_restart_event() {
  const Event ev[1] = {{7, QUAL_EVENT, 130, 1, 5}};
  Rig r(defaultCfg(), 1000, evqBlob(ev, 1));
  r.core.begin(r.now, false);
  r.pump();
  TEST_ASSERT_EQUAL(1, r.reports.size());
  TEST_ASSERT_EQUAL(1, r.reports[0].count);
  TEST_ASSERT_EQUAL_UINT32(7, r.reports[0].ev[0].evno);
  TEST_ASSERT_EQUAL(0, r.countCode(305));
  TEST_ASSERT_EQUAL(0, r.core.status().queued);

  Rig q;                            // пустая очередь: эфир молчит
  q.core.begin(q.now, false);
  q.pump();
  q.run(60000);
  TEST_ASSERT_EQUAL(0, q.radio.sent.size());
  TEST_ASSERT_EQUAL(0, q.core.status().queued);
  q.button();                       // дальше прибор работает как обычно
  TEST_ASSERT_EQUAL(1, q.countCode(601));
  TEST_ASSERT_EQUAL_UINT32(1, q.reports.back().ev[0].evno);
}

// dropQueue: очередь пуста (и во flash), нумерация продолжается с прежнего номера, эфир молчит.
// Отказ записи — false, очередь прежняя.
void test_drop_queue_keeps_numbering_and_persists() {
  Rig r;
  r.answers = false;
  r.begin();                        // E305 — №1
  r.button();                       // E601 — №2
  r.battery(3200);                  // E302 — №3
  TEST_ASSERT_EQUAL(3, r.core.status().queued);

  r.kv.fail_puts = true;
  TEST_ASSERT_FALSE(r.core.dropQueue());
  TEST_ASSERT_EQUAL(3, r.core.status().queued);
  {
    EventQueue q(r.kv, g_rng);
    TEST_ASSERT_EQUAL(3, q.size());
  }
  r.kv.fail_puts = false;

  TEST_ASSERT_TRUE(r.core.dropQueue());
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
  {
    EventQueue q(r.kv, g_rng);             // то же хранилище после перезапуска
    TEST_ASSERT_EQUAL(0, q.size());
    TEST_ASSERT_EQUAL_UINT32(3, q.lastEvno());
  }
  size_t n = r.radio.sent.size();
  r.run(120000);
  TEST_ASSERT_EQUAL(n, r.radio.sent.size());   // передавать нечего
  TEST_ASSERT_EQUAL(0, r.reports.size());

  r.answers = true;
  r.button();                       // следующий номер — 4
  TEST_ASSERT_EQUAL(1, r.reports.size());
  TEST_ASSERT_EQUAL(1, r.reports[0].count);
  TEST_ASSERT_EQUAL_UINT32(4, r.reports[0].ev[0].evno);
  TEST_ASSERT_EQUAL(601, r.reports[0].ev[0].code);
}

// Удаление подтверждённых событий не записалось (ackUpTo не откатывает RAM): в RAM очередь пуста,
// во flash события остались. dropQueue записывает пустую очередь — после перезапуска их нет.
void test_drop_queue_clears_stale_flash_after_failed_ack_write() {
  Rig r;
  r.answers = false;
  r.begin();
  r.button();
  TEST_ASSERT_EQUAL(2, r.core.status().queued);
  r.kv.fail_puts = true;
  r.answers = true;
  r.run(60000);                     // ACK пришёл, запись удаления не удалась
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
  {
    EventQueue q(r.kv, g_rng);
    TEST_ASSERT_EQUAL(2, q.size());
  }
  r.kv.fail_puts = false;
  TEST_ASSERT_TRUE(r.core.dropQueue());
  EventQueue q(r.kv, g_rng);
  TEST_ASSERT_EQUAL(0, q.size());
  TEST_ASSERT_EQUAL_UINT32(2, q.lastEvno());
}

// Прибор вне связи 100 периодов теста, перед этим 5 тревог: в очереди E305, 5 тревог и ровно
// один E602; при возврате связи всё доставляется.
void test_long_outage_keeps_alarms_and_one_test() {
  ObjectCfg c = defaultCfg();
  c.test_period_min = 1;
  for (uint8_t i = 0; i < 5; i++) {
    c.in[i].purpose = Purpose::Panic;
    c.in[i].contact = Contact::NO;
    c.in[i].zone = (uint16_t)(i + 1);
    c.in[i].part = 1;
    c.in[i].debounce_ms = 50;
  }
  Rig r(c);
  r.answers = false;
  r.begin();
  for (uint16_t mv : {3300, 0})
    for (int k = 0; k < 5; k++) {
      for (uint8_t i = 0; i < 5; i++) r.core.onSample(i, mv, r.now);
      r.run(100);
    }
  TEST_ASSERT_EQUAL(6, r.core.status().queued);
  r.run(100 * 60000);
  TEST_ASSERT_EQUAL(7, r.core.status().queued);
  {
    EventQueue q(r.kv, g_rng);
    Event e[8];
    TEST_ASSERT_EQUAL(7, q.peek(e, 8));
    TEST_ASSERT_EQUAL(305, e[0].code);
    for (int i = 1; i <= 5; i++) {
      TEST_ASSERT_EQUAL(120, e[i].code);
      TEST_ASSERT_EQUAL(i, e[i].zone);
    }
    TEST_ASSERT_EQUAL(602, e[6].code);
  }
  r.answers = true;
  r.run(3 * 60000);
  TEST_ASSERT_EQUAL(0, r.core.status().queued);
  TEST_ASSERT_EQUAL(5, r.countCode(120));
  TEST_ASSERT_EQUAL(1, r.countCode(305));
  // Первый отчёт после возврата связи несёт все 7 событий, тест в нём один.
  const Report& first = r.reports[0];
  TEST_ASSERT_EQUAL(7, first.count);
  size_t tests = 0;
  for (size_t i = 0; i < first.count; i++) tests += first.ev[i].code == 602;
  TEST_ASSERT_EQUAL(1, tests);
}

// Схема рецензента: у прибора отказало радио, он перезапускается каждые 10 мин, Inputs начинает
// заново и снова поднимает стоящую тревогу зоны 2. Перед этим — отдельная тревога зоны 1.
// После 40 перезапусков (begin(now, false), то же хранилище): тревога зоны 1 в очереди, тревога
// зоны 2 — ровно одна, обе доставляются при возврате связи; восстановление зоны 2 ставится.
void test_restarts_with_standing_alarm_keep_earlier_alarm() {
  ObjectCfg c = defaultCfg();
  for (uint8_t i = 0; i < 2; i++) {
    c.in[i].purpose = Purpose::Panic;
    c.in[i].contact = Contact::NO;
    c.in[i].zone = (uint16_t)(i + 1);
    c.in[i].part = 1;
    c.in[i].debounce_ms = 50;
    c.in[i].report_restore = true;
  }
  auto sample = [](Rig& r, uint8_t idx, uint16_t mv) {
    for (int k = 0; k < 5; k++) {
      r.core.onSample(idx, mv, r.now);
      r.run(100);
    }
  };
  uint32_t now = 1000;
  std::unique_ptr<Rig> r(new Rig(c, now));
  r->answers = false;
  r->begin();                                  // E305
  sample(*r, 0, 0);                            // E120 зона 1 (вход остаётся в тревоге до перезапуска)
  sample(*r, 1, 0);                            // E120 зона 2 — стоящая
  for (int k = 0; k < 40; k++) {
    r->run(10 * 60000);
    std::vector<uint8_t> evq = r->kv.data["evq"];
    now = r->now;
    r.reset(new Rig(c, now, evq));             // перезапуск: то же хранилище, Inputs с нуля
    r->answers = false;
    r->core.begin(r->now, false);
    r->pump();
    sample(*r, 0, 3300);                       // зона 1 в норме: Inputs нового запуска молчит
    sample(*r, 1, 0);                          // зона 2 всё ещё в тревоге
  }
  {
    EventQueue q(r->kv, g_rng);
    Event e[EventQueue::kMaxQueue];
    size_t n = q.peek(e, EventQueue::kMaxQueue);
    size_t z1 = 0, z2 = 0;
    for (size_t i = 0; i < n; i++) {
      if (e[i].code == 120 && e[i].qual == QUAL_EVENT && e[i].zone == 1) z1++;
      if (e[i].code == 120 && e[i].qual == QUAL_EVENT && e[i].zone == 2) z2++;
    }
    TEST_ASSERT_EQUAL(1, z1);
    TEST_ASSERT_EQUAL(1, z2);
  }
  r->answers = true;
  r->run(3 * 60000);
  TEST_ASSERT_EQUAL(0, r->core.status().queued);
  size_t z1 = 0, z2 = 0;
  for (const Report& rep : r->reports)
    for (size_t i = 0; i < rep.count; i++) {
      if (rep.ev[i].code == 120 && rep.ev[i].qual == QUAL_EVENT && rep.ev[i].zone == 1) z1++;
      if (rep.ev[i].code == 120 && rep.ev[i].qual == QUAL_EVENT && rep.ev[i].zone == 2) z2++;
    }
  TEST_ASSERT_EQUAL(1, z1);
  TEST_ASSERT_EQUAL(1, z2);
  // Зона 2 восстановилась: последнее состояние — тревога, восстановление ставится.
  r->answers = false;
  sample(*r, 1, 3300);
  TEST_ASSERT_EQUAL(1, r->core.status().queued);
  {
    EventQueue q(r->kv, g_rng);
    Event e[1];
    TEST_ASSERT_EQUAL(1, q.peek(e, 1));
    TEST_ASSERT_EQUAL(QUAL_RESTORE, e[0].qual);
    TEST_ASSERT_EQUAL(120, e[0].code);
    TEST_ASSERT_EQUAL(2, e[0].zone);
  }
}

// Ключ «на охране» после каждого перезапуска даёт R409; пока прежний не доставлен, одинаковые
// события не копятся (EventQueue::push). Раздел без ключа всегда на охране.
void test_arm_state_after_restart_not_duplicated_while_undelivered() {
  ObjectCfg c = defaultCfg();
  c.in[0].purpose = Purpose::ArmKey;
  c.in[0].contact = Contact::NO;
  c.in[0].zone = 9;
  c.in[0].part = 1;
  c.in[0].debounce_ms = 50;
  c.in[0].report_restore = true;
  auto sample = [](Rig& r, uint16_t mv) {
    for (int k = 0; k < 5; k++) {
      r.core.onSample(0, mv, r.now);
      r.run(100);
    }
  };
  auto count409 = [](Rig& r) {
    EventQueue q(r.kv, g_rng);
    Event e[EventQueue::kMaxQueue];
    size_t n = q.peek(e, EventQueue::kMaxQueue);
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
      if (e[i].code == 409) {
        k++;
        TEST_ASSERT_EQUAL(QUAL_RESTORE, e[i].qual);
        TEST_ASSERT_EQUAL(1, e[i].part);
        TEST_ASSERT_EQUAL(9, e[i].zone);
      }
    }
    return k;
  };
  std::unique_ptr<Rig> r(new Rig(c, 1000));
  r->answers = false;
  r->begin();
  TEST_ASSERT_FALSE(r->core.armed(1));         // ключ ещё не дал значения
  TEST_ASSERT_TRUE(r->core.armed(2));          // раздел без ключа — всегда
  sample(*r, 0);                               // низкий уровень, контакт no: на охране
  TEST_ASSERT_TRUE(r->core.armed(1));
  TEST_ASSERT_TRUE(r->core.armed(2));
  TEST_ASSERT_EQUAL(1, count409(*r));
  for (int k = 0; k < 3; k++) {
    r->run(10 * 60000);
    std::vector<uint8_t> evq = r->kv.data["evq"];
    uint32_t now = r->now;
    r.reset(new Rig(c, now, evq));             // перезапуск: то же хранилище
    r->answers = false;
    r->core.begin(r->now, false);
    r->pump();
    TEST_ASSERT_FALSE(r->core.armed(1));
    sample(*r, 0);
    TEST_ASSERT_TRUE(r->core.armed(1));
    TEST_ASSERT_EQUAL(1, count409(*r));
  }
}

// Медленный профиль LoRa: увеличенный fast_ms держит быстрые повторы и раннее событие в редком режиме;
// значения вне [kFastMs, kSlowMs] приводятся к границам.
void test_custom_fast_ms_slow_profile() {
  Rig r(defaultCfg(), 1000, std::vector<uint8_t>(), 25000);
  r.answers = false;
  r.begin();
  r.run(115000);   // 4 быстрых интервала по 25…27 с (100…108 с) -> 5 кадров
  TEST_ASSERT_EQUAL(5, r.radio.sent.size());
  for (size_t i = 1; i < 5; i++) {
    uint32_t gap = r.times[i] - r.times[i - 1];
    TEST_ASSERT_TRUE(gap >= 25000 && gap <= 27100);
  }
  // Редкий режим: новое событие приближает попытку не раньше fast_ms (25 с) после прошлой передачи.
  size_t last = r.radio.sent.size();
  for (int i = 0; i < 800 && r.radio.sent.size() == last; i++) r.run(100);
  TEST_ASSERT_EQUAL(last + 1, r.radio.sent.size());
  uint32_t t0 = r.times[last];
  r.run(1000);
  r.battery(3200);
  r.run(23500);
  TEST_ASSERT_EQUAL(last + 1, r.radio.sent.size());
  r.run(1000);
  TEST_ASSERT_EQUAL(last + 2, r.radio.sent.size());
  uint32_t gap = r.times[last + 1] - t0;
  TEST_ASSERT_TRUE(gap >= 25000 && gap <= 25100);

  // Нижняя и верхняя границы приведения.
  Rig lo(defaultCfg(), 1000, std::vector<uint8_t>(), 100);
  lo.answers = false;
  lo.begin();
  lo.run(11000);
  TEST_ASSERT_EQUAL(2, lo.radio.sent.size());
  TEST_ASSERT_TRUE(lo.times[1] - lo.times[0] >= 8000 && lo.times[1] - lo.times[0] <= 10100);

  Rig hi(defaultCfg(), 1000, std::vector<uint8_t>(), 200000);
  hi.answers = false;
  hi.begin();
  hi.run(63000);
  TEST_ASSERT_EQUAL(2, hi.radio.sent.size());
  TEST_ASSERT_TRUE(hi.times[1] - hi.times[0] >= 60000 && hi.times[1] - hi.times[0] <= 62100);
}

// Окно сна ObjectCore::nextWakeMs: покой ограничен тестом, в быстрых повторах сна нет,
// в редких — спит после окна приёма fast_ms до следующей попытки.
void test_next_wake_ms_sleep_windows() {
  ObjectCfg c = defaultCfg();
  c.test_period_min = 10;   // 600000 мс
  c.in[0].purpose = Purpose::Panic;
  c.in[0].contact = Contact::NO;
  c.in[0].zone = 1;
  c.in[0].part = 1;
  c.in[0].debounce_ms = 300;
  c.in[0].report_restore = true;
  c.in[0].min_interval_s = 0;
  Rig r(c, 1000);

  // До begin() — спать нельзя.
  TEST_ASSERT_EQUAL(0, r.core.nextWakeMs(r.now));
  r.begin();
  // Вход 0 ещё не устоялся -> 0.
  TEST_ASSERT_EQUAL(0, r.core.nextWakeMs(r.now));
  r.core.onSample(0, 3300, r.now);
  r.now += 300;
  r.core.onSample(0, 3300, r.now);
  r.pump();
  // Очередь пуста, сеанс установлен, входы устоялись -> сон до следующего теста (~600000 - 300).
  TEST_ASSERT_EQUAL(600000u - 300u, r.core.nextWakeMs(r.now));

  // При пропадании базового: быстрые повторы держат RX (nextWakeMs == 0).
  r.answers = false;
  r.button();
  TEST_ASSERT_EQUAL(0, r.core.nextWakeMs(r.now));

  // После fast_retries=4 переходим в редкий режим (60…70 с): сразу после TX ждём fast_ms (8 с),
  // затем можно спать до следующей попытки.
  for (int i = 0; i < 600 && r.radio.sent.size() < 7; i++) r.run(100);
  // К этому моменту unanswered > fast_retries; прокручиваем чуть меньше fast_ms после последней TX.
  uint32_t last_tx = r.times.back();
  TEST_ASSERT_EQUAL(0, r.core.nextWakeMs(last_tx + 7900));
  uint32_t w = r.core.nextWakeMs(last_tx + ObjectCore::kFastMs);
  TEST_ASSERT_TRUE(w > 40000 && w <= 63000);
}

// После долгого поиска базы (unanswered > fast_retries) приход HS2 сбрасывает unanswered:
// DATA получает полный цикл быстрых повторов вместо немедленного отката на HS1 и 60-с интервал.
void test_handshake_after_outage_resets_unanswered_for_data_retries() {
  Rig r(defaultCfg(), 1000);
  r.answers = false;
  r.begin();
  // Доводим до редкого режима (6 неотвеченных HS1 -> unanswered == 6 > fast_retries=4).
  r.run(120000);
  TEST_ASSERT_TRUE(r.core.status().unanswered > 4);

  // Отвечаем HS2 на последний HS1, но ACK на последующий DATA теряем.
  const auto& last_hs1 = r.radio.sent.back();
  TEST_ASSERT_EQUAL_HEX8(kHs1, last_hs1[0]);
  uint8_t hs2[kMaxFrame], pt[kMaxPlain];
  size_t hs2_len = 0;
  RxData rd{};
  TEST_ASSERT_EQUAL(BaseSessions::Rx::Reply,
                    r.base.onFrame(last_hs1.data(), last_hs1.size(), hs2, &hs2_len, pt, &rd));
  size_t before = r.radio.sent.size();
  r.core.onFrame(hs2, hs2_len, r.now);
  TEST_ASSERT_EQUAL(0, r.core.status().unanswered);
  TEST_ASSERT_EQUAL(before + 1, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kData, r.radio.sent.back()[0]);

  // Следующие 4 попытки (каждые 8..10 с) должны быть DATA, а не HS1 и не 60-с пауза!
  r.run(11000);
  TEST_ASSERT_EQUAL(before + 2, r.radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kData, r.radio.sent.back()[0]);
  r.run(32000);
  size_t data_count = 0;
  for (size_t i = before; i < r.radio.sent.size(); i++) {
    if (r.radio.sent[i][0] == kData) data_count++;
  }
  TEST_ASSERT_TRUE(data_count >= 4);
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_restart_event_delivered_after_handshake);
  RUN_TEST(test_ack_empties_queue);
  RUN_TEST(test_fast_retries_then_rehandshake);
  RUN_TEST(test_slow_retries_continue);
  RUN_TEST(test_new_event_pulls_slow_retry_forward);
  RUN_TEST(test_nosess_triggers_handshake_rate_limited);
  RUN_TEST(test_periodic_test_event);
  RUN_TEST(test_button_emits_601);
  RUN_TEST(test_battery_low_and_restore);
  RUN_TEST(test_report_carries_at_most_8_events);
  RUN_TEST(test_timers_survive_millis_wraparound);
  RUN_TEST(test_poison_event_does_not_block_queue);
  RUN_TEST(test_restored_queue_sent_when_boot_push_fails);
  RUN_TEST(test_invalid_cfg_rejected);
  RUN_TEST(test_two_arm_keys_in_one_part_rejected);
  RUN_TEST(test_no_progress_ack_changes_only_contact_time);
  RUN_TEST(test_ack_ahead_of_numbering_resyncs_then_delivers);
  RUN_TEST(test_begin_without_restart_event);
  RUN_TEST(test_drop_queue_keeps_numbering_and_persists);
  RUN_TEST(test_drop_queue_clears_stale_flash_after_failed_ack_write);
  RUN_TEST(test_long_outage_keeps_alarms_and_one_test);
  RUN_TEST(test_restarts_with_standing_alarm_keep_earlier_alarm);
  RUN_TEST(test_arm_state_after_restart_not_duplicated_while_undelivered);
  RUN_TEST(test_custom_fast_ms_slow_profile);
  RUN_TEST(test_next_wake_ms_sleep_windows);
  RUN_TEST(test_handshake_after_outage_resets_unanswered_for_data_retries);
  return UNITY_END();
}
