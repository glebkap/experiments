// Логика базового прибора: приём отчётов, таблица приборов, очередь выдачи в ЦО.
#include <unity.h>

#include <string.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../support/fakes.h"
#include "base_core.h"
#include "events.h"
#include "frames.h"
#include "noise_ik.h"
#include "session.h"
#include "surgard.h"

using namespace sm;

void setUp() {}
void tearDown() {}

static KeyPair makeKeys(FakeRng& rng) {
  uint8_t priv[32];
  rng.fill(priv, 32);
  KeyPair kp;
  keypairFromPriv(priv, &kp);
  return kp;
}

// Хранилище, которое может отказывать в записи только ключей d<…> и считает вызовы del.
struct SelKv : MemKv {
  bool fail_d = false;
  size_t dels = 0;
  std::string fail_get;      // get этого ключа не удаётся
  size_t failed_gets = 0;
  bool get(const char* key, uint8_t* buf, size_t cap, size_t* len) override {
    if (!fail_get.empty() && fail_get == key) {
      failed_gets++;
      return false;
    }
    return MemKv::get(key, buf, cap, len);
  }
  bool put(const char* key, const uint8_t* buf, size_t len) override {
    if (fail_d && key[0] == 'd') return false;
    return MemKv::put(key, buf, len);
  }
  bool del(const char* key) override {
    dels++;
    return MemKv::del(key);
  }
  // Ключи очереди q<…> (без qh).
  size_t queueKeys() const {
    size_t n = 0;
    for (const auto& kv : data)
      if (kv.first[0] == 'q' && kv.first != "qh") n++;
    return n;
  }
};

static Event ev(uint32_t evno, uint16_t code = 130, uint16_t zone = 1) {
  Event e;
  e.evno = evno;
  e.qual = QUAL_EVENT;
  e.code = code;
  e.part = 1;
  e.zone = zone;
  return e;
}

// Объектовый прибор: ключи и сеанс.
struct Device {
  FakeRng rng;
  KeyPair kp;
  ObjectSession s;
  uint16_t object;
  uint32_t epoch = 1;   // эпоха нумерации в отчётах
  Device(uint64_t seed, const uint8_t base_pub[32], uint16_t obj)
      : rng(seed), kp(makeKeys(rng)), s(kp, base_pub, rng), object(obj) {}
};

// Стенд: базовый, радио, хранилище, ЦО (MemStream) и часы.
struct Rig {
  FakeRng key_rng{100}, base_rng{200};
  KeyPair base_kp;
  FakeRadio radio;
  SelKv kv;
  MemStream host;
  std::unique_ptr<BaseCore> core;
  uint32_t now = 1000;

  // init_store — хранилище настроенного базового (provisionBase записал пустой qh).
  Rig(size_t tcap = 512, size_t qcap = 1000, bool init_store = true) : base_kp(makeKeys(key_rng)) {
    if (init_store) TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);
    boot(tcap, qcap);
  }

  // Новый BaseCore на том же хранилище (перезапуск).
  void boot(size_t tcap = 512, size_t qcap = 1000) {
    core.reset();
    BaseCfg cfg{12, 3};
    core.reset(new BaseCore(cfg, base_kp, radio, base_rng, kv, host, tcap, qcap));
  }

  void handshake(Device& d) {
    uint8_t f[kMaxFrame];
    size_t n = d.s.startHandshake(f);
    TEST_ASSERT_TRUE(n > 0);
    size_t before = radio.sent.size();
    core->onFrame(f, n, now);
    TEST_ASSERT_EQUAL(before + 1, radio.sent.size());
    std::vector<uint8_t> r = radio.sent.back();
    uint32_t dummy = 0;
    TEST_ASSERT_TRUE(d.s.onFrame(r.data(), r.size(), &dummy) == ObjectSession::Rx::HandshakeDone);
  }

  // Отправить готовый открытый текст; true и *acked, если пришёл ACK.
  bool sendPlain(Device& d, const uint8_t* pt, size_t n, uint32_t* acked) {
    uint8_t f[kMaxFrame];
    size_t fn = d.s.sealData(pt, n, f);
    TEST_ASSERT_TRUE(fn > 0);
    size_t before = radio.sent.size();
    core->onFrame(f, fn, now);
    if (radio.sent.size() == before) return false;
    TEST_ASSERT_EQUAL(before + 1, radio.sent.size());
    std::vector<uint8_t> r = radio.sent.back();
    return d.s.onFrame(r.data(), r.size(), acked) == ObjectSession::Rx::Ack;
  }

  bool report(Device& d, const std::vector<Event>& evs, uint32_t* acked) {
    uint8_t pt[REPORT_MAX_BYTES];
    size_t n = encodeReport(d.object, 4000, d.epoch, evs.data(), evs.size(), pt);
    TEST_ASSERT_TRUE(n > 0);
    return sendPlain(d, pt, n, acked);
  }

  // Время идёт шагами по 100 мс; при answer ЦО подтверждает всё (0x06 перед каждым tick).
  void run(uint32_t ms, bool answer = true) {
    for (uint32_t t = 0; t < ms; t += 100) {
      now += 100;
      if (answer) host.feed("\x06");
      core->tick(now);
    }
  }

  // Строки событий (начинаются с '5'), выданные в ЦО.
  std::vector<std::string> cid() const {
    std::vector<std::string> v;
    for (size_t i = 0; i + SG_LINE_LEN <= host.out.size(); i += SG_LINE_LEN)
      if (host.out[i] == '5') v.push_back(host.out.substr(i, SG_LINE_LEN));
    return v;
  }
};

static std::string line(uint16_t object, const Event& e) {
  uint8_t b[SG_LINE_LEN];
  TEST_ASSERT_EQUAL(SG_LINE_LEN, formatCid(12, 3, object, e, b));
  return std::string((const char*)b, SG_LINE_LEN);
}

// Строки контроля связи (начинаются с '1'), выданные в ЦО.
static size_t heartbeats(const MemStream& host) {
  size_t k = 0;
  for (size_t i = 0; i + SG_LINE_LEN <= host.out.size(); i += SG_LINE_LEN)
    if (host.out[i] == '1') k++;
  return k;
}

static const uint16_t kSelfObj0 = 88;   // объект событий injectForSelftest в тестах остановки

static Event e531() {
  Event e = ev(0, 531, 0);
  e.part = 0;
  return e;
}

static void test_report_goes_to_host_once() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  TEST_ASSERT_EQUAL(1, r.core->queued());
  r.run(10000);
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(1, c.size());
  TEST_ASSERT_TRUE(c[0] == line(1234, ev(1)));
  TEST_ASSERT_EQUAL(0, r.core->queued());
}

static void test_duplicate_report_acked_but_not_forwarded() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  r.run(5000);
  acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  TEST_ASSERT_EQUAL(0, r.core->queued());
  r.run(5000);
  TEST_ASSERT_EQUAL(1, r.cid().size());
}

static void test_ack_carries_last_evno() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(3), ev(4), ev(5)}, &acked));
  TEST_ASSERT_EQUAL(5, acked);
  TEST_ASSERT_TRUE(r.report(a, {ev(4), ev(5)}, &acked));
  TEST_ASSERT_EQUAL(5, acked);
  TEST_ASSERT_EQUAL(3, r.core->queued());
  TEST_ASSERT_TRUE(r.report(a, {ev(5), ev(7)}, &acked));
  TEST_ASSERT_EQUAL(7, acked);
  TEST_ASSERT_EQUAL(4, r.core->queued());
}

static void test_store_failure_means_no_ack_and_redelivery() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  r.kv.fail_puts = true;
  uint32_t acked = 0;
  size_t before = r.radio.sent.size();
  TEST_ASSERT_FALSE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(before, r.radio.sent.size());
  TEST_ASSERT_EQUAL(0, r.core->queued());
  r.run(5000);
  TEST_ASSERT_EQUAL(0, r.cid().size());
  r.kv.fail_puts = false;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  r.run(5000);
  TEST_ASSERT_EQUAL(1, r.cid().size());
  TEST_ASSERT_EQUAL(0, r.core->queued());
}

// Отказ записи d после фиксации очереди: ACK нет, повтор не ставится дважды, ACK после перезаписи.
static void test_table_write_failure_acked_after_rewrite() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  r.kv.fail_d = true;
  uint32_t acked = 0;
  TEST_ASSERT_FALSE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, r.core->queued());
  TEST_ASSERT_FALSE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, r.core->queued());
  r.kv.fail_d = false;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  TEST_ASSERT_EQUAL(1, r.core->queued());
  r.run(5000);
  TEST_ASSERT_EQUAL(1, r.cid().size());
}

// Подряд идущие повторы одной строки (ЦО молчит) — одна выдача.
static std::vector<std::string> distinct(const std::vector<std::string>& v) {
  std::vector<std::string> o;
  for (const std::string& s : v)
    if (o.empty() || o.back() != s) o.push_back(s);
  return o;
}

static void test_queue_full_stops_acks_then_drains_in_order() {
  Rig r(512, 4);
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  for (uint32_t i = 1; i <= 4; i++) {
    TEST_ASSERT_TRUE(r.report(a, {ev(i, 130, (uint16_t)i)}, &acked));
    TEST_ASSERT_EQUAL(i, acked);
    r.run(3000, false);
  }
  TEST_ASSERT_EQUAL(4, r.core->queued());
  TEST_ASSERT_FALSE(r.report(a, {ev(5, 130, 5)}, &acked));
  TEST_ASSERT_EQUAL(4, acked);
  r.run(10000, false);
  TEST_ASSERT_EQUAL(4, r.core->queued());

  r.run(10000, true);
  TEST_ASSERT_EQUAL(0, r.core->queued());
  std::vector<std::string> c = distinct(r.cid());
  TEST_ASSERT_EQUAL(4, c.size());
  for (uint32_t i = 1; i <= 4; i++) TEST_ASSERT_TRUE(c[i - 1] == line(1234, ev(i, 130, (uint16_t)i)));

  TEST_ASSERT_TRUE(r.report(a, {ev(5, 130, 5)}, &acked));
  TEST_ASSERT_EQUAL(5, acked);
  r.run(5000, true);
  c = distinct(r.cid());
  TEST_ASSERT_EQUAL(5, c.size());
  TEST_ASSERT_TRUE(c[4] == line(1234, ev(5, 130, 5)));
}

static void test_last_evno_survives_restart() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1), ev(2)}, &acked));
  r.run(5000);
  TEST_ASSERT_EQUAL(2, r.cid().size());
  r.boot();
  r.handshake(a);
  TEST_ASSERT_TRUE(r.report(a, {ev(2)}, &acked));
  TEST_ASSERT_EQUAL(2, acked);
  TEST_ASSERT_EQUAL(0, r.core->queued());
  r.run(5000);
  TEST_ASSERT_EQUAL(2, r.cid().size());
}

static void test_queue_survives_restart() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(0, r.cid().size());
  r.boot();
  TEST_ASSERT_EQUAL(1, r.core->queued());
  r.run(5000);
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(1, c.size());
  TEST_ASSERT_TRUE(c[0] == line(1234, ev(1)));
  TEST_ASSERT_EQUAL(0, r.core->queued());
  TEST_ASSERT_EQUAL(0, r.kv.dels);   // ячейка q0 остаётся; годность задаёт только qh
}

// --- очередь — кольцо ячеек q<n % ёмкость>, без удаления ключей ---

static const uint16_t kSelfObj = 77;

static Event zoneEv(uint16_t z) { return ev(z, 130, z); }

static std::vector<std::string> zoneLines(uint16_t from, uint16_t to) {
  std::vector<std::string> v;
  for (uint16_t z = from; z <= to; z++) v.push_back(line(kSelfObj, zoneEv(z)));
  return v;
}

// (а)+(б) Длинная смесь постановок и подтверждений, больше 3 кругов кольца ёмкостью 4:
// всё выдано по порядку и по одному разу; ключей q<…> не больше 4; del не вызывается.
static void test_ring_many_laps_in_order_exactly_once() {
  Rig r(512, 4);
  uint16_t next = 1;
  const uint16_t total = 40;
  for (uint32_t step = 0; next <= total; step++) {
    size_t want = step % 4 + 1;
    for (size_t k = 0; k < want && next <= total && r.core->queued() < 4; k++) r.core->injectForSelftest(kSelfObj, zoneEv(next++));
    r.run((uint32_t)(step % 3 + 1) * 100);
    TEST_ASSERT_TRUE(r.kv.queueKeys() <= 4);
  }
  r.run(20000);
  TEST_ASSERT_EQUAL(0, r.core->queued());
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(total, c.size());
  TEST_ASSERT_TRUE(c == zoneLines(1, total));
  TEST_ASSERT_TRUE(r.kv.queueKeys() <= 4);
  TEST_ASSERT_EQUAL(0, r.kv.dels);
}

// (в) Полная очередь отвергает следующее событие и не трогает ячейку головы.
static void test_ring_full_refuses_and_keeps_head_slot() {
  Rig r(512, 4);
  for (uint16_t z = 1; z <= 4; z++) r.core->injectForSelftest(kSelfObj, zoneEv(z));
  for (int i = 0; i < 100 && r.core->queued() == 4; i++) r.run(100);   // голова (1) подтверждена
  TEST_ASSERT_EQUAL(3, r.core->queued());
  r.core->injectForSelftest(kSelfObj, zoneEv(5));                                  // в ячейку 0
  TEST_ASSERT_EQUAL(4, r.core->queued());
  std::map<std::string, std::vector<uint8_t>> before = r.kv.data;
  r.core->injectForSelftest(kSelfObj, zoneEv(6));   // полна: ячейка 1 (голова, зона 2) не трогается
  TEST_ASSERT_EQUAL(4, r.core->queued());
  TEST_ASSERT_TRUE(before == r.kv.data);
  r.run(10000);
  TEST_ASSERT_TRUE(r.cid() == zoneLines(1, 5));
  TEST_ASSERT_EQUAL(0, r.kv.dels);
}

// (г) Новый BaseCore на том же хранилище посреди круга, очередь через точку перехода кольца.
static void test_ring_restart_across_wrap() {
  Rig r(512, 4);
  for (uint16_t z = 1; z <= 3; z++) r.core->injectForSelftest(kSelfObj, zoneEv(z));
  r.run(10000);
  TEST_ASSERT_EQUAL(0, r.core->queued());   // head = tail = 3
  for (uint16_t z = 4; z <= 6; z++) r.core->injectForSelftest(kSelfObj, zoneEv(z));   // ячейки 3, 0, 1
  TEST_ASSERT_EQUAL(3, r.core->queued());
  r.boot(512, 4);
  TEST_ASSERT_EQUAL(3, r.core->queued());
  r.core->injectForSelftest(kSelfObj, zoneEv(7));   // ячейка 2
  r.run(10000);
  TEST_ASSERT_TRUE(r.cid() == zoneLines(1, 7));
  TEST_ASSERT_EQUAL(0, r.kv.dels);
  TEST_ASSERT_TRUE(r.kv.queueKeys() <= 4);
}

static void test_second_device_same_object_emits_531_once() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234), b(2, r.base_kp.pub, 1234);
  r.handshake(a);
  r.handshake(b);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_TRUE(r.report(b, {ev(1, 140)}, &acked));
  TEST_ASSERT_TRUE(r.report(b, {ev(2, 150)}, &acked));
  TEST_ASSERT_TRUE(r.report(a, {ev(2, 160)}, &acked));
  r.run(10000);
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(5, c.size());
  TEST_ASSERT_TRUE(c[0] == line(1234, ev(1)));
  TEST_ASSERT_TRUE(c[1] == line(1234, e531()));
  TEST_ASSERT_TRUE(c[2] == line(1234, ev(1, 140)));
  TEST_ASSERT_TRUE(c[3] == line(1234, ev(2, 150)));
  TEST_ASSERT_TRUE(c[4] == line(1234, ev(2, 160)));
}

static void test_first_device_emits_no_531() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234), b(2, r.base_kp.pub, 4321);
  r.handshake(a);
  r.handshake(b);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_TRUE(r.report(b, {ev(1)}, &acked));
  r.run(10000);
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(2, c.size());
  TEST_ASSERT_TRUE(c[0] == line(1234, ev(1)));
  TEST_ASSERT_TRUE(c[1] == line(4321, ev(1)));
}

static void test_table_eviction_lru() {
  Rig r(2);
  Device a(1, r.base_kp.pub, 1), b(2, r.base_kp.pub, 2), c(3, r.base_kp.pub, 3);
  r.handshake(a);
  r.handshake(b);
  r.handshake(c);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1)}, &acked));
  TEST_ASSERT_TRUE(r.report(b, {ev(1)}, &acked));
  TEST_ASSERT_TRUE(r.report(a, {ev(2)}, &acked));   // a свежее b
  TEST_ASSERT_TRUE(r.report(c, {ev(1)}, &acked));   // вытесняет b
  r.run(10000);
  TEST_ASSERT_EQUAL(4, r.cid().size());
  // a помнится: повтор не выдаётся.
  TEST_ASSERT_TRUE(r.report(a, {ev(2)}, &acked));
  TEST_ASSERT_EQUAL(0, r.core->queued());
  // b забыт: тот же evno принимается как новый.
  TEST_ASSERT_TRUE(r.report(b, {ev(1)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  TEST_ASSERT_EQUAL(1, r.core->queued());
  r.run(5000);
  std::vector<std::string> l = r.cid();
  TEST_ASSERT_EQUAL(5, l.size());
  TEST_ASSERT_TRUE(l[4] == line(2, ev(1)));
}

// --- нечитаемая голова очереди останавливает базовый (решение владельца от 2026-12-16) ---

// Кадр прибора в базовый; true — базовый что-то передал в ответ.
static bool frameAnswered(Rig& r, const uint8_t* f, size_t n) {
  size_t before = r.radio.sent.size();
  r.core->onFrame(f, n, r.now);
  return r.radio.sent.size() != before;
}

// Голова не читается: без пропуска, без единой записи в ЦО (ни событий, ни контроля связи)
// больше 60 с, кадры приборов без ответа; чтение восстановилось — всё по порядку, по разу.
static void test_unreadable_head_stalls_then_resumes_in_order() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1, 130, 1), ev(2, 130, 2), ev(3, 130, 3)}, &acked));
  TEST_ASSERT_EQUAL(3, acked);
  std::vector<uint8_t> qh = r.kv.data["qh"];
  r.kv.fail_get = "q0";                 // голова — событие 1
  r.run(65000);
  TEST_ASSERT_TRUE(r.core->stalled());
  TEST_ASSERT_EQUAL(0, r.host.out.size());
  TEST_ASSERT_EQUAL(3, r.core->queued());
  TEST_ASSERT_TRUE(qh == r.kv.data["qh"]);
  TEST_ASSERT_TRUE(r.kv.failed_gets >= 60 && r.kv.failed_gets <= 66);   // не чаще раза в секунду

  // Кадры приборов не обрабатываются: ни HS2, ни ACK, ни записи в таблицу.
  uint8_t f[kMaxFrame];
  uint8_t pt[REPORT_MAX_BYTES];
  Event e4 = ev(4, 130, 4);
  size_t pn = encodeReport(1234, 4000, a.epoch, &e4, 1, pt);
  size_t fn = a.s.sealData(pt, pn, f);
  std::map<std::string, std::vector<uint8_t>> before = r.kv.data;
  TEST_ASSERT_FALSE(frameAnswered(r, f, fn));
  Device b(2, r.base_kp.pub, 555);
  fn = b.s.startHandshake(f);
  TEST_ASSERT_FALSE(frameAnswered(r, f, fn));
  TEST_ASSERT_TRUE(before == r.kv.data);
  TEST_ASSERT_EQUAL(3, r.core->queued());
  r.run(5000);
  TEST_ASSERT_EQUAL(0, r.host.out.size());

  r.kv.fail_get.clear();               // чтение восстановилось
  r.run(1100);
  TEST_ASSERT_FALSE(r.core->stalled());
  r.run(40000);
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(3, c.size());
  for (uint16_t z = 1; z <= 3; z++) TEST_ASSERT_TRUE(c[z - 1] == line(1234, ev(z, 130, z)));
  TEST_ASSERT_TRUE(heartbeats(r.host) >= 1);   // контроль связи снова идёт
  TEST_ASSERT_EQUAL(0, r.core->queued());
  // Прибор повторяет событие 4 — теперь оно принимается.
  TEST_ASSERT_TRUE(r.report(a, {e4}, &acked));
  TEST_ASSERT_EQUAL(4, acked);
  r.run(5000);
  TEST_ASSERT_EQUAL(4, r.cid().size());
}

// Запись головы неверной длины — то же самое.
static void test_wrong_length_head_stalls() {
  Rig r(512, 4);
  for (uint16_t z = 1; z <= 2; z++) r.core->injectForSelftest(kSelfObj0, ev(z, 130, z));
  std::vector<uint8_t> good = r.kv.data["q0"];
  r.kv.data["q0"].pop_back();
  r.run(61000);
  TEST_ASSERT_TRUE(r.core->stalled());
  TEST_ASSERT_EQUAL(0, r.host.out.size());
  TEST_ASSERT_EQUAL(2, r.core->queued());
  r.kv.data["q0"] = good;
  r.run(10000);
  TEST_ASSERT_FALSE(r.core->stalled());
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(2, c.size());
  TEST_ASSERT_TRUE(c[0] == line(kSelfObj0, ev(1, 130, 1)));
  TEST_ASSERT_TRUE(c[1] == line(kSelfObj0, ev(2, 130, 2)));
}

// Голова не читается и не восстанавливается; перезапуск базового — по-прежнему остановлен
// (с первого tick), qh не меняется, в ЦО ничего.
static void test_stall_survives_restart() {
  Rig r;
  for (uint16_t z = 1; z <= 3; z++) r.core->injectForSelftest(kSelfObj0, ev(z, 130, z));
  r.kv.fail_get = "q0";
  std::vector<uint8_t> qh = r.kv.data["qh"];
  r.boot();                             // остановка найдена при запуске
  TEST_ASSERT_TRUE(r.core->stalled());
  r.run(30000);
  r.boot();
  r.run(61000);
  TEST_ASSERT_TRUE(r.core->stalled());
  TEST_ASSERT_EQUAL(3, r.core->queued());
  TEST_ASSERT_TRUE(qh == r.kv.data["qh"]);
  TEST_ASSERT_EQUAL(0, r.host.out.size());
}

static void test_bad_report_plaintext_ignored() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint8_t pt[REPORT_MAX_BYTES];
  Event e = ev(1);
  TEST_ASSERT_EQUAL(19, encodeReport(1234, 4000, 1, &e, 1, pt));
  pt[0] = 0;  // object 0
  pt[1] = 0;
  uint32_t acked = 0;
  size_t before = r.radio.sent.size();
  TEST_ASSERT_FALSE(r.sendPlain(a, pt, 19, &acked));
  TEST_ASSERT_EQUAL(before, r.radio.sent.size());
  TEST_ASSERT_EQUAL(0, r.core->queued());
  r.run(5000);
  TEST_ASSERT_EQUAL(0, r.cid().size());
}

// --- эпоха нумерации прибора ---

// Другая эпоха: счёт номеров прибора с нуля — события 1…n идут в ЦО, хотя базовый помнил больший
// номер; ACK — последний номер новой эпохи. Та же эпоха — повторы отсеиваются, как прежде.
static void test_epoch_change_resets_count() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  a.epoch = 0x1111;
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(4, 130, 4), ev(5, 130, 5), ev(6, 130, 6)}, &acked));
  TEST_ASSERT_EQUAL(6, acked);
  a.epoch = 0x2222;                       // запись очереди прибора потеряна
  TEST_ASSERT_TRUE(r.report(a, {ev(1, 130, 11), ev(2, 130, 12)}, &acked));
  TEST_ASSERT_EQUAL(2, acked);
  TEST_ASSERT_TRUE(r.report(a, {ev(1, 130, 11), ev(2, 130, 12)}, &acked));   // повтор
  TEST_ASSERT_EQUAL(2, acked);
  TEST_ASSERT_TRUE(r.report(a, {ev(2, 130, 12), ev(3, 130, 13)}, &acked));
  TEST_ASSERT_EQUAL(3, acked);
  r.run(20000);
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(6, c.size());
  TEST_ASSERT_TRUE(c[3] == line(1234, ev(1, 130, 11)));
  TEST_ASSERT_TRUE(c[4] == line(1234, ev(2, 130, 12)));
  TEST_ASSERT_TRUE(c[5] == line(1234, ev(3, 130, 13)));
  for (const std::string& l : c) TEST_ASSERT_TRUE(l.find("E531") == std::string::npos);
}

// Эпоха хранится в d<idx>: после перезапуска базового та же эпоха отсеивает старые номера,
// другая — начинает счёт заново.
static void test_epoch_persisted_across_base_restart() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  a.epoch = 0x3333;
  r.handshake(a);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(r.report(a, {ev(1), ev(2), ev(3)}, &acked));
  r.run(10000);
  r.boot();
  r.handshake(a);
  TEST_ASSERT_TRUE(r.report(a, {ev(2), ev(3)}, &acked));
  TEST_ASSERT_EQUAL(3, acked);
  TEST_ASSERT_EQUAL(0, r.core->queued());
  r.boot();
  r.handshake(a);
  a.epoch = 0x4444;
  TEST_ASSERT_TRUE(r.report(a, {ev(1, 130, 9)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  TEST_ASSERT_EQUAL(1, r.core->queued());
  r.boot();                               // новая эпоха записана
  r.handshake(a);
  TEST_ASSERT_TRUE(r.report(a, {ev(1, 130, 9)}, &acked));
  TEST_ASSERT_EQUAL(1, acked);
  TEST_ASSERT_EQUAL(1, r.core->queued());
}

// Отчёт с эпохой 0 отвергается: ни ACK, ни очереди.
static void test_epoch_zero_rejected() {
  Rig r;
  Device a(1, r.base_kp.pub, 1234);
  r.handshake(a);
  uint8_t pt[REPORT_MAX_BYTES];
  Event e = ev(1);
  TEST_ASSERT_EQUAL(19, encodeReport(1234, 4000, 7, &e, 1, pt));
  pt[4] = pt[5] = pt[6] = pt[7] = 0;
  uint32_t acked = 0;
  TEST_ASSERT_FALSE(r.sendPlain(a, pt, 19, &acked));
  TEST_ASSERT_EQUAL(0, r.core->queued());
}

// --- заголовок очереди qh: нет или негоден — остановка (как нечитаемая голова) ---

// Кадр HS1 нового прибора; true — базовый ответил.
static bool hs1Answered(Rig& r, uint64_t seed) {
  Device d(seed, r.base_kp.pub, 777);
  uint8_t f[kMaxFrame];
  size_t n = d.s.startHandshake(f);
  return frameAnswered(r, f, n);
}

// Хранилище без qh (или с негодным qh): остановлен; больше 60 с ни строки в ЦО, приборам
// без ответа, самопроверка не ставится, в хранилище ничего не пишется; qh не создаётся.
static void test_missing_or_invalid_header_stalls() {
  for (int k = 0; k < 4; k++) {
    Rig r(512, 1000, false);
    if (k == 1) r.kv.data["qh"] = std::vector<uint8_t>(7, 0);              // неверная длина
    if (k == 2) r.kv.data["qh"] = std::vector<uint8_t>(9, 0);
    if (k == 3) r.kv.data["qh"] = {0, 0, 0, 0, 0xE9, 0x03, 0, 0};          // 0…1001 > ёмкости
    r.boot();
    TEST_ASSERT_TRUE(r.core->stalled());
    std::map<std::string, std::vector<uint8_t>> before = r.kv.data;
    size_t puts = r.kv.puts;
    r.run(65000);
    TEST_ASSERT_TRUE(r.core->stalled());
    TEST_ASSERT_EQUAL(0, r.host.out.size());
    TEST_ASSERT_FALSE(hs1Answered(r, 5));
    r.core->injectForSelftest(kSelfObj0, ev(1, 130, 1));
    r.run(2000);
    TEST_ASSERT_EQUAL(puts, r.kv.puts);
    TEST_ASSERT_TRUE(before == r.kv.data);
    TEST_ASSERT_EQUAL(0, r.core->queued());
    TEST_ASSERT_EQUAL(0, r.host.out.size());
  }
}

// qh не читается при запуске, в очереди 300 событий (уже подтверждённых приборам): остановлен,
// самопроверка во время остановки не пишет ничего; чтение восстановилось — все 300 в ЦО по
// порядку, по разу, и работа продолжается.
static void test_header_read_fails_at_start_then_recovers() {
  Rig r;
  for (uint16_t z = 1; z <= 300; z++) r.core->injectForSelftest(kSelfObj0, ev(z, 130, z));
  TEST_ASSERT_EQUAL(300, r.core->queued());
  std::vector<uint8_t> qh = r.kv.data["qh"];
  r.kv.fail_get = "qh";
  r.boot();
  TEST_ASSERT_TRUE(r.core->stalled());
  TEST_ASSERT_EQUAL(0, r.core->queued());
  std::map<std::string, std::vector<uint8_t>> before = r.kv.data;
  size_t puts = r.kv.puts;
  r.run(65000);
  TEST_ASSERT_TRUE(r.kv.failed_gets >= 60 && r.kv.failed_gets <= 67);   // не чаще раза в секунду
  r.core->injectForSelftest(kSelfObj0, ev(999, 130, 999));             // отказ: заголовок неизвестен
  TEST_ASSERT_FALSE(hs1Answered(r, 6));
  r.run(1000);
  TEST_ASSERT_EQUAL(0, r.host.out.size());
  TEST_ASSERT_EQUAL(puts, r.kv.puts);
  TEST_ASSERT_TRUE(before == r.kv.data);
  TEST_ASSERT_TRUE(qh == r.kv.data["qh"]);

  r.kv.fail_get.clear();
  r.run(1100);
  TEST_ASSERT_FALSE(r.core->stalled());
  for (int i = 0; i < 600 && r.core->queued() > 0; i++) r.run(1000);
  TEST_ASSERT_EQUAL(0, r.core->queued());
  std::vector<std::string> c = r.cid();
  TEST_ASSERT_EQUAL(300, c.size());
  for (uint16_t z = 1; z <= 300; z++) TEST_ASSERT_TRUE(c[z - 1] == line(kSelfObj0, ev(z, 130, z)));
  TEST_ASSERT_TRUE(heartbeats(r.host) >= 1);
  TEST_ASSERT_TRUE(hs1Answered(r, 7));                                  // приборы снова слышны
}

// initStore: на чистом хранилище пишет пустой qh, базовый стартует без остановки; читаемый qh
// любой длины — NotEmpty, хранилище не меняется ни на байт; после стирания — снова Ok.
static void test_init_store() {
  SelKv kv;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);
  TEST_ASSERT_EQUAL(1, kv.puts);
  TEST_ASSERT_TRUE(kv.data["qh"] == std::vector<uint8_t>(8, 0));

  Rig r;                                   // Rig вызывает initStore
  TEST_ASSERT_FALSE(r.core->stalled());
  r.run(31000);
  TEST_ASSERT_TRUE(heartbeats(r.host) >= 1);
  TEST_ASSERT_TRUE(hs1Answered(r, 8));
  r.core->injectForSelftest(kSelfObj0, ev(1, 130, 1));

  for (int k = 0; k < 4; k++) {
    if (k == 1) r.kv.data["qh"] = {1, 2, 3};
    if (k == 2) r.kv.data["qh"] = std::vector<uint8_t>(40, 0xAB);
    if (k == 3) r.kv.data["qh"] = {0, 0, 0, 0, 0xE9, 0x03, 0, 0};
    std::map<std::string, std::vector<uint8_t>> before = r.kv.data;
    size_t puts = r.kv.puts;
    TEST_ASSERT_TRUE(BaseCore::initStore(r.kv) == BaseCore::InitStore::NotEmpty);
    TEST_ASSERT_EQUAL(puts, r.kv.puts);
    TEST_ASSERT_TRUE(before == r.kv.data);
  }

  r.kv.data.clear();                       // стирание (erase_flash)
  TEST_ASSERT_TRUE(BaseCore::initStore(r.kv) == BaseCore::InitStore::Ok);
  r.boot();
  TEST_ASSERT_FALSE(r.core->stalled());

  SelKv bad;
  bad.fail_puts = true;
  TEST_ASSERT_TRUE(BaseCore::initStore(bad) == BaseCore::InitStore::Failed);
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_report_goes_to_host_once);
  RUN_TEST(test_duplicate_report_acked_but_not_forwarded);
  RUN_TEST(test_ack_carries_last_evno);
  RUN_TEST(test_store_failure_means_no_ack_and_redelivery);
  RUN_TEST(test_table_write_failure_acked_after_rewrite);
  RUN_TEST(test_queue_full_stops_acks_then_drains_in_order);
  RUN_TEST(test_last_evno_survives_restart);
  RUN_TEST(test_queue_survives_restart);
  RUN_TEST(test_second_device_same_object_emits_531_once);
  RUN_TEST(test_first_device_emits_no_531);
  RUN_TEST(test_table_eviction_lru);
  RUN_TEST(test_bad_report_plaintext_ignored);
  RUN_TEST(test_ring_many_laps_in_order_exactly_once);
  RUN_TEST(test_ring_full_refuses_and_keeps_head_slot);
  RUN_TEST(test_ring_restart_across_wrap);
  RUN_TEST(test_unreadable_head_stalls_then_resumes_in_order);
  RUN_TEST(test_wrong_length_head_stalls);
  RUN_TEST(test_stall_survives_restart);
  RUN_TEST(test_missing_or_invalid_header_stalls);
  RUN_TEST(test_header_read_fails_at_start_then_recovers);
  RUN_TEST(test_init_store);
  RUN_TEST(test_epoch_change_resets_count);
  RUN_TEST(test_epoch_persisted_across_base_restart);
  RUN_TEST(test_epoch_zero_rejected);
  return UNITY_END();
}
