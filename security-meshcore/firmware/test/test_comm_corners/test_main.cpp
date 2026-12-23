// Корнер-кейсы радиосвязи, сеансов Noise IK, ретрансляторов, асимметричного канала,
// сна/пробуждения, переполнения таблиц/очередей и связки радио <-> BaseCore <-> HostGate <-> ЦО.
#include <unity.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <deque>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../support/fakes.h"
#include "../support/sim.h"
#include "base_core.h"
#include "events.h"
#include "frames.h"
#include "host_gate.h"
#include "noise_ik.h"
#include "object_core.h"
#include "session.h"
#include "surgard.h"

using namespace sm;

void setUp() {}
void tearDown() {}

namespace {

constexpr uint32_t kMin = 60000;

KeyPair makeKeys(FakeRng& rng) {
  uint8_t priv[32];
  rng.fill(priv, 32);
  KeyPair kp;
  keypairFromPriv(priv, &kp);
  return kp;
}

ObjectCfg alarmCfg(uint16_t object, uint16_t test_min = 30, uint8_t retries = 4,
                   bool restore = false) {
  ObjectCfg c{};
  c.object = object;
  c.test_period_min = test_min;
  c.fast_retries = retries;
  c.batt_low_mv = 3300;
  c.screen_s = 0;
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    c.in[i].purpose = Purpose::Panic;
    c.in[i].contact = Contact::NC;
    c.in[i].zone = (uint16_t)(i + 1);
    c.in[i].part = 1;
    c.in[i].debounce_ms = 100;
    c.in[i].report_restore = restore;
    c.in[i].min_interval_s = 0;
    c.in[i].custom_code = 0;
  }
  return c;
}

Event mkEv(uint32_t evno, uint16_t code = 130, uint16_t zone = 1, uint8_t qual = QUAL_EVENT,
           uint8_t part = 1) {
  Event e;
  e.evno = evno;
  e.qual = qual;
  e.code = code;
  e.part = part;
  e.zone = zone;
  return e;
}

uint16_t lineObject(const std::string& s) { return (uint16_t)atoi(s.substr(7, 4).c_str()); }
uint16_t lineCode(const std::string& s) { return (uint16_t)atoi(s.substr(12, 3).c_str()); }
uint16_t lineZone(const std::string& s) { return (uint16_t)atoi(s.substr(17, 3).c_str()); }

struct BaseOut {
  BaseSessions::Rx rx;
  uint8_t out[kMaxFrame];
  size_t out_len = 0;
  uint8_t pt[kMaxPlain];
  RxData d;
};

BaseOut feedBase(BaseSessions& b, const uint8_t* f, size_t n) {
  BaseOut r;
  memset(&r.d, 0, sizeof(r.d));
  r.rx = b.onFrame(f, n, r.out, &r.out_len, r.pt, &r.d);
  return r;
}

void doHandshake(ObjectSession& os, BaseSessions& bs) {
  uint8_t hs1[kMaxFrame];
  size_t hn = os.startHandshake(hs1);
  TEST_ASSERT_EQUAL(kHdrLen + kHs1Body, hn);
  BaseOut r = feedBase(bs, hs1, hn);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kHs2, r.out[0]);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(os.onFrame(r.out, r.out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  TEST_ASSERT_TRUE(os.ready());
  TEST_ASSERT_FALSE(os.handshaking());
}

void pulseInput(World& w, SimDevice& d, uint8_t idx) {
  d.mv[idx] = World::alarmMv(d.cfg.in[idx]);
  w.run(1000);
  d.mv[idx] = World::normalMv(d.cfg.in[idx]);
  w.run(1000);
}

// Радио, отказывающее в send() (имитация заполненного пула пакетов MeshCore).
struct FlakyTxLink : Radio {
  LossyLink& inner;
  FakeRng rng;
  uint32_t fail_first = 0;
  double fail_prob = 0.0;
  uint32_t calls = 0;
  uint32_t failed = 0;

  FlakyTxLink(LossyLink& l, uint64_t seed, uint32_t first, double p)
      : inner(l), rng(seed), fail_first(first), fail_prob(p) {}

  bool send(const uint8_t* f, size_t n) override {
    calls++;
    if (calls <= fail_first || uniform01(rng) < fail_prob) {
      failed++;
      return false;
    }
    return inner.send(f, n);
  }
};

}  // namespace

// ============================================================================
// Категория A: Рукопожатие, MITM, подделка кадров и границы счётчиков сеанса
// ============================================================================

// 1. MITM подделывает HS2 с перехваченным hs_id чужим ключом базы:
//    поддельный HS2 отвергается, НЕ ломая ни прежний рабочий сеанс S1, ни текущее знакомство
//    (защита от single-packet DoS), так что настоящий HS2 сразу после него успешно завершается.
static void test_mitm_spoofed_hs2_preserves_live_session_and_recovers() {
  FakeRng r1(1), r2(2), r3(3), r4(4);
  KeyPair base_kp = makeKeys(r1);
  KeyPair fake_base_kp = makeKeys(r2);
  KeyPair dev_kp = makeKeys(r3);

  BaseSessions real_base(base_kp, r1);
  BaseSessions mitm_base(fake_base_kp, r2);
  ObjectSession dev(dev_kp, base_kp.pub, r3);

  // Устанавливаем рабочий сеанс S1.
  doHandshake(dev, real_base);
  uint8_t df[kMaxFrame];
  size_t dn = dev.sealData((const uint8_t*)"s1-a", 4, df);
  BaseOut d1 = feedBase(real_base, df, dn);
  TEST_ASSERT_TRUE(d1.rx == BaseSessions::Rx::Data && d1.d.first);

  // Прибор начинает перезнакомство (HS1), перехваченное MITM.
  uint8_t hs1[kMaxFrame];
  size_t h1n = dev.startHandshake(hs1);
  TEST_ASSERT_EQUAL(kHdrLen + kHs1Body, h1n);
  TEST_ASSERT_TRUE(dev.handshaking());

  // Настоящий базовый отвечает настоящим HS2 (задержан в эфире).
  BaseOut real_hs2 = feedBase(real_base, hs1, h1n);
  TEST_ASSERT_TRUE(real_hs2.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kHs2, real_hs2.out[0]);

  // MITM не может расшифровать HS1 чужим ключом, но знает hs_id и шлёт поддельный HS2.
  TEST_ASSERT_TRUE(feedBase(mitm_base, hs1, h1n).rx == BaseSessions::Rx::Ignored);
  uint8_t forged_hs2[kMaxFrame];
  r4.fill(forged_hs2, kHdrLen + kHs2Body);
  forged_hs2[0] = kHs2;
  forged_hs2[1] = kHs2Body;
  memcpy(forged_hs2 + 2, hs1 + 2, 4);  // перехваченный hs_id

  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.onFrame(forged_hs2, kHdrLen + kHs2Body, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_TRUE(dev.handshaking());   // подделка не сорвала незавершённое знакомство!
  TEST_ASSERT_TRUE(dev.ready());         // прежний рабочий сеанс S1 НЕ сломан

  // Прежний сеанс S1 по-прежнему работает в обе стороны до прихода настоящего HS2.
  dn = dev.sealData((const uint8_t*)"s1-b", 4, df);
  BaseOut d2 = feedBase(real_base, df, dn);
  TEST_ASSERT_TRUE(d2.rx == BaseSessions::Rx::Data && !d2.d.first);
  TEST_ASSERT_EQUAL_UINT32(d1.d.sid, d2.d.sid);
  uint8_t ack[kMaxFrame];
  size_t an = real_base.sealAck(d1.d.sid, 42, ack);
  TEST_ASSERT_TRUE(dev.onFrame(ack, an, &ev) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(42, ev);

  // Запоздавший настоящий HS2 для того же hs_id успешно завершает знакомство и заменяет S1!
  TEST_ASSERT_TRUE(dev.onFrame(real_hs2.out, real_hs2.out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  TEST_ASSERT_FALSE(dev.handshaking());
  // Повторный настоящий HS2 игнорируется.
  TEST_ASSERT_TRUE(dev.onFrame(real_hs2.out, real_hs2.out_len, &ev) == ObjectSession::Rx::Ignored);
  dn = dev.sealData((const uint8_t*)"s2-a", 4, df);
  BaseOut d3 = feedBase(real_base, df, dn);
  TEST_ASSERT_TRUE(d3.rx == BaseSessions::Rx::Data && d3.d.first);
  TEST_ASSERT_TRUE(d3.d.sid != d1.d.sid);
}

// 2. MITM портит байт в HS2 (включая область зашифрованного sid):
//    поскольку sid зашифрован и аутентифицирован внутри noise_msg2, битый HS2 отвергается
//    прибором (не принимается и не ломает сеанс), прибор повторяет HS1 и доставляет всё чисто.
static void test_hs2_tampered_sid_recovers_via_nosess() {
  World w(101);
  bool tampered_once = false;
  w.on_step = [&]() {
    if (tampered_once) return;
    for (auto& p : w.down.q) {
      if (p.f.size() >= kHdrLen + kHs2Body && p.f[0] == kHs2) {
        p.f[6] ^= 0xFF;  // портим байт msg2(sid) в HS2
        tampered_once = true;
        break;
      }
    }
  };
  SimDevice& d = w.addDevice(alarmCfg(1001), 501);
  pulseInput(w, d, 0);
  TEST_ASSERT_TRUE(w.settle(5 * kMin));
  TEST_ASSERT_TRUE(tampered_once);
  // Битый HS2 отвергнут криптографически (NOSESS не понадобился), повторный HS1 прошёл.
  TEST_ASSERT_EQUAL(0, w.down.n_type[kNoSess]);
  TEST_ASSERT_TRUE(w.up.n_type[kHs1] >= 2);
  TEST_ASSERT_EQUAL(0, d.core->status().queued);
  // E305 + E120 (зона 1) доставлены ровно по разу.
  auto evs = w.host.events();
  TEST_ASSERT_EQUAL(2, evs.size());
  TEST_ASSERT_EQUAL(305, lineCode(evs[0]));
  TEST_ASSERT_EQUAL(120, lineCode(evs[1]));
  TEST_ASSERT_EQUAL(1, lineZone(evs[1]));
}

// 3. Многохоповые знакомства в полёте (kPendingHs):
//    - HS2 от HS1, вытесненного более чем kPendingHs новыми HS1, игнорируется и не срывает
//      текущее знакомство;
//    - запоздавший HS2 в пределах окна kPendingHs успешно завершает сеанс и стирает все
//      остальные ожидающие слоты (повторный HS2 для другого слота игнорируется).
static void test_stale_hs2_for_superseded_hs1_ignored() {
  FakeRng r1(11), r2(12);
  KeyPair base_kp = makeKeys(r1), dev_kp = makeKeys(r2);
  BaseSessions base(base_kp, r1);
  ObjectSession dev(dev_kp, base_kp.pub, r2);

  uint8_t hs1_evicted[kMaxFrame];
  size_t n_ev = dev.startHandshake(hs1_evicted);
  BaseOut hs2_evicted = feedBase(base, hs1_evicted, n_ev);
  TEST_ASSERT_TRUE(hs2_evicted.rx == BaseSessions::Rx::Reply);

  // Ещё kPendingHs рукопожатий вытесняют hs1_evicted, но оставляют все новые в окне.
  BaseOut hs2_window[ObjectSession::kPendingHs];
  for (size_t i = 0; i < ObjectSession::kPendingHs; i++) {
    uint8_t hs1[kMaxFrame];
    size_t n = dev.startHandshake(hs1);
    hs2_window[i] = feedBase(base, hs1, n);
    TEST_ASSERT_TRUE(hs2_window[i].rx == BaseSessions::Rx::Reply);
  }

  uint32_t ev = 0;
  // Вытесненный HS2 игнорируется; handshaking() остаётся true!
  TEST_ASSERT_TRUE(dev.onFrame(hs2_evicted.out, hs2_evicted.out_len, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_TRUE(dev.handshaking());
  TEST_ASSERT_FALSE(dev.ready());
  TEST_ASSERT_EQUAL_UINT32(1, dev.hs2IdMissCount());

  // Запоздавший HS2 для самого старого из оставшихся в окне (слот 0) принимается!
  TEST_ASSERT_TRUE(dev.onFrame(hs2_window[0].out, hs2_window[0].out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  TEST_ASSERT_TRUE(dev.ready());
  TEST_ASSERT_FALSE(dev.handshaking());

  // После завершения знакомства все остальные слоты стёрты — их HS2 игнорируются.
  TEST_ASSERT_TRUE(dev.onFrame(hs2_window[ObjectSession::kPendingHs - 1].out,
                               hs2_window[ObjectSession::kPendingHs - 1].out_len, &ev) ==
                   ObjectSession::Rx::Ignored);
}

// 4. Во время перезнакомства (HS1 отправлен, HS2 ещё не пришёл) ACK прежнего сеанса принимается;
//    после прихода HS2 старые ACK и NOSESS прежнего sid игнорируются.
static void test_ack_on_old_session_accepted_while_rehandshaking_then_ignored_after_hs2() {
  FakeRng r1(21), r2(22);
  KeyPair base_kp = makeKeys(r1), dev_kp = makeKeys(r2);
  BaseSessions base(base_kp, r1);
  ObjectSession dev(dev_kp, base_kp.pub, r2);

  doHandshake(dev, base);
  uint8_t df[kMaxFrame];
  size_t dn = dev.sealData((const uint8_t*)"m1", 2, df);
  BaseOut d1 = feedBase(base, df, dn);
  TEST_ASSERT_TRUE(d1.rx == BaseSessions::Rx::Data);

  // Готовим два ACK и NOSESS для старого sid.
  uint8_t ack1[kMaxFrame], ack2[kMaxFrame], old_ns[kMaxFrame];
  size_t a1n = base.sealAck(d1.d.sid, 10, ack1);
  size_t a2n = base.sealAck(d1.d.sid, 11, ack2);
  uint8_t old_sid_b[4];
  putU32(old_sid_b, d1.d.sid);
  size_t nsn = buildNoSess(old_sid_b, old_ns);

  // Прибор начал новое знакомство, HS2 ещё в пути.
  uint8_t hs1[kMaxFrame];
  size_t h1n = dev.startHandshake(hs1);
  BaseOut hs2 = feedBase(base, hs1, h1n);
  TEST_ASSERT_TRUE(dev.handshaking());

  // ACK1 по старому сеансу ДО HS2 — должен быть принят.
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.onFrame(ack1, a1n, &ev) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(10, ev);

  // Приходит HS2 — переходим на новый сеанс.
  TEST_ASSERT_TRUE(dev.onFrame(hs2.out, hs2.out_len, &ev) == ObjectSession::Rx::HandshakeDone);

  // ACK2 и NOSESS по старому sid ПОСЛЕ HS2 — игнорируются.
  ev = 99;
  TEST_ASSERT_TRUE(dev.onFrame(ack2, a2n, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_EQUAL_UINT32(99, ev);
  TEST_ASSERT_TRUE(dev.onFrame(old_ns, nsn, &ev) == ObjectSession::Rx::Ignored);
}

// 5. Несколько ожидающих HS1 одного прибора на базовом:
//    sealAck для ожидающего сеанса возвращает 0; прежний рабочий сеанс жив до первого верного DATA
//    нового сеанса, после чего сразу удаляется (NOSESS).
static void test_overlapping_hs1_from_same_device_keeps_live_until_first_data() {
  FakeRng r1(31), r2(32);
  KeyPair base_kp = makeKeys(r1), dev_kp = makeKeys(r2);
  BaseSessions base(base_kp, r1);
  ObjectSession dev(dev_kp, base_kp.pub, r2);

  doHandshake(dev, base);
  uint8_t df[kMaxFrame];
  size_t dn = dev.sealData((const uint8_t*)"live1", 5, df);
  BaseOut live = feedBase(base, df, dn);
  TEST_ASSERT_TRUE(live.rx == BaseSessions::Rx::Data && live.d.first);

  // Два новых HS1 подряд (создают два ожидающих слота).
  uint8_t hs1[kMaxFrame];
  BaseOut p1 = feedBase(base, hs1, dev.startHandshake(hs1));
  TEST_ASSERT_TRUE(p1.rx == BaseSessions::Rx::Reply);

  BaseOut p2 = feedBase(base, hs1, dev.startHandshake(hs1));
  TEST_ASSERT_TRUE(p2.rx == BaseSessions::Rx::Reply);

  // Старый рабочий сеанс всё ещё жив и работает.
  uint8_t old_data[kMaxFrame];
  size_t odn = dev.sealData((const uint8_t*)"live2", 5, old_data);
  BaseOut live2 = feedBase(base, old_data, odn);
  TEST_ASSERT_TRUE(live2.rx == BaseSessions::Rx::Data && !live2.d.first);
  TEST_ASSERT_EQUAL_UINT32(live.d.sid, live2.d.sid);

  // Готовим кадр DATA на старом сеансе для проверки после переключения.
  size_t stale_n = dev.sealData((const uint8_t*)"stale", 5, old_data);

  // Прибор принимает p2 и шифрует первый DATA нового сеанса (до его прихода на базу сеанс ожидает).
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.onFrame(p2.out, p2.out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  dn = dev.sealData((const uint8_t*)"new1", 4, df);
  uint32_t sid_p2 = getU32(df + 2);
  TEST_ASSERT_TRUE(sid_p2 != live.d.sid);
  uint8_t ack[kMaxFrame];
  TEST_ASSERT_EQUAL(0, base.sealAck(sid_p2, 1, ack));   // ожидающий сеанс ACK не выдаёт

  BaseOut new1 = feedBase(base, df, dn);
  TEST_ASSERT_TRUE(new1.rx == BaseSessions::Rx::Data && new1.d.first);
  TEST_ASSERT_EQUAL_UINT32(sid_p2, new1.d.sid);

  // Прежний рабочий сеанс удалён: кадр по нему получает NOSESS, sealAck -> 0.
  BaseOut stale_rx = feedBase(base, old_data, stale_n);
  TEST_ASSERT_TRUE(stale_rx.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kNoSess, stale_rx.out[0]);
  TEST_ASSERT_EQUAL(0, base.sealAck(live.d.sid, 1, ack));
}

// 6. Перестановка счётчиков (пропуск ctr=1, приход ctr=2, затем поздний ctr=1 -> отброс),
//    то же для ACK actr, а также честный отказ на валидно подписанных ctr=0 и actr=0 свежего сеанса.
static void test_out_of_order_data_and_ack_counters_and_zero_ctr_rejected() {
  FakeRng r1(41), r2(42);
  KeyPair base_kp = makeKeys(r1), dev_kp = makeKeys(r2);
  BaseSessions base(base_kp, r1);
  ObjectSession dev(dev_kp, base_kp.pub, r2);
  doHandshake(dev, base);

  // Свежий сеанс (last_ctr == 0): валидно зашифрованный DATA с ctr=0 обязан быть отвергнут!
  dev.debugSetCtr(0);
  uint8_t d0[kMaxFrame];
  size_t n0 = dev.sealData((const uint8_t*)"zero", 4, d0);
  TEST_ASSERT_TRUE(n0 > 0);
  TEST_ASSERT_EQUAL_UINT32(0, getU32(d0 + 6));
  TEST_ASSERT_TRUE(feedBase(base, d0, n0).rx == BaseSessions::Rx::Ignored);

  // После sealData(ctr=0) счётчик стал 1: готовим ctr=1 и ctr=2.
  uint8_t d1[kMaxFrame], d2[kMaxFrame];
  size_t n1 = dev.sealData((const uint8_t*)"one", 3, d1);
  size_t n2 = dev.sealData((const uint8_t*)"two", 3, d2);
  TEST_ASSERT_EQUAL_UINT32(1, getU32(d1 + 6));
  TEST_ASSERT_EQUAL_UINT32(2, getU32(d2 + 6));
  // d2 (ctr=2) приходит раньше d1 (ctr=1).
  BaseOut r2o = feedBase(base, d2, n2);
  TEST_ASSERT_TRUE(r2o.rx == BaseSessions::Rx::Data && r2o.d.first);
  TEST_ASSERT_EQUAL_MEMORY("two", r2o.pt, 3);
  // Запоздавший d1 (ctr=1 < last_ctr=2) игнорируется.
  TEST_ASSERT_TRUE(feedBase(base, d1, n1).rx == BaseSessions::Rx::Ignored);

  // Свежий last_actr == 0 на приборе: валидно зашифрованный ACK с actr=0 обязан быть отвергнут!
  base.debugSetActr(r2o.d.sid, 0);
  uint8_t a0[kMaxFrame];
  size_t an0 = base.sealAck(r2o.d.sid, 99, a0);
  TEST_ASSERT_TRUE(an0 > 0);
  TEST_ASSERT_EQUAL_UINT32(0, getU32(a0 + 6));
  uint32_t ev = 77;
  TEST_ASSERT_TRUE(dev.onFrame(a0, an0, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_EQUAL_UINT32(77, ev);

  // ACK actr=2 приходит раньше actr=1; поздний actr=1 игнорируется.
  uint8_t a1[kMaxFrame], a2[kMaxFrame];
  size_t an1 = base.sealAck(r2o.d.sid, 1, a1);
  size_t an2 = base.sealAck(r2o.d.sid, 2, a2);
  TEST_ASSERT_TRUE(dev.onFrame(a2, an2, &ev) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(2, ev);
  ev = 77;
  TEST_ASSERT_TRUE(dev.onFrame(a1, an1, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_EQUAL_UINT32(77, ev);
}

// 7. Флуд HS1 (100 чужих/повторных HS1 на базовый с 4 слотами):
//    ожидающие слоты вытесняют только ожидающие, 2 живых сеанса легитимных приборов не страдают.
static void test_hs1_flood_does_not_evict_live_sessions() {
  FakeRng r1(51), r2(52), r3(53), rf(54);
  KeyPair base_kp = makeKeys(r1);
  BaseSessions base(base_kp, r1, 4);

  KeyPair kp_a = makeKeys(r2), kp_b = makeKeys(r3);
  ObjectSession dev_a(kp_a, base_kp.pub, r2);
  ObjectSession dev_b(kp_b, base_kp.pub, r3);
  doHandshake(dev_a, base);
  doHandshake(dev_b, base);

  uint8_t df[kMaxFrame];
  BaseOut la = feedBase(base, df, dev_a.sealData((const uint8_t*)"a0", 2, df));
  BaseOut lb = feedBase(base, df, dev_b.sealData((const uint8_t*)"b0", 2, df));
  TEST_ASSERT_TRUE(la.rx == BaseSessions::Rx::Data && lb.rx == BaseSessions::Rx::Data);

  // Злоумышленник шлёт 100 настоящих HS1 (с валидным открытым ключом базового) без последующего DATA.
  for (int i = 0; i < 100; i++) {
    KeyPair atk_kp = makeKeys(rf);
    ObjectSession atk(atk_kp, base_kp.pub, rf);
    uint8_t hs1[kMaxFrame];
    size_t hn = atk.startHandshake(hs1);
    BaseOut rep = feedBase(base, hs1, hn);
    TEST_ASSERT_TRUE(rep.rx == BaseSessions::Rx::Reply);
    TEST_ASSERT_EQUAL_HEX8(kHs2, rep.out[0]);
  }

  // Оба рабочих сеанса A и B остались живы!
  BaseOut la2 = feedBase(base, df, dev_a.sealData((const uint8_t*)"a1", 2, df));
  BaseOut lb2 = feedBase(base, df, dev_b.sealData((const uint8_t*)"b1", 2, df));
  TEST_ASSERT_TRUE(la2.rx == BaseSessions::Rx::Data && !la2.d.first);
  TEST_ASSERT_TRUE(lb2.rx == BaseSessions::Rx::Data && !lb2.d.first);
  TEST_ASSERT_EQUAL_UINT32(la.d.sid, la2.d.sid);
  TEST_ASSERT_EQUAL_UINT32(lb.d.sid, lb2.d.sid);
}

// 8. Исчерпание счётчика ACK базового (actr == 0xFFFFFFFF):
//    базовый перестаёт выдавать ACK -> прибор делает fast_retries повторов, затем HS1 ->
//    получает новый сеанс (actr=1) и доставляет события без потерь и дублей.
static void test_base_actr_exhaustion_triggers_rehandshake_and_recovers() {
  World w(88);
  SimDevice& d = w.addDevice(alarmCfg(1001), 601);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));

  // Узнаём рабочий sid прибора из последнего DATA.
  w.up.record = true;
  pulseInput(w, d, 0);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));
  uint32_t sid = 0;
  for (const auto& f : w.up.offered)
    if (!f.empty() && f[0] == kData) sid = getU32(f.data() + 2);
  TEST_ASSERT_TRUE(sid != 0);
  w.up.record = false;

  // Ставим actr = 0xFFFFFFFE: ещё один ACK пройдёт, следующий вернёт 0.
  w.base->debugSetSessionActr(sid, 0xFFFFFFFEu);
  pulseInput(w, d, 1);  // этот ACK (actr=0xFFFFFFFE) ещё уйдёт
  TEST_ASSERT_TRUE(w.settle(2 * kMin));

  // Теперь actr == 0xFFFFFFFF: базовый примет событие в очередь, но ACK выдать не сможет.
  size_t hs1_before = w.up.n_type[kHs1];
  pulseInput(w, d, 2);
  TEST_ASSERT_TRUE(w.settle(5 * kMin));
  TEST_ASSERT_TRUE(w.up.n_type[kHs1] > hs1_before);  // перезнакомство произошло
  TEST_ASSERT_EQUAL(0, d.core->status().queued);

  // E305 + зоны 1, 2, 3 — ровно 4 события в ЦО, без дублей и пропусков!
  auto evs = w.host.events();
  TEST_ASSERT_EQUAL(4, evs.size());
  TEST_ASSERT_EQUAL(305, lineCode(evs[0]));
  TEST_ASSERT_EQUAL(1, lineZone(evs[1]));
  TEST_ASSERT_EQUAL(2, lineZone(evs[2]));
  TEST_ASSERT_EQUAL(3, lineZone(evs[3]));
}

// 9. Исчерпание ctr объектового прибора прямо посреди слива >8 событий (2 пакета DATA):
//    первый пакет уходит с ctr=0xFFFFFFFE и подтверждается -> прибор сразу начинает HS1
//    (не ждёт 8 с впустую) и доставляет оставшиеся события без потерь и дублей.
static void test_object_ctr_exhaustion_mid_multibatch_drain_recovers() {
  World w(99);
  SimDevice& d = w.addDevice(alarmCfg(1001, 30, 4, true), 701);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));

  // Копим 12 событий (6 пар тревога+восстановление по зонам 1..6) при выключенном uplink.
  w.up.loss = 1.0;
  for (uint8_t i = 0; i < 6; i++) pulseInput(w, d, i);
  TEST_ASSERT_EQUAL(12, d.core->status().queued);

  // Оставляем ровно 1 кадр DATA до исчерпания ctr_.
  d.core->debugSetSessionCtr(0xFFFFFFFEu);
  size_t hs1_before = w.up.n_type[kHs1];
  w.up.loss = 0.0;
  TEST_ASSERT_TRUE(w.settle(3 * kMin));

  TEST_ASSERT_TRUE(w.up.n_type[kHs1] > hs1_before);
  TEST_ASSERT_EQUAL(0, d.core->status().queued);
  // E305 + 12 событий = 13 строк в ЦО.
  TEST_ASSERT_EQUAL(13, w.host.events().size());
}

// 10. Границы разбора кадров: base_pub малого порядка (нули), чужое направление кадров,
//     обрезанные кадры, неверные длины, и хвост нулей MeshCore (до кратности 16 байт) для ВСЕХ 5 типов.
static void test_low_order_base_pub_and_frame_boundaries_and_meshcore_padding() {
  FakeRng r1(61), r2(62);
  KeyPair dev_kp = makeKeys(r1), base_kp = makeKeys(r2);
  uint8_t zero_pub[32] = {};
  ObjectSession bad_dev(dev_kp, zero_pub, r1);
  uint8_t out[kMaxFrame];
  TEST_ASSERT_EQUAL(0, bad_dev.startHandshake(out));
  TEST_ASSERT_FALSE(bad_dev.ready());
  TEST_ASSERT_FALSE(bad_dev.handshaking());

  // Все 5 типов с хвостом нулей до 165 байт (как после дополнения MeshCore) принимаются.
  BaseSessions base(base_kp, r2);
  ObjectSession dev(dev_kp, base_kp.pub, r1);
  uint8_t padded[kMaxFrame];

  // HS1 с хвостом нулей
  size_t hn = dev.startHandshake(out);
  memset(padded, 0, sizeof(padded));
  memcpy(padded, out, hn);
  BaseOut hs2 = feedBase(base, padded, sizeof(padded));
  TEST_ASSERT_TRUE(hs2.rx == BaseSessions::Rx::Reply && hs2.out[0] == kHs2);

  // Базовый игнорирует HS2/ACK/NOSESS
  TEST_ASSERT_TRUE(feedBase(base, hs2.out, hs2.out_len).rx == BaseSessions::Rx::Ignored);

  // HS2 с хвостом нулей
  memset(padded, 0, sizeof(padded));
  memcpy(padded, hs2.out, hs2.out_len);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.onFrame(padded, sizeof(padded), &ev) == ObjectSession::Rx::HandshakeDone);

  // Прибор игнорирует HS1 и DATA
  TEST_ASSERT_TRUE(dev.onFrame(out, hn, &ev) == ObjectSession::Rx::Ignored);

  // DATA с хвостом нулей
  size_t dn = dev.sealData((const uint8_t*)"pad", 3, out);
  TEST_ASSERT_TRUE(dev.onFrame(out, dn, &ev) == ObjectSession::Rx::Ignored);
  memset(padded, 0, sizeof(padded));
  memcpy(padded, out, dn);
  BaseOut dr = feedBase(base, padded, sizeof(padded));
  TEST_ASSERT_TRUE(dr.rx == BaseSessions::Rx::Data && dr.d.pt_len == 3);

  // ACK с хвостом нулей
  size_t an = base.sealAck(dr.d.sid, 7, out);
  TEST_ASSERT_TRUE(feedBase(base, out, an).rx == BaseSessions::Rx::Ignored);
  memset(padded, 0, sizeof(padded));
  memcpy(padded, out, an);
  TEST_ASSERT_TRUE(dev.onFrame(padded, sizeof(padded), &ev) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(7, ev);

  // NOSESS с хвостом нулей (и с ненулевым мусором в хвосте — соль MeshTransport!)
  uint8_t sid_b[4];
  putU32(sid_b, dr.d.sid);
  size_t nn = buildNoSess(sid_b, out);
  TEST_ASSERT_TRUE(feedBase(base, out, nn).rx == BaseSessions::Rx::Ignored);
  memset(padded, 0xA5, sizeof(padded));  // случайная соль в хвосте 16-байтного блока
  memcpy(padded, out, nn);
  TEST_ASSERT_TRUE(dev.onFrame(padded, 16, &ev) == ObjectSession::Rx::NoSession);

  // Неверные длины и обрезка для каждого типа -> parseFrame == false
  Frame fr;
  TEST_ASSERT_FALSE(parseFrame(out, 0, &fr));
  TEST_ASSERT_FALSE(parseFrame(out, 1, &fr));
  const struct { uint8_t type; size_t body; } cases[] = {
      {kHs1, kHs1Body}, {kHs2, kHs2Body}, {kAck, kAckBody}, {kNoSess, kNoSessBody}};
  for (const auto& c : cases) {
    uint8_t b[kMaxFrame] = {};
    b[0] = c.type;
    b[1] = (uint8_t)(c.body - 1);
    TEST_ASSERT_FALSE(parseFrame(b, sizeof(b), &fr));
    b[1] = (uint8_t)(c.body + 1);
    TEST_ASSERT_FALSE(parseFrame(b, sizeof(b), &fr));
    b[1] = (uint8_t)c.body;
    TEST_ASSERT_FALSE(parseFrame(b, kHdrLen + c.body - 1, &fr));  // обрезан на 1 байт
    TEST_ASSERT_TRUE(parseFrame(b, kHdrLen + c.body, &fr));
  }
  uint8_t bd[kMaxFrame + 4] = {};
  bd[0] = kData;
  bd[1] = kDataBodyMin - 1;
  TEST_ASSERT_FALSE(parseFrame(bd, sizeof(bd), &fr));
  bd[1] = kDataBodyMax + 1;
  TEST_ASSERT_FALSE(parseFrame(bd, sizeof(bd), &fr));
  bd[1] = kDataBodyMin;
  TEST_ASSERT_FALSE(parseFrame(bd, kHdrLen + kDataBodyMin - 1, &fr));
  TEST_ASSERT_TRUE(parseFrame(bd, kHdrLen + kDataBodyMin, &fr));
  bd[0] = 0x10;
  TEST_ASSERT_FALSE(parseFrame(bd, sizeof(bd), &fr));
}

// ============================================================================
// Категория B: Асимметричный эфир, пропадание связи, ретрансляторы, failover, 70 приборов
// ============================================================================

// 11. Односторонняя связь (uplink жив, downlink 100% мёртв):
//     прибор повторяет DATA -> переходит на HS1 -> новые тревоги копятся ->
//     базовый дедуплицирует повторы (0 дублей в ЦО!) -> downlink возвращается -> всё доставлено.
static void test_one_way_downlink_dead_then_recovers_no_duplicates() {
  World w(111);
  SimDevice& d = w.addDevice(alarmCfg(1001), 1101);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));
  size_t base_evs = w.host.events().size();

  // Downlink полностью мёртв: базовый слышит прибор, прибор не слышит ACK и HS2.
  w.down.loss = 1.0;
  pulseInput(w, d, 0);  // зона 1 дойдёт до базового и ЦО, но ACK потеряется
  w.run(3 * kMin);      // прибор исчерпает fast_retries и уйдёт в редкие HS1
  TEST_ASSERT_FALSE(d.core->status().link_ready);
  TEST_ASSERT_EQUAL(base_evs + 1, w.host.events().size());  // повторы DATA НЕ создали дублей!

  // Ещё 3 тревоги разных зон, пока downlink мёртв (прибор в HS1, DATA уже не уходит).
  pulseInput(w, d, 1);
  pulseInput(w, d, 2);
  pulseInput(w, d, 3);
  w.run(2 * kMin);
  TEST_ASSERT_EQUAL(4, d.core->status().queued);

  // Downlink восстанавливается.
  w.down.loss = 0.0;
  TEST_ASSERT_TRUE(w.settle(5 * kMin));
  TEST_ASSERT_EQUAL(0, d.core->status().queued);
  TEST_ASSERT_TRUE(d.core->status().link_ready);

  // Все 4 зоны в ЦО по одному разу, в точном порядке!
  auto evs = w.host.events();
  TEST_ASSERT_EQUAL(base_evs + 4, evs.size());
  for (uint16_t z = 1; z <= 4; z++) {
    TEST_ASSERT_EQUAL(120, lineCode(evs[base_evs + z - 1]));
    TEST_ASSERT_EQUAL(z, lineZone(evs[base_evs + z - 1]));
  }
}

// 12. Полный блэкаут uplink + переполнение очереди прибора (>32 событий, смесь тревог и служебных)
//     + слив всех 32 событий 4 пакетами DATA подряд при возврате связи с 20% потерь.
static void test_one_way_uplink_dead_queue_overflow_32_then_recovers() {
  World w(121);
  // test_period_min = 5, restore = true -> легко набрать >32 событий.
  SimDevice& d = w.addDevice(alarmCfg(1001, 5, 4, true), 1201);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));
  size_t before = w.host.events().size();

  w.up.loss = 1.0;
  // Сначала служебные события (батарея + периодический тест).
  d.core->onBattery(3100, w.now);
  w.run(6 * kMin);  // E602 в очереди
  // Теперь 17 пар тревога+восстановление (34 события класса тревог > 32!):
  // служебные (E302, E602) должны быть вытеснены первыми, и ещё 2 самых старых события тревог.
  for (int k = 0; k < 17; k++) {
    pulseInput(w, d, (uint8_t)(k % INPUT_COUNT));
  }
  TEST_ASSERT_EQUAL(EventQueue::kMaxQueue, d.core->status().queued);

  // Ещё один периодический тест — не должен вытеснить ни одной тревоги!
  w.run(6 * kMin);
  TEST_ASSERT_EQUAL(EventQueue::kMaxQueue, d.core->status().queued);

  // Связь возвращается с 20% потерь и 20% повторов.
  w.up.loss = w.down.loss = 0.2;
  w.up.dup = w.down.dup = 0.2;
  TEST_ASSERT_TRUE(w.settle(15 * kMin));
  TEST_ASSERT_EQUAL(0, d.core->status().queued);

  auto evs = w.host.events();
  size_t delivered = evs.size() - before;
  TEST_ASSERT_TRUE(delivered >= 32);
  // Первые 32 доставленных после блэкаута — все класса тревог (120), ни одного 302/602 среди них!
  for (size_t i = 0; i < 32; i++) {
    TEST_ASSERT_EQUAL(120, lineCode(evs[before + i]));
  }
}

// 13. Медленный профиль LoRa (SF12/BW62.5, fast_ms=25 с) через 2 ретранслятора:
//     высокая задержка (2.5 с) + дублирование каждого пакета (второй приход через 1..3 с) + 25% потерь.
static void test_high_latency_repeater_duplicates_slow_lora_profile() {
  uint32_t now = 1000;
  FakeRng kr(131), br(132), dr1(133), dr2(134);
  KeyPair base_kp = makeKeys(kr), dev1_kp = makeKeys(dr1), dev2_kp = makeKeys(dr2);
  MemKv base_kv, kv1, kv2;
  TEST_ASSERT_TRUE(BaseCore::initStore(base_kv) == BaseCore::InitStore::Ok);
  FakeHost host;
  LossyLink up(135, now), down(136, now);
  up.latency_ms = down.latency_ms = 2500;
  up.max_delay_ms = down.max_delay_ms = 3000;
  up.dup = down.dup = 1.0;    // 2 ретранслятора: каждый пакет приходит дважды
  up.loss = down.loss = 0.25;

  BaseCore base(BaseCfg{1, 1}, base_kp, down, br, base_kv, host);
  ObjectCfg c1 = alarmCfg(101), c2 = alarmCfg(102);
  ObjectCore o1(c1, dev1_kp, base_kp.pub, up, dr1, kv1, 25000);
  ObjectCore o2(c2, dev2_kp, base_kp.pub, up, dr2, kv2, 25000);
  o1.begin(now);
  o2.begin(now);

  uint16_t mv1[INPUT_COUNT], mv2[INPUT_COUNT];
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    mv1[i] = World::normalMv(c1.in[i]);
    mv2[i] = World::normalMv(c2.in[i]);
  }

  auto step = [&]() {
    now += 100;
    for (const auto& f : up.takeDue()) base.onFrame(f.data(), f.size(), now);
    for (const auto& f : down.takeDue()) {
      o1.onFrame(f.data(), f.size(), now);
      o2.onFrame(f.data(), f.size(), now);
    }
    for (uint8_t i = 0; i < INPUT_COUNT; i++) {
      o1.onSample(i, mv1[i], now);
      o2.onSample(i, mv2[i], now);
    }
    o1.tick(now);
    o2.tick(now);
    base.tick(now);
  };

  auto run = [&](uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += 100) step();
  };

  // Подаём 6 тревог на объект 101 и 6 на объект 102.
  for (uint8_t i = 0; i < 6; i++) {
    mv1[i] = World::alarmMv(c1.in[i]);
    mv2[i] = World::alarmMv(c2.in[i]);
    run(1000);
    mv1[i] = World::normalMv(c1.in[i]);
    mv2[i] = World::normalMv(c2.in[i]);
    run(15000);
  }
  for (uint32_t t = 0; t < 20 * kMin; t += 100) {
    if (base.queued() == 0 && o1.status().queued == 0 && o2.status().queued == 0 &&
        up.q.empty() && down.q.empty())
      break;
    step();
  }
  run(10000);

  TEST_ASSERT_EQUAL(0, o1.status().queued);
  TEST_ASSERT_EQUAL(0, o2.status().queued);
  TEST_ASSERT_EQUAL(0, base.queued());

  std::set<uint16_t> z1, z2;
  size_t c101 = 0, c102 = 0;
  for (const auto& s : host.events()) {
    if (lineObject(s) == 101) {
      c101++;
      if (lineCode(s) == 120) z1.insert(lineZone(s));
    } else if (lineObject(s) == 102) {
      c102++;
      if (lineCode(s) == 120) z2.insert(lineZone(s));
    }
  }
  TEST_ASSERT_EQUAL(7, c101);  // E305 + 6 тревог, ровно по разу
  TEST_ASSERT_EQUAL(7, c102);
  TEST_ASSERT_EQUAL(6, z1.size());
  TEST_ASSERT_EQUAL(6, z2.size());
}

// 14. Одновременный перезапуск ОБЪЕКТОВОГО и БАЗОВОГО посреди обмена (плюс краткий офлайн ЦО):
//     ни одно событие не теряется (at-least-once).
static void test_simultaneous_object_and_base_reboot_mid_flight() {
  World w(141);
  SimDevice& d = w.addDevice(alarmCfg(1001), 1401);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));

  w.host.setOnline(false);
  pulseInput(w, d, 0);  // зона 1 доходит до очереди базового (ЦО офлайн)
  w.run(5000);
  TEST_ASSERT_EQUAL(1, w.base->queued());

  w.down.loss = 1.0;
  pulseInput(w, d, 1);  // зона 2 в базе, но ACK не дошёл до прибора
  w.run(1000);
  w.up.loss = 1.0;
  pulseInput(w, d, 2);  // зона 3 только в очереди прибора
  TEST_ASSERT_TRUE(d.core->status().queued >= 2);
  TEST_ASSERT_TRUE(w.base->queued() >= 2);

  // Одновременный перезапуск обоих приборов!
  w.restartBase();
  w.restartDevice(0);
  w.up.loss = 0.0;
  w.down.loss = 0.0;
  w.host.setOnline(true);

  TEST_ASSERT_TRUE(w.settle(10 * kMin));
  TEST_ASSERT_EQUAL(0, d.core->status().queued);
  TEST_ASSERT_EQUAL(0, w.base->queued());

  // Все 3 зоны (1, 2, 3) и оба E305 дошли до ЦО!
  std::set<uint16_t> zones;
  size_t e305 = 0;
  for (const auto& s : w.host.events()) {
    if (lineCode(s) == 120) zones.insert(lineZone(s));
    if (lineCode(s) == 305) e305++;
  }
  TEST_ASSERT_EQUAL(3, zones.size());
  TEST_ASSERT_TRUE(zones.count(1) && zones.count(2) && zones.count(3));
  TEST_ASSERT_TRUE(e305 >= 2);
}

// 15. Аварийное переключение на запасной базовый (пустое хранилище, тот же ключ сети)
//     ПРЯМО ПОСРЕДИ передачи с неподтверждёнными событиями в очереди прибора:
//     запасной отвечает NOSESS -> прибор перезнакомится и доставит все события, E531 нет.
static void test_spare_base_failover_mid_flight_unacked_events() {
  World w(151);
  SimDevice& d = w.addDevice(alarmCfg(1001), 1501);
  TEST_ASSERT_TRUE(w.settle(2 * kMin));

  // Подаём 3 тревоги, когда основной базовый уже «умер» (uplink обрезан).
  w.up.loss = 1.0;
  pulseInput(w, d, 0);
  pulseInput(w, d, 1);
  pulseInput(w, d, 2);
  TEST_ASSERT_EQUAL(3, d.core->status().queued);

  // Включается запасной базовый с пустой flash и тем же ключом сети.
  w.replaceBaseWithSpare();
  w.up.loss = 0.0;

  TEST_ASSERT_TRUE(w.settle(5 * kMin));
  TEST_ASSERT_EQUAL(0, d.core->status().queued);
  TEST_ASSERT_EQUAL(0, w.base->queued());

  std::set<uint16_t> zones;
  for (const auto& s : w.host.events()) {
    TEST_ASSERT_TRUE(lineCode(s) != 531);
    if (lineCode(s) == 120) zones.insert(lineZone(s));
  }
  TEST_ASSERT_EQUAL(3, zones.size());
  TEST_ASSERT_TRUE(zones.count(1) && zones.count(2) && zones.count(3));
}

// 16. Два ОДНОВРЕМЕННО живых прибора с одним номером объекта (1001) и разными ключами
//     вперемешку шлют тревоги при 25% потерь и перестановках:
//     E531 ровно один, номера событий друг другу не мешают, все тревоги обеих плат доходят.
static void test_two_live_devices_same_object_interleaved_under_loss() {
  World w(161);
  w.up.loss = w.down.loss = 0.25;
  w.up.delay = w.down.delay = 0.25;
  SimDevice& a = w.addDevice(alarmCfg(1001), 1601);
  SimDevice& b = w.addDevice(alarmCfg(1001), 1602);
  TEST_ASSERT_TRUE(w.settle(15 * kMin));

  // Прибор A шлёт зоны 1,2,3; прибор B шлёт зоны 4,5,6 вперемешку.
  for (uint8_t k = 0; k < 3; k++) {
    pulseInput(w, a, k);
    pulseInput(w, b, (uint8_t)(k + 3));
    w.run(5000);
  }
  TEST_ASSERT_TRUE(w.settle(15 * kMin));
  TEST_ASSERT_EQUAL(0, a.core->status().queued);
  TEST_ASSERT_EQUAL(0, b.core->status().queued);

  size_t c531 = 0, c305 = 0;
  std::multiset<uint16_t> zones;
  for (const auto& s : w.host.events()) {
    TEST_ASSERT_EQUAL(1001, lineObject(s));
    if (lineCode(s) == 531) c531++;
    if (lineCode(s) == 305) c305++;
    if (lineCode(s) == 120) zones.insert(lineZone(s));
  }
  TEST_ASSERT_EQUAL(1, c531);
  TEST_ASSERT_EQUAL(2, c305);
  TEST_ASSERT_EQUAL(6, zones.size());
  for (uint16_t z = 1; z <= 6; z++) TEST_ASSERT_EQUAL(1, zones.count(z));
}

// 17. Больше приборов, чем слотов сеансов базового (70 приборов на 64 слота BaseSessions):
//     вытесненные сеансы получают NOSESS, перезнакомились и доставили все события без потерь и дублей.
static void test_more_devices_than_session_table_64_lru_eviction_and_recovery() {
  World w(171);
  constexpr size_t kDevs = 70;
  for (size_t i = 0; i < kDevs; i++) {
    w.addDevice(alarmCfg((uint16_t)(100 + i), 60), 1700 + i);
    // Разносим старты на 1 с, чтобы эфир равномерно заполнил 64 слота и вытеснил первые 6.
    w.run(1000);
  }
  TEST_ASSERT_TRUE(w.settle(5 * kMin));

  // Первые 10 приборов (чьи сеансы точно были вытеснены последними 6) шлют тревогу зоны 1.
  size_t nosess_before = w.down.n_type[kNoSess];
  for (size_t i = 0; i < 10; i++) {
    w.devs[i]->mv[0] = World::alarmMv(w.devs[i]->cfg.in[0]);
  }
  w.run(1000);
  for (size_t i = 0; i < 10; i++) {
    w.devs[i]->mv[0] = World::normalMv(w.devs[i]->cfg.in[0]);
  }
  TEST_ASSERT_TRUE(w.settle(5 * kMin));
  TEST_ASSERT_TRUE(w.down.n_type[kNoSess] > nosess_before);  // вытеснение и восстановление через NOSESS

  // У каждого из 70 объектов ровно 1 E305, у первых 10 ещё ровно 1 E120 (зона 1).
  std::map<uint16_t, size_t> c305, c120;
  for (const auto& s : w.host.events()) {
    uint16_t obj = lineObject(s);
    if (lineCode(s) == 305) c305[obj]++;
    if (lineCode(s) == 120) c120[obj]++;
  }
  for (size_t i = 0; i < kDevs; i++) {
    uint16_t obj = (uint16_t)(100 + i);
    TEST_ASSERT_EQUAL(1, c305[obj]);
    TEST_ASSERT_EQUAL(i < 10 ? 1 : 0, c120[obj]);
  }
}

// 18. Периодические отказы Radio::send() (пул пакетов MeshCore переполнен / радио занято)
//     как на объектовом, так и на базовом: ни один узел не зависает, все события доходят.
static void test_radio_send_failures_tx_pool_exhaustion_object_and_base() {
  uint32_t now = 1000;
  FakeRng kr(181), br(182), dr(183);
  KeyPair base_kp = makeKeys(kr), dev_kp = makeKeys(dr);
  MemKv base_kv, dev_kv;
  TEST_ASSERT_TRUE(BaseCore::initStore(base_kv) == BaseCore::InitStore::Ok);
  FakeHost host;
  LossyLink up_raw(184, now), down_raw(185, now);
  FlakyTxLink up(up_raw, 186, 2, 0.35), down(down_raw, 187, 2, 0.35);

  BaseCore base(BaseCfg{1, 1}, base_kp, down, br, base_kv, host);
  ObjectCfg c = alarmCfg(1001);
  ObjectCore obj(c, dev_kp, base_kp.pub, up, dr, dev_kv);
  obj.begin(now);

  uint16_t mv[INPUT_COUNT];
  for (size_t i = 0; i < INPUT_COUNT; i++) mv[i] = World::normalMv(c.in[i]);

  auto step = [&]() {
    now += 100;
    for (const auto& f : up_raw.takeDue()) base.onFrame(f.data(), f.size(), now);
    for (const auto& f : down_raw.takeDue()) obj.onFrame(f.data(), f.size(), now);
    for (uint8_t i = 0; i < INPUT_COUNT; i++) obj.onSample(i, mv[i], now);
    obj.tick(now);
    base.tick(now);
  };
  auto run = [&](uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += 100) step();
  };

  for (uint8_t z = 0; z < 4; z++) {
    mv[z] = World::alarmMv(c.in[z]);
    run(1000);
    mv[z] = World::normalMv(c.in[z]);
    run(1000);
  }
  for (uint32_t t = 0; t < 15 * kMin; t += 100) {
    if (obj.status().queued == 0 && base.queued() == 0 && up_raw.q.empty() && down_raw.q.empty())
      break;
    step();
  }

  TEST_ASSERT_TRUE(up.failed > 0 && down.failed > 0);
  TEST_ASSERT_EQUAL(0, obj.status().queued);
  TEST_ASSERT_EQUAL(0, base.queued());
  auto evs = host.events();
  TEST_ASSERT_EQUAL(5, evs.size());  // E305 + зоны 1..4 ровно по разу
  TEST_ASSERT_EQUAL(305, lineCode(evs[0]));
  for (uint16_t z = 1; z <= 4; z++) TEST_ASSERT_EQUAL(z, lineZone(evs[z]));
}

// 19. Две независимые сети (A и B) в одном общем эфире: каждый кадр слышат оба базовых
//     и оба прибора; перекрёстных помех и чужих событий нет, обе сети доставляют всё.
static void test_two_networks_same_channel_isolation() {
  uint32_t now = 1000;
  FakeRng rA(191), rB(192), dA(193), dB(194);
  KeyPair baseA_kp = makeKeys(rA), baseB_kp = makeKeys(rB);
  KeyPair devA_kp = makeKeys(dA), devB_kp = makeKeys(dB);
  MemKv bkvA, bkvB, dkvA, dkvB;
  TEST_ASSERT_TRUE(BaseCore::initStore(bkvA) == BaseCore::InitStore::Ok);
  TEST_ASSERT_TRUE(BaseCore::initStore(bkvB) == BaseCore::InitStore::Ok);
  FakeHost hostA, hostB;
  LossyLink air(195, now);  // общий широковещательный эфир для всех!
  air.loss = 0.1;

  BaseCore baseA(BaseCfg{1, 1}, baseA_kp, air, rA, bkvA, hostA);
  BaseCore baseB(BaseCfg{2, 2}, baseB_kp, air, rB, bkvB, hostB);
  ObjectCfg cA = alarmCfg(1111), cB = alarmCfg(2222);
  ObjectCore objA(cA, devA_kp, baseA_kp.pub, air, dA, dkvA);
  ObjectCore objB(cB, devB_kp, baseB_kp.pub, air, dB, dkvB);
  objA.begin(now);
  objB.begin(now);

  uint16_t mvA[INPUT_COUNT], mvB[INPUT_COUNT];
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    mvA[i] = World::normalMv(cA.in[i]);
    mvB[i] = World::normalMv(cB.in[i]);
  }
  auto step = [&]() {
    now += 100;
    for (const auto& f : air.takeDue()) {
      baseA.onFrame(f.data(), f.size(), now);
      baseB.onFrame(f.data(), f.size(), now);
      objA.onFrame(f.data(), f.size(), now);
      objB.onFrame(f.data(), f.size(), now);
    }
    for (uint8_t i = 0; i < INPUT_COUNT; i++) {
      objA.onSample(i, mvA[i], now);
      objB.onSample(i, mvB[i], now);
    }
    objA.tick(now);
    objB.tick(now);
    baseA.tick(now);
    baseB.tick(now);
  };
  auto run = [&](uint32_t ms) {
    for (uint32_t t = 0; t < ms; t += 100) step();
  };

  for (uint8_t z = 0; z < 3; z++) {
    mvA[z] = World::alarmMv(cA.in[z]);
    mvB[z] = World::alarmMv(cB.in[z]);
    run(1000);
    mvA[z] = World::normalMv(cA.in[z]);
    mvB[z] = World::normalMv(cB.in[z]);
    run(2000);
  }
  for (uint32_t t = 0; t < 10 * kMin; t += 100) {
    if (objA.status().queued == 0 && objB.status().queued == 0 &&
        baseA.queued() == 0 && baseB.queued() == 0 && air.q.empty())
      break;
    step();
  }

  auto evA = hostA.events(), evB = hostB.events();
  TEST_ASSERT_EQUAL(4, evA.size());
  TEST_ASSERT_EQUAL(4, evB.size());
  for (const auto& s : evA) TEST_ASSERT_EQUAL(1111, lineObject(s));
  for (const auto& s : evB) TEST_ASSERT_EQUAL(2222, lineObject(s));
}

// ============================================================================
// Категория C: Сон/пробуждение RX, переполнение millis(), отчёты/эпохи и HostGate+ЦО
// ============================================================================

// 20. Окно сна nextWakeMs при реальном отключении приёмника во сне:
//     (а) NOSESS при пустой очереди и живом старом сеансе держит RX открытым на fast_ms_ (регрессия!);
//     (б) при пропадании базового прибор засыпает между редкими попытками, просыпается на TX+RX,
//         ловит HS2/ACK после возврата базового и доставляет накопленные события;
//     (в) тревога на входе мгновенно будит спящий прибор и доставляется.
static void test_sleep_rx_off_window_and_nosess_empty_queue_rx_stay_awake() {
  uint32_t now = 1000;
  FakeRng kr(201), br(202), dr(203);
  KeyPair base_kp = makeKeys(kr), dev_kp = makeKeys(dr);
  MemKv base_kv, dev_kv;
  TEST_ASSERT_TRUE(BaseCore::initStore(base_kv) == BaseCore::InitStore::Ok);
  FakeHost host;
  LossyLink up(204, now), down(205, now);
  up.latency_ms = down.latency_ms = 200;

  BaseCore base(BaseCfg{1, 1}, base_kp, down, br, base_kv, host);
  ObjectCfg c = alarmCfg(1001, 10, 2);  // test=10 мин, fast_retries=2
  for (size_t i = 1; i < INPUT_COUNT; i++) c.in[i].purpose = Purpose::Off;
  ObjectCore obj(c, dev_kp, base_kp.pub, up, dr, dev_kv);
  obj.begin(now);

  uint16_t mv0 = World::normalMv(c.in[0]);
  bool radio_asleep = false;
  uint32_t sleep_steps = 0;

  auto step = [&](bool ext_wake = false) {
    now += 100;
    uint32_t wake = obj.nextWakeMs(now);
    bool asleep_now = !ext_wake && wake > 0;
    radio_asleep = asleep_now;
    if (asleep_now) sleep_steps++;

    for (const auto& f : up.takeDue()) base.onFrame(f.data(), f.size(), now);
    for (const auto& f : down.takeDue()) {
      // Во сне SX1262 выключен — входящие кадры теряются!
      if (!radio_asleep) obj.onFrame(f.data(), f.size(), now);
    }
    if (!radio_asleep || ext_wake) {
      obj.onSample(0, mv0, now);
      obj.tick(now);
    }
    base.tick(now);
  };

  // Устаканиваем вход и доставляем E305.
  for (int i = 0; i < 50; i++) step(true);
  TEST_ASSERT_EQUAL(0, obj.status().queued);
  TEST_ASSERT_TRUE(obj.status().link_ready);
  TEST_ASSERT_TRUE(obj.nextWakeMs(now) > 5 * kMin);  // можно спать

  // (а) NOSESS при пустой очереди и живом сеансе: отправлен HS1 -> nextWakeMs ДОЛЖЕН быть 0 на fast_ms_!
  up.record = true;
  obj.onButton(now);
  for (int i = 0; i < 30; i++) step(true);
  TEST_ASSERT_EQUAL(0, obj.status().queued);
  uint32_t sid = 0;
  for (const auto& f : up.offered)
    if (!f.empty() && f[0] == kData) sid = getU32(f.data() + 2);
  up.record = false;
  uint8_t sid_b[4], ns[kMaxFrame];
  putU32(sid_b, sid);
  size_t nsn = buildNoSess(sid_b, ns);
  obj.onFrame(ns, nsn, now);  // отправил HS1, очередь пуста, sess_.ready() ещё true
  // Прибор обязан не засыпать в течение fast_ms_, пока ждёт HS2!
  TEST_ASSERT_EQUAL(0, obj.nextWakeMs(now));
  TEST_ASSERT_EQUAL(0, obj.nextWakeMs(now + ObjectCore::kFastMs - 100));
  // Прокручиваем 1 с — приходит HS2, сеанс обновлён, снова можно спать!
  for (int i = 0; i < 10; i++) step();
  TEST_ASSERT_TRUE(obj.nextWakeMs(now) > 0);

  // (б) Пропадание базового на 3 мин: прибор уходит в редкий режим и реально СПИТ между попытками.
  up.loss = 1.0;
  mv0 = World::alarmMv(c.in[0]);
  for (int i = 0; i < 5; i++) step(true);   // внешнее пробуждение по пину (тревога!)
  mv0 = World::normalMv(c.in[0]);
  for (int i = 0; i < 5; i++) step(true);
  TEST_ASSERT_EQUAL(1, obj.status().queued);

  sleep_steps = 0;
  for (uint32_t t = 0; t < 3 * kMin; t += 100) step();
  TEST_ASSERT_TRUE(sleep_steps > 500);  // радио действительно спало в паузах редкого режима!

  // Базовый возвращается: прибор сам просыпается по таймеру попытки, держит RX fast_ms_,
  // ловит HS2 и ACK и доставляет тревогу!
  up.loss = 0.0;
  for (uint32_t t = 0; t < 3 * kMin; t += 100) {
    if (obj.status().queued == 0 && base.queued() == 0) break;
    step();
  }
  TEST_ASSERT_EQUAL(0, obj.status().queued);
  TEST_ASSERT_EQUAL(0, base.queued());
  auto evs = host.events();
  TEST_ASSERT_EQUAL(3, evs.size());  // E305, E601, E120
  TEST_ASSERT_EQUAL(120, lineCode(evs[2]));
}

// 21. Ограничение NOSESS (раз в 60 с) и nextWakeMs() при переполнении millis() 0xFFFFFFFF -> 0.
static void test_nosess_rate_limit_and_next_wake_across_millis_wraparound() {
  FakeRng kr(211), br(212), dr(213);
  KeyPair base_kp = makeKeys(kr), dev_kp = makeKeys(dr);
  BaseSessions base(base_kp, br);
  FakeRadio radio;
  MemKv kv;
  ObjectCfg c = alarmCfg(1001, 10, 4);
  for (size_t i = 0; i < INPUT_COUNT; i++) c.in[i].purpose = Purpose::Off;

  uint32_t now = 0xFFFF8000u;  // 32.7 с до переполнения
  ObjectCore obj(c, dev_kp, base_kp.pub, radio, dr, kv);
  obj.begin(now);
  // Прокачиваем HS1->HS2->DATA->ACK.
  size_t idx = 0;
  auto pump = [&]() {
    while (idx < radio.sent.size()) {
      auto f = radio.sent[idx++];
      BaseOut r = feedBase(base, f.data(), f.size());
      if (r.rx == BaseSessions::Rx::Reply) {
        obj.onFrame(r.out, r.out_len, now);
      } else if (r.rx == BaseSessions::Rx::Data) {
        uint8_t ack[kMaxFrame];
        size_t an = base.sealAck(r.d.sid, 1, ack);
        obj.onFrame(ack, an, now);
      }
    }
  };
  pump();
  TEST_ASSERT_TRUE(obj.status().ever_acked);

  // Достаём sid рабочего сеанса.
  uint8_t sid_b[4];
  memcpy(sid_b, radio.sent.back().data() + 2, 4);
  uint8_t ns[kMaxFrame];
  size_t nsn = buildNoSess(sid_b, ns);

  // Первый NOSESS за 10 с до переполнения -> сразу HS1, nextWakeMs == 0 на fast_ms_.
  now = 0xFFFFD8F0u;  // -10000 мс до 0
  size_t before = radio.sent.size();
  obj.onFrame(ns, nsn, now);
  TEST_ASSERT_EQUAL(before + 1, radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kHs1, radio.sent.back()[0]);
  TEST_ASSERT_EQUAL(0, obj.nextWakeMs(now + 5000));
  // Через 8 с (всё ещё до переполнения) окно RX закрывается, nextWakeMs > 0 и не переполняется.
  uint32_t w1 = obj.nextWakeMs(now + ObjectCore::kFastMs);
  TEST_ASSERT_TRUE(w1 > 0 && w1 <= 10 * kMin);

  // Повторный NOSESS после переполнения через 59.9 с -> подавлен!
  now += 59900u;  // перешли через 0!
  TEST_ASSERT_TRUE(now < 0x100000u);
  obj.onFrame(ns, nsn, now);
  TEST_ASSERT_EQUAL(before + 1, radio.sent.size());

  // Ещё через 100 мс (ровно 60 с) -> проходит!
  now += 100u;
  obj.onFrame(ns, nsn, now);
  TEST_ASSERT_EQUAL(before + 2, radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kHs1, radio.sent.back()[0]);
  // И nextWakeMs после переполнения снова держит RX на fast_ms_.
  TEST_ASSERT_EQUAL(0, obj.nextWakeMs(now + 4000));
  uint32_t w2 = obj.nextWakeMs(now + ObjectCore::kFastMs);
  TEST_ASSERT_TRUE(w2 > 0 && w2 <= 10 * kMin);
}

// 22. Отчёт с count=0 (неизвестный прибор, известный прибор, смена эпохи с count=0)
//     и немонотонные/повторные evno внутри одного отчёта.
static void test_empty_report_and_non_monotonic_evnos_and_epoch_change_empty() {
  FakeRng kr(221), br(222), dr(223);
  KeyPair base_kp = makeKeys(kr), dev_kp = makeKeys(dr);
  FakeRadio radio;
  MemKv kv;
  MemStream host;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);
  BaseCore base(BaseCfg{1, 1}, base_kp, radio, br, kv, host);
  ObjectSession dev(dev_kp, base_kp.pub, dr);

  // Знакомство.
  uint8_t f[kMaxFrame];
  size_t hn = dev.startHandshake(f);
  base.onFrame(f, hn, 1000);
  uint32_t dummy = 0;
  TEST_ASSERT_TRUE(dev.onFrame(radio.sent.back().data(), radio.sent.back().size(), &dummy) ==
                   ObjectSession::Rx::HandshakeDone);

  auto sendRep = [&](uint32_t epoch, const std::vector<Event>& evs, uint32_t* acked) -> bool {
    uint8_t pt[REPORT_MAX_BYTES];
    size_t pn = encodeReport(1001, 4000, epoch, evs.data(), evs.size(), pt);
    TEST_ASSERT_TRUE(pn > 0);
    size_t fn = dev.sealData(pt, pn, f);
    size_t before = radio.sent.size();
    base.onFrame(f, fn, 1000);
    if (radio.sent.size() == before) return false;
    return dev.onFrame(radio.sent.back().data(), radio.sent.back().size(), acked) ==
           ObjectSession::Rx::Ack;
  };

  uint32_t acked = 0;
  // (a) Неизвестный прибор шлёт отчёт с count=0 -> молча игнорируется (без ACK и без записи).
  TEST_ASSERT_FALSE(sendRep(0x1111, {}, &acked));
  TEST_ASSERT_EQUAL(0, base.queued());

  // (b) Немонотонные и дублирующиеся evno внутри одного отчёта: [5, 3, 5, 7, 6] -> берутся [5, 7].
  TEST_ASSERT_TRUE(sendRep(0x1111, {mkEv(5, 130, 5), mkEv(3, 130, 3), mkEv(5, 130, 5),
                                    mkEv(7, 130, 7), mkEv(6, 130, 6)}, &acked));
  TEST_ASSERT_EQUAL_UINT32(7, acked);
  TEST_ASSERT_EQUAL(2, base.queued());

  // (c) Известный прибор шлёт count=0 в той же эпохе -> ACK 7, в очередь ничего.
  acked = 0;
  TEST_ASSERT_TRUE(sendRep(0x1111, {}, &acked));
  TEST_ASSERT_EQUAL_UINT32(7, acked);
  TEST_ASSERT_EQUAL(2, base.queued());

  // (d) Известный прибор шлёт count=0 в НОВОЙ эпохе -> эпоха и last_evno=0 сохраняются, ACK 0;
  //     затем событие evno=1 в новой эпохе принимается!
  acked = 99;
  TEST_ASSERT_TRUE(sendRep(0x2222, {}, &acked));
  TEST_ASSERT_EQUAL_UINT32(0, acked);
  TEST_ASSERT_EQUAL(2, base.queued());

  TEST_ASSERT_TRUE(sendRep(0x2222, {mkEv(1, 130, 9)}, &acked));
  TEST_ASSERT_EQUAL_UINT32(1, acked);
  TEST_ASSERT_EQUAL(3, base.queued());
}

// 23. Атомарный отказ очереди базового при E531 + пачка событий:
//     ёмкость очереди 8, занят 1 слот (свободно 7); второй прибор на том же объекте шлёт 7 событий
//     (с E531 нужно 8 > 7) -> отказ без частичной записи и без ACK; после освобождения 1 слота
//     всё (E531 + 7 событий) принимается атомарно.
static void test_base_queue_atomic_rejection_on_e531_plus_batch_overflow() {
  FakeRng kr(231), br(232), dr1(233), dr2(234);
  KeyPair base_kp = makeKeys(kr), kp1 = makeKeys(dr1), kp2 = makeKeys(dr2);
  FakeRadio radio;
  MemKv kv;
  MemStream host;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);
  BaseCore base(BaseCfg{1, 1}, base_kp, radio, br, kv, host, 16, 8);
  ObjectSession d1(kp1, base_kp.pub, dr1), d2(kp2, base_kp.pub, dr2);

  auto hs = [&](ObjectSession& d) {
    uint8_t f[kMaxFrame];
    base.onFrame(f, d.startHandshake(f), 1000);
    uint32_t dummy = 0;
    TEST_ASSERT_TRUE(d.onFrame(radio.sent.back().data(), radio.sent.back().size(), &dummy) ==
                     ObjectSession::Rx::HandshakeDone);
  };
  auto send = [&](ObjectSession& d, const std::vector<Event>& evs, uint32_t* acked) -> bool {
    uint8_t pt[REPORT_MAX_BYTES], f[kMaxFrame];
    size_t pn = encodeReport(1001, 4000, 1, evs.data(), evs.size(), pt);
    size_t fn = d.sealData(pt, pn, f);
    size_t before = radio.sent.size();
    base.onFrame(f, fn, 1000);
    if (radio.sent.size() == before) return false;
    return d.onFrame(radio.sent.back().data(), radio.sent.back().size(), acked) ==
           ObjectSession::Rx::Ack;
  };

  hs(d1);
  hs(d2);
  uint32_t acked = 0;
  TEST_ASSERT_TRUE(send(d1, {mkEv(1, 130, 1)}, &acked));
  TEST_ASSERT_EQUAL(1, base.queued());

  std::vector<Event> batch7;
  for (uint16_t i = 1; i <= 7; i++) batch7.push_back(mkEv(i, 130, i));

  // Свободно 7 слотов, нужно 8 (E531 + 7) -> атомарный отказ, без ACK!
  TEST_ASSERT_FALSE(send(d2, batch7, &acked));
  TEST_ASSERT_EQUAL(1, base.queued());

  // Сливаем 1 событие в ЦО -> свободно 8 слотов.
  uint32_t t = 1000;
  for (int i = 0; i < 30 && base.queued() > 0; i++) {
    t += 100;
    host.feed("\x06");
    base.tick(t);
  }
  TEST_ASSERT_EQUAL(0, base.queued());

  // Повтор проходит целиком: E531 + 7 событий = 8 в очереди!
  TEST_ASSERT_TRUE(send(d2, batch7, &acked));
  TEST_ASSERT_EQUAL_UINT32(7, acked);
  TEST_ASSERT_EQUAL(8, base.queued());
}

// 24. Задержанный в эфире кадр прежней эпохи прибора:
//     (а) пришёл ПОСЛЕ того, как новый сеанс новой эпохи стал рабочим -> старый sid удалён -> NOSESS;
//     (б) пришёл ДО нового сеанса (пока старый sid жив) -> принят, затем новый сеанс новой эпохи
//         чисто переключает эпоху и доставляет все события новой эпохи без потерь.
static void test_delayed_frame_from_old_epoch_vs_new_epoch() {
  FakeRng kr(241), br(242), dr(243);
  KeyPair base_kp = makeKeys(kr), dev_kp = makeKeys(dr);
  FakeRadio radio;
  MemKv kv;
  MemStream host;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);
  BaseCore base(BaseCfg{1, 1}, base_kp, radio, br, kv, host);

  auto hs = [&](ObjectSession& d) {
    uint8_t f[kMaxFrame];
    base.onFrame(f, d.startHandshake(f), 1000);
    uint32_t dummy = 0;
    TEST_ASSERT_TRUE(d.onFrame(radio.sent.back().data(), radio.sent.back().size(), &dummy) ==
                     ObjectSession::Rx::HandshakeDone);
  };

  // Сеанс S1, эпоха E1 = 0x1001.
  ObjectSession s1(dev_kp, base_kp.pub, dr);
  hs(s1);
  uint8_t pt[REPORT_MAX_BYTES], f1[kMaxFrame], f_delayed[kMaxFrame];
  Event e1 = mkEv(1, 130, 1), e2 = mkEv(2, 130, 2);
  size_t n1 = s1.sealData(pt, encodeReport(1001, 4000, 0x1001, &e1, 1, pt), f1);
  size_t nd = s1.sealData(pt, encodeReport(1001, 4000, 0x1001, &e2, 1, pt), f_delayed);
  base.onFrame(f1, n1, 1000);
  TEST_ASSERT_EQUAL(1, base.queued());

  // Прибор потерял evq, перезапустился -> новый сеанс S2, эпоха E2 = 0x2002.
  ObjectSession s2(dev_kp, base_kp.pub, dr);
  hs(s2);
  uint8_t f2[kMaxFrame];
  Event en1 = mkEv(1, 130, 10);
  size_t n2 = s2.sealData(pt, encodeReport(1001, 4000, 0x2002, &en1, 1, pt), f2);

  // Случай (а): f2 (новая эпоха) пришёл раньше задержанного f_delayed.
  base.onFrame(f2, n2, 1000);
  TEST_ASSERT_EQUAL(2, base.queued());
  size_t sent_before = radio.sent.size();
  base.onFrame(f_delayed, nd, 1000);
  // Старый сеанс S1 уже удалён -> базовый ответил NOSESS, ничего не поставил!
  TEST_ASSERT_EQUAL(sent_before + 1, radio.sent.size());
  TEST_ASSERT_EQUAL_HEX8(kNoSess, radio.sent.back()[0]);
  TEST_ASSERT_EQUAL(2, base.queued());

  // Случай (б): заново — f_delayed приходит ДО f2.
  MemKv kv2;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv2) == BaseCore::InitStore::Ok);
  FakeRadio radio2;
  MemStream host2;
  BaseCore base2(BaseCfg{1, 1}, base_kp, radio2, br, kv2, host2);
  ObjectSession s1b(dev_kp, base_kp.pub, dr);
  {
    uint8_t hf[kMaxFrame];
    base2.onFrame(hf, s1b.startHandshake(hf), 1000);
    uint32_t dummy = 0;
    TEST_ASSERT_TRUE(s1b.onFrame(radio2.sent.back().data(), radio2.sent.back().size(), &dummy) ==
                     ObjectSession::Rx::HandshakeDone);
  }
  size_t n1b = s1b.sealData(pt, encodeReport(1001, 4000, 0x1001, &e1, 1, pt), f1);
  size_t ndb = s1b.sealData(pt, encodeReport(1001, 4000, 0x1001, &e2, 1, pt), f_delayed);
  base2.onFrame(f1, n1b, 1000);

  ObjectSession s2b(dev_kp, base_kp.pub, dr);
  {
    uint8_t hf[kMaxFrame];
    base2.onFrame(hf, s2b.startHandshake(hf), 1000);
    uint32_t dummy = 0;
    TEST_ASSERT_TRUE(s2b.onFrame(radio2.sent.back().data(), radio2.sent.back().size(), &dummy) ==
                     ObjectSession::Rx::HandshakeDone);
  }
  size_t n2b = s2b.sealData(pt, encodeReport(1001, 4000, 0x2002, &en1, 1, pt), f2);
  base2.onFrame(f_delayed, ndb, 1000);  // старая эпоха E1, e2 принят
  base2.onFrame(f2, n2b, 1000);         // новая эпоха E2, en1 принят
  TEST_ASSERT_EQUAL(3, base2.queued());
}

// 25. Полный 4-слойный стек: 2 ObjectCore <-> LossyLink <-> BaseCore (малая очередь=6 для
//     backpressure!) <-> HostGate <-> проблемный USB FIFO ЦО (закрытия порта, NAK, задержки ACK,
//     мусорные байты, одинаковые строки CID подряд):
//     при закрытии порта ЦО очередь базы заполняется -> база перестаёт слать ACK по радио ->
//     приборы держат события у себя -> ЦО открывает порт -> всё доставлено без единой потери!
struct FlakyHostFifo : HostFifo {
  bool port_open = true;
  bool is_free = true;
  std::string cur;
  std::vector<std::string> accepted_events;
  std::deque<uint8_t> rx_q;
  FakeRng rng;
  uint32_t takes = 0;
  uint32_t naks_sent = 0;
  uint32_t junk_sent = 0;
  uint32_t busy_blocks = 0;

  explicit FlakyHostFifo(uint64_t seed) : rng(seed) {}

  bool free() override { return is_free; }
  bool put(const uint8_t* p, size_t n) override {
    if (!is_free) return false;
    cur.assign((const char*)p, n);
    is_free = false;
    return true;
  }
  int rx() override {
    if (rx_q.empty()) return -1;
    int c = rx_q.front();
    rx_q.pop_front();
    return c;
  }

  // Шаг имитации USB-хоста и ЦО.
  void hostStep(bool calm) {
    if (!port_open) {
      if (!is_free) busy_blocks++;
      return;
    }
    if (!is_free) {
      // В спокойной фазе забираем сразу, в шумной — иногда с паузой.
      if (calm || (rng.next() % 100) < 60) {
        std::string line = cur;
        is_free = true;
        takes++;
        uint64_t r = calm ? 99 : (rng.next() % 100);
        if (!calm && (takes == 2 || takes == 5 || r < 15)) {
          // Мусор + NAK: ЦО отвергает строку, событие НЕ принято!
          rx_q.push_back(0xAA);
          rx_q.push_back(0x15);
          junk_sent++;
          naks_sent++;
        } else if (r < 25) {
          // Ответ потерян (молчание): событие не засчитываем, ждём повтора.
        } else {
          if (!line.empty() && line[0] == '5') accepted_events.push_back(line);
          rx_q.push_back(0x06);
        }
      }
    }
  }
};

static void test_e2e_radio_through_host_gate_with_flaky_host_nak_and_port_flaps() {
  uint32_t now = 1000;
  FakeRng kr(251), br(252), dr1(253), dr2(254);
  KeyPair base_kp = makeKeys(kr), kp1 = makeKeys(dr1), kp2 = makeKeys(dr2);
  MemKv base_kv, kv1, kv2;
  TEST_ASSERT_TRUE(BaseCore::initStore(base_kv) == BaseCore::InitStore::Ok);

  FlakyHostFifo fifo(255);
  HostGate gate(fifo);
  LossyLink up(256, now), down(257, now);
  up.loss = down.loss = 0.2;
  up.dup = down.dup = 0.2;
  up.delay = down.delay = 0.2;

  // Малая очередь базового (6) специально для проверки backpressure на радиоканал!
  BaseCore base(BaseCfg{1, 1}, base_kp, down, br, base_kv, gate, 16, 6);
  ObjectCfg c1 = alarmCfg(201, 60, 4, true), c2 = alarmCfg(202, 60, 4, true);
  ObjectCore o1(c1, kp1, base_kp.pub, up, dr1, kv1);
  ObjectCore o2(c2, kp2, base_kp.pub, up, dr2, kv2);
  o1.begin(now);
  o2.begin(now);

  uint16_t mv1[INPUT_COUNT], mv2[INPUT_COUNT];
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    mv1[i] = World::normalMv(c1.in[i]);
    mv2[i] = World::normalMv(c2.in[i]);
  }

  auto step = [&](bool calm) {
    now += 100;
    for (const auto& f : up.takeDue()) base.onFrame(f.data(), f.size(), now);
    for (const auto& f : down.takeDue()) {
      o1.onFrame(f.data(), f.size(), now);
      o2.onFrame(f.data(), f.size(), now);
    }
    for (uint8_t i = 0; i < INPUT_COUNT; i++) {
      o1.onSample(i, mv1[i], now);
      o2.onSample(i, mv2[i], now);
    }
    o1.tick(now);
    o2.tick(now);
    gate.pump(now);
    base.tick(now);
    gate.pump(now);
    fifo.hostStep(calm);
    gate.pump(now);
  };
  auto run = [&](uint32_t ms, bool calm) {
    for (uint32_t t = 0; t < ms; t += 100) step(calm);
  };

  // Ждём доставки E305 обоих приборов.
  run(30000, false);

  // Закрываем порт ЦО и подаём 12 событий (по 6 от каждого прибора, включая повторы одной зоны —
  // чтобы были одинаковые строки CID подряд!). Очередь базы (6) переполнится и даст backpressure!
  fifo.port_open = false;
  for (int k = 0; k < 3; k++) {
    uint8_t z = (uint8_t)(k % 2);  // зоны 1, 2, 1 (повтор одной и той же строки!)
    mv1[z] = World::alarmMv(c1.in[z]);
    mv2[z] = World::alarmMv(c2.in[z]);
    run(1000, false);
    mv1[z] = World::normalMv(c1.in[z]);
    mv2[z] = World::normalMv(c2.in[z]);
    run(2000, false);
  }
  run(30000, false);
  // База забита под завязку, приборы держат остаток у себя!
  TEST_ASSERT_EQUAL(6, base.queued());
  TEST_ASSERT_TRUE(o1.status().queued + o2.status().queued > 0);
  TEST_ASSERT_TRUE(fifo.busy_blocks > 0);

  // Открываем порт ЦО (с NAK и потерями ответов), затем спокойная фаза.
  fifo.port_open = true;
  run(2 * kMin, false);
  for (uint32_t t = 0; t < 15 * kMin; t += 100) {
    if (o1.status().queued == 0 && o2.status().queued == 0 && base.queued() == 0 &&
        up.q.empty() && down.q.empty() && fifo.is_free)
      break;
    step(true);
  }
  run(5000, true);

  TEST_ASSERT_EQUAL(0, o1.status().queued);
  TEST_ASSERT_EQUAL(0, o2.status().queued);
  TEST_ASSERT_EQUAL(0, base.queued());
  TEST_ASSERT_TRUE(fifo.naks_sent > 0);

  // Проверяем: для каждого из 2 объектов дошли E305 + 3 тревоги + 3 восстановления = 7 событий!
  size_t e201 = 0, r201 = 0, s201 = 0;
  size_t e202 = 0, r202 = 0, s202 = 0;
  for (const auto& s : fifo.accepted_events) {
    uint16_t obj = lineObject(s);
    uint16_t code = lineCode(s);
    char q = s[11];
    if (obj == 201) {
      if (code == 305) s201++;
      if (code == 120 && q == 'E') e201++;
      if (code == 120 && q == 'R') r201++;
    } else if (obj == 202) {
      if (code == 305) s202++;
      if (code == 120 && q == 'E') e202++;
      if (code == 120 && q == 'R') r202++;
    }
  }
  TEST_ASSERT_EQUAL(1, s201);
  TEST_ASSERT_EQUAL(3, e201);
  TEST_ASSERT_EQUAL(3, r201);
  TEST_ASSERT_EQUAL(1, s202);
  TEST_ASSERT_EQUAL(3, e202);
  TEST_ASSERT_EQUAL(3, r202);
}

// 26. Восстановление BaseCore после сбоя чтения qh при старте (!hdr_ok_) перезагружает devs_[]
//     (без дубликатов старых событий и с сохранением детектора E531).
static void test_base_stall_recovery_reloads_dev_table() {
  FakeRng r1(261), r2(262), r3(263);
  KeyPair base_kp = makeKeys(r1), dev1_kp = makeKeys(r2), dev2_kp = makeKeys(r3);
  MemKv kv;
  TEST_ASSERT_TRUE(BaseCore::initStore(kv) == BaseCore::InitStore::Ok);

  struct NullRadio : Radio {
    std::vector<std::vector<uint8_t>> sent;
    bool send(const uint8_t* f, size_t n) override {
      sent.emplace_back(f, f + n);
      return true;
    }
  };
  NullRadio br;
  MemStream host;
  BaseCfg bc{1, 1};
  {
    BaseCore base(bc, base_kp, br, r1, kv, host);
    ObjectSession dev(dev1_kp, base_kp.pub, r2);
    uint8_t hs1[kMaxFrame];
    size_t hn = dev.startHandshake(hs1);
    base.onFrame(hs1, hn, 100);
    TEST_ASSERT_EQUAL(1, br.sent.size());
    uint32_t ev = 0;
    TEST_ASSERT_TRUE(dev.onFrame(br.sent.back().data(), br.sent.back().size(), &ev) ==
                     ObjectSession::Rx::HandshakeDone);
    Event e{1, QUAL_EVENT, 130, 1, 1};
    uint8_t pt[REPORT_MAX_BYTES], df[kMaxFrame];
    size_t pn = encodeReport(555, 4000, 77, &e, 1, pt);
    size_t dn = dev.sealData(pt, pn, df);
    base.onFrame(df, dn, 200);
    TEST_ASSERT_EQUAL(1, base.queued());
  }

  // Перезапуск базы при временном сбое чтения KvStore (qh и d0 не читаются в load()).
  kv.fail_gets = true;
  NullRadio br2;
  MemStream host2;
  BaseCore base2(bc, base_kp, br2, r1, kv, host2);
  TEST_ASSERT_TRUE(base2.stalled());

  // Хранилище очнулось: tick() восстанавливает qh и ОБЯЗАН подгрузить таблицу d0..dN.
  kv.fail_gets = false;
  base2.tick(2000);
  TEST_ASSERT_FALSE(base2.stalled());
  size_t q_before = base2.queued();

  // Повтор того же evno=1 от dev1 НЕ должен поставить дубликат в очередь.
  ObjectSession dev1(dev1_kp, base_kp.pub, r2);
  uint8_t hs1[kMaxFrame];
  size_t hn = dev1.startHandshake(hs1);
  base2.onFrame(hs1, hn, 2100);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev1.onFrame(br2.sent.back().data(), br2.sent.back().size(), &ev) ==
                   ObjectSession::Rx::HandshakeDone);
  Event e1{1, QUAL_EVENT, 130, 1, 1};
  uint8_t pt[REPORT_MAX_BYTES], df[kMaxFrame];
  size_t pn = encodeReport(555, 4000, 77, &e1, 1, pt);
  size_t dn = dev1.sealData(pt, pn, df);
  base2.onFrame(df, dn, 2200);
  TEST_ASSERT_EQUAL(q_before, base2.queued());

  // Другой ключ dev2 с тем же object=555 обязан поднять E531 (+ своё событие = +2 в очередь).
  ObjectSession dev2(dev2_kp, base_kp.pub, r3);
  hn = dev2.startHandshake(hs1);
  base2.onFrame(hs1, hn, 2300);
  TEST_ASSERT_TRUE(dev2.onFrame(br2.sent.back().data(), br2.sent.back().size(), &ev) ==
                   ObjectSession::Rx::HandshakeDone);
  pn = encodeReport(555, 4000, 88, &e1, 1, pt);
  dn = dev2.sealData(pt, pn, df);
  base2.onFrame(df, dn, 2400);
  TEST_ASSERT_EQUAL(q_before + 2, base2.queued());
}

// 27. ObjectCore::onBattery не защёлкивает batt_low_ при отказе очереди (32 тревоги),
//     а Inputs::tick() и Inputs::commit() корректно отрабатывают отложенную тревогу и сброс deferred.
static void test_battery_retry_after_full_queue_and_deferred_inputs_tick() {
  FakeRng r1(271), r2(272);
  KeyPair base_kp = makeKeys(r1), dev_kp = makeKeys(r2);
  MemKv okv;
  struct SinkRadio : Radio {
    bool send(const uint8_t*, size_t) override { return true; }
  } radio;
  ObjectCfg cfg = alarmCfg(777);
  cfg.batt_low_mv = 3500;
  for (size_t i = 1; i < INPUT_COUNT; i++) cfg.in[i].purpose = Purpose::Off;
  cfg.in[0].purpose = Purpose::Panic;
  cfg.in[0].contact = Contact::NO;
  cfg.in[0].debounce_ms = 50;
  cfg.in[0].min_interval_s = 10;
  cfg.in[0].report_restore = true;

  ObjectCore obj(cfg, dev_kp, base_kp.pub, radio, r2, okv);
  obj.begin(0, false);

  for (uint32_t k = 0; k < 16; k++) {
    uint32_t t = 1000 + k * 20000;
    obj.onSample(0, 0, t);
    obj.onSample(0, 0, t + 60);      // E120
    obj.onSample(0, 3300, t + 100);
    obj.onSample(0, 3300, t + 160);  // R120
  }
  TEST_ASSERT_EQUAL(32, obj.status().queued);

  // Батарея просела: E302 служебное и не вытесняет 32 тревоги -> batt_low_ НЕ должен защёлкнуться.
  obj.onBattery(3200, 400000);
  TEST_ASSERT_EQUAL(32, obj.status().queued);

  // Очищаем очередь и снова подаём низкое напряжение — E302 обязано встать!
  TEST_ASSERT_TRUE(obj.dropQueue());
  TEST_ASSERT_EQUAL(0, obj.status().queued);
  obj.onBattery(3200, 401000);
  TEST_ASSERT_EQUAL(1, obj.status().queued);

  // Проверяем отложенную тревогу через tick() (без повторного onSample) и сброс deferred при Normal.
  TEST_ASSERT_TRUE(obj.dropQueue());
  obj.onSample(0, 0, 500000);
  obj.onSample(0, 0, 500060);      // E120 (prev_ms = 500060)
  obj.onSample(0, 3300, 500100);
  obj.onSample(0, 3300, 500160);   // R120
  obj.onSample(0, 0, 501000);
  obj.onSample(0, 0, 501060);      // Alarm внутри min_interval_s=10с -> deferred=true
  // Возврат в Normal до истечения 10 с обязан сбросить deferred (nextWakeMs != 0 после очистки очереди).
  obj.onSample(0, 3300, 502000);
  obj.onSample(0, 3300, 502060);
  TEST_ASSERT_TRUE(obj.dropQueue());
  TEST_ASSERT_TRUE(obj.nextWakeMs(515000) > 0);
  // Снова поднимаем отложенную тревогу и оставляем шлейф в Alarm — tick() по истечении 10 с выдаёт её!
  obj.onSample(0, 0, 520000);
  obj.onSample(0, 0, 520060);      // E120 (prev_ms = 520060)
  obj.onSample(0, 3300, 520100);
  obj.onSample(0, 3300, 520160);   // R120
  obj.onSample(0, 0, 521000);
  obj.onSample(0, 0, 521060);      // deferred = true
  size_t q_before_tick = obj.status().queued;
  obj.tick(530060);                // ровно через 10 с — tick() без onSample() обязан выдать E120!
  TEST_ASSERT_EQUAL(q_before_tick + 1, obj.status().queued);
}

int main(int, char**) {
  UNITY_BEGIN();
  // Категория A: сеансы, MITM, подделка, счётчики, границы кадров
  RUN_TEST(test_mitm_spoofed_hs2_preserves_live_session_and_recovers);
  RUN_TEST(test_hs2_tampered_sid_recovers_via_nosess);
  RUN_TEST(test_stale_hs2_for_superseded_hs1_ignored);
  RUN_TEST(test_ack_on_old_session_accepted_while_rehandshaking_then_ignored_after_hs2);
  RUN_TEST(test_overlapping_hs1_from_same_device_keeps_live_until_first_data);
  RUN_TEST(test_out_of_order_data_and_ack_counters_and_zero_ctr_rejected);
  RUN_TEST(test_hs1_flood_does_not_evict_live_sessions);
  RUN_TEST(test_base_actr_exhaustion_triggers_rehandshake_and_recovers);
  RUN_TEST(test_object_ctr_exhaustion_mid_multibatch_drain_recovers);
  RUN_TEST(test_low_order_base_pub_and_frame_boundaries_and_meshcore_padding);
  // Категория B: асимметричный канал, блэкаут, ретрансляторы, failover, 70 приборов, отказы TX, 2 сети
  RUN_TEST(test_one_way_downlink_dead_then_recovers_no_duplicates);
  RUN_TEST(test_one_way_uplink_dead_queue_overflow_32_then_recovers);
  RUN_TEST(test_high_latency_repeater_duplicates_slow_lora_profile);
  RUN_TEST(test_simultaneous_object_and_base_reboot_mid_flight);
  RUN_TEST(test_spare_base_failover_mid_flight_unacked_events);
  RUN_TEST(test_two_live_devices_same_object_interleaved_under_loss);
  RUN_TEST(test_more_devices_than_session_table_64_lru_eviction_and_recovery);
  RUN_TEST(test_radio_send_failures_tx_pool_exhaustion_object_and_base);
  RUN_TEST(test_two_networks_same_channel_isolation);
  // Категория C: сон/пробуждение, переполнение millis(), отчёты/эпохи, backpressure через HostGate
  RUN_TEST(test_sleep_rx_off_window_and_nosess_empty_queue_rx_stay_awake);
  RUN_TEST(test_nosess_rate_limit_and_next_wake_across_millis_wraparound);
  RUN_TEST(test_empty_report_and_non_monotonic_evnos_and_epoch_change_empty);
  RUN_TEST(test_base_queue_atomic_rejection_on_e531_plus_batch_overflow);
  RUN_TEST(test_delayed_frame_from_old_epoch_vs_new_epoch);
  RUN_TEST(test_e2e_radio_through_host_gate_with_flaky_host_nak_and_port_flaps);
  RUN_TEST(test_base_stall_recovery_reloads_dev_table);
  RUN_TEST(test_battery_retry_after_full_queue_and_deferred_inputs_tick);
  return UNITY_END();
}
