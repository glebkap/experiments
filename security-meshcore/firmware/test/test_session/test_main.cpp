// Кадры и сеансы: ObjectSession (прибор) и BaseSessions (базовый).
#include <unity.h>

#include <string.h>

#include "../support/fakes.h"
#include "frames.h"
#include "noise_ik.h"
#include "session.h"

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

// Ключи сети и генераторы обеих сторон.
struct Net {
  FakeRng key_rng{100}, base_rng{200};
  KeyPair base_kp = makeKeys(key_rng);
  BaseSessions base{base_kp, base_rng};
};

// Прибор со своими ключами и генератором.
struct Dev {
  FakeRng rng;
  KeyPair kp;
  ObjectSession s;
  Dev(Net& net, uint64_t seed)
      : rng(seed), kp(makeKeys(rng)), s(kp, net.base_kp.pub, rng) {}
};

// Ответ базового на кадр.
struct BaseOut {
  BaseSessions::Rx rx;
  uint8_t out[kMaxFrame];
  size_t out_len = 0;
  uint8_t pt[kMaxPlain];
  RxData d;
};

static BaseOut baseRx(BaseSessions& b, const uint8_t* f, size_t n) {
  BaseOut r;
  memset(&r.d, 0, sizeof(r.d));
  r.rx = b.onFrame(f, n, r.out, &r.out_len, r.pt, &r.d);
  return r;
}

// Полное знакомство: HS1 -> базовый -> HS2 -> прибор.
static void handshake(Dev& dev, BaseSessions& base) {
  uint8_t hs1[kMaxFrame];
  size_t n = dev.s.startHandshake(hs1);
  TEST_ASSERT_EQUAL(2 + kHs1Body, n);
  BaseOut r = baseRx(base, hs1, n);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL(2 + kHs2Body, r.out_len);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(r.out, r.out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  TEST_ASSERT_TRUE(dev.s.ready());
}

// Прибор шифрует pt; базовый обязан принять.
static RxData sendData(Dev& dev, BaseSessions& base, const char* text) {
  uint8_t f[kMaxFrame];
  size_t n = dev.s.sealData((const uint8_t*)text, strlen(text), f);
  TEST_ASSERT_EQUAL(2 + 8 + strlen(text) + 16, n);
  BaseOut r = baseRx(base, f, n);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Data);
  TEST_ASSERT_EQUAL(strlen(text), r.d.pt_len);
  TEST_ASSERT_EQUAL_MEMORY(text, r.pt, strlen(text));
  TEST_ASSERT_EQUAL_MEMORY(dev.kp.pub, r.d.dev_pub, 32);
  return r.d;
}

static void ackRoundtrip(Dev& dev, BaseSessions& base, uint32_t sid, uint32_t evno) {
  uint8_t f[kMaxFrame];
  size_t n = base.sealAck(sid, evno, f);
  TEST_ASSERT_EQUAL(2 + kAckBody, n);
  uint32_t got = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(f, n, &got) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(evno, got);
}

void test_handshake_then_data_then_ack() {
  Net net;
  Dev dev(net, 1);
  TEST_ASSERT_FALSE(dev.s.ready());
  uint8_t f[kMaxFrame];
  TEST_ASSERT_EQUAL(0, dev.s.sealData((const uint8_t*)"x", 1, f));   // без сеанса
  handshake(dev, net.base);

  RxData d = sendData(dev, net.base, "event 1");
  TEST_ASSERT_TRUE(d.first);
  ackRoundtrip(dev, net.base, d.sid, 0xA1B2C3D4u);

  // Второй кадр с хвостом нулей (MeshCore дополняет): хвост игнорируется.
  size_t n = dev.s.sealData((const uint8_t*)"event 2", 7, f);
  uint8_t padded[kMaxFrame + 16];
  memset(padded, 0, sizeof(padded));
  memcpy(padded, f, n);
  BaseOut r = baseRx(net.base, padded, n + 16);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Data);
  TEST_ASSERT_FALSE(r.d.first);
  TEST_ASSERT_EQUAL_UINT32(d.sid, r.d.sid);
  TEST_ASSERT_EQUAL_MEMORY("event 2", r.pt, 7);
  ackRoundtrip(dev, net.base, d.sid, 2);
}

void test_replayed_data_ignored() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  uint8_t f1[kMaxFrame], f2[kMaxFrame];
  size_t n1 = dev.s.sealData((const uint8_t*)"a", 1, f1);
  size_t n2 = dev.s.sealData((const uint8_t*)"b", 1, f2);
  TEST_ASSERT_TRUE(baseRx(net.base, f1, n1).rx == BaseSessions::Rx::Data);
  TEST_ASSERT_TRUE(baseRx(net.base, f1, n1).rx == BaseSessions::Rx::Ignored);
  TEST_ASSERT_TRUE(baseRx(net.base, f2, n2).rx == BaseSessions::Rx::Data);
  TEST_ASSERT_TRUE(baseRx(net.base, f1, n1).rx == BaseSessions::Rx::Ignored);   // старый ctr
}

void test_replayed_ack_ignored() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  RxData d = sendData(dev, net.base, "a");
  uint8_t a1[kMaxFrame], a2[kMaxFrame];
  size_t n1 = net.base.sealAck(d.sid, 1, a1);
  size_t n2 = net.base.sealAck(d.sid, 2, a2);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(a1, n1, &ev) == ObjectSession::Rx::Ack);
  ev = 77;
  TEST_ASSERT_TRUE(dev.s.onFrame(a1, n1, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_EQUAL_UINT32(77, ev);                       // не тронут
  TEST_ASSERT_TRUE(dev.s.onFrame(a2, n2, &ev) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(2, ev);
  TEST_ASSERT_TRUE(dev.s.onFrame(a1, n1, &ev) == ObjectSession::Rx::Ignored);
}

void test_tampered_header_or_body_ignored() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  uint8_t f[kMaxFrame], t[kMaxFrame];
  size_t n = dev.s.sealData((const uint8_t*)"tamper me", 9, f);
  for (size_t i = 0; i < n; i++) {
    for (int bit = 0; bit < 8; bit++) {
      memcpy(t, f, n);
      t[i] ^= (uint8_t)(1u << bit);
      BaseOut r = baseRx(net.base, t, n);
      if (i >= 3 && i < 6) {
        // Изменённые sid[1..3] при своём base_id (sid[0]) неизвестны: NOSESS, данные не приняты.
        TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
        TEST_ASSERT_EQUAL_HEX8(kNoSess, r.out[0]);
      } else {
        // i == 2 меняет base_id (sid[0]) — чужая база, молча игнорируется без NOSESS;
        // остальной заголовок/тело — битая метка или формат.
        TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Ignored);
      }
    }
  }
  BaseOut r = baseRx(net.base, f, n);                     // подлинный кадр принят
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Data);

  // То же для ACK на стороне прибора.
  uint8_t a[kMaxFrame];
  size_t an = net.base.sealAck(r.d.sid, 5, a);
  for (size_t i = 0; i < an; i++) {
    for (int bit = 0; bit < 8; bit++) {
      memcpy(t, a, an);
      t[i] ^= (uint8_t)(1u << bit);
      uint32_t ev = 0;
      TEST_ASSERT_TRUE(dev.s.onFrame(t, an, &ev) == ObjectSession::Rx::Ignored);
    }
  }
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(a, an, &ev) == ObjectSession::Rx::Ack);
  TEST_ASSERT_EQUAL_UINT32(5, ev);
}

void test_replayed_hs1_does_not_kill_live_session() {
  Net net;
  Dev dev(net, 1);
  uint8_t hs1[kMaxFrame];
  size_t hn = dev.s.startHandshake(hs1);
  BaseOut r = baseRx(net.base, hs1, hn);
  uint8_t hs2[kMaxFrame];
  memcpy(hs2, r.out, r.out_len);
  size_t hs2n = r.out_len;
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(hs2, hs2n, &ev) == ObjectSession::Rx::HandshakeDone);
  RxData d = sendData(dev, net.base, "live");
  TEST_ASSERT_TRUE(d.first);

  // Злоумышленник повторяет старый HS1: базовый отвечает, создаётся лишь ожидающий сеанс.
  BaseOut rr = baseRx(net.base, hs1, hn);
  TEST_ASSERT_TRUE(rr.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kHs2, rr.out[0]);
  // Прибор не ждёт знакомства: и новый, и старый HS2 игнорируются.
  TEST_ASSERT_TRUE(dev.s.onFrame(rr.out, rr.out_len, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_TRUE(dev.s.onFrame(hs2, hs2n, &ev) == ObjectSession::Rx::Ignored);

  RxData d2 = sendData(dev, net.base, "still live");
  TEST_ASSERT_FALSE(d2.first);
  TEST_ASSERT_EQUAL_UINT32(d.sid, d2.sid);
  ackRoundtrip(dev, net.base, d.sid, 9);
}

void test_unknown_sid_gets_nosess() {
  Net net;
  // Кадр DATA правильной длины с выдуманным sid, принадлежащим этой базе (sid[0] == base_id == 1).
  uint8_t f[2 + 8 + 4 + 16] = {kData, 8 + 4 + 16, 0x01, 0xAD, 0xBE, 0xEF, 1, 0, 0, 0};
  BaseOut r = baseRx(net.base, f, sizeof(f));
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL(2 + kNoSessBody, r.out_len);
  const uint8_t expect[6] = {kNoSess, 4, 0x01, 0xAD, 0xBE, 0xEF};
  TEST_ASSERT_EQUAL_MEMORY(expect, r.out, 6);
  uint8_t ack[kMaxFrame];
  TEST_ASSERT_EQUAL(0, net.base.sealAck(0xEFBEAD01u, 1, ack));

  // Кадр DATA с чужим base_id (sid[0] != 1) игнорируется без NOSESS.
  uint8_t foreign[2 + 8 + 4 + 16] = {kData, 8 + 4 + 16, 0x05, 0xAD, 0xBE, 0xEF, 1, 0, 0, 0};
  BaseOut rf = baseRx(net.base, foreign, sizeof(foreign));
  TEST_ASSERT_TRUE(rf.rx == BaseSessions::Rx::Ignored);

  // Прибор без сеанса игнорирует NOSESS; с сеансом — только NOSESS со своим sid.
  Dev dev(net, 1);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(r.out, r.out_len, &ev) == ObjectSession::Rx::Ignored);
  handshake(dev, net.base);
  TEST_ASSERT_TRUE(dev.s.onFrame(r.out, r.out_len, &ev) == ObjectSession::Rx::Ignored);
}

void test_base_restart_requires_new_handshake() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  sendData(dev, net.base, "before restart");

  FakeRng rng2(300);
  BaseSessions restarted(net.base_kp, rng2);
  uint8_t f[kMaxFrame];
  size_t n = dev.s.sealData((const uint8_t*)"after", 5, f);
  BaseOut r = baseRx(restarted, f, n);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kNoSess, r.out[0]);
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(r.out, r.out_len, &ev) == ObjectSession::Rx::NoSession);
  TEST_ASSERT_TRUE(dev.s.ready());                        // решение — за вызывающим

  handshake(dev, restarted);
  RxData d = sendData(dev, restarted, "after");
  TEST_ASSERT_TRUE(d.first);
}

void test_pending_sessions_evicted_before_live() {
  Net net;                                                 // ключи сети; net.base не используется
  FakeRng base_rng(201);
  BaseSessions base(net.base_kp, base_rng, 2);
  Dev a(net, 1), b(net, 2), c(net, 3), d(net, 4);

  handshake(a, base);
  RxData da = sendData(a, base, "a1");                    // A рабочий
  handshake(b, base);                                      // B ожидает
  handshake(c, base);                                      // C вытесняет ожидающий B
  sendData(a, base, "a2");                                 // A жив

  uint8_t f[kMaxFrame];
  size_t n = b.s.sealData((const uint8_t*)"b1", 2, f);
  BaseOut r = baseRx(base, f, n);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kNoSess, r.out[0]);

  RxData dc = sendData(c, base, "c1");                    // C рабочий; A — самый давний
  TEST_ASSERT_TRUE(dc.first);
  handshake(d, base);                                      // ожидающих нет: вытесняется A
  n = a.s.sealData((const uint8_t*)"a3", 2, f);
  r = baseRx(base, f, n);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Reply);
  TEST_ASSERT_EQUAL_HEX8(kNoSess, r.out[0]);
  TEST_ASSERT_EQUAL(0, base.sealAck(da.sid, 1, f));
  sendData(c, base, "c2");
  TEST_ASSERT_TRUE(sendData(d, base, "d1").first);
}

void test_ctr_exhaustion() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  dev.s.debugSetCtr(0xFFFFFFFEu);
  TEST_ASSERT_FALSE(dev.s.exhausted());
  uint8_t f[kMaxFrame];
  size_t n = dev.s.sealData((const uint8_t*)"last", 4, f);
  TEST_ASSERT_EQUAL(2 + 8 + 4 + 16, n);
  TEST_ASSERT_EQUAL_UINT32(0xFFFFFFFEu, getU32(f + 6));
  TEST_ASSERT_TRUE(baseRx(net.base, f, n).rx == BaseSessions::Rx::Data);
  TEST_ASSERT_TRUE(dev.s.exhausted());
  TEST_ASSERT_EQUAL(0, dev.s.sealData((const uint8_t*)"more", 4, f));

  // Новое знакомство сбрасывает счётчик.
  handshake(dev, net.base);
  TEST_ASSERT_FALSE(dev.s.exhausted());
  TEST_ASSERT_TRUE(sendData(dev, net.base, "fresh").first);
}

// Мусорный кадр: тип чаще всего из нашего диапазона, длина тела иногда «правильная».
static size_t garbage(FakeRng& rng, uint8_t* f) {
  static const uint8_t kBodies[] = {kHs1Body, kHs2Body, kAckBody, kNoSessBody, 24, 100, 163};
  uint8_t r[3];
  rng.fill(r, 3);
  size_t n = (size_t)(((unsigned)r[0] | ((unsigned)r[1] << 8)) % (kMaxFrame + 1));
  rng.fill(f, n);
  if (n >= 1 && (r[2] & 1)) f[0] = (uint8_t)(0x11 + (r[2] >> 1) % 5);
  if (n >= 2 && (r[2] & 2)) f[1] = kBodies[(r[2] >> 2) % sizeof(kBodies)];
  if (n >= 2 && f[0] == kData && f[1] + 2u <= n && (r[2] & 0x20)) f[1] = (uint8_t)(n - 2);
  return n;
}

void test_garbage_frames_never_crash() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  RxData d = sendData(dev, net.base, "before");
  uint8_t live_sid[4];
  putU32(live_sid, d.sid);

  FakeRng g(4242);
  uint8_t f[kMaxFrame];
  int nosess_replies = 0, nosess_seen = 0;   // мусор действительно доходит до разбора
  for (int i = 0; i < 10000; i++) {
    size_t n = garbage(g, f);
    if ((i & 3) == 0 && n >= 6) memcpy(f + 2, live_sid, 4);   // бить в рабочий сеанс
    BaseOut r = baseRx(net.base, f, n);
    if (r.rx == BaseSessions::Rx::Reply) {
      TEST_ASSERT_EQUAL(2 + kNoSessBody, r.out_len);
      TEST_ASSERT_EQUAL_HEX8(kNoSess, r.out[0]);
      nosess_replies++;
    } else {
      TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Ignored);
    }
    uint32_t ev = 12345;
    ObjectSession::Rx orx = dev.s.onFrame(f, n, &ev);
    if (orx == ObjectSession::Rx::NoSession) {
      TEST_ASSERT_EQUAL_MEMORY(live_sid, f + 2, 4);       // только NOSESS со своим sid
      nosess_seen++;
    } else {
      TEST_ASSERT_TRUE(orx == ObjectSession::Rx::Ignored);
    }
    TEST_ASSERT_EQUAL_UINT32(12345, ev);
  }
  TEST_ASSERT_TRUE(nosess_replies > 0);
  TEST_ASSERT_TRUE(nosess_seen > 0);
  TEST_ASSERT_TRUE(dev.s.ready());
  RxData d2 = sendData(dev, net.base, "after");
  TEST_ASSERT_FALSE(d2.first);
  TEST_ASSERT_EQUAL_UINT32(d.sid, d2.sid);
  ackRoundtrip(dev, net.base, d.sid, 3);
}

void test_oversize_plaintext_rejected() {
  Net net;
  Dev dev(net, 1);
  handshake(dev, net.base);
  uint8_t pt[kMaxPlain + 1], f[kMaxFrame];
  memset(pt, 0x5A, sizeof(pt));
  TEST_ASSERT_EQUAL(0, dev.s.sealData(pt, kMaxPlain + 1, f));
  size_t n = dev.s.sealData(pt, kMaxPlain, f);
  TEST_ASSERT_EQUAL(kMaxFrame, n);
  BaseOut r = baseRx(net.base, f, n);
  TEST_ASSERT_TRUE(r.rx == BaseSessions::Rx::Data);
  TEST_ASSERT_EQUAL(kMaxPlain, r.d.pt_len);
  TEST_ASSERT_EQUAL_MEMORY(pt, r.pt, kMaxPlain);
}

void test_multi_base_id_isolation_and_failover() {
  Net net;
  FakeRng r1(701), r2(702), r3(703);
  BaseSessions base1(net.base_kp, r1, BaseSessions::kMaxSessions, 1);
  BaseSessions base2(net.base_kp, r2, BaseSessions::kMaxSessions, 2);
  Dev dev(net, 1);

  // Прибор знакомится с обеими базами (широковещательный HS1), но принимает HS2 от base1 первым.
  uint8_t hs1[kMaxFrame];
  size_t n = dev.s.startHandshake(hs1);
  BaseOut h1 = baseRx(base1, hs1, n);
  BaseOut h2 = baseRx(base2, hs1, n);
  TEST_ASSERT_TRUE(h1.rx == BaseSessions::Rx::Reply && h1.out[0] == kHs2);
  TEST_ASSERT_TRUE(h2.rx == BaseSessions::Rx::Reply && h2.out[0] == kHs2);

  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.s.onFrame(h1.out, h1.out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  TEST_ASSERT_TRUE(dev.s.onFrame(h2.out, h2.out_len, &ev) == ObjectSession::Rx::Ignored);

  // DATA уходит в эфир: base1 принимает (sid[0]==1), base2 игнорирует без NOSESS.
  uint8_t df[kMaxFrame];
  size_t dn = dev.s.sealData((const uint8_t*)"ping", 4, df);
  TEST_ASSERT_EQUAL_UINT8(1, df[2]);
  BaseOut d1 = baseRx(base1, df, dn);
  BaseOut d2 = baseRx(base2, df, dn);
  TEST_ASSERT_TRUE(d1.rx == BaseSessions::Rx::Data && d1.d.first);
  TEST_ASSERT_EQUAL_UINT8(1, (uint8_t)(d1.d.sid & 0xFF));
  TEST_ASSERT_TRUE(d2.rx == BaseSessions::Rx::Ignored);
  ackRoundtrip(dev, base1, d1.d.sid, 1);

  // Перезапуск base1 с тем же base_id=1 даёт NOSESS; base2 по-прежнему молчит.
  BaseSessions base1_restarted(net.base_kp, r3, BaseSessions::kMaxSessions, 1);
  dn = dev.s.sealData((const uint8_t*)"ping2", 5, df);
  BaseOut dr1 = baseRx(base1_restarted, df, dn);
  BaseOut dr2 = baseRx(base2, df, dn);
  TEST_ASSERT_TRUE(dr1.rx == BaseSessions::Rx::Reply && dr1.out[0] == kNoSess);
  TEST_ASSERT_TRUE(dr2.rx == BaseSessions::Rx::Ignored);
}

void test_base_id_boundaries_0_and_255() {
  Net net;
  FakeRng r0(801), r255(802), rr255(803);
  BaseSessions b0(net.base_kp, r0, BaseSessions::kMaxSessions, 0);
  BaseSessions b255(net.base_kp, r255, BaseSessions::kMaxSessions, 255);
  Dev d0(net, 10), d255(net, 11);

  handshake(d0, b0);
  handshake(d255, b255);

  uint8_t f0[kMaxFrame], f255[kMaxFrame];
  size_t n0 = d0.s.sealData((const uint8_t*)"z", 1, f0);
  size_t n255 = d255.s.sealData((const uint8_t*)"m", 1, f255);
  TEST_ASSERT_EQUAL_UINT8(0, f0[2]);
  TEST_ASSERT_EQUAL_UINT8(255, f255[2]);

  // Перекрёстная изоляция: b0 игнорирует 255, b255 игнорирует 0.
  TEST_ASSERT_TRUE(baseRx(b0, f255, n255).rx == BaseSessions::Rx::Ignored);
  TEST_ASSERT_TRUE(baseRx(b255, f0, n0).rx == BaseSessions::Rx::Ignored);

  // Свои базы принимают данные.
  BaseOut o0 = baseRx(b0, f0, n0);
  BaseOut o255 = baseRx(b255, f255, n255);
  TEST_ASSERT_TRUE(o0.rx == BaseSessions::Rx::Data && o0.d.first);
  TEST_ASSERT_TRUE(o255.rx == BaseSessions::Rx::Data && o255.d.first);
  TEST_ASSERT_EQUAL_UINT8(0, (uint8_t)(o0.d.sid & 0xFF));
  TEST_ASSERT_EQUAL_UINT8(255, (uint8_t)(o255.d.sid & 0xFF));

  // Перезапущенная база с ID=255 шлёт NOSESS на f255, но игнорирует f0.
  BaseSessions b255_re(net.base_kp, rr255, BaseSessions::kMaxSessions, 255);
  n0 = d0.s.sealData((const uint8_t*)"z2", 2, f0);
  n255 = d255.s.sealData((const uint8_t*)"m2", 2, f255);
  TEST_ASSERT_TRUE(baseRx(b255_re, f0, n0).rx == BaseSessions::Rx::Ignored);
  BaseOut nr = baseRx(b255_re, f255, n255);
  TEST_ASSERT_TRUE(nr.rx == BaseSessions::Rx::Reply && nr.out[0] == kNoSess);
  TEST_ASSERT_EQUAL_UINT8(255, nr.out[2]);
}

void test_target_base_id_filters_hs2() {
  Net net;
  FakeRng r1(901), r2(902), rd(903);
  BaseSessions base1(net.base_kp, r1, BaseSessions::kMaxSessions, 1);
  BaseSessions base2(net.base_kp, r2, BaseSessions::kMaxSessions, 2);

  uint8_t dpriv[32];
  rd.fill(dpriv, 32);
  KeyPair dkp;
  keypairFromPriv(dpriv, &dkp);
  ObjectSession dev(dkp, net.base_kp.pub, rd, 2);   // привязан строго к base_id=2

  uint8_t hs1[kMaxFrame];
  size_t n = dev.startHandshake(hs1);
  TEST_ASSERT_TRUE(n > 0 && dev.handshaking());

  BaseOut h1 = baseRx(base1, hs1, n);
  BaseOut h2 = baseRx(base2, hs1, n);
  TEST_ASSERT_TRUE(h1.rx == BaseSessions::Rx::Reply && h1.out[0] == kHs2);
  TEST_ASSERT_TRUE(h2.rx == BaseSessions::Rx::Reply && h2.out[0] == kHs2);

  // Сначала приходит HS2 от чужой базы (base_id=1): игнорируется, но рукопожатие НЕ рвётся!
  uint32_t ev = 0;
  TEST_ASSERT_TRUE(dev.onFrame(h1.out, h1.out_len, &ev) == ObjectSession::Rx::Ignored);
  TEST_ASSERT_FALSE(dev.ready());
  TEST_ASSERT_TRUE(dev.handshaking());

  // Затем приходит HS2 от целевой базы (base_id=2): рукопожатие завершается успешно.
  TEST_ASSERT_TRUE(dev.onFrame(h2.out, h2.out_len, &ev) == ObjectSession::Rx::HandshakeDone);
  TEST_ASSERT_TRUE(dev.ready());
  TEST_ASSERT_FALSE(dev.handshaking());

  uint8_t df[kMaxFrame];
  size_t dn = dev.sealData((const uint8_t*)"only2", 5, df);
  TEST_ASSERT_EQUAL_UINT8(2, df[2]);
  TEST_ASSERT_TRUE(baseRx(base1, df, dn).rx == BaseSessions::Rx::Ignored);
  BaseOut d2 = baseRx(base2, df, dn);
  TEST_ASSERT_TRUE(d2.rx == BaseSessions::Rx::Data && d2.d.first);
  TEST_ASSERT_EQUAL_UINT8(2, (uint8_t)(d2.d.sid & 0xFF));
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_handshake_then_data_then_ack);
  RUN_TEST(test_replayed_data_ignored);
  RUN_TEST(test_replayed_ack_ignored);
  RUN_TEST(test_tampered_header_or_body_ignored);
  RUN_TEST(test_replayed_hs1_does_not_kill_live_session);
  RUN_TEST(test_unknown_sid_gets_nosess);
  RUN_TEST(test_base_restart_requires_new_handshake);
  RUN_TEST(test_pending_sessions_evicted_before_live);
  RUN_TEST(test_ctr_exhaustion);
  RUN_TEST(test_garbage_frames_never_crash);
  RUN_TEST(test_oversize_plaintext_rejected);
  RUN_TEST(test_multi_base_id_isolation_and_failover);
  RUN_TEST(test_base_id_boundaries_0_and_255);
  RUN_TEST(test_target_base_id_filters_hs2);
  return UNITY_END();
}
