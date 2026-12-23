#include "session.h"

#include <monocypher.h>
#include <string.h>

namespace sm {

namespace {
constexpr size_t kMsg1Len = 96;
constexpr size_t kMsg2Len = 52;              // 48 + 4 байта зашифрованного sid
constexpr uint32_t kCtrStop = 0xFFFFFFFFu;   // не отправляется никогда
constexpr int kSidTries = 8;                 // попыток выбрать незанятый sid

void buildHsPrologue(const uint8_t hs_id[4], uint8_t out[kPrologueLen + 4]) {
  memcpy(out, kPrologue, kPrologueLen);
  memcpy(out + kPrologueLen, hs_id, 4);
}
}  // namespace

// ---------------- ObjectSession ----------------

ObjectSession::ObjectSession(const KeyPair& dev, const uint8_t base_pub[32], Rng& rng,
                             int16_t target_base_id)
    : dev_(dev),
      rng_(rng),
      target_base_id_(target_base_id),
      hs_next_(0),
      hs_active_(false),
      ready_(false),
      ctr_(1),
      last_actr_(0) {
  memcpy(base_pub_, base_pub, 32);
  for (size_t i = 0; i < kPendingHs; i++) {
    hs_[i].active = false;
    memset(hs_[i].id, 0, sizeof(hs_[i].id));
  }
  memset(sid_, 0, sizeof(sid_));
  memset(&keys_, 0, sizeof(keys_));
}

ObjectSession::~ObjectSession() {
  for (size_t i = 0; i < kPendingHs; i++) hs_[i].hs.wipe();
  crypto_wipe(&dev_, sizeof(dev_));
  crypto_wipe(&keys_, sizeof(keys_));
}

size_t ObjectSession::startHandshake(uint8_t* out) {
  uint8_t e_priv[32];
  uint8_t empty = 0;
  uint8_t prologue[kPrologueLen + 4];
  PendingHs& slot = hs_[hs_next_];
  slot.active = false;
  slot.hs.wipe();
  rng_.fill(e_priv, 32);
  rng_.fill(slot.id, 4);
  buildHsPrologue(slot.id, prologue);
  slot.hs.initInitiator(dev_, base_pub_, e_priv, prologue, sizeof(prologue));
  crypto_wipe(e_priv, sizeof(e_priv));
  if (slot.hs.writeMsg1(&empty, 0, out + kHdrLen + 4) != kMsg1Len) {
    // base_pub — точка малого порядка; проверяем, остались ли живые слоты.
    hs_active_ = false;
    for (size_t i = 0; i < kPendingHs; i++) {
      if (hs_[i].active) { hs_active_ = true; break; }
    }
    return 0;
  }
  out[0] = kHs1;
  out[1] = (uint8_t)kHs1Body;
  memcpy(out + kHdrLen, slot.id, 4);
  slot.active = true;
  hs_next_ = (hs_next_ + 1u) % kPendingHs;
  hs_active_ = true;
  return kHdrLen + kHs1Body;
}

ObjectSession::Rx ObjectSession::onFrame(const uint8_t* f, size_t n, uint32_t* acked_evno) {
  Frame fr;
  if (!parseFrame(f, n, &fr)) return Rx::Ignored;

  if (fr.type == kHs2) {
    hs2_rx_count_++;
    if (!hs_active_) {
      hs2_id_miss_count_++;
      return Rx::Ignored;
    }
    int match = -1;
    for (size_t i = 0; i < kPendingHs; i++) {
      if (hs_[i].active && memcmp(fr.body, hs_[i].id, 4) == 0) {
        match = (int)i;
        break;
      }
    }
    if (match < 0) {
      hs2_id_miss_count_++;
      return Rx::Ignored;
    }
    // Копируем состояние рукопожатия: если HS2 от чужой базовой (sid[0] != target_base_id_)
    // или поддельный, исходный слот остаётся нетронутым и дождётся настоящего HS2.
    NoiseIK trial;
    trial.copyFrom(hs_[match].hs);
    uint8_t new_sid[4];
    size_t plen = 0;
    if (!trial.readMsg2(fr.body + 4, kMsg2Len, new_sid, &plen) || plen != 4) {
      hs2_crypt_fail_count_++;
      return Rx::Ignored;
    }
    if (target_base_id_ >= 0 && new_sid[0] != (uint8_t)target_base_id_) {
      wrong_base_count_++;
      last_wrong_base_id_ = new_sid[0];
      return Rx::Ignored;
    }
    hs_active_ = false;
    for (size_t i = 0; i < kPendingHs; i++) {
      hs_[i].active = false;
      hs_[i].hs.wipe();
    }
    crypto_wipe(&keys_, sizeof(keys_));
    trial.split(&keys_);
    memcpy(sid_, new_sid, 4);
    ctr_ = 1;
    last_actr_ = 0;
    ready_ = true;
    hs2_ok_count_++;
    return Rx::HandshakeDone;
  }

  if (!ready_ || memcmp(fr.body, sid_, 4) != 0) return Rx::Ignored;

  if (fr.type == kNoSess) {
    nosess_count_++;
    return Rx::NoSession;
  }

  if (fr.type == kAck) {
    uint32_t actr = getU32(fr.body + 4);
    if (actr <= last_actr_) return Rx::Ignored;
    uint8_t pt[kMaxPlain];
    size_t pt_len = 0;
    if (!openCounted(f, fr, keys_.r2i, pt, &pt_len)) return Rx::Ignored;
    last_actr_ = actr;
    ack_ok_count_++;
    if (acked_evno) *acked_evno = getU32(pt);   // pt_len == 4 по длине тела ACK
    return Rx::Ack;
  }
  return Rx::Ignored;   // HS1, DATA
}

size_t ObjectSession::sealData(const uint8_t* pt, size_t n, uint8_t* out) {
  if (!ready_ || n > kMaxPlain || exhausted()) return 0;
  size_t len = sealCounted(kData, keys_.i2r, sid_, ctr_, pt, n, out);
  ctr_++;
  return len;
}

// ---------------- BaseSessions ----------------

BaseSessions::BaseSessions(const KeyPair& base, Rng& rng, size_t capacity, uint8_t base_id)
    : base_(base), rng_(rng), cap_(capacity), base_id_(base_id), clock_(0) {
  if (cap_ < 1) cap_ = 1;
  if (cap_ > kMaxSessions) cap_ = kMaxSessions;
  for (size_t i = 0; i < kMaxSessions; i++) freeSlot(i);
}

BaseSessions::~BaseSessions() {
  crypto_wipe(&base_, sizeof(base_));
  crypto_wipe(slots_, sizeof(slots_));
}

void BaseSessions::freeSlot(size_t i) {
  crypto_wipe(&slots_[i], sizeof(Slot));
  slots_[i].used = false;
  slots_[i].live = false;
}

int BaseSessions::find(const uint8_t sid[4]) const {
  for (size_t i = 0; i < cap_; i++) {
    if (slots_[i].used && memcmp(slots_[i].sid, sid, 4) == 0) return (int)i;
  }
  return -1;
}

size_t BaseSessions::pickSlot() {
  // Свободный; иначе самый старый ожидающий; иначе самый давний рабочий.
  size_t best = cap_;
  for (size_t i = 0; i < cap_; i++) {
    if (!slots_[i].used) return i;
    if (best == cap_) {
      best = i;
      continue;
    }
    const Slot& s = slots_[i];
    const Slot& b = slots_[best];
    if ((!s.live && b.live) || (s.live == b.live && s.stamp < b.stamp)) best = i;
  }
  freeSlot(best);
  return best;
}

BaseSessions::Rx BaseSessions::onFrame(const uint8_t* f, size_t n, uint8_t* out,
                                       size_t* out_len, uint8_t* pt, RxData* d,
                                       uint8_t* hs1_pub) {
  Frame fr;
  if (!parseFrame(f, n, &fr)) return Rx::Ignored;
  if (fr.type == kHs1) return onHs1(fr, out, out_len, hs1_pub);
  if (fr.type == kData) return onData(f, fr, out, out_len, pt, d);
  return Rx::Ignored;   // HS2, ACK, NOSESS
}

BaseSessions::Rx BaseSessions::onHs1(const Frame& fr, uint8_t* out, size_t* out_len,
                                     uint8_t* hs1_pub) {
  uint8_t e_priv[32];
  uint8_t prologue[kPrologueLen + 4];
  rng_.fill(e_priv, 32);
  buildHsPrologue(fr.body, prologue);
  NoiseIK hs;   // деструктор стирает секреты
  hs.initResponder(base_, e_priv, prologue, sizeof(prologue));
  crypto_wipe(e_priv, sizeof(e_priv));

  uint8_t dev_pub[32];
  uint8_t empty = 0;
  size_t plen = 0;
  if (!hs.readMsg1(fr.body + 4, kMsg1Len, dev_pub, &empty, &plen)) return Rx::Ignored;

  uint8_t sid[4];
  int tries = 0;
  do {
    if (tries++ == kSidTries) return Rx::Ignored;   // неисправный генератор
    rng_.fill(sid + 1, 3);
    sid[0] = base_id_;
  } while (find(sid) >= 0);

  if (hs.writeMsg2(sid, 4, out + kHdrLen + 4) != kMsg2Len) return Rx::Ignored;
  size_t i = pickSlot();
  Slot& s = slots_[i];
  hs.split(&s.keys);
  s.used = true;
  s.live = false;
  memcpy(s.sid, sid, 4);
  memcpy(s.dev_pub, dev_pub, 32);
  s.last_ctr = 0;
  s.actr = 1;
  s.stamp = ++clock_;

  out[0] = kHs2;
  out[1] = (uint8_t)kHs2Body;
  memcpy(out + kHdrLen, fr.body, 4);   // hs_id
  *out_len = kHdrLen + kHs2Body;
  if (hs1_pub != nullptr) memcpy(hs1_pub, dev_pub, 32);
  return Rx::Reply;
}

BaseSessions::Rx BaseSessions::onData(const uint8_t* f, const Frame& fr, uint8_t* out,
                                      size_t* out_len, uint8_t* pt, RxData* d) {
  // Кадр DATA принадлежит другой базовой станции в той же сети — игнорируем без NOSESS.
  if (fr.body[0] != base_id_) return Rx::Ignored;
  int idx = find(fr.body);
  if (idx < 0) {
    *out_len = buildNoSess(fr.body, out);
    return Rx::Reply;
  }
  Slot& s = slots_[idx];
  uint32_t ctr = getU32(fr.body + 4);
  if (ctr <= s.last_ctr) return Rx::Ignored;
  size_t pt_len = 0;
  if (!openCounted(f, fr, s.keys.i2r, pt, &pt_len)) return Rx::Ignored;
  s.last_ctr = ctr;
  s.stamp = ++clock_;
  bool first = !s.live;
  if (first) {
    s.live = true;
    // Только теперь прежний рабочий сеанс того же прибора удаляется.
    for (size_t i = 0; i < cap_; i++) {
      if (i != (size_t)idx && slots_[i].used && slots_[i].live &&
          memcmp(slots_[i].dev_pub, s.dev_pub, 32) == 0) {
        freeSlot(i);
      }
    }
  }
  memcpy(d->dev_pub, s.dev_pub, 32);
  d->sid = getU32(s.sid);
  d->first = first;
  d->pt_len = pt_len;
  return Rx::Data;
}

size_t BaseSessions::sealAck(uint32_t sid, uint32_t evno, uint8_t* out) {
  uint8_t sid_b[4];
  putU32(sid_b, sid);
  int idx = find(sid_b);
  if (idx < 0 || !slots_[idx].live || slots_[idx].actr == kCtrStop) return 0;
  Slot& s = slots_[idx];
  uint8_t ev[4];
  putU32(ev, evno);
  size_t len = sealCounted(kAck, s.keys.r2i, s.sid, s.actr, ev, 4, out);
  s.actr++;
  return len;
}

#ifdef UNIT_TEST
void BaseSessions::debugSetActr(uint32_t sid, uint32_t v) {
  uint8_t sid_b[4];
  putU32(sid_b, sid);
  int idx = find(sid_b);
  if (idx >= 0) slots_[idx].actr = v;
}
#endif

}  // namespace sm
