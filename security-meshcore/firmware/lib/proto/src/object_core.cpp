// Логика объектового прибора (правила расписания — object_core.h).
#include "object_core.h"

#include "frames.h"

namespace sm {

static_assert(REPORT_MAX_BYTES <= kMaxPlain, "полный отчёт помещается в кадр DATA");

namespace {
constexpr uint32_t kFastJitterMs = 2000;
constexpr uint32_t kSlowJitterMs = 10000;
constexpr uint32_t kNoSessGapMs = 60000;   // NOSESS запускает знакомство не чаще
constexpr uint32_t kBattHystMv = 200;
constexpr uint16_t kCodeBattLow = 302;
constexpr uint16_t kCodeRestart = 305;
constexpr uint16_t kCodeButton = 601;
constexpr uint16_t kCodeTest = 602;

uint32_t clampFastMs(uint32_t ms) {
  if (ms < ObjectCore::kFastMs) return ObjectCore::kFastMs;
  if (ms > ObjectCore::kSlowMs) return ObjectCore::kSlowMs;
  return ms;
}

// Событие, которое отчёт может нести (поля в пределах decodeReport).
bool encodable(const Event& e) {
  uint8_t b[REPORT_MAX_BYTES];
  return encodeReport(1, 0, 1, &e, 1, b) != 0;
}
}  // namespace

bool validObjectCfg(const ObjectCfg& c) {
  if (c.object < 1 || c.object > 9999) return false;
  if (c.test_period_min < 1 || c.test_period_min > 1440) return false;
  if (c.fast_retries < 1 || c.fast_retries > 8) return false;
  for (size_t i = 0; i < INPUT_COUNT; i++)
    if (!validInputCfg((uint8_t)i, c.in[i])) return false;
  // Не больше одного входа ArmKey на раздел: иначе взятие зависит от того, какой изменился последним.
  for (size_t i = 0; i < INPUT_COUNT; i++)
    for (size_t j = i + 1; j < INPUT_COUNT; j++)
      if (c.in[i].purpose == Purpose::ArmKey && c.in[j].purpose == Purpose::ArmKey &&
          c.in[i].part == c.in[j].part)
        return false;
  return true;
}

ObjectCore::ObjectCore(const ObjectCfg& cfg, const KeyPair& dev, const uint8_t base_pub[32],
                       Radio& radio, Rng& rng, KvStore& kv, uint32_t fast_ms)
    : cfg_(cfg),
      radio_(radio),
      rng_(rng),
      fast_ms_(clampFastMs(fast_ms)),
      sess_(dev, base_pub, rng, cfg.base_id),
      q_(kv, rng),
      in_(cfg.in, *this) {}

void ObjectCore::begin(uint32_t now_ms, bool queue_restart) {
  now_ = now_ms;
  begun_ = true;
  test_from_ = now_ms;
  if (queue_restart) emit(QUAL_EVENT, kCodeRestart, 0, 0);
  // Очередь, восстановленная из flash, уходит и при отказе записи E305 (и без него).
  if (q_.size() > 0 && !pending_) arm(now_ms, 0);
  service(now_ms);
}

void ObjectCore::onSample(uint8_t idx, uint16_t mv, uint32_t now_ms) {
  now_ = now_ms;
  in_.sample(idx, mv, now_ms);
  service(now_ms);
}

void ObjectCore::onBattery(uint16_t mv, uint32_t now_ms) {
  now_ = now_ms;
  batt_mv_ = mv;
  if (cfg_.batt_low_mv != 0) {
    if (!batt_low_ && mv < cfg_.batt_low_mv) {
      if (emitChecked(QUAL_EVENT, kCodeBattLow, 0, 0) ||
          q_.latestMatches(QUAL_EVENT, kCodeBattLow, 0, 0))
        batt_low_ = true;
    } else if (batt_low_ && (uint32_t)mv > (uint32_t)cfg_.batt_low_mv + kBattHystMv) {
      if (emitChecked(QUAL_RESTORE, kCodeBattLow, 0, 0) ||
          q_.latestMatches(QUAL_RESTORE, kCodeBattLow, 0, 0))
        batt_low_ = false;
    }
  }
  service(now_ms);
}

void ObjectCore::onButton(uint32_t now_ms) { (void)triggerManualTest(now_ms); }

uint32_t ObjectCore::triggerManualTest(uint32_t now_ms) {
  now_ = now_ms;
  uint32_t evno = 0;
  if (emitChecked(QUAL_EVENT, kCodeButton, 0, 0)) {
    evno = q_.lastEvno();
  } else {
    evno = q_.findLatestEvno(QUAL_EVENT, kCodeButton, 0, 0);
    if (evno != 0) {
      if (!pending_) {
        arm(now_ms, 0);
      } else if (unanswered_ > cfg_.fast_retries) {
        uint32_t wait = 0;
        if (have_tx_) {
          uint32_t since = now_ms - last_tx_ms_;
          if (since < fast_ms_) wait = fast_ms_ - since;
        }
        uint32_t el = now_ms - arm_ms_;
        uint32_t left = el >= wait_ms_ ? 0 : wait_ms_ - el;
        if (wait < left) arm(now_ms, wait);
      }
    }
  }
  service(now_ms);
  return evno;
}

void ObjectCore::onFrame(const uint8_t* f, size_t n, uint32_t now_ms) {
  (void)onFrameResult(f, n, now_ms);
}

ObjectCore::RxKind ObjectCore::onFrameResult(const uint8_t* f, size_t n, uint32_t now_ms) {
  now_ = now_ms;
  uint32_t evno = 0;
  RxKind kind = RxKind::Ignored;
  switch (sess_.onFrame(f, n, &evno)) {
    case ObjectSession::Rx::HandshakeDone:
      kind = RxKind::HandshakeDone;
      // Свежий сеанс открыт: сбрасываем unanswered_, чтобы DATA получил полный цикл быстрых
      // повторов (а не сорвался сразу в HS1 и редкий 60-с интервал после первого потерянного ACK).
      unanswered_ = 0;
      dropBadHead();
      if (q_.size() > 0) {
        sendData(now_ms);   // ответная передача, не попытка
        armNext(now_ms);
      } else {
        pending_ = false;
      }
      break;
    case ObjectSession::Rx::Ack: {
      kind = RxKind::Ack;
      ever_acked_ = true;
      last_ack_ms_ = now_ms;
      if (evno > last_ack_evno_) last_ack_evno_ = evno;
      size_t before = q_.size();
      bool progress;
      if (evno > q_.lastEvno()) {
        progress = q_.resyncAfter(evno);   // нумерация отстала от базового
      } else {
        q_.ackUpTo(evno);
        progress = q_.size() < before;
      }
      if (!progress && before > 0) break;   // повтор старого ACK: только время связи
      last_retries_ = unanswered_ > 0 ? (uint8_t)(unanswered_ - 1) : 0;
      unanswered_ = 0;
      dropBadHead();
      if (q_.size() > 0) {
        if (sess_.exhausted())
          sendHs1(now_ms);
        else
          sendData(now_ms);
        armNext(now_ms);    // unanswered == 0 — быстрый интервал
      } else {
        pending_ = false;
      }
      break;
    }
    case ObjectSession::Rx::NoSession:
      kind = RxKind::NoSession;
      if (!have_nosess_ || now_ms - last_nosess_ms_ >= kNoSessGapMs) {
        have_nosess_ = true;
        last_nosess_ms_ = now_ms;
        sendHs1(now_ms);
        if (q_.size() > 0)
          armNext(now_ms);
        else
          pending_ = false;
      }
      break;
    case ObjectSession::Rx::Ignored:
      break;
  }
  service(now_ms);
  return kind;
}

bool ObjectCore::dropQueue() {
  if (!q_.clear()) return false;
  pending_ = false;   // передавать нечего
  return true;
}

void ObjectCore::tick(uint32_t now_ms) {
  now_ = now_ms;
  service(now_ms);
}

ObjectStatus ObjectCore::status() const {
  ObjectStatus s;
  s.link_ready = sess_.ready() && unanswered_ < cfg_.fast_retries;
  s.last_ack_ms = last_ack_ms_;
  s.ever_acked = ever_acked_;
  s.queued = q_.size();
  s.unanswered = unanswered_;
  s.last_retries = last_retries_;
  s.last_ack_evno = last_ack_evno_;
  s.epoch = q_.epoch();
  s.attempts = attempts_;
  return s;
}

ObjectDiag ObjectCore::diag(uint32_t now_ms) const {
  ObjectDiag d;
  d.sess_ready = sess_.ready();
  d.handshaking = sess_.handshaking();
  d.pending = pending_;
  if (pending_) {
    uint32_t el = now_ms - arm_ms_;
    d.next_try_s = el >= wait_ms_ ? 0 : (wait_ms_ - el + 999u) / 1000u;
  }
  d.tx_ok = tx_ok_;
  d.tx_fail = tx_fail_;
  d.hs1_sent = hs1_sent_;
  d.data_sent = data_sent_;
  d.hs2_ok = sess_.hs2OkCount();
  d.hs2_rx = sess_.hs2RxCount();
  d.hs2_id_miss = sess_.hs2IdMissCount();
  d.hs2_crypt_fail = sess_.hs2CryptFailCount();
  d.ack_ok = sess_.ackOkCount();
  d.nosess_rx = sess_.nosessCount();
  d.wrong_base_rx = sess_.wrongBaseCount();
  d.last_wrong_base_id = sess_.lastWrongBaseId();
  d.unanswered = unanswered_;
  d.fast_retries = cfg_.fast_retries;
  d.queued = q_.size();
  return d;
}

Loop ObjectCore::inputState(uint8_t idx) const { return in_.state(idx); }

bool ObjectCore::armed(uint8_t part) const { return in_.armed(part); }

uint32_t ObjectCore::nextWakeMs(uint32_t now_ms) const {
  if (!begun_) return 0;
  uint32_t best = in_.nextDeadlineMs(now_ms);
  if (best == 0) return 0;

  uint32_t period = (uint32_t)cfg_.test_period_min * 60000u;
  if (period != 0) {
    uint32_t el = now_ms - test_from_;
    uint32_t rem = el >= period ? 0 : period - el;
    if (rem < best) best = rem;
    if (best == 0) return 0;
  }

  // После HS1 без сеанса или при идущем знакомстве (напр., на NOSESS при пустой очереди)
  // держим RX открытым fast_ms_.
  if ((!sess_.ready() || sess_.handshaking()) && have_tx_ && (uint32_t)(now_ms - last_tx_ms_) < fast_ms_) return 0;

  if (pending_) {
    uint32_t el = now_ms - arm_ms_;
    if (el >= wait_ms_) return 0;
    // В быстрых повторах радио слушает ответ непрерывно; в редких (базовый недоступен) —
    // держим RX в окне fast_ms_ после передачи, затем можно спать до следующей попытки.
    if (unanswered_ <= cfg_.fast_retries) return 0;
    if (have_tx_ && (uint32_t)(now_ms - last_tx_ms_) < fast_ms_) return 0;
    uint32_t rem = wait_ms_ - el;
    if (rem < best) best = rem;
  }
  return best;
}

// Событие в очередь; негодное или не записанное теряется.
void ObjectCore::emit(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) {
  (void)emitChecked(qual, code, part, zone);
}

bool ObjectCore::emitChecked(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) {
  Event e;
  e.evno = 1; e.qual = qual; e.code = code; e.part = part; e.zone = zone;
  if (!encodable(e)) return false;
  if (q_.push(qual, code, part, zone) == 0) return false;
  if (!pending_) {
    arm(now_, 0);
    return true;
  }
  if (unanswered_ <= cfg_.fast_retries) return true;   // быстрый режим: событие уйдёт с ближайшей попыткой
  // Редкий режим: «сейчас, но не раньше fast_ms_ после прошлой передачи».
  uint32_t wait = 0;
  if (have_tx_) {
    uint32_t since = now_ - last_tx_ms_;
    if (since < fast_ms_) wait = fast_ms_ - since;
  }
  uint32_t el = now_ - arm_ms_;
  uint32_t left = el >= wait_ms_ ? 0 : wait_ms_ - el;
  if (wait < left) arm(now_, wait);
  return true;
}

void ObjectCore::service(uint32_t now) {
  if (have_nosess_ && (uint32_t)(now - last_nosess_ms_) >= kNoSessGapMs) have_nosess_ = false;
  in_.tick(now);
  uint32_t period = (uint32_t)cfg_.test_period_min * 60000u;
  if (begun_ && period != 0) {
    uint32_t el = now - test_from_;
    if (el >= period) {
      test_from_ += period * (el / period);   // пропущенные периоды не копятся
      emit(QUAL_EVENT, kCodeTest, 0, 0);
    }
  }
  if (pending_ && now - arm_ms_ >= wait_ms_) attempt(now);
}

void ObjectCore::attempt(uint32_t now) {
  dropBadHead();
  if (q_.size() == 0) {
    pending_ = false;
    return;
  }
  if (!sess_.ready() || sess_.exhausted() || unanswered_ >= cfg_.fast_retries)
    sendHs1(now);
  else
    sendData(now);
  attempts_++;
  if (unanswered_ < 0xFF) unanswered_++;
  armNext(now);
}

void ObjectCore::sendHs1(uint32_t now) {
  uint8_t f[kMaxFrame];
  size_t len = sess_.startHandshake(f);
  if (len > 0) hs1_sent_++;
  transmit(f, len, now);
}

void ObjectCore::sendData(uint32_t now) {
  Event ev[REPORT_MAX_EVENTS];
  size_t count = q_.peek(ev, REPORT_MAX_EVENTS);
  size_t ok = 0;   // самый длинный годный префикс
  while (ok < count && encodable(ev[ok])) ok++;
  if (ok == 0) return;
  uint8_t pt[REPORT_MAX_BYTES];
  size_t len = encodeReport(cfg_.object, batt_mv_, q_.epoch(), ev, ok, pt);
  if (len == 0) return;
  uint8_t f[kMaxFrame];
  size_t flen = sess_.sealData(pt, len, f);
  if (flen > 0) data_sent_++;
  transmit(f, flen, now);
}

// Голову очереди, которую нельзя передать (напр. испорченный блоб flash), удаляем:
// иначе она навсегда заблокирует остальные. Негодное событие в середине удалится,
// когда подтвердят годные перед ним.
void ObjectCore::dropBadHead() {
  Event e;
  while (q_.peek(&e, 1) == 1 && !encodable(e)) {
    size_t before = q_.size();
    q_.ackUpTo(e.evno);
    if (q_.size() >= before) break;   // на всякий случай: без прогресса не крутимся
  }
}

// Неудачный send считается передачей: повторит расписание.
void ObjectCore::transmit(const uint8_t* f, size_t n, uint32_t now) {
  if (n == 0) return;
  if (radio_.send(f, n))
    tx_ok_++;
  else
    tx_fail_++;
  have_tx_ = true;
  last_tx_ms_ = now;
}

void ObjectCore::arm(uint32_t now, uint32_t wait) {
  pending_ = true;
  arm_ms_ = now;
  wait_ms_ = wait;
}

void ObjectCore::armNext(uint32_t now) {
  if (unanswered_ <= cfg_.fast_retries)
    arm(now, fast_ms_ + jitter(kFastJitterMs));
  else
    arm(now, kSlowMs + jitter(kSlowJitterMs));
}

uint32_t ObjectCore::jitter(uint32_t span) {
  uint8_t b[4];
  rng_.fill(b, sizeof(b));
  uint32_t r = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
  return r % (span + 1);
}

}  // namespace sm
