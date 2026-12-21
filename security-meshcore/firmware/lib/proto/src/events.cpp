#include "events.h"

#include <string.h>

namespace sm {

namespace {

const char kKey[] = "evq";
const uint8_t kVersion = 2;   // 1 — раскладка без эпохи, негодна
const uint32_t kLastEvno = 0xFFFFFFFEu;

void put16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
void put32(uint8_t* p, uint32_t v) { put16(p, v & 0xFFFF); put16(p + 2, v >> 16); }
uint16_t get16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
uint32_t get32(const uint8_t* p) { return get16(p) | ((uint32_t)get16(p + 2) << 16); }

bool fieldsOk(const Event& e) {
  return e.evno != 0 && (e.qual == QUAL_EVENT || e.qual == QUAL_RESTORE) && e.code >= 100 &&
         e.code <= 999 && e.part <= 99 && e.zone <= 999;
}

void putEvent(uint8_t* p, const Event& e) {
  put32(p, e.evno);
  p[4] = e.qual;
  put16(p + 5, e.code);
  p[7] = e.part;
  put16(p + 8, e.zone);
}

Event getEvent(const uint8_t* p) {
  Event e;
  e.evno = get32(p);
  e.qual = p[4];
  e.code = get16(p + 5);
  e.part = p[7];
  e.zone = get16(p + 8);
  return e;
}

}  // namespace

bool isServiceEvent(uint16_t code) { return (code >= 300 && code <= 399) || (code >= 600 && code <= 699); }

size_t encodeReport(uint16_t object, uint16_t batt_mv, uint32_t epoch, const Event* ev, size_t count,
                    uint8_t* out) {
  if (count > REPORT_MAX_EVENTS || object < 1 || object > 9999 || epoch == 0) return 0;
  for (size_t i = 0; i < count; i++)
    if (!fieldsOk(ev[i])) return 0;
  put16(out, object);
  put16(out + 2, batt_mv);
  put32(out + 4, epoch);
  out[8] = (uint8_t)count;
  for (size_t i = 0; i < count; i++) putEvent(out + REPORT_HDR_BYTES + 10 * i, ev[i]);
  return REPORT_HDR_BYTES + 10 * count;
}

bool decodeReport(const uint8_t* in, size_t n, uint16_t* object, uint16_t* batt_mv, uint32_t* epoch,
                  Event* ev, size_t* count) {
  if (n < REPORT_HDR_BYTES) return false;
  size_t c = in[8];
  if (c > REPORT_MAX_EVENTS || n != REPORT_HDR_BYTES + 10 * c) return false;
  uint16_t obj = get16(in);
  if (obj < 1 || obj > 9999) return false;
  uint32_t ep = get32(in + 4);
  if (ep == 0) return false;
  Event tmp[REPORT_MAX_EVENTS];
  for (size_t i = 0; i < c; i++) {
    tmp[i] = getEvent(in + REPORT_HDR_BYTES + 10 * i);
    if (!fieldsOk(tmp[i])) return false;
  }
  *object = obj;
  *batt_mv = get16(in + 2);
  *epoch = ep;
  for (size_t i = 0; i < c; i++) ev[i] = tmp[i];
  *count = c;
  return true;
}

EventQueue::EventQueue(KvStore& kv, Rng& rng, size_t capacity)
    : kv_(kv), rng_(rng), cap_(capacity < 1 ? 1 : (capacity > kMaxQueue ? kMaxQueue : capacity)) {
  // Записи нет или она негодна: пустая очередь, номер 0, новая случайная эпоха. Эпоха
  // записывается с первой записью очереди (до неё нет событий, которые она бы метила).
  if (!load()) {
    count_ = 0;
    last_ = 0;
    epoch_ = newEpoch();
  }
}

// Случайное ненулевое; генератор, дающий одни нули, — эпоха 1.
uint32_t EventQueue::newEpoch() {
  for (int i = 0; i < 8; i++) {
    uint8_t b[4];
    rng_.fill(b, sizeof b);
    uint32_t v = get32(b);
    if (v != 0) return v;
  }
  return 1;
}

// Блоб: версия u8 | эпоха u32 | последний evno u32 | count u8 | count × событие (10 байт).
size_t EventQueue::serialize(uint8_t* b, const Event* ev, size_t n, uint32_t last) const {
  b[0] = kVersion;
  put32(b + 1, epoch_);
  put32(b + 5, last);
  b[9] = (uint8_t)n;
  for (size_t i = 0; i < n; i++) putEvent(b + kHdr + 10 * i, ev[i]);
  return kHdr + 10 * n;
}

bool EventQueue::load() {
  uint8_t b[kBlobMax];
  size_t len = 0;
  if (!kv_.get(kKey, b, sizeof b, &len)) return false;
  if (len < kHdr || b[0] != kVersion) return false;
  size_t n = b[9];
  if (n > kMaxQueue || len != kHdr + 10 * n) return false;
  uint32_t epoch = get32(b + 1);
  if (epoch == 0) return false;
  uint32_t last = get32(b + 5);
  Event tmp[kMaxQueue];
  for (size_t i = 0; i < n; i++) {
    tmp[i] = getEvent(b + kHdr + 10 * i);
    if (tmp[i].evno == 0 || tmp[i].evno > last) return false;
    if (i > 0 && tmp[i].evno <= tmp[i - 1].evno) return false;
  }
  size_t skip = n > cap_ ? n - cap_ : 0;  // оставляем самые новые
  count_ = n - skip;
  for (size_t i = 0; i < count_; i++) q_[i] = tmp[skip + i];
  last_ = last;
  epoch_ = epoch;
  return true;
}

bool EventQueue::latestMatches(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) const {
  for (size_t i = count_; i > 0; i--) {
    const Event& p = q_[i - 1];
    if (p.code == code && p.part == part && p.zone == zone) return p.qual == qual;
  }
  return false;
}

uint32_t EventQueue::findLatestEvno(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) const {
  for (size_t i = count_; i > 0; i--) {
    const Event& p = q_[i - 1];
    if (p.code == code && p.part == part && p.zone == zone) return p.qual == qual ? p.evno : 0;
  }
  return 0;
}

uint32_t EventQueue::push(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) {
  if (last_ >= kLastEvno) return 0;
  // Повтор последнего недоставленного состояния зоны не ставится (решение владельца от
  // 2026-12-16): состояние зоны для ЦО не меняется. Ищется последнее событие очереди с теми же
  // кодом, разделом и зоной; тот же квалификатор — 0 без записи. Тест E602 — частный случай.
  if (latestMatches(qual, code, part, zone)) return 0;

  Event e;
  e.evno = last_ + 1; e.qual = qual; e.code = code; e.part = part; e.zone = zone;

  // Новое состояние собирается в буфере, RAM меняется только после успешной записи.
  // Порядок оставшихся событий и их номера не меняются.
  Event tmp[kMaxQueue];
  size_t n = 0;
  for (size_t i = 0; i < count_; i++) tmp[n++] = q_[i];
  while (n >= cap_) {
    // Переполнение: самое старое служебное; без служебных — самое старое, но только ради
    // события класса тревог (служебное тревогу не вытесняет и тогда не ставится).
    size_t victim = 0;
    while (victim < n && !isServiceEvent(tmp[victim].code)) victim++;
    if (victim == n) {
      if (isServiceEvent(code)) return 0;
      victim = 0;
    }
    for (size_t i = victim + 1; i < n; i++) tmp[i - 1] = tmp[i];
    n--;
  }
  tmp[n++] = e;

  uint8_t b[kBlobMax];
  size_t len = serialize(b, tmp, n, e.evno);
  if (!kv_.put(kKey, b, len)) return 0;
  for (size_t i = 0; i < n; i++) q_[i] = tmp[i];
  count_ = n;
  last_ = e.evno;
  return e.evno;
}

size_t EventQueue::peek(Event* out, size_t max) const {
  size_t n = count_ < max ? count_ : max;
  for (size_t i = 0; i < n; i++) out[i] = q_[i];
  return n;
}

void EventQueue::ackUpTo(uint32_t evno) {
  if (evno > last_) return;  // не может быть настоящим подтверждением
  size_t k = 0;
  while (k < count_ && q_[k].evno <= evno) k++;
  if (k == 0) return;
  for (size_t i = k; i < count_; i++) q_[i - k] = q_[i];
  count_ -= k;
  // Отказ записи не откатывает RAM: после рестарта события уйдут повторно, получатель отсеет по evno.
  uint8_t b[kBlobMax];
  size_t len = serialize(b, q_, count_, last_);
  kv_.put(kKey, b, len);
}

bool EventQueue::resyncAfter(uint32_t ack) {
  if (ack <= last_ || ack > kLastEvno || kLastEvno - ack < count_) return false;
  Event tmp[kMaxQueue];
  for (size_t i = 0; i < count_; i++) {
    tmp[i] = q_[i];
    tmp[i].evno = ack + 1 + (uint32_t)i;
  }
  uint32_t last = ack + (uint32_t)count_;
  // Как в push: RAM меняется только после успешной записи.
  uint8_t b[kBlobMax];
  size_t len = serialize(b, tmp, count_, last);
  if (!kv_.put(kKey, b, len)) return false;
  for (size_t i = 0; i < count_; i++) q_[i] = tmp[i];
  last_ = last;
  return true;
}

bool EventQueue::clear() {
  uint8_t b[kBlobMax];
  size_t len = serialize(b, q_, 0, last_);
  if (!kv_.put(kKey, b, len)) return false;
  count_ = 0;
  return true;
}

}  // namespace sm
