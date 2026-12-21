#include "base_core.h"

#include <string.h>

#include "frames.h"

namespace sm {

namespace {

constexpr size_t kDevRec = 32 + 2 + 4 + 4 + 4;
constexpr size_t kEvRec = 2 + 4 + 1 + 2 + 1 + 2;
constexpr size_t kHeadRec = 8;
constexpr size_t kKeyLen = 12;  // 'q' + 10 цифр + '\0'
constexpr uint16_t kCodeNewDevice = 531;
constexpr uint32_t kStallRetryMs = 1000;   // голова при остановке перечитывается не чаще
constexpr uint32_t kPrunePeriodMs = 60000; // очистка протухших (>24ч) приборов раз в минуту
constexpr size_t kInitProbe = 256;         // initStore: qh такой длины и короче считается читаемым

void put16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
uint16_t get16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

// Ключ: буква и десятичное число.
void makeKey(char* out, char prefix, uint32_t v) {
  char tmp[10];
  size_t n = 0;
  do {
    tmp[n++] = (char)('0' + v % 10);
    v /= 10;
  } while (v != 0);
  out[0] = prefix;
  for (size_t i = 0; i < n; i++) out[1 + i] = tmp[n - 1 - i];
  out[1 + n] = '\0';
}

size_t clamp(size_t v, size_t hi) { return v < 1 ? 1 : (v > hi ? hi : v); }

}  // namespace

BaseCore::BaseCore(const BaseCfg& cfg, const KeyPair& base, Radio& radio, Rng& rng, KvStore& kv,
                   ByteStream& host, size_t table_capacity, size_t queue_capacity)
    : cfg_(cfg),
      radio_(radio),
      kv_(kv),
      sessions_(base, rng, BaseSessions::kMaxSessions, cfg.base_id),
      link_(host, cfg.rr, cfg.line),
      table_cap_(clamp(table_capacity, kMaxTable)),
      queue_cap_(clamp(queue_capacity, kMaxQueue)) {
  memset(devs_, 0, sizeof(devs_));
  memset(buckets_, 0, sizeof(buckets_));
  memset(ev_log_, 0, sizeof(ev_log_));
  memset(rf_log_, 0, sizeof(rf_log_));
  load();
}

BaseCore::InitStore BaseCore::initStore(KvStore& kv) {
  // Читаемый qh любой длины (до kInitProbe байт) — хранилище уже с очередью: ничего не пишется.
  uint8_t probe[kInitProbe];
  size_t len = 0;
  if (kv.get("qh", probe, sizeof probe, &len)) return InitStore::NotEmpty;
  uint8_t b[kHeadRec] = {0};
  return kv.put("qh", b, sizeof b) ? InitStore::Ok : InitStore::Failed;
}

// qh читается, длина 8, длина очереди не больше ёмкости кольца — head_/tail_ из него.
bool BaseCore::loadHeader() {
  uint8_t b[kHeadRec];
  size_t len = 0;
  if (!kv_.get("qh", b, sizeof(b), &len) || len != kHeadRec) return false;
  uint32_t h = getU32(b), t = getU32(b + 4);
  if ((uint32_t)(t - h) > queue_cap_) return false;
  head_ = h;
  tail_ = t;
  return true;
}

void BaseCore::loadDevs() {
  memset(devs_, 0, sizeof(devs_));
  uint8_t b[kDevRec];
  size_t len = 0;
  uint32_t max_seen = 0;
  bool any = false;
  for (size_t i = 0; i < table_cap_; i++) {
    char key[kKeyLen];
    makeKey(key, 'd', (uint32_t)i);
    if (!kv_.get(key, b, sizeof(b), &len) || len != kDevRec) continue;
    Dev cand;
    memset(&cand, 0, sizeof(cand));
    cand.used = true;
    memcpy(cand.pub, b, 32);
    cand.object = get16(b + 32);
    cand.last_evno = getU32(b + 34);
    cand.seen = getU32(b + 38);
    cand.epoch = getU32(b + 42);
    // Дубликат ключа (если прежняя запись d при вытеснении не удалась): оставляем более свежую.
    int prev = findDev(cand.pub);
    if (prev >= 0) {
      if ((int32_t)(cand.seen - devs_[prev].seen) > 0) {
        memset(&devs_[prev], 0, sizeof(devs_[prev]));
        devs_[i] = cand;
      }
    } else {
      devs_[i] = cand;
    }
  }
  for (size_t i = 0; i < table_cap_; i++) {
    if (!devs_[i].used) continue;
    if (!any || devs_[i].seen > max_seen) max_seen = devs_[i].seen;
    any = true;
  }
  seen_ctr_ = any ? max_seen + 1 : 0;
  if (any && max_seen >= 0xFFFFFF00u) compactSeen();
}

void BaseCore::load() {
  // Заголовок нет или негоден — остановка (как нечитаемая голова): qh не создаётся из ничего,
  // его пишет только initStore при настройке.
  hdr_ok_ = loadHeader();
  if (hdr_ok_) loadDevs();
  uint16_t object;
  Event e;
  stalled_ = !hdr_ok_ || (queued() > 0 && !readHead(&object, &e));
}

bool BaseCore::readHead(uint16_t* object, Event* e) {
  uint8_t b[kEvRec];
  size_t len = 0;
  char key[kKeyLen];
  makeKey(key, 'q', slot(head_));
  // «Нет ключа», «ошибка чтения» и «неверная длина» неразличимы и значат одно.
  if (!kv_.get(key, b, sizeof(b), &len) || len != kEvRec) return false;
  *object = get16(b);
  e->evno = getU32(b + 2);
  e->qual = b[6];
  e->code = get16(b + 7);
  e->part = b[9];
  e->zone = get16(b + 10);
  return true;
}

void BaseCore::onFrame(const uint8_t* f, size_t n, uint32_t now_ms) {
  onFrameImpl(f, n, now_ms, false, 0, 0);
}

void BaseCore::onFrame(const uint8_t* f, size_t n, uint32_t now_ms, int16_t rssi,
                       int16_t snr_db10) {
  onFrameImpl(f, n, now_ms, true, rssi, snr_db10);
}

void BaseCore::onFrameImpl(const uint8_t* f, size_t n, uint32_t now_ms, bool has_rf, int16_t rssi,
                           int16_t snr_db10) {
  advanceStats(now_ms);
  // Остановлен: кадры приборов не обрабатываются вовсе — приборы держат события и повторяют,
  // их может принять запасной базовый.
  if (stalled_) return;
  uint8_t out[kMaxFrame];
  uint8_t pt[kMaxPlain];
  uint8_t hs1_pub[32];
  size_t out_len = 0;
  RxData d;
  BaseSessions::Rx rx = sessions_.onFrame(f, n, out, &out_len, pt, &d, hs1_pub);
  if (rx == BaseSessions::Rx::Reply) {
    if (out_len > 0 && out[0] == kHs2) {
      int idx = findDev(hs1_pub);
      uint16_t obj = 0;
      if (idx >= 0) {
        devs_[idx].seen_live = true;
        devs_[idx].last_rx_ms = now_ms;
        obj = devs_[idx].object;
      }
      if (has_rf) logRf(obj, rssi, snr_db10, now_ms, true);
    }
    if (!radio_.send(out, out_len)) noteRadioError(now_ms);
  } else if (rx == BaseSessions::Rx::Data) {
    onReport(d, pt, now_ms, has_rf, rssi, snr_db10);
  }
}

int BaseCore::findDev(const uint8_t pub[32]) const {
  for (size_t i = 0; i < table_cap_; i++)
    if (devs_[i].used && memcmp(devs_[i].pub, pub, 32) == 0) return (int)i;
  return -1;
}

size_t BaseCore::pickSlot() const {
  size_t best = 0;
  for (size_t i = 0; i < table_cap_; i++) {
    if (!devs_[i].used) return i;
    if ((int32_t)(devs_[i].seen - devs_[best].seen) < 0) best = i;
  }
  return best;
}

void BaseCore::compactSeen() {
  // Сжимаем seen всех занятых записей в 0..k-1 с сохранением порядка LRU.
  size_t order[kMaxTable];
  size_t n = 0;
  for (size_t i = 0; i < table_cap_; i++)
    if (devs_[i].used) order[n++] = i;
  for (size_t i = 1; i < n; i++) {
    size_t key = order[i];
    size_t j = i;
    while (j > 0 && (int32_t)(devs_[key].seen - devs_[order[j - 1]].seen) < 0) {
      order[j] = order[j - 1];
      j--;
    }
    order[j] = key;
  }
  for (size_t i = 0; i < n; i++) devs_[order[i]].seen = (uint32_t)i;
  seen_ctr_ = (uint32_t)n;
}

bool BaseCore::saveDev(size_t i) {
  Dev& d = devs_[i];
  uint8_t b[kDevRec];
  memcpy(b, d.pub, 32);
  put16(b + 32, d.object);
  putU32(b + 34, d.last_evno);
  putU32(b + 38, d.seen);
  putU32(b + 42, d.epoch);
  char key[kKeyLen];
  makeKey(key, 'd', (uint32_t)i);
  d.dirty = !kv_.put(key, b, sizeof(b));
  return !d.dirty;
}

void BaseCore::sendAck(uint32_t sid, uint32_t evno, uint32_t now_ms) {
  uint8_t out[kMaxFrame];
  size_t n = sessions_.sealAck(sid, evno, out);
  if (n > 0 && !radio_.send(out, n)) noteRadioError(now_ms);
}

void BaseCore::onReport(const RxData& rd, const uint8_t* pt, uint32_t now_ms, bool has_rf,
                        int16_t rssi, int16_t snr_db10) {
  uint16_t object = 0, batt = 0;
  uint32_t epoch = 0;
  Event ev[REPORT_MAX_EVENTS + 1];  // место для E531 в начале
  size_t count = 0;
  if (!decodeReport(pt, rd.pt_len, &object, &batt, &epoch, ev + 1, &count)) return;
  if (has_rf) logRf(object, rssi, snr_db10, now_ms, false);

  int idx = findDev(rd.dev_pub);
  // Другая эпоха (запись очереди прибора потеряна) или прибор впервые: счёт номеров с нуля.
  bool new_epoch = idx < 0 || devs_[idx].epoch != epoch;
  uint32_t last = new_epoch ? 0 : devs_[idx].last_evno;

  // Новые события — по возрастанию evno, сдвигаются к началу (после места для E531).
  size_t fresh = 0;
  uint32_t prev = last;
  for (size_t i = 0; i < count; i++) {
    if (ev[1 + i].evno <= prev) continue;
    prev = ev[1 + i].evno;
    ev[1 + fresh++] = ev[1 + i];
  }
  if (count > fresh) buckets_[bucket_idx_].duplicates += (uint32_t)(count - fresh);

  if (fresh == 0) {
    if (idx < 0) return;  // неизвестный прибор без событий
    devs_[idx].seen_live = true;
    devs_[idx].last_rx_ms = now_ms;
    if (new_epoch) {      // отчёт без событий в новой эпохе: эпоха и номер 0 — в запись
      devs_[idx].epoch = epoch;
      devs_[idx].last_evno = 0;
      devs_[idx].dirty = true;
    }
    // Незаписанная запись таблицы пишется снова; ACK только после успеха.
    if (devs_[idx].dirty && !saveDev((size_t)idx)) return;
    sendAck(rd.sid, devs_[idx].last_evno, now_ms);
    return;
  }

  // E531: ключ новый для этого объекта, а объект уже есть у другого ключа.
  bool add531 = false;
  if (idx < 0 || devs_[idx].object != object) {
    for (size_t i = 0; i < table_cap_ && !add531; i++)
      add531 = devs_[i].used && (int)i != idx && devs_[i].object == object;
  }
  const Event* first = ev + 1;
  size_t total = fresh;
  if (add531) {
    ev[0].evno = 0;
    ev[0].qual = QUAL_EVENT;
    ev[0].code = kCodeNewDevice;
    ev[0].part = 0;
    ev[0].zone = 0;
    first = ev;
    total++;
  }

  size_t slot = idx >= 0 ? (size_t)idx : pickSlot();
  uint32_t seq0 = tail_;
  if (!enqueue(object, first, total)) return;
  buckets_[bucket_idx_].received += (uint32_t)total;
  for (size_t i = 0; i < total; i++) logEvent(seq0 + (uint32_t)i, object, first[i], has_rf, rssi);

  // Очередь зафиксирована: RAM обновляется даже при отказе записи d.
  Dev& d = devs_[slot];
  if (idx < 0) {
    memset(&d, 0, sizeof(d));
    d.used = true;
    memcpy(d.pub, rd.dev_pub, 32);
  }
  if (seen_ctr_ >= 0xFFFFFF00u) compactSeen();
  d.object = object;
  d.epoch = epoch;
  d.last_evno = prev;
  d.seen = seen_ctr_++;
  d.seen_live = true;
  d.last_rx_ms = now_ms;
  if (!saveDev(slot)) return;
  sendAck(rd.sid, d.last_evno, now_ms);
}

bool BaseCore::saveHead(uint32_t head, uint32_t tail) {
  uint8_t b[kHeadRec];
  putU32(b, head);
  putU32(b + 4, tail);
  return kv_.put("qh", b, sizeof(b));
}

// Очередь — кольцо ячеек: событие с номером n (head/tail — сквозные 32-битные счётчики из qh)
// лежит в ключе q<n % queue_cap_>, ключи перезаписываются на месте и никогда не удаляются
// (удаление ключа в NVS стоит ~234 мс). Годность ячейки определяет только qh: ячейка из
// [head, tail) всегда записана раньше, чем tail её перешагнул, а всё вне этого интервала —
// устаревшее по определению. Пока очередь не полна, ячейки за хвостом не совпадают ни с одной
// ячейкой из [head, tail). (Счётчики не переполняются на практике: 2^32 событий.)
uint32_t BaseCore::slot(uint32_t n) const { return n % (uint32_t)queue_cap_; }

bool BaseCore::enqueue(uint16_t object, const Event* ev, size_t n) {
  // Заголовок неизвестен: запись за «хвостом» затёрла бы настоящую очередь — отказ без записи.
  if (!hdr_ok_) return false;
  size_t used = queued();
  if (used > queue_cap_ || n > queue_cap_ - used) return false;
  // Записи за хвостом невидимы до записи qh.
  for (size_t i = 0; i < n; i++) {
    uint8_t b[kEvRec];
    put16(b, object);
    putU32(b + 2, ev[i].evno);
    b[6] = ev[i].qual;
    put16(b + 7, ev[i].code);
    b[9] = ev[i].part;
    put16(b + 10, ev[i].zone);
    char key[kKeyLen];
    makeKey(key, 'q', slot(tail_ + (uint32_t)i));
    if (!kv_.put(key, b, sizeof(b))) return false;
  }
  if (!saveHead(head_, tail_ + (uint32_t)n)) return false;
  tail_ += (uint32_t)n;
  return true;
}

bool BaseCore::injectForSelftest(uint16_t object, const Event& e) {
  if (stalled_) return false;
  uint32_t seq0 = tail_;
  if (!enqueue(object, &e, 1)) return false;
  buckets_[bucket_idx_].received++;
  logEvent(seq0, object, e, false, 0);
  return true;
}

void BaseCore::tick(uint32_t now_ms) {
  advanceStats(now_ms);
  if (!prune_init_ || (uint32_t)(now_ms - last_prune_ms_) >= kPrunePeriodMs) {
    prune_init_ = true;
    last_prune_ms_ = now_ms;
    pruneDevices24h(now_ms);
  }
  uint16_t object;
  Event e;
  if (stalled_) {
    // Остановлен: в ЦО ничего (ни событий, ни контроля связи — link_.tick не вызывается),
    // заголовок (если он неизвестен) и голова перечитываются не чаще раза в секунду;
    // прочитались — работа продолжается.
    if (retry_armed_ && now_ms - retry_ms_ < kStallRetryMs) return;
    retry_armed_ = true;
    retry_ms_ = now_ms;
    if (!hdr_ok_) {
      if (!loadHeader()) return;
      hdr_ok_ = true;
      loadDevs();
    }
    if (queued() > 0 && !readHead(&object, &e)) return;
    stalled_ = false;
  } else if (link_.idle() && queued() > 0 && !readHead(&object, &e)) {
    stall(now_ms);   // до link_.tick: в ЦО не уходит даже контроль связи
    return;
  }
  bool done = link_.tick(now_ms);
  uint32_t sc_errs = link_.errorCount();
  if (sc_errs != last_sc_err_count_) {
    buckets_[bucket_idx_].sc_errors += (uint32_t)(sc_errs - last_sc_err_count_);
    last_sc_err_count_ = sc_errs;
  }
  if (done && queued() > 0) {
    // Подтверждено или отброшено: голова сдвигается записью qh; ячейка остаётся и будет
    // перезаписана. При отказе записи qh событие уйдёт снова.
    if (saveHead(head_ + 1, tail_)) {
      head_++;
      if (link_.lastConfirmedByAck()) buckets_[bucket_idx_].sent_to_sc++;
    }
  }
  if (link_.idle() && queued() > 0) {
    if (readHead(&object, &e)) {
      link_.send(object, e);
    } else {
      stall(now_ms);
    }
  }
}

void BaseCore::advanceStats(uint32_t now_ms) {
  if (!stats_clock_init_) {
    stats_clock_init_ = true;
    bucket_start_ms_ = now_ms;
    return;
  }
  uint32_t el = (uint32_t)(now_ms - bucket_start_ms_);
  if (el < kHourMs) return;
  uint32_t steps = el / kHourMs;
  bucket_start_ms_ += steps * kHourMs;
  if (steps >= kStatsHours) {
    memset(buckets_, 0, sizeof(buckets_));
    bucket_idx_ = 0;
  } else {
    for (uint32_t i = 0; i < steps; i++) {
      bucket_idx_ = (bucket_idx_ + 1) % kStatsHours;
      memset(&buckets_[bucket_idx_], 0, sizeof(buckets_[bucket_idx_]));
    }
  }
}

void BaseCore::pruneDevices24h(uint32_t now_ms) {
  for (size_t i = 0; i < table_cap_; i++) {
    if (devs_[i].used && devs_[i].seen_live && (uint32_t)(now_ms - devs_[i].last_rx_ms) >= kDayMs) {
      devs_[i].seen_live = false;
    }
  }
}

size_t BaseCore::devices24h(uint32_t now_ms) const {
  size_t n = 0;
  for (size_t i = 0; i < table_cap_; i++) {
    if (devs_[i].used && devs_[i].seen_live && (uint32_t)(now_ms - devs_[i].last_rx_ms) < kDayMs) n++;
  }
  return n;
}

BaseStatsSnapshot BaseCore::stats24h(uint32_t now_ms) const {
  BaseStatsSnapshot s{};
  uint32_t drop = 0;
  if (stats_clock_init_) {
    uint32_t el = (uint32_t)(now_ms - bucket_start_ms_);
    drop = el / kHourMs;
  }
  if (drop >= kStatsHours) return s;
  size_t keep = kStatsHours - drop;
  for (size_t k = 0; k < keep; k++) {
    size_t idx = (bucket_idx_ + kStatsHours - k) % kStatsHours;
    s.received += buckets_[idx].received;
    s.duplicates += buckets_[idx].duplicates;
    s.sent_to_sc += buckets_[idx].sent_to_sc;
    s.sc_errors += buckets_[idx].sc_errors;
    s.radio_errors += buckets_[idx].radio_errors;
  }
  return s;
}

void BaseCore::noteRadioError(uint32_t now_ms) {
  advanceStats(now_ms);
  buckets_[bucket_idx_].radio_errors++;
}

void BaseCore::logEvent(uint32_t queue_seq, uint16_t object, const Event& e, bool has_rssi,
                        int16_t rssi) {
  EvLogRec& r = ev_log_[ev_log_next_];
  r.queue_seq = queue_seq;
  r.object = object;
  r.qual = e.qual;
  r.code = e.code;
  r.part = e.part;
  r.zone = e.zone;
  r.rssi = rssi;
  r.has_rssi = has_rssi;
  ev_log_next_ = (ev_log_next_ + 1) % kEventLogCap;
  if (ev_log_count_ < kEventLogCap) ev_log_count_++;
}

bool BaseCore::eventLogAt(size_t idx, BaseEventView* out) const {
  if (out == nullptr || idx >= ev_log_count_) return false;
  size_t pos = (ev_log_next_ + kEventLogCap - 1 - idx) % kEventLogCap;
  const EvLogRec& r = ev_log_[pos];
  out->object = r.object;
  out->qual = r.qual;
  out->code = r.code;
  out->part = r.part;
  out->zone = r.zone;
  out->rssi = r.rssi;
  out->has_rssi = r.has_rssi;
  out->sc_acked = (int32_t)(head_ - r.queue_seq) > 0;
  return true;
}

void BaseCore::logRf(uint16_t object, int16_t rssi, int16_t snr_db10, uint32_t now_ms, bool is_hs1) {
  RfPacketEntry& r = rf_log_[rf_log_next_];
  r.object = object;
  r.rssi = rssi;
  r.snr_db10 = snr_db10;
  r.rx_ms = now_ms;
  r.is_hs1 = is_hs1;
  rf_log_next_ = (rf_log_next_ + 1) % kRfLogCap;
  if (rf_log_count_ < kRfLogCap) rf_log_count_++;
  rf_rx_count_++;
}

bool BaseCore::rfLogAt(size_t idx, RfPacketEntry* out) const {
  if (out == nullptr || idx >= rf_log_count_) return false;
  size_t pos = (rf_log_next_ + kRfLogCap - 1 - idx) % kRfLogCap;
  *out = rf_log_[pos];
  return true;
}

// Голова не читается: не пропускается никогда (решение владельца от 2026-12-16) — базовый
// замолкает, ЦО видит потерю приёмника, события ждут вмешательства.
void BaseCore::stall(uint32_t now_ms) {
  stalled_ = true;
  retry_armed_ = true;
  retry_ms_ = now_ms;
}

}  // namespace sm
