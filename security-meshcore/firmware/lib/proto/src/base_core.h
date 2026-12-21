// Логика базового прибора: приём отчётов, таблица приборов, очередь выдачи в ЦО.
//
// Хранение в KvStore (всё LE):
// - d<индекс>: dev_pub[32] | object u16 | last_evno u32 | seen u32 | epoch u32 — запись таблицы
//   приборов. seen — монотонный счётчик обновлений; при переполнении таблицы вытесняется
//   наименьший. epoch — эпоха нумерации прибора из его последнего принятого отчёта.
// - q<ячейка>: object u16 | evno u32 | qual u8 | code u16 | part u8 | zone u16 — событие очереди
//   с номером n лежит в ячейке n % ёмкость очереди (кольцо; ключи перезаписываются, не удаляются).
// - qh: head u32 | tail u32 — в очереди события head … tail−1 (сквозные номера); только qh
//   решает, какие ячейки годны: вне [head, tail) содержимое ячеек — устаревшее.
// Запись d неверной длины при загрузке считается отсутствующей; qh отсутствующий, нечитаемый,
// неверной длины или негодный — остановка (stalled()), а не пустая очередь.
//
// Отчёт: эпоха другая, чем в записи прибора (или прибор новый), — last_evno считается 0 до
// отбора; в очередь идут события с evno больше last_evno (возрастающие внутри отчёта); новая
// эпоха пишется в d вместе с новым last_evno (одна запись d, как прежде).
// Новому dev_pub на объекте, который уже занят другим ключом, предшествует E531 (раздел 0, зона 0).
// Порядок записи: q-записи за хвостом, затем qh (точка фиксации), затем d. ACK с last_evno
// уходит только после успешной записи всего; при отказе q/qh ничего не меняется и ACK нет.
// При отказе записи d очередь уже зафиксирована: RAM хранит новый last_evno (повтор отчёта
// не ставится дважды), ACK нет, d пишется снова при следующем отчёте этого прибора.
// Принятая цена: пропадание питания между qh и d — события будут выданы в ЦО дважды.
//
// Выдача в ЦО по одному событию через SurgardLink; событие снимается с очереди (запись qh) только
// после подтверждения; del не вызывается. После перезапуска головное событие отправляется снова (at-least-once).
// Голова, которую нельзя прочитать, не пропускается: базовый останавливается (stalled()).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "events.h"
#include "ports.h"
#include "session.h"
#include "surgard.h"

namespace sm {

struct BaseCfg {
  uint8_t rr = 0;
  uint8_t line = 0;
  uint8_t base_id = 0;  // 0..255; кладётся в sid[0] для разграничения нескольких базовых в сети
};

struct BaseStatsSnapshot {
  uint32_t received;
  uint32_t duplicates;
  uint32_t sent_to_sc;
  uint32_t sc_errors;
  uint32_t radio_errors;
};

struct BaseEventView {
  uint16_t object;
  uint8_t qual;
  uint16_t code;
  uint8_t part;
  uint16_t zone;
  int16_t rssi;
  bool has_rssi;
  bool sc_acked;
};

struct RfPacketEntry {
  uint16_t object;   // 0 — HS1 от ещё незнакомого прибора
  int16_t rssi;
  int16_t snr_db10;  // десятые дБ (напр. +75 = +7.5 dB)
  uint32_t rx_ms;
  bool is_hs1;
};

class BaseCore {
 public:
  static constexpr size_t kMaxTable = 512;
  static constexpr size_t kMaxQueue = 1000;
  static constexpr size_t kEventLogCap = 10;
  static constexpr size_t kRfLogCap = 8;
  static constexpr size_t kStatsHours = 24;
  static constexpr uint32_t kHourMs = 3600000u;
  static constexpr uint32_t kDayMs = 86400000u;

  // Ёмкости приводятся к 1…kMaxTable и 1…kMaxQueue. Таблица и очередь восстанавливаются из kv.
  BaseCore(const BaseCfg& cfg, const KeyPair& base, Radio& radio, Rng& rng, KvStore& kv,
           ByteStream& host, size_t table_capacity = 512, size_t queue_capacity = 1000);
  // Хранилище настроенного базового всегда содержит qh; его пишет только initStore — при
  // настройке (provisionBase), до записи, которая делает базовый настроенным. qh читается
  // (любой длины) — NotEmpty, ничего не пишется: в хранилище очередь прежней настройки, сначала
  // стереть. Иначе пишется пустой qh: Ok или Failed (ошибка записи).
  enum class InitStore : uint8_t { Ok, NotEmpty, Failed };
  static InitStore initStore(KvStore& kv);

  BaseCore(const BaseCore&) = delete;
  BaseCore& operator=(const BaseCore&) = delete;

  void onFrame(const uint8_t* f, size_t n, uint32_t now_ms);
  void onFrame(const uint8_t* f, size_t n, uint32_t now_ms, int16_t rssi, int16_t snr_db10);
  void tick(uint32_t now_ms);
  bool injectForSelftest(uint16_t object, const Event& e);  // только для сборки SM_SELFTEST и тестов
  size_t queued() const { return (size_t)(tail_ - head_); }
  bool stalled() const { return stalled_; }

  // Телеметрия и журналы для OLED-экранов базового прибора.
  bool scOk(uint32_t now_ms) const { return !stalled_ && link_.scOk(now_ms); }
  bool scEverAck() const { return link_.everAck(); }
  size_t devices24h(uint32_t now_ms) const;
  BaseStatsSnapshot stats24h(uint32_t now_ms) const;
  size_t eventLogCount() const { return ev_log_count_; }
  // idx = 0 — самое свежее событие.
  bool eventLogAt(size_t idx, BaseEventView* out) const;
  size_t rfLogCount() const { return rf_log_count_; }
  // idx = 0 — самый свежий пакет.
  bool rfLogAt(size_t idx, RfPacketEntry* out) const;
  uint32_t rfRxCount() const { return rf_rx_count_; }
  void noteRadioError(uint32_t now_ms);
#ifdef UNIT_TEST
  void debugSetSessionActr(uint32_t sid, uint32_t v) { sessions_.debugSetActr(sid, v); }  // только для тестов
#endif

 private:
  struct Dev {
    bool used;
    bool dirty;          // запись d не удалась, RAM новее хранилища
    bool seen_live;      // был на связи в текущем запуске (в пределах 24 ч)
    uint8_t pub[32];
    uint16_t object;
    uint32_t last_evno;
    uint32_t seen;
    uint32_t epoch;
    uint32_t last_rx_ms;
  };

  struct EvLogRec {
    uint32_t queue_seq;
    uint16_t object;
    uint8_t qual;
    uint16_t code;
    uint8_t part;
    uint16_t zone;
    int16_t rssi;
    bool has_rssi;
  };

  void onFrameImpl(const uint8_t* f, size_t n, uint32_t now_ms, bool has_rf, int16_t rssi,
                   int16_t snr_db10);
  void onReport(const RxData& d, const uint8_t* pt, uint32_t now_ms, bool has_rf, int16_t rssi,
                int16_t snr_db10);
  int findDev(const uint8_t pub[32]) const;
  size_t pickSlot() const;                 // свободная или с наименьшим seen
  void compactSeen();                      // перенумерация seen перед переполнением uint32_t
  bool saveDev(size_t i);                  // пишет d<i>, снимает dirty при успехе
  bool enqueue(uint16_t object, const Event* ev, size_t n);
  bool saveHead(uint32_t head, uint32_t tail);
  bool readHead(uint16_t* object, Event* e);   // false — голова не читается или неверной длины
  bool loadHeader();                       // qh в head_/tail_; false — нет, не читается, негоден
  void loadDevs();                         // таблица приборов из kv (с дедупликацией pub)
  void stall(uint32_t now_ms);
  uint32_t slot(uint32_t n) const;        // ячейка кольца очереди: n % queue_cap_
  void sendAck(uint32_t sid, uint32_t evno, uint32_t now_ms);
  void load();
  void advanceStats(uint32_t now_ms);
  void pruneDevices24h(uint32_t now_ms);
  void logEvent(uint32_t queue_seq, uint16_t object, const Event& e, bool has_rssi, int16_t rssi);
  void logRf(uint16_t object, int16_t rssi, int16_t snr_db10, uint32_t now_ms, bool is_hs1);

  BaseCfg cfg_;
  Radio& radio_;
  KvStore& kv_;
  BaseSessions sessions_;
  SurgardLink link_;
  size_t table_cap_;
  size_t queue_cap_;
  uint32_t head_ = 0;
  uint32_t tail_ = 0;
  uint32_t seen_ctr_ = 0;
  bool stalled_ = false;
  bool hdr_ok_ = false;        // qh прочитан и годен (head_/tail_ известны)
  bool retry_armed_ = false;   // retry_ms_ задан (остановка при load — первая попытка на первом tick)
  uint32_t retry_ms_ = 0;
  Dev devs_[kMaxTable];

  // Скользящая статистика за 24 часа (почасовые бакеты).
  BaseStatsSnapshot buckets_[kStatsHours];
  size_t bucket_idx_ = 0;
  bool stats_clock_init_ = false;
  uint32_t bucket_start_ms_ = 0;
  uint32_t last_sc_err_count_ = 0;
  bool prune_init_ = false;
  uint32_t last_prune_ms_ = 0;

  // Кольцевой журнал последних 10 событий.
  EvLogRec ev_log_[kEventLogCap];
  size_t ev_log_next_ = 0;
  size_t ev_log_count_ = 0;

  // Кольцевой буфер мониторинга радиоэфира.
  RfPacketEntry rf_log_[kRfLogCap];
  size_t rf_log_next_ = 0;
  size_t rf_log_count_ = 0;
  uint32_t rf_rx_count_ = 0;
};

}  // namespace sm
