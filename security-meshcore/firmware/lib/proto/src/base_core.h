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
  uint8_t rr;
  uint8_t line;
};

class BaseCore {
 public:
  static constexpr size_t kMaxTable = 512;
  static constexpr size_t kMaxQueue = 1000;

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
  void tick(uint32_t now_ms);
  bool injectForSelftest(uint16_t object, const Event& e);  // только для сборки SM_SELFTEST и тестов
  size_t queued() const { return (size_t)(tail_ - head_); }
  // Голова непустой очереди не читается (нет ключа, ошибка чтения, неверная длина): голова не
  // пропускается, qh не меняется. Пока остановлен — в ЦО ничего (ни событий, ни контроля
  // связи), кадры приборов не обрабатываются (ни HS2, ни таблицы, ни ACK); голова
  // перечитывается не чаще раза в секунду, прочиталась — работа продолжается по порядку.
  // Остановка, найденная при запуске (load), действует так же. То же при запуске, если qh нет,
  // не читается, неверной длины или негоден (длина очереди больше ёмкости): очередь
  // неизвестна, qh перечитывается раз в секунду; пока он неизвестен, enqueue и
  // injectForSelftest отказывают без записи в хранилище.
  bool stalled() const { return stalled_; }
#ifdef UNIT_TEST
  void debugSetSessionActr(uint32_t sid, uint32_t v) { sessions_.debugSetActr(sid, v); }  // только для тестов
#endif

 private:
  struct Dev {
    bool used;
    bool dirty;          // запись d не удалась, RAM новее хранилища
    uint8_t pub[32];
    uint16_t object;
    uint32_t last_evno;
    uint32_t seen;
    uint32_t epoch;
  };

  void onReport(const RxData& d, const uint8_t* pt);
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
  void sendAck(uint32_t sid, uint32_t evno);
  void load();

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
};

}  // namespace sm
