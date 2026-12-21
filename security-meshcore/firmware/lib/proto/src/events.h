// События прибора, кодек отчёта и постоянная очередь событий.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ports.h"

namespace sm {

enum : uint8_t { QUAL_EVENT = 1, QUAL_RESTORE = 3 };

struct Event {
  uint32_t evno;
  uint8_t qual;
  uint16_t code;
  uint8_t part;
  uint16_t zone;
};

// Класс события для вытеснения из очереди прибора (решение владельца от 2026-12-16: «при
// переполнении первыми вытесняются тесты и служебные, тревоги и восстановления — только когда
// больше нечего»).
// Служебное — код Contact ID 300–399 или 600–699 с любым квалификатором (неисправности системы,
// в том числе E305 и E302, неисправности шлейфов, тест E602). Остальное — класс тревог: тревоги,
// их восстановления, взятие и снятие.
bool isServiceEvent(uint16_t code);

constexpr size_t REPORT_MAX_EVENTS = 8;
constexpr size_t REPORT_HDR_BYTES = 9;
constexpr size_t REPORT_MAX_BYTES = REPORT_HDR_BYTES + 10 * REPORT_MAX_EVENTS;

// Отчёт: object u16 | batt_mv u16 | epoch u32 | count u8 |
// count × (evno u32, qual u8, code u16, part u8, zone u16), всё LE. epoch — эпоха нумерации
// прибора (EventQueue::epoch), не 0. Возвращает число записанных байт (9 + 10 × count); out
// вмещает не менее REPORT_MAX_BYTES. 0, если count > 8 или поле не пройдёт decodeReport
// (получатель отверг бы отчёт).
size_t encodeReport(uint16_t object, uint16_t batt_mv, uint32_t epoch, const Event* ev, size_t count,
                    uint8_t* out);

// ev вмещает REPORT_MAX_EVENTS записей. epoch 0 — отказ. При false выходные значения не
// определены, за их пределами ничего не пишется.
bool decodeReport(const uint8_t* in, size_t n, uint16_t* object, uint16_t* batt_mv, uint32_t* epoch,
                  Event* ev, size_t* count);

class EventQueue {
 public:
  static constexpr size_t kMaxQueue = 32;

  // capacity зажимается в 1…kMaxQueue. Очередь, счётчик и эпоха восстанавливаются из kv
  // (ключ "evq"); rng нужен для новой эпохи, когда записи нет или она негодна.
  EventQueue(KvStore& kv, Rng& rng, size_t capacity = 32);

  // Возвращает evno; 0 при отказе записи, исчерпании счётчика, повторе или если служебному
  // событию некуда встать (состояние не меняется). Повтор (решение владельца от 2026-12-16):
  // последнее событие очереди с теми же кодом, разделом и зоной имеет тот же квалификатор —
  // состояние зоны для ЦО не меняется, новое не ставится и ничего не пишется (так же и тест
  // 602: стоящий остаётся, второй не ставится). Принятая цена: две одинаковые тревоги подряд
  // без восстановления, пока первая не доставлена, доходят как одна. Проверка повтора — до
  // правил переполнения. При переполнении вытесняется самое старое
  // служебное событие (isServiceEvent); если их нет — самое старое, но только ради события
  // класса тревог: служебное при очереди из одних тревог не ставится (возврат 0). Порядок и
  // номера остальных событий не меняются; одна запись в kv.
  uint32_t push(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone);

  // Копирует до max самых старых событий (старые первыми), возвращает их число.
  size_t peek(Event* out, size_t max) const;

  // Удаляет события с evno <= аргумента. Аргумент больше выданного игнорируется.
  void ackUpTo(uint32_t evno);

  // Нумерация прибора отстала от получателя (подтверждён номер ack больше последнего
  // выданного): события очереди перенумеровываются подряд с ack + 1 в прежнем порядке,
  // последний выданный становится ack + size() (пустая очередь просто принимает ack), всё
  // записывается. false и без изменений: ack <= последнего выданного, новые номера не
  // помещаются (> 0xFFFFFFFE) или запись не удалась.
  bool resyncAfter(uint32_t ack);

  // Удаляет все события, последний выданный номер сохраняется (как ackUpTo(lastEvno()), но
  // с проверкой записи). Как push: RAM меняется только после успешной записи; false — запись
  // не удалась, очередь прежняя (и в RAM, и во flash).
  bool clear();

  uint32_t lastEvno() const { return last_; }

  // Эпоха нумерации (не 0): новая случайная, когда запись очереди потеряна или негодна
  // (очередь пуста, последний номер 0); иначе сохранённая — через перезапуски, clear() и
  // resyncAfter. Получатель, увидев другую эпоху, начинает счёт номеров прибора заново.
  uint32_t epoch() const { return epoch_; }

  // Последнее событие очереди с теми же (code, part, zone) уже имеет квалификатор qual.
  bool latestMatches(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) const;

  // Номер evno последнего события очереди с заданными (qual, code, part, zone), либо 0.
  uint32_t findLatestEvno(uint8_t qual, uint16_t code, uint8_t part, uint16_t zone) const;

  size_t size() const { return count_; }

 private:
  static constexpr size_t kHdr = 10;   // версия, эпоха, последний номер, count
  static constexpr size_t kBlobMax = kHdr + 10 * kMaxQueue;
  size_t serialize(uint8_t* b, const Event* ev, size_t n, uint32_t last) const;
  bool load();   // false — записи нет или она негодна (состояние не тронуто)
  uint32_t newEpoch();

  KvStore& kv_;
  Rng& rng_;
  size_t cap_;
  Event q_[kMaxQueue];
  size_t count_ = 0;
  uint32_t last_ = 0;  // последний выданный evno
  uint32_t epoch_ = 0;
};

}  // namespace sm
