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

// Класс события для вытеснения из очереди прибора (решение владельца от 2026-12-16: «не больше
// одного периодического теста в очереди, новый заменяет его; при переполнении первыми
// вытесняются тесты и служебные, тревоги и восстановления — только когда больше нечего»).
// Служебное — код Contact ID 300–399 или 600–699 с любым квалификатором (неисправности системы,
// в том числе E305 и E302, неисправности шлейфов, тест E602). Остальное — класс тревог: тревоги,
// их восстановления, взятие и снятие.
bool isServiceEvent(uint16_t code);

constexpr size_t REPORT_MAX_EVENTS = 8;
constexpr size_t REPORT_MAX_BYTES = 5 + 10 * REPORT_MAX_EVENTS;

// Отчёт: object u16 | batt_mv u16 | count u8 | count × (evno u32, qual u8, code u16, part u8, zone u16), всё LE.
// Возвращает число записанных байт (5 + 10 × count); out вмещает не менее REPORT_MAX_BYTES.
// 0, если count > 8 или поле не пройдёт decodeReport (получатель отверг бы отчёт).
size_t encodeReport(uint16_t object, uint16_t batt_mv, const Event* ev, size_t count, uint8_t* out);

// ev вмещает REPORT_MAX_EVENTS записей. При false выходные значения не определены,
// за их пределами ничего не пишется.
bool decodeReport(const uint8_t* in, size_t n, uint16_t* object, uint16_t* batt_mv, Event* ev,
                  size_t* count);

class EventQueue {
 public:
  static constexpr size_t kMaxQueue = 32;

  // capacity зажимается в 1…kMaxQueue. Очередь и счётчик восстанавливаются из kv (ключ "evq").
  EventQueue(KvStore& kv, size_t capacity = 32);

  // Возвращает evno; 0 при отказе записи, исчерпании счётчика или если служебному событию
  // некуда встать (состояние не меняется). Новый тест (602) заменяет стоящий в очереди: тот
  // удаляется, новый встаёт в конец с новым номером. При переполнении вытесняется самое старое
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

  size_t size() const { return count_; }

 private:
  static constexpr size_t kBlobMax = 6 + 10 * kMaxQueue;
  size_t serialize(uint8_t* b, const Event* ev, size_t n, uint32_t last) const;
  bool load();

  KvStore& kv_;
  size_t cap_;
  Event q_[kMaxQueue];
  size_t count_ = 0;
  uint32_t last_ = 0;  // последний выданный evno
};

}  // namespace sm
