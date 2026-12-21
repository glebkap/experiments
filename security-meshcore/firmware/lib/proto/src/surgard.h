// Строки Sur-Gard для приёмника ЦО и обмен с ним (подтверждение, повторы, контроль связи).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "events.h"
#include "ports.h"

namespace sm {

constexpr size_t SG_LINE_LEN = 21;

// Событие: 5 RR L ' ' 18 AAAA Q XYZ GG CCC 0x14. Возвращает 21 или 0, если поле не помещается
// (rr > 99, line > 9, object > 9999, code > 999, part > 99, zone > 999, qual не событие/восстановление).
size_t formatCid(uint8_t rr, uint8_t line, uint16_t object, const Event& e, uint8_t out[SG_LINE_LEN]);

// Контроль связи: 1 RR L, 11 пробелов, '@', 4 пробела, 0x14. Возвращает 21 или 0 (rr > 99, line > 9).
size_t formatHeartbeat(uint8_t rr, uint8_t line, uint8_t out[SG_LINE_LEN]);

class SurgardLink {
 public:
  SurgardLink(ByteStream& host, uint8_t rr, uint8_t line);

  // Можно вызывать send: нет ожидающего события и не идёт окно ответа на контроль связи.
  bool idle() const { return state_ == IDLE && !rejected_; }

  // Пишет строку сразу, предварительно отбросив все уже принятые байты (устаревший 0x06 не
  // подтвердит новое событие). Только при idle(), иначе вызов игнорируется. Таймер ответа 2 с
  // стартует с первого tick после send. Если событие не помещается в строку (formatCid вернул 0),
  // оно не доставляется никогда: ничего не пишется, idle() == false до ближайшего tick, который
  // вернёт true — вызывающий отбрасывает событие.
  void send(uint16_t object, const Event& e);

  // true — отправленное событие подтверждено (0x06) или отброшено как негодное; один раз на событие.
  bool tick(uint32_t now_ms);

  // Телеметрия связи с ЦО для экрана базового прибора.
  static constexpr uint32_t kLinkOkWindowMs = 75000;  // 2.5 периода heartbeat (30 с)
  bool everAck() const { return ever_ack_; }
  bool scOk(uint32_t now_ms) const { return ever_ack_ && (uint32_t)(now_ms - last_ack_ms_) < kLinkOkWindowMs; }
  uint32_t lastAckMs() const { return last_ack_ms_; }
  uint32_t errorCount() const { return error_count_; }
  bool lastConfirmedByAck() const { return last_confirmed_by_ack_; }

 private:
  enum State : uint8_t { IDLE, EVENT, HB_WAIT };
  void writeLine(const uint8_t* line, uint32_t now);

  ByteStream& host_;
  uint8_t rr_, line_;
  State state_ = IDLE;
  bool fresh_ = false;      // событие отправлено, таймер стартует с ближайшего tick
  bool rejected_ = false;   // негодное событие, ближайший tick вернёт true
  bool hb_started_ = false;
  bool ever_ack_ = false;
  bool last_confirmed_by_ack_ = false;
  uint32_t sent_at_ = 0;    // момент последней записи (события или контроля связи)
  uint32_t last_hb_ = 0;
  uint32_t last_ack_ms_ = 0;
  uint32_t error_count_ = 0;
  uint8_t pending_[SG_LINE_LEN];
};

}  // namespace sm
