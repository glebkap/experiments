#include "host_gate.h"

#include <string.h>

namespace sm {

HostGate::HostGate(HostFifo& f) : fifo_(f) {
  memset(held_, 0, sizeof held_);
}

void HostGate::observeTake() {
  if (!taken_ && fifo_.free()) {
    taken_ = true;
    taken_at_ = now_;
  }
}

void HostGate::expireWait() {
  if (unanswered_ > 0 && taken_ && (uint32_t)(now_ - taken_at_) >= kAnswerWaitMs) unanswered_ = 0;
}

void HostGate::account() {
  if (unanswered_ > 0) unanswered_--;
}

void HostGate::consumeAll() {
  while (fifo_.rx() >= 0) account();
}

bool HostGate::putLine(const uint8_t* p, size_t n) {
  if (!fifo_.put(p, n)) return false;
  if (unanswered_ < UINT16_MAX) unanswered_++;
  taken_ = false;
  return true;
}

void HostGate::hold(const uint8_t* p, size_t n) {
  memcpy(held_, p, n);             // R1/R4: ждёт (заменяет прежнюю ждущую)
  held_len_ = n;
  pump(now_);
}

size_t HostGate::writeNew(const uint8_t* p, size_t n) {
  if (p == nullptr || n == 0 || n > kMaxLine) return 0;
  started_ = true;
  observeTake();
  expireWait();
  if (held_len_ == 0 && unanswered_ == 0 && fifo_.free() && putLine(p, n)) return n;   // R4
  hold(p, n);
  return n;
}

size_t HostGate::write(const uint8_t* p, size_t n) {
  if (!started_) return writeNew(p, n);
  if (p == nullptr || n == 0 || n > kMaxLine) return 0;
  observeTake();
  expireWait();
  if (held_len_ == 0) {
    if (unanswered_ > 0) {         // R5: повтор строки, на которую ждём ответ
      if (!fifo_.free() || putLine(p, n)) return n;
    } else if (fifo_.free() && putLine(p, n)) {
      return n;
    }
  }
  hold(p, n);                      // ждущая строка — эта же: остаётся ждущей
  return n;
}

int HostGate::read() {
  observeTake();
  if (held_len_ != 0 || !taken_) {   // R3
    consumeAll();
    return -1;
  }
  int c = fifo_.rx();
  if (c >= 0) account();
  return c;
}

void HostGate::pump(uint32_t now_ms) {
  now_ = now_ms;
  observeTake();
  if (held_len_ == 0) {
    expireWait();
    return;
  }
  consumeAll();   // сначала ответы, потом срок ожидания: успевший ответ не теряется
  expireWait();
  if (unanswered_ == 0 && fifo_.free() && putLine(held_, held_len_)) held_len_ = 0;
}

}  // namespace sm
