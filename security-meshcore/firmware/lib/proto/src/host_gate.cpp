#include "host_gate.h"

#include <string.h>

namespace sm {

HostGate::HostGate(HostFifo& f) : fifo_(f) {
  memset(held_, 0, sizeof held_);
  memset(last_, 0, sizeof last_);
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
  memcpy(last_, p, n);
  last_len_ = n;
  if (unanswered_ < UINT16_MAX) unanswered_++;
  taken_ = false;
  return true;
}

size_t HostGate::write(const uint8_t* p, size_t n) {
  if (p == nullptr || n == 0 || n > kMaxLine) return 0;
  observeTake();
  expireWait();
  bool same = n == last_len_ && memcmp(p, last_, n) == 0;
  if (same && unanswered_ > 0) {   // R5: повтор последней строки
    held_len_ = 0;
    if (!fifo_.free() || putLine(p, n)) return n;
  } else if (held_len_ == 0 && unanswered_ == 0 && fifo_.free() && putLine(p, n)) {
    return n;                      // R4: можно сразу
  }
  memcpy(held_, p, n);             // R1/R4: ждёт (заменяет прежнюю ждущую)
  held_len_ = n;
  pump(now_);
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
