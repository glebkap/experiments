#include "host_gate.h"

#include <string.h>

namespace sm {

namespace {
constexpr int kAck = 0x06;
constexpr int kNak = 0x15;
}  // namespace

HostGate::HostGate(HostFifo& f) : fifo_(f) {
  memset(held_, 0, sizeof held_);
}

void HostGate::observeTake(bool in_pump) {
  if (!taken_ && fifo_.free()) {
    taken_ = true;
    taken_at_ = now_;
    take_time_pending_ = !in_pump;
  } else if (in_pump && take_time_pending_) {
    taken_at_ = now_;
    take_time_pending_ = false;
  }
}

void HostGate::expireWait() {
  if (unanswered_ > 0 && taken_ && !take_time_pending_ &&
      (uint32_t)(now_ - taken_at_) >= kAnswerWaitMs)
    unanswered_ = 0;
}

void HostGate::account(int c) {
  // Только настоящие ответы Sur-Gard (ACK/NAK) уменьшают счётчик, и строка в незабранном
  // FIFO (!taken_) никогда не может получить свой ответ раньше забора.
  if (c != kAck && c != kNak) return;
  const uint16_t floor = taken_ ? 0 : 1;
  if (unanswered_ > floor) unanswered_--;
}

void HostGate::consumeAll() {
  for (int c = fifo_.rx(); c >= 0; c = fifo_.rx()) account(c);
}

bool HostGate::putLine(const uint8_t* p, size_t n) {
  if (!fifo_.put(p, n)) return false;
  if (unanswered_ < UINT16_MAX) unanswered_++;
  taken_ = false;
  take_time_pending_ = false;
  return true;
}

void HostGate::tryFlushHeld() {
  if (held_len_ == 0) return;
  consumeAll();   // сначала ответы, потом срок ожидания: успевший ответ не теряется
  expireWait();
  if (unanswered_ == 0 && fifo_.free() && putLine(held_, held_len_)) held_len_ = 0;
}

void HostGate::hold(const uint8_t* p, size_t n, bool try_flush) {
  memcpy(held_, p, n);             // R1/R4: ждёт (заменяет прежнюю ждущую)
  held_len_ = n;
  if (try_flush) tryFlushHeld();
}

size_t HostGate::writeNew(const uint8_t* p, size_t n) {
  if (p == nullptr || n == 0 || n > kMaxLine) return 0;
  started_ = true;
  observeTake(false);
  expireWait();
  bool tried_put = false;
  if (held_len_ == 0 && unanswered_ == 0 && fifo_.free()) {
    tried_put = true;
    if (putLine(p, n)) return n;   // R4
  }
  hold(p, n, !tried_put);
  return n;
}

size_t HostGate::write(const uint8_t* p, size_t n) {
  if (!started_) return writeNew(p, n);
  if (p == nullptr || n == 0 || n > kMaxLine) return 0;
  observeTake(false);
  expireWait();
  bool tried_put = false;
  if (held_len_ == 0) {
    if (unanswered_ > 0) {         // R5: повтор строки, на которую ждём ответ
      if (!fifo_.free()) return n;
      tried_put = true;
      if (putLine(p, n)) return n;
    } else if (fifo_.free()) {
      tried_put = true;
      if (putLine(p, n)) return n;
    }
  }
  hold(p, n, !tried_put);          // ждущая строка — эта же: остаётся ждущей
  return n;
}

int HostGate::read() {
  observeTake(false);
  if (held_len_ != 0 || !taken_) {   // R3
    consumeAll();
    return -1;
  }
  int c = fifo_.rx();
  if (c >= 0) account(c);
  return c;
}

void HostGate::pump(uint32_t now_ms) {
  now_ = now_ms;
  observeTake(true);
  if (held_len_ == 0) {
    expireWait();
    return;
  }
  tryFlushHeld();
}

}  // namespace sm
