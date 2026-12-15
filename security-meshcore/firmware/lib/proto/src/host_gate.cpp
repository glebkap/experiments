#include "host_gate.h"

#include <string.h>

namespace sm {

HostGate::HostGate(HostFifo& f) : fifo_(f) {
  memset(held_, 0, sizeof held_);
  memset(last_, 0, sizeof last_);
}

bool HostGate::putLine(const uint8_t* p, size_t n) {
  if (!fifo_.put(p, n)) return false;
  memcpy(last_, p, n);
  last_len_ = n;
  return true;
}

size_t HostGate::write(const uint8_t* p, size_t n) {
  if (p == nullptr || n == 0 || n > kMaxLine) return 0;
  bool is_free = fifo_.free();
  if (!is_free && n == last_len_ && memcmp(p, last_, n) == 0) {
    held_len_ = 0;   // та же строка уже в FIFO: повтор не нужен, ждущая устарела
    return n;
  }
  if (held_len_ == 0 && is_free && putLine(p, n)) return n;
  memcpy(held_, p, n);
  held_len_ = n;
  pump();
  return n;
}

int HostGate::read() {
  if (held_len_ != 0) return -1;
  return fifo_.rx();
}

void HostGate::pump() {
  if (held_len_ == 0 || !fifo_.free()) return;
  while (fifo_.rx() >= 0) {}   // принятое до укладки строки — не ответ на неё
  if (putLine(held_, held_len_)) held_len_ = 0;
}

}  // namespace sm
