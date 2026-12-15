// Порт ЦО со стороны прибора: строка уходит в FIFO USB только целиком и только когда хост
// забрал прежний пакет; пока строка ждёт, принятые байты не выдаются.
//
// Зачем: SurgardLink считает строку отправленной, как только write вернул управление, и
// принимает ближайший 0x06 за подтверждение. Если строка ещё не на линии, 0x06 относится к
// прежней строке — ложное подтверждение и потерянное событие. Поэтому:
// 1. Строка кладётся в FIFO только целиком и только при free(); если put вернул false, строка
//    остаётся ждать до следующего pump.
// 2. Пока строка ждёт, read() возвращает −1. В момент, когда ждавшая строка кладётся в FIFO,
//    все принятые до этого байты отбрасываются (они не могут быть ответом на неё). Строка,
//    положенная сразу внутри write (FIFO свободен, ничего не ждёт), ничего не отбрасывает.
// 3. write при ждущей строке заменяет её.
// 4. write строки, побайтно равной последней положенной, пока free() == false (хост ту копию
//    ещё не забрал), принимается и отбрасывается (ждущая строка тоже снимается): после
//    открытия порта хост не должен получить одну строку дважды из одного цикла повторов.
//    Когда хост её забрал, такой же повтор кладётся как обычно.
// 5. write с n == 0 или n > kMaxLine возвращает 0 и ничего не меняет; иначе возвращает n.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ports.h"

namespace sm {

// Аппаратная сторона порта.
struct HostFifo {
  virtual bool free() = 0;                           // хост забрал прежний пакет, можно класть новый
  virtual bool put(const uint8_t* p, size_t n) = 0;  // строка целиком или ничего; true — она в FIFO
  virtual int rx() = 0;                              // следующий принятый байт или −1

 protected:
  ~HostFifo() = default;
};

class HostGate : public ByteStream {
 public:
  static constexpr size_t kMaxLine = 32;

  explicit HostGate(HostFifo& f);
  HostGate(const HostGate&) = delete;
  HostGate& operator=(const HostGate&) = delete;

  size_t write(const uint8_t* p, size_t n) override;
  int read() override;
  void pump();   // в каждом проходе цикла; write вызывает её сам

 private:
  bool putLine(const uint8_t* p, size_t n);   // put и запоминание последней строки

  HostFifo& fifo_;
  uint8_t held_[kMaxLine];
  size_t held_len_ = 0;
  uint8_t last_[kMaxLine];
  size_t last_len_ = 0;
};

}  // namespace sm
