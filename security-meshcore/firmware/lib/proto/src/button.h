// Детектор жестов кнопки PRG (GPIO0): короткое, двойное и удержание 3 с с прогрессом.
// Работает поверх беззнакового времени millis(); безопасен к переполнению uint32_t.
#pragma once

#include <stdint.h>

namespace sm {

enum class ButtonEvent : uint8_t {
  None = 0,
  Short,
  Double,
  LongHold,
};

class Button {
 public:
  static constexpr uint32_t kDebounceMs = 30;
  static constexpr uint32_t kShortMaxMs = 600;
  static constexpr uint32_t kDoubleGapMs = 350;
  static constexpr uint32_t kHoldShowMs = 350;
  static constexpr uint32_t kHoldFireMs = 3000;

  // Очередной опрос сырого состояния (true — кнопка нажата).
  ButtonEvent poll(bool raw_pressed, uint32_t now_ms);

  // true, если кнопка стабильно нажата ≥ kHoldShowMs и LongHold ещё не сработал.
  bool holding(uint32_t now_ms) const;
  // Прогресс удержания 0..100 % (0, если !holding()).
  uint8_t holdPercent(uint32_t now_ms) const;

  // true, если кнопка нажата, идёт антидребезг или открыто окно двойного нажатия
  // (нельзя уходить в light sleep).
  bool busy() const { return raw_ || stable_ || pending_click_; }
  // true, если кнопка стабильно нажата (для пробуждения экрана при удержании).
  bool pressed() const { return stable_; }

 private:
  bool raw_ = false;
  bool stable_ = false;
  bool hold_fired_ = false;
  bool pending_click_ = false;
  uint32_t change_ms_ = 0;
  uint32_t down_ms_ = 0;
  uint32_t click_up_ms_ = 0;
};

}  // namespace sm
