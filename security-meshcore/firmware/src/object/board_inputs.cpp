#include "board_inputs.h"

#include <Arduino.h>
#include <driver/rtc_io.h>
#include <target.h>

namespace {

constexpr uint8_t kPins[sm::INPUT_COUNT] = {4, 6, 15, 16, 33, 47, 48};
constexpr size_t kAnalog = 4;   // входы 1–4 — АЦП
constexpr uint8_t kButton = PIN_USER_BTN;
constexpr uint32_t kDebounceMs = 30;
constexpr uint32_t kShortMs = 1000;

}  // namespace

void BoardInputs::begin(const sm::Contact contact[sm::INPUT_COUNT]) {
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    pull_[i] = i >= kAnalog || contact[i] == sm::Contact::NO || contact[i] == sm::Contact::NC;
    pinMode(kPins[i], pull_[i] ? INPUT_PULLUP : INPUT);
  }
  pinMode(kButton, INPUT_PULLUP);
}

bool BoardInputs::sample(uint32_t now) {
  if (sampled_ && now - sample_ms_ < kSampleMs) return false;
  sampled_ = true;
  sample_ms_ = now;
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    uint8_t pin = kPins[i];
    if (i < kAnalog) {
      uint32_t v = analogReadMilliVolts(pin);
      mv_[i] = v > 0xFFFF ? 0xFFFF : (uint16_t)v;
      // Чтение переводит вывод в режим АЦП и снимает подтяжку; возвращаем её до
      // следующего отсчёта (ёмкость вывода держит уровень до выборки).
      if (pull_[i]) rtc_gpio_pullup_en((gpio_num_t)pin);
    } else {
      mv_[i] = digitalRead(pin) == HIGH ? 3300 : 0;
    }
  }
  return true;
}

bool BoardInputs::battery(uint32_t now) {
  if (batt_read_ && now - batt_ms_ < kBatteryMs) return false;
  batt_read_ = true;
  batt_ms_ = now;
  batt_mv_ = board.getBattMilliVolts();
  // getBattMilliVolts() ставит 10-битный результат analogRead; analogReadMilliVolts для
  // АЦП2 (GPIO15/16) в этом ядре пересчитывает в него и ошибся бы вчетверо.
  analogReadResolution(12);
  return true;
}

bool BoardInputs::buttonShort(uint32_t now) {
  bool raw = digitalRead(kButton) == LOW;
  if (raw != btn_raw_) {
    btn_raw_ = raw;
    btn_change_ = now;
    return false;
  }
  if (raw == btn_stable_ || now - btn_change_ < kDebounceMs) return false;
  btn_stable_ = raw;
  if (raw) {
    btn_down_ = now;
    return false;
  }
  return now - btn_down_ < kShortMs;
}
