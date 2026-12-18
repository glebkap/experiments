#include "board_inputs.h"

#include <Arduino.h>
#include <driver/gpio.h>
#include <driver/rtc_io.h>
#include <esp_sleep.h>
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

void BoardInputs::sampleNow(uint32_t now) {
  sampled_ = false;
  sample(now);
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

uint32_t BoardInputs::nextBatteryMs(uint32_t now) const {
  if (!batt_read_) return 0;
  uint32_t el = now - batt_ms_;
  return el >= kBatteryMs ? 0 : kBatteryMs - el;
}

bool BoardInputs::hasAnalogActive(const sm::InputCfg in[sm::INPUT_COUNT]) {
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    if (in[i].purpose == sm::Purpose::Off) continue;
    if (in[i].contact == sm::Contact::EOL || in[i].contact == sm::Contact::EOL2) return true;
  }
  return false;
}

bool BoardInputs::prepareLightSleepWakeup(const sm::InputCfg in[sm::INPUT_COUNT]) {
  if (digitalRead(kButton) == LOW) return false;
  if (gpio_wakeup_enable((gpio_num_t)kButton, GPIO_INTR_LOW_LEVEL) != ESP_OK) {
    clearLightSleepWakeup(in);
    return false;
  }
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    if (in[i].purpose == sm::Purpose::Off) continue;
    if (in[i].contact == sm::Contact::EOL || in[i].contact == sm::Contact::EOL2) continue;
    uint8_t pin = kPins[i];
    if (i < kAnalog) {
      // analogReadMilliVolts переводит вывод под RTCIO с fun_ie=0: сначала снимаем RTC-мультиплексор,
      // иначе pinMode() не вернёт цифровой входной буфер и пробуждение по фронту не сработает.
      rtc_gpio_deinit((gpio_num_t)pin);
      pinMode(pin, INPUT_PULLUP);
      delayMicroseconds(150);
    }
    bool high = digitalRead(pin) == HIGH;
    bool was_high = mv_[i] >= 1650;
    if (high != was_high) {
      clearLightSleepWakeup(in);
      return false;
    }
    if (gpio_wakeup_enable((gpio_num_t)pin, high ? GPIO_INTR_LOW_LEVEL : GPIO_INTR_HIGH_LEVEL) !=
        ESP_OK) {
      clearLightSleepWakeup(in);
      return false;
    }
  }
  if (esp_sleep_pd_config(ESP_PD_DOMAIN_RTC_PERIPH, ESP_PD_OPTION_ON) != ESP_OK ||
      esp_sleep_enable_gpio_wakeup() != ESP_OK) {
    clearLightSleepWakeup(in);
    return false;
  }
  return true;
}

void BoardInputs::clearLightSleepWakeup(const sm::InputCfg in[sm::INPUT_COUNT]) {
  gpio_wakeup_disable((gpio_num_t)kButton);
  for (size_t i = 0; i < sm::INPUT_COUNT; i++) {
    if (in[i].purpose == sm::Purpose::Off) continue;
    if (in[i].contact == sm::Contact::EOL || in[i].contact == sm::Contact::EOL2) continue;
    gpio_wakeup_disable((gpio_num_t)kPins[i]);
  }
  esp_sleep_disable_wakeup_source(ESP_SLEEP_WAKEUP_ALL);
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
