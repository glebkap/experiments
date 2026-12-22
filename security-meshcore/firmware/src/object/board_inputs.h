// Входы платы Heltec WiFi LoRa 32 V4 (12 свободных безопасных GPIO для V4.2 и V4.3;
// GPIO15/16 исключены — на Heltec V4.3 к ним подключён кварц XTAL 32,768 кГц):
//   входы 1–2  — GPIO 4, 6 (АЦП, для NO/NC — внутренняя подтяжка к 3,3 В);
//   входы 3–12 — GPIO 33, 47, 48, 3, 38, 39, 40, 41, 42, 44 (INPUT_PULLUP, 0 или 3300 мВ);
//   батарея    — HeltecV4Board MeshCore;
//   кнопка     — GPIO0 (BOOT), к земле.
#pragma once

#include <button.h>
#include <inputs.h>
#include <stdint.h>

class BoardInputs {
 public:
  static constexpr uint32_t kSampleMs = 20;
  static constexpr uint32_t kBatteryMs = 60000;

  // contact[i] — вид контакта входа i; задаёт подтяжку входов 1–4.
  void begin(const sm::Contact contact[sm::INPUT_COUNT]);

  // true раз в kSampleMs: прочитаны все входы, mv() обновлены.
  bool sample(uint32_t now_ms);
  // Принудительный немедленный опрос (после пробуждения из сна).
  void sampleNow(uint32_t now_ms);
  uint16_t mv(uint8_t idx) const { return idx < sm::INPUT_COUNT ? mv_[idx] : 0; }

  // true при первом вызове и затем раз в kBatteryMs: battMv() обновлено.
  bool battery(uint32_t now_ms);
  uint32_t nextBatteryMs(uint32_t now_ms) const;
  uint16_t battMv() const { return batt_mv_; }

  // Опрос кнопки PRG (GPIO0): короткое, двойное, удержание 3 с.
  sm::ButtonEvent pollButton(uint32_t now_ms);
  bool buttonHolding(uint32_t now_ms) const { return btn_.holding(now_ms); }
  uint8_t buttonHoldPercent(uint32_t now_ms) const { return btn_.holdPercent(now_ms); }
  // true, если кнопка нажата, идёт антидребезг или открыто окно двойного нажатия (засыпать нельзя).
  bool buttonBusy() const { return btn_.busy(); }

  // true, если хотя бы один включённый вход использует аналоговые пороги (EOL / EOL2).
  static bool hasAnalogActive(const sm::InputCfg in[sm::INPUT_COUNT]);
  // Настраивает пробуждение ESP32-S3 из light sleep по кнопке и цифровым входам NO/NC.
  // false — кнопка нажата или цифровой вход уже изменился относительно последнего mv() (не спать).
  bool prepareLightSleepWakeup(const sm::InputCfg in[sm::INPUT_COUNT]);
  void clearLightSleepWakeup(const sm::InputCfg in[sm::INPUT_COUNT]);

 private:
  bool pull_[sm::INPUT_COUNT] = {};
  uint16_t mv_[sm::INPUT_COUNT] = {};
  bool sampled_ = false;
  uint32_t sample_ms_ = 0;

  bool batt_read_ = false;
  uint32_t batt_ms_ = 0;
  uint16_t batt_mv_ = 0;

  sm::Button btn_;
};
