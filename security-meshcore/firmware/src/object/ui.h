// Экран OLED 128×64 объектового прибора (английский интерфейс, управление кнопкой PRG).
// Страницы:
// - Status    (Page 1): номер объекта, ARMED/DISARM, входы, Link, Bat (V + %), Queue.
// - Radio     (Page 2): уровень сигнала (5 полосок), RSSI, SNR, Last ACK, Retries.
// - RfDiag    (Page 3): диагностика эфира и протокола (диагноз, шум/LNA, LoRa RX/CRC/TX, HS/ACK).
// - Repeaters (Page 4): доступные ретрансляторы (ID/имя, RSSI, SNR, возраст).
// - TxPower   (Page 5): выходная мощность TX (MANUAL / AUTO; 2x PRG — режим, hold — мощность).
// - NetInfo   (Page 6): параметры трансивера и сети (частота, BW, SF/CR, путь, TX, регион, NetID).
// - Loop Diagnostics (2x PRG): живое состояние входов 1..4 (мВ/В) и 5..7 (HIGH/LOW), обрыв/КЗ.
// - Link Test (hold 3s PRG): отправка E601, прогресс и результат подтверждения базового (не ЦО).
// При удержании PRG рисуется полоса прогресса; отрисовка постраничная (~3 мс за loop).
#pragma once

#include <button.h>
#include <inputs.h>
#include <netcode.h>
#include <object_core.h>
#include <stddef.h>
#include <stdint.h>
#include <ui_model.h>

#include "../common/oled_display.h"

struct UiView {
  bool configured;
  uint16_t object;
  uint8_t base_id;
  sm::Loop in[sm::INPUT_COUNT];
  sm::Contact contact[sm::INPUT_COUNT];
  sm::Purpose purpose[sm::INPUT_COUNT];
  uint16_t mv[sm::INPUT_COUNT];
  bool part_armed[sm::INPUT_COUNT];
  uint16_t batt_mv;
  bool ever_acked;
  uint32_t ack_age_s;
  size_t queued;
  uint8_t retries;
  bool radio_ok;
  bool has_rx;
  int16_t last_rssi;
  int16_t last_snr_db10;
  sm::NetCode net;
  int8_t actual_tx_dbm;
  sm::TxPowerMode tx_mode;
  int8_t manual_tx_dbm;
  int8_t max_tx_dbm;
  uint8_t keys;
  uint8_t keys_armed;
  bool hold_active;
  uint8_t hold_pct;
  sm::ObjectDiag odiag;
  sm::RadioDiag rdiag;
  uint32_t now_ms;
  size_t repeater_count;
  sm::RepeaterEntry repeaters[4];
};

class Ui {
 public:
  // false — экран не ответил или всегда выключен (прибор работает без него).
  bool begin(uint16_t screen_s, uint32_t now_ms);

  // Пробуждение экрана при удержании кнопки (для полосы прогресса).
  void onHoldProgress(bool holding, uint32_t now_ms);

  // Обработка жеста PRG с возвратом действия UI.
  sm::ObjectUiAction handleButton(sm::ButtonEvent ev, bool configured, uint32_t now_ms);

  void startLinkTest(uint32_t target_evno, uint32_t epoch, uint32_t start_attempts, bool radio_ok,
                     uint32_t now_ms);
  void updateLinkTest(const sm::ObjectStatus& st, bool has_rx, int16_t last_rssi,
                      uint8_t fast_retries, uint32_t now_ms);

  bool isOn() const { return disp_.isOn(); }
  sm::ObjectPage page() const { return ctrl_.page(); }
  void loop(uint32_t now_ms, const UiView& v);

 private:
  void syncPower();
  void compose(const UiView& v);
  void drawUnconfigured(const UiView& v);
  void drawStatus(const UiView& v);
  void drawRadio(const UiView& v);
  void drawRfDiag(const UiView& v);
  void drawRepeaters(const UiView& v);
  void drawTxPower(const UiView& v);
  void drawNetInfo(const UiView& v);
  void drawDiag(const UiView& v, uint8_t page_idx);
  void drawLinkTest();

  OledDisplay disp_;
  sm::ObjectUiController ctrl_;
  bool drawn_ = false;
  uint32_t draw_ms_ = 0;
};
