// Экран OLED 128×64 базового прибора (английский интерфейс, управление кнопкой PRG).
// Страницы:
// - Status     (Page 1): Radio, USB, SC link, Devices 24h, SC queue.
// - Stats 24h  (Page 2): Received, Duplicates, Sent to SC, SC errors, Radio errors.
// - NetInfo    (Page 3): параметры трансивера и сети (частота, BW, SF/CR, путь, TX, регион, NetID, RR/L).
// - Events     (2x PRG): последние 10 событий с пролистыванием (1x PRG), объект, код, зона, RSSI, SC status.
// - RF Monitor (hold 3s): поступающие аутентифицированные пакеты в реальном времени (объект, RSSI, SNR).
// Отрисовка постраничная (~3 мс за loop), штатная работа радио и ЦО не прерывается.
#pragma once

#include <base_core.h>
#include <button.h>
#include <netcode.h>
#include <stddef.h>
#include <stdint.h>
#include <ui_model.h>

#include "../common/oled_display.h"

struct BaseUiView {
  bool provisioned;
  bool fatal_fault;
  bool radio_ok;
  bool usb_ok;
  bool stalled;
  bool sc_ok;
  bool sc_ever_ack;
  uint8_t base_id;
  uint8_t rr;
  uint8_t line;
  sm::NetCode net;
  int8_t actual_tx_dbm;
  size_t devices_24h;
  size_t sc_queue;
  sm::BaseStatsSnapshot stats;
  const sm::BaseCore* core;  // только для чтения журналов событий и RF-монитора
  bool hold_active;
  uint8_t hold_pct;
};

class BaseUi {
 public:
  bool begin(uint32_t now_ms);
  void onHoldProgress(bool holding, uint32_t now_ms);
  void onButton(sm::ButtonEvent ev, size_t event_count, uint32_t now_ms);
  bool isOn() const { return disp_.isOn(); }
  void loop(uint32_t now_ms, const BaseUiView& v);

 private:
  void syncDisplay(uint32_t now_ms);
  void compose(const BaseUiView& v);
  void drawUnprovisioned(const BaseUiView& v);
  void drawStatus(const BaseUiView& v);
  void drawStats(const BaseUiView& v);
  void drawNetInfo(const BaseUiView& v);
  void drawEvents(const BaseUiView& v);
  void drawRfMonitor(const BaseUiView& v);

  OledDisplay disp_;
  sm::BaseUiController ctrl_;
  bool drawn_ = false;
  uint32_t draw_ms_ = 0;
};
