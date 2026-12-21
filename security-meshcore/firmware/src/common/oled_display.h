// Общий драйвер OLED SSD1306 128×64 (I2C 0x3C, питание Vext active LOW, сброс PIN_OLED_RESET).
// Кадр рисуется в буфер RAM; за один вызов flushOnePage() по I2C 400 кГц уходит не больше
// одной изменившейся страницы (128 байт, ~3 мс), не задерживая обработку радио, входов и ЦО.
#pragma once

#include <stdint.h>

class OledDisplay {
 public:
  static constexpr int kW = 128;
  static constexpr int kH = 64;
  static constexpr int kCharW = 6;
  static constexpr int kCharH = 8;

  // enable_power == false: выключает Vext и не обращается к шине I2C.
  // Возвращает false, если экран не ответил (прибор продолжает работу без экрана).
  bool begin(bool enable_power);
  void setPower(bool on);
  // Приглушение яркости OLED (контраст + VCOM/precharge) для снижения выгорания 24/7.
  void setDimmed(bool dimmed);
  // Аппаратный вертикальный сдвиг экрана (0..3 px) для защиты от выгорания.
  void setShiftY(uint8_t dy);
  bool isOk() const { return ok_; }
  bool isOn() const { return ok_ && on_; }

  void clear();
  void text(int x, int y, const char* s, bool inverted = false);
  void textRight(int y, const char* s, bool inverted = false);
  void textCenter(int y, const char* s);
  void hline(int y);

  // Пиктограммы 7×7 (для статусов шлейфов и результата теста связи).
  void drawCheck(int x, int y);
  void drawCross(int x, int y);
  void drawBang(int x, int y);
  void drawOpen(int x, int y);
  void drawDash(int x, int y);

  // Пять прямоугольников уровня сигнала (0..5 закрашенных).
  void drawSignalBars(int x, int y, uint8_t bars);

  // Оверлей прогресса удержания PRG (нижняя полоса экрана, 0..100%).
  void drawHoldOverlay(const char* label, uint8_t percent);

  // Сравнить буфер с shadow_ и пометить изменившиеся страницы.
  void commitFrame();
  // Отправить по I2C не больше одной изменённой страницы.
  void flushOnePage();

 private:
  void sendPage(uint8_t page);

  bool ok_ = false;
  bool on_ = false;
  bool dimmed_ = false;
  uint8_t shift_y_ = 0;
  bool synced_ = false;
  uint8_t shadow_[kW * kH / 8] = {};
  uint8_t dirty_ = 0;
};
