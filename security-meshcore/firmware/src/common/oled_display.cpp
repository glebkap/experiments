#include "oled_display.h"

#include <Adafruit_SSD1306.h>
#include <Arduino.h>
#include <Wire.h>
#include <string.h>

namespace {

constexpr uint8_t kAddr = 0x3C;

// Шина 400 кГц и после команд библиотеки: страницы передаём сами.
Adafruit_SSD1306 oled(OledDisplay::kW, OledDisplay::kH, &Wire, PIN_OLED_RESET, 400000UL, 400000UL);

}  // namespace

bool OledDisplay::begin(bool enable_power) {
  // Питание экрана (Vext) на Heltec V4.3 включается НИЗКИМ уровнем GPIO36 (вопреки
  // PIN_VEXT_EN_ACTIVE=HIGH из флагов MeshCore: при высоком SDA/SCL лежат в нуле).
  pinMode(PIN_VEXT_EN, OUTPUT);
  if (!enable_power) {
    digitalWrite(PIN_VEXT_EN, HIGH);
    ok_ = false;
    on_ = false;
    return false;
  }
  digitalWrite(PIN_VEXT_EN, LOW);
  delay(50);
  pinMode(PIN_OLED_RESET, OUTPUT);
  digitalWrite(PIN_OLED_RESET, LOW);
  delay(10);
  digitalWrite(PIN_OLED_RESET, HIGH);
  delay(10);
  Wire.beginTransmission(kAddr);
  ok_ = Wire.endTransmission() == 0 && oled.begin(SSD1306_SWITCHCAPVCC, kAddr, false, false);
  if (!ok_) {
    digitalWrite(PIN_VEXT_EN, HIGH);
    return false;
  }
  on_ = true;
  dimmed_ = false;
  shift_y_ = 0;
  synced_ = false;
  dirty_ = 0;
  return true;
}

void OledDisplay::setPower(bool on) {
  if (!ok_ || on == on_) return;
  if (on) {
    oled.ssd1306_command(SSD1306_CHARGEPUMP);
    oled.ssd1306_command(0x14);
    oled.ssd1306_command(SSD1306_DISPLAYON);
  } else {
    oled.ssd1306_command(SSD1306_DISPLAYOFF);
    oled.ssd1306_command(SSD1306_CHARGEPUMP);
    oled.ssd1306_command(0x10);
  }
  on_ = on;
}

void OledDisplay::setDimmed(bool dimmed) {
  if (!ok_ || dimmed == dimmed_) return;
  oled.ssd1306_command(SSD1306_SETCONTRAST);
  oled.ssd1306_command(dimmed ? 0x05 : 0xCF);
  oled.ssd1306_command(SSD1306_SETPRECHARGE);
  oled.ssd1306_command(dimmed ? 0x22 : 0xF1);
  oled.ssd1306_command(SSD1306_SETVCOMDETECT);
  oled.ssd1306_command(dimmed ? 0x00 : 0x40);
  dimmed_ = dimmed;
}

void OledDisplay::setShiftY(uint8_t dy) {
  if (!ok_) return;
  if (dy > 3) dy = 3;
  if (dy == shift_y_) return;
  oled.ssd1306_command(SSD1306_SETDISPLAYOFFSET);
  oled.ssd1306_command(dy);
  shift_y_ = dy;
}

void OledDisplay::clear() { oled.clearDisplay(); }

void OledDisplay::text(int x, int y, const char* s, bool inverted) {
  if (s == nullptr) return;
  uint16_t fg = inverted ? SSD1306_BLACK : SSD1306_WHITE;
  uint16_t bg = inverted ? SSD1306_WHITE : SSD1306_BLACK;
  while (*s) {
    uint8_t c = (uint8_t)*s++;
    if (c < 0x20 || c > 0x7E) c = '?';
    if (x >= 0 && x <= kW - 5) oled.drawChar(x, y, (char)c, fg, bg, 1);
    x += kCharW;
  }
}

void OledDisplay::textRight(int y, const char* s, bool inverted) {
  if (s == nullptr) return;
  int len = (int)strlen(s);
  int x = kW - len * kCharW;
  if (x < 0) x = 0;
  text(x, y, s, inverted);
}

void OledDisplay::textCenter(int y, const char* s) {
  if (s == nullptr) return;
  int len = (int)strlen(s);
  int x = (kW - len * kCharW) / 2;
  if (x < 0) x = 0;
  text(x, y, s, false);
}

void OledDisplay::hline(int y) { oled.drawFastHLine(0, y, kW, SSD1306_WHITE); }

void OledDisplay::drawCheck(int x, int y) {
  oled.drawLine(x, y + 4, x + 2, y + 6, SSD1306_WHITE);
  oled.drawLine(x + 2, y + 6, x + 6, y + 1, SSD1306_WHITE);
  oled.drawLine(x + 2, y + 5, x + 6, y, SSD1306_WHITE);
}

void OledDisplay::drawCross(int x, int y) {
  oled.drawLine(x, y, x + 6, y + 6, SSD1306_WHITE);
  oled.drawLine(x + 6, y, x, y + 6, SSD1306_WHITE);
}

void OledDisplay::drawBang(int x, int y) {
  oled.fillRect(x - 1, y - 1, 9, 9, SSD1306_WHITE);
  oled.drawFastVLine(x + 3, y, 4, SSD1306_BLACK);
  oled.drawPixel(x + 3, y + 6, SSD1306_BLACK);
}

void OledDisplay::drawOpen(int x, int y) {
  oled.drawRect(x, y, 7, 7, SSD1306_WHITE);
  oled.drawPixel(x + 3, y, SSD1306_BLACK);
  oled.drawPixel(x + 3, y + 6, SSD1306_BLACK);
}

void OledDisplay::drawDash(int x, int y) {
  oled.drawFastHLine(x + 1, y + 3, 5, SSD1306_WHITE);
}

void OledDisplay::drawSignalBars(int x, int y, uint8_t bars) {
  if (bars > 5) bars = 5;
  for (uint8_t i = 0; i < 5; i++) {
    int bx = x + i * 8;
    if (i < bars)
      oled.fillRect(bx, y, 6, 7, SSD1306_WHITE);
    else
      oled.drawRect(bx, y, 6, 7, SSD1306_WHITE);
  }
}

void OledDisplay::drawHoldOverlay(const char* label, uint8_t percent) {
  if (percent > 100) percent = 100;
  constexpr int kTop = 44;
  oled.fillRect(0, kTop, kW, kH - kTop, SSD1306_BLACK);
  oled.drawFastHLine(0, kTop, kW, SSD1306_WHITE);
  text(2, kTop + 2, label);
  constexpr int kBarX = 2;
  constexpr int kBarY = kTop + 12;
  constexpr int kBarW = kW - 4;
  constexpr int kBarH = 6;
  oled.drawRect(kBarX, kBarY, kBarW, kBarH, SSD1306_WHITE);
  int fill = ((kBarW - 2) * (int)percent) / 100;
  if (fill > 0) oled.fillRect(kBarX + 1, kBarY + 1, fill, kBarH - 2, SSD1306_WHITE);
}

void OledDisplay::commitFrame() {
  if (!ok_ || !on_) return;
  const uint8_t* buf = oled.getBuffer();
  for (uint8_t p = 0; p < kH / 8; p++) {
    if (!synced_ || memcmp(buf + p * kW, shadow_ + p * kW, kW) != 0) dirty_ |= (uint8_t)(1u << p);
  }
  synced_ = true;
}

void OledDisplay::flushOnePage() {
  if (!ok_ || !on_) return;
  for (uint8_t p = 0; p < kH / 8; p++) {
    if (dirty_ & (1u << p)) {
      sendPage(p);
      dirty_ &= (uint8_t)~(1u << p);
      break;
    }
  }
}

void OledDisplay::sendPage(uint8_t p) {
  const uint8_t* buf = oled.getBuffer() + p * kW;
  const uint8_t cmd[] = {0x00, 0x21, 0, kW - 1, 0x22, p, p};
  Wire.beginTransmission(kAddr);
  Wire.write(cmd, sizeof cmd);
  Wire.endTransmission();
  for (int off = 0; off < kW; off += 64) {
    Wire.beginTransmission(kAddr);
    Wire.write((uint8_t)0x40);
    Wire.write(buf + off, 64);
    Wire.endTransmission();
  }
  memcpy(shadow_ + p * kW, buf, kW);
}
